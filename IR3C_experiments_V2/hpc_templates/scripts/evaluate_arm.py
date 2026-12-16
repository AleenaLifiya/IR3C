#!/usr/bin/env python
"""
Select a checkpoint on VALIDATION, then score it on the frozen test grid.

    python scripts/evaluate_arm.py --task-id 0
    python scripts/evaluate_arm.py --ablation A --arm A1_unbounded
    python scripts/evaluate_arm.py --list

This is the FIRST stage that reads the test split, and it does so only after selection is
finished. Selection is the source experiment's rule, unchanged:

    maximise macro brain-masked PSNR on missing slices over the frozen validation matrix,
    subject to   macro_ssim >= CONTROL_macro_ssim - 0.01,   with step 0 always a candidate.

The guardrail reference is the CONTROL ARM for every arm, so the rule is literally the same
rule for all of them rather than a per-arm relative one.

Grid: 88 subjects x 7 families (U0..U6) x 4 factors (2, 4, 8, 16) = 2464 cells.
R=16 is OUT OF DISTRIBUTION for every arm and is always reported separately.
"""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import *                                       # noqa: E402,F403

import image_residual as IR                                     # noqa: E402


def eval_tasks(include_optional=False):
    """(ablation, arm) for every arm that must be SCORED -- controls included."""
    out = []
    for k in ("A", "B", "C"):
        for arm, spec in ARMS.ALL_ABLATIONS[k]["arms"].items():
            if spec.get("optional") and not include_optional:
                continue
            out.append((k, arm))
    return out


def control_macro_ssim():
    cc = torch.load(P.CONTROL_CKPT, map_location="cpu", weights_only=False)
    return float(cc["macro_ssim"])


def select_checkpoint(ab, arm, slack=0.01):
    """Validation-only selection. Returns (selection dict, checkpoint path)."""
    spec = ARMS.ALL_ABLATIONS[ab]["arms"][arm]
    if spec.get("reused"):
        cc = torch.load(P.CONTROL_CKPT, map_location="cpu", weights_only=False)
        return dict(arm=arm, reused=True, selected_epoch=int(cc.get("epoch", 25)),
                    selected_step=int(cc.get("step", 0)),
                    selected_macro_psnr=float(cc["macro_psnr"]),
                    selected_macro_ssim=float(cc["macro_ssim"]),
                    selected_path="checkpoints/control_epoch025.pt",
                    note="REUSED control; identical weights under A0/B0/C0"), P.CONTROL_CKPT
    exp = ARMS.ALL_ABLATIONS[ab]["experiment_id"]
    csv = os.path.join(P.OUT_ROOT, exp, "logs", f"checkpoint_selection_{arm}.csv")
    if not os.path.exists(csv):
        raise FileNotFoundError(f"{arm}: no validation record at {csv} -- train it first")
    df = pd.read_csv(csv)
    thr = control_macro_ssim() - float(slack)
    df["ssim_threshold"] = thr
    df["eligible"] = df.macro_ssim >= thr
    df.loc[df.step == 0, "eligible"] = True
    elig = df[df.eligible]
    sel = elig.sort_values(["macro_psnr", "step"], ascending=[False, True]).iloc[0]
    unc = df.sort_values(["macro_psnr", "step"], ascending=[False, True]).iloc[0]
    tr = df[df.step > 0]
    bt = tr.sort_values(["macro_psnr", "step"], ascending=[False, True]).iloc[0] if len(tr) else None
    out = dict(arm=arm, reused=False, selected_epoch=int(sel.epoch),
               selected_step=int(sel.step), selected_path=str(sel.path),
               selected_macro_psnr=float(sel.macro_psnr),
               selected_macro_ssim=float(sel.macro_ssim),
               control_macro_ssim=control_macro_ssim(), ssim_threshold=thr,
               n_candidates=int(len(df)), n_eligible=int(len(elig)),
               guardrail_rejected_all_trained=bool(len(tr) and not tr.eligible.any()),
               unconstrained_best_epoch=int(unc.epoch),
               best_trained_epoch=int(bt.epoch) if bt is not None else None,
               best_trained_macro_psnr=float(bt.macro_psnr) if bt is not None else None)
    df.to_csv(os.path.join(P.OUT_ROOT, exp, "logs",
                           f"checkpoint_selection_resolved_{arm}.csv"), index=False)
    return out, os.path.join(P.OUT_ROOT, exp, sel.path)


def run(ab, arm, limit_subjects=0):
    exp = ARMS.ALL_ABLATIONS[ab]["experiment_id"]
    metdir = out_dir(exp, "metrics")
    out_csv = os.path.join(metdir, f"results_{arm}.csv")
    if os.path.exists(out_csv):
        log(f"{arm}: results exist -- skipped")
        return 0
    sel, ckpath = select_checkpoint(ab, arm)
    save_json(sel, metdir, f"selected_{arm}.json")
    log(f"{arm}: selected epoch {sel['selected_epoch']} "
        f"(val PSNR {sel['selected_macro_psnr']:.4f})")

    ck = torch.load(ckpath, map_location="cpu", weights_only=False)
    model = CM.build_arm_model(arm, ck["residual_scale"], ck.get("arch"), DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    sp = PR.load_splits()
    files = sp["test"][:limit_subjects] if limit_subjects else sp["test"]
    cells, _ = PR.eval_grid([2, 4, 8, 16], PR.FAMILIES, D)
    rows = []
    t0 = time.time()
    for i, f in enumerate(files):
        prep = PR.prepare_one(f)
        gt, s = prep["vol01"], prep["subject"]
        for (R, fam, ret) in cells:
            x, x0, delta, meta = CM.reconstruct_arm(arm, model, gt, ret, D, DEVICE)
            rs = CM.residual_stats(x, x0, delta, gt, ret, D,
                                   float(model.residual_scale.item()))
            for region in ("missing", "whole"):
                m = PR.evaluate_volume(x, gt, ret, D, region=region)
                m.update(subject=s, arm=arm, ablation=ab, method=f"{exp}_{arm}",
                         nominal_R=int(R), R=int(R), mask_family=fam,
                         K_retained=len(ret), selected_epoch=sel["selected_epoch"],
                         anchor=meta["anchor"], bound=str(meta["bound"]),
                         head_init=meta["head_init"])
                if region == "missing":
                    m.update(rs)
                rows.append(m)
        del prep, gt
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        el = time.time() - t0
        log(f"{arm}: {i+1}/{len(files)} {s}  ETA {el/(i+1)*(len(files)-i-1)/3600:.2f} h")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    log(f"{arm}: wrote {out_csv} ({len(rows)} rows)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, default=None)
    ap.add_argument("--ablation", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--limit-subjects", type=int, default=0)
    ap.add_argument("--include-optional", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    tasks = eval_tasks(a.include_optional)
    if a.list:
        for i, (k, arm) in enumerate(tasks):
            print(f"{i}\t{k}\t{arm}")
        return 0
    if a.task_id is not None:
        if a.task_id >= len(tasks):
            log(f"task id {a.task_id} >= {len(tasks)} -- nothing to do")
            return 0
        ab, arm = tasks[a.task_id]
    else:
        ab, arm = a.ablation, a.arm
        if not (ab and arm):
            ap.error("give --task-id, or --ablation and --arm")
    PR.seed_everything(42)
    return run(ab, arm, a.limit_subjects)


if __name__ == "__main__":
    raise SystemExit(main())
