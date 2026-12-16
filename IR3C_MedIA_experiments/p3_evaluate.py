#!/usr/bin/env python
"""
P3 (IR3C_paper_TODO.md): score one trained ablation arm on the BraTS-GLI test split.

Follows `hpc_ir3c_ablations_v2/scripts/evaluate_arm.py` (selection on validation first, then
the frozen test grid, `composition.reconstruct_arm`, `protocol.evaluate_volume`), with the
P3 differences:

* Arms are resolved through p3_train_arm, so C4_binary_mask and the `_s<seed>` aliases
  exist, and C2/C4 get the same inference-path zeroing (`install_zeroing`) they were
  trained and validated with.
* Selection = the package rule (macro val PSNR, macro SSIM >= control - 0.01, step 0 always
  a candidate) restricted to epoch <= 10 (matched budget). Two exceptions, recorded in
  selected_<arm>.json:
    - A3_direct*: no trained checkpoint passes the guardrail, and step 0 of a direct arm is
      the random initialisation (6-8 dB), not an interpolant. Score the best trained
      checkpoint on val PSNR instead (`selection=best_trained_no_guardrail`).
    - `C1_uniform_only@best`: the rule picks step 0 (= linear, exact) for C1; this tag
      scores its best trained checkpoint as a secondary row.
    - `<arm>@final` (added 2026-11-29): the last matched-budget checkpoint (epoch 10), no
      selection at all; used for C1 so the table shows what uniform-only training produces.
    - `<arm>@linguard` (added 2026-11-29): the package rule with the guardrail the paper
      documents (SSIM >= linear SSIM - 0.01) instead of control SSIM - 0.01, and no
      direct-arm override. Differs from the default only for A3_direct seed 42 (epoch 8).
* A0_ir3c (seed 42) = runs/IR3C_brats_ablation1/checkpoints/linear, same rule.
* Grid: 88 test subjects x U0..U6 x R {2,4,8,16} (R=16 out of distribution) plus the
  rejection condition R=4 U0 base, 30% burst (IR3C_SliceReject masks, unchanged).
* Every cell also scores the linear anchor x0. Gate (first subject, before the rest):
  x0 must reproduce the stored linear PSNR of ablation1 (grid) and of IR3C_SliceReject_all
  (rejection) to 1e-4 dB; for C1@rule the arm output must equal linear.

Output: runs/IR3C_MedIA_P3_ablations/eval/per_subject/<tag>/<subject>.csv, then
eval/results_<tag>.csv. Resumable per subject.

    python p3_evaluate.py --arm C2_no_positional [--limit-subjects 1]
"""
from __future__ import annotations
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3_train_arm as W                                       # noqa: E402
from p3_train_arm import (ARMS, CM, P, PR, D, DEVICE, log,     # noqa: E402
                          arm_spec, np, pd, torch, save_json)
import time                                                    # noqa: E402

sys.path.insert(0, "/path/to/IR3C/IR3C_SliceReject")
import sr_common as SR                                         # noqa: E402

PROJECT = "/path/to/IR3C"
OUT = os.path.join(PROJECT, "runs", "IR3C_MedIA_P3_ablations")
ABL1 = os.path.join(PROJECT, "runs", "IR3C_brats_ablation1")
STORED_GRID = os.path.join(ABL1, "metrics", "results_interpolation_only_linear.csv")
STORED_REJ = os.path.join(PROJECT, "runs", "IR3C_SliceReject_all", "BraTS", "metrics.csv")
MAX_EPOCH = 10
REJ = (4, "burst", 0.3)
GATE_TOL = 1e-4


def selection(tag):
    """Validation-only selection. Returns (record, checkpoint path, arm used for inference)."""
    arm, best = (tag[:-5], True) if tag.endswith("@best") else (tag, False)
    final = arm.endswith("@final")
    if final:
        arm = arm[:-6]
    linguard = arm.endswith("@linguard")
    if linguard:
        arm = arm[:-len("@linguard")]
    base, seed = W.register(arm)
    if arm == "A0_ir3c":
        csv = os.path.join(ABL1, "logs", "checkpoint_selection_linear.csv")
        root = ABL1
    else:
        ab = ARMS.ALL_ABLATIONS[arm_spec(arm)[0]]
        root = os.path.join(OUT, ab["experiment_id"])
        csv = os.path.join(root, "logs", f"checkpoint_selection_{arm}.csv")
    df = pd.read_csv(csv)
    df = df[df.epoch <= MAX_EPOCH].copy()
    cc = torch.load(P.CONTROL_CKPT, map_location="cpu", weights_only=False)
    thr = float(cc["macro_ssim"]) - 0.01
    if linguard:
        thr = float(df.linear_macro_ssim.iloc[0]) - 0.01
    df["eligible"] = (df.macro_ssim >= thr) | (df.step == 0)
    order = ["macro_psnr", "step"]
    rule = df[df.eligible].sort_values(order, ascending=[False, True]).iloc[0]
    trained = df[df.step > 0].sort_values(order, ascending=[False, True]).iloc[0]
    direct = not CM.composition_of(arm)["anchor"]
    if final:
        sel, how = df[df.epoch == MAX_EPOCH].iloc[0], "final_matched_budget"
    elif linguard:
        sel, how = rule, "package_rule_linear_guardrail"
    elif best or direct:
        sel, how = trained, "best_trained_no_guardrail"
    else:
        sel, how = rule, "package_rule"
    rec = dict(tag=tag, arm=arm, base=base, seed=seed, selection=how,
               selected_epoch=int(sel.epoch), selected_step=int(sel.step),
               selected_path=os.path.join(root, sel.path),
               selected_val_psnr=float(sel.macro_psnr), selected_val_ssim=float(sel.macro_ssim),
               rule_epoch=int(rule.epoch), rule_val_psnr=float(rule.macro_psnr),
               ssim_threshold=thr, max_epoch=MAX_EPOCH, selection_csv=csv,
               guardrail_rejected_all_trained=bool(not df[df.step > 0].eligible.any()))
    return rec, rec["selected_path"], arm


def cells():
    grid, _ = PR.eval_grid([2, 4, 8, 16], PR.FAMILIES, D)
    out = [(f"R{R}_{fam}", R, fam, list(ret)) for R, fam, ret in grid]
    return out


def rejection_cell(subject):
    R, pat, p = REJ
    keep, drop = SR.reject_mask(PR.build_mask(D, R, "U0"), subject, R, pat, p)
    return (SR.cond_key(R, pat, p), R, f"U0_{pat}{int(p * 100)}", keep)


def stored_linear():
    g = pd.read_csv(STORED_GRID)
    g = g[g.region == "missing"]
    grid = {(s, int(R), f): float(v) for s, R, f, v in
            zip(g.subject, g.nominal_R, g.mask_family, g.psnr_masked)}
    r = pd.read_csv(STORED_REJ, low_memory=False)
    r = r[(r.method == "linear") & (r.cond == SR.cond_key(*REJ))]
    return grid, dict(zip(r.subject, r.psnr.astype(float)))


def gate(rows, sg, sr, is_linear_arm):
    bad = []
    for m in rows:
        if m["region"] != "missing":
            continue
        ref = sr.get(m["subject"]) if m["cond"].startswith("R4_burst") else \
            sg.get((m["subject"], m["R"], m["mask_family"]))
        if ref is None:
            bad.append(f"{m['cond']}: no stored linear")
            continue
        if abs(m["x0_psnr_masked"] - ref) > GATE_TOL:
            bad.append(f"{m['cond']}: x0 {m['x0_psnr_masked']:.6f} vs stored {ref:.6f}")
        if is_linear_arm and abs(m["psnr_masked"] - ref) > GATE_TOL:
            bad.append(f"{m['cond']}: arm {m['psnr_masked']:.6f} != linear {ref:.6f}")
    if bad:
        raise SystemExit("GATE FAILED\n  " + "\n  ".join(bad[:20]))
    n = sum(m["region"] == "missing" for m in rows)
    log(f"gate PASSED: {n} cells, x0 == stored linear"
        + (" and arm == linear" if is_linear_arm else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="arm name, or <arm>@best / <arm>@final")
    ap.add_argument("--limit-subjects", type=int, default=0, help="smoke only")
    a = ap.parse_args()
    tag = a.arm
    rec, ckpath, arm = selection(tag)
    base = rec["base"]
    spec = arm_spec(arm)[1]
    if base == W.BINARY_ARM:
        W.install_zeroing((3, 4, 5))
    elif spec.get("zero_positional"):
        W.install_zeroing((2, 3, 4, 5))
    rec["zeroed_channels"] = list(W.HB.POSITIONAL_CHANNELS) if (
        base == W.BINARY_ARM or spec.get("zero_positional")) else []
    ev = os.path.join(OUT, "eval_smoke" if a.limit_subjects else "eval")
    psd = os.path.join(ev, "per_subject", tag)
    os.makedirs(psd, exist_ok=True)
    save_json(rec, ev, f"selected_{tag}.json")
    log(f"{tag}: {rec['selection']} -> epoch {rec['selected_epoch']} "
        f"(val {rec['selected_val_psnr']:.3f} dB / SSIM {rec['selected_val_ssim']:.4f}; "
        f"rule epoch {rec['rule_epoch']}), zeroed {rec['zeroed_channels']}")

    ck = torch.load(ckpath, map_location="cpu", weights_only=False)
    model = CM.build_arm_model(arm, ck["residual_scale"], ck.get("arch"), DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    rs_scale = float(model.residual_scale.item())

    files = PR.load_splits()["test"]
    if a.limit_subjects:
        files = files[:a.limit_subjects]
    grid = cells()
    sg, sr = stored_linear()
    is_linear_arm = rec["selected_step"] == 0 and CM.composition_of(arm)["anchor"]
    t0, n_new = time.time(), 0
    for i, f in enumerate(files):
        s = PR.subject_of(f)
        out_csv = os.path.join(psd, f"{s}.csv")
        if os.path.exists(out_csv):
            continue
        prep = PR.prepare_one(f)
        gt = prep["vol01"]
        rows = []
        for (cond, R, fam, ret) in grid + [rejection_cell(s)]:
            with torch.no_grad():
                x, x0, delta, meta = CM.reconstruct_arm(arm, model, gt, ret, D, DEVICE)
            rs = CM.residual_stats(x, x0, delta, gt, ret, D, rs_scale)
            for region in ("missing", "whole"):
                m = PR.evaluate_volume(x, gt, ret, D, region=region)
                m0 = PR.evaluate_volume(x0, gt, ret, D, region=region)
                m.update(subject=s, tag=tag, arm=arm, base_arm=base, seed=rec["seed"],
                         cond=cond, R=int(R), mask_family=fam, K_retained=len(ret),
                         max_gap=int(np.diff(ret).max()), selected_epoch=rec["selected_epoch"],
                         selection=rec["selection"], anchor=meta["anchor"],
                         bound=str(meta["bound"]), head_init=meta["head_init"],
                         x0_psnr_masked=m0["psnr_masked"], x0_ssim=m0["ssim"],
                         x0_bg_haze=m0["bg_haze"])
                if region == "missing":
                    m.update(rs)
                rows.append(m)
        if n_new == 0:
            gate(rows, sg, sr, is_linear_arm)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        n_new += 1
        del prep, gt
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        el = time.time() - t0
        log(f"{tag}: {i + 1}/{len(files)} {s}  ETA {el / n_new * (len(files) - i - 1) / 3600:.2f} h")
    if not a.limit_subjects:
        parts = [pd.read_csv(os.path.join(psd, f"{PR.subject_of(f)}.csv")) for f in files]
        res = pd.concat(parts, ignore_index=True)
        res.to_csv(os.path.join(ev, f"results_{tag}.csv"), index=False)
        log(f"{tag}: wrote results_{tag}.csv ({len(res)} rows, {len(files)} subjects)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
