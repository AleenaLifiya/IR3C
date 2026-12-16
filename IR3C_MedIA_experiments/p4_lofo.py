#!/usr/bin/env python
"""
P4 (IR3C_paper_TODO.md): leave-one-family-out training for Table 11.

One IR3C model per irregular family U1..U6 (`LOFO_U<k>`), trained through the P3 wrapper at
the matched budget (epochs 1-10 of the 25-epoch schedule, step 12,510) from the shared seed-42
initialisation. Runtime patches only; `hpc_ir3c_ablations_v2/` and the P3 run are not edited.
Outputs go to IR3C_HPC_OUT (runs/IR3C_MedIA_P4_lofo).

What changes relative to A0_ir3c, and nothing else:

1. TRAINING MASKS. The held-out family is removed from the non-uniform draw. U0 keeps its 50 %,
   and the five remaining families share the other 50 %.
2. VALIDATION. The held-out family is removed from the validation cells, so it cannot
   influence checkpoint selection.
3. SELECTION. The P3 rule (max macro val PSNR, macro SSIM >= control - 0.01, step 0 always a
   candidate, epoch <= 10), with the control SSIM recomputed on the same retained cells from
   the control's stored per-cell validation file.

Test scoring is `p3_evaluate.main` unchanged: 88 subjects x U0..U6 x R {2,4,8,16} + the R=4
30 % burst rejection cell, with its gate against the stored linear PSNR.

    IR3C_HPC_OUT=runs/IR3C_MedIA_P4_lofo python p4_lofo.py --family U4 --stage gates
    IR3C_HPC_OUT=runs/IR3C_MedIA_P4_lofo python p4_lofo.py --family U4 --stage train
    IR3C_HPC_OUT=runs/IR3C_MedIA_P4_lofo python p4_lofo.py --family U4 --stage eval
"""
from __future__ import annotations
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
assert os.environ.get("IR3C_HPC_OUT"), "set IR3C_HPC_OUT (P4 never writes to the package)"
import p3_evaluate as E                                        # noqa: E402
import p3_train_arm as W                                       # noqa: E402
from p3_train_arm import (ARMS, C, CM, HB, P, PR, TA, log,     # noqa: E402
                          np, pd, save_json, torch)

FAMILIES = ["U1", "U2", "U3", "U4", "U5", "U6"]
CONTROL_DETAIL = os.path.join(E.ABL1, "logs", "validation_detail_linear_epoch{:03d}.csv")
E.OUT = P.OUT_ROOT


def arm_name(fam):
    return f"LOFO_{fam}"


def register(fam):
    arm = arm_name(fam)
    ARMS.C_ARMS[arm] = dict(
        uniform_prob=0.5, zero_positional=False, strides=[2, 4, 8],
        stride_weights=[0.30, 0.35, 0.35], reused=False, control=False, held_out=fam,
        description=f"IR3C trained and validated without family {fam} (P4).",
        declared_keys=["held_out_family"])
    if arm not in ARMS.C_TRAIN_ARMS:
        ARMS.C_TRAIN_ARMS.append(arm)
    return arm


def install_holdout(fam):
    """Remove `fam` from the training draw and from the validation cells."""
    masks = C.M
    full = list(masks.NONUNIFORM_FAMILIES)
    kept = [f for f in full if f != fam]
    assert len(kept) == 5, (full, fam)
    orig_draw = HB.sample_mask_for_arm

    def draw(D_, rng, strides, weights, uniform_prob):
        masks.NONUNIFORM_FAMILIES = kept
        try:
            ret, meta = orig_draw(D_, rng, strides, weights, uniform_prob)
        finally:
            masks.NONUNIFORM_FAMILIES = full
        assert meta["mask_family"] != fam
        return ret, meta
    HB.sample_mask_for_arm = draw

    orig_validate = TA.validate

    def validate(arm, model, val_preps, val_matrix, cfg, device):
        cells = [c for c in val_matrix if c[1] != fam]
        assert len(cells) == len(val_matrix) - 3, "one family x three factors must be removed"
        return orig_validate(arm, model, val_preps, cells, cfg, device)
    TA.validate = validate


def control_ssim(fam):
    """Control macro SSIM on the retained cells; the full-grid value must match the checkpoint."""
    cc = torch.load(P.CONTROL_CKPT, map_location="cpu", weights_only=False)
    d = pd.read_csv(CONTROL_DETAIL.format(int(cc["epoch"])))
    d = d[np.isfinite(d.psnr_masked)]
    full = float(d.ssim.mean())
    assert abs(full - float(cc["macro_ssim"])) < 1e-6, (full, cc["macro_ssim"])
    kept = d[d.mask_family != fam]
    assert fam not in set(kept.mask_family) and len(d) - len(kept) == 18, len(d) - len(kept)
    return float(kept.ssim.mean()), full, int(cc["epoch"])


def selection(tag):
    """The P3 rule on the retained validation cells."""
    base, seed = W.register(tag)
    fam = ARMS.C_ARMS[tag]["held_out"]
    ab = ARMS.ALL_ABLATIONS["C"]
    root = os.path.join(E.OUT, ab["experiment_id"])
    csv = os.path.join(root, "logs", f"checkpoint_selection_{tag}.csv")
    df = pd.read_csv(csv)
    df = df[df.epoch <= E.MAX_EPOCH].copy()
    ref, ref_full, ctrl_epoch = control_ssim(fam)
    thr = ref - 0.01
    df["eligible"] = (df.macro_ssim >= thr) | (df.step == 0)
    order = ["macro_psnr", "step"]
    sel = df[df.eligible].sort_values(order, ascending=[False, True]).iloc[0]
    rec = dict(tag=tag, arm=tag, base=base, seed=seed, held_out=fam, selection="p3_rule_lofo",
               selected_epoch=int(sel.epoch), selected_step=int(sel.step),
               selected_path=os.path.join(root, sel.path),
               selected_val_psnr=float(sel.macro_psnr), selected_val_ssim=float(sel.macro_ssim),
               rule_epoch=int(sel.epoch), rule_val_psnr=float(sel.macro_psnr),
               ssim_threshold=thr, control_ssim_retained=ref, control_ssim_full=ref_full,
               control_epoch=ctrl_epoch, max_epoch=E.MAX_EPOCH, selection_csv=csv,
               guardrail_rejected_all_trained=bool(not df[df.step > 0].eligible.any()))
    return rec, rec["selected_path"], tag


def gates(fam):
    """Checks that need no GPU; run before any training."""
    rng = np.random.RandomState(0)
    seen = {}
    for _ in range(20000):
        _, m = HB.sample_mask_for_arm(PR.DEPTH, rng, [2, 4, 8], [0.30, 0.35, 0.35], 0.5)
        seen[m["mask_family"]] = seen.get(m["mask_family"], 0) + 1
    assert fam not in seen and set(seen) == ({"U0"} | set(FAMILIES)) - {fam}, seen
    assert abs(seen["U0"] / 20000 - 0.5) < 0.02, seen
    assert list(C.M.NONUNIFORM_FAMILIES) == FAMILIES, "family list must be restored"
    grid, _ = PR.eval_grid([2, 4, 8], PR.FAMILIES, PR.DEPTH)
    assert len(grid) == 21 and sum(c[1] == fam for c in grid) == 3
    ref, full, ep = control_ssim(fam)
    log(f"gates PASSED ({fam}): draw {dict(sorted(seen.items()))}; 18/21 validation cells; "
        f"control epoch {ep} SSIM full {full:.4f}, retained {ref:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--stage", required=True, choices=["gates", "train", "eval"])
    ap.add_argument("--stop-epoch", type=int, default=10)
    ap.add_argument("--limit-train", type=int, default=0, help="smoke only")
    ap.add_argument("--limit-subjects", type=int, default=0, help="smoke only")
    a = ap.parse_args()
    arm = register(a.family)
    if a.stage == "eval":
        E.selection = selection
        sys.argv = ["p3_evaluate.py", "--arm", arm]
        if a.limit_subjects:
            sys.argv += ["--limit-subjects", str(a.limit_subjects)]
        return E.main()
    install_holdout(a.family)
    gates(a.family)
    if a.stage == "gates":
        return 0
    save_json(dict(arm=arm, held_out=a.family, stop_epoch=a.stop_epoch,
                   limit_train=a.limit_train), P.OUT_ROOT, "config", f"{arm}.json")
    PR.seed_everything(42)
    return TA.train(arm, a.stop_epoch, False, a.limit_train)


if __name__ == "__main__":
    raise SystemExit(main())
