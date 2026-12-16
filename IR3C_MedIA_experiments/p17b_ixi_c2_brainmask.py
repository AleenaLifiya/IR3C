"""P17b (inference only): the no-profile ablation fine-tuned on IXI-tiny, re-scored inside
the brain mask, so the cross-dataset profile check of Sec. 5 uses the same IXI protocol as
every IXI table (P17, p17_ixi_brainmask.py).

Model: runs/IR3C_MedIA_P3_C2noprof_IXI best checkpoint (frozen). Inference is IR3C's own
(P.reconstruct) with the geometry-profile channels 2-5 zeroed in build_channels_ir2, exactly
as in p3_c2_finetune.py. Grid: U0..U6 x R {2,4,8} on the frozen test masks. Each
reconstruction is scored on the head (gate: stored test PSNR, < 1e-3 dB) and inside the brain.

Output: runs/IR3C_BSPC_P17_ixi_brainmask/c2noprof/metrics.csv, STATUS.txt
"""
import os
import sys

import numpy as np
import pandas as pd

PROJECT = "/path/to/IR3C"
for _p in (os.path.join(PROJECT, "IR3C_SliceReject_all"),
           os.path.join(PROJECT, "IR3C_experiments_V2", "stage2_finetune"), PROJECT,
           os.path.join(PROJECT, "IR3C_MedIA_experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import sra_datasets as SD                                    # noqa: E402
import p17_ixi_brainmask as P17                              # noqa: E402

OUT = os.path.join(P17.OUT, "c2noprof")
CKPT = os.path.join(PROJECT, "runs", "IR3C_MedIA_P3_C2noprof_IXI",
                    "IR3C_MedIA_P3_C2noprof_IXI_best_checkpoint.pt")
STORED = os.path.join(PROJECT, "runs", "IR3C_MedIA_P3_C2noprof_IXI", "metrics",
                      "results_IR3C_IXI.csv")
ZERO = (2, 3, 4, 5)


def main():
    os.makedirs(OUT, exist_ok=True)
    ds = SD.load_dataset("IXI")
    P, D = ds.ds.P, ds.D
    model, _ = SD._ir1(CKPT)
    import ir2_components as C2
    orig = C2.build_channels_ir2

    def build_noprof(vol_hw_d, ret, D, x_linear=None):
        x6, x0, miss = orig(vol_hw_d, ret, D, x_linear=x_linear)
        x6 = np.array(x6, copy=True)
        x6[list(ZERO)] = 0
        return x6, x0, miss
    C2.build_channels_ir2 = build_noprof
    st = pd.read_csv(STORED, low_memory=False)
    st = st[st.region == "missing"]
    st = {(str(s), int(R), f): float(v) for s, R, f, v in
          zip(st.subject, st.nominal_R, st.mask_family, st.psnr_masked)}
    rows = []
    for i, (_, subj) in enumerate(ds.items):
        gt, _ = ds.load(i)
        b = P17.brain_of(subj, gt.shape, ds.axis)
        for R in (2, 4, 8):
            for fam in P17.FAMS:
                keep = [int(v) for v in ds.masks[f"R{R}_{fam}"]]
                x = np.asarray(P.reconstruct(model, gt, keep, D, SD.DEV), np.float32)
                ref = st.get((subj, R, fam), np.nan)
                for scoring, (xx, gg) in (("head", (x, gt)), ("brain", (x * b, gt * b))):
                    ev = ds.evaluate(xx, gg, keep)
                    rows.append(dict(subject=subj, method="C2_noprof_IXI", scoring=scoring,
                                     R=R, mask_family=fam, stored=ref,
                                     **{q: float(ev[q]) for q in P17.METRICS}))
                h = rows[-2]["psnr_masked"]
                if not np.isfinite(ref) or abs(h - ref) > P17.TOL:
                    raise SystemExit(f"[P17b] GATE FAILED {subj} R{R} {fam}: {h:.6f} vs {ref}")
        print(f"[P17b] {i + 1}/{len(ds.items)} {subj}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "metrics.csv"), index=False)
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
