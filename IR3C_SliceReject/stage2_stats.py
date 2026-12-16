"""
Stage 2 — statistics.

(1) image fidelity: per condition x method, mean PSNR/SSIM with 95 % CI; paired IR3C vs
    each competitor (mean Δ, 95 % CI, Wilcoxon p, per-subject win rate)
(2) anatomy (VBM, as IR3C_VBM): per condition x method x {GM, WM}, paired t vs the
    reference tissue maps, sign-flip max-|t| FWE p<0.005, cluster >= 338 mm^3; plus the
    per-subject total tissue volume bias.
Writes psnr_summary.csv, paired_vs_ir3c.csv, vbm_summary.csv, volumes.csv, maps/*.nii.gz
"""
from __future__ import annotations

import json
import os

import numpy as np

import sr_common as C
V = C.V
import nibabel as nib                                        # noqa: E402
import pandas as pd                                          # noqa: E402
from scipy import stats                                      # noqa: E402

OUT = C.OUT
MAPS = os.path.join(OUT, "maps")
os.makedirs(MAPS, exist_ok=True)
met = pd.read_csv(os.path.join(OUT, "metrics.csv"))
man = json.load(open(os.path.join(OUT, "manifest.json")))
vman = json.load(open(os.path.join(V.OUT, "seg", "manifest.json")))
aff, zooms = np.array(vman["affine"]), vman["zooms"]
vox_ml = float(np.prod(zooms)) / 1000
assert man["subjects"] == vman["subjects"], "subject order differs from IR3C_VBM reference"

# ------------------------------------------------------------------ (1) fidelity
g = met.groupby(["cond", "base_R", "pattern", "p", "method"])
ps = g.agg(psnr=("psnr", "mean"), psnr_sd=("psnr", "std"), ssim=("ssim", "mean"),
           n=("psnr", "size"), max_gap=("max_gap", "mean")).reset_index()
ps["psnr_ci95"] = 1.96 * ps.psnr_sd / np.sqrt(ps.n)
ps.to_csv(os.path.join(OUT, "psnr_summary.csv"), index=False)

pair = []
for ck, sub in met.groupby("cond"):
    w = sub.pivot(index="subject", columns="method", values="psnr")
    for m in C.METHODS:
        if m == "IR3C":
            continue
        d = (w["IR3C"] - w[m]).values
        pair.append(dict(cond=ck, base_R=int(sub.base_R.iloc[0]), pattern=sub.pattern.iloc[0],
                         p=float(sub.p.iloc[0]), competitor=m, delta_db=d.mean(),
                         ci95=1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                         wilcoxon_p=float(stats.wilcoxon(d).pvalue) if np.any(d) else 1.0,
                         ir3c_win_rate=float((d > 0).mean())))
pd.DataFrame(pair).to_csv(os.path.join(OUT, "paired_vs_ir3c.csv"), index=False)
print("[stage2] fidelity tables written", flush=True)

# ------------------------------------------------------------------ (2) anatomy
rows, vols = [], []
for t_i, tissue in enumerate(["GM", "WM"]):
    t = V.TISSUES.index(tissue)
    ref_raw = np.load(os.path.join(V.OUT, "seg", "reference.npz"))["prob"][:, t].astype(np.float32)
    ref_vol = ref_raw.sum((1, 2, 3)) * vox_ml
    ref_s = V.smooth_stack(ref_raw, zooms)
    amask = ref_s.mean(0) > 0.2
    for ck in man["conditions"]:
        for m in C.METHODS:
            x_raw = np.load(os.path.join(OUT, "seg", f"{ck}__{m}.npz"))["prob"][:, t]
            x_raw = x_raw.astype(np.float32)
            xv = x_raw.sum((1, 2, 3)) * vox_ml
            tmap, thr, s = V.vbm_paired_test(ref_s, V.smooth_stack(x_raw, zooms), amask,
                                             f"SR_{tissue}_{ck}_{m}", zooms)
            nib.save(nib.Nifti1Image(thr, aff), os.path.join(MAPS, f"tthr_{tissue}_{ck}__{m}.nii.gz"))
            dv = xv - ref_vol
            r = met[met.cond == ck].iloc[0]
            rows.append(dict(tissue=tissue, cond=ck, base_R=int(r.base_R), pattern=r.pattern,
                             p=float(r.p), method=m, vol_bias_ml=dv.mean(),
                             vol_bias_ci95=1.96 * dv.std(ddof=1) / np.sqrt(len(dv)),
                             vol_r=float(np.corrcoef(xv, ref_vol)[0, 1]), **s))
            print(f"[stage2] {tissue} {ck:>16} {m:>13}: sig {100 * s['sig_frac_of_mask']:5.1f}%"
                  f"  eff {s['mean_abs_dprob']:.4f}  bias {dv.mean():+6.2f} mL", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "vbm_summary.csv"), index=False)
print("[stage2] done", flush=True)
