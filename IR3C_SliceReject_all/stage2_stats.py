"""
Stage 2 — statistics for one dataset (python stage2_stats.py --dataset DS).

(1) fidelity (all datasets): per condition x method mean PSNR / SSIM / MAE with 95 % CI;
    paired IR3C (matched budget) vs every other method: mean Δ dB, 95 % CI, Wilcoxon p,
    per-subject win rate.  -> psnr_summary.csv, paired_vs_ir3c.csv
(2) IXI-tiny: VBM exactly as IR3C_SliceReject (CSF/GM/WM posteriors vs the IR3C_VBM
    reference maps, 8-mm smoothing, paired t, sign-flip max-|t| FWE p < 0.005, cluster
    >= 338 mm^3) + per-subject total tissue-volume error.  -> vbm_summary.csv,
    volumes_per_subject.csv, maps/
(3) BraTS-GLI: voxel-based INTENSITY analysis (VBA) on the 2-mm block-mean grid -- the
    same paired test applied to reconstructed vs ground-truth intensity. Not tissue VBM:
    there is no validated tissue model for FLAIR with tumours. -> vba_summary.csv, maps/
OAIZIB has no group-level voxel analysis: knees are not registered to a common template.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import sra_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=C.DATASETS)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
DS = args.dataset
OUT = C.out_dir(DS, "smoke") if args.smoke else C.out_dir(DS)
MAPS = os.path.join(OUT, "maps")
os.makedirs(MAPS, exist_ok=True)

import nibabel as nib                                        # noqa: E402
import pandas as pd                                          # noqa: E402
from scipy import stats                                      # noqa: E402

V = C.SR.V
met = pd.read_csv(os.path.join(OUT, "metrics.csv"))
man = json.load(open(os.path.join(OUT, "manifest.json")))
subjects = man["subjects"]

# ------------------------------------------------------------------ (1) fidelity
g = met.groupby(["cond", "base_R", "pattern", "p", "method"])
ps = g.agg(psnr=("psnr", "mean"), psnr_sd=("psnr", "std"), ssim=("ssim", "mean"),
           ssim_sd=("ssim", "std"), mae=("mae", "mean"), n=("psnr", "size"),
           max_gap=("max_gap", "mean"), sec=("sec", "mean")).reset_index()
ps["psnr_ci95"] = 1.96 * ps.psnr_sd / np.sqrt(ps.n)
ps["ssim_ci95"] = 1.96 * ps.ssim_sd / np.sqrt(ps.n)
ps.insert(0, "dataset", DS)
ps.to_csv(os.path.join(OUT, "psnr_summary.csv"), index=False)

pair = []
for ck, sub in met.groupby("cond"):
    w = sub.pivot(index="subject", columns="method", values="psnr")
    ws = sub.pivot(index="subject", columns="method", values="ssim")
    for m in C.METHODS:
        if m == "IR3C":
            continue
        d = (w["IR3C"] - w[m]).values
        dss = (ws["IR3C"] - ws[m]).values
        pair.append(dict(dataset=DS, cond=ck, base_R=int(sub.base_R.iloc[0]),
                         pattern=sub.pattern.iloc[0], p=float(sub.p.iloc[0]), competitor=m,
                         delta_db=d.mean(), ci95=1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                         wilcoxon_p=float(stats.wilcoxon(d).pvalue) if np.any(d) else 1.0,
                         ir3c_win_rate=float((d > 0).mean()), delta_ssim=dss.mean(),
                         n=len(d)))
pair = pd.DataFrame(pair)
pair.to_csv(os.path.join(OUT, "paired_vs_ir3c.csv"), index=False)
# IR3C vs the BEST competitor in each condition (by mean PSNR; IR3C_full excluded)
best = (ps[~ps.method.isin(["IR3C", "IR3C_full"])].sort_values("psnr")
        .groupby("cond").tail(1)[["cond", "method", "psnr"]]
        .rename(columns={"method": "best_competitor", "psnr": "best_competitor_psnr"}))
bc = best.merge(pair, left_on=["cond", "best_competitor"], right_on=["cond", "competitor"])
bc.to_csv(os.path.join(OUT, "ir3c_vs_best_competitor.csv"), index=False)
print(f"[stage2:{DS}] fidelity tables written", flush=True)
print(bc[["cond", "best_competitor", "delta_db", "ci95", "ir3c_win_rate",
          "wilcoxon_p"]].to_string(index=False), flush=True)


# ------------------------------------------------------------------ helpers
def load_key(folder, key):
    return np.stack([np.load(os.path.join(OUT, folder, f"{s}.npz"))[key] for s in subjects])


# ------------------------------------------------------------------ (2) IXI VBM
if DS == "IXI":
    vman = json.load(open(os.path.join(V.OUT, "seg", "manifest.json")))
    ridx = [vman["subjects"].index(s) for s in subjects]    # reference rows, by subject
    aff, zooms = np.array(vman["affine"]), vman["zooms"]
    vox_ml = float(np.prod(zooms)) / 1000
    ref_all = np.load(os.path.join(V.OUT, "seg", "reference.npz"))["prob"][ridx].astype(np.float32)
    ref = {}
    for tissue in V.TISSUES:
        t = V.TISSUES.index(tissue)
        r = ref_all[:, t]
        rs = V.smooth_stack(r, zooms)
        ref[tissue] = (r.sum((1, 2, 3)) * vox_ml, rs, rs.mean(0) > 0.2)
    rows, vols = [], []
    for ck in man["conditions"]:
        r0 = met[met.cond == ck].iloc[0]
        for m in C.METHODS:
            x_all = load_key("seg", f"{ck}__{m}").astype(np.float32)
            for tissue in V.TISSUES:
                t = V.TISSUES.index(tissue)
                x = x_all[:, t]
                xv = x.sum((1, 2, 3)) * vox_ml
                rv, rs, amask = ref[tissue]
                dv = xv - rv
                for s, a, b in zip(subjects, xv, rv):
                    vols.append(dict(tissue=tissue, cond=ck, method=m, subject=s,
                                     vol_ml=a, ref_ml=b, err_ml=a - b))
                if tissue == "CSF":     # CSF: volume only, as in IR3C_SliceReject
                    rows.append(dict(tissue=tissue, cond=ck, base_R=int(r0.base_R),
                                     pattern=r0.pattern, p=float(r0.p), method=m,
                                     vol_bias_ml=dv.mean(), vol_err_sd_ml=dv.std(ddof=1),
                                     vol_mae_ml=np.abs(dv).mean(),
                                     vol_r=float(np.corrcoef(xv, rv)[0, 1])))
                    continue
                tmap, thr, smy = V.vbm_paired_test(rs, V.smooth_stack(x, zooms), amask,
                                                   f"SRA_{tissue}_{ck}_{m}", zooms)
                nib.save(nib.Nifti1Image(thr, aff),
                         os.path.join(MAPS, f"tthr_{tissue}_{ck}__{m}.nii.gz"))
                rows.append(dict(tissue=tissue, cond=ck, base_R=int(r0.base_R),
                                 pattern=r0.pattern, p=float(r0.p), method=m,
                                 vol_bias_ml=dv.mean(), vol_err_sd_ml=dv.std(ddof=1),
                                 vol_mae_ml=np.abs(dv).mean(),
                                 vol_r=float(np.corrcoef(xv, rv)[0, 1]), **smy))
            z = [r for r in rows if r["cond"] == ck and r["method"] == m and r["tissue"] == "GM"][0]
            print(f"[stage2:IXI] {ck:>14} {m:>13}: GM sig {100 * z['sig_frac_of_mask']:5.1f}%  "
                  f"eff {z['mean_abs_dprob']:.4f}  bias {z['vol_bias_ml']:+6.2f} mL", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "vbm_summary.csv"), index=False)
    pd.DataFrame(vols).to_csv(os.path.join(OUT, "volumes_per_subject.csv"), index=False)

# ------------------------------------------------------------------ (3) BraTS VBA
if DS == "BraTS":
    from ldm.data import brats_preprocessing_fidelity as F
    import sra_datasets as SD
    g0 = nib.load(os.path.join(OUT, "nifti", "GT", f"{subjects[0]}.nii.gz"))
    # the GT NIfTI already carries the depth-crop shift; the 2-mm grid = 2x2x2 block means
    S = np.diag([2.0, 2.0, 2.0, 1.0])
    S[:3, 3] = 0.5
    aff2 = g0.affine @ S
    assert int(F.THROUGH_PLANE_AXIS) == 2, "BraTS VBA assumes the through-plane axis is z"
    zooms = (2.0, 2.0, 2.0)
    gt = load_key("vba", "GT").astype(np.float32)
    gts = V.smooth_stack(gt, zooms)
    amask = gt.mean(0) > 0.05            # voxels inside the brain for most subjects
    rows = []
    for ck in man["conditions"]:
        r0 = met[met.cond == ck].iloc[0]
        for m in C.METHODS:
            x = load_key("vba", f"{ck}__{m}").astype(np.float32)
            tmap, thr, smy = V.vbm_paired_test(gts, V.smooth_stack(x, zooms), amask,
                                               f"SRA_BraTS_{ck}_{m}", zooms)
            nib.save(nib.Nifti1Image(thr, aff2),
                     os.path.join(MAPS, f"tthr_INT_{ck}__{m}.nii.gz"))
            smy["mean_abs_dint"] = smy.pop("mean_abs_dprob")
            d = (x - gt)[:, amask]
            rows.append(dict(cond=ck, base_R=int(r0.base_R), pattern=r0.pattern,
                             p=float(r0.p), method=m, mean_bias_int=float(d.mean()),
                             per_scan_abs_err=float(np.abs(d).mean()), **smy))
            print(f"[stage2:BraTS] {ck:>14} {m:>13}: sig {100 * smy['sig_frac_of_mask']:5.1f}%  "
                  f"|Δint| {smy['mean_abs_dint']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "vba_summary.csv"), index=False)

print(f"[stage2:{DS}] done", flush=True)
