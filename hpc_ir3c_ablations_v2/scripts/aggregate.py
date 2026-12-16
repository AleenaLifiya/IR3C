#!/usr/bin/env python
"""
Tables and paired statistics for every ablation that has results.

    python scripts/aggregate.py

Conventions, all inherited from the source experiment and all mandatory:

  * mean +/- sd is taken ACROSS TEST VOLUMES -- a per-subject mean over the selected cells
    is computed first, then the statistics over subjects. Never over cells or slices.
  * R=16 is reported in its OWN table and always labelled out of distribution.
  * paired comparisons are per-cell against the CONTROL arm on the identical
    (subject, factor, family) cells, with win rate, Cohen's d_z, Wilcoxon signed-rank and
    Holm correction.
  * interpretation is BY EFFECT SIZE, against the measured noise floor d_z = 0.065. Over
    this grid a p-value carries no information: two arms whose inputs agree to one float32
    ulp still reach p_Holm = 0.00088.
"""
from __future__ import annotations
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import *                                       # noqa: E402,F403

METRICS = ["psnr_masked", "ssim", "mae", "nmse"]
FLOOR_DZ = 0.065


def band(dz):
    a = abs(float(dz)) if np.isfinite(dz) else 0.0
    if a < 0.2:
        return "indistinguishable from the noise floor"
    if a < 0.66:
        return "weak -- report, do not build a claim on it"
    return "a real difference"


def subject_means(df, region, strides, families):
    d = df[(df.region == region) & (df.nominal_R.isin(strides))
           & (df.mask_family.isin(families))]
    if d.empty:
        return pd.DataFrame()
    per = d.groupby(["arm", "subject"], as_index=False)[METRICS].mean()
    rows = []
    for arm, g in per.groupby("arm"):
        r = dict(arm=arm, n_subjects=int(g.subject.nunique()),
                 n_cells=int(len(d[d.arm == arm])))
        for m in METRICS:
            v = g[m].to_numpy(float)
            v = v[np.isfinite(v)]
            r[f"{m}_mean"] = float(v.mean()) if v.size else np.nan
            r[f"{m}_sd"] = float(v.std(ddof=1)) if v.size > 1 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def paired(df, control, region="missing", grid="R2-8", metric="psnr_masked"):
    from scipy import stats
    d = df[df.region == region]
    d = d[d.nominal_R.isin([2, 4, 8])] if grid == "R2-8" else d[d.nominal_R == 16]
    piv = d.pivot_table(index=["subject", "nominal_R", "mask_family"],
                        columns="arm", values=metric).dropna()
    if control not in piv.columns:
        return pd.DataFrame()
    rows = []
    for arm in [c for c in piv.columns if c != control]:
        x, y = piv[arm].to_numpy(float), piv[control].to_numpy(float)
        dl = x - y
        if np.allclose(dl, 0):
            st, p = 0.0, 1.0
        else:
            st, p = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        sd = dl.std(ddof=1)
        dz = float(dl.mean() / sd) if sd > 0 else np.nan
        rows.append(dict(metric=metric, grid=grid, arm=arm, control=control,
                         n_pairs=len(dl), mean_diff=float(dl.mean()),
                         median_diff=float(np.median(dl)),
                         win_rate=float((dl > 0).mean()), cohens_dz=dz,
                         dz_band=band(dz), above_noise_floor=bool(abs(dz) > FLOOR_DZ),
                         wilcoxon_stat=float(st), p_raw=float(p)))
    o = pd.DataFrame(rows)
    if len(o):
        o = o.sort_values("p_raw").reset_index(drop=True)
        adj, prev, n = [], 0.0, len(o)
        for i, p in enumerate(o.p_raw):
            v = min(1.0, max(prev, (n - i) * p))
            adj.append(v)
            prev = v
        o["p_holm"] = adj
    return o


def main():
    any_done = False
    for ab_key, ab in ARMS.ALL_ABLATIONS.items():
        exp = ab["experiment_id"]
        metdir = os.path.join(P.OUT_ROOT, exp, "metrics")
        fs = sorted(glob.glob(os.path.join(metdir, "results_*.csv")))
        fs = [f for f in fs if "all_arms" not in os.path.basename(f)]
        if not fs:
            log(f"[{ab_key}] no results yet -- skipped")
            continue
        any_done = True
        df = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
        if "nominal_R" not in df.columns:
            df["nominal_R"] = df["R"]
        tab = out_dir(exp, "tables")
        df.to_csv(os.path.join(metdir, "results_per_volume_all_arms.csv"), index=False)
        fams = sorted(df.mask_family.unique())

        for region in ("missing", "whole"):
            for tag, strides in (("R2-8", [2, 4, 8]), ("R2", [2]), ("R4", [4]),
                                 ("R8", [8]), ("R16_OOD", [16])):
                t = subject_means(df, region, strides, fams)
                if t.empty:
                    continue
                t.insert(0, "ablation", ab_key)
                t.insert(1, "region", region)
                t.insert(2, "factors", ",".join(f"1x1x{s}" for s in strides))
                t.to_csv(os.path.join(tab, f"{ab_key}_{region}_{tag}.csv"), index=False)

        frames = []
        for m in METRICS:
            for g in ("R2-8", "R16_OOD"):
                s = paired(df, ab["control"], "missing", g, m)
                if len(s):
                    frames.append(s)
        if frames:
            st = pd.concat(frames, ignore_index=True)
            st.insert(0, "ablation", ab_key)
            st.to_csv(os.path.join(metdir, "paired_vs_control.csv"), index=False)
            sub = st[(st.metric == "psnr_masked") & (st.grid == "R2-8")]
            log(f"\n[{ab_key}] paired vs {ab['control']}, PSNR, 1x1x2/4/8:")
            for _, r in sub.iterrows():
                log(f"   {r['arm']:18s} dPSNR {r['mean_diff']:+7.3f}  "
                    f"win {100*r['win_rate']:5.1f}%  d_z {r['cohens_dz']:+6.3f}  "
                    f"-> {r['dz_band']}")

        # C's headline is the WIDENING of the gap across the three reporting slices
        if ab_key == "C":
            rows = []
            for name, sl in (("(i) in-distribution uniform", (["U0"], [2, 4, 8])),
                             ("(ii) non-uniform", ([f"U{i}" for i in range(1, 7)], [2, 4, 8])),
                             ("(iii) R=16 OOD", (fams, [16]))):
                famsel, strd = sl
                d = df[(df.region == "missing") & (df.nominal_R.isin(strd))
                       & (df.mask_family.isin(famsel))]
                if d.empty:
                    continue
                per = d.groupby(["arm", "subject"], as_index=False)["psnr_masked"].mean()
                mu = per.groupby("arm").psnr_masked.mean()
                if ab["control"] not in mu.index:
                    continue
                for arm in mu.index:
                    if arm == ab["control"]:
                        continue
                    rows.append(dict(slice=name, arm=arm,
                                     gap_vs_control_db=float(mu[ab["control"]] - mu[arm])))
            if rows:
                gp = pd.DataFrame(rows)
                gp.to_csv(os.path.join(tab, "C_gap_by_slice.csv"), index=False)
                log("\n[C] gap vs control by reporting slice (the headline):")
                for _, r in gp.iterrows():
                    log(f"   {r['slice']:30s} {r['arm']:18s} {r['gap_vs_control_db']:+.3f} dB")
        log(f"[{ab_key}] tables written to {tab}")

    if not any_done:
        log("nothing to aggregate yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
