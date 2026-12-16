"""
ir3c_ablations_v2/reporting_v2a.py
==================================
Tables, figures and paired statistics for Ablation A.

The statistical rules are ablation 1's and are mandatory (`IR3C_ablations_V2.md` §8):
paired per-cell differences against the CONTROL arm, win rate, Cohen's `d_z`, Wilcoxon
signed-rank and Holm correction across the family of comparisons -- and **interpretation by
effect size, not by p-value**, against the measured noise floor `d_z = 0.065` at
`p_Holm = 0.00088` over this 1848-cell grid.

Every number is generated from the source per-volume CSVs. Nothing is hand-typed.
"""
from __future__ import annotations
import os

import numpy as np
import pandas as pd

from .arms import ARMS, CONTROL, CONTRASTS, NOISE_FLOOR

KEY = ["subject", "nominal_R", "mask_family"]
METRICS = ["psnr_masked", "ssim", "mae", "nmse", "psnr_unmasked", "ssim_B_brain_bbox",
           "bg_haze"]
TABLE_METRICS = ["psnr_masked", "ssim", "mae", "nmse"]
ARM_ORDER = ["A0_ir3c", "A1_unbounded", "A2_nonzero_init", "A3_direct"]

LABEL = {"psnr_masked": "PSNR (dB)", "ssim": "SSIM", "mae": "MAE", "nmse": "NMSE",
         "psnr_unmasked": "PSNR$_{\\mathrm{whole}}$ (dB)",
         "ssim_B_brain_bbox": "SSIM$_{\\mathrm{bbox}}$", "bg_haze": "BG haze"}
ARROW = {"psnr_masked": r"$\uparrow$", "ssim": r"$\uparrow$", "mae": r"$\downarrow$",
         "nmse": r"$\downarrow$", "psnr_unmasked": r"$\uparrow$",
         "ssim_B_brain_bbox": r"$\uparrow$", "bg_haze": r"$\downarrow$"}
FMT = {"psnr_masked": "{:.3f}", "ssim": "{:.4f}", "mae": "{:.5f}", "nmse": "{:.5f}",
       "psnr_unmasked": "{:.3f}", "ssim_B_brain_bbox": "{:.4f}", "bg_haze": "{:.6f}"}

ARM_TEX = {"A0_ir3c": r"\texttt{A0\_ir3c} (IR3C, control)",
           "A1_unbounded": r"\texttt{A1\_unbounded}",
           "A2_nonzero_init": r"\texttt{A2\_nonzero\_init}",
           "A3_direct": r"\texttt{A3\_direct}"}


def esc(s):
    return str(s).replace("_", r"\_")


def read_all(run_dir):
    """Every arm's per-volume test CSV, concatenated."""
    import glob
    frames = []
    for f in sorted(glob.glob(os.path.join(run_dir, "metrics", "results_*.csv"))):
        if os.path.basename(f) == "results_per_volume_all_arms.csv":
            continue              # this function's OWN output; re-reading it duplicates rows
        d = pd.read_csv(f, low_memory=False)
        d["source_file"] = os.path.relpath(f, run_dir)
        frames.append(d)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True, sort=False)
    if "nominal_R" not in df.columns and "R" in df.columns:
        df["nominal_R"] = df["R"]
    return df


def subject_means(df, region="missing", strides=(2, 4, 8), families=None,
                  metrics=None):
    """Per-subject mean over the selected cells, then mean/sd/median/CI over SUBJECTS."""
    metrics = [m for m in (metrics or METRICS) if m in df.columns]
    d = df[(df.region == region) & (df.nominal_R.isin(list(strides)))]
    if families is not None:
        d = d[d.mask_family.isin(list(families))]
    if d.empty:
        return pd.DataFrame()
    per = d.groupby(["arm", "subject"], as_index=False)[metrics].mean()
    rows = []
    for arm, g in per.groupby("arm"):
        r = dict(arm=arm, n_subjects=int(g.subject.nunique()),
                 n_cells=int(len(d[d.arm == arm])))
        for m in metrics:
            v = g[m].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            sd = float(v.std(ddof=1)) if v.size > 1 else float("nan")
            r[f"{m}_mean"] = float(v.mean()) if v.size else float("nan")
            r[f"{m}_sd"] = sd
            r[f"{m}_median"] = float(np.median(v)) if v.size else float("nan")
            hw = 1.96 * sd / np.sqrt(v.size) if v.size > 1 else float("nan")
            r[f"{m}_ci95_lo"] = r[f"{m}_mean"] - hw
            r[f"{m}_ci95_hi"] = r[f"{m}_mean"] + hw
        rows.append(r)
    out = pd.DataFrame(rows)
    out["_o"] = out.arm.map({a: i for i, a in enumerate(ARM_ORDER)}).fillna(99)
    return out.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def dz_band(dz):
    a = abs(float(dz)) if np.isfinite(dz) else 0.0
    if a < 0.2:
        return "indistinguishable from the noise floor"
    if a < 0.66:
        return "weak -- report, do not build a claim on it"
    return "a real difference"


def paired_vs_control(df, metric="psnr_masked", grid="R2-8", region="missing",
                      control=CONTROL):
    """Paired per-cell differences of every arm against the control, on the SAME
    (subject, R, family) cells. Holm correction over the family of comparisons."""
    from scipy import stats
    d = df[df.region == region]
    d = d[d.nominal_R.isin([2, 4, 8])] if grid == "R2-8" else d[d.nominal_R == 16]
    piv = d.pivot_table(index=KEY, columns="arm", values=metric).dropna()
    if control not in piv.columns:
        return pd.DataFrame()
    rows = []
    for arm in [a for a in ARM_ORDER if a in piv.columns and a != control]:
        x = piv[arm].to_numpy(float)
        y = piv[control].to_numpy(float)
        dlt = x - y
        if np.allclose(dlt, 0):
            stat, p = 0.0, 1.0
        else:
            stat, p = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        sd = dlt.std(ddof=1)
        dz = float(dlt.mean() / sd) if sd > 0 else float("nan")
        rows.append(dict(metric=metric, grid=grid, region=region, arm=arm,
                         control=control, n_pairs=int(len(dlt)),
                         mean_diff=float(dlt.mean()), std_diff=float(sd),
                         median_diff=float(np.median(dlt)),
                         win_rate_arm=float((dlt > 0).mean()),
                         n_identical_cells=int((dlt == 0).sum()),
                         cohens_dz=dz, wilcoxon_stat=float(stat), p_raw=float(p)))
    out = pd.DataFrame(rows)
    if len(out):
        o = out.sort_values("p_raw").reset_index(drop=True)
        n = len(o)
        adj, prev = [], 0.0
        for i, p in enumerate(o.p_raw):
            v = min(1.0, max(prev, (n - i) * p))
            adj.append(v)
            prev = v
        o["p_holm"] = adj
        o["significant_holm_0.05"] = o.p_holm < 0.05
        o["dz_band"] = o.cohens_dz.map(dz_band)
        o["noise_floor_dz"] = NOISE_FLOOR["d_z"]
        o["above_noise_floor"] = o.cohens_dz.abs() > NOISE_FLOOR["d_z"]
        out = o
    return out


def paired_contrasts(df, metric="psnr_masked", grid="R2-8", region="missing"):
    """The four declared contrasts of §3.3, each with its clean/confounded label."""
    from scipy import stats
    d = df[df.region == region]
    d = d[d.nominal_R.isin([2, 4, 8])] if grid == "R2-8" else d[d.nominal_R == 16]
    piv = d.pivot_table(index=KEY, columns="arm", values=metric).dropna()
    rows = []
    for c in CONTRASTS:
        a, b = c["pair"]
        if a not in piv.columns or b not in piv.columns:
            continue
        x, y = piv[a].to_numpy(float), piv[b].to_numpy(float)
        dlt = x - y
        if np.allclose(dlt, 0):
            stat, p = 0.0, 1.0
        else:
            stat, p = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        sd = dlt.std(ddof=1)
        dz = float(dlt.mean() / sd) if sd > 0 else float("nan")
        rows.append(dict(metric=metric, grid=grid, region=region, contrast=f"{a} - {b}",
                         isolates=c["isolates"], clean=bool(c["clean"]), note=c["note"],
                         n_pairs=int(len(dlt)), mean_diff=float(dlt.mean()),
                         std_diff=float(sd), median_diff=float(np.median(dlt)),
                         win_rate_first=float((dlt > 0).mean()), cohens_dz=dz,
                         dz_band=dz_band(dz), wilcoxon_stat=float(stat), p_raw=float(p)))
    out = pd.DataFrame(rows)
    if len(out):
        o = out.sort_values("p_raw").reset_index(drop=True)
        n = len(o)
        adj, prev = [], 0.0
        for i, p in enumerate(o.p_raw):
            v = min(1.0, max(prev, (n - i) * p))
            adj.append(v)
            prev = v
        o["p_holm"] = adj
        out = o
    return out


def training_behaviour(run_dir, arms=ARM_ORDER, control=CONTROL, abl1_run=None):
    """Validation PSNR vs epoch for every arm (including epoch 0) plus the
    'warm-start value of the anchor': epochs to reach the control's epoch-5 PSNR."""
    frames = []
    for arm in arms:
        f = os.path.join(run_dir, "logs", f"training_log_{arm}.csv")
        if os.path.exists(f):
            h = pd.read_csv(f).sort_values("epoch")
            h["arm"] = arm
            frames.append(h)
        elif arm == control and abl1_run:
            f2 = os.path.join(abl1_run, "logs",
                              "IR3C_brats_ablation1_training_log_linear.csv")
            if os.path.exists(f2):
                h = pd.read_csv(f2).sort_values("epoch")
                h["arm"] = control
                h["source"] = os.path.relpath(f2, os.path.dirname(abl1_run))
                frames.append(h)
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    curves = pd.concat(frames, ignore_index=True, sort=False)
    ctrl = curves[curves.arm == control]
    target = float(ctrl[ctrl.epoch == 5].macro_psnr.iloc[0]) if len(
        ctrl[ctrl.epoch == 5]) else float("nan")
    rows = []
    for arm, g in curves.groupby("arm"):
        g = g.sort_values("epoch")
        reach = g[g.macro_psnr >= target]
        rows.append(dict(
            arm=arm,
            epoch0_val_psnr=float(g[g.epoch == 0].macro_psnr.iloc[0])
            if len(g[g.epoch == 0]) else float("nan"),
            x0_val_psnr=float(g.x0_macro_psnr.iloc[-1]) if "x0_macro_psnr" in g else np.nan,
            epochs_done=int(g.epoch.max()),
            best_epoch=int(g.loc[g.macro_psnr.idxmax(), "epoch"]),
            best_val_psnr=float(g.macro_psnr.max()),
            final_val_psnr=float(g[g.epoch == g.epoch.max()].macro_psnr.iloc[0]),
            epochs_to_control_epoch5_psnr=(int(reach.epoch.iloc[0]) if len(reach)
                                           else None),
            control_epoch5_psnr=target,
            mean_epoch_seconds=float(g.epoch_seconds.mean())
            if "epoch_seconds" in g else np.nan,
            final_bg_haze=float(g[g.epoch == g.epoch.max()].bg_haze.iloc[0])
            if "bg_haze" in g else np.nan,
            final_mean_abs_residual=float(
                g[g.epoch == g.epoch.max()].mean_abs_residual.iloc[0])
            if "mean_abs_residual" in g else np.nan))
    summary = pd.DataFrame(rows)
    summary["_o"] = summary.arm.map({a: i for i, a in enumerate(ARM_ORDER)}).fillna(99)
    summary = summary.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    return curves, summary


# --------------------------------------------------------------------------- LaTeX
def latex_table(path, header, rows, caption, label, colspec, note=None, fit=None):
    """As `ir3c_v2.v2tables.latex_table`: wide tables are wrapped in a shrink-to-\textwidth
    box so they cannot run off the page (shrink only, never magnify)."""
    if fit is None:
        fit = len(header) > 6
    L = [r"\begin{table}[htbp]", r"\centering", r"\small",
         r"\caption{" + caption + "}", r"\label{" + label + "}"]
    if fit:
        L.append(r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%")
    L += [r"\begin{tabular}{" + colspec + "}", r"\toprule",
          " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        L.append(" & ".join(str(c) for c in r) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    if fit:
        L.append("}")
    if note:
        L.append(r"\\[2pt]{\footnotesize " + note + "}")
    L.append(r"\end{table}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(L) + "\n")
    return path


def mean_sd(row, metric):
    m, s = row.get(f"{metric}_mean"), row.get(f"{metric}_sd")
    f = FMT.get(metric, "{:.4f}")
    if m is None or (isinstance(m, float) and m != m):
        return "---"
    if s is None or (isinstance(s, float) and s != s):
        return f.format(m)
    return f"{f.format(m)} $\\pm$ {f.format(s)}"


def build_all(run_dir, project, log=print):
    """Every Ablation-A table and CSV, from the per-volume results."""
    df = read_all(run_dir)
    if df is None:
        log("[aggregate] no results CSVs yet")
        return {}
    tabdir = os.path.join(run_dir, "tables")
    metdir = os.path.join(run_dir, "metrics")
    os.makedirs(tabdir, exist_ok=True)
    df.to_csv(os.path.join(metdir, "results_per_volume_all_arms.csv"), index=False)
    fams = sorted(df.mask_family.unique())
    out = {}

    # ---- arm table --------------------------------------------------------
    rows = []
    for arm in ARM_ORDER:
        s = ARMS[arm]
        rows.append([ARM_TEX[arm], "yes" if s["anchor"] else r"\textbf{no}",
                     r"$s\cdot\tanh$" if s["bound"] == "tanh" else "none",
                     "zero" if s["head_init"] == "zero" else "default",
                     "reused" if s["reused"] else "trained here"])
    latex_table(os.path.join(tabdir, "tab_ablA_arms.tex"),
                ["Arm", "Anchor", "Bound", "Head init.", "Status"], rows,
                "Ablation A --- the four arms. Only the residual anchoring mechanism "
                "differs; the initial interpolation is \\texttt{linear} for every arm, the "
                "architecture, data, split, mask distribution, objective, optimiser, "
                "schedule, budget and seed are identical, and the acquired slices are "
                "hard-copied at inference in every arm including \\texttt{A3\\_direct}. "
                "\\texttt{A0\\_ir3c} is the already-trained \\texttt{linear} arm of "
                "\\texttt{IR3C\\_brats\\_ablation1}, reused rather than retrained.",
                "tab:ablAarms", "lcccl")

    # ---- main results, per region / per slice -----------------------------
    for region in ("missing", "whole"):
        for tag, strides in (("R2-8", [2, 4, 8]), ("R2", [2]), ("R4", [4]), ("R8", [8]),
                             ("R16_OOD", [16])):
            t = subject_means(df, region=region, strides=strides, families=fams,
                              metrics=TABLE_METRICS)
            if t.empty:
                continue
            t.insert(0, "region", region)
            t.insert(1, "strides", ",".join(map(str, strides)))
            p = os.path.join(tabdir, f"ablA_{region}_{tag}.csv")
            t.to_csv(p, index=False)
            out[f"{region}_{tag}"] = p
            rows = [[ARM_TEX.get(r["arm"], esc(r["arm"])), int(r["n_subjects"])] +
                    [mean_sd(r, m) for m in TABLE_METRICS] for _, r in t.iterrows()]
            ood = tag == "R16_OOD"
            latex_table(
                os.path.join(tabdir, f"tab_ablA_{region}_{tag}.tex"),
                ["Arm", "$n$"] + [f"{LABEL[m]} {ARROW[m]}" for m in TABLE_METRICS], rows,
                "Ablation A --- " + (
                    r"$1{\times}1{\times}16$, \textbf{out of distribution} "
                    r"(no arm was trained at $R{=}16$)" if ood else
                    "through-plane sparse-slice reconstruction at "
                    + ", ".join(rf"$1{{\times}}1{{\times}}{s}$" for s in strides))
                + f", region \\texttt{{{region}}}, all seven mask families. "
                  f"Mean $\\pm$ sd across the {int(t.n_subjects.max())} held-out test "
                  f"volumes (per-subject mean over "
                  f"{len(strides)}$\\times${len(fams)} cells taken first).",
                f"tab:ablA{region}{tag.lower().replace('_','')}",
                "l r " + "c" * len(TABLE_METRICS),
                note=r"$\uparrow$ higher is better, $\downarrow$ lower is better.")

    # ---- paired statistics against the control ---------------------------
    stat_frames = []
    for metric in TABLE_METRICS:
        for grid in ("R2-8", "R16_OOD"):
            s = paired_vs_control(df, metric=metric, grid=grid)
            if len(s):
                stat_frames.append(s)
    if stat_frames:
        st = pd.concat(stat_frames, ignore_index=True)
        st.to_csv(os.path.join(metdir, "paired_vs_control.csv"), index=False)
        out["paired_vs_control"] = os.path.join(metdir, "paired_vs_control.csv")
        for grid in ("R2-8", "R16_OOD"):
            sub = st[(st.grid == grid) & (st.metric == "psnr_masked")]
            if sub.empty:
                continue
            rows = [[ARM_TEX.get(r["arm"], esc(r["arm"])), int(r["n_pairs"]),
                     f"{r['mean_diff']:+.3f}", f"{r['median_diff']:+.3f}",
                     f"{100*r['win_rate_arm']:.1f}\\,\\%", f"{r['cohens_dz']:+.3f}",
                     f"{r['p_raw']:.3g}", f"{r['p_holm']:.3g}", esc(r["dz_band"])]
                    for _, r in sub.iterrows()]
            latex_table(
                os.path.join(tabdir, f"tab_ablA_paired_{grid.lower().replace('-','')}.tex"),
                ["Arm vs control", "$n$ cells", r"$\Delta$PSNR", "median",
                 "win rate", "$d_z$", "$p_{\\mathrm{raw}}$", "$p_{\\mathrm{Holm}}$",
                 "reading"], rows,
                f"Ablation A --- paired per-cell brain-masked PSNR difference against "
                f"\\texttt{{A0\\_ir3c}} on the identical "
                f"(subject, $R$, family) cells, "
                + ("$R\\in\\{2,4,8\\}$" if grid == "R2-8" else
                   r"$R{=}16$ (\textbf{out of distribution})")
                + ". Wilcoxon signed-rank, two-sided, Holm-corrected over the family of "
                  "comparisons.",
                f"tab:ablApaired{grid.lower().replace('-','')}", "l r r r r r r r l",
                note=(f"\\textbf{{Interpret by effect size, not by significance.}} The "
                      f"measured noise floor over this grid is $d_z = "
                      f"{NOISE_FLOOR['d_z']}$ at $p_{{\\mathrm{{Holm}}}} = "
                      f"{NOISE_FLOOR['p_holm']}$ ({NOISE_FLOOR['n_cells']} paired cells, "
                      f"two arms whose inputs agree to $\\le 1$ float32 ulp). "
                      f"$|d_z| < 0.2$ is indistinguishable from that floor; "
                      f"$0.2$--$0.65$ is weak; $\\ge 0.66$ is a real difference."))

    # ---- the four declared contrasts -------------------------------------
    cframes = [paired_contrasts(df, metric="psnr_masked", grid=g)
               for g in ("R2-8", "R16_OOD")]
    cframes = [c for c in cframes if len(c)]
    if cframes:
        cc = pd.concat(cframes, ignore_index=True)
        cc.to_csv(os.path.join(metdir, "paired_contrasts.csv"), index=False)
        out["paired_contrasts"] = os.path.join(metdir, "paired_contrasts.csv")
        sub = cc[cc.grid == "R2-8"]
        rows = [[esc(r["contrast"]), esc(r["isolates"]),
                 r"\textbf{clean}" if r["clean"] else "confounded",
                 f"{r['mean_diff']:+.3f}", f"{r['cohens_dz']:+.3f}",
                 f"{r['p_holm']:.3g}", esc(r["dz_band"])]
                for _, r in sub.iterrows()]
        latex_table(os.path.join(tabdir, "tab_ablA_contrasts.tex"),
                    ["Contrast", "Isolates", "Clean?", r"$\Delta$PSNR (dB)", "$d_z$",
                     "$p_{\\mathrm{Holm}}$", "reading"], rows,
                    "Ablation A --- the four declared contrasts at "
                    "$R\\in\\{2,4,8\\}$, region \\texttt{missing}. "
                    "\\texttt{A0}$-$\\texttt{A1} isolates the bound and "
                    "\\texttt{A0}$-$\\texttt{A2} the zero-initialisation identity, both "
                    "cleanly. \\texttt{A2}$-$\\texttt{A3} is the closest available test of "
                    "the anchor alone but \\texttt{A3} also drops the bound, and "
                    "\\texttt{A0}$-$\\texttt{A3} is the headline comparison and is "
                    "confounded by construction. A full $2^3$ factorial would cost eight "
                    "arms and is out of scope.",
                    "tab:ablAcontrasts", "l l c r r r l")

    # ---- residual behaviour ----------------------------------------------
    rcols = [c for c in ("mean_abs_residual_missing", "mean_abs_residual_missing_brain",
                         "mean_abs_x0_error_missing_brain",
                         "mean_abs_final_error_missing_brain",
                         "residual_to_x0_error_ratio", "max_abs_residual_missing",
                         "frac_tanh_saturated", "bg_haze") if c in df.columns]
    if rcols:
        d = df[df.region == "missing"]
        rows = []
        for grid, sel in (("R2-8", d[d.nominal_R.isin([2, 4, 8])]),
                          ("R16_OOD", d[d.nominal_R == 16])):
            for arm, g in sel.groupby("arm"):
                rr = dict(arm=arm, grid=grid, n_cells=len(g))
                for c in rcols:
                    rr[c] = float(np.nanmean(g[c]))
                rows.append(rr)
        rb = pd.DataFrame(rows)
        rb.to_csv(os.path.join(tabdir, "ablA_residual_behaviour.csv"), index=False)
        out["residual_behaviour"] = os.path.join(tabdir, "ablA_residual_behaviour.csv")
        sub = rb[rb.grid == "R2-8"]
        rows = [[ARM_TEX.get(r["arm"], esc(r["arm"])),
                 f"{r.get('mean_abs_residual_missing', float('nan')):.5f}",
                 f"{r.get('max_abs_residual_missing', float('nan')):.4f}",
                 f"{r.get('frac_tanh_saturated', float('nan')):.4f}",
                 f"{r.get('bg_haze', float('nan')):.6f}",
                 f"{r.get('residual_to_x0_error_ratio', float('nan')):.4f}"]
                for _, r in sub.iterrows()]
        latex_table(os.path.join(tabdir, "tab_ablA_residual_behaviour.tex"),
                    ["Arm", r"$\overline{|\delta|}$", r"$\max|\delta|$",
                     "sat. frac.", r"BG haze $\downarrow$",
                     r"$|\delta|/|x_0-x|$"], rows,
                    "Ablation A --- residual behaviour on missing slices, "
                    "$R\\in\\{2,4,8\\}$. An unbounded or unanchored arm is free to move "
                    "background voxels; \\emph{BG haze} is the mean predicted intensity on "
                    "missing background voxels and is the quantity that destroys downstream "
                    "segmentation while leaving PSNR almost unchanged.",
                    "tab:ablAresidual", "l r r r r r",
                    note="$\\delta$ is the applied residual for the anchored arms and the "
                         "implied residual $x_{\\mathrm{pred}} - x_0$ for "
                         "\\texttt{A3\\_direct}.")
    return out


def plot_curves(curves, path, control=CONTROL):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = dict(zip(ARM_ORDER, ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for arm in ARM_ORDER:
        h = curves[curves.arm == arm].sort_values("epoch")
        if h.empty:
            continue
        ax[0].plot(h[h.epoch > 0].epoch, h[h.epoch > 0].epoch_mean_loss, "-o", ms=3,
                   color=cols[arm], label=arm)
        ax[1].plot(h.epoch, h.macro_psnr, "-o", ms=3, color=cols[arm], label=arm)
        ax[2].plot(h[h.epoch > 0].epoch, h[h.epoch > 0].bg_haze, "-o", ms=3,
                   color=cols[arm], label=arm)
    if "x0_macro_psnr" in curves.columns and len(curves):
        ax[1].axhline(float(curves.x0_macro_psnr.dropna().iloc[-1]), ls=":", lw=1.0,
                      color="k", label="$x_0$ (linear)")
    ax[0].set(xlabel="epoch", ylabel="training loss", title="Training loss")
    ax[1].set(xlabel="epoch", ylabel="val macro PSNR-brain (dB)",
              title="Validation PSNR (epoch 0 included)")
    ax[2].set(xlabel="epoch", ylabel="background haze", title="Background haze")
    for a in ax:
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    fig.suptitle("Ablation A --- does the residual anchor earn its place?", y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{os.path.splitext(path)[0]}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
