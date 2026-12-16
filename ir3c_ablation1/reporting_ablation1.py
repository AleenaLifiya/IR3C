"""
ir3c_ablation1/reporting_ablation1.py
====================================
Every number in the report is produced here, from the saved per-cell CSVs. Nothing is typed
by hand (SS29).

Outputs (all under runs/IR3C_brats_ablation1/):

  metrics/IR3C_brats_ablation1_results_per_volume.csv   one row per (subject, R, family,
                                                        initialization_method, stage, region)
  metrics/IR3C_brats_ablation1_aggregate_results.csv    mean +- std over cells, with n
  metrics/paired_improvement_per_cell.csv               final - initialisation, per cell
  metrics/paired_model_comparisons.csv                  10 variant pairs, Wilcoxon + Holm
  metrics/residual_behaviour.csv                        SS20
  tables/*.tex, tables/*.md                             report tables

Conventions kept from the base protocol: metrics are computed on MISSING slices (the
`whole`-volume rows are carried through and reported separately), R in {2,4,8} is
in-distribution and R=16 is reported separately as out-of-distribution, and every mean is
printed with its standard deviation and its n (SS28).
"""
from __future__ import annotations
import glob
import json
import os

import numpy as np
import pandas as pd

EXP = "IR3C_brats_ablation1"
KEY = ["subject", "nominal_R", "mask_family"]
METRICS = ["psnr_masked", "psnr_unmasked", "ssim", "ssim_B_brain_bbox", "nmse", "mae", "bg_haze"]
HIGHER = dict(psnr_masked=True, psnr_unmasked=True, ssim=True, ssim_B_brain_bbox=True,
              nmse=False, mae=False, bg_haze=False)
LABEL = {"psnr_masked": "PSNR-brain (dB)", "psnr_unmasked": "PSNR-full (dB)",
         "ssim": "SSIM", "ssim_B_brain_bbox": "SSIM-bbox", "nmse": "NMSE", "mae": "MAE",
         "bg_haze": "bg energy"}
PRETTY = dict(linear="Linear", nearest="Nearest", cubic="Cubic", bilinear="Bilinear",
              bicubic="Bicubic")


# --------------------------------------------------------------------------- #
#  load
# --------------------------------------------------------------------------- #
def load_per_volume(rd, variants):
    frames = []
    for kind in variants:
        for stage, pat in (("interpolation_only", f"results_interpolation_only_{kind}.csv"),
                           ("IR3C_final", f"results_IR3C_final_{kind}.csv")):
            p = os.path.join(rd, "metrics", pat)
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p)
            d["stage"] = stage
            d["initialization_method"] = kind
            frames.append(d)
    if not frames:
        raise SystemExit("[report] no results CSVs yet -- run test_interp / test_models first")
    df = pd.concat(frames, ignore_index=True)
    df["subject_id"] = df["subject"]
    df["R"] = df["nominal_R"]
    df["LPIPS"] = np.nan                      # SS21/SS K-2: not in this protocol
    df["PSNR"] = df["psnr_masked"]
    df["SSIM"] = df["ssim"]
    df["NMSE"] = df["nmse"]
    df["MAE"] = df["mae"]
    return df


def _fmt(mean, sd, dec=3):
    if not np.isfinite(mean):
        return "n/a"
    if not np.isfinite(sd):
        return f"{mean:.{dec}f}"
    return f"{mean:.{dec}f} $\\pm$ {sd:.{dec}f}"


def _fmt_md(mean, sd, dec=3):
    if not np.isfinite(mean):
        return "n/a"
    return f"{mean:.{dec}f} ± {sd:.{dec}f}"


def _dec(metric):
    return 4 if metric in ("ssim", "ssim_B_brain_bbox", "nmse", "mae", "bg_haze") else 3


# --------------------------------------------------------------------------- #
#  aggregates
# --------------------------------------------------------------------------- #
def aggregate(df):
    rows = []
    for (stage, kind, region, grid), sub in _grids(df):
        r = dict(stage=stage, initialization_method=kind, region=region, grid=grid,
                 n_cells=int(len(sub)), n_test_volumes=int(sub.subject.nunique()))
        for m in METRICS:
            if m not in sub:
                continue
            v = sub[m].astype(float)
            r[f"{m}_mean"] = float(v.mean())
            r[f"{m}_std"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
            # subject-level means, then std across subjects (the "n test volumes" reading)
            pv = sub.groupby("subject")[m].mean()
            r[f"{m}_subject_mean"] = float(pv.mean())
            r[f"{m}_subject_std"] = float(pv.std(ddof=1)) if len(pv) > 1 else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def _grids(df):
    out = []
    for (stage, kind, region), sub in df.groupby(["stage", "initialization_method", "region"]):
        for grid, sel in (("R2-8", sub[sub.nominal_R.isin([2, 4, 8])]),
                          ("R16_OOD", sub[sub.nominal_R == 16]),
                          ("R2", sub[sub.nominal_R == 2]),
                          ("R4", sub[sub.nominal_R == 4]),
                          ("R8", sub[sub.nominal_R == 8])):
            if len(sel):
                out.append(((stage, kind, region, grid), sel))
    return out


def paired_improvement(df):
    """SS19/SS27: per-cell (subject, R, family) difference final - initialisation, THEN
    aggregate. Never mean(final) - mean(initial)."""
    d = df[df.region == "missing"]
    a = d[d.stage == "interpolation_only"].set_index(KEY + ["initialization_method"])
    b = d[d.stage == "IR3C_final"].set_index(KEY + ["initialization_method"])
    common = a.index.intersection(b.index)
    rows = []
    for m in METRICS:
        if m not in a or m not in b:
            continue
        delta = (b.loc[common, m].astype(float) - a.loc[common, m].astype(float))
        t = delta.reset_index().rename(columns={m: "delta"})
        t["metric"] = m
        t["initial"] = a.loc[common, m].astype(float).values
        t["final"] = b.loc[common, m].astype(float).values
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def improvement_table(imp, grid="R2-8"):
    sel = imp[imp.nominal_R.isin([2, 4, 8])] if grid == "R2-8" else \
        imp[imp.nominal_R == (16 if grid == "R16_OOD" else int(grid[1:]))]
    rows = []
    for (kind, m), s in sel.groupby(["initialization_method", "metric"]):
        pv = s.groupby("subject").delta.mean()
        rows.append(dict(initialization_method=kind, metric=m, grid=grid,
                         n_cells=len(s), n_test_volumes=int(s.subject.nunique()),
                         initial_mean=float(s.initial.mean()), final_mean=float(s["final"].mean()),
                         delta_mean=float(s.delta.mean()),
                         delta_std=float(s.delta.std(ddof=1)),
                         delta_subject_mean=float(pv.mean()),
                         delta_subject_std=float(pv.std(ddof=1)),
                         frac_cells_improved=float((s.delta > 0).mean() if HIGHER[m]
                                                   else (s.delta < 0).mean())))
    return pd.DataFrame(rows)


def paired_models(df, metric="psnr_masked", grid="R2-8"):
    """SS30: all 10 variant pairs on the SAME (subject, R, family) cells. Wilcoxon
    signed-rank (paired, two-sided), Holm-corrected over the 10 comparisons, plus the mean
    paired difference, the win rate and Cohen's d_z."""
    from scipy import stats
    d = df[(df.region == "missing") & (df.stage == "IR3C_final")]
    d = d[d.nominal_R.isin([2, 4, 8])] if grid == "R2-8" else d[d.nominal_R == 16]
    piv = d.pivot_table(index=KEY, columns="initialization_method", values=metric)
    piv = piv.dropna()
    ks = list(piv.columns)
    rows = []
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            x = piv[a].values.astype(float); y = piv[b].values.astype(float)
            dlt = x - y
            if np.allclose(dlt, 0):
                p, stat = 1.0, 0.0
            else:
                stat, p = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
            sd = dlt.std(ddof=1)
            rows.append(dict(metric=metric, grid=grid, a=a, b=b, n_pairs=len(dlt),
                             mean_diff=float(dlt.mean()), std_diff=float(sd),
                             median_diff=float(np.median(dlt)),
                             win_rate_a=float((dlt > 0).mean()),
                             n_identical_cells=int((dlt == 0).sum()),
                             cohens_dz=float(dlt.mean() / sd) if sd > 0 else float("nan"),
                             wilcoxon_stat=float(stat), p_raw=float(p)))
    out = pd.DataFrame(rows)
    if len(out):                                          # Holm over the family of 10
        o = out.sort_values("p_raw").reset_index(drop=True)
        n = len(o)
        adj, prev = [], 0.0
        for i, p in enumerate(o.p_raw):
            v = min(1.0, max(prev, (n - i) * p))
            adj.append(v); prev = v
        o["p_holm"] = adj
        o["significant_holm_0.05"] = o.p_holm < 0.05
        out = o
    return out


def residual_behaviour(df):
    """SS20, from the columns `components_ablation1.residual_stats` wrote at test time."""
    cols = [c for c in ("mean_abs_residual_missing", "mean_abs_residual_missing_brain",
                        "mean_abs_x0_error_missing_brain", "mean_abs_final_error_missing_brain",
                        "residual_to_x0_error_ratio", "max_abs_residual_missing",
                        "frac_tanh_saturated") if c in df.columns]
    if not cols:
        return pd.DataFrame()
    d = df[(df.region == "missing") & (df.stage == "IR3C_final")]
    rows = []
    for (kind, grid), sub in [((k, g), s) for (k, g, s) in
                              [(k, "R2-8", s[s.nominal_R.isin([2, 4, 8])])
                               for k, s in d.groupby("initialization_method")] +
                              [(k, "R16_OOD", s[s.nominal_R == 16])
                               for k, s in d.groupby("initialization_method")]]:
        if not len(sub):
            continue
        r = dict(initialization_method=kind, grid=grid, n_cells=len(sub))
        for c in cols:
            r[f"{c}_mean"] = float(sub[c].astype(float).mean())
            r[f"{c}_std"] = float(sub[c].astype(float).std(ddof=1))
        rows.append(r)
    return pd.DataFrame(rows)


def training_behaviour(rd, variants):
    """SS15/SS37: best epoch, stopping epoch, best validation metric, total steps."""
    rows = []
    for v in variants:
        f = os.path.join(rd, "logs", f"{EXP}_training_log_{v}.csv")
        sj = os.path.join(rd, "logs", f"train_summary_{v}.json")
        sel = os.path.join(rd, "metrics", f"selected_{v}.json")
        if not os.path.exists(f):
            continue
        h = pd.read_csv(f)
        tr = h[h.epoch > 0]
        r = dict(initialization_method=v,
                 epochs_completed=int(tr.epoch.max()) if len(tr) else 0,
                 total_optimization_steps=int(tr.step.max()) if len(tr) else 0,
                 best_epoch=int(tr.loc[tr.macro_psnr.idxmax(), "epoch"]) if len(tr) else -1,
                 best_val_macro_psnr=float(tr.macro_psnr.max()) if len(tr) else float("nan"),
                 final_val_macro_psnr=float(tr.macro_psnr.iloc[-1]) if len(tr) else float("nan"),
                 x0_val_macro_psnr=float(tr.x0_macro_psnr.iloc[-1]) if len(tr) else float("nan"),
                 linear_val_macro_psnr=float(tr.linear_macro_psnr.iloc[-1]) if len(tr) else float("nan"),
                 mean_epoch_seconds=float(tr.epoch_seconds.mean()) if len(tr) else float("nan"))
        if os.path.exists(sj):
            r.update(json.load(open(sj)))
        if os.path.exists(sel):
            s = json.load(open(sel))
            r.update(selected_epoch=s["selected_epoch"], selected_step=s["selected_step"],
                     selected_val_macro_psnr=s["selected_macro_psnr"],
                     selected_val_macro_ssim=s["selected_macro_ssim"])
        rows.append(r)
    return pd.DataFrame(rows)


def historical_reference(project, cfg):
    """The historical IR3C numbers, read-only, clearly labelled as historical (SS24)."""
    ir3c = os.path.join(project, str(cfg.ir3c_run))
    rows = []
    for f, label in (("results_IR3_full.csv", "Historical IR3C --- Linear init (IR3_full)"),
                     ("results_linear.csv", "Historical linear interpolation"),
                     ("results_nearest.csv", "Historical nearest interpolation"),
                     ("results_cubic.csv", "Historical cubic interpolation"),
                     ("results_bicubic.csv", "Historical bicubic interpolation")):
        p = os.path.join(ir3c, f)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d = d[d.region == "missing"]
        for grid, sub in (("R2-8", d[d.nominal_R.isin([2, 4, 8])]),
                          ("R16_OOD", d[d.nominal_R == 16])):
            if not len(sub):
                continue
            r = dict(label=label, source=os.path.join(str(cfg.ir3c_run), f), grid=grid,
                     n_cells=len(sub), n_test_volumes=int(sub.subject.nunique()))
            for m in METRICS:
                if m in sub:
                    r[f"{m}_mean"] = float(sub[m].mean())
                    r[f"{m}_std"] = float(sub[m].std(ddof=1))
            rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
#  table writers
# --------------------------------------------------------------------------- #
def _metric_table(agg, stage, grid, region="missing", variants=None, caption="", label="",
                  extra_rows=None):
    sub = agg[(agg.stage == stage) & (agg.grid == grid) & (agg.region == region)]
    order = variants or ["linear", "nearest", "cubic", "bilinear", "bicubic"]
    sub = sub.set_index("initialization_method").reindex([v for v in order if v in
                                                          set(sub.initialization_method)])
    cols = [m for m in METRICS if f"{m}_mean" in sub.columns]
    n = int(sub.n_test_volumes.max()) if len(sub) else 0
    nc = int(sub.n_cells.max()) if len(sub) else 0
    UP, DOWN = "$\\uparrow$", "$\\downarrow$"
    head = " & ".join(["Initialisation"] +
                      [LABEL[m] + " " + (UP if HIGHER[m] else DOWN) for m in cols] + ["LPIPS"])
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption{" + caption + "}", r"\label{tab:" + label + "}",
             r"\fitbox{%", r"\begin{tabular}{l" + "r" * (len(cols) + 1) + "}",
             r"\toprule", head + r" \\", r"\midrule"]
    best = {}
    for m in cols:
        v = sub[f"{m}_mean"]
        if len(v.dropna()):
            best[m] = (v.idxmax() if HIGHER[m] else v.idxmin())
    for k, r in sub.iterrows():
        cells = []
        for m in cols:
            s = _fmt(r[f"{m}_mean"], r[f"{m}_std"], _dec(m))
            if best.get(m) == k:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        lines.append(" & ".join([PRETTY.get(k, k)] + cells + ["n/a"]) + r" \\")
    if extra_rows:
        lines.append(r"\midrule")
        for name, r in extra_rows:
            cells = [_fmt(r.get(f"{m}_mean", np.nan), r.get(f"{m}_std", np.nan), _dec(m))
                     for m in cols]
            lines.append(" & ".join([name] + cells + ["n/a"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\\[2pt]\footnotesize Values are mean $\pm$ standard deviation across "
              f"{nc} evaluation cells (" + f"n = {n} held-out test volumes "
              r"$\times$ R $\times$ 7 mask families), on MISSING slices only. "
              r"LPIPS is not part of this protocol.",
              r"\end{table}", ""]
    md = ["| Initialisation | " + " | ".join(f"{LABEL[m]} {'↑' if HIGHER[m] else '↓'}"
                                             for m in cols) + " | LPIPS ↓ |",
          "| --- " * (len(cols) + 2) + "|"]
    for k, r in sub.iterrows():
        md.append("| " + PRETTY.get(k, k) + " | " +
                  " | ".join(_fmt_md(r[f"{m}_mean"], r[f"{m}_std"], _dec(m)) for m in cols) +
                  " | n/a |")
    if extra_rows:
        for name, r in extra_rows:
            md.append("| " + name + " | " +
                      " | ".join(_fmt_md(r.get(f"{m}_mean", np.nan), r.get(f"{m}_std", np.nan),
                                         _dec(m)) for m in cols) + " | n/a |")
    md.append(f"\nValues are mean ± standard deviation across {nc} evaluation cells "
              f"(n = {n} held-out test volumes × R × 7 mask families), missing slices only.")
    return "\n".join(lines), "\n".join(md)


def _improvement_table(imp_t, grid, caption, label):
    sub = imp_t[imp_t.grid == grid]
    order = ["linear", "nearest", "cubic", "bilinear", "bicubic"]
    cols = [m for m in METRICS if m in set(sub.metric)]
    piv_m = sub.pivot_table(index="initialization_method", columns="metric", values="delta_mean")
    piv_s = sub.pivot_table(index="initialization_method", columns="metric", values="delta_std")
    piv_n = sub.pivot_table(index="initialization_method", columns="metric", values="n_cells")
    piv_m = piv_m.reindex([v for v in order if v in piv_m.index])
    head = " & ".join(["Initialisation"] + [f"$\\Delta$ {LABEL[m]}" for m in cols])
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption{" + caption + "}", r"\label{tab:" + label + "}",
             r"\fitbox{%", r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             head + r" \\", r"\midrule"]
    md = ["| Initialisation | " + " | ".join(f"Δ {LABEL[m]}" for m in cols) + " |",
          "| --- " * (len(cols) + 1) + "|"]
    for k in piv_m.index:
        cells = [_fmt(piv_m.loc[k, m], piv_s.loc[k, m], _dec(m)) for m in cols]
        lines.append(" & ".join([PRETTY.get(k, k)] + cells) + r" \\")
        md.append("| " + PRETTY.get(k, k) + " | " +
                  " | ".join(_fmt_md(piv_m.loc[k, m], piv_s.loc[k, m], _dec(m))
                             for m in cols) + " |")
    nc = int(piv_n.max().max()) if len(piv_n) else 0
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\\[2pt]\footnotesize Paired differences (IR3C final $-$ its own initial "
              r"interpolation) computed PER (subject, R, mask family) cell and then averaged; "
              f"mean $\\pm$ standard deviation over {nc} cells. Positive is better for PSNR "
              r"and SSIM, negative is better for NMSE, MAE and bg energy.",
              r"\end{table}", ""]
    md.append(f"\nPaired per-cell differences (final − own initialisation), mean ± sd over {nc} cells.")
    return "\n".join(lines), "\n".join(md)


def _paired_table(pm, caption, label):
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption{" + caption + "}", r"\label{tab:" + label + "}",
             r"\fitbox{%", r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"A & B & $\Delta$PSNR-brain (A$-$B) & win rate A & $d_z$ & $p$ (Wilcoxon) & "
             r"$p$ (Holm) \\", r"\midrule"]
    md = ["| A | B | ΔPSNR-brain (A−B) | win rate A | d_z | p (Wilcoxon) | p (Holm) |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in pm.sort_values("p_holm").iterrows():
        row = [PRETTY.get(r.a, r.a), PRETTY.get(r.b, r.b),
               f"{r.mean_diff:+.3f} $\\pm$ {r.std_diff:.3f}", f"{100*r.win_rate_a:.1f}\\%",
               ("n/a" if not np.isfinite(r.cohens_dz) else f"{r.cohens_dz:+.3f}"),
               f"{r.p_raw:.2e}", f"{r.p_holm:.2e}"]
        lines.append(" & ".join(row) + r" \\")
        md.append("| " + " | ".join([PRETTY.get(r.a, r.a), PRETTY.get(r.b, r.b),
                                     f"{r.mean_diff:+.3f} ± {r.std_diff:.3f}",
                                     f"{100*r.win_rate_a:.1f}%",
                                     ("n/a" if not np.isfinite(r.cohens_dz) else f"{r.cohens_dz:+.3f}"),
                                     f"{r.p_raw:.2e}", f"{r.p_holm:.2e}"]) + " |")
    n = int(pm.n_pairs.max()) if len(pm) else 0
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\\[2pt]\footnotesize Paired over the " + str(n) + r" shared (subject, R, mask "
              r"family) cells; two-sided Wilcoxon signed-rank, Holm-corrected over the "
              + str(len(pm)) + r" pairwise comparisons. $d_z$ is the matched-pairs effect size.",
              r"\end{table}", ""]
    return "\n".join(lines), "\n".join(md)


def _training_table(tb, caption, label):
    cols = [("initialization_method", "Initialisation", "s"),
            ("selected_epoch", "Selected epoch", "d"),
            ("best_epoch", "Best epoch", "d"),
            ("epochs_completed", "Epochs run", "d"),
            ("total_optimization_steps", "Steps", "d"),
            ("selected_val_macro_psnr", "Best val PSNR-brain (dB)", "f"),
            ("x0_val_macro_psnr", "Own $x_0$ val PSNR (dB)", "f"),
            ("stopped_by", "Stopped by", "s")]
    have = [c for c in cols if c[0] in tb.columns]
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption{" + caption + "}", r"\label{tab:" + label + "}",
             r"\fitbox{%", r"\begin{tabular}{l" + "r" * (len(have) - 1) + "}", r"\toprule",
             " & ".join(h for _, h, _ in have) + r" \\", r"\midrule"]
    md = ["| " + " | ".join(h for _, h, _ in have) + " |", "| --- " * len(have) + "|"]
    order = ["linear", "nearest", "cubic", "bilinear", "bicubic"]
    tb = tb.set_index("initialization_method").reindex(
        [v for v in order if v in set(tb.initialization_method)]).reset_index()
    for _, r in tb.iterrows():
        cells = []
        for k, _, kind in have:
            v = r.get(k, np.nan)
            cells.append(PRETTY.get(v, str(v)) if kind == "s" else
                         (f"{int(v)}" if kind == "d" and np.isfinite(v) else
                          (f"{v:.3f}" if np.isfinite(v) else "n/a")))
        lines.append(" & ".join(cells) + r" \\")
        md.append("| " + " | ".join(c.replace("$x_0$", "x0") for c in cells) + " |")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines), "\n".join(md)


# --------------------------------------------------------------------------- #
#  entry point
# --------------------------------------------------------------------------- #
def build_all(rd, cfg, project, log=print):
    variants = list(cfg.variants)
    os.makedirs(os.path.join(rd, "tables"), exist_ok=True)
    df = load_per_volume(rd, variants)

    # ---- SS29 per-volume file ----
    front = ["subject_id", "R", "mask_family", "initialization_method", "stage", "region",
             "PSNR", "SSIM", "NMSE", "MAE", "LPIPS"]
    rest = [c for c in df.columns if c not in front]
    pv = os.path.join(rd, "metrics", f"{EXP}_results_per_volume.csv")
    df[front + rest].to_csv(pv, index=False)
    log(f"[report] {os.path.relpath(pv, project)}  ({len(df)} rows, "
        f"{df.subject.nunique()} subjects, {df.initialization_method.nunique()} methods, "
        f"{df.stage.nunique()} stages)")

    agg = aggregate(df)
    agg.to_csv(os.path.join(rd, "metrics", f"{EXP}_aggregate_results.csv"), index=False)

    imp = paired_improvement(df)
    imp.to_csv(os.path.join(rd, "metrics", "paired_improvement_per_cell.csv"), index=False)
    imp_t = pd.concat([improvement_table(imp, g) for g in ("R2-8", "R2", "R4", "R8", "R16_OOD")],
                      ignore_index=True)
    imp_t.to_csv(os.path.join(rd, "metrics", "improvement_over_initialization.csv"), index=False)

    pms = []
    for metric in ("psnr_masked", "ssim_B_brain_bbox"):
        for grid in ("R2-8", "R16_OOD"):
            t = paired_models(df, metric=metric, grid=grid)
            if len(t):
                pms.append(t)
    pm = pd.concat(pms, ignore_index=True) if pms else pd.DataFrame()
    if len(pm):
        pm.to_csv(os.path.join(rd, "metrics", "paired_model_comparisons.csv"), index=False)

    rb = residual_behaviour(df)
    if len(rb):
        rb.to_csv(os.path.join(rd, "metrics", "residual_behaviour.csv"), index=False)
    tb = training_behaviour(rd, variants)
    if len(tb):
        tb.to_csv(os.path.join(rd, "metrics", "training_behaviour.csv"), index=False)
    href = historical_reference(project, cfg)
    if len(href):
        href.to_csv(os.path.join(rd, "metrics", "historical_reference.csv"), index=False)

    # ---- tables ----
    def write(name, tex, md):
        open(os.path.join(rd, "tables", f"{name}.tex"), "w").write(tex)
        open(os.path.join(rd, "tables", f"{name}.md"), "w").write(md)

    for grid, gl in (("R2-8", r"in-distribution $R\in\{2,4,8\}$"), ("R2", "$R=2$"),
                     ("R4", "$R=4$"), ("R8", "$R=8$"),
                     ("R16_OOD", "$R=16$ (out of distribution)")):
        tex, md = _metric_table(agg, "interpolation_only", grid, caption=(
            f"IR3C\\_brats\\_ablation1 --- RAW initial interpolations, {gl}, missing slices."),
            label=f"abl1_interp_{grid}")
        write(f"raw_interpolation_{grid}", tex, md)

        hist = href[(href.grid == grid) & (href.label.str.contains("IR3_full"))] if len(href) else []
        extra = [("Historical IR3C --- Linear init", hist.iloc[0].to_dict())] \
            if len(hist) else None
        tex, md = _metric_table(agg, "IR3C_final", grid, caption=(
            f"IR3C\\_brats\\_ablation1 --- FINAL trained IR3C by initialisation, {gl}, "
            f"missing slices. The Linear row is the NEW ablation retrain; the historical "
            f"IR3C linear model is shown only as a reference."),
            label=f"abl1_final_{grid}", extra_rows=extra)
        write(f"final_ir3c_{grid}", tex, md)

        if grid in set(imp_t.grid):
            tex, md = _improvement_table(imp_t, grid, caption=(
                f"IR3C\\_brats\\_ablation1 --- paired improvement of the trained model over "
                f"its own initial interpolation, {gl}, missing slices."),
                label=f"abl1_delta_{grid}")
            write(f"improvement_{grid}", tex, md)

    for grid, gl in (("R2-8", r"in-distribution $R\in\{2,4,8\}$"),
                     ("R16_OOD", "$R=16$ (out of distribution)")):
        tex, md = _metric_table(agg, "interpolation_only", grid, region="whole", caption=(
            f"Whole-volume metrics (secondary), raw interpolations, {gl}."),
            label=f"abl1_interp_whole_{grid}")
        write(f"raw_interpolation_whole_{grid}", tex, md)
        tex, md = _metric_table(agg, "IR3C_final", grid, region="whole", caption=(
            f"Whole-volume metrics (secondary), final IR3C models, {gl}."),
            label=f"abl1_final_whole_{grid}")
        write(f"final_ir3c_whole_{grid}", tex, md)

    if len(pm):
        sub = pm[(pm.metric == "psnr_masked") & (pm.grid == "R2-8")]
        if len(sub):
            tex, md = _paired_table(sub, caption=(
                "IR3C\\_brats\\_ablation1 --- paired comparison of the five trained models "
                "on PSNR-brain, in-distribution $R\\in\\{2,4,8\\}$, missing slices."),
                label="abl1_paired")
            write("paired_model_comparisons", tex, md)
    if len(tb):
        tex, md = _training_table(tb, caption=(
            "IR3C\\_brats\\_ablation1 --- training behaviour. All five variants share the "
            "epoch budget, the patience rule, the checkpoint-selection metric and the "
            "initial weights."), label="abl1_training")
        write("training_behaviour", tex, md)
    if len(rb):
        sub = rb[rb.grid == "R2-8"].set_index("initialization_method")
        order = [v for v in ["linear", "nearest", "cubic", "bilinear", "bicubic"]
                 if v in sub.index]
        lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
                 r"\caption{IR3C\_brats\_ablation1 --- learned correction, in-distribution "
                 r"$R\in\{2,4,8\}$, missing slices. $|\delta|$ is the applied residual.}",
                 r"\label{tab:abl1_residual}", r"\fitbox{%",
                 r"\begin{tabular}{lrrrr}", r"\toprule",
                 r"Initialisation & mean $|\delta|$ & mean $|\delta|$ (brain) & "
                 r"mean $|x_0-\mathrm{GT}|$ (brain) & $|\delta|/|x_0-\mathrm{GT}|$ \\",
                 r"\midrule"]
        md = ["| Initialisation | mean abs residual | mean abs residual (brain) | "
              "mean abs x0 error (brain) | ratio |", "| --- | --- | --- | --- | --- |"]
        for k in order:
            r = sub.loc[k]
            cells = [_fmt(r["mean_abs_residual_missing_mean"], r["mean_abs_residual_missing_std"], 4),
                     _fmt(r["mean_abs_residual_missing_brain_mean"], r["mean_abs_residual_missing_brain_std"], 4),
                     _fmt(r["mean_abs_x0_error_missing_brain_mean"], r["mean_abs_x0_error_missing_brain_std"], 4),
                     _fmt(r["residual_to_x0_error_ratio_mean"], r["residual_to_x0_error_ratio_std"], 3)]
            lines.append(" & ".join([PRETTY.get(k, k)] + cells) + r" \\")
            md.append("| " + PRETTY.get(k, k) + " | " +
                      " | ".join(c.replace("$\\pm$", "±") for c in cells) + " |")
        lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
        write("residual_behaviour", "\n".join(lines), "\n".join(md))
    if len(href):
        sub = href[href.grid == "R2-8"]
        lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
                 r"\caption{Historical IR3C reference numbers (read-only, not part of the "
                 r"controlled ablation), in-distribution $R\in\{2,4,8\}$, missing slices.}",
                 r"\label{tab:abl1_historical}", r"\fitbox{%",
                 r"\begin{tabular}{lrrrr}", r"\toprule",
                 r"Historical entry & PSNR-brain (dB) & SSIM & SSIM-bbox & MAE \\", r"\midrule"]
        md = ["| Historical entry | PSNR-brain (dB) | SSIM | SSIM-bbox | MAE |",
              "| --- | --- | --- | --- | --- |"]
        for _, r in sub.iterrows():
            cells = [_fmt(r.psnr_masked_mean, r.psnr_masked_std, 3),
                     _fmt(r.ssim_mean, r.ssim_std, 4),
                     _fmt(r.ssim_B_brain_bbox_mean, r.ssim_B_brain_bbox_std, 4),
                     _fmt(r.mae_mean, r.mae_std, 4)]
            lines.append(" & ".join([r.label.replace("_", r"\_")] + cells) + r" \\")
            md.append("| " + r.label + " | " + " | ".join(c.replace("$\\pm$", "±")
                                                          for c in cells) + " |")
        lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
        write("historical_reference", "\n".join(lines), "\n".join(md))

    log(f"[report] wrote {len(glob.glob(os.path.join(rd, 'tables', '*.tex')))} LaTeX tables "
        f"+ markdown twins to {os.path.relpath(os.path.join(rd, 'tables'), project)}")
    return dict(per_volume=pv, aggregate=agg, improvement=imp_t, paired=pm,
                training=tb, residual=rb, historical=href)
