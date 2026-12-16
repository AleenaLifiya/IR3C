"""
ir3c_v2/v2tables.py
===================
Result aggregation and LaTeX/CSV table generation for IR3C_experiments_V2.

The aggregation convention is the project's established one
(`IR3C_more_comparisons/comparisons_more/aggregate_more.py::subject_means`):

    per-subject mean over the requested (R, family, region) cells,
    then mean / sd / median / 95 % CI ACROSS SUBJECTS.

so "mean +/- sd" is always over VOLUMES, never over slices or cells. Nothing here computes
a metric; every number comes from a per-volume results CSV produced by the shared evaluator.
"""
from __future__ import annotations
import os

import numpy as np
import pandas as pd

METRICS = ["psnr_masked", "ssim", "mae", "nmse", "psnr_unmasked", "ssim_B_brain_bbox",
           "bg_haze"]

DIRECTION = {"psnr_masked": "higher is better", "psnr_unmasked": "higher is better",
             "ssim": "higher is better", "ssim_B_brain_bbox": "higher is better",
             "mae": "lower is better", "nmse": "lower is better",
             "bg_haze": "lower is better"}

ARROW = {"psnr_masked": r"$\uparrow$", "psnr_unmasked": r"$\uparrow$", "ssim": r"$\uparrow$",
         "ssim_B_brain_bbox": r"$\uparrow$", "mae": r"$\downarrow$", "nmse": r"$\downarrow$",
         "bg_haze": r"$\downarrow$"}

LABEL = {"psnr_masked": "PSNR (dB)", "psnr_unmasked": "PSNR$_{\\mathrm{whole}}$ (dB)",
         "ssim": "SSIM", "ssim_B_brain_bbox": "SSIM$_{\\mathrm{bbox}}$", "mae": "MAE",
         "nmse": "NMSE", "bg_haze": "BG haze"}

FMT = {"psnr_masked": "{:.2f}", "psnr_unmasked": "{:.2f}", "ssim": "{:.4f}",
       "ssim_B_brain_bbox": "{:.4f}", "mae": "{:.4f}", "nmse": "{:.4f}",
       "bg_haze": "{:.5f}"}


def subject_means(df, *, region="missing", strides=(2, 4, 8), families=None,
                  metrics=None, method_col="method"):
    """Per-subject mean over the selected cells, then mean/sd/median/CI over subjects."""
    metrics = [m for m in (metrics or METRICS) if m in df.columns]
    d = df[df.region == region]
    d = d[d.R.isin(list(strides))]
    if families is not None:
        d = d[d.mask_family.isin(list(families))]
    if d.empty:
        return pd.DataFrame()
    per_sub = d.groupby([method_col, "subject"], as_index=False)[metrics].mean()
    rows = []
    for name, g in per_sub.groupby(method_col):
        r = dict(method=name, n_subjects=int(g.subject.nunique()),
                 n_cells=int(len(d[d[method_col] == name])))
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
            r[f"{m}_n_finite"] = int(v.size)
        rows.append(r)
    return pd.DataFrame(rows)


def by_stride(df, *, region="missing", strides=(2, 4, 8), families=None, metric="nmse",
              method_col="method"):
    metrics = [metric]
    d = df[(df.region == region) & (df.R.isin(list(strides)))]
    if families is not None:
        d = d[d.mask_family.isin(list(families))]
    per = d.groupby([method_col, "R", "subject"], as_index=False)[metrics].mean()
    g = per.groupby([method_col, "R"])[metric].agg(["mean", "std", "count"]).reset_index()
    return g.rename(columns={"mean": f"{metric}_mean", "std": f"{metric}_sd",
                             "count": "n_subjects"})


def latex_table(path, header, rows, caption, label, colspec, note=None,
                env="table", small=True, fit=None):
    """Write one LaTeX table.

    `fit` wraps the tabular in a shrink-to-\textwidth box so a wide table cannot run off the
    page. It shrinks ONLY if the natural width overflows, never magnifies. Default: automatic
    -- any table with more than 6 columns is fitted, which is where overflow starts on this
    document's geometry. (A 10-column table WAS clipped at the right page edge before this
    was added, and the first QA pass did not catch it because tectonic did not emit an
    Overfull warning for it.)
    """
    if fit is None:
        fit = len(header) > 6
    L = [rf"\begin{{{env}}}[htbp]", r"\centering"]
    if small:
        L.append(r"\small")
    L += [r"\caption{" + caption + "}", r"\label{" + label + "}"]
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
    L.append(rf"\end{{{env}}}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(L) + "\n")
    return path


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def mean_sd(row, metric):
    m, s = row.get(f"{metric}_mean"), row.get(f"{metric}_sd")
    f = FMT.get(metric, "{:.4f}")
    if m is None or (isinstance(m, float) and m != m):
        return "---"
    if s is None or (isinstance(s, float) and s != s):
        return f.format(m)
    return f"{f.format(m)} $\\pm$ {f.format(s)}"


def metric_header(metrics):
    return [f"{LABEL[m]} {ARROW[m]}" for m in metrics]
