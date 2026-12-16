"""
comparisons/reporting.py
========================
Every number in the IR3C report is produced here from `results_per_volume.csv`.
Nothing is ever copied by hand from terminal output (ir3_comparisons.md §18).

Reporting rules enforced by this module:
  * §9 Rule 1 -- every mean is reported as `mean +/- sd`, and the population is stated:
    the sd is across the N held-out TEST SUBJECTS. Each subject contributes one value per
    stratum, obtained by averaging that subject's cells inside the stratum first, so the sd
    is a between-subject sd and not an inflated between-cell sd.
  * §9 Rule 2 -- every comparable table has the SAME columns in the SAME order
    (protocol.METRIC_ORDER), and "missing slices only" and "whole volume" never appear in
    the same table.
  * §19 -- paired tests only where they are meaningful (all methods are scored on identical
    subjects and identical masks), with the test named and justified.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from . import protocol as P

DISPLAY_ORDER = ["nearest", "linear", "cubic", "bicubic", "I3Net", "ArSSR", "ArSSR_slowlr",
                 "IR3_matched", "IR3_full"]
PRETTY = {"nearest": "Nearest", "linear": "Linear", "cubic": "Cubic",
          "bicubic": "Bicubic", "I3Net": "I3Net",
          "ArSSR": "ArSSR", "ArSSR_slowlr": "ArSSR (slow-decay LR)",
          "IR3_matched": "IR3 (matched budget)",
          "IR3_full": "IR3 (full budget)"}
LEARNED = ["I3Net", "ArSSR", "ArSSR_slowlr", "IR3_matched", "IR3_full"]


# --------------------------------------------------------------------------- #
#  assemble
# --------------------------------------------------------------------------- #
def collect(run_dir):
    """Concatenate every per-method result file into ONE per-volume table (§18)."""
    files = sorted(glob.glob(os.path.join(run_dir, "results_*.csv")))
    files = [f for f in files if os.path.basename(f) != "results_per_volume.csv"]
    if not files:
        raise FileNotFoundError(f"no results_*.csv in {run_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["R"] = df["nominal_R"].astype(int)
    df["method"] = df["method"].astype(str)
    keep = ["subject", "method", "R", "mask_family", "region", "K_retained",
            "n_scored_slices", "evaluated_foreground_voxel_count"] + \
           [c for c in P.METRIC_ORDER if c in df.columns] + \
           [c for c in ("mse_masked", "mse_unmasked", "grad_mae", "laplacian_mae",
                        "selected_step") if c in df.columns]
    df = df[[c for c in keep if c in df.columns]]
    out = os.path.join(run_dir, "results_per_volume.csv")
    df.sort_values(["region", "method", "R", "mask_family", "subject"]).to_csv(out, index=False)
    return df, out, files


# --------------------------------------------------------------------------- #
#  aggregation:  cells -> per subject -> mean +/- sd across subjects
# --------------------------------------------------------------------------- #
def per_subject(df, metrics=None):
    metrics = [m for m in (metrics or P.METRIC_ORDER) if m in df.columns]
    return df.groupby(["method", "subject"], as_index=False)[metrics].mean()


def agg(df, metrics=None):
    """mean +/- sd across TEST SUBJECTS, with n."""
    metrics = [m for m in (metrics or P.METRIC_ORDER) if m in df.columns]
    ps = per_subject(df, metrics)
    rows = []
    for m, g in ps.groupby("method"):
        r = dict(method=m, n_subjects=int(g.subject.nunique()),
                 n_cells=int((df.method == m).sum()))
        for k in metrics:
            r[f"{k}_mean"] = float(g[k].mean())
            r[f"{k}_sd"] = float(g[k].std(ddof=1))
        rows.append(r)
    out = pd.DataFrame(rows)
    out["_o"] = out.method.map(lambda x: DISPLAY_ORDER.index(x)
                               if x in DISPLAY_ORDER else 99)
    return out.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def _fmt(v, sd, k):
    if not np.isfinite(v):
        return "n/a"
    d = 4 if k in ("ssim", "ssim_B_brain_bbox") else (5 if k in ("nmse", "bg_haze") else 3)
    if k == "mae":
        d = 4
    return f"{v:.{d}f} $\\pm$ {sd:.{d}f}"


def _fmt_md(v, sd, k):
    if not np.isfinite(v):
        return "n/a"
    d = 4 if k in ("ssim", "ssim_B_brain_bbox") else (5 if k in ("nmse", "bg_haze") else 3)
    if k == "mae":
        d = 4
    return f"{v:.{d}f} ± {sd:.{d}f}"


def table(df_subset, metrics=None, na_methods=(), title=""):
    """One results table as a DataFrame of formatted `mean +/- sd` strings.

    A method listed in `na_methods` is NOT applicable to this stratum, so its rows are
    dropped from the data before aggregating and it appears only as an explicit "N/A" row.
    Without this, a method scored on a sub-stratum (e.g. I3Net, which can only run on U0)
    would silently contribute its easier sub-stratum average to a table whose other rows
    average over everything -- the exact structural inconsistency §9 Rule 2 forbids.
    """
    metrics = [m for m in (metrics or P.METRIC_ORDER) if m in df_subset.columns]
    if na_methods:
        df_subset = df_subset[~df_subset.method.isin(list(na_methods))]
    a = agg(df_subset, metrics)
    rows = []
    for _, r in a.iterrows():
        row = {"Model": PRETTY.get(r.method, r.method), "n": int(r.n_subjects)}
        for k in metrics:
            row[P.METRIC_LABELS.get(k, k)] = _fmt_md(r[f"{k}_mean"], r[f"{k}_sd"], k)
        rows.append(row)
    for m in na_methods:
        row = {"Model": PRETTY.get(m, m) + " *", "n": 0}
        for k in metrics:
            row[P.METRIC_LABELS.get(k, k)] = "N/A"
        rows.append(row)
    return pd.DataFrame(rows), a


def best_mask(a, metrics):
    """Which method wins each metric (for bolding)."""
    out = {}
    for k in metrics:
        col = a[f"{k}_mean"]
        if not col.notna().any():
            continue
        out[k] = a.loc[col.idxmax() if P.METRIC_HIGHER_IS_BETTER[k] else col.idxmin(),
                       "method"]
    return out


# --------------------------------------------------------------------------- #
#  paired statistics (§19)
# --------------------------------------------------------------------------- #
def paired(df, a_method, b_method, metric="psnr_masked"):
    """Paired comparison on the shared (subject, R, family) index.

    Paired because every method is scored on identical subjects with identical masks.
    Wilcoxon signed-rank (not a t-test) because per-cell differences are not assumed
    normal; effect size is reported as the mean difference and the win rate, so the test
    is never the only evidence.
    """
    key = ["subject", "R", "mask_family"]
    A = df[df.method == a_method].set_index(key)[metric]
    B = df[df.method == b_method].set_index(key)[metric]
    com = A.index.intersection(B.index)
    if len(com) < 10:
        return None
    d = (A.loc[com] - B.loc[com]).values
    d = d[np.isfinite(d)]
    from scipy import stats
    try:
        p = float(stats.wilcoxon(d).pvalue)
    except Exception:
        p = float("nan")
    return dict(comparison=f"{a_method} - {b_method}", metric=metric, n_pairs=int(len(d)),
                mean_delta=float(np.mean(d)), sd_delta=float(np.std(d, ddof=1)),
                median_delta=float(np.median(d)), win_rate=float((d > 0).mean()),
                wilcoxon_p=p)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values for a family of comparisons."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for i, o in enumerate(order):
        running = max(running, (m - i) * p[o])
        adj[o] = min(1.0, running)
    return adj


# --------------------------------------------------------------------------- #
#  training diagnostics (§4, §15)
# --------------------------------------------------------------------------- #
def training_table(run_dir, cfg):
    rows = []
    for f in sorted(glob.glob(os.path.join(run_dir, "selected_*.json"))):
        name = os.path.basename(f)[len("selected_"):-len(".json")]
        if name in ("I3Net",):
            continue
        s = json.load(open(f))
        rows.append(dict(
            model=name,
            budget_steps=s.get("budget", {}).get("total_steps",
                                                 s.get("total_steps_planned", np.nan)),
            stopped_at_step=s.get("stopped_at_step", s.get("selected_step")),
            best_step=s.get("selected_step"),
            best_val_psnr=s.get("selected_macro_psnr"),
            best_val_ssim=s.get("selected_macro_ssim"),
            n_checkpoints=s.get("n_candidates"),
            stop_reason=s.get("stop_reason", "reused prior run"),
            still_improving_at_stop=s.get("still_improving_at_stop"),
            training_hours=s.get("training_hours"),
            peak_gpu_gb=s.get("peak_gpu_gb")))
    return pd.DataFrame(rows)


def curves_figure(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted(glob.glob(os.path.join(run_dir, "val_per_checkpoint_*.csv")))
    if not files:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for f in files:
        d = pd.read_csv(f)
        nm = os.path.basename(f)[len("val_per_checkpoint_"):-len(".csv")]
        axes[0].plot(d.step, d.macro_psnr, marker="o", ms=3, label=nm)
        axes[1].plot(d.step, d.macro_ssim_bbox, marker="o", ms=3, label=nm)
        axes[0].axhline(d.linear_macro_psnr.iloc[0], ls=":", lw=0.8, color="grey")
    for ax, t in zip(axes, ["validation macro brain-masked PSNR (dB)",
                            r"validation macro SSIM$_\mathrm{bbox}$"]):
        ax.set_xlabel("optimisation step"); ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(run_dir, "training_curves.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def loss_figure(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted(glob.glob(os.path.join(run_dir, "train_history_*.csv")))
    if not files:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for f in files:
        d = pd.read_csv(f)
        nm = os.path.basename(f)[len("train_history_"):-len(".csv")]
        tl = d.dropna(subset=["train_loss"]) if "train_loss" in d else d.iloc[:0]
        if len(tl):
            axes[0].plot(tl.step, tl.train_loss, lw=1.0, label=nm)
        if "lr" in d:
            axes[1].plot(d.step, d.lr, lw=1.0, label=nm)
    axes[0].set_yscale("log"); axes[0].set_title("training loss (L1)", fontsize=10)
    axes[1].set_yscale("log"); axes[1].set_title("learning rate", fontsize=10)
    for ax in axes:
        ax.set_xlabel("optimisation step"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(run_dir, "training_loss.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
#  the report
# --------------------------------------------------------------------------- #
def _md(df):
    return df.to_markdown(index=False)


def make_all(run_dir, cfg, project):
    from .report_text import write_report
    df, out_csv, files = collect(run_dir)
    print(f"[report] {len(df)} rows from {len(files)} method files -> {out_csv}", flush=True)
    write_report(run_dir, cfg, project, df)
