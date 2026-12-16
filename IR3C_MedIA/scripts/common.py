#!/usr/bin/env python
"""Shared data layer for the IR3C MedIA manuscript.

Every number in the paper is computed from the stored per-volume CSVs through this module.
Nothing is typed by hand. Source files are opened read-only.

Conventions (applied to every table and figure)
-----------------------------------------------
* Region: foreground voxels of the MISSING slices only (``region == "missing"``).
* Aggregation: average the cells of a row within a subject FIRST, then report mean and
  standard deviation across subjects. Repeated masks of one subject are never treated as
  independent observations.
* Paired statistics: per-subject differences; mean, t-based 95% CI, Wilcoxon signed-rank,
  per-subject win rate, Holm correction within a table.
* Checkpoint: IR3C is the BUDGET-MATCHED model everywhere (BraTS ``IR3_matched`` at
  step 12,510; IXI and OAIZIB fine-tuned FROM that checkpoint, ``*_matchedinit``).
  Full-budget IR3C appears only in the budget-sensitivity appendix table and as a
  reference row of the downstream table (matched rows from the P2 re-run).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/path/to/IR3C"
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
TABLES = os.path.join(PAPER, "tables")
FIGS = os.path.join(PAPER, "figs")

DATASETS = ["BraTS", "OAIZIB", "IXI"]
DS_LABEL = {"BraTS": "BraTS-GLI", "OAIZIB": "OAIZIB", "IXI": "IXI-tiny"}
DS_N = {"BraTS": 88, "OAIZIB": 103, "IXI": 100}
FAMILIES = ["U0", "U1", "U2", "U3", "U4", "U5", "U6"]
NONUNIFORM = FAMILIES[1:]
TRAIN_R = [2, 4, 8]

SRC = {
    "BraTS": os.path.join(ROOT, "IR3C_more_comparisons/metrics/results_combined.csv"),
    "OAIZIB": os.path.join(ROOT, "IR3C_experiments_V2/stage2_finetune/OAIZIB/metrics/"
                                 "results_combined_v2.csv"),
    "IXI": os.path.join(ROOT, "IR3C_experiments_V2/stage2_finetune/IXI/metrics/"
                              "results_combined_v2.csv"),
}
# Budget-matched IR3C for the transfer datasets. Same protocol as the V2 CSVs: the linear
# rows of these files reproduce the V2 linear rows exactly (max |dPSNR| = 0.0 dB).
MATCHED = {
    "OAIZIB": os.path.join(ROOT, "runs/IR3C_OAIZIB_09Sept_fulltrain_matchedinit/"
                                 "IR3C_OAIZIB_09Sept_fulltrain_matchedinit_results_per_volume.csv"),
    "IXI": os.path.join(ROOT, "runs/IR3C_IXItiny_08Sept_matchedinit/"
                              "IR3C_IXItiny_08Sept_matchedinit_results_per_volume.csv"),
}
# SA-INR (P8, IR3C_MedIA_experiments/p8_sainr/): BraTS trained under the matched protocol,
# IXI and OAIZIB fine-tuned from it. Same test grid as the sources above (K_retained checked
# cell by cell). A dataset whose run has not finished has no file; its cells print as pending.
SAINR = {
    "BraTS": os.path.join(ROOT, "runs/IR3C_MedIA_P8_sainr/metrics/results_SA-INR.csv"),
    "OAIZIB": os.path.join(ROOT, "runs/IR3C_MedIA_P8_sainr/OAIZIB/metrics/results_SA-INR.csv"),
    "IXI": os.path.join(ROOT, "runs/IR3C_MedIA_P8_sainr/IXI/metrics/results_SA-INR.csv"),
}

# SAINT and I3Net on the irregular families U1-U6 (P12, IR3C_MedIA_experiments/
# p12_uniform_workaround_families.py): the frozen uniform checkpoints run through workaround A
# (stride-R grid filled by linear interpolation, acquired slices copied back), the same
# imputation used under slice rejection. U0 stays the native model.
P12 = os.path.join(ROOT, "runs/IR3C_MedIA_P12_uniform_workaround")

# SA-INR is out of the manuscript (2026-11-23). Its results and code are kept; True restores it.
USE_SAINR = False


def active(rows):
    return [r for r in rows if USE_SAINR or r != "SA-INR"]


# display name -> method selector. ``per_R`` picks one checkpoint per factor.
def method_specs(ds):
    return [x for x in _method_specs(ds) if x[0] in active([x[0]])]


def _method_specs(ds):
    if ds == "BraTS":
        return [("Nearest", {"m": "nearest"}),
                ("Linear", {"m": "linear"}),
                ("Cubic spline", {"m": "cubic"}),
                ("Bicubic", {"m": "bicubic"}),
                ("DCSRN", {"m": "DCSRN_mixed"}),
                ("ArSSR", {"m": "ArSSR_slowlr"}),
                ("SA-INR", {"m": "SA-INR"}),
                ("I$^3$Net", {"m": "I3Net", "irr": "I3Net_impute"}),
                ("SAINT", {"m": "SAINT", "irr": "SAINT_impute"}),
                ("IR3C", {"m": "IR3_matched"})]
    mix = ({2: "DCSRNmix_x2_besttrained", 4: "DCSRNmix_x4", 8: "DCSRNmix_x8"}
           if ds == "OAIZIB" else
           {2: "DCSRNmix_x2_besttrained", 4: "DCSRNmix_x4_besttrained",
            8: "DCSRNmix_x8_besttrained"})
    return [("Nearest", {"m": "nearest"}),
            ("Linear", {"m": "linear"}),
            ("Cubic spline", {"m": "cubic"}),
            ("Bicubic", {"m": "bicubic"}),
            ("DCSRN", {"per_R": mix}),
            ("ArSSR", {"m": "ArSSR_slowlr"}),
            ("SA-INR", {"m": "SA-INR"}),
            ("I$^3$Net", {"m": "I3Net", "irr": "I3Net_impute"}),
            ("SAINT", {"m": "SAINT_rfn", "irr": "SAINT_impute"}),
            ("IR3C", {"m": "IR3C_matched"})]


# natively undefined off a regular grid; on U1-U6 they are scored through workaround A (P12)
UNIFORM_ONLY = {"I$^3$Net", "SAINT"}
METRICS = ["psnr_masked", "ssim", "nmse", "mae"]

_cache: dict = {}


def load(ds):
    """All missing-region per-volume rows of one dataset, with matched IR3C appended."""
    if ds in _cache:
        return _cache[ds]
    d = pd.read_csv(SRC[ds], low_memory=False)
    d = d[d.region == "missing"].copy()
    if ds in MATCHED:
        m = pd.read_csv(MATCHED[ds], low_memory=False)
        m = m[(m.region == "missing") & (m.method == f"IR3C_{ds}")].copy()
        m["method"] = "IR3C_matched"
        d = pd.concat([d, m], ignore_index=True, sort=False)
    w = pd.concat(pd.read_csv(os.path.join(P12, ds, "families", f))
                  for f in sorted(os.listdir(os.path.join(P12, ds, "families"))))
    w = w[w.method.isin(["SAINT_impute", "I3Net_impute"]) & w.mask_family.isin(NONUNIFORM)]
    d = pd.concat([d, w.assign(region="missing", subject=w.subject.astype(str))],
                  ignore_index=True, sort=False)
    if USE_SAINR and os.path.exists(SAINR[ds]):
        s = pd.read_csv(SAINR[ds], low_memory=False)
        d = pd.concat([d, s[s.region == "missing"]], ignore_index=True, sort=False)
    _cache[ds] = d
    return d


def select(ds, spec, families=FAMILIES, Rs=TRAIN_R):
    d = load(ds)
    if "irr" in spec:
        sub = pd.concat([d[(d.method == spec["m"]) & (d.mask_family == "U0")],
                         d[(d.method == spec["irr"]) & d.mask_family.isin(NONUNIFORM)]])
    elif "m" in spec:
        sub = d[d.method == spec["m"]]
    else:
        sub = pd.concat([d[(d.method == nm) & (d.R == R)] for R, nm in spec["per_R"].items()])
    return sub[sub.mask_family.isin(families) & sub.R.isin(Rs)]


def per_subject(ds, spec, families=FAMILIES, Rs=TRAIN_R, metric="psnr_masked"):
    """Per-subject mean of `metric` over the selected cells (Series indexed by subject)."""
    sub = select(ds, spec, families, Rs)
    if sub.empty:
        return None
    return sub.groupby("subject")[metric].mean()


def mean(s):
    """Mean of a per-subject Series; NaN for a pending (None) cell."""
    return np.nan if s is None else float(s.mean())


def mean_sd(s):
    return (np.nan, np.nan) if s is None else (float(s.mean()), float(s.std(ddof=1)))


def paired(a, b):
    """a - b over common subjects: mean, CI half-width, Wilcoxon p, win rate, n."""
    j = pd.concat([a, b], axis=1, join="inner").dropna()
    diff = (j.iloc[:, 0] - j.iloc[:, 1]).values
    n = len(diff)
    m = float(diff.mean())
    hw = float(stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n))
    try:
        p = float(stats.wilcoxon(diff).pvalue)
    except ValueError:
        p = 1.0
    return dict(mean=m, lo=m - hw, hi=m + hw, p=p, win=float((diff > 0).mean()), n=n)


def holm(pvals):
    """Holm-adjusted p-values, in input order."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ------------------------------------------------------------------ slice rejection
SR_ROOT = os.path.join(ROOT, "runs/IR3C_SliceReject_all")
# learned comparators in publication order (DCSRN 2018, SAINT 2020, ArSSR 2023, I3Net 2024);
# IR3C is always last
SR_METHODS = ["linear", "bicubic", "DCSRNmix", "SAINT_impute", "SAINT_subset", "ArSSR",
              "I3Net_impute", "I3Net_subset", "IR3C"]
SR_LABEL = {"linear": "Linear", "bicubic": "Bicubic", "ArSSR": "ArSSR",
            "DCSRNmix": "DCSRN", "I3Net_impute": "I$^3$Net + imputation",
            "I3Net_subset": "I$^3$Net, uniform subset",
            "SAINT_impute": "SAINT + imputation", "SAINT_subset": "SAINT, uniform subset",
            "IR3C": "IR3C"}


def load_sr(ds):
    key = ("sr", ds)
    if key not in _cache:
        p = os.path.join(SR_ROOT, ds, "metrics.csv")
        _cache[key] = pd.read_csv(p) if os.path.exists(p) else None
    return _cache[key]


def sr_per_subject(ds, method, R, pattern, p, metric="psnr"):
    d = load_sr(ds)
    if d is None:
        return None
    pat = "none" if p == 0 else pattern
    s = d[(d.method == method) & (d.base_R == R) & (d.pattern == pat) & np.isclose(d.p, p)]
    return None if s.empty else s.set_index("subject")[metric]


# ------------------------------------------------------------------ LaTeX helpers
# ------------------------------------------------------------------ P3 ablations
# BraTS test scoring of every ablation arm (IR3C_MedIA_experiments/p3_evaluate.py): one CSV
# per tag, missing + whole region, 88 subjects x U0..U6 x R {2,4,8,16} + the R=4 30% burst
# rejection condition (cond "R4_burst_p30"). x0_* columns are the linear anchor.
P3_EVAL = os.path.join(ROOT, "runs/IR3C_MedIA_P3_ablations/eval")
P3_REJ = "R4_burst_p30"
# A3_direct fine-tuned on the transfer datasets (p3_a3_finetune.py); test-stage CSVs
P3_A3FT = {
    "OAIZIB": os.path.join(ROOT, "runs/IR3C_MedIA_P3_A3direct_OAIZIB/metrics/"
                                 "results_IR3C_OAIZIB.csv"),
    "IXI": os.path.join(ROOT, "runs/IR3C_MedIA_P3_A3direct_IXI/metrics/results_IR3C_IXI.csv"),
}
P3_DOWNSTREAM = os.path.join(ROOT, "runs/IR3C_MedIA_P3_loss_downstream/"
                                   "downstream_segmentation_per_volume.csv")


def load_p3(tag):
    key = ("p3", tag)
    if key not in _cache:
        d = pd.read_csv(os.path.join(P3_EVAL, f"results_{tag}.csv"), low_memory=False)
        _cache[key] = d[d.region == "missing"].copy()
    return _cache[key]


def p3_per_subject(tag, families=FAMILIES, Rs=TRAIN_R, metric="psnr_masked", rejection=False):
    """Per-subject mean over the grid cells (or the rejection cell) of one P3 tag."""
    d = load_p3(tag)
    sub = (d[d.cond == P3_REJ] if rejection else
           d[(d.cond != P3_REJ) & d.mask_family.isin(families) & d.R.isin(Rs)])
    return sub.groupby("subject")[metric].mean()


def load_a3ft(ds):
    """A3_direct fine-tuned on `ds`, missing region, or None until the run has finished."""
    p = P3_A3FT.get(ds)
    if p is None or not os.path.exists(p):
        return None
    d = pd.read_csv(p, low_memory=False).rename(columns={"nominal_R": "R"})
    return d[d.region == "missing"]


# ------------------------------------------------------------------ P4 leave-one-family-out
# One IR3C per held-out family (IR3C_MedIA_experiments/p4_lofo.py), scored by p3_evaluate.py.
P4_EVAL = os.path.join(ROOT, "runs/IR3C_MedIA_P4_lofo/eval")


def p4_per_subject(fam, Rs=TRAIN_R, metric="psnr_masked"):
    """Model trained without `fam`, scored on `fam`; None until its evaluation has finished."""
    p = os.path.join(P4_EVAL, f"results_LOFO_{fam}.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p, low_memory=False)
    d = d[(d.region == "missing") & (d.cond != P3_REJ) & (d.mask_family == fam) & d.R.isin(Rs)]
    return d.groupby("subject")[metric].mean()


def f2(v, dec=2):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{dec}f}"


def signed(v, dec=2):
    if abs(v) < 0.5 * 10 ** (-dec):
        return f"{0:.{dec}f}"
    s = f"{v:+.{dec}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s.replace("+", "$+$")


APPENDIX = {"tab_detail.tex", "tab_lpips.tex", "tab_rejection_absolute.tex", "tab_budget.tex"}
TIGHT = {"tab_r16.tex", "tab_anchor.tex", "tab_backbone.tex", "tab_formulation.tex",
         "tab_heldout.tex", "tab_cost.tex", "tab_budget.tex", "tab_lpips.tex"}


def fix_neg_zero(text):
    """'$-$0.00' and '-0.00' print as 0.00 (a rounded zero has no sign)."""
    return text.replace("$-$0.00]", "0.00]").replace("$-$0.00,", "0.00,").replace(
        "[$-$0.00", "[0.00")


def write(name, text):
    """Write a table. Narrow tables get footnotesize and reduced column padding."""
    if name in TIGHT:
        text = text.replace("\\small\n", "\\footnotesize\\setlength{\\tabcolsep}{3pt}\n", 1)
    text = fix_neg_zero(text)
    if name in APPENDIX:                  # one-column appendix: keep tables after their text
        text = text.replace("table*}", "table}").replace("[pos=t]", "[pos=!htbp]")
    os.makedirs(TABLES, exist_ok=True)
    p = os.path.join(TABLES, name)
    with open(p, "w") as fh:
        fh.write(text)
    print("  tables/" + name)


def sci(p):
    """p-value in LaTeX math, e.g. 3\\times10^{-14}."""
    m, e = f"{p:.0e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"
