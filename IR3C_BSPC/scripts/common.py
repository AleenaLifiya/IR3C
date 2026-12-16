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

# IXI-tiny scored inside its brain label (P17, IR3C_MedIA_experiments/p17_ixi_brainmask.py):
# every IXI method re-run from its frozen checkpoint; the "head" rows reproduce the sources
# above (gate < 1e-3 dB), the "brain" rows replace them in every IXI table once the run is done.
P17 = os.path.join(ROOT, "runs/IR3C_BSPC_P17_ixi_brainmask")
IXI_BRAIN = os.path.exists(os.path.join(P17, "STATUS.txt"))


def _p17(block):
    key = ("p17", block)
    if key not in _cache:
        d = pd.read_csv(os.path.join(P17, "metrics.csv"), low_memory=False)
        d = d[(d.block == block) & (d.scoring == "brain")].copy()
        d["subject"] = d.subject.astype(str)
        if block == "grid":
            d["R"] = d.R.astype(int)
            d["region"] = "missing"
        else:
            d["base_R"] = d.base_R.astype(int)
            d = d.rename(columns={"psnr_masked": "psnr"})
        _cache[key] = d
    return _cache[key]


# BraTS-GLI comparators re-selected on the full validation list (P18, 122 clean scans): the
# checkpoints whose pick changed (SAINT refinement stage, I3Net x2 and x4) were re-tested by
# IR3C_MedIA_experiments/p20_retest_comparators.py (every stage gated: the old picks
# reproduce the stored rows), and their rows replace the stored ones in every table and
# figure once the run is done. Unchanged picks keep their stored rows.
P20 = os.path.join(ROOT, "runs/IR3C_BSPC_P20_retest")
P21 = os.path.join(ROOT, "runs/IR3C_BSPC_P21_qual_newpicks")
FULLVAL = all(os.path.exists(os.path.join(P20, s, "DONE"))
              for s in ("grid", "reject", "ds_u0", "ds_rej", "real"))


# Ablation + IR3C re-selection on the same 122 scans (P19 ablations, P22 IR3C's own run).
# Changed picks: backbone "reduced bottleneck" epoch 23->24, A3_direct seed 42 epoch 8->9
# (guardrail rejects every trained epoch -> best trained, as the transfer fine-tunes already
# used), IR3C full budget step 28,773->30,024 (re-tested by p23_retest_ir3full.py, gated).
# The matched-budget IR3C used in every comparison did not change.
P19 = os.path.join(ROOT, "runs/IR3C_BSPC_P19_fullval_ablations")
P23 = os.path.join(ROOT, "runs/IR3C_BSPC_P23_ir3full_retest")
FULLVAL_ABL = (os.path.exists(os.path.join(P19, "STATUS.txt"))
               and os.path.exists(os.path.join(P23, "STATUS.txt")))
IR3_FULL_STEP = 30024 if FULLVAL_ABL else 28773


def p23(stage):
    """P23 rows (IR3C full budget, new pick) of one stage (grid, ds_u0)."""
    import glob
    fs = sorted(glob.glob(os.path.join(P23, stage, "*.csv")))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["subject"] = d.subject.astype(str)
    return d


def p20(stage):
    """Concatenated P20 rows of one stage (grid, reject, ds_u0, ds_rej, real, gap)."""
    import glob
    key = ("p20", stage)
    if key not in _cache:
        fs = sorted(glob.glob(os.path.join(P20, stage, "*.csv*")))
        d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        d["subject"] = d.subject.astype(str)
        _cache[key] = d
    return _cache[key]


def overlay(d, new, on, cols):
    """Rows of d matching `new` on `on` take new's `cols`; other rows are unchanged."""
    d = d.copy()
    idx = pd.MultiIndex.from_frame(d[on].astype(str))
    n = new.set_index(pd.MultiIndex.from_frame(new[on].astype(str)))
    hit = idx.isin(n.index)
    for c in cols:
        d.loc[hit, c] = n.loc[idx[hit], c].values
    return d


def ds_p11():
    """P11 brain-masked downstream rows (uniform), changed picks from P20."""
    d = pd.read_csv(os.path.join(ROOT, "runs/IR3C_MedIA_P11_brainmask_downstream/per_volume.csv"))
    if not FULLVAL:
        return d
    n = p20("ds_u0").rename(columns={"subject": "subject_id"})
    d = overlay(d, n, ["subject_id", "method", "R"], ["WT_dice", "TC_dice", "ET_dice"])
    if FULLVAL_ABL:
        n = p23("ds_u0").rename(columns={"subject": "subject_id"}).assign(method="IR3")
        d = overlay(d, n, ["subject_id", "method", "R"], ["WT_dice", "TC_dice", "ET_dice"])
    return d


def ds_p13():
    """P13 downstream rows after 30% rejection, changed picks from P20."""
    d = pd.read_csv(os.path.join(ROOT, "runs/IR3C_MedIA_P13_rejection_downstream/per_volume.csv"))
    if not FULLVAL:
        return d
    n = p20("ds_rej").rename(columns={"subject": "subject_id", "key": "cond",
                                      "psnr_masked": "psnr"})
    return overlay(d, n, ["subject_id", "method", "cond"],
                   ["psnr", "WT_dice", "TC_dice", "ET_dice"])


def load(ds):
    """All missing-region per-volume rows of one dataset, with matched IR3C appended."""
    if ds in _cache:
        return _cache[ds]
    if ds == "IXI" and IXI_BRAIN:
        _cache[ds] = _p17("grid")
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
    if ds == "BraTS" and FULLVAL:
        n = p20("grid").rename(columns={"key": "mask_family"})
        d = overlay(d, n, ["subject", "method", "R", "mask_family"], METRICS)
    if ds == "BraTS" and FULLVAL_ABL:
        n = p23("grid").rename(columns={"key": "mask_family"})
        d = overlay(d, n, ["subject", "method", "R", "mask_family"],
                    [m for m in METRICS if m in n.columns])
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
            "DCSRNmix": "DCSRN", "I3Net_impute": "I$^3$Net-imputation",
            "I3Net_subset": "I$^3$Net-subset",
            "SAINT_impute": "SAINT-imputation", "SAINT_subset": "SAINT-subset",
            "IR3C": "IR3C"}
#: publication names of the ablation arms (code name -> name used in text and tables);
#: the mapping is printed in the appendix (tab_codenames)
ARM_NAME = {"A0_ir3c": "IR3C (ablation reference)",
            "A1_unbounded": "Unbounded residual",
            "A2_nonzero_init": "Random output-layer initialisation",
            "A3_direct": "Direct output (no anchor)",
            "C1_uniform_only": "Uniform-only training",
            "C2_no_positional": "No geometry profiles",
            "C3_single_R": "Single-factor training ($R=4$)",
            "C4_binary_mask": "Kept-slice indicator only",
            "B1_no_background": "No background term",
            "B2_no_structure": "No structural term",
            "B3_no_gradient": "No gradient term"}
#: numbered citation for every learned comparator, attached to its first column in tables
CITE = {"DCSRN": r"~\citep{chen2018dcsrn}", "SAINT": r"~\citep{peng2020saint}",
        "ArSSR": r"~\citep{wu2023arssr}", "I$^3$Net": r"~\citep{song2024i3net}"}


def cited(nm):
    """Method name with its citation, for tables (workaround suffixes keep the citation)."""
    for k, c in CITE.items():
        if nm.startswith(k):
            return k + c + nm[len(k):]
    return nm


def load_sr(ds):
    key = ("sr", ds)
    if ds == "IXI" and IXI_BRAIN:
        return _p17("reject")
    if key not in _cache:
        p = os.path.join(SR_ROOT, ds, "metrics.csv")
        d = pd.read_csv(p) if os.path.exists(p) else None
        if ds == "BraTS" and FULLVAL:
            d["subject"] = d.subject.astype(str)
            n = p20("reject").rename(columns={"key": "cond", "psnr_masked": "psnr"})
            d = overlay(d, n, ["subject", "method", "cond"], ["psnr", "ssim", "mae"])
        _cache[key] = d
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
    if ds == "IXI" and IXI_BRAIN:
        return _p17("grid").query("method == 'A3_direct'")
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
TIGHT = {"tab_r16.tex", "tab_rejection_ssim.tex", "tab_anchor.tex", "tab_backbone.tex", "tab_formulation.tex",
         "tab_heldout.tex", "tab_cost.tex", "tab_budget.tex", "tab_lpips.tex"}


def fix_neg_zero(text):
    """'$-$0.00' and '-0.00' print as 0.00 (a rounded zero has no sign)."""
    import re
    return re.sub(r"\$-\$(0\.0+)(?=[\],])", r"\1", text)


def write(name, text):
    """Write a table. Narrow tables get footnotesize and reduced column padding."""
    if name in TIGHT:
        text = text.replace("\\small\n", "\\footnotesize\\setlength{\\tabcolsep}{3pt}\n", 1)
    text = fix_neg_zero(text)
    # a tall table* that may only go to a page top blocks every later float until \clearpage;
    # allow float pages as for the figures
    text = text.replace("\\begin{table*}[t]", "\\begin{table*}[!tp]").replace(
        "\\begin{table}[t]", "\\begin{table}[!tp]")
    if name in APPENDIX:                  # one-column appendix: keep tables after their text
        text = text.replace("table*}", "table}").replace("[!tp]", "[!htbp]", 1)
    os.makedirs(TABLES, exist_ok=True)
    p = os.path.join(TABLES, name)
    with open(p, "w") as fh:
        fh.write(text)
    print("  tables/" + name)


def sci(p):
    """p-value in LaTeX math, e.g. 3\\times10^{-14}."""
    m, e = f"{p:.0e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"
