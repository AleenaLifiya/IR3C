#!/usr/bin/env python
"""Write every LaTeX table of the IR3C MedIA manuscript from the stored per-volume CSVs.

Run:  python scripts/make_tables.py

Completed experiments are computed here. Experiments that have NOT been run are written as
tables whose cells read \\tbd on a shaded row, so the manuscript shows exactly what is
missing. No pending cell is ever filled with an estimate.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

TBD = r"\tbd"
NA = object()   # cell where the method is undefined (printed as ---)


def bold_idx(vals, higher=True):
    arr = np.array([np.nan if v is None else v for v in vals], float)
    if np.all(np.isnan(arr)):
        return -1
    return int(np.nanargmax(arr) if higher else np.nanargmin(arr))


def bold_set(vals, higher=True, dec=2):
    """Indices of the best value at the printed precision, so displayed ties are all bold."""
    arr = np.array([np.nan if v is None else round(v, dec) for v in vals], float)
    if np.all(np.isnan(arr)):
        return set()
    b = np.nanmax(arr) if higher else np.nanmin(arr)
    return {i for i, v in enumerate(arr) if v == b}


def star(p):
    """Significance marker after Holm correction."""
    return r"$^{\ast}$" if p < 0.05 else ""


# =========================================================================== Table 1
def tab_datasets():
    """Dataset facts. Grids and spacings were read from the NIfTI headers; splits from
    the run manifests."""
    t = r"""\begin{table*}[t]
\caption{Datasets and partitions (numbers of volumes). ``Reconstruction axis'' is the axis
along which slices are removed, with its number of slices $D$ and spacing. Test volumes are
never used for training, early stopping or checkpoint selection.}
\label{tab:datasets}
\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllllrrr@{}}
\toprule
Dataset & Anatomy, contrast & Grid (voxels) & Spacing (mm) & Reconstruction axis & Train & Val. & Test \\
\midrule
BraTS-GLI & Brain, T2-FLAIR & $240\times240\times153^{a}$ & $1.0\times1.0\times1.0$ & axial; $D=153$, 1.0\,mm & 1251 & 6 & 88 \\
OAIZIB & Knee, 3D DESS & $160\times384\times384$ & $0.70\times0.36\times0.36$ & sagittal; $D=160$, 0.70\,mm & 374 & 30 & 103 \\
IXI-tiny & Brain, T1-weighted & $83\times44\times55$ & $2.18\times4.13\times3.95$ & axial; $D=83$, 2.18\,mm$^{b}$ & 436 & 30 & 100 \\
\bottomrule
\end{tabular*}
\par\smallskip
{\footnotesize $^{a}$Central crop of the native 155 axial slices. BraTS-GLI partitions
count scans: 1251, 6 and 88 volumes from 1133, 4 and 82 patients. $^{b}$$R=2$, 4 and 8
correspond to slice spacings of 4.36, 8.72 and 17.44\,mm.}
\end{table*}
"""
    C.write("tab_datasets.tex", t)


# =========================================================================== Table 2
# learned comparators in publication order (DCSRN 2018, SAINT 2020, ArSSR 2023, I3Net 2024);
# IR3C is the last row of every table
UNIFORM_ROWS = C.active(["Linear", "Cubic spline", "Bicubic", "DCSRN", "SAINT", "ArSSR",
                         "SA-INR", "I$^3$Net", "IR3C"])
DIRECT_ROW = "Direct output (no anchor)"


def direct_u0(ds, R, metric):
    """A3_direct (seed 42) on U0 at factor R: the P3 BraTS scoring, or the fine-tuned run on
    OAIZIB / IXI-tiny. None while that run is pending."""
    if ds == "BraTS":
        return C.p3_per_subject(A3_S42, ["U0"], [R], metric)
    d = C.load_a3ft(ds)
    if d is None:
        return None
    sub = d[(d.mask_family == "U0") & (d.R == R)]
    return sub.groupby("subject")[metric].mean()


def sd_row(series, dec):
    """Second row under a mean row: the across-volume standard deviation of every cell."""
    return (r" & " + " & ".join(
        r"{\scriptsize$\pm$" + f"{s.std(ddof=1):.{dec}f}" + "}" for s in series) + r" \\[0.4ex]")


def tab_uniform():
    """Uniform sampling by factor. PSNR block and SSIM block (mean, SD underneath);
    IR3C - SAINT paired row."""
    cols = [(ds, R) for ds in C.DATASETS for R in C.TRAIN_R]
    out = {}
    for metric in ("psnr_masked", "ssim"):
        table = {}
        for ds in C.DATASETS:
            specs = dict(C.method_specs(ds))
            for R in C.TRAIN_R:
                for nm in UNIFORM_ROWS:
                    table[(nm, ds, R)] = C.per_subject(ds, specs[nm], ["U0"], [R], metric)
        out[metric] = table

    def block(metric, dec):
        tab = out[metric]
        lines = []
        best = {c: bold_idx([C.mean(tab[(nm,) + c]) for nm in UNIFORM_ROWS]) for c in cols}
        for i, nm in enumerate(UNIFORM_ROWS):
            if nm == "IR3C":
                # unranked IR3C-network ablation sits just above IR3C, which stays last
                dv = [direct_u0(ds, R, metric) for ds, R in cols]
                lines.append(DIRECT_ROW + r"$^{\dagger}$ & " +
                             " & ".join(f"{v.mean():.{dec}f}" for v in dv) + r" \\")
                lines.append(sd_row(dv, dec))
            cells = []
            for c in cols:
                s = f"{C.mean(tab[(nm,) + c]):.{dec}f}"
                cells.append(r"\textbf{" + s + "}" if best[c] == i else s)
            name = r"\textbf{IR3C (ours)}" if nm == "IR3C" else C.cited(nm)
            lines.append(name + " & " + " & ".join(cells) + r" \\")
            lines.append(sd_row([tab[(nm,) + c] for c in cols], dec))
        return lines

    # paired IR3C - SAINT on PSNR, Holm over the nine columns
    pr = [C.paired(out["psnr_masked"][("IR3C",) + c], out["psnr_masked"][("SAINT",) + c])
          for c in cols]
    padj = C.holm([p["p"] for p in pr])
    dl = [f"{C.signed(p['mean'])}{star(q)}" for p, q in zip(pr, padj)]
    wins = [f"{100 * p['win']:.0f}" for p in pr]

    head = (r"& \multicolumn{3}{c}{BraTS-GLI ($n=88$)} & \multicolumn{3}{c}{OAIZIB ($n=103$)}"
            r" & \multicolumn{3}{c}{IXI-tiny ($n=100$)} \\" "\n"
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}" "\n"
            "Method" + " & $R=2$ & $R=4$ & $R=8$" * 3 + r" \\")
    t = [r"\begin{table*}[t]",
         r"\caption{Reconstruction on uniform sampling (U0). Each cell is the mean over test "
         r"volumes, with the standard deviation across volumes underneath. Bold marks the "
         r"best method per column. The last two rows compare IR3C with SAINT: the mean "
         r"paired PSNR difference (an asterisk marks a Holm-adjusted Wilcoxon $p<0.05$) and "
         r"the percentage of volumes in which IR3C has the higher PSNR. $^{\dagger}$The IR3C "
         r"network trained to output the image directly (Section~\ref{sec:pending-form}); "
         r"not ranked.}",
         r"\label{tab:uniform}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccc@{}}",
         r"\toprule", head, r"\midrule",
         r"\multicolumn{10}{@{}l}{\textit{PSNR (dB) $\uparrow$}} \\"]
    t += block("psnr_masked", 2)
    t += [r"\midrule", r"\multicolumn{10}{@{}l}{\textit{SSIM $\uparrow$}} \\"]
    t += block("ssim", 3)
    t += [r"\midrule",
          r"$\Delta$PSNR, IR3C $-$ SAINT & " + " & ".join(dl) + r" \\",
          r"Volumes favouring IR3C (\%) & " + " & ".join(wins) + r" \\",
          r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_uniform.tex", "\n".join(t))
    return pr


# =========================================================================== Table 4
FAM_ROWS = C.active(["Linear", "Cubic spline", "Bicubic", "DCSRN", "SAINT", "ArSSR", "SA-INR",
                     "I$^3$Net", "IR3C"])
FAM_NAME = {"SAINT": "SAINT-imputation", "I$^3$Net": "I$^3$Net-imputation"}


def _tab_families(metric, dec, name, label, what):
    cols = C.FAMILIES + ["U1--U6"]
    t = [r"\begin{table*}[t]",
         r"\caption{" + what + r" by sampling family, pooled over $R\in\{2,4,8\}$. U0 is "
         r"uniform; U1--U6 are irregular (Section~\ref{sec:families}). SAINT and I$^3$Net "
         r"are run natively on U0 and with imputation on U1--U6 "
         r"(Section~\ref{sec:baselines}). Each cell is the mean over test volumes, with the "
         r"standard deviation across volumes underneath. The last row of each block is the "
         r"mean paired difference between IR3C and the strongest comparator in that column. "
         r"Bold marks the best method per column.}",
         r"\label{" + label + "}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
         r"\toprule",
         "Method & " + " & ".join(cols) + r" \\",
         r"\midrule"]
    summary = {}
    for k, ds in enumerate(C.DATASETS):
        specs = dict(C.method_specs(ds))
        grid = {}
        for nm in FAM_ROWS:
            for c in cols:
                fams = C.NONUNIFORM if c == "U1--U6" else [c]
                grid[(nm, c)] = C.per_subject(ds, specs[nm], fams, metric=metric)
        if k:
            t.append(r"\midrule")
        t.append(r"\multicolumn{9}{@{}l}{\textit{" + C.DS_LABEL[ds] + r"}} \\")
        best = {c: bold_idx([C.mean(grid[(nm, c)]) for nm in FAM_ROWS]) for c in cols}
        for i, nm in enumerate(FAM_ROWS):
            cells = []
            for c in cols:
                s = f"{C.mean(grid[(nm, c)]):.{dec}f}"
                cells.append(r"\textbf{" + s + "}" if best[c] == i else s)
            lab = r"\textbf{IR3C (ours)}" if nm == "IR3C" else C.cited(FAM_NAME.get(nm, nm))
            t.append(lab + " & " + " & ".join(cells) + r" \\")
            t.append(sd_row([grid[(nm, c)] for c in cols], dec))
        dcells = []
        for c in cols:
            others = [nm for nm in FAM_ROWS if nm != "IR3C"]
            ref = max(others, key=lambda nm: C.mean(grid[(nm, c)]))
            p = C.paired(grid[("IR3C", c)], grid[(ref, c)])
            dcells.append(f"{C.signed(p['mean'], dec)}")
            summary[(ds, c)] = (ref, p)
        t.append(r"$\Delta$ vs.\ best comparator & " + " & ".join(dcells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write(name, "\n".join(t))
    return summary


def tab_families():
    return _tab_families("psnr_masked", 2, "tab_families.tex", "tab:families", "PSNR (dB)")


def tab_families_ssim():
    return _tab_families("ssim", 3, "tab_families_ssim.tex", "tab:families-ssim", "SSIM")


# =========================================================================== Table 5 (R=16)
def tab_r16():
    rows = ["Linear", "Cubic spline", "Bicubic", "ArSSR", "IR3C"]
    cols = [(ds, f) for ds in C.DATASETS for f in ("U0", "all")]
    vals = {}
    for ds in C.DATASETS:
        specs = dict(C.method_specs(ds))
        for nm in rows:
            vals[(nm, ds, "U0")] = C.per_subject(ds, specs[nm], ["U0"], [16])
            vals[(nm, ds, "all")] = C.per_subject(ds, specs[nm], C.FAMILIES, [16])
    best = {c: bold_idx([vals[(nm,) + c].mean() for nm in rows]) for c in cols}
    t = [r"\begin{table}[t]",
         r"\caption{Unseen sparsity, $R=16$. PSNR (dB), mean over test volumes. ``All'' pools "
         r"U0--U6. DCSRN and I$^3$Net use factor-specific models and have no $R=16$ model; "
         r"SAINT was not evaluated at this factor.}",
         r"\label{tab:r16}",
         r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccccc@{}}",
         r"\toprule",
         r"& \multicolumn{2}{c}{BraTS-GLI} & \multicolumn{2}{c}{OAIZIB} & \multicolumn{2}{c}{IXI-tiny} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Method & U0 & All & U0 & All & U0 & All \\", r"\midrule"]
    for i, nm in enumerate(rows):
        cells = []
        for c in cols:
            s = f"{vals[(nm,) + c].mean():.2f}"
            cells.append(r"\textbf{" + s + "}" if best[c] == i else s)
        t.append(("IR3C (ours)" if nm == "IR3C" else C.cited(nm)) + " & " + " & ".join(cells)
                 + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_r16.tex", "\n".join(t))
    return {c: (vals[("IR3C",) + c].mean(), max(vals[(nm,) + c].mean() for nm in rows[:-1]))
            for c in cols}


# =========================================================================== Table 3 (rejection)
PS = [0.0, 0.1, 0.2, 0.3]
COMPETITORS = [m for m in C.SR_METHODS if m != "IR3C"]


def rejection_stats(ds, metric="psnr"):
    """For every (R, pattern, p): IR3C minus the competitor with the highest cohort mean."""
    res = {}
    for R in (2, 4):
        for pat in ("random", "burst"):
            for p in PS:
                ir = C.sr_per_subject(ds, "IR3C", R, pat, p, metric)
                comp = {m: C.sr_per_subject(ds, m, R, pat, p, metric) for m in COMPETITORS}
                best = max(comp, key=lambda m: comp[m].mean())
                res[(R, pat, p)] = dict(best=best, ir=ir.mean(), bestv=comp[best].mean(),
                                        **C.paired(ir, comp[best]))
    # Holm over the 14 distinct conditions (p = 0 shared by both patterns)
    keys = [k for k in res if not (k[2] == 0 and k[1] == "burst")]
    adj = C.holm([res[k]["p"] for k in keys])
    for k, a in zip(keys, adj):
        res[k]["padj"] = a
    for R in (2, 4):
        res[(R, "burst", 0.0)]["padj"] = res[(R, "random", 0.0)]["padj"]
    return res


SHORT = {"linear": "Linear", "bicubic": "Bicubic", "ArSSR": "ArSSR", "DCSRNmix": "DCSRN",
         "I3Net_impute": r"I$^3$Net-imp.", "I3Net_subset": r"I$^3$Net-sub.",
         "SAINT_impute": "SAINT-imp.", "SAINT_subset": "SAINT-sub."}


def _tab_rejection(metric, dec, name, label, what):
    t = [r"\begin{table*}[t]",
         r"\caption{Slice rejection, " + what + r". A uniform acquisition at base factor $R$ "
         r"loses 10--30\% of its acquired interior slices, either independently (random) or "
         r"in runs of two to three slices (burst); at 0\% nothing is rejected. Each cell is "
         r"the mean paired difference between IR3C and the strongest competitor in that "
         r"condition (named underneath; imp.: imputation, sub.: subset), with its 95\% "
         r"confidence interval across test volumes. An asterisk marks a Holm-adjusted "
         r"Wilcoxon $p<0.05$. Absolute values for every method are given in "
         r"\ref{app:reject}.}",
         r"\label{" + label + "}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllcccc@{}}",
         r"\toprule",
         r"Dataset & Base & Pattern & 0\% & 10\% & 20\% & 30\% \\", r"\midrule"]
    allres = {}
    for k, ds in enumerate(C.DATASETS):
        res = rejection_stats(ds, metric)
        allres[ds] = res
        if k:
            t.append(r"\midrule")
        for R in (2, 4):
            for pat in ("random", "burst"):
                lab = C.DS_LABEL[ds] if (R, pat) == (2, "random") else ""
                cells, names = [], []
                for p in PS:
                    r = res[(R, pat, p)]
                    cells.append(f"{C.signed(r['mean'], dec)} [{r['lo']:.{dec}f}, {r['hi']:.{dec}f}]"
                                 .replace("[-", "[$-$").replace(", -", ", $-$")
                                 + star(r["padj"]))
                    names.append(r"{\scriptsize\color{black!60}" + SHORT[r["best"]] + "}")
                t.append(lab + f" & $R={R}$ & {pat} & " + " & ".join(cells) + r" \\")
                t.append(r" & & & " + " & ".join(names) + r" \\[1pt]")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write(name, "\n".join(t))
    return allres


def tab_rejection():
    return _tab_rejection("psnr", 2, "tab_rejection.tex", "tab:rejection", "PSNR (dB)")


def tab_rejection_ssim():
    return _tab_rejection("ssim", 3, "tab_rejection_ssim.tex", "tab:rejection-ssim", "SSIM")


def tab_rejection_absolute():
    """Appendix: absolute PSNR of every method in every rejection condition."""
    t = []
    for ds in ("BraTS", "OAIZIB", "IXI"):
        conds = [(R, pat, p) for R in (2, 4) for pat, ps in (("none", [0.0]),
                 ("random", PS[1:]), ("burst", PS[1:])) for p in ps]
        hdr = [SHORT[m] for m in C.SR_METHODS[:-1]] + ["IR3C"]
        t += [r"\begin{table*}[t]",
              r"\caption{Slice rejection on " + C.DS_LABEL[ds] + r": absolute PSNR (dB), "
              r"mean over " + str(C.DS_N[ds]) + r" test volumes. imp.: imputation; sub.: "
              r"subset (Section~\ref{sec:baselines}). Bold marks the best method per row.}",
              r"\label{tab:reject-abs-" + ds.lower() + "}",
              r"\footnotesize",
              r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lll" + "c" * len(hdr) + "@{}}",
              r"\toprule",
              r"Base & Pattern & Rejected & " + " & ".join(hdr) + r" \\", r"\midrule"]
        for (R, pat, p) in conds:
            pp = 0.0 if pat == "none" else p
            vals = [C.sr_per_subject(ds, m, R, "random" if pat == "none" else pat, pp)
                    for m in C.SR_METHODS]
            means = [v.mean() for v in vals]
            b = bold_idx(means)
            cells = [(r"\textbf{%.2f}" if i == b else "%.2f") % m for i, m in enumerate(means)]
            t.append(f"$R={R}$ & {'---' if pat == 'none' else pat} & {int(round(100 * p))}\\% & "
                     + " & ".join(cells) + r" \\")
        t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_rejection_absolute.tex", "\n".join(t))


# =========================================================================== Table 6 (downstream)
DS_METHODS = [("Linear", "linear"), ("Bicubic", "bicubic"), ("DCSRN", "DCSRN_mixed"),
              ("SAINT", "SAINT"), ("ArSSR", "ArSSR"), ("I$^3$Net", "I3Net"),
              ("IR3C (ours)", "IR3_matched")]
#: reference row below the rule, never bolded: the full-budget checkpoint (Table 23)
DS_FULL = ("IR3C, full budget", "IR3")
#: P2 run: seeded from runs/IR3C_LPIPS/downstream (byte-identical reference predictions)
#: plus the budget-matched IR3C rows (IR3C_paper_TODO.md, P2).
DS_CSV = "runs/IR3C_MedIA_P2_matched_downstream/downstream_segmentation_per_volume.csv"


#: P11: every FLAIR input (methods and reference) masked with the brain mask of the three
#: fully acquired contrasts (T1c | T1n | T2w) before the frozen segmenter.
DS_P11 = "runs/IR3C_MedIA_P11_brainmask_downstream/per_volume.csv"
#: P14: ceiling = the ground-truth FLAIR through the reconstruction path at each R (U0
#: keep-list, acquired slices copied back), same brain mask and reference as P11.
DS_P14 = "runs/IR3C_MedIA_P14_roundtrip_ceiling/per_volume.csv"
#: P13: the same brain-masked pipeline under slice rejection (p = 0.3).
DS_P13 = "runs/IR3C_MedIA_P13_rejection_downstream/per_volume.csv"


def tab_downstream():
    d = C.ds_p11()
    ce = pd.read_csv(os.path.join(C.ROOT, DS_P14))
    cols = [(k, R) for k in ("WT", "TC", "ET") for R in C.TRAIN_R]
    ceil = {(k, R): ce[ce.R == R].set_index("subject_id")[f"{k}_dice"] for k, R in cols}
    vals = {}
    for nm, m in DS_METHODS + [DS_FULL]:
        for k, R in cols:
            s = d[(d.method == m) & (d.R == R)].set_index("subject_id")[f"{k}_dice"]
            assert len(s) == 88, (m, k, R, len(s))
            vals[(nm, k, R)] = s
    best = {c: bold_idx([vals[(nm,) + c].mean() for nm, _ in DS_METHODS]) for c in cols}
    t = [r"\begin{table*}[t]",
         r"\caption{Downstream segmentation consistency on BraTS-GLI (U0, $n=88$). A frozen "
         r"SegResNet receives the acquired T1, T1c and T2 volumes with complete or "
         r"reconstructed FLAIR. Every FLAIR input, including the complete one, is first masked "
         r"with the brain mask of the three fully acquired contrasts, as a skull-stripped "
         r"pipeline would do. Dice is computed against the same network's prediction on the "
         r"complete input, so it measures how far a reconstruction moves a fixed pipeline, not "
         r"agreement with expert labels. The ceiling row passes the complete FLAIR through the "
         r"same reconstruction path at each $R$ (intensity window and its inverse, acquired "
         r"slices copied back), so it is the Dice of a perfect reconstruction; at $R=2$ SAINT "
         r"and IR3C are within 0.001 of it. WT: Whole Tumour; TC: Tumour Core; ET: Enhancing "
         r"Tumour. IR3C is the budget-matched checkpoint used in all other tables; the last row "
         r"gives the full-budget checkpoint (Table~\ref{tab:budget}) for reference. Neither "
         r"reference row is bolded.}",
         r"\label{tab:downstream}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccc@{}}",
         r"\toprule",
         r"& \multicolumn{3}{c}{WT Dice $\uparrow$} & \multicolumn{3}{c}{TC Dice $\uparrow$}"
         r" & \multicolumn{3}{c}{ET Dice $\uparrow$} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         "Method" + " & $R=2$ & $R=4$ & $R=8$" * 3 + r" \\", r"\midrule",
         r"\textit{Ceiling (complete FLAIR)} & "
         + " & ".join(r"\textit{" + f"{ceil[c].mean():.3f}" + "}" for c in cols) + r" \\",
         r"\midrule"]
    for i, (nm, _) in enumerate(DS_METHODS):
        cells = []
        for c in cols:
            s = f"{vals[(nm,) + c].mean():.3f}"
            cells.append(r"\textbf{" + s + "}" if best[c] == i else s)
        t.append(nm + " & " + " & ".join(cells) + r" \\")
    nm = DS_FULL[0]
    t.append(r"\midrule")
    t.append(nm + " & " + " & ".join(f"{vals[(nm,) + c].mean():.3f}" for c in cols) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_downstream.tex", "\n".join(t))
    out = {}
    ir = "IR3C (ours)"
    for R in C.TRAIN_R:
        out[R] = dict(lin=C.paired(vals[(ir, "WT", R)], vals[("Linear", "WT", R)]),
                      saint=C.paired(vals[(ir, "WT", R)], vals[("SAINT", "WT", R)]),
                      full=C.paired(vals[(ir, "WT", R)], vals[(DS_FULL[0], "WT", R)]),
                      ceil=C.paired(vals[(ir, "WT", R)], ceil[("WT", R)]),
                      saint_ceil=C.paired(vals[("SAINT", "WT", R)], ceil[("WT", R)]),
                      lin_ceil=C.paired(vals[("Linear", "WT", R)], ceil[("WT", R)]))
        others = [nm for nm, _ in DS_METHODS if nm not in (ir, "SAINT")]
        out[R]["others"] = {nm: C.paired(vals[(ir, "WT", R)], vals[(nm, "WT", R)])
                            for nm in others}
    floor = {c: ceil[c].mean() for c in cols}
    return floor, {k: {nm: vals[(nm,) + k].mean() for nm, _ in DS_METHODS + [DS_FULL]}
                   for k in cols}, out


SRD_COND = [("R2_random_p30", 2, "random"), ("R2_burst_p30", 2, "burst"),
            ("R4_random_p30", 4, "random"), ("R4_burst_p30", 4, "burst")]


def tab_rejection_downstream():
    """P13: downstream Dice under 30% slice rejection, same brain-masked pipeline as P11."""
    d = C.ds_p13()
    meths = [m for m in C.SR_METHODS if m in set(d.method)]
    regs = ("WT", "TC", "ET")
    per = {(m, c, k): d[(d.method == m) & (d.cond == c)].set_index("subject_id")[f"{k}_dice"]
           for m in meths for c, _, _ in SRD_COND for k in regs}
    out = {}
    for c, _, _ in SRD_COND:
        others = [m for m in meths if m != "IR3C"]
        ref = max(others, key=lambda m: per[(m, c, "WT")].mean())
        out[c] = dict(ref=ref, **C.paired(per[("IR3C", c, "WT")], per[(ref, c, "WT")]))
    for (c, _, _), pa in zip(SRD_COND, C.holm([out[c]["p"] for c, _, _ in SRD_COND])):
        out[c]["padj"] = float(pa)
    t = [r"\begin{table*}[t]",
         r"\caption{Downstream segmentation consistency under slice rejection (BraTS-GLI, "
         r"$n=88$ test volumes, 30\% of the acquired slices rejected; "
         r"Section~\ref{sec:downstream-setup}). Cells are mean Dice. The last row of each "
         r"block gives the mean paired WT difference between IR3C and the strongest "
         r"comparator of that condition, the percentage of volumes in which IR3C has the "
         r"higher WT Dice, and the Holm-adjusted Wilcoxon $p$. Bold marks the best method "
         r"per column.}",
         r"\label{tab:rejection-downstream}", r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "ccc" * 2 + r"@{}}",
         r"\toprule"]
    for j, blk in enumerate((SRD_COND[:2], SRD_COND[2:])):
        if j:
            t.append(r"\midrule")
        t += [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$R={R}$, {p} rejection}}"
                                 for _, R, p in blk) + r" \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
              "Method & " + " & ".join(list(regs) * 2) + r" \\", r"\midrule"]
        best = {(c, k): bold_idx([per[(m, c, k)].mean() for m in meths])
                for c, _, _ in blk for k in regs}
        for i, m in enumerate(meths):
            cells = []
            for c, _, _ in blk:
                for k in regs:
                    v = f"{per[(m, c, k)].mean():.3f}"
                    cells.append(r"\textbf{" + v + "}" if best[(c, k)] == i else v)
            nm = r"\textbf{IR3C (ours)}" if m == "IR3C" else C.cited(C.SR_LABEL[m])
            t.append(nm + " & " + " & ".join(cells) + r" \\")
        t.append(r"\midrule")
        t.append(r"WT $\Delta$ vs.\ best & " + " & ".join(
            rf"\multicolumn{{3}}{{c}}{{{C.signed(out[c]['mean'], 4)}, wins "
            rf"{100 * out[c]['win']:.0f}\%, $p={C.sci(out[c]['padj'])}$}}"
            for c, _, _ in blk) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_rejection_downstream.tex", "\n".join(t))
    return out


# =========================================================================== anchor ablation
def tab_anchor():
    p = os.path.join(C.ROOT, "runs/IR3C_brats_ablation1/metrics/"
                             "IR3C_brats_ablation1_results_per_volume.csv")
    d = pd.read_csv(p, low_memory=False)
    d = d[(d.region == "missing") & d.R.isin(C.TRAIN_R)]
    names = [("nearest", "Nearest"), ("linear", "Linear"), ("cubic", "Cubic spline"),
             ("bicubic", "Bicubic")]
    per = {}
    for k, _ in names:
        for st in ("interpolation_only", "IR3C_final"):
            s = d[d.method == f"{st}_{k}"].groupby("subject").psnr_masked.mean()
            per[(k, st)] = s
    t = [r"\begin{table}[t]",
         r"\caption{Choice of anchor (BraTS-GLI, $n=88$, all families, $R\in\{2,4,8\}$, PSNR "
         r"in dB). ``Anchor alone'' is the interpolant itself; ``Corrected'' is the trained "
         r"model built on it. $\Delta$: corrected model minus the linear-anchored model, with "
         r"its 95\% confidence interval.}",
         r"\label{tab:anchor}",
         r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc@{}}",
         r"\toprule",
         r"Anchor & Anchor alone & Corrected & $\Delta$ [95\% CI] \\", r"\midrule"]
    info = {}
    for k, nm in names:
        a = per[(k, "interpolation_only")].mean()
        f = per[(k, "IR3C_final")].mean()
        if k == "linear":
            dcell = "---"
        else:
            pr = C.paired(per[(k, "IR3C_final")], per[("linear", "IR3C_final")])
            dcell = (f"{C.signed(pr['mean'])} [{pr['lo']:.2f}, {pr['hi']:.2f}]"
                     .replace("[-", "[$-$").replace(", -", ", $-$"))
        t.append(f"{nm} & {a:.2f} & {f:.2f} & {dcell}" + r" \\")
        info[k] = (a, f)
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_anchor.tex", "\n".join(t))
    return info


# =========================================================================== formulation (P3)
# A3_direct seed 42 re-selected under the documented guardrail (linear SSIM - 0.01): epoch 8
# instead of the harness-guardrail fallback epoch 9 (p3_evaluate.py @linguard, 2026-11-29).
# Seeds 43/44 select the same checkpoint under both guardrails.
# 2026-12-14: on the 122-scan validation list (P19) the linear guardrail rejects every trained
# epoch of seed 42, so the fallback (best trained, epoch 9) applies -- the checkpoint the
# transfer fine-tunes already start from. Scored rows: results_A3_direct.csv.
A3_S42 = ("A3_direct" if C.FULLVAL_ABL else
          "A3_direct@linguard"
          if os.path.exists(os.path.join(C.P3_EVAL, "results_A3_direct@linguard.csv"))
          else "A3_direct")
P3_SEEDS = {"A0_ir3c": ["A0_ir3c", "A0_ir3c_s43", "A0_ir3c_s44"],
            "A3_direct": [A3_S42, "A3_direct_s43", "A3_direct_s44"],
            "C2_no_positional": ["C2_no_positional", "C2_no_positional_s43",
                                 "C2_no_positional_s44"]}
# Table 9 columns: (key, families, factors, rejection)
P3_COLS = [("U0", ["U0"], C.TRAIN_R, False), ("irr", C.NONUNIFORM, C.TRAIN_R, False),
           ("U4", ["U4"], C.TRAIN_R, False), ("R16", C.FAMILIES, [16], False),
           ("rej", None, None, True)]


def _p3_col(tag, col, metric="psnr_masked"):
    _, fams, Rs, rej = col
    if rej:
        return C.p3_per_subject(tag, metric=metric, rejection=True)
    return C.p3_per_subject(tag, fams, Rs, metric)


def _p3_seedavg(arm, col, metric="psnr_masked"):
    """Per-subject value averaged over seeds, and the per-seed means."""
    tags = P3_SEEDS.get(arm, [arm])
    per = [_p3_col(t, col, metric) for t in tags]
    return pd.concat(per, axis=1).mean(axis=1), [float(x.mean()) for x in per]


def tab_formulation():
    """Formulation ablation (P3): every arm trained by p3_train_arm.py at the matched budget
    (epochs 1-10 of the 25-epoch schedule) and scored by p3_evaluate.py. Publication names;
    code names are mapped in tab_codenames. Uniform-only training is shown at its last
    checkpoint (the selection rule returns the untrained model; footnote in the text)."""
    rows = [("A3_direct", "A3_direct"), ("A1_unbounded", "A1_unbounded"),
            ("A2_nonzero_init", "A2_nonzero_init"), ("C2_no_positional", "C2_no_positional"),
            ("C4_binary_mask", "C4_binary_mask"), ("C1_uniform_only", "C1_uniform_only@final"),
            ("C3_single_R", "C3_single_R"), ("A0_ir3c", "A0_ir3c")]
    cols = [c for c in P3_COLS if c[0] != "U4"]
    lin = {c[0]: _p3_col("A0_ir3c", c, "x0_psnr_masked").mean() for c in P3_COLS}
    ref = {c[0]: _p3_seedavg("A0_ir3c", c)[0] for c in P3_COLS}
    t = [r"\begin{table*}[t]",
         r"\caption{Formulation ablation on BraTS-GLI ($n=88$ test volumes). Each variant "
         r"changes one component of IR3C and keeps the network, optimiser, data order and "
         r"training budget. PSNR (dB) on missing slices, pooled over $R\in\{2,4,8\}$, except "
         r"the $R=16$ column (all families) and the rejection column ($R=4$, 30\% burst "
         r"rejection). $^{\ast}$Mean of three training runs. $^{\dagger}$Last checkpoint of "
         r"the training budget.}",
         r"\label{tab:formulation}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc@{}}",
         r"\toprule",
         r"Variant & U0 & U1--U6 & $R=16$ & Rejection & $\Delta$ U1--U6 [95\% CI] \\",
         r"\midrule",
         "Linear interpolation & " + " & ".join(f"{lin[c[0]]:.2f}" for c in cols) +
         r" & --- \\"]
    info = {}
    for arm, tag in rows:
        nseed = len(P3_SEEDS.get(tag, [tag]))
        cells = []
        for c in cols:
            v, _ = _p3_seedavg(tag, c)
            cells.append(f"{v.mean():.2f}")
            info[(arm, c[0])] = v.mean()
        if arm == "A0_ir3c":
            dcell = "---"
        else:
            v, _ = _p3_seedavg(tag, P3_COLS[1])
            pr = C.paired(v, ref["irr"])
            info[(arm, "d_irr")] = pr
            dcell = (f"{C.signed(pr['mean'])} [{pr['lo']:.2f}, {pr['hi']:.2f}]"
                     .replace("[-", "[$-$").replace(", -", ", $-$"))
        nm = C.ARM_NAME[arm] + (r"$^{\ast}$" if nseed > 1 else "") + \
            (r"$^{\dagger}$" if tag.endswith("@final") else "")
        if arm == "A0_ir3c":
            nm = r"\textbf{" + nm + "}"
        t.append(f"{nm} & " + " & ".join(cells) + f" & {dcell}" + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_formulation.tex", "\n".join(t))
    info["linear"] = lin
    return info


# =========================================================================== loss terms (P3)
#: P16: brain-masked Dice of the loss-term arms (same pipeline as P11/P13)
DS_P16 = "runs/IR3C_BSPC_P16_loss_brainmask/per_volume.csv"


def tab_loss():
    """Loss-term leave-one-out (Ablation B), scored on image metrics and on the brain-masked
    downstream endpoint (P16). B0 = A0_ir3c seed 42."""
    p16 = os.path.join(C.ROOT, DS_P16)
    done = os.path.exists(os.path.join(os.path.dirname(p16), "STATUS.txt"))
    dd = pd.read_csv(p16) if done else None
    p11 = C.ds_p11()
    regs = ("WT", "TC", "ET")
    lin_d = {(k, R): p11[(p11.method == "linear") & (p11.R == R)].set_index("subject_id")[
        f"{k}_dice"] for k in regs for R in C.TRAIN_R}
    rows = [("Full objective (Eq.~\\ref{eq:loss})", "A0_ir3c", "---"),
            (C.ARM_NAME["B1_no_background"], "B1_no_background",
             r"$0.30\,\mathcal{L}_{\mathrm{C}}^{\mathrm{bg}}$"),
            (C.ARM_NAME["B2_no_structure"], "B2_no_structure", r"$0.10\,(1-\mathrm{SSIM})$"),
            (C.ARM_NAME["B3_no_gradient"], "B3_no_gradient",
             r"$0.05\,\mathcal{L}_{\nabla_z}^{\mathrm{fg}}$")]
    lin = dict(u0=C.p3_per_subject("A0_ir3c", ["U0"], metric="x0_psnr_masked").mean(),
               irr=C.p3_per_subject("A0_ir3c", C.NONUNIFORM, metric="x0_psnr_masked").mean(),
               ssim=C.p3_per_subject("A0_ir3c", metric="x0_ssim").mean(),
               bg=C.p3_per_subject("A0_ir3c", ["U0"], metric="x0_bg_haze").mean())
    t = [r"\begin{table*}[t]",
         r"\caption{Loss-term ablation on BraTS-GLI ($n=88$ test volumes): each variant removes "
         r"one term of Eq.~(\ref{eq:loss}) and keeps everything else. PSNR (dB) and SSIM on "
         r"missing slices, $R\in\{2,4,8\}$; SSIM pooled over all families. Background is the "
         r"mean predicted intensity on missing-slice voxels outside the foreground (U0, "
         r"$\times10^{-3}$). WT Dice is the downstream segmentation consistency "
         r"(Section~\ref{sec:downstream-setup}; U0).}",
         r"\label{tab:loss}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccccccc@{}}",
         r"\toprule",
         r"& & \multicolumn{2}{c}{PSNR $\uparrow$} & SSIM $\uparrow$ & Background $\downarrow$ & "
         r"\multicolumn{3}{c}{WT Dice $\uparrow$} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){7-9}",
         r"Variant & Removed term & U0 & U1--U6 & all & U0 & $R=2$ & $R=4$ & $R=8$ \\",
         r"\midrule",
         f"Linear interpolation & --- & {lin['u0']:.2f} & {lin['irr']:.2f} & "
         f"{lin['ssim']:.3f} & {1e3 * lin['bg']:.2f} & " +
         " & ".join(f"{lin_d[('WT', R)].mean():.3f}" for R in C.TRAIN_R) + r" \\"]
    info = {"dice": {}}
    for nm, arm, term in rows:
        u0 = C.p3_per_subject(arm, ["U0"]).mean()
        irr = C.p3_per_subject(arm, C.NONUNIFORM).mean()
        ss = C.p3_per_subject(arm, metric="ssim").mean()
        bg = C.p3_per_subject(arm, ["U0"], metric="bg_haze").mean()
        if dd is not None:
            for k in regs:
                for R in C.TRAIN_R:
                    info["dice"][(arm, k, R)] = dd[(dd.method == f"P3_{arm}") & (dd.R == R)] \
                        .set_index("subject_id")[f"{k}_dice"]
            wcells = [f"{info['dice'][(arm, 'WT', R)].mean():.3f}" for R in C.TRAIN_R]
        else:
            wcells = [TBD] * 3
        info[arm] = dict(u0=u0, irr=irr, ssim=ss, bg=bg)
        t.append(f"{nm} & {term} & {u0:.2f} & {irr:.2f} & {ss:.3f} & {1e3 * bg:.2f} & "
                 + " & ".join(wcells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_loss.tex", "\n".join(t))
    info["linear"] = lin
    info["linear_dice"] = lin_d
    return info


# =========================================================================== held-out family
def tab_heldout():
    """Leave-one-family-out (P4). Seen = the IR3C ablation reference (same harness, seed and
    budget as the held-out models)."""
    held = {f: C.p4_per_subject(f) for f in C.NONUNIFORM}
    t = [r"\begin{table}[t]",
         r"\caption{Generalisation to an unseen sampling family (BraTS-GLI, $n=88$, "
         r"$R\in\{2,4,8\}$, PSNR in dB). ``Seen'' is the IR3C ablation reference, trained on "
         r"all six irregular families; ``Held out'' is trained identically without the family "
         r"of that row. $\Delta$: held out minus seen, with its 95\% confidence interval.}",
         r"\label{tab:heldout}",
         r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccc@{}}",
         r"\toprule",
         r"Family & Linear & Seen & Held out & $\Delta$ [95\% CI] \\", r"\midrule"]
    for f in C.NONUNIFORM:
        lv = C.p3_per_subject("A0_ir3c", [f], metric="x0_psnr_masked").mean()
        seen = C.p3_per_subject("A0_ir3c", [f])
        p = C.paired(held[f], seen)
        dv = f"{C.signed(p['mean'])} [{C.signed(p['lo'])}, {C.signed(p['hi'])}]"
        t.append(f"{f} & {lv:.2f} & {seen.mean():.2f} & {held[f].mean():.2f} & {dv}" + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_heldout.tex", "\n".join(t))


# =========================================================================== mask realisations
P5_CELLS = os.path.join(C.ROOT, "runs/IR3C_MedIA_P5_realisations/cells_all.csv")
P5_ROWS = [("linear", "Linear"), ("bicubic", "Bicubic"), ("DCSRNmix", "DCSRN"),
           ("SAINT_impute", "SAINT-imputation"), ("ArSSR", "ArSSR"),
           ("I3Net_impute", "I$^3$Net-imputation"), ("IR3C", "IR3C (ours)")]
# SAINT / I3Net on the same five P5 masks per subject, through workaround A (P12)
P12_REAL = os.path.join(C.P12, "BraTS", "realisations")


def p5_cells():
    c = pd.read_csv(P5_CELLS)
    w = pd.concat(pd.read_csv(os.path.join(P12_REAL, f)) for f in sorted(os.listdir(P12_REAL)))
    w = w[w.method.isin(["SAINT_impute", "I3Net_impute"])]
    if C.FULLVAL:                                 # changed picks re-tested (P20 "real")
        w = C.overlay(w.assign(subject=w.subject.astype(str)),
                      C.p20("real").rename(columns={"key": "mask_family"}),
                      ["subject", "method", "mask_family", "k"], ["psnr_masked"])
    w = w.rename(columns={"mask_family": "family", "psnr_masked": "psnr"})
    return pd.concat([c, w[["subject", "family", "k", "method", "psnr"]]], ignore_index=True)


def tab_realisations():
    fams = C.NONUNIFORM
    c = p5_cells()
    c = c[c.k >= 0]
    g = c.groupby(["method", "family", "subject"]).psnr
    mu, sd = g.mean(), g.std(ddof=1)            # within-subject mean / SD over realisations
    t = [r"\begin{table*}[t]",
         r"\caption{Sensitivity to the mask realisation (BraTS-GLI, $R=4$, $n=88$ test volumes). "
         r"Each volume receives five independent masks per family instead of the one mask "
         r"shared by all volumes. Cells are "
         r"the mean over volumes of the within-volume mean PSNR (dB); parentheses give the "
         r"mean within-volume standard deviation across the five realisations. SAINT and "
         r"I$^3$Net are run with imputation, as in Table~\ref{tab:families}. $\Delta$ is "
         r"the paired difference between IR3C and the strongest comparator in that column, "
         r"with its 95\% confidence interval across volumes; the shared-mask row repeats it "
         r"for the single test mask of Table~\ref{tab:families} at $R=4$. ``IR3C wins'' is the "
         r"fraction of the 440 (volume, realisation) pairs in which IR3C has the highest "
         r"PSNR. Bold marks the best method per column.}",
         r"\label{tab:realisations}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}",
         r"\toprule",
         "Method & " + " & ".join(fams) + r" \\", r"\midrule"]
    best = {f: bold_idx([mu[(m, f)].mean() for m, _ in P5_ROWS]) for f in fams}
    for i, (m, nm) in enumerate(P5_ROWS):
        cells = []
        for f in fams:
            v = f"{mu[(m, f)].mean():.2f}"
            v = r"\textbf{" + v + "}" if best[f] == i else v
            cells.append(f"{v} ({sd[(m, f)].mean():.2f})")
        t.append((r"\textbf{" + nm + "}" if m == "IR3C" else C.cited(nm)) + " & " + " & ".join(cells) + r" \\")
    t.append(r"\midrule")
    w = c.pivot_table(index=["subject", "family", "k"], columns="method", values="psnr")
    others = [m for m, _ in P5_ROWS if m != "IR3C"]
    specs = dict(C.method_specs("BraTS"))
    shared_names = {"linear": "Linear", "bicubic": "Bicubic", "ArSSR": "ArSSR",
                    "DCSRNmix": "DCSRN", "SAINT_impute": "SAINT",
                    "I3Net_impute": "I$^3$Net", "IR3C": "IR3C"}
    d_real, ci, d_shared, wins, summary = [], [], [], [], {}
    for f in fams:
        ref = max(others, key=lambda m: mu[(m, f)].mean())
        pr = C.paired(mu[("IR3C", f)], mu[(ref, f)])
        sh = {m: C.per_subject("BraTS", specs[shared_names[m]], [f], [4]) for m, _ in P5_ROWS}
        sref = max(others, key=lambda m: sh[m].mean())
        ps = C.paired(sh["IR3C"], sh[sref])
        wf = w.xs(f, level="family")
        win = float((wf["IR3C"] > wf[others].max(axis=1)).mean())
        d_real.append(C.signed(pr["mean"]))
        ci.append(f"[{pr['lo']:.2f}, {pr['hi']:.2f}]")
        d_shared.append(f"{C.signed(ps['mean'])}")
        wins.append(f"{100 * win:.1f}\\%")
        summary[f] = dict(ref=ref, delta=pr, shared_ref=sref, shared=ps, win=win)
    t.append(r"$\Delta$ vs.\ best comparator & " + " & ".join(d_real) + r" \\")
    t.append(r"\quad 95\% CI & " + " & ".join(ci) + r" \\")
    t.append(r"$\Delta$, shared test mask & " + " & ".join(d_shared) + r" \\")
    t.append(r"IR3C wins & " + " & ".join(wins) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_realisations.tex", "\n".join(t))
    return summary


# =========================================================================== backbone
def tab_backbone():
    base = os.path.join(C.ROOT, "IR3C_Brats_Architecture_XAI_MI_V2/results")
    bench = json.load(open(os.path.join(base, "bench/bench.json")))["models"]
    arms = [("original", "MONAI U-Net (IR3C)", "abl_linear"),
            ("simplified", "Reduced bottleneck",
             "simplified_seed42_fullval_ep24" if C.FULLVAL_ABL else "simplified_seed42"),
            ("depthwise", "Depthwise separable", "depthwise_seed42"),
            ("nnunet", "nnU-Net config.", "nnunet_seed42")]
    cells = {}
    for key, _, folder in arms:
        f = os.path.join(base, "eval", folder,
                         "test_cells.csv")
        e = pd.read_csv(f)
        e = e[e.R.isin(C.TRAIN_R)]
        cells[key] = (e[e.family == "U0"].groupby("subject").missing_psnr_masked.mean(),
                      e[e.family != "U0"].groupby("subject").missing_psnr_masked.mean())
    t = [r"\begin{table}[t]",
         r"\caption{Backbone capacity (BraTS-GLI, $n=88$, $R\in\{2,4,8\}$, PSNR in dB). Only "
         r"the network that predicts the correction changes. $\Delta$: mean paired difference "
         r"to the IR3C backbone on U1--U6. Parameters and multiply--accumulate operations "
         r"(GMACs) are for one full-volume forward pass.}",
         r"\label{tab:backbone}",
         r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccccc@{}}",
         r"\toprule",
         r"Backbone & Param.\ (M) & GMACs & U0 & U1--U6 & $\Delta$ \\", r"\midrule"]
    out = {}
    for key, nm, _ in arms:
        b = bench.get(key, {})
        par = b.get("params", {}).get("total", np.nan) / 1e6
        mac = b.get("macs", {}).get("macs_total", np.nan) / 1e9
        u0, irr = cells[key]
        if key == "original":
            dcell = "---"
        else:
            pr = C.paired(irr, cells["original"][1])
            dcell = C.signed(pr["mean"])
            out[key] = pr
        t.append(f"{nm} & {par:.2f} & {mac:.0f} & {u0.mean():.2f} & {irr.mean():.2f} & "
                 f"{dcell}" + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_backbone.tex", "\n".join(t))
    return out


# =========================================================================== cost
def tab_cost():
    """Parameters, per-volume MACs/FLOPs and measured reconstruction time (stage-1 profiling).

    Per-volume MACs are a derived estimate: per-unit MACs (ATen FlopCounterMode, one unit per
    row of complexity_per_unit.csv) times the number of units the real pipeline executes for
    one BraTS-GLI volume (fullvolume_runtime.csv ``units``). 1 MAC = 2 FLOPs."""
    prof = os.path.join(C.ROOT, "IR3C_experiments_V2/stage1_profiling")
    c = pd.read_csv(os.path.join(prof, "complexity_per_unit.csv")).set_index("row")
    r = pd.read_csv(os.path.join(prof, "fullvolume_runtime.csv"))
    unit_row = {"IR3C": lambda R: {"forward": "IR3C"},
                "I3Net": lambda R: {"window": f"I3Net_x{R}"},
                "ArSSR": lambda R: {"encoder_tile": f"ArSSR_encoder_x{R}",
                                    "decoder_batch": "ArSSR_decoder"},
                "DCSRN": lambda R: {"whole_volume_forward": f"DCSRN_x{R}",
                                    "patch64": f"DCSRN_x{R}"},
                "SAINT": lambda R: {"msr_chunk": f"SAINT_MSR_x{R}", "rfn_slice": "SAINT_RFN"}}
    rows = []
    for m, nm in (("DCSRN", "DCSRN"), ("SAINT", "SAINT"), ("ArSSR", "ArSSR"),
                  ("I3Net", r"I$^3$Net"), ("IR3C", "IR3C (ours)")):
        par = c[c.model == m].total_params.max() / 1e6
        macs, secs, nvol = {}, {}, set()
        for R in C.TRAIN_R:
            z = r[(r.model == m) & (r.R == R)]
            units = json.loads(z.units.iloc[0])
            macs[R] = sum(n * c.loc[unit_row[m](R)[u], "macs"]
                          for u, n in units.items() if u in unit_row[m](R))
            secs[R] = z.recon_mean_s.mean()
            nvol |= set(z.subject)
        rows.append(dict(name=nm, params=par, macs=macs, secs=secs, nvol=len(nvol),
                         reps=int(z.recon_n_reps.iloc[0])))
    assert len({x["nvol"] for x in rows}) == 1 and len({x["reps"] for x in rows}) == 1
    cols = [("params", None)] + [("flops", R) for R in C.TRAIN_R] + \
        [("macs", R) for R in C.TRAIN_R] + [("secs", R) for R in C.TRAIN_R]

    def val(x, k, R):
        return {"params": lambda: x["params"], "flops": lambda: 2 * x["macs"][R] / 1e12,
                "macs": lambda: x["macs"][R] / 1e12, "secs": lambda: x["secs"][R]}[k]()
    best = {(k, R): min(range(len(rows)), key=lambda i: val(rows[i], k, R)) for k, R in cols}
    dec = {"params": 2, "flops": 2, "macs": 2, "secs": 2}
    t = [r"\begin{table*}[t]",
         r"\caption{Computational cost of the learned methods for one BraTS-GLI volume "
         r"($240\times240\times153$) on one NVIDIA GB10 GPU at fp32 with batch size 1. FLOPs "
         r"and MACs are per volume, counted at the operator level for each network's own "
         r"inference unit and multiplied by the number of units the method executes for one "
         r"volume (1 MAC = 2 FLOPs). Time is the measured reconstruction time per volume, "
         r"including patch or window extraction, aggregation and output assembly, averaged "
         r"over " + str(rows[0]["nvol"]) + r" test volumes and " + str(rows[0]["reps"]) +
         r" repetitions. Bold marks the lowest value per column.}",
         r"\label{tab:cost}",
         r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccccc@{}}",
         r"\toprule",
         r"& & \multicolumn{3}{c}{TFLOPs per volume} & \multicolumn{3}{c}{TMACs per volume} & "
         r"\multicolumn{3}{c}{Seconds per volume} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
         r"Method & Params (M) & $R=2$ & $R=4$ & $R=8$ & $R=2$ & $R=4$ & $R=8$ & $R=2$ & $R=4$ "
         r"& $R=8$ \\", r"\midrule"]
    for i, x in enumerate(rows):
        cells = []
        for k, R in cols:
            v = f"{val(x, k, R):.{dec[k]}f}"
            cells.append(r"\textbf{" + v + "}" if best[(k, R)] == i else v)
        nm = x["name"] if x["name"].startswith("IR3C") else C.cited(x["name"])
        t.append(nm + " & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_cost.tex", "\n".join(t))
    return rows


# =========================================================================== appendix detail
def tab_detail():
    """Per-dataset U0 table with all metrics (mean +/- sd), and family table with sd."""
    t = []
    rows = C.active(["Linear", "Cubic spline", "Bicubic", "DCSRN", "SAINT", "ArSSR",
                     "SA-INR", "I$^3$Net", "IR3C"])
    mets = [("psnr_masked", r"PSNR (dB) $\uparrow$", True, 2),
            ("ssim", r"SSIM $\uparrow$", True, 4),
            ("nmse", r"NMSE $\downarrow$", False, 4),
            ("mae", r"MAE $\downarrow$", False, 4)]
    for ds in C.DATASETS:
        specs = dict(C.method_specs(ds))
        vals = {(nm, m): C.per_subject(ds, specs[nm], ["U0"], C.TRAIN_R, m)
                for nm in rows for m, *_ in mets}
        t += [r"\begin{table*}[t]",
              r"\caption{" + C.DS_LABEL[ds] + r", uniform sampling (U0), pooled over "
              r"$R\in\{2,4,8\}$. Mean $\pm$ standard deviation across " + str(C.DS_N[ds]) +
              r" test volumes, after averaging within volume. NMSE: normalised mean squared "
              r"error; MAE: mean absolute error. Bold marks the best method.}",
              r"\label{tab:detail-" + ds.lower() + "}",
              r"\small",
              r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}",
              r"\toprule", "Method & " + " & ".join(h for _, h, _, _ in mets) + r" \\",
              r"\midrule"]
        best = {m: bold_set([C.mean(vals[(nm, m)]) for nm in rows], hi, dec)
                for m, _, hi, dec in mets}
        for i, nm in enumerate(rows):
            if vals[(nm, "psnr_masked")] is None:
                t.append(r"\pendrow " + nm + " & " + " & ".join([TBD] * len(mets)) + r" \\")
                continue
            cells = []
            for m, _, _, dec in mets:
                mu, sd = C.mean_sd(vals[(nm, m)])
                s = f"{mu:.{dec}f} $\\pm$ {sd:.{dec}f}"
                cells.append(r"\textbf{" + s + "}" if i in best[m] else s)
            t.append(C.cited(nm) + " & " + " & ".join(cells) + r" \\")
        t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_detail.tex", "\n".join(t))


def tab_budget():
    """Matched versus full training budget, all datasets, all families, R in {2,4,8}."""
    full_specs = {"BraTS": {"m": "IR3_full"}, "OAIZIB": {"m": "IR3C_OAIZIB"},
                  "IXI": {"m": "IR3C_IXI"}}
    t = [r"\begin{table}[t]",
         r"\caption{Effect of the source training budget on IR3C (PSNR in dB, all families, "
         r"$R\in\{2,4,8\}$). ``Matched'' stops source training at 12,510 steps, the largest "
         r"budget given to any baseline, and is the model used in every comparison. ``Full'' "
         r"uses the complete 25-epoch schedule (selected at step " + f"{C.IR3_FULL_STEP:,}" + r"). For OAIZIB and "
         r"IXI-tiny, the two rows differ only in the source checkpoint used to initialise "
         r"fine-tuning" + (r"; that checkpoint is the full-budget pick made before selection "
                           r"moved to the 122-scan validation list (step 28,773), which is "
                           r"within 0.01\,dB of the current pick on BraTS-GLI" if C.FULLVAL_ABL
                           else "") + r".}",
         r"\label{tab:budget}",
         r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc@{}}",
         r"\toprule", r"Dataset & Matched & Full & Full $-$ matched \\", r"\midrule"]
    for ds in C.DATASETS:
        m = C.per_subject(ds, dict(C.method_specs(ds))["IR3C"])
        f = C.per_subject(ds, full_specs[ds])
        pr = C.paired(f, m)
        t.append(f"{C.DS_LABEL[ds]} & {m.mean():.2f} & {f.mean():.2f} & "
                 f"{C.signed(pr['mean'])} [{pr['lo']:.2f}, {pr['hi']:.2f}]"
                 .replace("[-", "[$-$").replace(", -", ", $-$") + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_budget.tex", "\n".join(t))


def tab_lpips():
    """LPIPS on U0, reused from the audited V2 LPIPS sweep (IR3C rows as archived)."""
    sys.path.insert(0, os.path.join(C.ROOT, "IR3C_journal/IR3C_journal_V2"))
    import make_tables as V2  # noqa: E402
    rows = [("Linear", "linear"), ("Bicubic", "bicubic"), ("SAINT", None),
            ("ArSSR", "ArSSR_slowlr"), ("I$^3$Net", "I3Net"), ("IR3C", None)]
    t = [r"\begin{table}[t]",
         r"\caption{LPIPS (AlexNet features, lower is better) on uniform sampling, pooled over "
         r"$R\in\{2,4,8\}$, mean across test subjects. Learned methods are not better than "
         r"classical interpolation on this metric (Section~\ref{sec:disc-metrics}). "
         r"$^{\ddagger}$Full-budget IR3C; LPIPS was not computed for the matched-budget "
         r"transfer models.}",
         r"\label{tab:lpips}", r"\small",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc@{}}",
         r"\toprule", r"Method & BraTS-GLI & OAIZIB & IXI-tiny \\", r"\midrule"]
    srcs = {"BraTS": dict(V2.brats_sources()), "OAIZIB": dict(V2.v2_sources("OAIZIB")),
            "IXI": dict(V2.v2_sources("IXI"))}
    lp = {ds: V2.load_lpips(ds) for ds in C.DATASETS}
    vals = {}
    for nm, _ in rows:
        key = {"I$^3$Net": "I3Net"}.get(nm, nm)
        for ds in C.DATASETS:
            spec = srcs[ds][key]
            s = V2.lpips_for(lp[ds], spec, ["U0"], C.TRAIN_R)
            vals[(nm, ds)] = None if s is None else s.mean()
    best = {ds: bold_idx([vals[(nm, ds)] for nm, _ in rows], False) for ds in C.DATASETS}
    for i, (nm, _) in enumerate(rows):
        cells = []
        for ds in C.DATASETS:
            v = vals[(nm, ds)]
            s = "---" if v is None else f"{v:.4f}"
            if nm == "IR3C" and ds != "BraTS" and v is not None:
                s += r"$^{\ddagger}$"
            cells.append(r"\textbf{" + s + "}" if best[ds] == i and v is not None else s)
        t.append(nm + " & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_lpips.tex", "\n".join(t))
    return vals


# =========================================================================== main
# =========================================================================== appendix VBM
def tab_vbm():
    """IXI-tiny grey-matter VBM (matched-budget models): significant area and net bias."""
    v = pd.read_csv(os.path.join(C.ROOT, "runs/IR3C_SliceReject_all/IXI/vbm_summary.csv"))
    v = v[v.tissue == "GM"]
    n = pd.read_csv(os.path.join(C.ROOT, "runs/IR3C_SliceReject_all/IXI/volumes_per_subject.csv"))
    n_subj = int(n.subject.nunique())
    conds = [("R2_none_p00", r"$R=2$"), ("R2_burst_p30", r"$R=2$, 30\% burst"),
             ("R4_none_p00", r"$R=4$"), ("R4_burst_p30", r"$R=4$, 30\% burst")]
    meths = [("linear", "Linear"), ("bicubic", "Bicubic"), ("DCSRNmix", "DCSRN"),
             ("SAINT_impute", "SAINT"), ("ArSSR", "ArSSR"), ("I3Net_impute", r"I$^3$Net"),
             ("IR3C", "IR3C (ours)")]
    t = [r"\begin{table*}[!htbp]",
         r"\caption{Grey-matter voxel-based morphometry on IXI-tiny (" + str(n_subj) +
         r" test subjects, matched-budget models). Tissue probabilities from a prior-guided "
         r"Gaussian mixture, 8\,mm smoothing, paired $t$ test of reconstructed against "
         r"reference grey-matter density with sign-flip max-$|t|$ FWE control "
         r"($p_{\mathrm{FWE}}<0.005$, clusters $\ge338$\,mm$^3$). ``Sig.'' is the fraction "
         r"of the grey-matter mask with a significant difference (lower is better); "
         r"``Bias'' is the mean signed error of total grey-matter volume in mL (closer to "
         r"zero is better). Under rejection, SAINT and I$^3$Net use the imputation "
         r"workaround. Because every subject has its own rejection mask, a small "
         r"significant area indicates errors that are not consistent across subjects, not "
         r"necessarily small errors.}",
         r"\label{tab:vbm}", r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "cc" * len(conds) + r"@{}}",
         r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{" + lab + "}" for _, lab in conds) + r" \\",
         "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(conds))),
         "Method & " + " & ".join([r"Sig.\ (\%)", "Bias (mL)"] * len(conds)) + r" \\",
         r"\midrule"]
    out = {}
    for m, nm in meths:
        cells = []
        for ck, _ in conds:
            r = v[(v.method == m) & (v.cond == ck)].iloc[0]
            cells += [f"{100 * r.sig_frac_of_mask:.1f}", f"${round(r.vol_bias_ml, 1) + 0.0:+.1f}$"]
            out[(m, ck)] = (float(r.sig_frac_of_mask), float(r.vol_bias_ml))
        t.append(nm + " & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_vbm.tex", "\n".join(t))
    return out


# =========================================================================== background control
def tab_bgmask():
    """Air fraction and WT Dice of the pipeline as given (P9 = archived P2 files), against
    the same reconstructions with the brain mask of the other three contrasts (P11)."""
    p = os.path.join(C.ROOT, "runs/IR3C_MedIA_P9_bgmask_downstream/bgmask_per_volume.csv")
    d = pd.read_csv(p)
    m11 = C.ds_p11()
    n_subj = int(d.subject_id.nunique())
    meths = [("linear", "Linear"), ("bicubic", "Bicubic"), ("DCSRN_mixed", "DCSRN"),
             ("SAINT", "SAINT"), ("I3Net", r"I$^3$Net"), ("IR3_matched", "IR3C (ours)")]
    t = [r"\begin{table*}[t]",
         r"\caption{Background control for the downstream endpoint (BraTS-GLI, U0, $n=" +
         str(n_subj) + r"$). ``Air'' is the percentage of voxels outside the head (zero "
         r"in the acquired FLAIR) that are nonzero in the restored reconstruction; the "
         r"segmenter z-scores each channel over its nonzero voxels, so these voxels change "
         r"its normalisation. WT Dice is against the network's prediction on the complete "
         r"input, for the pipeline as given, without a brain mask (WT), and with every FLAIR "
         r"input masked by the brain mask of the three fully acquired contrasts "
         r"(WT$_{\mathrm{brain}}$, as in Table~\ref{tab:downstream}). Re-segmenting the "
         r"unmodified reconstructions reproduces the archived Dice exactly.}",
         r"\label{tab:bgmask}", r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "ccc" * 3 + r"@{}}",
         r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$R={R}$}}" for R in (2, 4, 8)) + r" \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         "Method & " + " & ".join([r"Air (\%)", "WT", r"WT$_{\mathrm{brain}}$"] * 3)
         + r" \\", r"\midrule"]
    out = {}
    for m, nm in meths:
        cells = []
        for R in (2, 4, 8):
            z = d[(d.method == m) & (d.R == R)]
            b11 = m11[(m11.method == m) & (m11.R == R)]
            assert len(z) == len(b11) == n_subj, (m, R)
            fr, a, bb = 100 * z.bg_nonzero_frac.mean(), z.WT_dice_orig.mean(), b11.WT_dice.mean()
            cells += [f"{fr:.1f}", f"{a:.3f}", f"{bb:.3f}"]
            out[(m, R)] = (fr, a, bb, len(z))
        t.append(nm + " & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
    C.write("tab_bgmask.tex", "\n".join(t))
    return out



# =========================================================================== appendix: names, repeats
def tab_codenames():
    """Code-to-publication mapping of every ablation model (internal run identifiers)."""
    rows = [(r"\texttt{IR3\_matched}", "IR3C (all comparisons; BraTS-GLI checkpoint at step 12,510)"),
            (r"\texttt{IR3C\_matchedinit}", "IR3C fine-tuned on OAIZIB and IXI-tiny"),
            (r"\texttt{IR3\_full}", r"IR3C, full training schedule (Table~\ref{tab:budget})"),
            (r"\texttt{\{nearest,linear,cubic,bicubic\}}", r"Anchor ablation (Table~\ref{tab:anchor})")]
    rows += [(r"\texttt{" + k.replace("_", r"\_") + "}", v.replace("$R=4$", r"$R=4$"))
             for k, v in C.ARM_NAME.items()]
    rows += [(r"\texttt{A0\_ir3c}, \texttt{\_s43}, \texttt{\_s44}",
              "Training runs 1--3 of the IR3C ablation reference (likewise for "
              r"\texttt{A3\_direct}, \texttt{C2\_no\_positional})"),
             (r"\texttt{B0\_ir3c}", "Full objective (= \\texttt{A0\\_ir3c}, run 1)"),
             (r"\texttt{LOFO\_U}$k$", r"IR3C trained without family U$k$ (Table~\ref{tab:heldout})"),
             (r"\texttt{SAINT\_impute}, \texttt{I3Net\_impute}", "SAINT-imputation, I$^3$Net-imputation"),
             (r"\texttt{SAINT\_subset}, \texttt{I3Net\_subset}", "SAINT-subset, I$^3$Net-subset"),
             (r"\texttt{DCSRN\_mixed}, \texttt{DCSRNmix\_x}$R$", "DCSRN")]
    t = [r"\begin{table}[!htbp]",
         r"\caption{Internal run identifiers used in the released code and the names used in "
         r"this paper.}",
         r"\label{tab:codenames}", r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll@{}}", r"\toprule",
         r"Code identifier & Name in the paper \\", r"\midrule"]
    t += [f"{a} & {b}" + r" \\" for a, b in rows]
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_codenames.tex", "\n".join(t))


def tab_repeats():
    """How many independent training runs stand behind each result (from the run records:
    IR3C_paper_TODO.md P3/P4, IR3C_Brats_Architecture_XAI_MI_V2 revision 1)."""
    rows = [("Main comparison (Tables~\\ref{tab:uniform}--\\ref{tab:r16}, \\ref{tab:cost})",
             "IR3C and every learned comparator", "12,510 steps$^{a}$", "1 per model"),
            ("Transfer to OAIZIB and IXI-tiny", "every learned method",
             "target budget, early stopping", "1 per model"),
            ("Anchor ablation (Table~\\ref{tab:anchor})", "4 anchors", "31,275 steps", "1"),
            ("Backbone ablation (Table~\\ref{tab:backbone})", "4 backbones", "31,275 steps", "1"),
            ("Formulation ablation (Table~\\ref{tab:formulation})",
             "IR3C reference, direct output, no geometry profiles", "12,510 steps", "3"),
            ("", "other variants", "12,510 steps", "1"),
            ("Loss-term ablation (Table~\\ref{tab:loss})", "4 objectives", "12,510 steps", "1"),
            ("Held-out families (Table~\\ref{tab:heldout})", "6 models", "12,510 steps", "1")]
    t = [r"\begin{table}[!htbp]",
         r"\caption{Training runs behind each result. A training run is one optimisation from "
         r"a given initialisation seed; where three runs exist, tables report their mean. "
         r"Every standard deviation, confidence interval and $p$-value in the paper is computed "
         r"across test volumes and therefore describes variation between volumes, not between "
         r"training runs. Test masks are fixed by their own seeds and are identical for all "
         r"methods. $^{a}$Per stage for SAINT (two stages); per factor for DCSRN and "
         r"I$^3$Net.}",
         r"\label{tab:repeats}", r"\small",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llll@{}}", r"\toprule",
         r"Experiment & Models & Training budget & Training runs \\", r"\midrule"]
    t += [" & ".join(r) + r" \\" for r in rows]
    t += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    C.write("tab_repeats.tex", "\n".join(t))

if __name__ == "__main__":
    facts = {}
    tab_datasets()
    facts["uniform_vs_saint"] = tab_uniform()
    facts["families"] = tab_families()
    facts["r16"] = tab_r16()
    facts["families_ssim"] = tab_families_ssim()
    facts["rejection"] = tab_rejection()
    facts["rejection_ssim"] = tab_rejection_ssim()
    tab_rejection_absolute()
    facts["downstream"] = tab_downstream()
    facts["rejection_downstream"] = tab_rejection_downstream()
    facts["anchor"] = tab_anchor()
    facts["formulation"] = tab_formulation()
    facts["loss"] = tab_loss()
    tab_heldout()
    facts["realisations"] = tab_realisations()
    facts["backbone"] = tab_backbone()
    facts["cost"] = tab_cost()
    tab_detail()
    tab_budget()
    tab_codenames()
    tab_repeats()

    # a plain-text digest of every number quoted in the prose, for cross-checking
    lines = []
    for (ds, R), p in zip([(d, R) for d in C.DATASETS for R in C.TRAIN_R],
                          facts["uniform_vs_saint"]):
        lines.append(f"U0 {ds} R{R}: IR3C-SAINT {p['mean']:+.3f} [{p['lo']:+.3f},{p['hi']:+.3f}]"
                     f" win {p['win']:.2f} p {p['p']:.2g}")
    for (ds, c), (ref, p) in facts["families"].items():
        lines.append(f"FAM {ds} {c}: IR3C-{ref} {p['mean']:+.3f} [{p['lo']:+.3f},{p['hi']:+.3f}]"
                     f" win {p['win']:.2f}")
    for k, v in facts["r16"].items():
        lines.append(f"R16 {k}: IR3C {v[0]:.2f} best other {v[1]:.2f}")
    for ds, res in facts["rejection"].items():
        for k, r in res.items():
            lines.append(f"SR {ds} {k}: IR3C {r['ir']:.2f} best {r['best']} {r['bestv']:.2f}"
                         f" d {r['mean']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}] win {r['win']:.2f}"
                         f" padj {r['padj']:.2g}")
    floor, dvals, dpaired = facts["downstream"]
    lines.append(f"DS floor {floor}")
    for k, v in dvals.items():
        lines.append(f"DS {k}: " + ", ".join(f"{n}={x:.4f}" for n, x in v.items()))
    for R, pr in dpaired.items():
        lines.append(f"DS WT R{R}: IR3-lin {pr['lin']['mean']:+.4f} p {pr['lin']['p']:.2g}; "
                     f"IR3-SAINT {pr['saint']['mean']:+.4f} p {pr['saint']['p']:.2g}; "
                     f"matched-full {pr['full']['mean']:+.4f} p {pr['full']['p']:.2g}")
    for R, pr in dpaired.items():
        lines.append(f"DS WT R{R}: IR3-ceil {pr['ceil']['mean']:+.4f}, SAINT-ceil "
                     f"{pr['saint_ceil']['mean']:+.4f}, lin-ceil {pr['lin_ceil']['mean']:+.4f}; "
                     f"SAINT win-vs-ceil {1 - pr['saint_ceil']['win']:.2f}; IR3 vs SAINT win "
                     f"{pr['saint']['win']:.2f}; vs others "
                     + ", ".join(f"{n} {v['mean']:+.4f} p {v['p']:.2g}"
                                 for n, v in pr["others"].items()))
    for c, r in facts["rejection_downstream"].items():
        lines.append(f"SRDS {c}: IR3C-{r['ref']} {r['mean']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]"
                     f" win {r['win']:.2f} padj {r['padj']:.2g}")
    for k, (a, f) in facts["anchor"].items():
        lines.append(f"ANCHOR {k}: raw {a:.3f} final {f:.3f}")
    for f, r in facts["realisations"].items():
        lines.append(f"REAL {f}: IR3C-{r['ref']} {r['delta']['mean']:+.3f} "
                     f"[{r['delta']['lo']:+.3f},{r['delta']['hi']:+.3f}] shared IR3C-{r['shared_ref']} "
                     f"{r['shared']['mean']:+.3f} win {r['win']:.3f}")
    for k, p in facts["backbone"].items():
        lines.append(f"BACKBONE {k}: {p['mean']:+.3f} [{p['lo']:+.3f},{p['hi']:+.3f}] win {p['win']:.2f}")
    for r in facts["cost"]:
        lines.append(f"COST {r}")
    with open(os.path.join(C.PAPER, "scripts", "numbers_digest.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("  scripts/numbers_digest.txt")
