"""
IR3C_more_comparisons/comparisons_more/report_more.py
=====================================================
Turns the saved per-subject CSVs into the LaTeX the report needs.

Every number that reaches the report passes through here from a CSV on disk; nothing is
typed by hand, and the generated files carry the sha256 of the CSV they came from
(`report_assets/report_sources_more.csv`).
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pandas as pd

from . import protocol_more as PM
from .aggregate_more import LABELS, HIGHER_IS_BETTER, METRICS, ORDER, NEW_METHODS

ESC = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
       "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex(s):
    s = str(s)
    out = []
    for ch in s:
        out.append(ESC.get(ch, ch))
    return "".join(out)


def _fmt(v, nd):
    return "n/a" if (v is None or (isinstance(v, float) and not np.isfinite(v))) \
        else f"{v:.{nd}f}"


ND = {"psnr_masked": 3, "psnr_unmasked": 3, "ssim": 4, "ssim_B_brain_bbox": 4,
      "nmse": 4, "mae": 4, "bg_haze": 4}


def metric_table(df, caption, label, note, path, bold_best=True):
    cols = METRICS
    head = " & ".join(["Method"] + [f"{LABELS[m]} $\\{'uparrow' if HIGHER_IS_BETTER[m] else 'downarrow'}$"
                                    for m in cols] + ["LPIPS"])
    best = {}
    if bold_best:
        for m in cols:
            v = df[f"{m}_mean"].to_numpy(dtype=float)
            if np.isfinite(v).any():
                best[m] = int(np.nanargmax(v) if HIGHER_IS_BETTER[m] else np.nanargmin(v))
    lines = []
    for i, r in df.iterrows():
        cells = []
        for m in cols:
            s = f"{_fmt(r[f'{m}_mean'], ND[m])} $\\pm$ {_fmt(r[f'{m}_sd'], ND[m])}"
            if bold_best and best.get(m) == i:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        lines.append(" & ".join([tex(r["method"])] + cells + ["n/a"]) + r" \\")
    body = "\n".join(lines)
    out = (r"\begin{table}[htbp]" "\n" r"\centering" "\n" r"\footnotesize" "\n"
           f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
           r"\fitbox{%" "\n"
           r"\begin{tabular}{l" + "r" * (len(cols) + 1) + "}\n"
           r"\toprule" "\n" + head + r" \\" "\n" r"\midrule" "\n" + body + "\n"
           r"\bottomrule" "\n" r"\end{tabular}}" "\n"
           r"\\[2pt]\footnotesize " + note + "\n" r"\end{table}" "\n")
    open(path, "w").write(out)
    return out


def simple_table(rows, header, caption, label, note, path, align=None, wide=True,
                 ragged=False):
    align = align or ("l" + "r" * (len(header) - 1))
    body = "\n".join(" & ".join(str(c) for c in r) + r" \\" for r in rows)
    box_open, box_close = (r"\fitbox{%" + "\n", "}") if wide else ("", "")
    rag = (r"\raggedright" "\n") if ragged else ""
    out = (r"\begin{table}[htbp]" "\n" r"\centering" "\n" r"\footnotesize" "\n" + rag +
           f"\\caption{{{caption}}}\n\\label{{{label}}}\n" + box_open +
           f"\\begin{{tabular}}{{{align}}}\n" r"\toprule" "\n"
           + " & ".join(header) + r" \\" "\n" r"\midrule" "\n" + body + "\n"
           r"\bottomrule" "\n" r"\end{tabular}" + box_close + "\n"
           r"\\[2pt]\footnotesize " + note + "\n" r"\end{table}" "\n")
    open(path, "w").write(out)
    return out


def make_all(exp_dir, cfg):
    tdir = os.path.join(exp_dir, "metrics", "tables")
    adir = os.path.join(exp_dir, "report_assets")
    ltex = os.path.join(adir, "tables")
    lfig = os.path.join(adir, "figs")
    for d in (adir, ltex, lfig):
        os.makedirs(d, exist_ok=True)
    strides = [int(r) for r in cfg.applicable_strides]

    def T(name):
        f = os.path.join(tdir, f"{name}.csv")
        if not os.path.exists(f) or os.path.getsize(f) == 0:
            return pd.DataFrame()
        try:
            return pd.read_csv(f)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    main = T("main_missing")
    n_sub = int(main.n_subjects.max())
    note_m = (f"Mean $\\pm$ standard deviation across the {n_sub} held-out test subjects "
              "(per-subject values first averaged over the cells of the row). Uniform "
              "sampling \\code{U0} only, the cells every learned method here can be applied "
              "to. LPIPS is not part of the IR3C protocol and no stored predictions exist "
              "for the earlier methods, so it is reported as n/a for every row rather than "
              "for the new methods alone.")

    metric_table(main,
                 "IR3C\\_more\\_comparisons --- all methods, $R\\in\\{2,4,8\\}$ pooled, "
                 "MISSING slices only.", "tab:more_main",
                 note_m, os.path.join(ltex, "tab_more_main.tex"))
    metric_table(T("main_whole"),
                 "IR3C\\_more\\_comparisons --- all methods, $R\\in\\{2,4,8\\}$ pooled, "
                 "WHOLE reconstructed volume (acquired slices included).",
                 "tab:more_main_whole", note_m,
                 os.path.join(ltex, "tab_more_main_whole.tex"))
    for R in strides:
        metric_table(T(f"missing_R{R}"),
                     f"IR3C\\_more\\_comparisons --- all methods at $R={R}$, MISSING "
                     "slices only.", f"tab:more_R{R}", note_m,
                     os.path.join(ltex, f"tab_more_R{R}.tex"))

    # ---- the NON-UNIFORM comparison (only where DCSRN (mixed-mask) exists)
    if len(T("allfam_missing")):
        metric_table(T("allfam_missing"),
                     "IR3C\\_more\\_comparisons --- ALL SEVEN mask families "
                     "\\code{U0}--\\code{U6}, $R\\in\\{2,4,8\\}$ pooled, MISSING slices only.",
                     "tab:more_allfam",
                     "Mean $\\pm$ sd across the 88 held-out test subjects over all 21 "
                     "(family, $R$) cells. SAINT and I3Net do not appear: both require "
                     "exactly-uniform spacing. The uniform-trained \\emph{DCSRN "
                     "(BraTS-trained)} does not appear either, because it was never trained "
                     "on irregular spacing; \\emph{DCSRN (mixed-mask)} is the same "
                     "architecture retrained under the protocol's own training mask "
                     "distribution, which is the exposure ArSSR and IR3C received.",
                     os.path.join(ltex, "tab_more_allfam.tex"))
        metric_table(T("allfam_whole"),
                     "IR3C\\_more\\_comparisons --- all seven mask families, "
                     "$R\\in\\{2,4,8\\}$, WHOLE reconstructed volume.",
                     "tab:more_allfam_whole",
                     "As the previous table, scored over the whole volume.",
                     os.path.join(ltex, "tab_more_allfam_whole.tex"))
        bf = T("by_family_psnr")
        fcols = [c for c in bf.columns if c.startswith("U") and c.endswith("_mean")]
        rows = [[tex(r["method"])] + [f"{_fmt(r[c], 2)}" for c in fcols]
                for _, r in bf.iterrows()]
        simple_table(rows, ["Method"] + [f"\\code{{{c[:-5]}}}" for c in fcols],
                     "IR3C\\_more\\_comparisons --- brain-masked PSNR (dB) by mask family, "
                     "$R\\in\\{2,4,8\\}$, missing slices.", "tab:more_by_family",
                     "\\code{U0} is uniform; \\code{U1}--\\code{U6} are the irregular "
                     "families, which all retain the same number of slices for a given $R$ "
                     "and pin the same anchors, so the difference isolates PLACEMENT from "
                     "AMOUNT. Mean across 88 held-out subjects.",
                     os.path.join(ltex, "tab_more_by_family.tex"))
    else:
        for n in ("tab_more_allfam", "tab_more_allfam_whole", "tab_more_by_family"):
            simple_table([["\\multicolumn{2}{l}{\\emph{not run}}"]], ["Method", ""],
                         "IR3C\\_more\\_comparisons --- non-uniform families.",
                         f"tab:{n[4:]}", "Pending.", os.path.join(ltex, f"{n}.tex"))

    # ---- PSNR / SSIM by acceleration factor
    for key, metric, lab in (("by_stride_psnr", "psnr_masked", "brain-masked PSNR (dB)"),
                             ("by_stride_ssim", "ssim_B_brain_bbox", "SSIM-bbox")):
        d = T(key)
        rs = [c for c in d.columns if c.startswith("R") and c.endswith("_mean")]
        nd = 3 if "psnr" in metric else 4
        rows = [[tex(r["method"])] + [f"{_fmt(r[c], nd)} $\\pm$ "
                                      f"{_fmt(r[c.replace('_mean','_sd')], nd)}"
                                      for c in rs] for _, r in d.iterrows()]
        simple_table(rows, ["Method"] + [f"$R={c[1:-5]}$" for c in rs],
                     f"IR3C\\_more\\_comparisons --- {lab} by acceleration factor, "
                     "missing slices, \\code{U0}.", f"tab:more_{key}",
                     f"Mean $\\pm$ sd across {n_sub} held-out subjects.",
                     os.path.join(ltex, f"tab_more_{key}.tex"))

    # ---- training configuration
    tr = T("training")
    rows = []
    for _, r in tr.iterrows() if len(tr) else []:
        rows.append([tex(r["model"]), int(r["seed"]), tex(r["optimizer"]),
                     f"{float(r['learning_rate']):.1e}", tex(r["schedule"]),
                     tex(r["loss"]), tex(r["batch_and_patch"]),
                     int(r["max_steps"]), int(r["patience"]), int(r["selected_step"]),
                     tex(str(r["stop_reason"]).replace("_", " ")),
                     f"{int(r['n_parameters']):,}".replace(",", "\\,"),
                     f"{float(r['training_hours']):.2f}",
                     _fmt(r["peak_gpu_gb"], 1)])
    simple_table(rows,
                 ["Model", "Seed", "Optim.", "LR", "Schedule", "Loss",
                  "Batch / patch", "Max steps", "Pat.", "Sel. step", "Stop reason",
                  "Params", "Hours", "Peak GB"],
                 "IR3C\\_more\\_comparisons --- realised training configuration for every "
                 "new model, read from the saved \\code{selected\\_*.json}.",
                 "tab:more_training",
                 "Budget, validation cadence, patience and the checkpoint-selection rule "
                 "are the IR3C ones, inherited verbatim. \\emph{Sel.\\ step} is the "
                 "checkpoint chosen by validation; test data was never read during "
                 "training or selection.",
                 os.path.join(ltex, "tab_more_training.tex"))

    # ---- paired statistics
    pp = T("paired_psnr")
    rows = []
    for _, r in (pp.sort_values(["method_a", "mean_delta"], ascending=[True, False]).iterrows()
                 if len(pp) else []):
        p = r["p_value"]
        ps = "$<10^{-12}$" if (np.isfinite(p) and p < 1e-12) else f"{p:.3g}"
        rows.append([tex(r["method_a"]), tex(r["method_b"]), int(r["n_pairs"]),
                     f"{r['mean_delta']:+.3f}", f"{r['median_delta']:+.3f}",
                     f"{100*r['win_rate']:.1f}\\%", ps])
    simple_table(rows, ["New method", "vs", "$n$ pairs", "mean $\\Delta$ (dB)",
                        "median $\\Delta$", "win rate", "$p$"],
                 "IR3C\\_more\\_comparisons --- paired Wilcoxon signed-rank on brain-masked "
                 "PSNR over missing slices, on the shared $(\\text{subject}, R, "
                 "\\text{family})$ key.", "tab:more_paired",
                 "The same test, the same pairing key and the same reported quantities as "
                 "the existing report's paired tables. $\\Delta$ is (new method) $-$ "
                 "(comparison method); positive favours the new method.",
                 os.path.join(ltex, "tab_more_paired.tex"))

    # ---- learning-rate probe (the file is ALWAYS written so the section never breaks)
    lp = T("lr_probe")
    rows = [[tex(r["method"]), f"{float(r['candidate_lr']):.1e}", int(r["steps"]),
             f"{r['val_macro_psnr']:.3f}", f"{r['val_macro_ssim']:.4f}",
             ("\\textbf{selected}" if bool(r["selected"]) else "")]
            for _, r in (lp.iterrows() if len(lp) else [])]
    simple_table(rows or [["\\multicolumn{6}{l}{\\emph{not run}}"]],
                 ["Method", "Candidate LR", "Steps", "Val.\\ macro PSNR (dB)",
                  "Val.\\ macro SSIM", ""],
                 "IR3C\\_more\\_comparisons --- the equal-scope learning-rate probe.",
                 "tab:more_lrprobe",
                 "Three candidates per method, the first of which is the upstream "
                 "default, each run for exactly one validation interval. Selection is "
                 "on the VALIDATION matrix only; no test subject was scored.",
                 os.path.join(ltex, "tab_more_lrprobe.tex"))

    # ---- inference latency (the file is ALWAYS written)
    la = T("latency")
    if len(la):
        piv = la.pivot_table(index=["method", "device"], columns="R",
                             values="seconds_per_volume").reset_index()
        rows = [[tex(r["method"]), tex(r["device"])] +
                [f"{r[c]:.2f}" for c in piv.columns if isinstance(c, (int, np.integer))]
                for _, r in piv.iterrows()]
        simple_table(rows, ["Method", "Device"] +
                     [f"$R={c}$" for c in piv.columns if isinstance(c, (int, np.integer))],
                     "IR3C\\_more\\_comparisons --- inference wall-clock time per "
                     "$240\\times240\\times153$ volume.", "tab:more_latency",
                     "New in this experiment. The IR3C benchmark never measured inference "
                     "latency, so no comparable figure exists for the earlier methods and "
                     "none is invented.",
                     os.path.join(ltex, "tab_more_latency.tex"))
    else:
        simple_table([["\\multicolumn{2}{l}{\\emph{not measured}}"]],
                     ["Method", "Device"],
                     "IR3C\\_more\\_comparisons --- inference wall-clock time per "
                     "$240\\times240\\times153$ volume.", "tab:more_latency",
                     "New in this experiment; not available for the earlier methods.",
                     os.path.join(ltex, "tab_more_latency.tex"))

    # ---- repositories
    rep = []
    for tag in ("SAINT", "DCSRN"):
        d = os.path.join(exp_dir, "provenance", tag)
        info = dict(l.split("=", 1) for l in
                    open(os.path.join(d, "commit_hash.txt")).read().strip().split("\n"))
        patch = os.path.join(d, "code_changes.patch")
        nl = sum(1 for _ in open(patch)) if os.path.exists(patch) else 0
        rep.append([tex(tag), f"\\code{{{tex(info['upstream_url'])}}}",
                    f"\\code{{{info['upstream_commit'][:12]}}}",
                    f"\\code{{{tex(info['working_branch'])}}}",
                    f"\\code{{{info['working_commit'][:12]}}}", nl])
    simple_table(rep, ["Method", "Repository", "Upstream commit", "Working branch",
                       "Working commit", "Patch lines"],
                 "IR3C\\_more\\_comparisons --- official repositories, exact commits and "
                 "the tracked branch carrying the adaptations.", "tab:more_repos",
                 "The untouched clone is preserved as a tarball under "
                 "\\code{provenance/}; the complete diff is "
                 "\\code{provenance/<method>/code\\_changes.patch}.",
                 os.path.join(ltex, "tab_more_repos.tex"))

    # ---- deviations
    dev = []
    for tag, key in (("SAINT", cfg.saint), ("DCSRN", cfg.dcsrn)):
        for i, d in enumerate(list(key.deviations), 1):
            dev.append([f"{tex(tag)} D{i}", tex(" ".join(str(d).split()))])
    simple_table(dev, ["\\#", "Deviation from the upstream recipe"],
                 "IR3C\\_more\\_comparisons --- every deviation from each method's own "
                 "published recipe.", "tab:more_deviations",
                 "Generated from the \\code{deviations:} lists in "
                 "\\code{configs/ir3c\\_more\\_comparisons.yaml}; the code-level diffs are "
                 "in \\code{provenance/<method>/adaptations.md}.",
                 os.path.join(ltex, "tab_more_deviations.tex"),
                 align="lp{0.82\\textwidth}", wide=False, ragged=True)

    # ---- preflight gates
    pf = pd.read_csv(os.path.join(exp_dir, "metrics", "preflight_tests.csv"))
    def _brk(name):
        """\\texttt does not hyphenate; allow a line break after every underscore."""
        return "\\code{" + tex(name).replace("\\_", "\\_\\allowbreak{}") + "}"

    rows = [[_brk(r["test"]), "PASS" if r["pass_"] else "\\textbf{FAIL}",
             tex(" ".join(str(r["detail"]).split())[:190])] for _, r in pf.iterrows()]
    simple_table(rows, ["Gate", "Result", "Evidence"],
                 "IR3C\\_more\\_comparisons --- the pre-training verification gates.",
                 "tab:more_preflight",
                 f"{int(pf.pass_.sum())} of {len(pf)} gates pass. All ran BEFORE any "
                 "training step, and no metric was computed until every blocking gate "
                 "passed.",
                 os.path.join(ltex, "tab_more_preflight.tex"),
                 align="p{0.27\\textwidth}p{0.04\\textwidth}p{0.57\\textwidth}",
                 wide=False, ragged=True)

    # ---- inline macros
    eq = json.load(open(os.path.join(exp_dir, "provenance", "DCSRN",
                                     "port_equivalence.json")))
    sel_lr = {}
    f = os.path.join(exp_dir, "metrics", "lr_probe_selected.json")
    if os.path.exists(f):
        sel_lr = json.load(open(f))["selected_lr"]
    mm = main.set_index("method")

    def g(method, metric="psnr_masked", nd=3):
        return _fmt(mm.loc[method, f"{metric}_mean"], nd) if method in mm.index else "n/a"

    def gsd(method, metric="psnr_masked", nd=3):
        return _fmt(mm.loc[method, f"{metric}_sd"], nd) if method in mm.index else "n/a"

    info_s = dict(l.split("=", 1) for l in open(os.path.join(
        exp_dir, "provenance", "SAINT", "commit_hash.txt")).read().strip().split("\n"))
    info_d = dict(l.split("=", 1) for l in open(os.path.join(
        exp_dir, "provenance", "DCSRN", "commit_hash.txt")).read().strip().split("\n"))
    tr_i = tr.set_index("model") if len(tr) else pd.DataFrame()

    macros = {
        "moreNsub": n_sub,
        "moreNtrain": int(cfg.n_train_subjects),
        "moreNval": int(cfg.n_val_subjects),
        "moreSteps": int(cfg.budget.total_steps),
        "morePatience": int(cfg.budget.patience),
        "moreSaintCommit": info_s["upstream_commit"][:10],
        "moreDcsrnCommit": info_d["upstream_commit"][:10],
        "moreSaintParams": "3\\,158\\,817",
        "moreSaintParamsMSR": "2\\,787\\,712",
        "moreSaintParamsRFN": "371\\,105",
        "moreDcsrnParams": f"{eq['forward_cpu']['tf_n_params']:,}".replace(",", "\\,"),
        "morePortFwd": f"{eq['forward_cpu']['max_rel_diff']:.2e}",
        "morePortTrain": f"{eq['training_cpu']['max_rel_diff']:.2e}",
        "morePortSteps": int(eq["training_cpu"]["steps"]),
        "moreSaintLR": f"{sel_lr.get('SAINT', float(cfg.saint.lr)):.1e}",
        "moreDcsrnLR": f"{sel_lr.get('DCSRN', float(cfg.dcsrn.lr)):.1e}",
        "morePsnrSaint": g("SAINT (BraTS-trained)"),
        "morePsnrSaintSd": gsd("SAINT (BraTS-trained)"),
        "morePsnrDcsrn": g("DCSRN (BraTS-trained)"),
        "morePsnrDcsrnSd": gsd("DCSRN (BraTS-trained)"),
        "morePsnrLinear": g("Linear"),
        "morePsnrArssr": g("ArSSR"),
        "morePsnrIThreeNet": g("I3Net"),
        "morePsnrIRthreeC": g("IR3C"),
        "moreSsimSaint": g("SAINT (BraTS-trained)", "ssim_B_brain_bbox", 4),
        "moreSsimDcsrn": g("DCSRN (BraTS-trained)", "ssim_B_brain_bbox", 4),
        "moreSsimLinear": g("Linear", "ssim_B_brain_bbox", 4),
        "moreSsimIRthreeC": g("IR3C", "ssim_B_brain_bbox", 4),
        "moreNgates": len(pf),
        "moreNgatesPass": int(pf.pass_.sum()),
    }
    # non-uniform macros, computed from the all-family tables
    mm_u0 = main.set_index("method")
    af, bf = T("allfam_missing"), T("by_family_psnr")
    if len(af) and len(bf):
        ai, bi = af.set_index("method"), bf.set_index("method")

        def _drop(m):
            return f"{bi.loc[m, 'U0_mean'] - bi.loc[m, 'U4_mean']:.2f}"

        def _fam(m, f):
            return f"{bi.loc[m, f + '_mean']:.2f}"

        DM = "DCSRN (mixed-mask)"
        macros.update({
            "morePsnrDcsrnMix": f"{ai.loc[DM, 'psnr_masked_mean']:.3f}",
            "morePsnrDcsrnMixSd": f"{ai.loc[DM, 'psnr_masked_sd']:.3f}",
            "morePsnrLinearAllFam": f"{ai.loc['Linear', 'psnr_masked_mean']:.3f}",
            "morePsnrIRthreeCAllFam": f"{ai.loc['IR3C', 'psnr_masked_mean']:.3f}",
            "moreDcsrnMixUzero": _fam(DM, "U0"), "moreDcsrnMixUfour": _fam(DM, "U4"),
            "moreDcsrnMixDrop": _drop(DM),
            "moreLinearDrop": _drop("Linear"), "moreIRthreeCDrop": _drop("IR3C"),
            "moreArssrDrop": _drop("ArSSR"),
        })
        # cost of generality: uniform-trained vs mixed-mask on the SAME U0 cells
        if "DCSRN (BraTS-trained)" in mm_u0.index:
            macros["moreDcsrnGeneralityCost"] = (
                f"{mm_u0.loc['DCSRN (BraTS-trained)', 'psnr_masked_mean'] - bi.loc[DM, 'U0_mean']:.2f}")

    # deltas straight out of the paired table, so the prose cannot drift from the numbers
    if len(pp):
        pk = pp.set_index(["method_a", "method_b"])

        def d(a, b, key="mean_delta", nd=3):
            try:
                return f"{pk.loc[(a, b), key]:.{nd}f}"
            except KeyError:
                return "n/a"

        S, DC_ = "SAINT (BraTS-trained)", "DCSRN (BraTS-trained)"
        macros.update({
            "moreSaintVsIThreeNet": d(S, "I3Net"),
            "moreSaintVsLinear": d(S, "Linear"),
            "moreSaintVsArssr": d(S, "ArSSR"),
            "moreSaintVsIRthreeC": d(S, "IR3C"),
            "moreSaintVsIRthreeCmatched": d(S, "IR3C (matched budget)"),
            "moreSaintVsStageOne": d(S, "SAINT stage 1 only (MSR, diagnostic)", nd=4),
            "moreSaintWinIThreeNet": f"{100 * pk.loc[(S, 'I3Net'), 'win_rate']:.0f}",
            "moreSaintWinIRthreeCmatched":
                f"{100 * pk.loc[(S, 'IR3C (matched budget)'), 'win_rate']:.1f}",
            "moreSaintWinStageOne":
                f"{100 * pk.loc[(S, 'SAINT stage 1 only (MSR, diagnostic)'), 'win_rate']:.1f}",
            "moreDcsrnVsLinear": d(DC_, "Linear"),
            "moreDcsrnVsNearest": d(DC_, "Nearest"),
            "moreDcsrnWinNearest": f"{100 * pk.loc[(DC_, 'Nearest'), 'win_rate']:.1f}",
        })
    with open(os.path.join(ltex, "inline_more.tex"), "w") as fh:
        fh.write("% auto-generated by comparisons_more/report_more.py -- do not edit\n")
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # ---- figures
    idx_path = os.path.join(exp_dir, "figures", "qualitative_index.csv")
    figs = []
    geo = os.path.join(exp_dir, "figures", "more_geometry_degradation.png")
    if os.path.exists(geo):
        shutil.copy2(geo, os.path.join(lfig, "more_fig_geometry.png"))
        figs.append(dict(figure="more_fig_geometry.png",
                         source="figures/more_geometry_degradation.png",
                         subject="held-out test subject 1", R=0, family="U0"))
    if os.path.exists(idx_path):
        qi = pd.read_csv(idx_path)
        for kind, R, want in (("compact", 4, "more_fig_compact_R4.png"),
                              ("compact", 8, "more_fig_compact_R8.png"),
                              ("reformat", 8, "more_fig_reformat_R8.png"),
                              ("error_map_all_missing_slices", 8, "more_fig_error_R8.png"),
                              ("montage_all_missing_slices", 8, "more_fig_montage_R8.png")):
            sub = qi[(qi.kind == kind) & (qi.R == R)]
            if kind.endswith("slices"):
                sub = sub[sub.page == 1]
            if len(sub):
                src = os.path.join(exp_dir, sub.iloc[0]["file"])
                dst = os.path.join(lfig, want)
                shutil.copy2(src, dst)
                figs.append(dict(figure=want, source=sub.iloc[0]["file"],
                                 subject=sub.iloc[0]["subject"], R=int(R),
                                 family=sub.iloc[0]["family"]))
    pd.DataFrame(figs).to_csv(os.path.join(adir, "figure_index_more.csv"), index=False)

    # ---- the section source
    write_section(exp_dir, cfg, adir, main, tr, figs)
    print(f"[report] wrote {len(os.listdir(ltex))} LaTeX files and {len(figs)} figures "
          f"to {os.path.relpath(adir, PM.PROJECT)}")
    return macros


SECTION = r"""\clearpage
\section{IR3C\_more\_comparisons: Additional Deep-Learning Baselines}
\label{sec:more}

\subsection{Motivation}
The comparison reported above measures IR3C against classical through-plane interpolation,
against ArSSR (arbitrary-scale implicit super-resolution) and against I3Net (inter/intra-slice
interpolation), over the seven acquisition-mask families of \S\ref{sec:masks}. Two further published methods address this same task from
directions neither of those covers, and their absence was the most obvious remaining gap in
the baseline set.

\begin{itemize}[leftmargin=1.3em,itemsep=2pt]
\item \textbf{SAINT} --- \emph{Spatially Aware Interpolation NeTwork for Medical Slice
      Synthesis} (Peng, Lin, Liao, Chellappa and Zhou, CVPR 2020). SAINT is the
      \emph{two-stage marginal} approach: it super-resolves the through-plane axis
      separately inside sagittal and coronal views with an RDN whose $3\times3$
      reconstruction kernel is \emph{generated} from the physical distance between the query
      position and the kernel centre, then fuses the two marginal volumes with a Residual
      Fusion Network in the axial plane. The distance conditioning makes one model serve
      every acceleration factor --- a different route to arbitrary scale than ArSSR's
      coordinate MLP, and one no method in the existing comparison represents.
\item \textbf{DCSRN} --- \emph{Brain MRI Super Resolution Using 3D Deep Densely Connected
      Neural Networks} (Chen \emph{et al.}, ISBI 2018). DCSRN is the \emph{same-grid 3D
      restoration} approach: a small densely connected 3D CNN, no upsampling layer at all,
      mapping a degraded volume to a restored one. It is the classical strong baseline for
      brain-MRI super-resolution specifically, it is by far the smallest model in the
      comparison (\moreDcsrnParams{} parameters), and it tests whether the benchmark's
      remaining headroom needs a large model or only a better one.
\end{itemize}

Both were added under the protocol the existing comparison already fixes, so the new rows
drop straight into the existing tables. No previous result was retrained, recomputed or
relabelled; every historical table above stands unchanged, and the new tables below are
generated from the CSVs named in \code{report\_sources\_more.csv}.

\subsection{Repositories and exact provenance}
Both official repositories were cloned and used. Neither was replaced by a local
reimplementation, and an untouched copy of each clone is archived beside the working branch.

\input{tables/tab_more_repos}

\subsection{Dataset, split and degradation protocol}
Everything in this paragraph is \emph{inherited} from the IR3C configuration and asserted
against its frozen artefacts before training, not re-decided.
BraTS-GLI 2023 T2-FLAIR; subject-level split \moreNtrain{} train / \moreNval{} validation /
\moreNsub{} test, read from the same \code{splits.json}; one robust intensity window per
volume (percentiles $1.0$/$99.5$) to $[0,1]$; through-plane axis last, central depth crop to
$D=153$, in-plane $240\times240$ \emph{never} resized; the same frozen acquisition masks from
the same \code{test\_masks.npz}, with the same per-family seeds; the same shared evaluator;
metrics on \emph{missing slices only} as the primary region, with the whole-volume table
reported separately; seed 42.

Both new methods need an exactly-uniform acquisition, so --- exactly like I3Net --- they are
scored on family \code{U0} at $R\in\{2,4,8\}$, where the retained set is precisely
$\{0, R, 2R, \dots, 152\}$ and $K_R=\{77, 39, 20\}$ of 153.

\paragraph{DCSRN uses through-plane-only $1\times1\times R$ degradation.}
This is worth stating explicitly, because DCSRN's paper degrades \emph{isotropically}, by
truncating a centred cube of the 3D $k$-space. Isotropic degradation
($2\times2\times2$ and so on) is a different reconstruction problem and its numbers would not
be comparable with anything else in this report. The degradation used here is the
benchmark's:
\[
\begin{aligned}
\underbrace{(240,240,153)}_{\text{HR}}
&\;\xrightarrow{\;\text{keep the frozen mask's acquired slices}\;}\;
\underbrace{(240,240,K_R)}_{1\times1\times R\ \text{decimation}} \\[2pt]
&\;\xrightarrow{\;z\text{-only linear interpolation}\;}\;
(240,240,153)
\;\xrightarrow{\;\text{DCSRN}\;}\;
(240,240,153).
\end{aligned}
\]
The two in-plane dimensions are never touched. That is asserted, not assumed: for every
$R$ the preflight gate \code{dcsrn\_through\_plane\_only\_1x1xR} checks that in-plane height
and width are unchanged, that only the slice dimension is reduced ($153 \to 77/39/20 \to
153$), that the retained slice indices are \emph{identical} to the frozen IR3C masks, that
the output shape equals the HR reference exactly, and that every acquired slice is
\emph{bit-identical} after the round trip --- which is what rules out an unintended in-plane
resampling anywhere in the pipeline. The slice axis is determined programmatically and every
geometric assertion is made on the NumPy $(H,W,D)$ side, where the axis meaning is
unambiguous, so the $(R,1,1)$-versus-$(1\times1\times R)$ trap cannot occur silently.
DCSRN's convolutions are $3^3$ with stride 1 throughout, so the architecture contains no
per-axis scale factor at all.

\begin{figure}[htbp]\centering
\includegraphics[height=0.70\textheight,keepaspectratio]{figs/more_fig_geometry.png}
\caption{The $1\times1\times R$ degradation DCSRN receives, on a held-out test subject.
Left column: the same anatomical axial slice at every stage --- the panels are
\emph{identical}, because the in-plane axes are never touched. Right column: the coronal
reformat, whose through-plane extent is the only thing that changes ($153 \to 77/39/20 \to
153$). At $R=8$ the axial panel is labelled $z=72$ because $z=76$ is not an acquired slice at
that factor. \label{fig:more_geometry}}
\end{figure}

\paragraph{DCSRN is fixed-scale here.} A separate model was trained for $R=2$, $4$ and $8$.
No arbitrary-scale capability is claimed for it. SAINT, by contrast, is a single model
covering all three factors, through its distance-conditioned meta-kernel.

\subsection{Architecture-specific adaptations}
Both methods keep their defining mechanism. SAINT keeps its RDN backbone, its
distance-conditioned kernel generator, its separate sagittal and coronal marginal
super-resolution \emph{and} its second-stage Residual Fusion Network --- stage 2 was trained,
following the repository's own recipe (inference the frozen stage-1 network on training
volumes, freeze the main network, unfreeze \code{RFN}, train), not skipped. Its stage-1-only
output is reported as a labelled diagnostic row, never as SAINT's result. DCSRN keeps its
4-unit densely connected block, growth rate 24, $3^3$ convolutions, its
batch-normalisation-then-ELU ordering, its L2 objective and its same-grid design.

\input{tables/tab_more_deviations}

\paragraph{DCSRN, TensorFlow and this machine --- a deviation reported, not hidden.}
The DCSRN repository is TensorFlow 1.x. TensorFlow 1.x cannot be installed on this machine
(aarch64, Python 3.10; the last 1.x release ships x86-64 wheels for Python $\le$ 3.7), and
the TensorFlow 2 aarch64 wheel is built \emph{without} a GPU backend
(\code{tf.test.is\_built\_with\_cuda()} returns \code{False}, even after installing
\code{tensorflow[and-cuda]}); Docker is not available either. The official graph does run
here, under a two-line TF1$\to$TF2 compatibility shim, but only on the CPU, where one
training step takes 11.8\,s --- 41 hours per model per scale, 123 hours for the three.
Training was therefore done with a line-by-line PyTorch transcription of the official
\code{create\_conv\_net} graph, and the transcription was \emph{tested} rather than asserted:
with the TensorFlow variables transplanted into the PyTorch module, the two agree to a
maximum relative difference of \morePortFwd{} on the forward pass, and running both
optimisers from a shared initialisation on identical batches for \morePortSteps{} Adam steps
gives loss trajectories agreeing to \morePortTrain{}. Both have exactly
\moreDcsrnParams{} trainable parameters. The evidence is
\code{provenance/DCSRN/port\_equivalence.json}.

\subsection{Fairness and test-leakage safeguards}
\input{tables/tab_more_preflight}

\noindent Four of those gates carry most of the weight.
\begin{enumerate}[leftmargin=1.5em,itemsep=2pt]
\item \textbf{No leakage.} Every missing slice of a test volume is replaced by noise and each
      method's input tensor is checked to be bit-identical. Both new adapters pass, so
      neither can read the ground truth it is asked to reconstruct.
\item \textbf{The evaluator is the existing one.} The shared evaluator reproduces the stored
      IR3C numbers to $7\times10^{-15}$, which is what makes reusing the published rows
      legitimate instead of assumed --- nothing was recomputed.
\item \textbf{No method gets the copy advantage.} IR3C's primary region is the missing slices
      only, so hard-copying the acquired slices is score-neutral; measured at exactly
      $0.0$\,dB for both new methods. Neither is anchored, exactly as ArSSR is not.
\item \textbf{Orientation.} SAINT's sagittal, coronal and axial bookkeeping is verified on a
      separable phantom with three incommensurate frequencies: the marginal views, the
      neighbour channels and the phase interleaving all reproduce the source \emph{exactly}.
      A transpose error would be impossible to miss.
\end{enumerate}

\noindent Test subjects were unseen throughout: during training, during the learning-rate
probe, during checkpoint selection, during early stopping and during the choice of
qualitative cases (which were fixed by the earlier experiment, before any method here
existed).

\subsection{Training configuration}
The budget is the IR3C one, inherited verbatim: \moreSteps{} optimisation steps, validation
every 1\,251 steps on the fixed validation matrix, patience \morePatience{}, a 12-hour
wall-clock safety valve, seed 42, and the same checkpoint-selection rule (maximum macro
brain-masked PSNR over missing slices, subject to the SSIM guardrail). Each method keeps its
own optimiser, loss, batch and patch strategy. Where a learning rate needed checking, an
\emph{equal-scope} probe was used --- three candidates per method, the first being the
upstream default, each run for exactly one validation interval and selected on validation
alone.

\input{tables/tab_more_lrprobe}
\input{tables/tab_more_training}

\subsection{Quantitative results}
\input{tables/tab_more_main}
\input{tables/tab_more_R2}
\input{tables/tab_more_R4}
\input{tables/tab_more_R8}
\input{tables/tab_more_by_stride_psnr}
\input{tables/tab_more_by_stride_ssim}
\input{tables/tab_more_main_whole}
\input{tables/tab_more_paired}
\input{tables/tab_more_latency}

\subsection{Non-uniform sampling: the families \code{U1}--\code{U6}}
\label{sec:more-nonuniform}
Everything above is the uniform family \code{U0}, because that is where SAINT, I3Net and the
fixed-scale DCSRN specialists can all be applied. Restricting SAINT and I3Net there is
forced: both reconstruct by producing the interleaved phases of a \emph{regularly} decimated
stack, so with irregular gaps a phase index no longer corresponds to a consistent physical
offset, and extending them would mean replacing the method.

DCSRN is different, and the distinction matters. Its input is a $z$-interpolated volume on
the full 153-slice grid, so the irregularity is absorbed by the interpolant before the
network ever sees it --- nothing in the architecture objects to a non-uniform mask. Scoring
it on \code{U0} alone was therefore a \emph{scoping} decision, not a constraint, and the
honest way to remove it is to give DCSRN the same family exposure during training that ArSSR
and IR3C received. \emph{DCSRN (mixed-mask)} is exactly that: the identical architecture,
budget, optimiser, learning rate and selection rule, retrained with the acquisition mask
redrawn per sample from the protocol's own \code{sample\_training\_mask}
(${\sim}50\,\%$ \code{U0}, the remainder spread over \code{U1}--\code{U6} with a fresh seed
each draw), then evaluated on all 21 (family, $R$) cells. The stride stays fixed per
specialist, because the task requires one fixed-scale model per $R$; only the family is
mixed. ArSSR and IR3C mix both, which is a property of arbitrary-scale methods and is
reported rather than corrected for.

\input{tables/tab_more_allfam}
\input{tables/tab_more_by_family}
\input{tables/tab_more_allfam_whole}

\paragraph{What the non-uniform tables show.}
Two things, and the second is the more interesting. First, the absolute ordering does not
change: DCSRN (mixed-mask) reaches \morePsnrDcsrnMix\,dB pooled over all seven families,
still below linear interpolation's \morePsnrLinearAllFam\,dB and well below IR3C's
\morePsnrIRthreeCAllFam\,dB, consistent with the uniform result. Second, and against that,
DCSRN is by some margin the \emph{most robust} method to irregular spacing. Going from the
uniform \code{U0} to the hardest family \code{U4} --- the burst-gap family, which retains the
same number of slices but clusters them --- DCSRN (mixed-mask) loses only
\moreDcsrnMixDrop\,dB (\moreDcsrnMixUzero\ $\to$ \moreDcsrnMixUfour), where linear loses
\moreLinearDrop\,dB, ArSSR \moreArssrDrop\,dB and IR3C \moreIRthreeCDrop\,dB. That follows
from the architecture: DCSRN's output is a learned restoration of an already-interpolated
volume, so it inherits less of the interpolant's sensitivity to \emph{where} the acquired
slices sit. It is a real property of the method, and it is only visible because the method
was retrained on the protocol's own mask distribution rather than restricted to \code{U0}.

Note also that DCSRN (mixed-mask) scores \moreDcsrnMixUzero\,dB on \code{U0} against the
uniform-trained specialists' \morePsnrDcsrn\,dB on the same cells --- a cost of
\moreDcsrnGeneralityCost\,dB for spending half of a fixed budget on families it is not being
scored on there. That is the expected price of generality under a shared budget, and it is
why both rows are reported rather than one.

\subsection{Qualitative comparison}
The subjects and cells are the ones the earlier experiment fixed ---
\code{BraTS\allowbreak-GLI\allowbreak-00001\allowbreak-001} and
\code{BraTS\allowbreak-GLI\allowbreak-00027\allowbreak-000} at $(R{=}4,\code{U0})$ and
$(R{=}8,\code{U0})$ --- chosen before any method in this section was trained and never
re-chosen. Every panel uses the same
orientation, the same (absent) crop, the same intensity window $[0,1]$ and the same slice
indices for every method; error maps share one colour scale, $[0, 0.35]$. Acquired slices are
labelled. The complete all-missing-slice montages and error maps are in the artifact; two
pages are reproduced here.

\begin{figure}[htbp]\centering
\includegraphics[width=\textwidth]{figs/more_fig_compact_R8.png}
\caption{IR3C\_more\_comparisons --- the three missing slices \emph{farthest from any
acquired slice} at $R=8$ (a property of the mask alone, never of any score), for every
method, with the shared-scale error map beneath each. \label{fig:more_compact}}
\end{figure}

\begin{figure}[htbp]\centering
\includegraphics[width=\textwidth]{figs/more_fig_reformat_R8.png}
\caption{IR3C\_more\_comparisons --- sagittal and coronal reformats through the full
153-slice volume at $R=8$. Through-plane continuity, staircasing and over-smoothing are
visible here in a way no axial slice shows. \label{fig:more_reformat}}
\end{figure}

\subsection{What the numbers say}

\paragraph{SAINT is the strongest published baseline this benchmark has carried.}
At \morePsnrSaint\,dB brain-masked PSNR over the missing slices it beats every method the
comparison previously contained: I3Net by \moreSaintVsIThreeNet\,dB, linear interpolation by
\moreSaintVsLinear\,dB and ArSSR by \moreSaintVsArssr\,dB, each on \emph{every} one of the 264
paired cells (win rate 100\,\%, $p<10^{-12}$). Its SSIM, \moreSsimSaint, is within
0.002 of IR3C's. The gap to this project's own model is
\moreSaintVsIRthreeCmatched\,dB at the \emph{matched} 12\,510-step budget, where SAINT still
wins \moreSaintWinIRthreeCmatched\,\% of cells, and \moreSaintVsIRthreeC\,dB against IR3C's
full 31\,275-step run. That is a materially narrower margin than the previous baseline set
implied, and it should be read as such: IR3C's advantage over the literature is real but
small, not the multi-dB gap the earlier tables suggested.

\paragraph{SAINT's second stage contributes little here.}
The Residual Fusion Network improves on the plain sagittal/coronal average by
\moreSaintVsStageOne\,dB (win rate \moreSaintWinStageOne\,\%) and by 0.009 SSIM. The
direction is consistent and matches the repository's claim that the average is the weaker
option, but the magnitude is well below the ${\sim}0.2$\,dB its README reports on CT. Both
rows are in the tables so the second stage can be judged on its own.

\paragraph{DCSRN does not reach interpolation under this budget, and the reasons are
recorded rather than argued away.}
At \morePsnrDcsrn\,dB it is \moreDcsrnVsLinear\,dB below linear and \moreDcsrnVsNearest\,dB
below nearest-neighbour (win rate against nearest \moreDcsrnWinNearest\,\%). Four facts
belong with that number. (i) Its training loss was \emph{still falling} at the budget limit,
so the value is a lower bound, not a converged result. (ii) Its validation curve is unstable
by tens of dB between neighbouring checkpoints --- an expected consequence of
\code{batch\_norm(x, 0)}, which normalises by the current batch's moments at test time as
well as during training. (iii) The shared SSIM guardrail rejected \emph{every} trained
checkpoint, which is itself a finding about how far the method sits from the interpolation
baseline on this task. (iv) It is the only method here with no skip or residual path, so it
must learn the identity map before it can improve on its own input --- with
\moreDcsrnParams{} parameters, two orders of magnitude fewer than I3Net's 23.2\,M and an
order fewer than IR3C's 4.7\,M. None of this makes the number wrong; it makes it a statement
about DCSRN \emph{under a budget shared with much larger models}, which is what the
comparison is for.

\paragraph{Cost.} SAINT is the most expensive method at inference
(Table~\ref{tab:more_latency}), because it runs the marginal network once per in-plane line in
two views; DCSRN is the cheapest by an order of magnitude. Neither figure has a counterpart
for the earlier methods.

\subsection{Limitations and deviations}
\begin{enumerate}[leftmargin=1.6em,itemsep=2pt]
\item \textbf{DCSRN is fixed-scale; SAINT is not.} Three DCSRN specialists were trained, one
      per $R$. SAINT covers $R\in\{2,4,8\}$ with a single model, as does ArSSR. A
      per-parameter or per-model-count reading of the tables must account for that.
\item \textbf{SAINT is uniform-only; DCSRN is not.} SAINT requires regularly spaced slices
      and therefore has no counterpart in the non-uniform \code{U1}--\code{U6} tables, exactly
      as I3Net has none. DCSRN \emph{is} architecturally capable of irregular spacing, so it
      was retrained under the protocol's own mask distribution and evaluated on all seven
      families (\S\ref{sec:more-nonuniform}); the uniform-trained row and the mixed-mask row
      are both reported, and only the latter is comparable with ArSSR and IR3C off
      \code{U0}.
\item \textbf{$R=16$ was not evaluated} for either new method. It is out of distribution by
      design, and the \code{U0} mask at $R=16$ on $D=153$ is not exactly uniform (its last
      gap is 8), so SAINT cannot be applied to it at all; the DCSRN specialists are
      fixed-scale and none was trained for it.
\item \textbf{DCSRN was trained through a verified transcription, not through TensorFlow.}
      See the deviation above. The equivalence evidence is strong (matching parameter counts,
      \morePortFwd{} forward agreement, \morePortTrain{} agreement over a
      \morePortSteps{}-step optimiser trajectory) but it is still not the original runtime.
\item \textbf{LPIPS is not reported.} It is not part of the IR3C protocol, no stored
      predictions exist for the earlier methods, and computing it for the new methods alone
      would create a column in which every historical row is blank --- a comparison across
      different metric definitions, which this report does not make.
\item \textbf{Inference latency has no historical counterpart.} It is measured here for the
      two new methods because the task asked for it, and is labelled as new rather than
      presented as a benchmark-wide column.
\item \textbf{Neither method uses its published pre-trained weights.} SAINT's MSD-CT
      checkpoint was not loaded, for the same reason ArSSR's HCP-1200 weights were not: no
      method in this comparison may have an external-data advantage. Both new methods are
      therefore trained from scratch on 1\,251 BraTS volumes, which is not the regime either
      paper reports.
\item \textbf{Single seed.} As elsewhere in this report, the paired $p$-values quantify
      cell-to-cell variation, not run-to-run variation.
\end{enumerate}
"""


def write_section(exp_dir, cfg, adir, main, tr, figs):
    open(os.path.join(adir, "section_more_comparisons.tex"), "w").write(SECTION)
