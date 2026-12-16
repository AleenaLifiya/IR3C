#!/usr/bin/env python
"""Training-convergence evidence for the learned comparators and the uniform-only ablation.

Run:  python scripts/make_convergence.py

Reads only the archived checkpoint-selection logs written during training (validation
macro PSNR of every saved checkpoint) and the per-subject validation detail of the P3 arms.
Nothing is retrained and no test data are read.

Outputs
  figs/figA_convergence.{pdf,png}   validation gain over linear vs. step, every comparator
  tables/tab_convergence.tex        budget, stop reason, selected step, late gain
  figs/fig_c1_curve.{pdf,png}       uniform-only (C1) vs. IR3C (A0) per family, with 95% CI

Each method is validated on its own validation matrix (per-factor models on their factor,
SAINT on uniform masks, mask-agnostic models on all families), so curves are drawn as the
gain over linear interpolation on that same matrix. Curves are training diagnostics: they
are macro means over the validation subjects and carry no confidence interval, except in
fig_c1_curve, which is computed per subject.
"""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import common as C
import make_figures as F
from make_figures import BLUE, VERM, GREEN, PURPLE, ORANGE, GREY, INK2, MUTED, DOUBLE, \
    SINGLE, save

X = C.ROOT
MC = os.path.join(X, "IR3C_more_comparisons", "metrics")
BR = os.path.join(X, "runs", "brats_ir3c_20260902")
S2 = os.path.join(X, "IR3C_experiments_V2", "stage2_finetune")
IR3_BRATS = os.path.join(X, "runs", "brats_ir3_standalone_20260830_182349")
IR3_FT = {"OAIZIB": os.path.join(X, "runs", "IR3C_OAIZIB_09Sept_fulltrain_matchedinit",
                                 "IR3C_OAIZIB_09Sept_fulltrain_matchedinit"),
          "IXI": os.path.join(X, "runs", "IR3C_IXItiny_08Sept_matchedinit",
                              "IR3C_IXItiny_08Sept_matchedinit")}
P3 = os.path.join(X, "runs", "IR3C_MedIA_P3_ablations")
C1_LOGS = os.path.join(P3, "IR3C_brats_ablation_v2_C_sampling", "logs")
A0_LOGS = os.path.join(X, "runs", "IR3C_brats_ablation1", "logs")
MATCHED_STEPS = 12510
CLIP = -8.0                         # curves below this are drawn at the axis edge
METHODS = ["DCSRN", "SAINT", "ArSSR", "I3Net", "IR3C"]
COLOR = {"DCSRN": ORANGE, "SAINT": VERM, "ArSSR": PURPLE, "I3Net": GREEN, "IR3C": BLUE}
LS = ["-", "--", ":"]


P18 = os.path.join(X, "runs", "IR3C_BSPC_P18_fullval_reselect")


def _fullval(runs):
    """BraTS comparators re-validated on the full validation list (P18, 122 clean scans):
    their curves and selected steps come from P18; budget and stop reason stay those of
    training. SAINT stage 1 (MSR, fixed under the refinement stage) keeps its training log;
    IR3C's run was re-validated on the same scans by P22 (matched pick unchanged)."""
    if not C.FULLVAL:
        return runs
    p18 = {"DCSRN": "DCSRNmix_x{}", "ArSSR": "ArSSR_slowlr", "I3Net": "I3Net_x{}"}
    out = {}
    for name, rs in runs.items():
        out[name] = []
        for lab, csv, js, which in rs:
            key = None
            if name == "SAINT" and lab == "RFN":
                key = "SAINT_rfn"
            elif name in p18:
                key = p18[name].format(lab.strip("$\\times"))
            if name == "IR3C" and C.FULLVAL_ABL:       # IR3C's own run re-validated (P22)
                csv = os.path.join(C.ROOT, "runs/IR3C_BSPC_P22_ir3c_fullval/selection.csv")
                which = ("p18", os.path.join(C.ROOT, "runs/IR3C_BSPC_P22_ir3c_fullval/"
                                                     "selected_matched.json"))
            if key:
                csv = os.path.join(P18, f"selection_{key}.csv")
                which = ("p18", os.path.join(P18, f"selected_{key}.json"))
            out[name].append((lab, csv, js, which))
    return out


def _brats_runs():
    """name -> list of (sub-label, selection csv, selected json, reported variant)."""
    return _fullval({
        "DCSRN": [(f"$\\times{r}$", os.path.join(MC, f"checkpoint_selection_DCSRNmix_x{r}.csv"),
                   os.path.join(MC, f"selected_DCSRNmix_x{r}.json"), "selected")
                  for r in (2, 4, 8)],
        "SAINT": [(st.upper(), os.path.join(MC, f"checkpoint_selection_SAINT_{st}.csv"),
                   os.path.join(MC, f"selected_SAINT_{st}.json"), "selected")
                  for st in ("msr", "rfn")],
        "ArSSR": [("", os.path.join(BR, "checkpoint_selection_arssr_slowlr.csv"),
                   os.path.join(BR, "selected_arssr_slowlr.json"), "selected")],
        "I3Net": [(f"$\\times{r}$", os.path.join(BR, f"checkpoint_selection_i3net_x{r}.csv"),
                   os.path.join(BR, f"selected_i3net_x{r}.json"), "selected")
                  for r in (2, 4, 8)],
        "IR3C": [("", os.path.join(IR3_BRATS, "checkpoint_selection.csv"),
                  os.path.join(BR, "selected_IR3_matched.json"), "selected")],
    })


def _ft_runs(ds):
    m = os.path.join(S2, ds, "metrics")
    # the paper's DCSRN rows use the best fine-tuned checkpoint where the guardrail rejected
    # every fine-tuned one (common._method_specs)
    bt = {"OAIZIB": {2}, "IXI": {2, 4, 8}}[ds]
    return {
        "DCSRN": [(f"$\\times{r}$", os.path.join(m, f"checkpoint_selection_DCSRNmix_x{r}.csv"),
                   os.path.join(m, f"selected_DCSRNmix_x{r}.json"),
                   "best_trained" if r in bt else "selected") for r in (2, 4, 8)],
        "SAINT": [(st.upper(), os.path.join(m, f"checkpoint_selection_SAINT_{st}.csv"),
                   os.path.join(m, f"selected_SAINT_{st}.json"), "selected")
                  for st in ("msr", "rfn")],
        "ArSSR": [("", os.path.join(m, "checkpoint_selection_ArSSR_slowlr.csv"),
                   os.path.join(m, "selected_ArSSR_slowlr.json"), "selected")],
        "I3Net": [(f"$\\times{r}$", os.path.join(m, f"checkpoint_selection_I3Net_x{r}.csv"),
                   os.path.join(m, f"selected_I3Net_x{r}.json"), "selected")
                  for r in (2, 4, 8)],
        "IR3C": [("", IR3_FT[ds] + "_checkpoint_selection.csv",
                  IR3_FT[ds] + "_selected_checkpoint.json", "selected")],
    }


def runs(ds):
    return _brats_runs() if ds == "BraTS" else _ft_runs(ds)


def load(csv, js, which):
    """Curve and summary of one training run."""
    d = pd.read_csv(csv).sort_values("step").drop_duplicates("step", keep="last")
    step = d.step.to_numpy(int)
    gain = (d.macro_psnr - d.linear_macro_psnr).to_numpy(float)
    j = json.load(open(js))
    if isinstance(which, tuple):                      # P18 re-selection
        sel = int(json.load(open(which[1]))["selected_step"])
    elif which == "best_trained":
        sel = int(j["best_trained_step"])
    else:
        sel = int(j["selected_step"])
    planned = j.get("total_steps_planned")
    if planned is None and "max_epochs" in j:          # IR3C fine-tunes: epochs x steps
        planned = int(j["max_epochs"]) * int(j["steps_per_epoch"])
    planned = planned or j.get("total_steps")
    run = int(step[-1])
    if "stop_reason" in j:
        reason = {"budget_exhausted": "budget"}.get(j["stop_reason"], j["stop_reason"])
        reason = reason.replace("early_stop_patience_", "early stop, patience ")
        reason = reason.replace("wallclock_limit", "wall-clock limit")
    elif j.get("stopped_early"):
        reason = f"early stop, patience {j['patience']}"
    else:
        reason = "budget"
    # late gain: best gain in the final quarter of the steps run minus the best before it
    q = step > 0.75 * run
    late = float(gain[q].max() - gain[~q].max()) if q.any() and (~q).any() else np.nan
    return dict(step=step, gain=gain, sel=sel, sel_gain=float(gain[step == sel][0]),
                planned=int(planned) if planned else run, run=run, reason=reason, late=late,
                improving=bool(j.get("still_improving_at_stop", False)))


def all_runs():
    out = {}
    for ds in C.DATASETS:
        for m, lst in runs(ds).items():
            for sub, csv, js, which in lst:
                r = load(csv, js, which)
                if ds == "BraTS" and m == "IR3C":       # paper model = matched budget
                    r.update(sel=MATCHED_STEPS, planned=MATCHED_STEPS, reason="matched budget",
                             sel_gain=float(r["gain"][r["step"] == MATCHED_STEPS][0]))
                    q = (r["step"] > 0.75 * MATCHED_STEPS) & (r["step"] <= MATCHED_STEPS)
                    e = r["step"] <= 0.75 * MATCHED_STEPS
                    r["late"] = float(r["gain"][q].max() - r["gain"][e].max())
                    r["run"] = MATCHED_STEPS
                out[(ds, m, sub)] = r
    return out


# =========================================================================== figure
def fig_convergence(R):
    fig, axs = plt.subplots(3, 5, figsize=(DOUBLE, 4.6), sharex=False)
    for i, ds in enumerate(C.DATASETS):
        for k, m in enumerate(METHODS):
            ax = axs[i, k]
            subs = [key for key in R if key[0] == ds and key[1] == m]
            lo = 0.0
            for n, key in enumerate(subs):
                r = R[key]
                x = r["step"] / 1000.0
                y = np.maximum(r["gain"], CLIP)
                ax.plot(x, y, color=COLOR[m], ls=LS[n], lw=1.0, marker="o", ms=1.6,
                        label=key[2] or None)
                s = r["step"] == r["sel"]
                ax.plot(x[s], y[s], ls="", marker="o", ms=4.6, mfc="none", mec="black",
                        mew=0.8, zorder=8)
                lo = min(lo, y.min())
            ax.axhline(0, color=GREY, lw=0.8, zorder=1)
            budget = MATCHED_STEPS if ds == "BraTS" else max(R[k_]["planned"] for k_ in subs)
            if ds != "BraTS" and m == "IR3C":
                budget = max(R[k_]["planned"] for k_ in R if k_[0] == ds and k_[1] != "IR3C")
            ax.axvline(budget / 1000.0, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
            if lo <= CLIP + 1e-9:
                ax.set_ylim(CLIP - 0.4, None)
            if i == 0:
                ax.set_title(F.LABEL.get(m, m) if m != "IR3C" else "IR3C", fontsize=8)
            if k == 0:
                ax.set_ylabel(f"{C.DS_LABEL[ds]}\nval. gain (dB)")
            if i == 2:
                ax.set_xlabel("step ($\\times10^3$)")
            ax.tick_params(labelsize=6.5)
    fig.align_ylabels(axs[:, 0])
    hs = [Line2D([], [], color=INK2, lw=1.0, ls=LS[0], label="$\\times2$ model / SAINT MSR stage"),
          Line2D([], [], color=INK2, lw=1.0, ls=LS[1], label="$\\times4$ model / SAINT RFN stage"),
          Line2D([], [], color=INK2, lw=1.0, ls=LS[2], label="$\\times8$ model"),
          Line2D([], [], ls="", marker="o", ms=4.6, mfc="none", mec="black", mew=0.8,
                 label="checkpoint used in the paper"),
          Line2D([], [], color=MUTED, lw=0.7, ls=(0, (2, 2)), label="baseline step budget")]
    fig.tight_layout(h_pad=0.6, w_pad=0.4, rect=(0, 0.05, 1, 1))
    fig.legend(handles=hs, loc="lower center", ncol=5, fontsize=6.5, handlelength=2.0,
               bbox_to_anchor=(0.5, -0.005))
    save(fig, "figA_convergence")


# =========================================================================== table
def _num(v, fmt="{:+.2f}"):
    s = fmt.format(v)
    if float(s) == 0:
        s = "0.00"
    return s.replace("+", "$+$").replace("-", "$-$")


def tab_convergence(R):
    lines = [
        "\\begin{table}[!htbp]",
        "\\caption{Training convergence of every learned method on validation data. "
        "BraTS-GLI is source training from scratch; OAIZIB and IXI-tiny are fine-tuning of "
        "each method's own BraTS-GLI model. Gain is validation PSNR (dB) minus that of linear "
        "interpolation on the same validation matrix. ``Late'' is the best gain in the final "
        "quarter of the steps run minus the best gain before it; a positive value means the "
        "model was still improving when training stopped. For BraTS-GLI IR3C, the run "
        "continued to 31,275 steps; the row describes the matched-budget checkpoint used in "
        "every comparison (``Late'' within the first 12,510 steps). $^{\\dagger}$Best "
        "fine-tuned checkpoint, reported because the SSIM guardrail rejected every "
        "fine-tuned checkpoint (the rule would return the un-fine-tuned model).}",
        "\\label{tab:convergence}",
        "\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lllrrlrrr@{}}",
        "\\toprule",
        "Dataset & Method & Model & Budget & Run & Stop & Selected & Gain & Late \\\\",
        "\\midrule",
    ]
    for i, ds in enumerate(C.DATASETS):
        if i:
            lines.append("\\midrule")
        first = True
        for m in METHODS:
            for key in [k for k in R if k[0] == ds and k[1] == m]:
                r = R[key]
                bt = "$^{\\dagger}$" if (ds, m, key[2]) in BEST_TRAINED else ""
                lines.append(" & ".join([
                    C.DS_LABEL[ds] if first else "",
                    F.LABEL.get(m, m) if m != "IR3C" else "IR3C",
                    key[2] or "---",
                    f"{r['planned']:,}", f"{r['run']:,}", r["reason"],
                    f"{r['sel']:,}{bt}", _num(r["sel_gain"]), _num(r["late"])]) + " \\\\")
                first = False
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table}", ""]
    C.write("tab_convergence.tex", "\n".join(lines))


BEST_TRAINED = {("OAIZIB", "DCSRN", "$\\times2$"), ("IXI", "DCSRN", "$\\times2$"),
                ("IXI", "DCSRN", "$\\times4$"), ("IXI", "DCSRN", "$\\times8$")}


# =========================================================================== C1 curve
def _per_subject(logdir, pattern, epochs):
    """epoch -> DataFrame(subject, group, dpsnr, dssim) averaged within subject and group."""
    out = {}
    for e in epochs:
        p = os.path.join(logdir, pattern.format(e=e))
        d = pd.read_csv(p)
        d["group"] = np.where(d.mask_family == "U0", "U0", "U1\u2013U6")
        d["dpsnr"] = d.psnr_masked - d.linear_psnr
        d["dssim"] = d.ssim - d.linear_ssim
        out[e] = d.groupby(["subject", "group"])[["dpsnr", "dssim"]].mean().reset_index()
    return out


def fig_c1_curve():
    ep = list(range(11))
    c1 = _per_subject(C1_LOGS, "val_detail_C1_uniform_only_epoch{e:03d}.csv", ep)
    a0 = _per_subject(A0_LOGS, "validation_detail_linear_epoch{e:03d}.csv", ep)
    steps = np.array(ep) * 1251 / 1000.0
    fig, axs = plt.subplots(1, 2, figsize=(SINGLE * 2, 1.9))
    summary = {}
    for j, (metric, ylab) in enumerate([("dpsnr", "val. PSNR gain over linear (dB)"),
                                        ("dssim", "val. SSIM gain over linear")]):
        ax = axs[j]
        for name, data, col in [("IR3C (mixed training)", a0, BLUE),
                                ("Uniform-only training", c1, VERM)]:
            for grp, ls in [("U0", "-"), ("U1\u2013U6", "--")]:
                mu, ci = [], []
                for e in ep:
                    s = data[e]
                    s = s[s.group == grp][metric].to_numpy()
                    mu.append(s.mean())
                    ci.append(F.ci(s))
                mu, ci = np.array(mu), np.array(ci)
                ax.plot(steps, mu, color=col, ls=ls, lw=1.2, marker="o", ms=2.2)
                ax.fill_between(steps, mu - ci, mu + ci, color=col, alpha=0.15, lw=0)
                summary[(name, grp, metric)] = (mu, ci)
        ax.axhline(0, color=GREY, lw=0.8, zorder=1)
        ax.set_xlabel("step ($\\times10^3$)")
        ax.set_ylabel(ylab)
        ax.set_xticks(steps[::2])
        ax.set_xticklabels([f"{s:.1f}".rstrip("0").rstrip(".") for s in steps[::2]])
        F.panel(ax, "ab"[j])
    hs = [Line2D([], [], color=BLUE, lw=1.2, label="IR3C (mixed training)"),
          Line2D([], [], color=VERM, lw=1.2, label="Uniform-only training"),
          Line2D([], [], color=INK2, lw=1.2, ls="-", label="U0 validation masks"),
          Line2D([], [], color=INK2, lw=1.2, ls="--", label="U1\u2013U6 validation masks")]
    fig.legend(handles=hs, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07),
               fontsize=6.8)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_c1_curve")
    return summary


if __name__ == "__main__":
    R = all_runs()
    fig_convergence(R)
    tab_convergence(R)
    s = fig_c1_curve()
    for (name, grp, metric), (mu, ci) in sorted(s.items()):
        print(f"  {name:24s} {grp:7s} {metric}: ep1 {mu[1]:+.3f}  ep5 {mu[5]:+.3f}  "
              f"ep10 {mu[10]:+.3f} (CI {ci[10]:.3f})")
    for k, r in R.items():
        print(f"  {k[0]:6s} {k[1]:6s} {k[2]:12s} sel {r['sel']:6d} gain {r['sel_gain']:+.2f} "
              f"late {r['late']:+.3f} {r['reason']}")
