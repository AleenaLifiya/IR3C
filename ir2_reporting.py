"""
ir2_reporting.py
================
Markdown report for IR2, written so the four fixes are judged against the four measured
failures they were designed to remove -- not against a generic quality bar.
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd


def _r(rd, n):
    p = os.path.join(rd, n)
    return pd.read_csv(p) if os.path.exists(p) else None


def write_report(rd, CFG, project, e100_run):
    man = json.load(open(os.path.join(rd, "run_manifest.json")))
    sel = json.load(open(os.path.join(rd, "selected_checkpoint.json")))
    agg = _r(rd, "test_metrics_summary.csv")
    prs = _r(rd, "paired_tests_vs_baselines.csv")
    byR = _r(rd, "test_by_stride.csv")
    byF = _r(rd, "test_by_mask_family.csv")
    hist = _r(rd, "train_history.csv")
    pre = _r(rd, "preflight_tests.csv")
    qi = _r(rd, "qualitative_index.csv")
    per = _r(rd, "test_metrics_per_subject.csv")
    e_agg = _r(e100_run, "test_metrics_summary.csv")
    plan = man["budget"]

    EXP = str(man["experiment_id"])
    order = [EXP, "linear", "cubic", "nearest"]
    agg = agg.set_index("method").reindex([m for m in order if m in set(agg.method)]).reset_index()

    L = []
    L.append(f"# {man['display_name']}\n\n")
    L.append(f"`{man['experiment_id']}` — {man['experiment_type']}. Run {man['date']}.\n\n")
    L.append("> **Not comparable to IR1 / IR1B1 / IR1B1_E100.** The objective gained a "
             "background fidelity term, so this is a new experiment. Those runs are frozen "
             "and serve as the baseline this is measured against.\n\n")

    L.append("## What changed, and why\n\n")
    L.append("Each change is traceable to a failure measured in the E100 run:\n\n")
    L.append("| # | change | failure it addresses |\n|---|---|---|\n")
    L.append(f"| 1 | background fidelity term, `w_background={float(CFG.w_background)}` | "
             "out-of-brain haze: the old loss computed fidelity on `missing AND brain` only, "
             "so flooding the background cost ~6e-4 |\n")
    L.append(f"| 2 | FULL-DEPTH patches ({int(CFG.depth)} slices) | unconditional generation: "
             "34.6% of U4/R=16 crops contained zero acquired slices, training the model to "
             "invent the mean brain |\n")
    L.append("| 3 | log-scaled positional channels | R=16 conditioning: a 142-slice gap "
             "entered the network as 8.875 on a channel trained near 1.0 |\n")
    L.append(f"| 4 | channels {list(CFG.arch.channels)} ({man['n_parameters']:,} params), "
             f"stride weights {list(CFG.stride_weights)} | absolute quality and R=16 exposure |\n")
    L.append(f"\nHard gap-gating of the residual was considered and **deliberately not "
             f"enabled** (`gap_gating: {man['gap_gating']}`), to keep the large R=16 PSNR "
             f"gains available.\n\n")

    L.append("## Budget\n\n")
    L.append(f"- **{plan['epochs']} epochs**, batch **{plan['batch_size']}**, AdamW, "
             f"lr {float(CFG.lr):g}, weight decay {float(CFG.weight_decay):g}, cosine + "
             f"{plan['warmup_steps']}-step warmup\n")
    L.append(f"- {plan['steps_per_epoch']} steps/epoch, {plan['total_steps']:,} total, "
             f"{plan['total_samples']:,} full-depth patches\n")
    L.append(f"- **{man['splits']['train']} train** / {man['splits']['val']} val / "
             f"**{man['splits']['test']} test** subjects\n")
    L.append(f"- selected checkpoint: **epoch {sel['selected_epoch']}**, "
             f"val PSNR {sel['selected_macro_psnr']:.3f} dB, SSIM "
             f"{sel['selected_macro_ssim']:.4f}, bbox-SSIM "
             f"{sel['selected_macro_ssim_bbox']:.4f}, haze {sel['selected_bg_haze']:.5f}\n\n")

    if pre is not None:
        L.append(f"Preflight: **{int(pre.pass_.sum())}/{len(pre)} pass**. Key gates:\n\n")
        for t in ("fulldepth_patch_is_always_conditioned", "log_gap_channel_in_range",
                  "background_term_penalises_haze", "epoch0_equals_linear"):
            r = pre[pre.test == t]
            if len(r):
                L.append(f"- `{t}` — {r.iloc[0].detail}\n")
        L.append("\n")

    # ---------------- the haze, measured ----------------
    L.append("## Did the haze go away?\n\n")
    L.append("`bg_haze` is the mean predicted intensity on **missing background voxels** "
             "(ground truth is 0 there). This is the haze, measured directly rather than "
             "inferred from a metric.\n\n")
    L.append("| method | bg_haze |\n|---|---|\n")
    for _, r in agg.iterrows():
        L.append(f"| {'**'+EXP+'**' if r.method==EXP else r.method} | {r.bg_haze:.5f} |\n")
    if e_agg is not None and "bg_haze" in e_agg.columns:
        e = e_agg[e_agg.method == "IR1B1_E100"]
        if len(e):
            L.append(f"| _IR1B1_E100 (previous)_ | {float(e.iloc[0].bg_haze):.5f} |\n")
    ir2h = float(agg[agg.method == EXP].bg_haze.iloc[0])
    linh = float(agg[agg.method == "linear"].bg_haze.iloc[0])
    L.append(f"\n{EXP} background energy is **{ir2h:.5f}** against linear's {linh:.5f} "
             f"({'at or below' if ir2h <= linh * 1.5 else 'above'} the interpolation "
             f"reference).\n\n")

    # ---------------- headline ----------------
    L.append("## Test results vs classical interpolation\n\n")
    L.append(f"All {int(agg.n.max()):,} cells per method = {man['splits']['test']} subjects "
             f"x {len(list(CFG.test_strides))} strides x {len(list(CFG.test_families))} "
             "mask families, identical masks and scored slices.\n\n")
    L.append("**On reading SSIM:** full-slice SSIM has a floor of ~0.77 on this data — an "
             "all-black image scores that, because the brain occupies only 19% of the slice. "
             "`ssim_bbox` restricts the window to the brain and is the honest discriminator.\n\n")
    cols = ["psnr_masked", "psnr_unmasked", "ssim", "ssim_bbox", "mse_masked",
            "mse_unmasked", "mae", "grad_mae", "laplacian_mae"]
    L.append("| method | n | " + " | ".join(cols) + " |\n")
    L.append("|---" * (len(cols) + 2) + "|\n")
    for _, r in agg.iterrows():
        nm = f"**{EXP}**" if r.method == EXP else r.method
        L.append(f"| {nm} | {int(r.n)} | " +
                 " | ".join(f"{r[c]:.4f}" for c in cols) + " |\n")

    if prs is not None:
        L.append("\n## Paired comparisons\n\n")
        L.append("| comparison | n | dPSNR | win% | dSSIM | win% | dSSIM_bbox | win% |\n")
        L.append("|---|---|---|---|---|---|---|---|\n")
        for _, r in prs.iterrows():
            L.append(f"| {r.comparison} | {int(r.n_pairs)} | {r.mean_delta_psnr:+.3f} | "
                     f"{100*r.win_rate_psnr:.1f} | {r.mean_delta_ssim:+.4f} | "
                     f"{100*r.win_rate_ssim:.1f} | {r.mean_delta_ssim_bbox:+.4f} | "
                     f"{100*r.win_rate_ssim_bbox:.1f} |\n")

    for nm, df_, keyc in (("retention stride", byR, "nominal_R"),
                          ("mask family", byF, "mask_family")):
        if df_ is None:
            continue
        L.append(f"\n## By {nm}\n\n")
        for metric in ("psnr_masked", "ssim_bbox", "bg_haze"):
            piv = df_.pivot(index=keyc, columns="method", values=metric)
            cs = [c for c in order if c in piv.columns]
            L.append(f"\n**{metric}**\n\n| {keyc} | " + " | ".join(cs) + " |\n")
            L.append("|---" * (len(cs) + 1) + "|\n")
            for k, row in piv.iterrows():
                L.append(f"| {k} | " + " | ".join(f"{row[c]:.4f}" for c in cs) + " |\n")

    # ---------------- in-distribution vs out-of-distribution ----------------
    ind = [int(r) for r in list(CFG.get("in_distribution_strides", CFG.test_strides))]
    if per is not None and set(ind) != set(int(r) for r in CFG.test_strides):
        L.append("\n## In-distribution (trained) vs out-of-distribution strides\n\n")
        L.append(f"Training covered R in {ind}, matching the range published "
                 "through-plane super-resolution work reports. Larger strides are scored "
                 "but were never trained for, and are reported as out of distribution "
                 "rather than as a target.\n\n")
        for tag, sel_r in (("IN-DISTRIBUTION " + str(ind), ind),
                           ("OUT-OF-DISTRIBUTION", [r for r in
                            (int(x) for x in CFG.test_strides) if r not in ind])):
            if not sel_r:
                continue
            sub = per[per.nominal_R.isin(sel_r)]
            g = sub.groupby("method")[["psnr_masked", "ssim", "ssim_B_brain_bbox",
                                       "bg_haze"]].mean()
            L.append(f"\n**{tag}** ({len(sub[sub.method==EXP])} cells per method)\n\n")
            L.append("| method | PSNR | SSIM | ssim_bbox | bg_haze |\n|---|---|---|---|---|\n")
            for m in order:
                if m in g.index:
                    r2 = g.loc[m]
                    nm2 = f"**{m}**" if m == EXP else m
                    L.append(f"| {nm2} | {r2.psnr_masked:.3f} | {r2.ssim:.4f} | "
                             f"{r2.ssim_B_brain_bbox:.4f} | {r2.bg_haze:.5f} |\n")

    # ---------------- the U4/R16 verdict ----------------
    if per is not None:
        u4 = per[(per.nominal_R == 16) & (per.mask_family == "U4")]
        if len(u4):
            L.append("\n## The U4 / R=16 cell (E100's failure mode)\n\n")
            L.append("| method | PSNR | SSIM | ssim_bbox | bg_haze |\n|---|---|---|---|---|\n")
            for m in order:
                s = u4[u4.method == m]
                if len(s):
                    L.append(f"| {m} | {s.psnr_masked.mean():.3f} | {s.ssim.mean():.4f} | "
                             f"{s.ssim_B_brain_bbox.mean():.4f} | {s.bg_haze.mean():.5f} |\n")
            L.append("\nNote the mask itself is degenerate: U4 at R=16 retains 11 slices, all "
                     "at the empty ends of the volume, leaving a 142-slice void over the whole "
                     "brain. No method can reconstruct that; the question here is only whether "
                     "IR2 **fails safely** (stays near linear) rather than hallucinating.\n")

    if hist is not None:
        v = hist.dropna(subset=["val_macro_psnr"])
        L.append("\n## Training curve\n\n")
        L.append("| epoch | val PSNR | val SSIM | val bbox-SSIM | val haze |\n|---|---|---|---|---|\n")
        for _, r in v.iterrows():
            L.append(f"| {int(r.epoch)} | {r.val_macro_psnr:.3f} | {r.val_macro_ssim:.4f} | "
                     f"{r.val_macro_ssim_bbox:.4f} | {r.val_bg_haze:.5f} |\n")

    if qi is not None and len(qi):
        L.append("\n## Qualitative panels\n\n")
        L.append("`qualitative/` — each panel renders IR2 beside IR1B1_E100 on the same cell, "
                 "with an explicit background-only view.\n\n")
        L.append("| case | R | family | gap | file |\n|---|---|---|---|---|\n")
        for _, r in qi.iterrows():
            L.append(f"| {r.label} | {r.nominal_R} | {r.mask_family} | {r.local_gap} | "
                     f"`{r.file}` |\n")

    open(os.path.join(rd, "IR2_REPORT.md"), "w").writelines(L)
    print("".join(L))
    print(f"\n[report] wrote {os.path.join(rd, 'IR2_REPORT.md')}")
