"""
IR3C_more_comparisons/comparisons_more/aggregate_more.py
========================================================
Joins the two NEW methods with the results the prior IR3C run already published, and
produces every aggregate table from saved per-subject CSVs.

Rules enforced here:
  * The prior run's `results_per_volume.csv` is read, never written, never relabelled.
    Every row keeps its original `method` string; a `source` column records which
    experiment produced it.
  * No number is retyped. Every table is computed from a CSV on disk.
  * Aggregation unit is the SUBJECT, as `evaluation.aggregation_unit: subject` requires:
    per-subject values are first averaged over the cells of the requested (R, family) set,
    then mean / sd / median / 95 % CI are taken across the 88 held-out subjects.
  * Statistics use the same test the existing report uses: paired Wilcoxon signed-rank on
    the shared `(subject, R, family)` key, with the mean difference and the win rate.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import protocol_more as PM

METRICS = ["psnr_masked", "psnr_unmasked", "ssim", "ssim_B_brain_bbox", "nmse", "mae",
           "bg_haze"]
HIGHER_IS_BETTER = {"psnr_masked": True, "psnr_unmasked": True, "ssim": True,
                    "ssim_B_brain_bbox": True, "nmse": False, "mae": False,
                    "bg_haze": False}
LABELS = {"psnr_masked": "PSNR-brain (dB)", "psnr_unmasked": "PSNR-full (dB)",
          "ssim": "SSIM", "ssim_B_brain_bbox": "SSIM-bbox", "nmse": "NMSE", "mae": "MAE",
          "bg_haze": "bg energy"}

# Display names. The prompt fixes `DCSRN (BraTS-trained)`, `SAINT (BraTS-trained)`, `ArSSR`,
# `I3Net` and `IR3C`. In the existing report the project's own model is called IR3 and IR3C
# is the comparison experiment it was published in; the two names denote the same rows of
# results_per_volume.csv, so the IR3 rows are shown under the IR3C name with that note.
DISPLAY = {
    "nearest": "Nearest",
    "linear": "Linear",
    "cubic": "Cubic",
    "bicubic": "Bicubic",
    "ArSSR": "ArSSR",
    "ArSSR_slowlr": "ArSSR (slow-decay LR)",
    "I3Net": "I3Net",
    "IR3_full": "IR3C",
    "IR3_matched": "IR3C (matched budget)",
    "DCSRN": "DCSRN (BraTS-trained)",
    "SAINT": "SAINT (BraTS-trained)",
    "SAINT_stage1": "SAINT stage 1 only (MSR, diagnostic)",
    "DCSRN_mixed": "DCSRN (mixed-mask)",
}
# the order every table uses
ORDER = ["Nearest", "Linear", "Cubic", "Bicubic", "DCSRN (BraTS-trained)",
         "DCSRN (mixed-mask)", "SAINT stage 1 only (MSR, diagnostic)",
         "SAINT (BraTS-trained)", "ArSSR", "ArSSR (slow-decay LR)", "I3Net",
         "IR3C (matched budget)", "IR3C"]
NEW_METHODS = ["DCSRN (BraTS-trained)", "SAINT (BraTS-trained)", "DCSRN (mixed-mask)"]
# Methods applicable to the NON-UNIFORM families U1-U6. SAINT and I3Net are excluded by
# their architectures (both need exactly-uniform spacing); the uniform-trained DCSRN is
# excluded because it was never trained there.
ALL_FAMILY_METHODS = ["Nearest", "Linear", "Cubic", "Bicubic", "DCSRN (mixed-mask)",
                      "ArSSR", "ArSSR (slow-decay LR)", "IR3C (matched budget)", "IR3C"]


def load_combined(exp_dir):
    """The prior run's rows plus this experiment's rows, in one frame."""
    prior = pd.read_csv(PM.IR3C_RESULTS)
    prior["source"] = "runs/brats_ir3c_20260902"
    frames = [prior]
    for tag in ("SAINT", "SAINT_stage1", "DCSRN", "DCSRN_mixed"):
        f = os.path.join(exp_dir, "metrics", f"results_{tag}.csv")
        if os.path.exists(f):
            d = pd.read_csv(f)
            d["source"] = "IR3C_more_comparisons"
            frames.append(d)
    df = pd.concat(frames, ignore_index=True, sort=False)
    df["display"] = df["method"].map(DISPLAY).fillna(df["method"])
    return df


def subject_means(df, region, strides, families, methods=None):
    """Per-subject mean over the requested cells, then mean/sd/median/CI over subjects."""
    d = df[(df.region == region) & (df.R.isin(strides)) & (df.mask_family.isin(families))]
    if methods is not None:
        d = d[d.display.isin(methods)]
    per_sub = d.groupby(["display", "subject"], as_index=False)[METRICS].mean()
    rows = []
    for name, g in per_sub.groupby("display"):
        r = dict(method=name, n_subjects=int(g.subject.nunique()),
                 n_cells=int(len(d[d.display == name])))
        for m in METRICS:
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
    out["_o"] = out.method.map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    return out.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def paired_tests(df, region, strides, families, metric="psnr_masked"):
    """Paired Wilcoxon signed-rank on the shared (subject, R, family) key.

    Same test, same key and same reported quantities as
    runs/brats_ir3c_20260902/paired_tests.csv.
    """
    from scipy.stats import wilcoxon
    d = df[(df.region == region) & (df.R.isin(strides)) & (df.mask_family.isin(families))]
    piv = d.pivot_table(index=["subject", "R", "mask_family"], columns="display",
                        values=metric, aggfunc="mean")
    rows = []
    for a in NEW_METHODS:
        if a not in piv.columns:
            continue
        for b in piv.columns:
            if b == a:
                continue
            s = piv[[a, b]].dropna()
            if len(s) < 10:
                continue
            delta = s[a].to_numpy() - s[b].to_numpy()
            try:
                stat, p = wilcoxon(s[a].to_numpy(), s[b].to_numpy())
            except ValueError:
                stat, p = float("nan"), float("nan")
            rows.append(dict(metric=metric, region=region, method_a=a, method_b=b,
                             n_pairs=int(len(s)), mean_delta=float(delta.mean()),
                             median_delta=float(np.median(delta)),
                             sd_delta=float(delta.std(ddof=1)),
                             win_rate=float((delta > 0).mean()),
                             wilcoxon_stat=float(stat), p_value=float(p),
                             a_better=bool(delta.mean() > 0) if HIGHER_IS_BETTER[metric]
                             else bool(delta.mean() < 0)))
    return pd.DataFrame(rows)


def training_table(exp_dir):
    """Everything §7 of the task asks to record, read from the saved selection JSONs."""
    import torch
    rows = []
    cfg_lr = None
    f = os.path.join(exp_dir, "metrics", "lr_probe_selected.json")
    if os.path.exists(f):
        cfg_lr = json.load(open(f))["selected_lr"]
    spec = [
        ("SAINT_msr", "SAINT (BraTS-trained) — stage 1 (MSR)", "SAINT", "Adam", "L1",
         "step halving", "120 slabs (3x240x10)", 1),
        ("SAINT_rfn", "SAINT (BraTS-trained) — stage 2 (RFN)", "SAINT", "Adam", "L1",
         "constant", "8 axial slices (2x240x240)", 1),
        ("DCSRN_x2", "DCSRN (BraTS-trained) x2", "DCSRN", "Adam", "L2 (MSE)",
         "constant", "2 patches (64^3)", 1),
        ("DCSRN_x4", "DCSRN (BraTS-trained) x4", "DCSRN", "Adam", "L2 (MSE)",
         "constant", "2 patches (64^3)", 1),
        ("DCSRN_x8", "DCSRN (BraTS-trained) x8", "DCSRN", "Adam", "L2 (MSE)",
         "constant", "2 patches (64^3)", 1),
        ("DCSRNmix_x2", "DCSRN (mixed-mask) x2", "DCSRN", "Adam", "L2 (MSE)",
         "constant", "2 patches (64^3)", 1),
        ("DCSRNmix_x4", "DCSRN (mixed-mask) x4", "DCSRN", "Adam", "L2 (MSE)",
         "constant", "2 patches (64^3)", 1),
        ("DCSRNmix_x8", "DCSRN (mixed-mask) x8", "DCSRN", "Adam", "L2 (MSE)",
         "constant", "2 patches (64^3)", 1),
    ]
    for name, label, family, optim, loss, sched, batch, _ in spec:
        sj = os.path.join(exp_dir, "metrics", f"selected_{name}.json")
        if not os.path.exists(sj):
            continue
        sel = json.load(open(sj))
        ck = torch.load(os.path.join(exp_dir, sel["selected_path"]), map_location="cpu",
                        weights_only=False)
        npar = ck.get("n_parameters") or ck.get("n_parameters_msr") or \
            ck.get("n_parameters_rfn")
        if npar is None:
            npar = int(sum(v.numel() for v in ck["state_dict"].values()))
        lr0 = ck.get("lr0")
        if lr0 is None and cfg_lr:
            lr0 = cfg_lr.get(family)
        rows.append(dict(
            model=label, seed=42, optimizer=optim, learning_rate=lr0, schedule=sched,
            loss=loss, batch_and_patch=batch,
            max_steps=int(sel["budget"]["total_steps"]),
            validate_every=int(sel["budget"]["val_every"]),
            patience=int(sel["budget"]["patience"]),
            selected_step=int(sel["selected_step"]),
            stopped_at_step=int(sel["stopped_at_step"]),
            stop_reason=str(sel["stop_reason"]),
            n_parameters=int(npar),
            training_hours=float(sel["training_hours"]),
            peak_gpu_gb=(float(sel["peak_gpu_gb"]) if sel.get("peak_gpu_gb") else None),
            val_macro_psnr=float(sel["selected_macro_psnr"]),
            val_macro_ssim=float(sel["selected_macro_ssim"]),
            checkpoint=sel["selected_path"]))
    return pd.DataFrame(rows)


def by_stride(df, region, families, metric, strides=None):
    """Restricted to `strides` on purpose: the prior run also scored the classical methods
    and IR3C at the out-of-distribution R=16, but neither new method was evaluated there, so
    an R=16 column would be a comparison across different method sets."""
    d = df[(df.region == region) & (df.mask_family.isin(families))]
    if strides is not None:
        d = d[d.R.isin(list(strides))]
    per = d.groupby(["display", "R", "subject"], as_index=False)[metric].mean()
    g = per.groupby(["display", "R"])[metric].agg(["mean", "std", "count"]).reset_index()
    out = g.pivot(index="display", columns="R", values="mean")
    sd = g.pivot(index="display", columns="R", values="std")
    out.columns = [f"R{c}_mean" for c in out.columns]
    sd.columns = [f"R{c}_sd" for c in sd.columns]
    res = pd.concat([out, sd], axis=1).reset_index().rename(columns={"display": "method"})
    res["_o"] = res.method.map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    return res.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def by_family(df, region, strides, metric, methods=None):
    """One column per mask family: where irregular spacing actually costs each method."""
    d = df[(df.region == region) & (df.R.isin(list(strides)))]
    if methods is not None:
        d = d[d.display.isin(methods)]
    per = d.groupby(["display", "mask_family", "subject"], as_index=False)[metric].mean()
    g = per.groupby(["display", "mask_family"])[metric].agg(["mean", "std"]).reset_index()
    out = g.pivot(index="display", columns="mask_family", values="mean")
    sd = g.pivot(index="display", columns="mask_family", values="std")
    out.columns = [f"{c}_mean" for c in out.columns]
    sd.columns = [f"{c}_sd" for c in sd.columns]
    res = pd.concat([out, sd], axis=1).reset_index().rename(columns={"display": "method"})
    res["_o"] = res.method.map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    return res.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def make_all(exp_dir, cfg):
    tdir = os.path.join(exp_dir, "metrics", "tables")
    os.makedirs(tdir, exist_ok=True)
    strides = [int(r) for r in cfg.applicable_strides]
    fams = [str(f) for f in cfg.applicable_families]

    df = load_combined(exp_dir)
    df.to_csv(os.path.join(exp_dir, "metrics", "results_combined.csv"), index=False)
    print(f"[aggregate] combined {len(df)} rows, "
          f"{df.display.nunique()} methods, sources {sorted(df.source.unique())}")

    # the comparable set: U0 only, R in {2,4,8}, the cells every method here can be run on
    comp = df[(df.R.isin(strides)) & (df.mask_family.isin(fams))]
    present = sorted(set(comp[comp.region == "missing"].display.unique()))
    print(f"[aggregate] methods present on U0 x {strides}: {present}")

    outs = {}
    outs["main_missing"] = subject_means(df, "missing", strides, fams)
    outs["main_whole"] = subject_means(df, "whole", strides, fams)
    for R in strides:
        outs[f"missing_R{R}"] = subject_means(df, "missing", [R], fams)
        outs[f"whole_R{R}"] = subject_means(df, "whole", [R], fams)
    # the NON-UNIFORM comparison: all seven families, only the methods applicable there
    allf = [f"U{i}" for i in range(7)]
    if "DCSRN (mixed-mask)" in set(df.display.unique()):
        outs["allfam_missing"] = subject_means(df, "missing", strides, allf,
                                               methods=ALL_FAMILY_METHODS)
        outs["allfam_whole"] = subject_means(df, "whole", strides, allf,
                                             methods=ALL_FAMILY_METHODS)
        outs["by_family_psnr"] = by_family(df, "missing", strides, "psnr_masked",
                                           ALL_FAMILY_METHODS)
        outs["paired_allfam_psnr"] = paired_tests(df, "missing", strides, allf,
                                                  "psnr_masked")
    outs["by_stride_psnr"] = by_stride(df, "missing", fams, "psnr_masked", strides)
    outs["by_stride_ssim"] = by_stride(df, "missing", fams, "ssim_B_brain_bbox", strides)
    outs["paired_psnr"] = paired_tests(df, "missing", strides, fams, "psnr_masked")
    outs["paired_ssim"] = paired_tests(df, "missing", strides, fams, "ssim_B_brain_bbox")
    outs["training"] = training_table(exp_dir)

    lat = os.path.join(exp_dir, "metrics", "inference_latency.csv")
    if os.path.exists(lat):
        outs["latency"] = pd.read_csv(lat)
    lp = os.path.join(exp_dir, "metrics", "lr_probe.csv")
    if os.path.exists(lp):
        outs["lr_probe"] = pd.read_csv(lp)

    manifest = []
    for k, v in outs.items():
        p = os.path.join(tdir, f"{k}.csv")
        v.to_csv(p, index=False)
        manifest.append(dict(table=k, file=os.path.relpath(p, PM.PROJECT),
                             rows=len(v), sha256=PM.sha(p)[:16]))
        print(f"[aggregate] {k}: {len(v)} rows -> {os.path.relpath(p, exp_dir)}")
    pd.DataFrame(manifest).to_csv(os.path.join(exp_dir, "metrics", "table_manifest.csv"),
                                  index=False)

    # provenance of every source CSV that fed a table
    src = [dict(file="runs/brats_ir3c_20260902/results_per_volume.csv",
                sha256=PM.sha(PM.IR3C_RESULTS)[:16], role="existing methods, read-only")]
    for tag in ("SAINT", "SAINT_stage1", "DCSRN", "DCSRN_mixed"):
        f = os.path.join(exp_dir, "metrics", f"results_{tag}.csv")
        if os.path.exists(f):
            src.append(dict(file=os.path.relpath(f, PM.PROJECT), sha256=PM.sha(f)[:16],
                            role=f"{tag}, new in IR3C_more_comparisons"))
    pd.DataFrame(src).to_csv(os.path.join(exp_dir, "report_assets",
                                          "report_sources_more.csv"), index=False)
    return outs
