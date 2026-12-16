"""
ir3c_oaizib/reporting_oaizib.py
===============================
Every number in the IR3C_OAIZIB_09Sept report is produced here, programmatically, from
`IR3C_OAIZIB_09Sept_results_per_volume.csv`. Nothing is transcribed by hand (§38).

The aggregation, the paired statistics and the `mean ± sd` formatting are IR3C's, imported
unchanged from `comparisons/reporting.py`:

    per_subject()  cells -> one value per (method, subject) within a stratum
    agg()          -> mean +/- sd ACROSS TEST SUBJECTS, with n
    paired()       -> Wilcoxon signed-rank on the shared (subject, R, family) index
    holm()         -> Holm-Bonferroni adjustment
    _fmt_md()      -> the shared "mean ± sd" number format

Only the method names and display labels are OAIZIB-specific, so `DISPLAY_ORDER` / `PRETTY`
and a `table()` wrapper are redefined here rather than mutating the IR3C module.

One table is NEW relative to the OAI run: `table7_finetuning_gain` implements §35 --- the
PAIRED zero-shot -> fine-tuned change, computed per subject first and then aggregated,
with the sign of every metric interpreted correctly.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from comparisons import reporting as R        # IR3C aggregation / stats / formatting
from . import protocol_oaizib as PO

DISPLAY_ORDER = ["nearest", "linear", "cubic", "bicubic", "IR3C_zeroshot", "IR3C_OAIZIB"]
PRETTY = {"nearest": "Nearest", "linear": "Linear", "cubic": "Cubic", "bicubic": "Bicubic",
          "IR3C_zeroshot": "IR3C — zero-shot OAIZIB",
          "IR3C_OAIZIB": "IR3C (OAIZIB fine-tuned)"}
METRICS = PO.METRIC_ORDER

# Display labels. The metric KEYS, their ORDER and the optimisation ARROWS are IR3C's,
# unchanged (§37) -- only the anatomy-specific word is corrected. IR3C's label for
# `psnr_masked` is literally "PSNR-brain" because BraTS volumes are skull-stripped, so
# `gt > 0` IS the brain there. OAIZIB volumes are knee MRI with no stripping of any kind, so `gt > 0` is a
# foreground that is essentially the whole frame (the knee fills the field of view); calling it "brain"
# would be a documentation error. The underlying quantity is unchanged: squared error
# pooled over voxels with `gt > 0` on the evaluated slices.
METRIC_LABELS = dict(PO.METRIC_LABELS)
METRIC_LABELS["psnr_masked"] = "PSNR-fg (dB) ↑"
METRIC_LABELS["ssim_B_brain_bbox"] = "SSIM-bbox ↑"


# --------------------------------------------------------------------------- #
#  assemble the per-volume table (§38)
# --------------------------------------------------------------------------- #
def collect(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, "metrics", "results_*.csv")))
    if not files:
        raise FileNotFoundError(f"no metrics/results_*.csv in {run_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["R"] = df["nominal_R"].astype(int)
    df["method"] = df["method"].astype(str)
    keep = (["subject", "knee_side", "method", "R", "slice_gap_mm", "mask_family", "region",
             "K_retained", "n_scored_slices", "evaluated_foreground_voxel_count"]
            + [c for c in METRICS if c in df.columns]
            + [c for c in ("mse_masked", "mse_unmasked", "grad_mae", "laplacian_mae",
                           "selected_step") if c in df.columns])
    df = df[[c for c in keep if c in df.columns]]
    out = os.path.join(run_dir, f"{PO.RUN_ID}_results_per_volume.csv")
    df.sort_values(["region", "method", "R", "mask_family", "subject"]).to_csv(out,
                                                                              index=False)
    return df, out, files


# --------------------------------------------------------------------------- #
#  tables  (mean +/- sd across test subjects; §26, §27)
# --------------------------------------------------------------------------- #
def table(df_subset, metrics=None):
    """One results table of formatted `mean ± sd` strings, plus the raw aggregate frame.

    Aggregation is `comparisons.reporting.agg`: a subject's cells inside the stratum are
    averaged FIRST, so the reported sd is a between-subject sd across the held-out test
    volumes and not an inflated between-cell sd.
    """
    metrics = [m for m in (metrics or METRICS) if m in df_subset.columns]
    a = R.agg(df_subset, metrics)
    a["_o"] = a.method.map(lambda x: DISPLAY_ORDER.index(x) if x in DISPLAY_ORDER else 99)
    a = a.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    rows = []
    for _, r in a.iterrows():
        row = {"Method": PRETTY.get(r.method, r.method), "n": int(r.n_subjects)}
        for k in metrics:
            row[METRIC_LABELS.get(k, k)] = R._fmt_md(r[f"{k}_mean"], r[f"{k}_sd"], k)
        rows.append(row)
    return pd.DataFrame(rows), a


def _write(run_dir, name, tab, agg_frame, title, note):
    tdir = os.path.join(run_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    tab.to_csv(os.path.join(tdir, f"{PO.RUN_ID}_{name}.csv"), index=False)
    agg_frame.to_csv(os.path.join(tdir, f"{PO.RUN_ID}_{name}_raw.csv"), index=False)
    md = f"### {title}\n\n{note}\n\n{tab.to_markdown(index=False)}\n"
    open(os.path.join(tdir, f"{PO.RUN_ID}_{name}.md"), "w").write(md)
    return md


def build_tables(run_dir, cfg, df):
    """Every quantitative table, each one internally homogeneous in region and stratum."""
    in_dist = list(cfg.in_distribution_strides)
    fams = list(cfg.families)
    miss = df[df.region == "missing"]
    whole = df[df.region == "whole"]
    n_test = int(df.subject.nunique())
    gap = {int(k[1:]): float(v) for k, v in dict(cfg.physical_slice_gap_mm).items()}
    blocks, aggs = {}, {}

    def add(name, sub, title, note):
        if len(sub) == 0:
            return
        tab, a = table(sub)
        a.insert(0, "table", name)
        aggs[name] = a
        blocks[name] = _write(run_dir, name, tab, a, title, note)

    pop = (f"Values are mean ± standard deviation across the **n = {n_test} held-out "
           f"OAIZIB test volumes**. Each subject's cells within the stratum are averaged "
           f"before the standard deviation is taken, so the sd is between-subject.")

    add("table1_main_missing", miss[miss.R.isin(in_dist)],
        f"Table 1 — Missing-slice reconstruction, in-distribution R ∈ {in_dist}, "
        f"all 7 mask families",
        pop + " Metrics are computed on **missing slices only**; acquired slices are "
              "excluded, so hard-copied ground truth cannot inflate any score.")

    for Rv in in_dist:
        add(f"table2_missing_R{Rv}", miss[miss.R == Rv],
            f"Table 2.{Rv} — Missing-slice reconstruction at R = {Rv} "
            f"(slice gap {gap.get(Rv, float('nan')):.2f} mm, all 7 families)",
            pop + " **Missing slices only.**")

    add("table3_ood_R16_missing", miss[miss.R == 16],
        "Table 3 — Missing-slice reconstruction at R = 16 (OUT OF DISTRIBUTION)",
        pop + " **Missing slices only.** R = 16 was never trained on — neither by IR3C on "
              "BraTS nor by this fine-tune on OAIZIB — and is reported separately for "
              f"that reason. K = 7 acquired slices out of {int(cfg.depth)}, a nominal "
              f"{gap.get(16, float('nan')):.2f} mm slice gap.")

    add("table4_main_whole", whole[whole.R.isin(in_dist)],
        f"Table 4 — WHOLE-VOLUME reconstruction, in-distribution R ∈ {in_dist}",
        pop + " Metrics here are computed over **every slice of the volume**, acquired "
              "slices included. They are NOT comparable with Tables 1–3 and are reported "
              "separately for that reason; because acquired slices are hard-copied "
              "identically by every method, whole-volume numbers are systematically "
              "closer together than missing-slice numbers.")

    add("table5_ood_R16_whole", whole[whole.R == 16],
        "Table 5 — WHOLE-VOLUME reconstruction at R = 16 (OUT OF DISTRIBUTION)",
        pop + " **Whole volume.**")

    # by mask family, primary metric only, missing slices, in-distribution
    fam_rows = []
    for fam in fams:
        sub = miss[(miss.mask_family == fam) & (miss.R.isin(in_dist))]
        if not len(sub):
            continue
        a = R.agg(sub, ["psnr_masked", "ssim_B_brain_bbox"])
        af = a.copy()
        af.insert(0, "table", f"family_{fam}")
        aggs[f"family_{fam}"] = af
        row = {"Mask family": fam}
        for _, r in a.iterrows():
            row[PRETTY.get(r.method, r.method)] = R._fmt_md(
                r["psnr_masked_mean"], r["psnr_masked_sd"], "psnr_masked")
        fam_rows.append(row)
    if fam_rows:
        cols = ["Mask family"] + [PRETTY[m] for m in DISPLAY_ORDER
                                  if PRETTY[m] in fam_rows[0]]
        famtab = pd.DataFrame(fam_rows)[cols]
        blocks["table6_by_family"] = _write(
            run_dir, "table6_by_family", famtab, famtab,
            "Table 6 — PSNR-foreground by mask family (missing slices, in-distribution R)",
            pop + " Every family retains exactly the same number of slices at a given R, "
                  "so differences isolate slice *placement*, not the amount of data.")

    allagg = pd.concat(aggs.values(), ignore_index=True) if aggs else pd.DataFrame()
    allagg.to_csv(os.path.join(run_dir, f"{PO.RUN_ID}_aggregate_results.csv"), index=False)
    return blocks, allagg, n_test


# --------------------------------------------------------------------------- #
#  §35 --- the PAIRED fine-tuning gain, zero-shot -> OAIZIB fine-tuned
# --------------------------------------------------------------------------- #
def finetuning_gain(run_dir, cfg, df, region="missing"):
    """Delta_m = metric(IR3C_OAIZIB) - metric(IR3C_zeroshot), per SUBJECT first (§35).

    Zero-shot and fine-tuned are scored on the same subjects with the same frozen masks,
    so the comparison is paired at the (subject, R, family) level. Cells are averaged
    within a subject before the difference is aggregated, so the reported sd is a
    between-subject sd. The sign is interpreted per metric: for PSNR/SSIM larger is
    better, for NMSE/MAE/background energy smaller is better, and the "improved" column
    counts subjects that moved in the beneficial direction.
    """
    from scipy import stats
    metrics = [m for m in METRICS if m in df.columns]
    strata = [("in_distribution", sorted(int(x) for x in cfg.in_distribution_strides))] + \
             [(f"R{int(Rv)}", [int(Rv)]) for Rv in cfg.test_strides]
    rows = []
    for label, Rs in strata:
        sub = df[(df.region == region) & (df.R.isin(Rs))]
        ps = R.per_subject(sub, metrics)
        A = ps[ps.method == "IR3C_OAIZIB"].set_index("subject")[metrics]
        B = ps[ps.method == "IR3C_zeroshot"].set_index("subject")[metrics]
        com = A.index.intersection(B.index)
        if len(com) < 3:
            continue
        for k in metrics:
            d = (A.loc[com, k] - B.loc[com, k]).values.astype(float)
            d = d[np.isfinite(d)]
            if not len(d):
                continue
            hib = bool(PO.METRIC_HIGHER_IS_BETTER.get(k, True))
            better = float((d > 0).mean()) if hib else float((d < 0).mean())
            try:
                p = float(stats.wilcoxon(d).pvalue)
            except Exception:
                p = float("nan")
            rows.append(dict(stratum=label, region=region, metric=k,
                             higher_is_better=hib, n_subjects=int(len(d)),
                             zero_shot_mean=float(B.loc[com, k].mean()),
                             zero_shot_sd=float(B.loc[com, k].std(ddof=1)),
                             fine_tuned_mean=float(A.loc[com, k].mean()),
                             fine_tuned_sd=float(A.loc[com, k].std(ddof=1)),
                             delta_mean=float(np.mean(d)),
                             delta_sd=float(np.std(d, ddof=1)),
                             delta_median=float(np.median(d)),
                             frac_subjects_improved=better,
                             wilcoxon_p=p))
    out = pd.DataFrame(rows)
    if len(out):
        out["holm_p"] = np.nan
        for lab, g in out.groupby("stratum"):
            out.loc[g.index, "holm_p"] = R.holm(g.wilcoxon_p.values)
        out.to_csv(os.path.join(run_dir, "tables",
                                f"{PO.RUN_ID}_finetuning_gain_{region}.csv"), index=False)
        # a readable table for the in-distribution stratum
        g = out[out.stratum == "in_distribution"]
        tab = pd.DataFrame([{
            "Metric": METRIC_LABELS.get(r.metric, r.metric),
            "IR3C zero-shot": R._fmt_md(r.zero_shot_mean, r.zero_shot_sd, r.metric),
            "IR3C OAIZIB-FT": R._fmt_md(r.fine_tuned_mean, r.fine_tuned_sd, r.metric),
            "Δ (FT − zero-shot)": R._fmt_md(r.delta_mean, r.delta_sd, r.metric),
            "subjects improved": f"{r.frac_subjects_improved * 100:.0f}%",
            "Wilcoxon p (Holm)": (f"{r.holm_p:.2e}" if np.isfinite(r.holm_p) else "n/a"),
        } for _, r in g.iterrows()])
        _write(run_dir, f"table7_finetuning_gain_{region}", tab, out,
               f"Table 7 — Paired fine-tuning gain on {'missing slices' if region == 'missing' else 'the whole volume'}, "
               f"in-distribution R ∈ {list(cfg.in_distribution_strides)}",
               "Per-subject paired difference between the OAIZIB fine-tuned model and the "
               "zero-shot IR3C model, evaluated on the SAME test subjects with the SAME "
               "frozen masks. Δ is computed per subject and then averaged; sd is "
               "between-subject. 'subjects improved' counts subjects that moved in the "
               "beneficial direction for that metric (higher for PSNR/SSIM, lower for "
               "NMSE/MAE/background energy).")
    return out


# --------------------------------------------------------------------------- #
#  paired statistics against every baseline
# --------------------------------------------------------------------------- #
def build_paired(run_dir, cfg, df):
    in_dist = list(cfg.in_distribution_strides)
    miss = df[(df.region == "missing") & (df.R.isin(in_dist))]
    rows = []
    for metric in ("psnr_masked", "ssim_B_brain_bbox"):
        for b in ["nearest", "linear", "cubic", "bicubic", "IR3C_zeroshot"]:
            r = R.paired(miss, "IR3C_OAIZIB", b, metric=metric)
            if r:
                rows.append(r)
        for b in ["nearest", "linear", "cubic", "bicubic"]:
            r = R.paired(miss, "IR3C_zeroshot", b, metric=metric)
            if r:
                rows.append(r)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["holm_p"] = R.holm(out.wilcoxon_p.values)
    out.to_csv(os.path.join(run_dir, "tables", f"{PO.RUN_ID}_paired_tests.csv"),
               index=False)
    return out


# --------------------------------------------------------------------------- #
#  training diagnostics (§26, §43)
# --------------------------------------------------------------------------- #
def curves_figure(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist_p = os.path.join(run_dir, f"{PO.RUN_ID}_training_log.csv")
    sel_p = os.path.join(run_dir, f"{PO.RUN_ID}_checkpoint_selection.csv")
    probe_p = os.path.join(run_dir, f"{PO.RUN_ID}_lr_probe.csv")
    if not os.path.exists(hist_p):
        return None
    h = pd.read_csv(hist_p)
    sel = pd.read_csv(sel_p) if os.path.exists(sel_p) else None
    best = json.load(open(os.path.join(run_dir, f"{PO.RUN_ID}_selected_checkpoint.json")))

    fig, ax = plt.subplots(2, 3, figsize=(16.5, 7.5))
    a = ax[0, 0]
    a.plot(h.step, h.train_loss, "-o", ms=3, color="#1f77b4", label="training loss")
    a.set_title("Training loss (IR3C objective)", fontsize=10)
    a.set_xlabel("optimisation step"); a.grid(alpha=0.3); a.legend(fontsize=8)

    a = ax[0, 1]
    src = sel if sel is not None else h
    x = src.step if sel is not None else h.step
    y = src.macro_psnr if sel is not None else h.val_macro_psnr
    a.plot(x, y, "-o", ms=4, color="#d62728", label="IR3C-OAIZIB validation")
    if sel is not None and "linear_macro_psnr" in sel:
        a.axhline(float(sel.linear_macro_psnr.iloc[0]), ls="--", lw=1.2, color="grey",
                  label="linear interpolation")
    if sel is not None and (sel.step == 0).any():
        a.axhline(float(sel[sel.step == 0].macro_psnr.iloc[0]), ls="-.", lw=1.2,
                  color="tab:purple", label="IR3C zero-shot (step 0)")
    a.axvline(int(best["selected_step"]), ls=":", lw=1.5, color="k",
              label=f"selected (epoch {best['selected_epoch']})")
    a.set_title("Validation macro foreground PSNR (dB), missing slices", fontsize=10)
    a.set_xlabel("optimisation step"); a.grid(alpha=0.3); a.legend(fontsize=7)

    a = ax[0, 2]
    if os.path.exists(probe_p):
        pr = pd.read_csv(probe_p)
        for lr, g in pr.groupby("lr"):
            g = g.sort_values("epoch")
            a.plot(g.epoch, g.macro_psnr, "-o", ms=4, label=f"lr = {lr:g}")
        a.set_title("Learning-rate probe (VALIDATION only)", fontsize=10)
        a.set_xlabel("epoch"); a.grid(alpha=0.3); a.legend(fontsize=8)
    else:
        a.axis("off")

    a = ax[1, 0]
    if sel is not None:
        a.plot(sel.step, sel.macro_ssim, "-o", ms=4, label="SSIM")
        a.plot(sel.step, sel.macro_ssim_bbox, "-s", ms=4, label="SSIM-bbox")
        if "linear_macro_ssim" in sel:
            a.axhline(float(sel.linear_macro_ssim.iloc[0]), ls="--", lw=1.2, color="grey",
                      label="linear SSIM")
    a.set_title("Validation SSIM", fontsize=10)
    a.set_xlabel("optimisation step"); a.grid(alpha=0.3); a.legend(fontsize=8)

    a = ax[1, 1]
    a.plot(h.step, h.lr, "-o", ms=3, color="#2ca02c")
    a.set_yscale("log"); a.set_title("Learning rate", fontsize=10)
    a.set_xlabel("optimisation step"); a.grid(alpha=0.3)

    a = ax[1, 2]
    if "val_bg_haze" in h:
        a.plot(h.step, h.val_bg_haze, "-o", ms=3, color="#8c564b", label="validation")
    if "train_bg_haze" in h:
        a.plot(h.step, h.train_bg_haze, "-s", ms=3, color="#e377c2", label="training")
    a.set_title("Background energy (haze)", fontsize=10)
    a.set_xlabel("optimisation step"); a.grid(alpha=0.3); a.legend(fontsize=8)

    fig.suptitle(f"{PO.RUN_ID} — IR3C fine-tuned on OAIZIB: training behaviour",
                 fontsize=11)
    fig.tight_layout()
    out = os.path.join(run_dir, "figures", f"{PO.RUN_ID}_training_curves.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def runtime_table(run_dir, df):
    """Inference cost per volume, measured."""
    p = os.path.join(run_dir, "provenance", f"runtime_{PO.RUN_ID}.json")
    if not os.path.exists(p):
        return pd.DataFrame()
    rt = json.load(open(p))
    rows = [dict(Method=PRETTY.get(k, k),
                 **{"Inference time per volume (s) ↓": f"{v['mean']:.4f} ± {v['sd']:.4f}",
                    "Parameters": str(v.get("params", "0")).replace(",", ""),
                    "n volumes timed": v["n"]})
            for k, v in rt["methods"].items()]
    out = pd.DataFrame(rows)
    out["_o"] = [DISPLAY_ORDER.index(k) if k in DISPLAY_ORDER else 99 for k in rt["methods"]]
    out = out.sort_values("_o").drop(columns="_o")
    out.to_csv(os.path.join(run_dir, "tables", f"{PO.RUN_ID}_runtime.csv"), index=False)
    return out


def build_all(run_dir, cfg):
    df, out_csv, files = collect(run_dir)
    print(f"[report] {len(df)} rows from {len(files)} method files -> "
          f"{os.path.basename(out_csv)}", flush=True)
    blocks, allagg, n_test = build_tables(run_dir, cfg, df)
    gain = finetuning_gain(run_dir, cfg, df, "missing")
    finetuning_gain(run_dir, cfg, df, "whole")
    paired = build_paired(run_dir, cfg, df)
    fig = curves_figure(run_dir)
    rt = runtime_table(run_dir, df)
    print(f"[report] {len(blocks)} tables, {len(gain)} paired gain rows, "
          f"{len(paired)} paired comparisons, {len(rt)} runtime rows, curves -> "
          f"{os.path.basename(fig) if fig else 'n/a'}", flush=True)
    from .report_text_oaizib import write_report
    write_report(run_dir, cfg, df, blocks, allagg, paired, gain, n_test)
    return df
