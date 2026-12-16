#!/usr/bin/env python
"""
IR3C_experiments_V2 / Stage 3 -- NMSE in every relevant result table.

NMSE is already computed per volume, with the same mask / region / data range as PSNR, SSIM
and MAE, by the shared evaluator (`ir1_audit_common.volume_metrics`, validated bit-for-bit
against the V2 implementation by `test_nmse.py`). The `nmse` column is present in every
stored per-volume results CSV. This script therefore RECOMPUTES THE TABLES FROM THE SAVED
PER-VOLUME OUTPUTS -- no model is re-run and no old result file is altered.

Sources (all read-only):

  BraTS   runs/brats_ir3c_20260902/results_per_volume.csv                (IR3C, I3Net, ArSSR,
          IR3C_more_comparisons/metrics/results_combined.csv              DCSRN, SAINT, classical)
  OAIZIB  runs/IR3C_OAIZIB_09Sept_fulltrain/..._results_per_volume.csv
  IXI     runs/IR3C_IXItiny_08Sept/..._results_per_volume.csv
  + any IR3C_experiments_V2 Stage-2 / Stage-4 per-volume CSV that exists at run time.

Outputs (new V2 files only): stage3_nmse/tables/*.csv and *.tex, plus
stage3_nmse/per_volume_nmse_<dataset>.csv.
"""
from __future__ import annotations
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
sys.path.insert(0, V2)

from ir3c_v2 import masterlog as ML                                    # noqa: E402
from ir3c_v2 import v2tables as VT                                     # noqa: E402
from ir3c_v2 import nmse as NM                                         # noqa: E402
from ir3c_v2.v2paths import (PROJECT, STAGE2, STAGE3, STAGE4, MORE_DIR,  # noqa: E402
                             IR3C_RUN, OAIZIB_RUN, IXI_RUN, ABL1_RUN, ensure)

TAB = ensure(os.path.join(STAGE3, "tables"))

DISPLAY = {
    "IR3_full": "IR3C", "IR3_matched": "IR3C (matched budget)",
    "ArSSR_slowlr": "ArSSR (slow decay)", "ArSSR": "ArSSR (fast decay)",
    "I3Net": "I3Net", "DCSRN": "DCSRN", "DCSRN_mixed": "DCSRN (mixed-mask)",
    "SAINT": "SAINT", "SAINT_stage1": "SAINT (stage 1)",
    "IR3C_OAIZIB": "IR3C (OAIZIB fine-tuned)", "IR3C_IXI": "IR3C (IXI fine-tuned)",
    "IR3C_zeroshot": "IR3C (zero-shot)",
    "nearest": "nearest", "linear": "linear", "cubic": "cubic", "bicubic": "bicubic",
}

ORDER = ["nearest", "linear", "cubic", "bicubic", "DCSRN", "DCSRN (mixed-mask)",
         "ArSSR (fast decay)", "ArSSR (slow decay)", "I3Net", "SAINT (stage 1)", "SAINT",
         "IR3C (zero-shot)", "IR3C (matched budget)", "IR3C (OAIZIB fine-tuned)",
         "IR3C (IXI fine-tuned)", "IR3C"]

TABLE_METRICS = ["psnr_masked", "ssim", "mae", "nmse"]


def _load(path, source):
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path, low_memory=False)
    d["source_file"] = os.path.relpath(path, PROJECT)
    d["source"] = source
    return d


def load_dataset(ds):
    frames = []
    if ds == "BraTS":
        frames.append(_load(os.path.join(IR3C_RUN, "results_per_volume.csv"),
                            "runs/brats_ir3c_20260902"))
        m = _load(os.path.join(MORE_DIR, "metrics", "results_combined.csv"),
                  "IR3C_more_comparisons")
        if m is not None:
            m = m[m.method.isin(["SAINT", "SAINT_stage1", "DCSRN", "DCSRN_mixed"])]
            frames.append(m)
        for f in sorted(glob.glob(os.path.join(STAGE4, "**", "results_*.csv"),
                                  recursive=True)):
            if os.path.basename(f) == "results_per_volume_all_arms.csv":
                continue          # Ablation A's own aggregate output; would duplicate rows
            frames.append(_load(f, "IR3C_experiments_V2/stage4_ablationA"))
    elif ds == "OAIZIB":
        frames.append(_load(os.path.join(
            OAIZIB_RUN, "IR3C_OAIZIB_09Sept_fulltrain_results_per_volume.csv"),
            "runs/IR3C_OAIZIB_09Sept_fulltrain"))
        for f in sorted(glob.glob(os.path.join(STAGE2, "OAIZIB", "metrics",
                                               "results_*.csv"))):
            if os.path.basename(f) == "results_combined_v2.csv":
                continue          # stage 2's own aggregate output; would duplicate rows
            frames.append(_load(f, "IR3C_experiments_V2/stage2_finetune/OAIZIB"))
    elif ds == "IXI":
        frames.append(_load(os.path.join(
            IXI_RUN, "IR3C_IXItiny_08Sept_results_per_volume.csv"),
            "runs/IR3C_IXItiny_08Sept"))
        for f in sorted(glob.glob(os.path.join(STAGE2, "IXI", "metrics",
                                               "results_*.csv"))):
            if os.path.basename(f) == "results_combined_v2.csv":
                continue          # stage 2's own aggregate output; would duplicate rows
            frames.append(_load(f, "IR3C_experiments_V2/stage2_finetune/IXI"))
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True, sort=False)
    df["display"] = df["method"].map(DISPLAY).fillna(df["method"])
    return df


def _order(df):
    df = df.copy()
    df["_o"] = df.method.map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    return df.sort_values(["_o", "method"]).drop(columns="_o").reset_index(drop=True)


def common_support(df, strides=(2, 4, 8)):
    """The mask families EVERY method in `df` can actually be evaluated on.

    I3Net, DCSRN and SAINT require an exactly-uniform mask, so they exist only on U0.
    Pooling a U0-only method against a U0--U6 method would compare different cells, so the
    cross-method table is restricted to the common support (U0) -- the convention
    `IR3C_more_comparisons/comparisons_more/aggregate_more.py` already uses -- and a second
    table reports U0--U6 for the family-agnostic methods only.
    """
    d = df[(df.region == "missing") & (df.R.isin(list(strides)))]
    per = d.groupby("display").mask_family.agg(lambda s: set(s.unique()))
    common = set.intersection(*per.values) if len(per) else set()
    allfam = sorted(set(df.mask_family.unique()))
    full = sorted([m for m, s in per.items() if set(allfam) <= s])
    return sorted(common), allfam, full


def build(ds, log=print):
    df = load_dataset(ds)
    if df is None:
        log(f"[nmse:{ds}] no sources -- skipped")
        return None
    in_dist = [2, 4, 8]
    fams, allfam, full_methods = common_support(df, in_dist)
    log(f"[nmse:{ds}] common-support families {fams}; "
        f"family-agnostic methods {full_methods}")
    out = {}

    # per-volume NMSE export (machine readable, the primary region)
    pv = df[(df.region == "missing")][
        [c for c in ("subject", "display", "method", "R", "mask_family", "K_retained",
                     "nmse", "psnr_masked", "ssim", "mae", "source", "source_file")
         if c in df.columns]]
    pv.to_csv(os.path.join(STAGE3, f"per_volume_nmse_{ds}.csv"), index=False)

    for region, tag in (("missing", "missing"), ("whole", "whole")):
        # ---- in-distribution, pooled over families -------------------------
        a = VT.subject_means(df, region=region, strides=in_dist, families=fams,
                             metrics=TABLE_METRICS, method_col="display")
        if a.empty:
            continue
        a = _order(a)
        a.insert(0, "dataset", ds)
        a.insert(1, "region", region)
        a.insert(2, "strides", "2,4,8")
        a.to_csv(os.path.join(TAB, f"nmse_{ds}_{tag}_R2-8.csv"), index=False)
        out[f"{tag}_R2-8"] = a

        rows = [[VT.esc(r["method"]), int(r["n_subjects"])] +
                [VT.mean_sd(r, m) for m in TABLE_METRICS] for _, r in a.iterrows()]
        VT.latex_table(
            os.path.join(TAB, f"tab_v2_nmse_{ds}_{tag}_R2-8.tex"),
            ["Method", "$n$"] + VT.metric_header(TABLE_METRICS), rows,
            f"{ds} --- through-plane sparse-slice reconstruction, in-distribution "
            f"$1{{\\times}}1{{\\times}}2$, $1{{\\times}}1{{\\times}}4$ and "
            f"$1{{\\times}}1{{\\times}}8$ pooled, region \\code{{{region}}}. "
            f"Mask families: \\code{{{','.join(fams)}}} (the common support of every method "
            f"in the table). Mean $\\pm$ sd \\textbf{{across test volumes}} "
            f"($n$ volumes; per-subject mean over "
            f"{len(in_dist)}$\\times${len(fams)} mask cells taken first). "
            f"NMSE $=\\sum_i(\\hat x_i-x_i)^2/\\sum_i x_i^2$ on the same foreground mask "
            f"and data range as the other metrics.",
            f"tab:v2nmse{ds.lower()}{tag}", "l r " + "c" * len(TABLE_METRICS),
            note="$\\uparrow$ higher is better, $\\downarrow$ lower is better. "
                 "Generated by \\code{IR3C\\_experiments\\_V2/stage3\\_nmse/"
                 "build\\_nmse\\_tables.py}.")

        # ---- per degradation factor ---------------------------------------
        for R in in_dist + [16]:
            if R not in set(df.R.unique()):
                continue
            aR = VT.subject_means(df, region=region, strides=[R], families=fams,
                                  metrics=TABLE_METRICS, method_col="display")
            if aR.empty:
                continue
            aR = _order(aR)
            aR.insert(0, "dataset", ds)
            aR.insert(1, "region", region)
            aR.insert(2, "R", R)
            aR.to_csv(os.path.join(TAB, f"nmse_{ds}_{tag}_R{R}.csv"), index=False)
            out[f"{tag}_R{R}"] = aR
            rows = [[VT.esc(r["method"]), int(r["n_subjects"])] +
                    [VT.mean_sd(r, m) for m in TABLE_METRICS] for _, r in aR.iterrows()]
            ood = R == 16
            VT.latex_table(
                os.path.join(TAB, f"tab_v2_nmse_{ds}_{tag}_R{R}.tex"),
                ["Method", "$n$"] + VT.metric_header(TABLE_METRICS), rows,
                f"{ds} --- $1{{\\times}}1{{\\times}}{R}$ through-plane sparse-slice "
                f"reconstruction, region \\code{{{region}}}"
                + (r", \textbf{out of distribution} (no model was trained at $R{=}16$)"
                   if ood else "") +
                f". Mean $\\pm$ sd across test volumes.",
                f"tab:v2nmse{ds.lower()}{tag}R{R}", "l r " + "c" * len(TABLE_METRICS),
                note="$\\uparrow$ higher is better, $\\downarrow$ lower is better.")

    # ---- all-family table, family-agnostic methods only -----------------
    if set(allfam) != set(fams) and full_methods:
        af = VT.subject_means(df[df.display.isin(full_methods)], region="missing",
                              strides=in_dist, families=allfam, metrics=TABLE_METRICS,
                              method_col="display")
        if not af.empty:
            af = _order(af)
            af.insert(0, "dataset", ds)
            af.to_csv(os.path.join(TAB, f"nmse_{ds}_missing_allfamilies_R2-8.csv"),
                      index=False)
            out["missing_allfam_R2-8"] = af
            rows = [[VT.esc(r["method"]), int(r["n_subjects"])] +
                    [VT.mean_sd(r, m) for m in TABLE_METRICS] for _, r in af.iterrows()]
            VT.latex_table(
                os.path.join(TAB, f"tab_v2_nmse_{ds}_missing_allfamilies_R2-8.tex"),
                ["Method", "$n$"] + VT.metric_header(TABLE_METRICS), rows,
                f"{ds} --- the \\emph{{family-agnostic}} methods only, evaluated on all "
                f"seven acquisition-mask families \\code{{{','.join(allfam)}}} at "
                f"$1{{\\times}}1{{\\times}}2$/$4$/$8$, region \\code{{missing}}. "
                f"I3Net, DCSRN and SAINT are absent because they require an exactly "
                f"uniform mask and exist only on \\code{{U0}}.",
                f"tab:v2nmse{ds.lower()}allfam", "l r " + "c" * len(TABLE_METRICS),
                note="$\\uparrow$ higher is better, $\\downarrow$ lower is better.")

    # ---- NMSE by stride, one compact table ------------------------------
    bs = VT.by_stride(df, region="missing", strides=in_dist + [16], families=fams,
                      metric="nmse", method_col="display")
    bs.insert(0, "dataset", ds)
    bs.to_csv(os.path.join(TAB, f"nmse_by_stride_{ds}.csv"), index=False)
    piv = bs.pivot(index="display", columns="R", values="nmse_mean")
    pivsd = bs.pivot(index="display", columns="R", values="nmse_sd")
    piv = piv.reindex([m for m in ORDER if m in piv.index] +
                      [m for m in piv.index if m not in ORDER])
    cols = [c for c in piv.columns]
    rows = []
    for m in piv.index:
        rows.append([VT.esc(m)] + [f"{piv.loc[m, c]:.4f} $\\pm$ {pivsd.loc[m, c]:.4f}"
                                   if np.isfinite(piv.loc[m, c]) else "---" for c in cols])
    VT.latex_table(
        os.path.join(TAB, f"tab_v2_nmse_by_stride_{ds}.tex"),
        ["Method"] + [f"$1{{\\times}}1{{\\times}}{int(c)}$" for c in cols], rows,
        f"{ds} --- NMSE $\\downarrow$ by through-plane sparsity factor "
        f"(region \\code{{missing}}, pooled over mask families U0--U6). "
        f"Mean $\\pm$ sd across test volumes. $1{{\\times}}1{{\\times}}16$ is "
        f"\\textbf{{out of distribution}}.",
        f"tab:v2nmsestride{ds.lower()}", "l" + "c" * len(cols),
        note="Lower is better.")

    # ---- pooled NMSE, reported separately and labelled ------------------
    d = df[(df.region == "missing") & (df.R.isin(in_dist))]
    pool = []
    for name, g in d.groupby("display"):
        pool.append(dict(dataset=ds, method=name,
                         mean_of_per_volume_nmse=float(np.nanmean(g.nmse)),
                         n_cells=int(len(g)),
                         note="pooled-over-cells mean; NOT the per-volume aggregate"))
    pd.DataFrame(pool).to_csv(os.path.join(TAB, f"nmse_pooled_{ds}_LABELLED.csv"),
                              index=False)
    log(f"[nmse:{ds}] {len(out)} tables, {pv.subject.nunique()} subjects, "
        f"{pv.display.nunique()} methods")
    return out


def main():
    rec = ML.start("stage3_nmse:tables",
                   notes="NMSE tables recomputed from saved per-volume outputs; no model "
                         "re-run, no existing result file altered")
    try:
        summary = {}
        for ds in ("BraTS", "OAIZIB", "IXI"):
            o = build(ds)
            summary[ds] = sorted(o.keys()) if o else "no sources"
        json.dump(summary, open(os.path.join(STAGE3, "nmse_tables_manifest.json"), "w"),
                  indent=2)
        ML.finish(rec, status="success", outputs=[TAB], result=summary)
    except Exception:
        import traceback
        traceback.print_exc()
        ML.finish(rec, status="failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
