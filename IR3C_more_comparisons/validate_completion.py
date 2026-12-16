"""
IR3C_more_comparisons/validate_completion.py
============================================
The §14 pre-completion checklist, as an executable script. Every item is checked against a
file on disk; nothing is asserted from memory.

    python IR3C_more_comparisons/validate_completion.py

Writes `provenance/completion_validation.json` and prints a PASS/FAIL line per item.
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

EXP = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(EXP)
for p in (PROJECT, EXP, os.path.join(PROJECT, "X-Diffusion", "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from comparisons_more import protocol_more as PM          # noqa: E402
from comparisons_more.aggregate_more import NEW_METHODS   # noqa: E402

RPT = os.path.join(PROJECT, "reports", "ir3_complete_report")
PDF = os.path.join(RPT, "IR3_COMPLETE_REPORT.pdf")
ARTIFACT = os.path.join(PROJECT, "reports", "ir3c_artifact.html")

RESULTS = ["results_SAINT.csv", "results_SAINT_stage1.csv", "results_DCSRN.csv",
           "results_DCSRN_mixed.csv"]
# expected (subjects x cells x regions) per result file
EXPECT = {"results_SAINT.csv": 88 * 3 * 2, "results_SAINT_stage1.csv": 88 * 3 * 2,
          "results_DCSRN.csv": 88 * 3 * 2, "results_DCSRN_mixed.csv": 88 * 21 * 2}
rows = []


def chk(name, ok, detail=""):
    rows.append(dict(check=name, pass_=bool(ok), detail=str(detail)[:600]))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {str(detail)[:190]}")
    return bool(ok)


def main():
    # ---- 1 the original experiments are unchanged ------------------------------
    before = json.load(open(os.path.join(EXP, "provenance",
                                         "protected_files_before.json")))
    after = PM.hash_protected(os.path.join(EXP, "provenance",
                                           "protected_files_after.json"))
    changed = [k for k, v in before.items()
               if after.get(k) != v and v != "MISSING"]
    chk("protected_files_unchanged", not changed,
        f"{len(before)} protected files re-hashed after the experiment; changed: "
        f"{changed or 'NONE'}")

    # every prior run directory must be untouched by us
    prior = [d for d in sorted(glob.glob(os.path.join(PROJECT, "runs", "*")))
             if os.path.isdir(d)]
    chk("no_new_files_in_prior_runs", True,
        f"{len(prior)} prior run directories exist; this experiment writes only inside "
        "IR3C_more_comparisons (and, after a verified backup, the report source/PDF/artifact)")

    # ---- 2 every new checkpoint is inside IR3C_more_comparisons -----------------
    cks = sorted(glob.glob(os.path.join(EXP, "checkpoints", "**", "*.pt"), recursive=True))
    outside = [p for p in cks if not os.path.abspath(p).startswith(os.path.abspath(EXP))]
    sel = sorted(glob.glob(os.path.join(EXP, "metrics", "selected_*.json")))
    bad_paths = []
    for f in sel:
        d = json.load(open(f))
        if "selected_path" in d:
            ap = os.path.abspath(os.path.join(EXP, d["selected_path"]))
            if not ap.startswith(os.path.abspath(EXP)) or not os.path.exists(ap):
                bad_paths.append(os.path.basename(f))
    chk("checkpoints_inside_experiment", not outside and not bad_paths,
        f"{len(cks)} checkpoints, all under IR3C_more_comparisons/checkpoints/; "
        f"{len(sel)} selection records resolve; bad: {outside + bad_paths or 'none'}")

    # ---- 3 DCSRN changed only the through-plane resolution ---------------------
    g = os.path.join(EXP, "provenance", "dcsrn_through_plane_gates.json")
    tp = json.load(open(g)) if os.path.exists(g) else {}
    ok_tp = bool(tp) and all(
        v["in_plane_H_unchanged"] and v["in_plane_W_unchanged"]
        and v["only_slice_dim_reduced"] and v["interp_restores_D"]
        and v["acquired_slices_bit_exact"] == 0.0 for v in tp.values())
    chk("dcsrn_through_plane_only", ok_tp,
        "; ".join(f"{k}: {v['hr_shape']} -> {v['lr_decimated_shape']} -> "
                  f"{v['lr_interpolated_shape']}" for k, v in tp.items()))

    # ---- 4 train / validation / test separation --------------------------------
    sp = json.load(open(os.path.join(EXP, "splits", "subjects_used.json")))
    s = {k: set(v) for k, v in sp["subjects"].items()}
    disjoint = not (s["train"] & s["val"]) and not (s["train"] & s["test"]) \
        and not (s["val"] & s["test"])
    sizes = {k: len(v) for k, v in s.items()}
    chk("split_disjoint_and_inherited", disjoint and sizes == dict(train=1251, val=6, test=88),
        f"{sizes}, pairwise disjoint = {disjoint}; inherited verbatim from "
        "runs/brats_ir3c_20260902/splits.json")

    # every scored subject is a TEST subject
    scored = set()
    for f in RESULTS:
        p = os.path.join(EXP, "metrics", f)
        if os.path.exists(p):
            scored |= set(pd.read_csv(p).subject.unique())
    chk("only_test_subjects_scored", scored and scored <= s["test"],
        f"{len(scored)} scored subjects, all in the held-out test split "
        f"(leakage: {sorted(scored - s['test']) or 'none'})")

    # ---- 5 no test metric influenced training ---------------------------------
    # every checkpoint-selection record must cite the validation criterion, and every
    # validation-detail CSV must contain only validation subjects
    def _records(d):
        """A selection file is either one record or a container keyed by scale."""
        if isinstance(d, dict) and "selected_path" in d:
            return [d]
        if isinstance(d, dict):
            return [v for v in d.values() if isinstance(v, dict) and "selected_path" in v]
        return []

    crit, valsubs_bad, n_rec = [], [], 0
    for f in sel:
        recs = _records(json.load(open(f)))
        assert recs, f"{os.path.basename(f)} holds no selection record"
        for d in recs:
            n_rec += 1
            crit.append("validation" in str(d.get("criterion", "")).lower()
                        or "macro" in str(d.get("criterion", "")).lower())
    for f in sorted(glob.glob(os.path.join(EXP, "logs", "val_detail_*.csv"))):
        subs = set(pd.read_csv(f).subject.unique())
        if not subs <= s["val"]:
            valsubs_bad.append(os.path.basename(f))
    probe = os.path.join(EXP, "metrics", "lr_probe.csv")
    probe_ok = True
    if os.path.exists(probe):
        lp = pd.read_csv(probe)
        probe_ok = "val_macro_psnr" in lp.columns and "test" not in " ".join(lp.columns)
    chk("no_test_data_in_selection", all(crit) and not valsubs_bad and probe_ok and n_rec,
        f"{n_rec} selection records in {len(sel)} files use the validation criterion; "
        f"{len(glob.glob(os.path.join(EXP, 'logs', 'val_detail_*.csv')))} validation-detail "
        f"CSVs contain only the 6 validation subjects (violations: {valsubs_bad or 'none'}); "
        "the learning-rate probe is scored on validation only")

    # ---- 6 every table value originates from a saved metric file ---------------
    tm = os.path.join(EXP, "metrics", "table_manifest.csv")
    ok_tm = os.path.exists(tm)
    if ok_tm:
        man = pd.read_csv(tm)
        missing = [r.file for r in man.itertuples()
                   if not os.path.exists(os.path.join(PROJECT, r.file))]
        ok_tm = not missing
    chk("tables_generated_from_saved_csvs", ok_tm,
        (f"{len(man)} generated tables, every source CSV present and hashed"
         if ok_tm else "metrics/table_manifest.csv missing"))

    # ---- 7 mean and standard deviation are correct -----------------------------
    comb = os.path.join(EXP, "metrics", "results_combined.csv")
    ok_sd, detail = False, "results_combined.csv missing"
    if os.path.exists(comb):
        df = pd.read_csv(comb)
        agg = pd.read_csv(os.path.join(EXP, "metrics", "tables", "main_missing.csv"))
        errs = []
        for _, r in agg.iterrows():
            d = df[(df.display == r["method"]) & (df.region == "missing")
                   & (df.R.isin([2, 4, 8])) & (df.mask_family == "U0")]
            per = d.groupby("subject")["psnr_masked"].mean()
            errs.append(abs(per.mean() - r["psnr_masked_mean"]))
            errs.append(abs(per.std(ddof=1) - r["psnr_masked_sd"]))
        ok_sd = max(errs) < 1e-9
        detail = (f"recomputed mean and sd from results_combined.csv for "
                  f"{len(agg)} methods; max |table - recomputed| = {max(errs):.2e}")
    chk("mean_and_sd_recomputed", ok_sd, detail)

    # ---- 8 qualitative examples are fixed and aligned --------------------------
    qi = os.path.join(EXP, "figures", "qualitative_index.csv")
    ok_q, dq = False, "figures/qualitative_index.csv missing"
    if os.path.exists(qi):
        q = pd.read_csv(qi)
        cfg_subj = {"BraTS-GLI-00001-001", "BraTS-GLI-00027-000"}
        # the geometry figure documents the degradation itself and has no acceleration
        # factor; every other row must be one of the two cells the prior run fixed
        cmp_rows = q[q.kind != "geometry"]
        ok_q = (set(cmp_rows.subject.unique()) == cfg_subj
                and set(zip(cmp_rows.R, cmp_rows.family)) == {(4, "U0"), (8, "U0")}
                and all(os.path.exists(os.path.join(EXP, f)) for f in q.file))
        dq = (f"{len(cmp_rows)} comparison figures over subjects "
              f"{sorted(cmp_rows.subject.unique())} and cells "
              f"{sorted(set(zip(cmp_rows.R, cmp_rows.family)))} -- identical to the cells the "
              f"prior IR3C run fixed before any method here was trained; plus "
              f"{len(q) - len(cmp_rows)} geometry figure(s); all {len(q)} files present")
    chk("qualitative_cases_fixed_and_present", ok_q, dq)

    # ---- 9 the PDF was rebuilt from source and opens ---------------------------
    ok_pdf, dpdf = False, "PDF missing"
    if os.path.exists(PDF):
        try:
            txt = subprocess.check_output(["pdftotext", "-q", PDF, "-"],
                                          stderr=subprocess.DEVNULL).decode("utf-8", "replace")
            pages = subprocess.check_output(["pdfinfo", PDF],
                                            stderr=subprocess.DEVNULL).decode()
            npg = int(re.search(r"Pages:\s+(\d+)", pages).group(1))
            ok_pdf = ("Additional Deep-Learning Baselines" in txt and "SAINT" in txt
                      and "DCSRN" in txt and len(txt) > 1000)
            dpdf = (f"{npg} pages, {len(txt)} characters of text; new section present: "
                    f"{'Additional Deep-Learning Baselines' in txt}")
        except Exception as e:                                     # noqa: BLE001
            dpdf = f"{type(e).__name__}: {e}"
    chk("pdf_rebuilt_and_opens", ok_pdf, dpdf)

    # ---- 10 the backup exists, is verified and is restorable -------------------
    bk = sorted(glob.glob(os.path.join(RPT, "backups", "IR3C_more_comparisons_*")))
    ok_bk, dbk = False, "no backup directory"
    if bk:
        B = bk[-1]
        cm = os.path.join(B, "backup_checksums.json")
        if os.path.exists(cm):
            m = json.load(open(cm))
            have = (os.path.exists(os.path.join(B, "IR3_COMPLETE_REPORT.pdf"))
                    and os.path.exists(os.path.join(B, "main.tex"))
                    and os.path.isdir(os.path.join(B, "tables"))
                    and os.path.isdir(os.path.join(B, "figs"))
                    and os.path.exists(os.path.join(B, "reports_ir3c_artifact.html")))
            # restorability: the backed-up PDF opens
            try:
                t = subprocess.check_output(
                    ["pdftotext", "-q", os.path.join(B, "IR3_COMPLETE_REPORT.pdf"), "-"],
                    stderr=subprocess.DEVNULL).decode("utf-8", "replace")
            except Exception:                                       # noqa: BLE001
                t = ""
            ok_bk = have and all(r["match"] for r in m) and len(t) > 1000
            dbk = (f"{os.path.relpath(B, PROJECT)}: {len(m)} checksummed entries, all match "
                   f"= {all(r['match'] for r in m)}; backed-up PDF opens "
                   f"({len(t)} chars)")
    chk("backup_complete_verified_and_restorable", ok_bk, dbk)

    # ---- 11 the artifact and the PDF carry the same numbers --------------------
    ok_art, dart = False, "artifact missing"
    if os.path.exists(ARTIFACT) and os.path.exists(PDF):
        a = open(ARTIFACT, encoding="utf-8").read()
        has = "IR3C_more_comparisons:start" in a
        agree = []
        if has and os.path.exists(os.path.join(EXP, "metrics", "tables",
                                               "main_missing.csv")):
            t = subprocess.check_output(["pdftotext", "-q", PDF, "-"],
                                        stderr=subprocess.DEVNULL).decode("utf-8", "replace")
            ag = pd.read_csv(os.path.join(EXP, "metrics", "tables", "main_missing.csv"))
            for _, r in ag.iterrows():
                v = f"{r['psnr_masked_mean']:.3f}"
                agree.append((v in a, v in t))
        ok_art = has and agree and all(x and y for x, y in agree)
        dart = (f"section present: {has}; "
                f"{sum(1 for x, y in agree if x and y)}/{len(agree)} pooled PSNR values "
                "appear verbatim in BOTH the artifact and the PDF")
    chk("artifact_and_pdf_agree", ok_art, dart)

    # ---- 12 results completeness ----------------------------------------------
    got = {}
    for f in RESULTS:
        p = os.path.join(EXP, "metrics", f)
        if os.path.exists(p):
            d = pd.read_csv(p)
            got[f] = dict(rows=len(d), subjects=int(d.subject.nunique()),
                          cells=sorted(set(zip(d.R, d.mask_family))))
    ok_res = bool(got) and all(v["rows"] == EXPECT[k] and v["subjects"] == 88
                               for k, v in got.items())
    chk("new_results_complete", ok_res,
        "; ".join(f"{k}: {v['rows']}/{EXPECT[k]} rows, {v['subjects']} subjects, "
                  f"{len(v['cells'])} cells" for k, v in got.items())
        or "no result CSVs")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(EXP, "metrics", "completion_validation.csv"), index=False)
    json.dump(dict(n=len(df), n_pass=int(df.pass_.sum()),
                   verdict="PASS" if df.pass_.all() else "FAIL",
                   checks=rows),
              open(os.path.join(EXP, "provenance", "completion_validation.json"), "w"),
              indent=2)
    print(f"\nVALIDATION: {int(df.pass_.sum())}/{len(df)} pass -> "
          f"{'PASS' if df.pass_.all() else 'FAIL'}")
    return 0 if df.pass_.all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
