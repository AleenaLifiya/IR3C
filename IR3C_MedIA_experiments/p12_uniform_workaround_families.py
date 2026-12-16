"""P12 (inference only): SAINT and I3Net on the irregular families through workaround A.

SAINT and I3Net read a regular stride-R grid. Under slice rejection the manuscript already
scores them through workaround A (imputation): the stride-R grid is filled with the acquired
slice where one exists and with the linear interpolant of the acquired slices elsewhere, the
frozen uniform model is run at R, and every acquired slice is copied back
(sra_common.impute_A + sra_datasets._Base.recon). This script applies the same frozen
checkpoints and the same workaround to the irregular families U1-U6, so that Table 4 and the
realisation table no longer leave the two specialists out. Nothing is trained.

Stages
  families      : every test subject of BraTS-GLI / OAIZIB / IXI-tiny, R in {2,4,8},
                  U1-U6 on the shared frozen test masks (Table 4 grid)
  realisations  : BraTS-GLI, R=4, the five frozen P5 masks per subject and family (Table 13)

Gates (abort on failure)
  * U0 through the workaround (acquired grid = stride-R grid) must reproduce the archived
    native SAINT / I3Net PSNR of the paper's tables (first GATE_SUBJ subjects, every R).
  * Linear on every irregular cell must reproduce the archived linear PSNR (families) or the
    P5 linear PSNR (realisations).

Output: runs/IR3C_MedIA_P12_uniform_workaround/<DS>/<stage>/<subject>.csv, STATUS_<DS>_<stage>
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT = "/path/to/IR3C"
sys.path.insert(0, os.path.join(PROJECT, "IR3C_SliceReject_all"))
sys.path.insert(0, os.path.join(PROJECT, "IR3C_MedIA", "scripts"))
import sra_datasets as SD                                     # noqa: E402
import common as MC                                           # noqa: E402

OUT = os.path.join(PROJECT, "runs", "IR3C_MedIA_P12_uniform_workaround")
FAMILIES = ["U1", "U2", "U3", "U4", "U5", "U6"]
RS = (2, 4, 8)
METHODS = ("SAINT_impute", "I3Net_impute")
NATIVE = {"BraTS": {"SAINT_impute": "SAINT", "I3Net_impute": "I3Net"},
          "OAIZIB": {"SAINT_impute": "SAINT_rfn", "I3Net_impute": "I3Net"},
          "IXI": {"SAINT_impute": "SAINT_rfn", "I3Net_impute": "I3Net"}}
GATE_SUBJ = 2
TOL = 1e-3
METRICS = ("psnr_masked", "ssim", "nmse", "mae")


def stored(DSN):
    d = MC.load(DSN)
    return {(m, str(s), int(R), f): float(v) for m, s, R, f, v in
            zip(d.method, d.subject, d.R, d.mask_family, d.psnr_masked)}


def run(DSN, stage):
    ds = SD.load_dataset(DSN)
    root = os.path.join(OUT, DSN, stage)
    os.makedirs(root, exist_ok=True)
    st = stored(DSN)
    if DSN == "BraTS":
        fmasks = ds.P.load_frozen_masks(ds.BM.RUN_MAIN)
        base = {R: ds.P.build_mask(ds.D, R, "U0") for R in RS}
    else:
        fmasks = {k: [int(v) for v in ds.masks[k]] for k in ds.masks}
        base = {R: fmasks[f"R{R}_U0"] for R in RS}
    if stage == "realisations":
        z = np.load(os.path.join(PROJECT, "runs", "IR3C_MedIA_P5_realisations", "masks.npz"))
        p5 = pd.read_csv(os.path.join(PROJECT, "runs", "IR3C_MedIA_P5_realisations",
                                      "cells_all.csv"))
        p5 = {(s, f, int(k)): float(v) for s, f, k, m, v in
              zip(p5.subject, p5.family, p5.k, p5.method, p5.psnr) if m == "linear"}
    t0, n = time.time(), 0
    for i, (_, subj) in enumerate(ds.items):
        out = os.path.join(root, f"{subj}.csv")
        if os.path.exists(out):
            continue
        ts = time.time()
        gt, _ = ds.load(i)
        rows = []

        def cell(m, R, fam, keep, k=-1, ref=np.nan):
            x, _ = ds.recon(m, gt, base[R], keep, R)
            ev = ds.evaluate(x, gt, keep)
            r = dict(subject=subj, method=m, R=R, mask_family=fam, k=k,
                     **{q: float(ev[q]) for q in METRICS}, stored=ref)
            rows.append(r)
            if np.isfinite(ref) and abs(r["psnr_masked"] - ref) > TOL:
                raise SystemExit(f"[P12] GATE FAILED {DSN} {subj} {m} R{R} {fam} k{k}: "
                                 f"{r['psnr_masked']:.6f} vs {ref:.6f}")

        if stage == "families":
            if i < GATE_SUBJ:
                for R in RS:
                    for m in METHODS:
                        cell(m, R, "U0", base[R], ref=st.get((NATIVE[DSN][m], subj, R, "U0"),
                                                             np.nan))
            for R in RS:
                for fam in FAMILIES:
                    keep = list(fmasks[f"R{R}_{fam}"])
                    cell("linear", R, fam, keep, ref=st.get(("linear", subj, R, fam), np.nan))
                    for m in METHODS:
                        cell(m, R, fam, keep)
        else:
            for fam in FAMILIES:
                for k in range(5):
                    keep = [int(v) for v in z[f"{subj}|{fam}|{k}"]]
                    cell("linear", 4, fam, keep, k, ref=p5.get((subj, fam, k), np.nan))
                    for m in METHODS:
                        cell(m, 4, fam, keep, k)
        g = pd.DataFrame(rows)
        assert g.stored.notna().sum() > 0, "no gate reference found"
        g.to_csv(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)
        n += 1
        left = sum(not os.path.exists(os.path.join(root, f"{s}.csv")) for _, s in ds.items)
        print(f"[P12] {DSN} {stage} {i + 1}/{len(ds.items)} {subj} {time.time() - ts:.0f}s "
              f"ETA {(time.time() - t0) / n * left / 3600:.1f} h  gate cells "
              f"{int(g.stored.notna().sum())}", flush=True)
    open(os.path.join(OUT, f"STATUS_{DSN}_{stage}"), "w").write("DONE\n")
    del ds


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--stage", choices=["families", "realisations"], default="families")
    a.add_argument("--datasets", default="BraTS,OAIZIB,IXI")
    a = a.parse_args()
    for DSN in a.datasets.split(","):
        run(DSN, a.stage)


if __name__ == "__main__":
    main()
