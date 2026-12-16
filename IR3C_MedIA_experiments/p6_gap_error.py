"""
IR3C_MedIA_experiments/p6_gap_error.py
======================================
P6 of IR3C_paper_TODO.md: per-slice reconstruction error against local slice geometry
(Fig. 8 of the MedIA manuscript). BraTS-GLI test split (n=88).

No source run archived reconstruction volumes or per-slice errors, so every cell is
re-inferred through the call paths that earlier runs proved reproducible:
  * grid cells  = frozen U0-U6 x R in {2,4,8} test masks (`protocol.eval_grid`), methods
    linear / cubic / bicubic / ArSSR (slow-decay, = Table 3) / DCSRN (mixed-mask) / IR3C
    (matched); SAINT and I3Net on U0 only. Raw model output, exactly as the source test
    stages scored it.
  * reject cells = the 12 p>0 slice-rejection conditions of `IR3C_SliceReject_all`
    (base R in {2,4}, random/burst, p in {0.1,0.2,0.3}), masks from its own seeded generator,
    reconstructed by its own `ds.recon` (hard copy + clip), methods linear / bicubic / cubic /
    ArSSR / DCSRNmix / SAINT_impute (A) / SAINT_subset (B) / IR3C.

Gate: for every cell that has a stored per-volume PSNR, the PSNR re-assembled from the
per-slice sums written here must reproduce it (|d| <= TOL dB). The first subject aborts on
failure; afterwards failures are counted in cells.csv and reported.

Per missing slice z it stores: run length g_z of the gap containing z, distance d_z to the
nearest kept slice, edge flag (no kept slice on one side), foreground voxel count n_fg
(gt > 0), sum of squared error and sum of absolute error over the foreground.

  python IR3C_MedIA_experiments/p6_gap_error.py [--limit-subjects N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT = "/path/to/IR3C"
SRA = os.path.join(PROJECT, "IR3C_SliceReject_all")
for _p in (PROJECT, SRA):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RD = os.path.join(PROJECT, "runs", "IR3C_MedIA_P6_gap_error")
REJ_STORED = os.path.join(PROJECT, "runs", "IR3C_SliceReject_all", "BraTS", "per_subject")
TOL = 1e-3            # dB, same tolerance as the IR3C_SliceReject_all p=0 gate

GRID_METHODS = [("linear", "linear"), ("cubic", "cubic"), ("bicubic", "bicubic"),
                ("ArSSR", "ArSSR_slowlr"), ("DCSRNmix", "DCSRN_mixed"),
                ("IR3C", "IR3_matched")]
GRID_U0_ONLY = [("SAINT", "SAINT"), ("I3Net", "I3Net")]
REJ_METHODS = ["linear", "bicubic", "cubic", "ArSSR", "DCSRNmix", "SAINT_impute",
               "SAINT_subset", "IR3C"]


def geometry(keep, D):
    """(z, g_z, d_z, edge) for every missing slice."""
    keep = np.asarray(sorted(int(k) for k in keep))
    known = np.zeros(D, bool)
    known[keep] = True
    out = []
    z = 0
    while z < D:
        if known[z]:
            z += 1
            continue
        a = z
        while z < D and not known[z]:
            z += 1
        b = z - 1                                  # run [a, b] of missing slices
        g = b - a + 1
        left = a - 1 if a > 0 else None
        right = b + 1 if b + 1 < D else None
        for q in range(a, b + 1):
            ds = [q - left] if left is not None else []
            ds += [right - q] if right is not None else []
            out.append((q, g, min(ds), int(left is None or right is None)))
    return out


def slice_rows(x, gt, keep, D):
    geo = geometry(keep, D)
    zs = np.array([g[0] for g in geo], int)
    p, t = x[:, :, zs].astype(np.float32), gt[:, :, zs].astype(np.float32)
    fg = t > 0
    d = p - t
    se = np.where(fg, d * d, 0).sum(axis=(0, 1))
    ae = np.where(fg, np.abs(d), 0).sum(axis=(0, 1))
    n = fg.sum(axis=(0, 1))
    rows = [dict(z=int(z), g_z=int(g), d_z=int(dz), edge=int(e), n_fg=int(n[i]),
                 se_sum=float(se[i]), ae_sum=float(ae[i]))
            for i, (z, g, dz, e) in enumerate(geo)]
    tot_n, tot_se = int(n.sum()), float(se.sum())
    if tot_n:
        psnr = 10.0 * np.log10(1.0 / (tot_se / tot_n + 1e-12))
    else:                               # protocol falls back to all voxels
        psnr = 10.0 * np.log10(1.0 / (float((d * d).mean()) + 1e-12))
    return rows, psnr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-subjects", type=int, default=None)
    a = ap.parse_args()
    for sub in ("per_slice", "cells", "logs"):
        os.makedirs(os.path.join(RD, sub), exist_ok=True)

    import sra_common as SC
    import sra_datasets as SD
    from comparisons import protocol as P
    from IR3C_LPIPS import brats_methods as BM

    ds = SD.load_dataset("BraTS")
    D = ds.D
    grid, fam_seeds = P.eval_grid([2, 4, 8], None, D)
    rej_conds = [c for c in SC.conditions() if c[2] > 0]

    stored = {}
    for _, key in GRID_METHODS + GRID_U0_ONLY:
        t = pd.read_csv(BM.STORED[key], low_memory=False)
        t = t[t.region == "missing"]
        rk = "nominal_R" if "nominal_R" in t.columns else "R"
        for s, R, f, v in zip(t.subject, t[rk], t.mask_family, t.psnr_masked):
            stored[(key, s, int(R), f)] = float(v)

    grid_fn = {"linear": lambda g, r, R: P.interpolate_baseline(g, r, "linear", D),
               "cubic": lambda g, r, R: P.interpolate_baseline(g, r, "cubic", D),
               "bicubic": lambda g, r, R: P.interpolate_baseline(g, r, "bicubic", D),
               "ArSSR": ds.native["ArSSR"], "DCSRNmix": ds.native["DCSRNmix"],
               "IR3C": ds.native["IR3C"],
               "SAINT": lambda g, r, R: ds.uniform["SAINT"](g, list(r), R, D),
               "I3Net": lambda g, r, R: ds.uniform["I3Net"](g, list(r), R, D)}

    def rej_recon(m, gt, base, keep, R):
        if m == "cubic":
            x = np.array(P.interpolate_baseline(gt, keep, "cubic", D), np.float32)
            x[:, :, keep] = gt[:, :, keep]
            return np.clip(x, 0, 1)
        return ds.recon(m, gt, base, keep, R)[0]

    json.dump(dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), D=D,
                   family_seeds={k: int(v) for k, v in fam_seeds.items()},
                   grid=[f"R{R}_{f}" for R, f, _ in grid],
                   reject_conditions=[SC.cond_key(*c) for c in rej_conds],
                   grid_methods=[m for m, _ in GRID_METHODS], grid_u0_only=[m for m, _ in GRID_U0_ONLY],
                   reject_methods=REJ_METHODS, tol_db=TOL, provenance=ds.provenance),
              open(os.path.join(RD, "manifest.json"), "w"), indent=1, default=str)

    items = ds.items[:a.limit_subjects] if a.limit_subjects else ds.items
    t0, n_done = time.time(), 0
    for i, (f, s) in enumerate(items):
        out = os.path.join(RD, "per_slice", f"{s}.csv.gz")
        if os.path.exists(out):
            continue
        ts = time.time()
        gt, _ = ds.load(i)
        rows, cells = [], []

        def add(kind, cond, R, m, x, keep, ref):
            sr, psnr = slice_rows(x, gt, keep, D)
            for r in sr:
                r.update(subject=s, kind=kind, cond=cond, R=R, method=m)
            rows.extend(sr)
            d = abs(psnr - ref) if np.isfinite(ref) else np.nan
            cells.append(dict(subject=s, kind=kind, cond=cond, R=R, method=m, psnr=psnr,
                              stored_psnr=ref, d_psnr=d, gate_ok=bool(not d > TOL)))
            if i == 0 and d > TOL:
                raise SystemExit(f"[P6] GATE FAILED {s} {cond} {m}: {psnr:.6f} vs {ref:.6f}")

        for R, fam, ret in grid:
            todo = GRID_METHODS + (GRID_U0_ONLY if fam == "U0" else [])
            for m, key in todo:
                x = grid_fn[m](gt, ret, R)
                add("grid", f"R{R}_{fam}", R, m, np.asarray(x, np.float32), ret,
                    stored.get((key, s, R, fam), np.nan))
                del x
        rs = pd.read_csv(os.path.join(REJ_STORED, f"{s}.csv"))
        rs = {(c, m): v for c, m, v in zip(rs.cond, rs.method, rs.psnr)}
        for (R, pat, p) in rej_conds:
            ck = SC.cond_key(R, pat, p)
            base = ds.base(R)
            keep, _ = SC.reject_mask(base, s, R, pat, p)
            for m in REJ_METHODS:
                x = rej_recon(m, gt, base, keep, R)
                add("reject", ck, R, m, x, keep, rs.get((ck, m), np.nan))
                del x
        pd.DataFrame(cells).to_csv(os.path.join(RD, "cells", f"{s}.csv"), index=False)
        pd.DataFrame(rows).to_csv(out + ".tmp", index=False, compression="gzip")
        os.replace(out + ".tmp", out)
        n_done += 1
        left = sum(not os.path.exists(os.path.join(RD, "per_slice", f"{ss}.csv.gz"))
                   for _, ss in items)
        c = pd.DataFrame(cells)
        print(f"[P6] {i + 1}/{len(items)} {s} {time.time() - ts:.0f}s  "
              f"ETA {(time.time() - t0) / n_done * left / 3600:.1f} h  "
              f"gate fails {int((~c.gate_ok).sum())}/{int(c.stored_psnr.notna().sum())}  "
              f"max|d| {np.nanmax(c.d_psnr):.2e}", flush=True)

    parts = [os.path.join(RD, "cells", f"{s}.csv") for _, s in items]
    if all(os.path.exists(p) for p in parts):
        c = pd.concat([pd.read_csv(p) for p in parts])
        c.to_csv(os.path.join(RD, "cells_all.csv"), index=False)
        print(f"[P6] done; gate fails {int((~c.gate_ok).sum())} of "
              f"{int(c.stored_psnr.notna().sum())} gated cells", flush=True)


if __name__ == "__main__":
    main()
