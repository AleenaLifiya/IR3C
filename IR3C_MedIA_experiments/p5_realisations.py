"""
IR3C_MedIA_experiments/p5_realisations.py
=========================================
P5 of IR3C_paper_TODO.md: sensitivity to the mask realisation (Table 12 of the MedIA
manuscript). BraTS-GLI test split (n=88), R=4, families U1-U6.

Every subject gets K=5 independent masks per family from the protocol's own generator
(`protocol.build_mask`, a pure function of (D, R, family, seed)). Seeds are

    seed = SEED_BASE + 1000 * subject_index + 100 * family_index + k,   k = 0..4

so they are >= 2,000,000 and therefore disjoint from the training seeds (drawn in
[0, 1,000,000) by `ir2_components.sample_mask_weighted`) and from the frozen test seeds.
U4 picks its burst severity from the seed parity, so k alternates mild/strong.
All masks are generated and frozen (masks.npz + SHA-256 in manifest.json) before any
method runs; a restart re-checks the hash.

Methods: linear, bicubic, ArSSR (slow-decay, = Table 3), DCSRN (mixed-mask), IR3C
(matched), through the same call paths as P6. Per cell the PSNR over the foreground of the
missing slices is stored, plus per-slice sums (P6 format) for free.

Gate: on the first GATE_SUBJ subjects the frozen shared R=4 test mask is also run and
must reproduce the stored per-volume PSNR (|d| <= TOL dB); any failure aborts.

  python IR3C_MedIA_experiments/p5_realisations.py [--limit-subjects N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT = "/path/to/IR3C"
SRA = os.path.join(PROJECT, "IR3C_SliceReject_all")
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (PROJECT, SRA, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from p6_gap_error import slice_rows  # noqa: E402

RD = os.path.join(PROJECT, "runs", "IR3C_MedIA_P5_realisations")
R = 4
K = 5
FAMILIES = ["U1", "U2", "U3", "U4", "U5", "U6"]
SEED_BASE = 2_000_000
GATE_SUBJ = 3
TOL = 1e-3

METHODS = [("linear", "linear"), ("bicubic", "bicubic"), ("ArSSR", "ArSSR_slowlr"),
           ("DCSRNmix", "DCSRN_mixed"), ("IR3C", "IR3_matched")]


def mask_seed(i, fam, k):
    return SEED_BASE + 1000 * i + 100 * (FAMILIES.index(fam) + 1) + k


def freeze_masks(items, D, P):
    path = os.path.join(RD, "masks.npz")
    keys, arrs = [], []
    for i, (_, s) in enumerate(items):
        for fam in FAMILIES:
            for k in range(K):
                keys.append(f"{s}|{fam}|{k}")
                arrs.append(np.asarray(P.build_mask(D, R, fam, {fam: mask_seed(i, fam, k)}), np.int16))
    if os.path.exists(path):
        old = np.load(path)
        assert list(old.files) == keys and all(np.array_equal(old[q], a) for q, a in zip(keys, arrs)), \
            "frozen masks.npz differs from the generator"
    else:
        np.savez(path, **dict(zip(keys, arrs)))
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return {q: [int(v) for v in a] for q, a in zip(keys, arrs)}, sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-subjects", type=int, default=None)
    a = ap.parse_args()
    for sub in ("per_slice", "cells", "logs"):
        os.makedirs(os.path.join(RD, sub), exist_ok=True)

    import sra_datasets as SD
    from comparisons import protocol as P
    from IR3C_LPIPS import brats_methods as BM

    ds = SD.load_dataset("BraTS")
    D = ds.D
    masks, sha = freeze_masks(ds.items, D, P)
    for fam in FAMILIES:
        assert all(len(masks[f"{ds.items[0][1]}|{fam}|{k}"]) == len(P.build_mask(D, R, "U0"))
                   for k in range(K)), f"retained count mismatch {fam}"
    grid, fam_seeds = P.eval_grid([R], FAMILIES, D)

    stored = {}
    for _, key in METHODS:
        t = pd.read_csv(BM.STORED[key], low_memory=False)
        t = t[t.region == "missing"]
        rk = "nominal_R" if "nominal_R" in t.columns else "R"
        for s, RR, f, v in zip(t.subject, t[rk], t.mask_family, t.psnr_masked):
            stored[(key, s, int(RR), f)] = float(v)

    fn = {"linear": lambda g, r: P.interpolate_baseline(g, r, "linear", D),
          "bicubic": lambda g, r: P.interpolate_baseline(g, r, "bicubic", D),
          "ArSSR": lambda g, r: ds.native["ArSSR"](g, r, R),
          "DCSRNmix": lambda g, r: ds.native["DCSRNmix"](g, r, R),
          "IR3C": lambda g, r: ds.native["IR3C"](g, r, R)}

    json.dump(dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), D=D, R=R, K=K,
                   families=FAMILIES, seed_rule="SEED_BASE + 1000*subject_index + 100*(family_index+1) + k",
                   seed_base=SEED_BASE, masks_sha256=sha, n_masks=len(masks),
                   test_family_seeds={k: int(v) for k, v in fam_seeds.items()},
                   methods=[m for m, _ in METHODS], gate_subjects=GATE_SUBJ, tol_db=TOL,
                   provenance=ds.provenance),
              open(os.path.join(RD, "manifest.json"), "w"), indent=1, default=str)
    print(f"[P5] {len(masks)} masks frozen, sha256 {sha[:16]}", flush=True)

    items = ds.items[:a.limit_subjects] if a.limit_subjects else ds.items
    t0, n_done = time.time(), 0
    for i, (_, s) in enumerate(items):
        out = os.path.join(RD, "per_slice", f"{s}.csv.gz")
        if os.path.exists(out):
            continue
        ts = time.time()
        gt, _ = ds.load(i)
        rows, cells = [], []

        def add(fam, k, m, ret, ref=np.nan):
            x = np.asarray(fn[m](gt, ret), np.float32)
            sr, psnr = slice_rows(x, gt, ret, D)
            for r in sr:
                r.update(subject=s, family=fam, k=k, method=m)
            rows.extend(sr)
            d = abs(psnr - ref) if np.isfinite(ref) else np.nan
            cells.append(dict(subject=s, family=fam, k=k, method=m, psnr=psnr,
                              stored_psnr=ref, d_psnr=d))
            if d > TOL:
                raise SystemExit(f"[P5] GATE FAILED {s} {fam} {m}: {psnr:.6f} vs {ref:.6f}")

        if i < GATE_SUBJ:
            for _, fam, ret in grid:
                for m, key in METHODS:
                    add(fam, -1, m, ret, stored.get((key, s, R, fam), np.nan))
        for fam in FAMILIES:
            for k in range(K):
                ret = masks[f"{s}|{fam}|{k}"]
                for m, _ in METHODS:
                    add(fam, k, m, ret)
        pd.DataFrame(cells).to_csv(os.path.join(RD, "cells", f"{s}.csv"), index=False)
        pd.DataFrame(rows).to_csv(out + ".tmp", index=False, compression="gzip")
        os.replace(out + ".tmp", out)
        n_done += 1
        left = sum(not os.path.exists(os.path.join(RD, "per_slice", f"{ss}.csv.gz"))
                   for _, ss in items)
        c = pd.DataFrame(cells)
        g = c[c.k == -1]
        print(f"[P5] {i + 1}/{len(items)} {s} {time.time() - ts:.0f}s  "
              f"ETA {(time.time() - t0) / n_done * left / 3600:.1f} h"
              + (f"  gate max|d| {np.nanmax(g.d_psnr):.2e} ({len(g)} cells)" if len(g) else ""),
              flush=True)

    parts = [os.path.join(RD, "cells", f"{s}.csv") for _, s in items]
    if all(os.path.exists(p) for p in parts):
        pd.concat([pd.read_csv(p) for p in parts]).to_csv(os.path.join(RD, "cells_all.csv"), index=False)
        print("[P5] done", flush=True)


if __name__ == "__main__":
    main()
