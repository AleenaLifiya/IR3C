"""P25 (inference only): per-slice SAINT-imputation errors on the U1-U6 test masks for the
gap-geometry figure (fig8_gap panels a/b), which so far showed SAINT only under rejection.

BraTS-GLI test split (88 volumes), R in {2,4,8}, frozen U1-U6 masks, the P18 full-validation
SAINT pick (p20.install_override), imputation onto the U0 grid exactly as P20 stage "grid".
Per missing slice it stores the P6 row (p6_gap_error.slice_rows) with kind="grid",
method="SAINT_impute"; SAINT on U0 is already in P20/gap.

Gate: the PSNR re-assembled from the per-slice sums must equal the P20 grid per-volume PSNR of
the same cell to 1e-3 dB (first volume aborts on failure; later failures abort too).
Output: runs/IR3C_BSPC_P25_gap_saint_families/<subject>.csv.gz, DONE
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p20_retest_comparators as P20                             # noqa: E402
import p6_gap_error as P6                                        # noqa: E402

OUT = os.path.join(P20.RUNS, "IR3C_BSPC_P25_gap_saint_families")
TOL = 1e-3


def main():
    os.makedirs(OUT, exist_ok=True)
    hits = P20.install_override()
    cx = P20.Ctx()
    D = cx.D
    g = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(os.path.join(P20.OUT, "grid",
                                                                         "*__SAINT.csv"))))
    st = {(s, int(R), k): v for s, m, R, k, v in
          zip(g.subject, g.method, g.R, g.key, g.psnr_masked) if m == "SAINT_impute"}
    t0, n = time.time(), 0
    for i, (_, S) in enumerate(cx.ds.items):
        o = os.path.join(OUT, f"{S}.csv.gz")
        if os.path.exists(o):
            continue
        ts = time.time()
        gt, _ = cx.ds.load(i)
        rows, worst = [], 0.0
        for R in (2, 4, 8):
            for fam in P20.FAMS:
                keep = [int(v) for v in cx.fm[f"R{R}_{fam}"]]
                x = P20.recon(cx, "SAINT_impute", gt, keep, R)
                sr, psnr = P6.slice_rows(np.asarray(x, np.float32), gt, keep, D)
                for r in sr:
                    r.update(subject=S, kind="grid", cond=f"R{R}_{fam}", R=R,
                             method="SAINT_impute")
                rows.extend(sr)
                d = abs(psnr - st[(S, R, fam)])
                worst = max(worst, d)
                if d > TOL:
                    raise SystemExit(f"[P25] GATE FAILED {S} R{R} {fam}: {psnr:.5f} vs "
                                     f"{st[(S, R, fam)]:.5f}")
        pd.DataFrame(rows).to_csv(o + ".tmp", index=False, compression="gzip")
        os.replace(o + ".tmp", o)
        n += 1
        left = len(cx.ds.items) - len(glob.glob(os.path.join(OUT, "*.csv.gz")))
        print(f"[P25] {i + 1}/{len(cx.ds.items)} {S} {time.time() - ts:.0f}s max|d| {worst:.1e} "
              f"ETA {(time.time() - t0) / n * left / 3600:.1f} h overrides {sorted(hits)}",
              flush=True)
    open(os.path.join(OUT, "DONE"), "w").write("SAINT_impute U1-U6 x R2/4/8, P18 pick\n")


if __name__ == "__main__":
    main()
