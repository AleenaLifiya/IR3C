"""P24 (inference only): SAINT-/I3Net-imputation reconstructions for the irregular-mask
qualitative figures (Figs. 10a/10b), which so far showed no SAINT column.

Same five showcase volumes per dataset, same frozen masks (R4_U4, R8_U3) and same output layout
as P10 (runs/IR3C_MedIA_P10_qual_irregular/<DS>/<cond>/<method>/<subject>.npy), so
make_qualitative.py reads them like every other method. BraTS-GLI uses the picks re-selected
on the 122 validation scans (P18, routed by p20.install_override); OAIZIB/IXI picks did not
change. The base grid of the imputation is the dataset's U0 grid at R, exactly as P12/P20.

Gate: every reconstructed cell's PSNR must equal the stored per-volume value of the paper's
family table (BraTS: P20 grid with the new picks, I3Net x8 from P12; OAIZIB/IXI: P12) to
1e-3 dB, or the script aborts. Results appended to gate_p24.csv; STATUS_p24.txt = DONE.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT = "/path/to/IR3C"
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(PROJECT, "IR3C_SliceReject_all"), PROJECT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import sra_datasets as SD                                     # noqa: E402

RUNS = os.path.join(PROJECT, "runs")
OUT = os.path.join(RUNS, "IR3C_MedIA_P10_qual_irregular")
P12 = os.path.join(RUNS, "IR3C_MedIA_P12_uniform_workaround")
P20 = os.path.join(RUNS, "IR3C_BSPC_P20_retest", "grid")
CONDS = ("R4_U4", "R8_U3")
METHODS = ("SAINT_impute", "I3Net_impute")
TOL = 1e-3


def stored(DSN):
    d = os.path.join(P12, DSN, "families")
    w = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "*.csv"))))
    st = {(m, s, int(R), f): float(v) for m, s, R, f, v in
          zip(w.method, w.subject, w.R, w.mask_family, w.psnr_masked)}
    if DSN == "BraTS":
        n = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(os.path.join(P20, "*.csv"))))
        st.update({(m, s, int(R), f): float(v) for m, s, R, f, v in
                   zip(n.method, n.subject, n.R, n.key, n.psnr_masked)})
    return st


def main():
    gate = []
    for DSN in ("BraTS", "OAIZIB", "IXI"):
        if DSN == "BraTS":
            import p20_retest_comparators as PP
            hits = PP.install_override()
            print(f"[P24] BraTS overrides installed: {sorted(hits) or 'lazy'}", flush=True)
        ds = SD.load_dataset(DSN)
        masks = json.load(open(os.path.join(OUT, DSN, "masks.json")))
        if DSN == "BraTS":
            base = {R: [int(z) for z in ds.P.build_mask(ds.D, R, "U0")] for R in (4, 8)}
        else:
            base = {R: [int(v) for v in ds.masks[f"R{R}_U0"]] for R in (4, 8)}
        st = stored(DSN)
        subs = sorted(f[:-4] for f in os.listdir(os.path.join(OUT, DSN, "GT")))
        idx = {s: i for i, (_, s) in enumerate(ds.items)}
        for subj in subs:
            gt, _ = ds.load(idx[subj])
            ref_gt = np.load(os.path.join(OUT, DSN, "GT", f"{subj}.npy")).astype(np.float32)
            assert np.abs(gt.astype(np.float16).astype(np.float32) - ref_gt).max() == 0
            for c in CONDS:
                R, fam = int(c.split("_")[0][1:]), c.split("_")[1]
                keep = [int(z) for z in masks[c]]
                for m in METHODS:
                    x, _ = ds.recon(m, gt, base[R], keep, R)
                    psnr = float(ds.evaluate(x, gt, keep)["psnr_masked"])
                    ref = st.get((m, subj, R, fam), np.nan)
                    d = abs(psnr - ref)
                    gate.append(dict(ds=DSN, subject=subj, cond=c, method=m, psnr=psnr,
                                     stored=ref, diff=d))
                    print(f"[P24] {DSN} {subj} {c} {m}: {psnr:.3f} dB (stored {ref:.3f})",
                          flush=True)
                    if not d <= TOL:
                        pd.DataFrame(gate).to_csv(os.path.join(OUT, "gate_p24.csv"), index=False)
                        raise SystemExit(f"[P24] GATE FAILED {DSN} {subj} {c} {m}")
                    o = os.path.join(OUT, DSN, c, m)
                    os.makedirs(o, exist_ok=True)
                    np.save(os.path.join(o, f"{subj}.npy"), x.astype(np.float16))
            pd.DataFrame(gate).to_csv(os.path.join(OUT, "gate_p24.csv"), index=False)
        del ds
    open(os.path.join(OUT, "STATUS_p24.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
