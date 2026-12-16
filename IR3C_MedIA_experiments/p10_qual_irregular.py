"""P10 (inference only): reconstructions on irregular test masks for the qualitative figures.

For the five showcase subjects of each dataset (the first five test subjects, the same
subjects whose NIfTIs IR3C_SliceReject_all archived), reconstruct the frozen shared test
masks R4_U4 (clustered) and R8_U3 (random) with every method that is defined on irregular
masks.  Models come from IR3C_SliceReject_all/sra_datasets.py (matched-budget IR3C and
the same baseline checkpoints as the paper).  DCSRN on IXI/OAIZIB has no x8 model, so it
is skipped at R=8 there.

Gate: IR3C and linear PSNR on every reconstructed cell must equal the archived per-volume
value of the paper's family table to 1e-4 dB, or the script aborts.

Output: runs/IR3C_MedIA_P10_qual_irregular/<DS>/<cond>/<method>/<subject>.npy (float16),
        GT/<subject>.npy, masks.json, gate.csv, STATUS.txt
"""
import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT = "/path/to/IR3C"
sys.path.insert(0, os.path.join(PROJECT, "IR3C_SliceReject_all"))
import sra_datasets as SD                                     # noqa: E402

OUT = os.path.join(PROJECT, "runs", "IR3C_MedIA_P10_qual_irregular")
CONDS = ("R4_U4", "R8_U3")
METHODS = ("linear", "bicubic", "ArSSR", "DCSRNmix", "IR3C")
N_SHOW = int(os.environ.get("P10_NSHOW", 5))


def stored_table(ds):
    """(method, subject, R, family) -> archived PSNR for linear and IR3C."""
    st = {}
    if ds.name == "BraTS":
        for m, key in (("linear", "linear"), ("IR3C", "IR3_matched")):
            t = pd.read_csv(ds.BM.STORED[key], low_memory=False)
            t = t[t.region == "missing"]
            for s, R, f, v in zip(t.subject, t.nominal_R, t.mask_family, t.psnr_masked):
                st[(m, s, int(R), f)] = float(v)
    else:
        t = pd.read_csv(ds.MATCHED.replace("_best_checkpoint.pt", "_results_per_volume.csv"))
        t = t[t.region == "missing"]
        for m, key in (("linear", "linear"), ("IR3C", ds.IR3C_NAME)):
            z = t[t.method == key]
            for s, R, f, v in zip(z.subject, z.R, z.mask_family, z.psnr_masked):
                st[(m, s, int(R), f)] = float(v)
    return st


def main():
    gate = []
    for DSN in ("BraTS", "OAIZIB", "IXI"):
        ds = SD.load_dataset(DSN)
        if DSN == "BraTS":
            masks = ds.P.load_frozen_masks(ds.BM.RUN_MAIN)
        else:
            masks = {k: [int(v) for v in ds.masks[k]] for k in ds.masks}
        st = stored_table(ds)
        root = os.path.join(OUT, DSN)
        os.makedirs(os.path.join(root, "GT"), exist_ok=True)
        json.dump({c: masks[c] for c in CONDS}, open(os.path.join(root, "masks.json"), "w"))
        for i in range(N_SHOW):
            gt, _ = ds.load(i)
            subj = ds.items[i][1]
            np.save(os.path.join(root, "GT", f"{subj}.npy"), gt.astype(np.float16))
            for c in CONDS:
                R = int(c.split("_")[0][1:])
                fam = c.split("_")[1]
                keep = list(masks[c])
                for m in METHODS:
                    if m == "DCSRNmix" and DSN != "BraTS" and R == 8:
                        continue
                    x, _ = ds.recon(m, gt, keep, keep, R)
                    ev = ds.evaluate(x, gt, keep)
                    psnr = float(ev["psnr_masked"])
                    d = os.path.join(root, c, m)
                    os.makedirs(d, exist_ok=True)
                    np.save(os.path.join(d, f"{subj}.npy"), x.astype(np.float16))
                    ref = st.get((m, subj, R, fam), np.nan)
                    gate.append(dict(ds=DSN, subject=subj, cond=c, method=m, psnr=psnr,
                                     stored=ref, diff=psnr - ref))
                    print(f"[{DSN}] {subj} {c} {m}: {psnr:.3f} dB (stored {ref:.3f})",
                          flush=True)
                    if m in ("linear", "IR3C"):
                        assert abs(psnr - ref) < 1e-4, f"gate failed {DSN} {subj} {c} {m}"
                pd.DataFrame(gate).to_csv(os.path.join(OUT, "gate.csv"), index=False)
        del ds
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
