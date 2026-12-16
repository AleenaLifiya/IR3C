"""P10b (inference only): add DCSRN at R=8 (mask R8_U3) to the P10 irregular figure on OAIZIB/IXI.

P10 skipped DCSRN at x8 on OAIZIB and IXI because the slice-rejection loader it reuses only
built the x2/x4 DCSRNmix models. The x8 mixed-mask checkpoints exist in
IR3C_experiments_V2/stage2_finetune/<DS>/ and are the ones scored in the paper's tables, so
this script loads them (sra_datasets.DCSRN_RS) and writes the missing reconstructions next to
the existing P10 outputs. Existing P10 files are not touched.

Gate: the PSNR of every reconstructed cell must equal the archived V2 per-volume value of the
same checkpoint (the paper's family table source) to 1e-3 dB, or the script aborts.
"""
import os
import sys

import numpy as np
import pandas as pd

PROJECT = "/path/to/IR3C"
sys.path.insert(0, os.path.join(PROJECT, "IR3C_SliceReject_all"))
import sra_datasets as SD                                     # noqa: E402

SD.DCSRN_RS = (2, 4, 8)
OUT = os.path.join(PROJECT, "runs", "IR3C_MedIA_P10_qual_irregular")
COND, R, FAM = "R8_U3", 8, "U3"
N_SHOW = int(os.environ.get("P10_NSHOW", 5))
V2_NAME = {"OAIZIB": "DCSRNmix_x8", "IXI": "DCSRNmix_x8_besttrained"}   # = common.py specs


def main():
    gate = []
    for DSN in ("OAIZIB", "IXI"):
        ds = SD.load_dataset(DSN)
        v2 = pd.read_csv(os.path.join(PROJECT, "IR3C_experiments_V2", "stage2_finetune", DSN,
                                      "metrics", "results_combined_v2.csv"), low_memory=False)
        v2 = v2[(v2.region == "missing") & (v2.method == V2_NAME[DSN]) & (v2.R == R) &
                (v2.mask_family == FAM)]
        st = dict(zip(v2.subject.astype(str), v2.psnr_masked.astype(float)))
        keep = [int(v) for v in ds.masks[COND]]
        d = os.path.join(OUT, DSN, COND, "DCSRNmix")
        os.makedirs(d, exist_ok=True)
        for i in range(N_SHOW):
            gt, _ = ds.load(i)
            subj = ds.items[i][1]
            x, _ = ds.recon("DCSRNmix", gt, keep, keep, R)
            psnr = float(ds.evaluate(x, gt, keep)["psnr_masked"])
            ref = st.get(str(subj), np.nan)
            gate.append(dict(ds=DSN, subject=subj, cond=COND, method="DCSRNmix", psnr=psnr,
                             stored=ref, diff=psnr - ref))
            print(f"[{DSN}] {subj} {COND} DCSRNmix: {psnr:.4f} dB (stored {ref:.4f})", flush=True)
            assert abs(psnr - ref) < 1e-3, f"gate failed {DSN} {subj}"
            np.save(os.path.join(d, f"{subj}.npy"), x.astype(np.float16))
        del ds
    pd.DataFrame(gate).to_csv(os.path.join(OUT, "gate_p10b_dcsrn_x8.csv"), index=False)
    open(os.path.join(OUT, "STATUS_p10b.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
