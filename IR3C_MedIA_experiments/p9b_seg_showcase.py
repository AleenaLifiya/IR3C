"""P9b (inference only): save segmentations of the background-zeroed SAINT and I3Net FLAIR for
the one showcase subject of the downstream qualitative figure (fig11_seg).

Subject rule (fixed before looking at images): the test subject whose SAINT WT Dice at R=4
is closest to the cohort median.  Same masking as P9: voxels that are zero in the acquired
FLAIR are set to zero.  Output: runs/IR3C_MedIA_P9_bgmask_downstream/showcase/
"""
import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT = "/path/to/IR3C"
sys.path.insert(0, os.path.join(PROJECT, "downstream_ir3c"))
sys.path.insert(0, PROJECT)
import ds_common as C                                            # noqa: E402
import nibabel as nib                                            # noqa: E402
from brats_ssa_downstream import segmentation_postprocessing as SP  # noqa: E402

RUNS = os.path.join(PROJECT, "runs")
OUT = os.path.join(RUNS, "IR3C_MedIA_P9_bgmask_downstream", "showcase")
R = 4
SRC = {"SAINT": "IR3C_LPIPS/downstream", "I3Net": "brats_ir3c_downstream_20260907_122522"}


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(os.path.join(RUNS, "IR3C_MedIA_P2_matched_downstream",
                                  "downstream_segmentation_per_volume.csv"))
    d = df[(df.method == "SAINT") & (df.R == R)].set_index("subject_id").WT_Dice
    S = (d - d.median()).abs().idxmin()
    seg, _ = C.build_segmenter()
    raw_img = nib.load(C.modality_paths(S)["t2f"])
    bg = np.asarray(raw_img.dataobj, dtype=np.float32) <= 0
    info = dict(subject=S, R=R, saint_wt_dice=float(d[S]), median=float(d.median()))
    for m, rd in SRC.items():
        p = os.path.join(RUNS, rd, "recon_nifti", S, f"{S}_R{R}_U0_{m}-t2f.nii.gz")
        img = nib.load(p)
        v = np.asarray(img.dataobj, dtype=np.float32)
        v[bg] = 0.0
        tmp = os.path.join(OUT, f"{S}_{m}_R{R}_bgzero-t2f.nii.gz")
        nib.save(nib.Nifti1Image(v, img.affine, img.header), tmp)
        final, _, _, _ = C.segment(seg, S, tmp)
        lab = SP.masks_to_labelmap(final)           # same conversion as the archived run
        nib.save(nib.Nifti1Image(lab.astype(np.uint8), raw_img.affine),
                 os.path.join(OUT, f"{S}_{m}_R{R}_bgzero-pred-seg.nii.gz"))
    json.dump(info, open(os.path.join(OUT, "showcase.json"), "w"), indent=1)
    print(info)


if __name__ == "__main__":
    main()
