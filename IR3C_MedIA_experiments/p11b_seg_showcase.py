"""P11b (inference only): brain-masked SAINT FLAIR and its segmentation for the showcase
subject of the downstream qualitative figure (fig11_seg), replacing the P9 air-zeroed column.

Subject and factor: those of runs/IR3C_MedIA_P9_bgmask_downstream/showcase/showcase.json
(the test subject whose SAINT WT Dice at R=4 is closest to the cohort median). Masking as
P11: the brain mask of the three fully acquired contrasts (T1c | T1n | T2w), applied to the
SAINT reconstruction and to the complete FLAIR (the P11 reference).

Gate: WT/TC/ET Dice of the saved prediction against the brain-masked reference equals the
P11 per-volume row (<= 1e-6).

Output: runs/IR3C_MedIA_P11b_seg_showcase/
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
from brats_ssa_downstream import segmentation_metrics as SM      # noqa: E402
from brats_ssa_downstream import segmentation_postprocessing as SP  # noqa: E402

RUNS = os.path.join(PROJECT, "runs")
OUT = os.path.join(RUNS, "IR3C_MedIA_P11b_seg_showcase")
P9_SHOW = os.path.join(RUNS, "IR3C_MedIA_P9_bgmask_downstream", "showcase", "showcase.json")
P11_CSV = os.path.join(RUNS, "IR3C_MedIA_P11_brainmask_downstream", "per_volume.csv")
SAINT_RUN = "IR3C_LPIPS/downstream"


def brain_mask(f):
    m = np.zeros(nib.load(f["t1c"]).shape, bool)
    for k in ("t1c", "t1n", "t2w"):
        m |= np.asarray(nib.load(f[k]).dataobj) > 0
    return m


def masked_save_segment(seg, S, src, brain, tag, raw_img):
    img = nib.load(src)
    vol = np.asarray(img.dataobj, dtype=np.float32)
    vol[~brain] = 0.0
    p = os.path.join(OUT, f"{S}_{tag}_brainmask-t2f.nii.gz")
    nib.save(nib.Nifti1Image(vol, img.affine, img.header), p)
    final, _, _, _ = C.segment(seg, S, p)
    lab = SP.masks_to_labelmap(final)
    nib.save(nib.Nifti1Image(lab.astype(np.uint8), raw_img.affine),
             os.path.join(OUT, f"{S}_{tag}_brainmask-pred-seg.nii.gz"))
    return final


def main():
    os.makedirs(OUT, exist_ok=True)
    info = json.load(open(P9_SHOW))
    S, R = info["subject"], int(info["R"])
    seg, _ = C.build_segmenter()
    f = C.modality_paths(S)
    raw_img = nib.load(f["t2f"])
    brain = brain_mask(f)
    sp = tuple(float(z) for z in raw_img.header.get_zooms()[:3])
    ref = masked_save_segment(seg, S, f["t2f"], brain, "complete", raw_img)
    sai = masked_save_segment(seg, S, os.path.join(RUNS, SAINT_RUN, "recon_nifti", S,
                                                   f"{S}_R{R}_U0_SAINT-t2f.nii.gz"),
                              brain, f"SAINT_R{R}", raw_img)
    met = SM.region_metrics(sai, ref, sp)
    p11 = pd.read_csv(P11_CSV)
    want = p11[(p11.subject_id == S) & (p11.method == "SAINT") & (p11.R == R)].iloc[0]
    dd = max(abs(met[f"{r}_dice"] - want[f"{r}_dice"]) for r in C.REGIONS)
    out = dict(subject=S, R=R, **{f"{r}_dice": float(met[f"{r}_dice"]) for r in C.REGIONS},
               max_abs_dice_diff_vs_p11=dd)
    json.dump(out, open(os.path.join(OUT, "showcase.json"), "w"), indent=1)
    print(out, flush=True)
    assert dd <= 1e-6, "gate failed: showcase does not reproduce P11"
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
