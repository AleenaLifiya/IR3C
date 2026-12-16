"""P11c (inference only): brain-masked I3Net FLAIR and its segmentation for the showcase
subject of the downstream qualitative figure (fig11_seg), so that I3Net gets the same
brain-masked column as SAINT (P11b).

Subject, factor, masking and reference: as P11b (the brain-masked complete-input prediction
is read from runs/IR3C_MedIA_P11b_seg_showcase/, not recomputed).

Gate: WT/TC/ET Dice of the saved prediction against the brain-masked reference equals the
P11 per-volume I3Net row (<= 1e-6).

Output: runs/IR3C_MedIA_P11b_seg_showcase/ (adds *_I3Net_R*_brainmask-* and showcase_i3net.json)
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p11b_seg_showcase as B                                     # noqa: E402
import nibabel as nib                                             # noqa: E402
import numpy as np                                                # noqa: E402

I3NET_RUN = "brats_ir3c_downstream_20260907_122522"


def main():
    info = json.load(open(B.P9_SHOW))
    S, R = info["subject"], int(info["R"])
    seg, _ = B.C.build_segmenter()
    f = B.C.modality_paths(S)
    raw_img = nib.load(f["t2f"])
    brain = B.brain_mask(f)
    sp = tuple(float(z) for z in raw_img.header.get_zooms()[:3])
    ref_lab = np.asarray(nib.load(os.path.join(
        B.OUT, f"{S}_complete_brainmask-pred-seg.nii.gz")).dataobj)
    ref = B.SP.labelmap_to_masks(ref_lab) if hasattr(B.SP, "labelmap_to_masks") else None
    if ref is None:   # labelmap helper absent: re-segment the masked complete FLAIR
        ref, _, _, _ = B.C.segment(seg, S, os.path.join(B.OUT, f"{S}_complete_brainmask-t2f.nii.gz"))
    i3 = B.masked_save_segment(seg, S, os.path.join(B.RUNS, I3NET_RUN, "recon_nifti", S,
                                                    f"{S}_R{R}_U0_I3Net-t2f.nii.gz"),
                               brain, f"I3Net_R{R}", raw_img)
    met = B.SM.region_metrics(i3, ref, sp)
    p11 = pd.read_csv(B.P11_CSV)
    want = p11[(p11.subject_id == S) & (p11.method == "I3Net") & (p11.R == R)].iloc[0]
    dd = max(abs(met[f"{r}_dice"] - want[f"{r}_dice"]) for r in B.C.REGIONS)
    out = dict(subject=S, R=R, **{f"{r}_dice": float(met[f"{r}_dice"]) for r in B.C.REGIONS},
               max_abs_dice_diff_vs_p11=dd)
    json.dump(out, open(os.path.join(B.OUT, "showcase_i3net.json"), "w"), indent=1)
    print(out, flush=True)
    assert dd <= 1e-6, "gate failed: showcase does not reproduce P11"


if __name__ == "__main__":
    main()
