"""P11 (inference only): downstream segmentation with a standard brain-mask step for every input.

BraTS volumes are skull-stripped, and the segmenter z-scores each channel over its nonzero
voxels, so a FLAIR channel must be zero outside the brain. P9 showed that the archived
reconstructions break this for several methods (I3Net, SAINT, DCSRN): the restoration maps
any output > 0 in air (I3Net: ~1e-4 on the [0,1] scale) to the brain's lower intensity
bound. A downstream pipeline would apply the brain mask before segmentation; this script
does that for EVERY method, the complete-input reference and the round-trip floor alike.

The brain mask comes from the three fully acquired contrasts (nonzero in T1c, T1n or T2w),
so no information from the missing FLAIR slices is used. On the 88 test subjects it differs
from the FLAIR's own nonzero set by at most 1,110 voxels (<0.07%).

Gate: the unmasked complete-input prediction of the first subject must reproduce the
archived reference labels exactly (the segmenter is deterministic).

Output: runs/IR3C_MedIA_P11_brainmask_downstream/per_volume.csv (+ gate.json, STATUS.txt)
"""
import json
import os
import sys
import time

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
OUT = os.path.join(RUNS, "IR3C_MedIA_P11_brainmask_downstream")
BASE = "brats_ir3c_downstream_20260907_122522"
SRC = {  # method -> (archived run dir, method name in that run)
    "linear": (BASE, "linear"),
    "bicubic": (BASE, "bicubic"),
    "DCSRN_mixed": ("IR3C_LPIPS/downstream", "DCSRN_mixed"),
    "SAINT": ("IR3C_LPIPS/downstream", "SAINT"),
    "ArSSR": (BASE, "ArSSR"),
    "I3Net": (BASE, "I3Net"),
    "IR3_matched": ("IR3C_MedIA_P2_matched_downstream", "IR3_matched"),
    "IR3": (BASE, "IR3"),
}
STRIDES = (2, 4, 8)


def recon_path(rd, S, m, R):
    return os.path.join(RUNS, rd, "recon_nifti", S, f"{S}_R{R}_U0_{m}-t2f.nii.gz")


def brain_mask(f):
    m = np.zeros(nib.load(f["t1c"]).shape, bool)
    for k in ("t1c", "t1n", "t2w"):
        m |= np.asarray(nib.load(f[k]).dataobj) > 0
    return m


def masked_segment(seg, S, path, brain, tag):
    img = nib.load(path)
    vol = np.asarray(img.dataobj, dtype=np.float32)
    air = float((vol[~brain] > 0).mean())
    vol[~brain] = 0.0
    tmp = os.path.join(OUT, "tmp", f"{S}_{tag}.nii.gz")
    nib.save(nib.Nifti1Image(vol, img.affine, img.header), tmp)
    fin, _, _, _ = C.segment(seg, S, tmp)
    os.remove(tmp)
    return fin, air


def main():
    os.makedirs(os.path.join(OUT, "tmp"), exist_ok=True)
    seg, _ = C.build_segmenter()
    subjects, _ = C.load_test_subjects()
    assert len(subjects) == 88
    out_csv = os.path.join(OUT, "per_volume.csv")
    rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
    done = {r["subject_id"] for r in rows}

    gate_p = os.path.join(OUT, "gate.json")
    if not os.path.exists(gate_p):
        S = subjects[0]
        f = C.modality_paths(S)
        fin, _, _, _ = C.segment(seg, S, f["t2f"])
        arch = os.path.join(RUNS, "IR3C_MedIA_P2_matched_downstream", "pred_seg", S,
                            f"{S}_original_complete_R0-pred-seg.nii.gz")
        a = SP.labelmap_to_masks(np.asarray(nib.load(arch).dataobj, dtype=np.uint8))
        n = int(sum((np.asarray(fin[r]) != np.asarray(a[r])).sum() for r in C.REGIONS))
        json.dump(dict(subject=S, differing_voxels=n), open(gate_p, "w"))
        print(f"[gate] reference labels differ in {n} voxels", flush=True)
        assert n == 0, "gate failed: unmasked reference does not reproduce the archive"

    t0 = time.time()
    for si, S in enumerate(subjects):
        if S in done:
            continue
        f = C.modality_paths(S)
        brain = brain_mask(f)
        sp = tuple(float(z) for z in nib.load(f["t2f"]).header.get_zooms()[:3])
        ref, _ = masked_segment(seg, S, f["t2f"], brain, "ref")
        new = []
        rt, air = masked_segment(seg, S, os.path.join(RUNS, BASE, "recon_nifti", S,
                                                      f"{S}_gt_roundtrip-t2f.nii.gz"),
                                 brain, "rt")
        met = SM.region_metrics(rt, ref, sp)
        new.append(dict(subject_id=S, method="gt_roundtrip", R=0, air_nonzero_frac=air,
                        **{f"{r}_dice": met[f"{r}_dice"] for r in C.REGIONS}))
        for m, (rd, mm) in SRC.items():
            for R in STRIDES:
                pr, air = masked_segment(seg, S, recon_path(rd, S, mm, R), brain, f"{m}_R{R}")
                met = SM.region_metrics(pr, ref, sp)
                new.append(dict(subject_id=S, method=m, R=R, air_nonzero_frac=air,
                                **{f"{r}_dice": met[f"{r}_dice"] for r in C.REGIONS}))
        rows += new
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[run] {si+1}/88 {S} elapsed {(time.time() - t0)/60:.1f} min", flush=True)
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
