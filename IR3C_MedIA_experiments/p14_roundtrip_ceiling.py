"""P14 (inference only): per-R ground-truth round-trip ceiling for the P11 downstream table.

The P11 `gt_roundtrip` row (WT 0.9897) is built with hardcopy=False: every in-crop slice goes
through the forward robust window and its inverse, so it is clipped. Every reconstruction is
built with hardcopy=True: its acquired slices are copied back from the original NIfTI. The
round-trip therefore is not a ceiling for the reconstructions (R2 recons score 0.994-0.995).

This script builds the matching ceiling: the ground-truth FLAIR put through exactly the
reconstruction path -- restore_to_original_nifti(gt, ..., ret = U0 keep-list at R,
hardcopy=True, exact_inverse) -- so the missing slices hold perfectly reconstructed (only
window-clipped) content and the acquired slices are original. Then the P11 brain mask
(T1c|T1n|T2w) and the frozen segmenter, Dice vs the brain-masked complete-input prediction.

Gates (subject 1):
  * the rebuilt no-hardcopy round-trip equals the archived gt_roundtrip NIfTI voxel for voxel
  * its Dice equals the P11 gt_roundtrip Dice (<=1e-6)

Output: runs/IR3C_MedIA_P14_roundtrip_ceiling/per_volume.csv (+ gate.json, STATUS.txt)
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
from comparisons import protocol as P                            # noqa: E402

RUNS = os.path.join(PROJECT, "runs")
OUT = os.path.join(RUNS, "IR3C_MedIA_P14_roundtrip_ceiling")
BASE = "brats_ir3c_downstream_20260907_122522"
P11_CSV = os.path.join(RUNS, "IR3C_MedIA_P11_brainmask_downstream", "per_volume.csv")
STRIDES = (2, 4, 8)


def brain_mask(f):
    m = np.zeros(nib.load(f["t1c"]).shape, bool)
    for k in ("t1c", "t1n", "t2w"):
        m |= np.asarray(nib.load(f[k]).dataobj) > 0
    return m


def masked_segment(seg, S, path, brain, tag):
    img = nib.load(path)
    vol = np.asarray(img.dataobj, dtype=np.float32)
    vol[~brain] = 0.0
    tmp = os.path.join(OUT, "tmp", f"{S}_{tag}.nii.gz")
    nib.save(nib.Nifti1Image(vol, img.affine, img.header), tmp)
    fin, _, _, _ = C.segment(seg, S, tmp)
    os.remove(tmp)
    return fin


def main():
    os.makedirs(os.path.join(OUT, "tmp"), exist_ok=True)
    seg, _ = C.build_segmenter()
    subjects, _ = C.load_test_subjects()
    assert len(subjects) == 88
    masks = C.load_masks()
    p11 = pd.read_csv(P11_CSV)
    out_csv = os.path.join(OUT, "per_volume.csv")
    rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
    done = {r["subject_id"] for r in rows}

    t0 = time.time()
    for si, S in enumerate(subjects):
        if S in done:
            continue
        f = C.modality_paths(S)
        brain = brain_mask(f)
        sp = tuple(float(z) for z in nib.load(f["t2f"]).header.get_zooms()[:3])
        prep = P.prepare_one(f["t2f"])
        gt = prep["vol01"]
        ref = masked_segment(seg, S, f["t2f"], brain, "ref")

        gate_p = os.path.join(OUT, "gate.json")
        if not os.path.exists(gate_p):
            rt = os.path.join(OUT, "tmp", f"{S}_rt_nohc.nii.gz")
            C.restore_to_original_nifti(gt, prep, f["t2f"], [], rt, hardcopy=False,
                                        mode="exact_inverse")
            arch = os.path.join(RUNS, BASE, "recon_nifti", S, f"{S}_gt_roundtrip-t2f.nii.gz")
            nvox = int((np.asarray(nib.load(rt).dataobj)
                        != np.asarray(nib.load(arch).dataobj)).sum())
            met = SM.region_metrics(masked_segment(seg, S, rt, brain, "rt"), ref, sp)
            os.remove(rt)
            want = p11[(p11.subject_id == S) & (p11.method == "gt_roundtrip")].iloc[0]
            dd = max(abs(met[f"{r}_dice"] - want[f"{r}_dice"]) for r in C.REGIONS)
            json.dump(dict(subject=S, differing_voxels_vs_archive=nvox,
                           max_abs_dice_diff_vs_p11=dd), open(gate_p, "w"), indent=1)
            print(f"[gate] archive voxels differ {nvox}, Dice diff vs P11 {dd:.2e}", flush=True)
            assert nvox == 0 and dd <= 1e-6, "gate failed"

        new = []
        for R in STRIDES:
            ret = masks[f"R{R}_{C.FAMILY}"]
            rp = os.path.join(OUT, "tmp", f"{S}_ceiling_R{R}.nii.gz")
            C.restore_to_original_nifti(gt, prep, f["t2f"], ret, rp, hardcopy=True,
                                        mode="exact_inverse")
            met = SM.region_metrics(masked_segment(seg, S, rp, brain, f"c{R}"), ref, sp)
            os.remove(rp)
            new.append(dict(subject_id=S, method="gt_roundtrip_hardcopy", R=R,
                            **{f"{r}_dice": met[f"{r}_dice"] for r in C.REGIONS}))
        rows += new
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[P14] {si+1}/88 {S} {time.time() - t0:.0f}s  WT: "
              + " ".join(f"R{r['R']}={r['WT_dice']:.4f}" for r in new), flush=True)
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
