"""P9 (inference only): does background haze explain the downstream Dice collapse?

For every archived restored FLAIR reconstruction (U0, R in {2,4,8}, 88 BraTS-GLI test
subjects) we set to zero every voxel that is zero in the acquired FLAIR (the scanner's
skull-stripped background) and re-run the frozen segmenter.  Nothing is retrained and no
reconstruction is recomputed; the source run directories are read-only.

Gate: before any masked run, the UNMASKED archived reconstruction of the first subject is
re-segmented for every method and R and must reproduce the archived WT/TC/ET Dice to 1e-6.

Output: runs/IR3C_MedIA_P9_bgmask_downstream/bgmask_per_volume.csv (+ gate.json, STATUS.txt)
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
OUT = os.path.join(RUNS, "IR3C_MedIA_P9_bgmask_downstream")
SRC = {  # method -> (archived run dir, method name in that run)
    "SAINT": ("IR3C_LPIPS/downstream", "SAINT"),
    "DCSRN_mixed": ("IR3C_LPIPS/downstream", "DCSRN_mixed"),
    "I3Net": ("brats_ir3c_downstream_20260907_122522", "I3Net"),
    "IR3_matched": ("IR3C_MedIA_P2_matched_downstream", "IR3_matched"),
    "linear": ("brats_ir3c_downstream_20260907_122522", "linear"),
    "bicubic": ("brats_ir3c_downstream_20260907_122522", "bicubic"),
}
STRIDES = (2, 4, 8)


def archived(rd, S, m, R):
    d = json.load(open(os.path.join(RUNS, rd, "per_subject", f"{S}.json")))
    hits = [r for r in d["rows"] if r["method"] == m and int(r["R"]) == R]
    if hits:
        assert len(hits) == 1, (rd, S, m, R, len(hits))
        return hits[0]
    raise KeyError((rd, S, m, R))


def recon_path(rd, S, m, R):
    return os.path.join(RUNS, rd, "recon_nifti", S, f"{S}_R{R}_U0_{m}-t2f.nii.gz")


def ref_masks(S):
    p = os.path.join(RUNS, "IR3C_MedIA_P2_matched_downstream", "pred_seg", S,
                     f"{S}_original_complete_R0-pred-seg.nii.gz")
    return SP.labelmap_to_masks(np.asarray(nib.load(p).dataobj, dtype=np.uint8))


def main():
    os.makedirs(os.path.join(OUT, "tmp"), exist_ok=True)
    seg, _ = C.build_segmenter()
    subjects, _ = C.load_test_subjects()
    assert len(subjects) == 88
    out_csv = os.path.join(OUT, "bgmask_per_volume.csv")
    done = set()
    rows = []
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done = set(zip(prev.subject_id, prev.method, prev.R))

    # ---- gate: unmasked re-segmentation reproduces the archive
    gate_p = os.path.join(OUT, "gate.json")
    if not os.path.exists(gate_p):
        S = subjects[0]
        ref = ref_masks(S)
        sp = tuple(float(z) for z in nib.load(C.modality_paths(S)["t2f"]).header.get_zooms()[:3])
        gate = []
        for m, (rd, mm) in SRC.items():
            for R in STRIDES:
                fin, _, _, _ = C.segment(seg, S, recon_path(rd, S, mm, R))
                met = SM.region_metrics(fin, ref, sp)
                a = archived(rd, S, mm, R)
                d = max(abs(met[f"{r}_dice"] - a[f"{r}_dice"]) for r in C.REGIONS)
                gate.append(dict(method=m, R=R, max_abs_dice_diff=d))
                print(f"[gate] {m} R{R} |dDice|={d:.2e}", flush=True)
        ok = all(g["max_abs_dice_diff"] <= 1e-6 for g in gate)
        json.dump(dict(subject=S, passed=ok, cells=gate), open(gate_p, "w"), indent=1)
        assert ok, "gate failed: unmasked re-segmentation does not reproduce the archive"

    t0 = time.time()
    for si, S in enumerate(subjects):
        f = C.modality_paths(S)
        raw = np.asarray(nib.load(f["t2f"]).dataobj, dtype=np.float32)
        bg = raw <= 0.0
        sp = tuple(float(z) for z in nib.load(f["t2f"]).header.get_zooms()[:3])
        ref = None
        for m, (rd, mm) in SRC.items():
            for R in STRIDES:
                if (S, m, R) in done:
                    continue
                if ref is None:
                    ref = ref_masks(S)
                img = nib.load(recon_path(rd, S, mm, R))
                vol = np.asarray(img.dataobj, dtype=np.float32)
                frac = float((vol[bg] > 0).sum()) / max(int(bg.sum()), 1)
                vol[bg] = 0.0
                tmp = os.path.join(OUT, "tmp", f"{S}_{m}_R{R}.nii.gz")
                nib.save(nib.Nifti1Image(vol, img.affine, img.header), tmp)
                fin, _, _, _ = C.segment(seg, S, tmp)
                os.remove(tmp)
                met = SM.region_metrics(fin, ref, sp)
                a = archived(rd, S, mm, R)
                row = dict(subject_id=S, method=m, R=R, bg_nonzero_frac=frac)
                for r in C.REGIONS:
                    row[f"{r}_dice_orig"] = a[f"{r}_dice"]
                    row[f"{r}_dice_bgmasked"] = met[f"{r}_dice"]
                rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        el = time.time() - t0
        print(f"[run] {si+1}/88 {S} elapsed {el/60:.1f} min", flush=True)
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
