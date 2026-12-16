"""P21 (inference only): qualitative inputs for the changed comparator picks (P18/P20).

The paper's qualitative figures show archived SAINT-/I3Net-imputation reconstructions made
with the six-volume picks. This regenerates, with the new picks (p20 override):
  A. runs/IR3C_SliceReject_all/BraTS/nifti/<cond>/<m>/<S>.nii.gz for the five showcase
     volumes, conditions R4_none_p00 and R4_burst_p30, m in {SAINT_impute, I3Net_impute}
     (Fig. 7 sagittal reformats, Fig. 9 cubes);
  B. the segmentation-comparison files of BraTS-GLI-00129-000 (Fig. segcmp, P15) for SAINT
     and I3Net, uniform R=4 and 30% burst rejection at R=4; the other methods' files are
     copied from P15 unchanged.
Gates: --mode gate (old picks) reproduces the archived NIfTI of volume 1 (R4_burst_p30,
both methods; max |diff| <= 1e-6) and the P15 Dice of SAINT/I3Net (<= 1e-3); --mode new
reproduces the P20 Dice rows of the new picks (<= 1e-3).

Output: runs/IR3C_BSPC_P21_qual_newpicks/{nifti/..., segcmp/..., STATUS.txt}
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p20_retest_comparators as P20                             # noqa: E402

RUNS = P20.RUNS
OUT = os.path.join(RUNS, "IR3C_BSPC_P21_qual_newpicks")
SRA = os.path.join(RUNS, "IR3C_SliceReject_all", "BraTS", "nifti")
P15 = os.path.join(RUNS, "IR3C_BSPC_P15_seg_comparison_BraTS-GLI-00129-000")
CONDS = ["R4_none_p00", "R4_burst_p30"]
QM = ["SAINT_impute", "I3Net_impute"]
SEG_S, R = "BraTS-GLI-00129-000", 4
SEG_M = [("SAINT", "SAINT_impute"), ("I3Net", "I3Net_impute")]   # (figure tag, recon name)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--mode", choices=["gate", "new"], required=True)
    mode = a.parse_args().mode
    import nibabel as nib
    if mode == "new":
        P20.install_override()
    cx = P20.Ctx(seg=True)
    ds, RC = cx.ds, cx.RC
    os.makedirs(os.path.join(OUT, "segcmp"), exist_ok=True)
    os.makedirs(os.path.join(P20.OUT, "tmp"), exist_ok=True)

    def keep_of(S, ck):
        m = json.load(open(os.path.join(SRA, "masks", f"{S}.json")))[ck]
        return [int(z) for z in m["keep"]]

    # A. showcase NIfTIs
    items = list(enumerate(ds.items))[:1 if mode == "gate" else 5]
    for i, (_, S) in items:
        gt, meta = ds.load(i)
        for ck in (["R4_burst_p30"] if mode == "gate" else CONDS):
            keep = keep_of(S, ck)
            for m in QM:
                x, _ = ds.recon(m, gt, cx.base(R), keep, R)
                if mode == "gate":
                    arch = np.asanyarray(nib.load(os.path.join(SRA, ck, m, f"{S}.nii.gz"))
                                         .dataobj).astype(np.float32)
                    new = np.asanyarray(ds.to_nifti(x, meta).dataobj).astype(np.float32)
                    d = float(np.abs(arch - new).max())
                    print(f"[P21 gate] nifti {S} {ck} {m}: max|diff| {d:.1e}", flush=True)
                    assert d <= 1e-6, "archived NIfTI not reproduced"
                else:
                    p = os.path.join(OUT, "nifti", ck, m, f"{S}.nii.gz")
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    nib.save(ds.to_nifti(x, meta), p)
        print(f"[P21] showcase {S} done", flush=True)

    # B. segmentation comparison (P15 pipeline: brain mask, frozen segmenter)
    C = cx.C
    from p11_brainmask_downstream import brain_mask
    from brats_ssa_downstream import segmentation_metrics as SM
    from brats_ssa_downstream import segmentation_postprocessing as SP
    i = [s for _, s in ds.items].index(SEG_S)
    fpath = ds.items[i][0]
    prep = ds.P.prepare_one(fpath)
    gt = prep["vol01"]
    f = C.modality_paths(SEG_S)
    raw = nib.load(f["t2f"])
    brain = brain_mask(f)
    sp = tuple(float(z) for z in raw.header.get_zooms()[:3])
    ref = SP.labelmap_to_masks(np.asarray(nib.load(os.path.join(
        P15, f"{SEG_S}_complete_brainmask-pred-seg.nii.gz")).dataobj, dtype=np.uint8))
    info = json.load(open(os.path.join(P15, "info.json")))
    if mode == "new":
        p20 = {}
        for st in ("ds_u0", "ds_rej"):
            for tag, _ in SEG_M:
                d = pd.read_csv(os.path.join(P20.OUT, st, f"{SEG_S}__{tag}.csv"))
                for _, r in d[d.R == R].iterrows():
                    p20[(r.key, r.method)] = r
    rp = os.path.join(P20.OUT, "tmp", f"{SEG_S}_p21.nii.gz")
    for ck, tagc in (("U0", f"U0R{R}"), ("R4_burst_p30", "R4_burst_p30")):
        keep = cx.base(R) if ck == "U0" else keep_of(SEG_S, ck)
        for tag, m in SEG_M:
            x, _ = ds.recon(m, gt, cx.base(R), keep, R)
            C.restore_to_original_nifti(x, prep, f["t2f"], keep, rp, hardcopy=True,
                                        mode="exact_inverse")
            img = nib.load(rp)
            vol = np.asarray(img.dataobj, dtype=np.float32)
            vol[~brain] = 0.0
            p = os.path.join(OUT, "segcmp", f"{SEG_S}_{tagc}_{tag}_brainmask-t2f.nii.gz")
            nib.save(nib.Nifti1Image(vol, img.affine, img.header), p)
            fin, _, _, _ = C.segment(cx.seg, SEG_S, p)
            os.remove(rp)
            met = SM.region_metrics(fin, ref, sp)
            dice = {q: float(met[f"{q}_dice"]) for q in C.REGIONS}
            key = f"{tagc}_{tag}"
            if mode == "gate":
                want = info["dice"][key]
                os.remove(p)
            else:
                r = p20[(ck, tag if ck == "U0" else m)]
                want = {q: float(r[f"{q}_dice"]) for q in C.REGIONS}
                nib.save(nib.Nifti1Image(SP.masks_to_labelmap(fin).astype(np.uint8),
                                         raw.affine),
                         p.replace("-t2f.nii.gz", "-pred-seg.nii.gz"))
                info["dice"][key] = dice
            dd = max(abs(dice[q] - want[q]) for q in C.REGIONS)
            print(f"[P21 {mode}] segcmp {key}: WT {dice['WT']:.4f} max|dDice| {dd:.1e}",
                  flush=True)
            assert dd <= 1e-3, f"segcmp gate failed {key}"
    if mode == "new":
        for fn in os.listdir(P15):                  # unchanged methods, reference, info
            if fn.endswith(".nii.gz") and not any(f"_{t}_" in fn for t, _ in SEG_M):
                dst = os.path.join(OUT, "segcmp", fn)
                if not os.path.exists(dst):
                    shutil.copy2(os.path.join(P15, fn), dst)
        info["picks"] = "P18 full-validation picks (SAINT_rfn 12510, I3Net x4 8757)"
        json.dump(info, open(os.path.join(OUT, "segcmp", "info.json"), "w"), indent=1)
        open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
