"""P15 (inference only): brain-masked segmentations of one BraTS-GLI subject for every method,
for the downstream comparison figure (Fig. 8 of the BSPC manuscript, fig_segcmp).

Subject rule: by default the test subject whose WT Dice margin of IR3C over the best other
method under 30% burst rejection at R=4 is the median over the 88 subjects (P13 per-volume
CSV; SAINT/I3Net through imputation, workaround A). `python p15_seg_comparison.py <subject>`
runs an explicitly chosen subject instead (output dir suffixed with the subject); the paper
figure uses BraTS-GLI-00129-000, chosen to illustrate the rejection advantage.

Conditions: uniform R=4 (U0; archived reconstructions, as P11) and R4_burst_p30
(reconstructions recomputed with the rejection experiment's loaders, as P13).
Pipeline: identical to P11/P13 (brain mask from T1c|T1n|T2w, frozen segmenter, Dice against
the brain-masked complete-input prediction).

Gates: every Dice reproduces the P11 (uniform) or P13 (rejection) per-volume row (<= 1e-3);
every rejection reconstruction reproduces the archived PSNR (<= 1e-3 dB).

Output: runs/IR3C_BSPC_P15_seg_comparison/
  {S}_{cond}_{method}_brainmask-t2f.nii.gz / -pred-seg.nii.gz, {S}_complete_brainmask-*,
  info.json, STATUS.txt
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p13_rejection_downstream as P13                           # noqa: E402
from p11_brainmask_downstream import brain_mask                  # noqa: E402

C, RC, SD, SM, SP, nib = P13.C, P13.RC, P13.SD, P13.SM, P13.SP, P13.nib
RUNS = P13.RUNS
OUT = os.path.join(RUNS, "IR3C_BSPC_P15_seg_comparison")
R, PAT, PR = 4, "burst", 0.3
# figure methods: P11 name (uniform source) and P13 name (rejection)
METHODS = [("linear", "linear", "linear"), ("bicubic", "bicubic", "bicubic"),
           ("DCSRN", "DCSRN_mixed", "DCSRNmix"), ("SAINT", "SAINT", "SAINT_impute"),
           ("ArSSR", "ArSSR", "ArSSR"), ("I3Net", "I3Net", "I3Net_impute"),
           ("IR3C", "IR3_matched", "IR3C")]
U0_SRC = {"linear": "brats_ir3c_downstream_20260907_122522",
          "bicubic": "brats_ir3c_downstream_20260907_122522",
          "ArSSR": "brats_ir3c_downstream_20260907_122522",
          "I3Net": "brats_ir3c_downstream_20260907_122522",
          "DCSRN_mixed": "IR3C_LPIPS/downstream", "SAINT": "IR3C_LPIPS/downstream",
          "IR3_matched": "IR3C_MedIA_P2_matched_downstream"}
TOL = 1e-3


def pick_subject():
    d = pd.read_csv(os.path.join(P13.OUT, "per_volume.csv"))
    d = d[d.cond == RC.cond_key(R, PAT, PR)]
    w = d.pivot_table(index="subject_id", columns="method", values="WT_dice")
    other = w[[m for _, _, m in METHODS if m != "IR3C"]].max(axis=1)
    g = (w.IR3C - other).sort_values()
    return g.index[len(g) // 2], d


def seg_save(seg, S, vol, img, brain, tag, raw_img):
    vol = vol.astype(np.float32).copy()
    vol[~brain] = 0.0
    p = os.path.join(OUT, f"{S}_{tag}_brainmask-t2f.nii.gz")
    nib.save(nib.Nifti1Image(vol, img.affine, img.header), p)
    fin, _, _, _ = C.segment(seg, S, p)
    nib.save(nib.Nifti1Image(SP.masks_to_labelmap(fin).astype(np.uint8), raw_img.affine),
             os.path.join(OUT, f"{S}_{tag}_brainmask-pred-seg.nii.gz"))
    return fin


def main():
    global OUT
    S, p13 = pick_subject()
    if len(sys.argv) > 1:
        S = sys.argv[1]
        OUT = OUT + "_" + S
    os.makedirs(OUT, exist_ok=True)
    p11 = pd.read_csv(P13.P11)
    ck = RC.cond_key(R, PAT, PR)
    seg, _ = C.build_segmenter()
    f = C.modality_paths(S)
    raw_img = nib.load(f["t2f"])
    brain = brain_mask(f)
    sp = tuple(float(z) for z in raw_img.header.get_zooms()[:3])
    ref = seg_save(seg, S, np.asarray(raw_img.dataobj), raw_img, brain, "complete", raw_img)
    info = dict(subject=S, R=R, cond=ck, dice={}, psnr={})

    def check(fin, row, key):
        met = SM.region_metrics(fin, ref, sp)
        d = {q: float(met[f"{q}_dice"]) for q in C.REGIONS}
        dd = max(abs(d[q] - float(row[f"{q}_dice"])) for q in C.REGIONS)
        print(f"{key}: WT {d['WT']:.4f}  max|dDice| vs archive {dd:.1e}", flush=True)
        assert dd <= TOL, f"gate failed: {key}"
        info["dice"][key] = d

    # uniform R=4: archived reconstructions
    for name, m11, _ in METHODS:
        src = os.path.join(RUNS, U0_SRC[m11], "recon_nifti", S, f"{S}_R{R}_U0_{m11}-t2f.nii.gz")
        img = nib.load(src)
        fin = seg_save(seg, S, np.asarray(img.dataobj), img, brain, f"U0R{R}_{name}", raw_img)
        row = p11[(p11.subject_id == S) & (p11.method == m11) & (p11.R == R)].iloc[0]
        check(fin, row, f"U0R{R}_{name}")

    # 30% burst rejection at R=4: recomputed as P13
    ds = SD.load_dataset("BraTS")
    fpath = dict((s, fp) for fp, s in ds.items)[S]
    prep = ds.P.prepare_one(fpath)
    gt = prep["vol01"]
    keep, _ = RC.reject_mask(ds.base(R), S, R, PAT, PR)
    masks = json.load(open(os.path.join(P13.REJ, "nifti", "masks", f"{S}.json")))
    assert keep == [int(z) for z in masks[ck]["keep"]], "mask drift"
    info["keep"] = [int(z) for z in keep]
    rp = os.path.join(OUT, f"{S}_tmp_recon.nii.gz")
    for name, _, m13 in METHODS:
        x, _ = ds.recon(m13, gt, ds.base(R), keep, R)
        psnr = float(ds.evaluate(x, gt, keep)["psnr_masked"])
        row = p13[(p13.subject_id == S) & (p13.method == m13)].iloc[0]
        assert abs(psnr - row.psnr) <= TOL, f"PSNR gate {m13}: {psnr} vs {row.psnr}"
        info["psnr"][name] = psnr
        C.restore_to_original_nifti(x, prep, f["t2f"], keep, rp, hardcopy=True,
                                    mode="exact_inverse")
        img = nib.load(rp)
        fin = seg_save(seg, S, np.asarray(img.dataobj), img, brain, f"{ck}_{name}", raw_img)
        os.remove(rp)
        check(fin, row, f"{ck}_{name}")
    json.dump(info, open(os.path.join(OUT, "info.json"), "w"), indent=1)
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
