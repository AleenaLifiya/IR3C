"""P16 (inference only, 2026-12-01): brain-masked downstream Dice for the loss-term ablation.

The loss-term table reported WT Dice on the UNMASKED pipeline (P3 loss downstream), while the
paper's downstream endpoint is the brain-masked pipeline of P11. This re-segments the archived
P3 reconstructions (runs/IR3C_MedIA_P3_loss_downstream/recon_nifti, read-only) with exactly the
P11 procedure: FLAIR zeroed outside the brain mask of T1c|T1n|T2w, frozen SegResNet, Dice
against the equally masked complete-input prediction.

Gate: P11's IR3_matched R=2 row of the first subject is reproduced by this code path.
Output: runs/IR3C_BSPC_P16_loss_brainmask/per_volume.csv (+ gate.json, STATUS.txt)
"""
import json
import os
import sys
import time

import nibabel as nib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p11_brainmask_downstream as P11                            # noqa: E402

C, SM = P11.C, P11.SM
RUNS = P11.RUNS
OUT = os.path.join(RUNS, "IR3C_BSPC_P16_loss_brainmask")
P11.OUT = OUT                                                     # tmp files go here
SRC = os.path.join(RUNS, "IR3C_MedIA_P3_loss_downstream", "recon_nifti")
ARMS = ["P3_A0_ir3c", "P3_B1_no_background", "P3_B2_no_structure", "P3_B3_no_gradient"]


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
        brain = P11.brain_mask(f)
        sp = tuple(float(z) for z in nib.load(f["t2f"]).header.get_zooms()[:3])
        ref, _ = P11.masked_segment(seg, S, f["t2f"], brain, "ref")
        pr, _ = P11.masked_segment(seg, S, P11.recon_path(
            "IR3C_MedIA_P2_matched_downstream", S, "IR3_matched", 2), brain, "gate")
        wt = SM.region_metrics(pr, ref, sp)["WT_dice"]
        p11 = pd.read_csv(os.path.join(RUNS, "IR3C_MedIA_P11_brainmask_downstream",
                                       "per_volume.csv"))
        arch = float(p11[(p11.subject_id == S) & (p11.method == "IR3_matched")
                         & (p11.R == 2)].WT_dice.iloc[0])
        json.dump(dict(subject=S, wt=wt, p11=arch, diff=abs(wt - arch)), open(gate_p, "w"))
        print(f"[gate] WT {wt:.6f} vs P11 {arch:.6f}", flush=True)
        assert abs(wt - arch) < 1e-9, "gate failed"

    t0 = time.time()
    for si, S in enumerate(subjects):
        if S in done:
            continue
        f = C.modality_paths(S)
        brain = P11.brain_mask(f)
        sp = tuple(float(z) for z in nib.load(f["t2f"]).header.get_zooms()[:3])
        ref, _ = P11.masked_segment(seg, S, f["t2f"], brain, "ref")
        new = []
        for m in ARMS:
            for R in P11.STRIDES:
                p = os.path.join(SRC, S, f"{S}_R{R}_U0_{m}-t2f.nii.gz")
                pr, air = P11.masked_segment(seg, S, p, brain, f"{m}_R{R}")
                met = SM.region_metrics(pr, ref, sp)
                new.append(dict(subject_id=S, method=m, R=R, air_nonzero_frac=air,
                                **{f"{r}_dice": met[f"{r}_dice"] for r in C.REGIONS}))
        rows += new
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[run] {si+1}/88 {S} elapsed {(time.time() - t0)/60:.1f} min", flush=True)
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
