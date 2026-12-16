"""P13 (inference only): downstream segmentation under slice rejection, brain-masked pipeline.

P11 gives the brain-masked downstream result on uniform sampling (U0), where IR3C and SAINT
are tied. The paper's claim is about slice rejection, where IR3C leads in image metrics, so
this script scores the same frozen segmenter on the rejection reconstructions of BraTS-GLI.

Conditions: base R in {2, 4} x pattern in {random, burst} at p = 0.3 (the headline
rejection level), on the masks of IR3C_SliceReject_all (regenerated with its own seeded
generator and checked against the archived per-subject mask JSON). Methods: every headline
method of the rejection experiment (incl. SAINT/I3Net through workarounds A and B, IR3C =
budget-matched). Reconstructions are not archived, so each one is recomputed with the
rejection experiment's own loaders.

Pipeline per reconstruction (identical for every method and for the reference):
  restore_to_original_nifti(exact_inverse, hard-copy of the surviving slices)
  -> brain mask from T1c|T1n|T2w (as P11) -> frozen four-modal segmenter
  -> Dice vs the brain-masked complete-input prediction (as P11).

Gates (abort on failure)
  * every regenerated keep-list equals the archived mask JSON;
  * every reconstruction reproduces the archived rejection PSNR (|d| <= 1e-3 dB);
  * first subject: the unmasked complete-input prediction reproduces the archived reference
    labels exactly, and IR3C/linear at p = 0 reproduce the P11 Dice (|d| <= 1e-3).

Output: runs/IR3C_MedIA_P13_rejection_downstream/per_volume.csv (+ gate.json, STATUS.txt)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT = "/path/to/IR3C"
sys.path.insert(0, os.path.join(PROJECT, "IR3C_SliceReject_all"))
sys.path.insert(0, os.path.join(PROJECT, "downstream_ir3c"))
sys.path.insert(0, PROJECT)
import sra_common as RC                                          # noqa: E402
import sra_datasets as SD                                        # noqa: E402
import ds_common as C                                            # noqa: E402
import nibabel as nib                                            # noqa: E402
from brats_ssa_downstream import segmentation_metrics as SM      # noqa: E402
from brats_ssa_downstream import segmentation_postprocessing as SP  # noqa: E402

RUNS = os.path.join(PROJECT, "runs")
OUT = os.path.join(RUNS, "IR3C_MedIA_P13_rejection_downstream")
REJ = os.path.join(RUNS, "IR3C_SliceReject_all", "BraTS")
P11 = os.path.join(RUNS, "IR3C_MedIA_P11_brainmask_downstream", "per_volume.csv")
CONDS = [(R, pat, 0.3) for R in (2, 4) for pat in ("random", "burst")]
METHODS = [m for m in RC.HEADLINE]
P11_NAME = {"linear": "linear", "IR3C": "IR3_matched"}
TOL_PSNR, TOL_DICE = 1e-3, 1e-3

sys.path.insert(0, os.path.join(PROJECT, "IR3C_MedIA_experiments"))
from p11_brainmask_downstream import brain_mask                  # noqa: E402


def seg_masked(seg, S, path, brain, unmask=False):
    img = nib.load(path)
    vol = np.asarray(img.dataobj, dtype=np.float32)
    air = float((vol[~brain] > 0).mean())
    if not unmask:
        vol[~brain] = 0.0
    tmp = os.path.join(OUT, "tmp", f"{S}_seg.nii.gz")
    nib.save(nib.Nifti1Image(vol, img.affine, img.header), tmp)
    fin, _, _, _ = C.segment(seg, S, tmp)
    os.remove(tmp)
    return fin, air


def main():
    os.makedirs(os.path.join(OUT, "tmp"), exist_ok=True)
    ds = SD.load_dataset("BraTS")
    seg, _ = C.build_segmenter()
    subjects, _ = C.load_test_subjects()
    assert [s for _, s in ds.items] == list(subjects), "subject order differs"
    arch = pd.read_csv(os.path.join(REJ, "metrics.csv"))
    arch = {(s, c, m): float(v) for s, c, m, v in zip(arch.subject, arch.cond, arch.method,
                                                      arch.psnr)}
    p11 = pd.read_csv(P11)
    p11 = {(s, m, int(R)): r for s, m, R, r in
           zip(p11.subject_id, p11.method, p11.R, p11[[f"{q}_dice" for q in C.REGIONS]]
               .to_dict("records"))}
    out_csv = os.path.join(OUT, "per_volume.csv")
    rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
    done = {r["subject_id"] for r in rows}
    gate_p = os.path.join(OUT, "gate.json")

    t0, n = time.time(), 0
    for si, (fpath, S) in enumerate(ds.items):
        if S in done:
            continue
        ts = time.time()
        f = C.modality_paths(S)
        prep = ds.P.prepare_one(fpath)
        gt = prep["vol01"]
        brain = brain_mask(f)
        sp = tuple(float(z) for z in nib.load(f["t2f"]).header.get_zooms()[:3])
        ref, _ = seg_masked(seg, S, f["t2f"], brain)
        masks = json.load(open(os.path.join(REJ, "nifti", "masks", f"{S}.json")))
        rp = os.path.join(OUT, "tmp", f"{S}_recon.nii.gz")

        def score(m, R, keep):
            x, _ = ds.recon(m, gt, ds.base(R), keep, R)
            psnr = float(ds.evaluate(x, gt, keep)["psnr_masked"])
            C.restore_to_original_nifti(x, prep, f["t2f"], keep, rp, hardcopy=True,
                                        mode="exact_inverse")
            pr, air = seg_masked(seg, S, rp, brain)
            os.remove(rp)
            met = SM.region_metrics(pr, ref, sp)
            return psnr, air, {f"{q}_dice": met[f"{q}_dice"] for q in C.REGIONS}

        if not os.path.exists(gate_p):
            fin, _ = seg_masked(seg, S, f["t2f"], brain, unmask=True)
            a = os.path.join(RUNS, "IR3C_MedIA_P2_matched_downstream", "pred_seg", S,
                             f"{S}_original_complete_R0-pred-seg.nii.gz")
            a = SP.labelmap_to_masks(np.asarray(nib.load(a).dataobj, dtype=np.uint8))
            nvox = int(sum((np.asarray(fin[r]) != np.asarray(a[r])).sum() for r in C.REGIONS))
            assert nvox == 0, f"gate: unmasked reference differs in {nvox} voxels"
            g = dict(subject=S, reference_differing_voxels=nvox, p0=[])
            for m in P11_NAME:
                for R in (2, 4):
                    _, _, d = score(m, R, ds.base(R))
                    old = p11[(S, P11_NAME[m], R)]
                    dmax = max(abs(d[k] - old[k]) for k in d)
                    g["p0"].append(dict(method=m, R=R, max_abs_dice_diff=dmax))
                    print(f"[gate] p0 {m} R{R} max|dDice| vs P11 = {dmax:.2e}", flush=True)
                    assert dmax <= TOL_DICE, "gate: p=0 Dice does not reproduce P11"
            json.dump(g, open(gate_p, "w"), indent=1)

        new = []
        for (R, pat, p) in CONDS:
            ck = RC.cond_key(R, pat, p)
            keep, _ = RC.reject_mask(ds.base(R), S, R, pat, p)
            assert keep == [int(z) for z in masks[ck]["keep"]], f"mask drift {S} {ck}"
            for m in METHODS:
                psnr, air, d = score(m, R, keep)
                ref_psnr = arch[(S, ck, m)]
                assert abs(psnr - ref_psnr) <= TOL_PSNR, \
                    f"PSNR gate {S} {ck} {m}: {psnr:.6f} vs {ref_psnr:.6f}"
                new.append(dict(subject_id=S, cond=ck, base_R=R, pattern=pat, p=p, method=m,
                                psnr=psnr, air_nonzero_frac=air, **d))
        rows += new
        pd.DataFrame(rows).to_csv(out_csv + ".tmp", index=False)
        os.replace(out_csv + ".tmp", out_csv)
        n += 1
        left = len(ds.items) - len({r["subject_id"] for r in rows})
        g = pd.DataFrame(new).groupby("method").WT_dice.mean()
        print(f"[P13] {si + 1}/{len(ds.items)} {S} {time.time() - ts:.0f}s "
              f"ETA {(time.time() - t0) / n * left / 3600:.1f} h  WT: "
              + " ".join(f"{m}={g[m]:.4f}" for m in METHODS), flush=True)
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
