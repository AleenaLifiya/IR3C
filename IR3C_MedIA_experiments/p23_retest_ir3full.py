"""P23 (inference only): re-test the BraTS-GLI full-budget IR3C checkpoint after P22 moved its
pick from step 28,773 (ir2_epoch023) to step 30,024 (ir2_epoch024) on the 122 clean validation
scans. The matched-budget IR3C (step 12,510, every comparison) did NOT change.

Used by the paper only in Table "budget" (BraTS row: all families, R 2/4/8) and the reference row
of Table "downstream" (U0 Dice, R 2/4/8). Reuses the P20 machinery (same Ctx / recon / metr /
dice / stored helpers); the new pick is installed by swapping
`IR3C_LPIPS.brats_methods._load_ir3` for tag IR3_full only. No existing file is modified.

Stages (88 BraTS-GLI test volumes, resumable per volume):
  grid    U0-U6 x R {2,4,8,16}, missing region (stored name IR3_full, results_combined.csv)
  ds_u0   brain-masked U0 Dice, R {2,4,8} (stored name IR3, P11 per_volume.csv)
Gate (first volume, OLD pick): every cell reproduces the stored value (PSNR / Dice < 1e-3).

    python p23_retest_ir3full.py
Output: runs/IR3C_BSPC_P23_ir3full_retest/<stage>/<subject>.csv, gate_<stage>.json, STATUS.txt
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p20_retest_comparators as P20  # noqa: E402  (sets sys.path for the pipeline)

OUT = os.path.join(P20.RUNS, "IR3C_BSPC_P23_ir3full_retest")
P20.OUT = OUT                                   # P20.dice() writes its temp files under OUT
P22 = os.path.join(P20.RUNS, "IR3C_BSPC_P22_ir3c_fullval")
STAGES = {"grid": (2, 4, 8, 16), "ds_u0": (2, 4, 8)}
STORED_NAME = {"grid": "IR3_full", "ds_u0": "IR3"}
FAMS = ["U0"] + P20.FAMS


def install_override():
    import torch
    from IR3C_LPIPS import brats_methods as BM
    new = json.load(open(os.path.join(P22, "selected_full.json")))
    orig = BM._load_ir3

    def _load_ir3(tag):
        if tag != "IR3_full":
            return orig(tag)
        run = os.path.join(BM.PROJECT, str(BM.CFG.ir3_run))
        ck = torch.load(os.path.join(run, new["selected_path"]), map_location="cpu",
                        weights_only=False)
        m = BM.IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(BM.DEVICE)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return m, dict(new, criterion="P22: shared rule on 122 clean validation scans")
    BM._load_ir3 = _load_ir3
    return new


def run_stage(stage, mode):
    sel = install_override() if mode == "new" else None
    seg = stage == "ds_u0"
    cx = P20.Ctx(seg=seg)
    prov = cx.ds.prov.get("IR3C_full") if hasattr(cx.ds, "prov") else None
    if stage == "grid":           # P20.stored('grid') keeps U0 only; IR3_full is stored for U0-U6
        c = pd.read_csv(os.path.join(P20.PROJECT, "IR3C_more_comparisons/metrics/"
                                     "results_combined.csv"), low_memory=False)
        c = c[(c.region == "missing") & (c.method == "IR3_full")]
        st = {("IR3_full", str(s), int(R), f): v for s, R, f, v in
              zip(c.subject, c.R, c.mask_family, c.psnr_masked)}
    else:
        st = P20.stored(stage)
    sname = STORED_NAME[stage]
    root = os.path.join(OUT, stage)
    os.makedirs(root, exist_ok=True)
    os.makedirs(os.path.join(OUT, "tmp"), exist_ok=True)
    items = cx.ds.items[:1] if mode == "gate" else cx.ds.items
    fams = FAMS if stage == "grid" else ["U0"]
    worst, t0, n = 0.0, time.time(), 0
    for i, (fpath, S) in enumerate(items):
        out = os.path.join(root, f"{S}.csv")
        if mode == "new" and os.path.exists(out):
            continue
        ts = time.time()
        prep = cx.P.prepare_one(fpath)
        gt = prep["vol01"]
        if seg:
            import nibabel as nib
            from p11_brainmask_downstream import brain_mask
            f = cx.C.modality_paths(S)
            brain = brain_mask(f)
            sp = tuple(float(q) for q in nib.load(f["t2f"]).header.get_zooms()[:3])
            img = nib.load(f["t2f"])
            vol = np.asarray(img.dataobj, dtype=np.float32)
            vol[~brain] = 0.0
            tmp = os.path.join(OUT, "tmp", f"{S}_ref.nii.gz")
            nib.save(nib.Nifti1Image(vol, img.affine, img.header), tmp)
            ref, _, _, _ = cx.C.segment(cx.seg, S, tmp)
            os.remove(tmp)
        rows = []
        for R in STAGES[stage]:
            for fam in fams:
                keep = cx.base(R) if fam == "U0" else [int(v) for v in cx.fm[f"R{R}_{fam}"]]
                x = P20.recon(cx, "IR3C_full", gt, keep, R)
                r = dict(subject=S, method="IR3_full", R=R, key=fam, **P20.metr(cx, x, gt, keep))
                if seg:
                    r.update(P20.dice(cx, S, x, prep, keep, brain, ref, sp))
                ref_v = st.get((sname, S, R, fam))
                if mode == "gate":
                    if ref_v is None:
                        raise SystemExit(f"[P23 gate] {stage}: no stored {sname} R{R} {fam}")
                    d = (max(abs(r[q] - ref_v[q]) for q in ("WT_dice", "TC_dice", "ET_dice"))
                         if seg else abs(r["psnr_masked"] - ref_v))
                    worst = max(worst, d)
                    print(f"[P23 gate] {stage} R{R} {fam}: diff {d:.2e}", flush=True)
                    if d > (P20.TOL_DICE if seg else P20.TOL_PSNR):
                        raise SystemExit(f"[P23 gate] FAILED {stage} R{R} {fam}")
                else:
                    r["old_stored"] = (ref_v["WT_dice"] if isinstance(ref_v, dict) else ref_v) \
                        if ref_v is not None else np.nan
                rows.append(r)
        if mode == "gate":
            json.dump(dict(stage=stage, subject=S, n_cells=len(rows), max_diff=worst),
                      open(os.path.join(OUT, f"gate_{stage}.json"), "w"), indent=1)
            return
        pd.DataFrame(rows).to_csv(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)
        n += 1
        left = sum(not os.path.exists(os.path.join(root, f"{s}.csv")) for _, s in cx.ds.items)
        print(f"[P23] {stage} {i + 1}/{len(cx.ds.items)} {S} {time.time() - ts:.0f}s "
              f"ETA {(time.time() - t0) / n * left / 3600:.1f} h  pick step "
              f"{sel['selected_step']}", flush=True)
    open(os.path.join(root, "DONE"), "w").write("DONE\n")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--stage", choices=list(STAGES))
    a.add_argument("--mode", choices=["gate", "new"])
    a = a.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage:
        return run_stage(a.stage, a.mode)
    for s in STAGES:
        if os.path.exists(os.path.join(OUT, s, "DONE")):
            continue
        for mode in ("gate", "new"):
            if mode == "gate" and os.path.exists(os.path.join(OUT, f"gate_{s}.json")):
                continue
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--stage", s,
                                "--mode", mode])
            if r.returncode:
                raise SystemExit(f"[P23] {s} {mode} failed ({r.returncode})")
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
