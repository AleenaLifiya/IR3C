"""
Stage 1 — reconstruct every (subject, condition, method) on one dataset.

    python stage1_recon.py --dataset IXI|BraTS|OAIZIB [--smoke] [--limit N]

Gates
-----
* leakage probe (--smoke): the missing slices of one subject are replaced by noise; every
  method's output on them must be unchanged (< 1e-5) -- no method sees a rejected or
  never-acquired slice.
* p = 0 sanity, on EVERY subject: with nothing rejected, each method with a stored
  reference must reproduce its stored per-volume PSNR on the U0 mask (< 1e-3 dB). This is
  also the proof that the budget-matched checkpoints are the ones that were evaluated.

Resumable per subject. Writes, under runs/IR3C_SliceReject_all/<DS>/:
  per_subject/<subject>.csv              metrics (+ masks per condition)
  seg/<subject>.npz        (IXI)         CSF/GM/WM posteriors per condition x method (VBM)
  vba/<subject>.npz        (BraTS)       2-mm block-mean intensities (voxel-based analysis)
  nifti/<cond>/<method>/<subject>.nii.gz reconstructions in scanner geometry
  nifti/GT/<subject>.nii.gz, nifti/masks/<subject>.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import sra_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=C.DATASETS)
ap.add_argument("--smoke", action="store_true", help="2 subjects + leakage probe, scratch out")
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()
DS = args.dataset

import pandas as pd                                          # noqa: E402
import nibabel as nib                                        # noqa: E402
import sra_datasets as SD                                    # noqa: E402

OUT = C.out_dir(DS, "smoke") if args.smoke else C.out_dir(DS)
for d in ("per_subject", "nifti", "logs"):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)

t_load = time.time()
ds = SD.load_dataset(DS)
json.dump(ds.provenance, open(os.path.join(OUT, "provenance_checkpoints.json"), "w"),
          indent=1, default=str)
print(f"[stage1:{DS}] models loaded in {time.time() - t_load:.0f}s", flush=True)
print(json.dumps(ds.provenance, indent=1, default=str), flush=True)

items = ds.items[: (2 if args.smoke else args.limit)]
showcase = set(s for _, s in ds.items[:C.N_SHOWCASE])

# ------------------------------------------------------------------ dataset extras
if DS == "IXI":
    V = C.SR.V
    from ir3c_ixi import protocol_ixi as PI
    priors = np.load(os.path.join(V.OUT, "seg", "priors.npy")).astype(np.float32)
    to_raw = lambda v: np.moveaxis(v, 2, PI.THROUGH_PLANE_AXIS)
    os.makedirs(os.path.join(OUT, "seg"), exist_ok=True)
if DS == "BraTS":
    os.makedirs(os.path.join(OUT, "vba"), exist_ok=True)


def down2(v):
    """2x2x2 block mean (240,240,153) -> (120,120,76); the last slice is dropped."""
    H, W, D = v.shape
    v = v[: H // 2 * 2, : W // 2 * 2, : D // 2 * 2]
    return v.reshape(H // 2, 2, W // 2, 2, D // 2, 2).mean((1, 3, 5)).astype(np.float16)


def save_nii(x, meta, *parts):
    p = os.path.join(OUT, "nifti", *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    nib.save(ds.to_nifti(x, meta), p)


# ------------------------------------------------------------------ leakage probe
if args.smoke:
    gt, meta = ds.load(0)
    s0 = items[0][1]
    for R in C.BASES:
        base = ds.base(R)
        keep, _ = C.reject_mask(base, s0, R, "burst", 0.3)
        miss = np.setdiff1d(np.arange(ds.D), keep)
        noisy = gt.copy()
        noisy[:, :, miss] = np.random.RandomState(0).rand(*gt[:, :, miss].shape)
        for m in C.METHODS:
            t0 = time.time()
            a, _ = ds.recon(m, gt, base, keep, R)
            dt = time.time() - t0
            b, _ = ds.recon(m, noisy, base, keep, R)
            d = float(np.abs(a[:, :, miss] - b[:, :, miss]).max())
            print(f"[leakage:{DS}] R{R} {m:>13}: max|Δ| missing = {d:.2e}  ({dt:.1f}s)",
                  flush=True)
            assert d < 1e-5, f"LEAKAGE in {m}"

# ------------------------------------------------------------------ main loop
t0 = time.time()
n_done = 0
for i, (f, s) in enumerate(items):
    out_csv = os.path.join(OUT, "per_subject", f"{s}.csv")
    if os.path.exists(out_csv):
        continue
    ts = time.time()
    gt, meta = ds.load(i)
    write_all = s in showcase
    if write_all:
        save_nii(gt, meta, "GT", f"{s}.nii.gz")
    if DS == "IXI":
        brain = nib.load(V.label_path(s)).get_fdata() > 0
    rows, arrs, mlog = [], {}, {}
    if DS == "BraTS":
        arrs["GT"] = down2(gt)
    for (R, pat, p) in C.conditions():
        ck = C.cond_key(R, pat, p)
        base = ds.base(R)
        keep, drop = C.reject_mask(base, s, R, pat, p)
        mlog[ck] = dict(keep=keep, drop=drop)
        for m in C.METHODS:
            tm = time.time()
            x, info = ds.recon(m, gt, base, keep, R)
            dt = time.time() - tm
            ev = ds.evaluate(x, gt, keep)
            row = dict(dataset=DS, cond=ck, base_R=R, pattern=pat, p=p, subject=s, method=m,
                       n_keep=len(keep), n_drop=len(drop), max_gap=int(np.diff(keep).max()),
                       psnr=ev["psnr_masked"], ssim=ev["ssim"], mae=ev["mae"],
                       bg_haze=ev["bg_haze"], sec=dt, **info)
            if p == 0:
                ref = ds.stored_psnr(m, s, R)
                row["stored_psnr"] = ref
                if np.isfinite(ref) and not abs(ev["psnr_masked"] - ref) < 1e-3:
                    raise SystemExit(f"[stage1:{DS}] SANITY GATE FAILED {s} R{R} {m}: "
                                     f"{ev['psnr_masked']:.6f} vs stored {ref:.6f}")
            rows.append(row)
            if DS == "IXI":
                sg, _ = V.segment(to_raw(x), brain, priors)
                arrs[f"{ck}__{m}"] = sg.astype(np.float16)
            elif DS == "BraTS":
                arrs[f"{ck}__{m}"] = down2(x)
            if write_all or ck in C.NIFTI_ALL_SUBJECT_CONDS:
                save_nii(x, meta, ck, m, f"{s}.nii.gz")
    if DS == "IXI":
        np.savez_compressed(os.path.join(OUT, "seg", f"{s}.npz"), **arrs)
    elif DS == "BraTS":
        np.savez_compressed(os.path.join(OUT, "vba", f"{s}.npz"), **arrs)
    os.makedirs(os.path.join(OUT, "nifti", "masks"), exist_ok=True)
    json.dump(mlog, open(os.path.join(OUT, "nifti", "masks", f"{s}.json"), "w"))
    df = pd.DataFrame(rows)
    df.to_csv(out_csv + ".tmp", index=False)
    os.replace(out_csv + ".tmp", out_csv)
    n_done += 1
    el = time.time() - t0
    left = sum(not os.path.exists(os.path.join(OUT, "per_subject", f"{ss}.csv"))
               for _, ss in items)
    g = df[df.p == 0.3].groupby("method").psnr.mean()
    print(f"[stage1:{DS}] {i + 1}/{len(items)} {s} {time.time() - ts:.0f}s  "
          f"ETA {el / n_done * left / 3600:.1f} h  p30: " +
          " ".join(f"{m}={g[m]:.2f}" for m in C.METHODS), flush=True)

# ------------------------------------------------------------------ merge
parts = [pd.read_csv(os.path.join(OUT, "per_subject", f"{s}.csv")) for _, s in items
         if os.path.exists(os.path.join(OUT, "per_subject", f"{s}.csv"))]
if len(parts) == len(items):
    pd.concat(parts).to_csv(os.path.join(OUT, "metrics.csv"), index=False)
    json.dump(dict(dataset=DS, subjects=[s for _, s in items], methods=C.METHODS,
                   conditions=[C.cond_key(*c) for c in C.conditions()],
                   showcase=sorted(showcase)),
              open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    print(f"[stage1:{DS}] done {time.time() - t0:.0f}s, metrics.csv written", flush=True)
