"""
Stage 1 — reconstruct + segment every (condition, method, subject).

Gates
-----
* p = 0 sanity: with nothing rejected, linear / ArSSR / DCSRNmix / SAINT_impute / IR3C
  must reproduce their stored per-volume PSNR on the U0 base mask (< 1e-3 dB).
* leakage probe (--smoke): the missing slices of one subject are replaced by noise; every
  method's output must be unchanged (< 1e-5), i.e. no method can see a rejected or
  never-acquired slice.

Writes runs/IR3C_SliceReject/{metrics.csv, masks.json, seg/<cond>__<method>.npz}.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import sr_common as C
V = C.V
import nibabel as nib                                        # noqa: E402
import pandas as pd                                          # noqa: E402
from ir3c_ixi import protocol_ixi as PI                      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="2 subjects + leakage probe")
args = ap.parse_args()

from sr_models import recon, D, S2DIR                        # noqa: E402  (loads models)
os.makedirs(os.path.join(C.OUT, "seg"), exist_ok=True)

# ----------------------------------------------------------------- data
files = PI.load_splits(V.SRC_RUN)["test"][: (2 if args.smoke else None)]
masks = PI.load_frozen_masks(V.SRC_RUN, "test")
priors = np.load(os.path.join(V.OUT, "seg", "priors.npy")).astype(np.float32)
subjects = [PI.subject_of(f) for f in files]
gts, brains = [], []
for f, s in zip(files, subjects):
    gts.append(PI.prepare_one(f, D)["vol01"])
    brains.append(nib.load(V.label_path(s)).get_fdata() > 0)
to_raw = lambda v: np.moveaxis(v, 2, PI.THROUGH_PLANE_AXIS)

# ----------------------------------------------------------------- leakage probe
if args.smoke:
    R, gt = 2, gts[0]
    base = masks[f"R{R}_U0"]
    keep, _ = C.reject_mask(base, subjects[0], R, "burst", 0.3)
    miss = np.setdiff1d(np.arange(D), keep)
    noisy = gt.copy()
    noisy[:, :, miss] = np.random.RandomState(0).rand(*gt[:, :, miss].shape)
    for m in C.METHODS:
        a, _ = recon(m, gt, base, keep, R)
        b, _ = recon(m, noisy, base, keep, R)
        d = float(np.abs(a[:, :, miss] - b[:, :, miss]).max())
        print(f"[leakage] {m:>13}: max |Δ| on missing slices = {d:.2e}", flush=True)
        assert d < 1e-5, f"LEAKAGE in {m}"

# ----------------------------------------------------------------- stored refs (p=0)
src = pd.read_csv(os.path.join(V.SRC_RUN, f"{PI.RUN_ID}_results_per_volume.csv"))
src = src[(src.region == "missing") & (src.mask_family == "U0")]
v2 = pd.read_csv(os.path.join(S2DIR, "metrics", "results_combined_v2.csv"), low_memory=False)
v2 = v2[(v2.region == "missing") & (v2.mask_family == "U0")]
STORED = {"linear": (src, "linear"), "IR3C": (src, "IR3C_IXI"),
          "ArSSR": (v2, "ArSSR_slowlr"), "SAINT_impute": (v2, "SAINT_rfn")}


def stored_psnr(method, subj, R):
    if method == "DCSRNmix":
        t, name = v2, f"DCSRNmix_x{R}_besttrained"
    elif method in STORED:
        t, name = STORED[method]
    else:
        return np.nan
    r = t[(t.method == name) & (t.subject == subj) & (t.R == R)].psnr_masked
    return float(r.iloc[0]) if len(r) else np.nan


# ----------------------------------------------------------------- main loop
rows, mask_log = [], {}
t0 = time.time()
for (R, pat, p) in C.conditions():
    ck_ = C.cond_key(R, pat, p)
    base = masks[f"R{R}_U0"]
    segs = {m: [] for m in C.METHODS}
    for si, (s, gt, brain) in enumerate(zip(subjects, gts, brains)):
        keep, drop = C.reject_mask(base, s, R, pat, p)
        mask_log[f"{ck_}|{s}"] = dict(keep=keep, drop=drop)
        for m in C.METHODS:
            x, info = recon(m, gt, base, keep, R)
            ev = PI.evaluate_volume(x, gt, keep, D, region="missing")
            row = dict(cond=ck_, base_R=R, pattern=pat, p=p, subject=s, method=m,
                       n_keep=len(keep), n_drop=len(drop),
                       max_gap=int(np.diff(keep).max()),
                       psnr=ev["psnr_masked"], ssim=ev["ssim"], mae=ev["mae"],
                       bg_haze=ev["bg_haze"], **info)
            if p == 0:
                row["stored_psnr"] = stored_psnr(m, s, R)
            rows.append(row)
            sg, _ = V.segment(to_raw(x), brain, priors)
            segs[m].append(sg.astype(np.float16))
    if not args.smoke:
        for m in C.METHODS:
            np.savez_compressed(os.path.join(C.OUT, "seg", f"{ck_}__{m}.npz"),
                                prob=np.stack(segs[m]), subjects=np.array(subjects))
    df = pd.DataFrame(rows)
    cur = df[df.cond == ck_].groupby("method").psnr.mean()
    print(f"[stage1] {ck_:>16} {time.time() - t0:6.0f}s  " +
          "  ".join(f"{m}={cur[m]:.2f}" for m in C.METHODS), flush=True)
    if p == 0:
        z = df[(df.cond == ck_) & df.stored_psnr.notna()]
        worst = float((z.psnr - z.stored_psnr).abs().max())
        print(f"[stage1] p=0 sanity R{R}: max |PSNR - stored| = {worst:.2g} dB "
              f"over {len(z)} recons", flush=True)
        if not worst < 1e-3:
            raise SystemExit("[stage1] SANITY GATE FAILED")

tag = "_smoke" if args.smoke else ""
pd.DataFrame(rows).to_csv(os.path.join(C.OUT, f"metrics{tag}.csv"), index=False)
json.dump(mask_log, open(os.path.join(C.OUT, f"masks{tag}.json"), "w"))
json.dump(dict(subjects=subjects, methods=C.METHODS,
               conditions=[C.cond_key(*c) for c in C.conditions()]),
          open(os.path.join(C.OUT, f"manifest{tag}.json"), "w"), indent=1)
print(f"[stage1] done {time.time() - t0:.0f}s", flush=True)
