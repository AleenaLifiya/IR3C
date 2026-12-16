"""
ir3cx/mi.py -- sites, hooks, interventions, regions and ROIs shared by every Stage.

SITES are named by ROLE so that analyses map across architectures by role, never by index.
For the MONAI U-Net (original / depthwise / simplified) the tensors are MODULE OUTPUTS of
`net.unet` (after the unit's final norm/activation and residual add). A skip site S* is the
output of a MONAI SkipConnection = cat([encoder copy, decoder path]): channels [0, skip) are an
unmodified COPY of the encoder tensor, the rest come from below.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from ir3cx.orig.image_residual import masks as M

ROOT = "/path/to/IR3C"
SEG_DIR = os.path.join(ROOT, "runs/brats_ir3c_downstream_20260907_122522/pred_seg")

MONAI_SITES = {
    "E1": dict(name="model.0", role="encoder", scale=2, skip=None),
    "E2": dict(name="model.1.submodule.0", role="encoder", scale=4, skip=None),
    "E3": dict(name="model.1.submodule.1.submodule.0", role="encoder", scale=8, skip=None),
    "B": dict(name="model.1.submodule.1.submodule.1.submodule", role="bottleneck", scale=8, skip=None),
    "S3": dict(name="model.1.submodule.1.submodule.1", role="skip_concat", scale=8, skip=128),
    "D3": dict(name="model.1.submodule.1.submodule.2", role="decoder", scale=4, skip=None),
    "S2": dict(name="model.1.submodule.1", role="skip_concat", scale=4, skip=64),
    "D2": dict(name="model.1.submodule.2", role="decoder", scale=2, skip=None),
    "S1": dict(name="model.1", role="skip_concat", scale=2, skip=32),
}
RANK_SITES = ["E1", "E2", "E3", "B", "D3", "D2", "S2"]     # single-channel discovery sites


def nnunet_sites(net):
    """Role-based map for the nnU-Net-configured PlainConvUNet (never index-based).
    Encoder stage i has spatial scale prod(strides[:i+1]); decoder stage s mirrors encoder stage
    n_stages-2-s. A skip site is the INPUT of a decoder stage = cat([transposed-conv output (decoder
    path), encoder copy]) -- note: DECODER HALF FIRST, the opposite order of MONAI -- captured with a
    forward-pre-hook. Scales are given in-plane (H/W)."""
    u = net.unet
    strides = [tuple(s) for s in net.arch["strides"]]; nst = len(strides)
    feats = list(net.arch["features_per_stage"])
    sc, scales = 1, []
    for s in strides:
        sc *= s[1]; scales.append(sc)
    enc_at = {scales[i]: i for i in range(nst)}
    t = {}
    for name, sc_ in (("E1", 2), ("E2", 4), ("E3", 8)):
        i = enc_at[sc_]; t[name] = dict(name=f"encoder.stages.{i}", role="encoder", scale=sc_, skip=None)
    t["B"] = dict(name=f"encoder.stages.{nst-1}", role="bottleneck", scale=scales[-1], skip=None)
    t["E0_fullres"] = dict(name="encoder.stages.0", role="encoder (no original equivalent: full resolution)",
                           scale=1, skip=None)
    for s in range(nst - 1):
        enc_i = nst - 2 - s; sc_ = scales[enc_i]
        dname = {4: "D3", 2: "D2", 1: "D1_fullres"}.get(sc_)
        if dname:
            t[dname] = dict(name=f"decoder.stages.{s}", role="decoder", scale=sc_, skip=None)
        sname = {8: "S3", 4: "S2", 2: "S1"}.get(sc_)
        if sname:
            c = feats[enc_i]
            t[sname] = dict(name=f"decoder.stages.{s}", role="skip_concat", scale=sc_, skip=c, pre=True,
                            copy_idx=list(range(c, 2 * c)), dec_idx=list(range(0, c)))
    return t


def site_table(net):
    """{site: dict(module, n_channels, copy_idx, dec_idx, pre)} for this model, by ROLE."""
    if getattr(net, "variant", "original") == "nnunet":
        tab = nnunet_sites(net)
        named = dict(net.unet.named_modules())
    else:
        named = dict(net.unet.named_modules())
        tab = getattr(net, "site_spec", None) or MONAI_SITES
    out = {}
    for k, v in tab.items():
        if v["name"] in named:
            v = dict(v)
            if v.get("skip") and "copy_idx" not in v:            # MONAI: COPY FIRST
                v["copy_idx"] = list(range(v["skip"]))
            out[k] = dict(v, module=named[v["name"]])
    return out


# --------------------------------------------------------------------------- hooks
class Hooks:
    """Context manager: capture and/or replace channels of named sites in ONE forward."""

    def __init__(self, sites, capture=(), replace=None):
        self.sites = sites; self.capture = set(capture); self.replace = replace or {}
        self.store = {}; self.h = []

    def __enter__(self):
        for k in set(self.capture) | set(self.replace):
            mod = self.sites[k]["module"]

            def edit(key, o):
                if key in self.replace:
                    ch, val = self.replace[key]              # ch: LongTensor; val: tensor broadcastable
                    o = o.clone()
                    o[:, ch] = val if not callable(val) else val(o[:, ch])
                if key in self.capture:
                    self.store[key] = o.detach().clone()
                return o

            def mk(key):
                def f(m, i, o):
                    o2 = edit(key, o)
                    return o2 if key in self.replace else None
                return f

            def mk_pre(key):                                 # concatenation consumed by `mod`
                def f(m, args):
                    a0 = edit(key, args[0])
                    return ((a0,) + tuple(args[1:])) if key in self.replace else None
                return f
            if self.sites[k].get("pre"):
                self.h.append(mod.register_forward_pre_hook(mk_pre(k)))
            else:
                self.h.append(mod.register_forward_hook(mk(k)))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


# --------------------------------------------------------------------------- regions
def concept_masks(gt, ret, D, brain_thr=0.0, thr=None):
    """Frozen region definitions on the reference image (1 mm iso => per-mm gradients).
    brain = gt > 0 (training/metric convention); inner = brain eroded 3x in 3-D (excludes the
    brain-air edge); boundary = inner & |grad| >= thr (thr = 90th percentile of inner |grad|,
    frozen on VALIDATION); interior = inner & |grad| < 50th percentile. Image-gradient boundary
    is NOT a tumour boundary."""
    brain = gt > brain_thr
    gy, gx, gz = np.gradient(gt.astype(np.float32))
    gmag = np.sqrt(gy ** 2 + gx ** 2 + gz ** 2)
    er = brain.copy()
    for _ in range(3):
        e = er.copy()
        for ax in (0, 1, 2):
            e &= np.roll(er, 1, ax) & np.roll(er, -1, ax)
        er = e
    if thr is None:
        gin = gmag[er]
        thr = (float(np.percentile(gin, 90)), float(np.percentile(gin, 50)))
    bnd = er & (gmag >= thr[0]); itr = er & (gmag < thr[1])
    return dict(brain=brain, inner=er, boundary=bnd, interior=itr, grad=gmag, thr=thr)


def tumour_proxy(subject, prep):
    """Segmenter-predicted tumour (any label > 0) on the ORIGINAL COMPLETE 4-modal input,
    mapped to the IR3C grid. PROXY, not ground truth. None if unavailable."""
    p = os.path.join(SEG_DIR, subject, f"{subject}_original_complete_R0-pred-seg.nii.gz")
    if not os.path.exists(p):
        return None
    import nibabel as nib
    seg = np.asarray(nib.load(p).dataobj)
    ds = int(prep["depth_start"]); D = prep["vol01"].shape[2]
    assert seg.shape[:2] == prep["vol01"].shape[:2], (seg.shape, prep["vol01"].shape)
    return seg[:, :, ds:ds + D] > 0


def region_errors(x, gt, ret, regions, tumour=None):
    """MAE on MISSING slices within each region (acquired voxels are hard-copied)."""
    D = gt.shape[2]
    miss = np.ones(D, bool); miss[np.asarray(ret, int)] = False
    e = np.abs(x - gt)
    out = {}
    for k in ("brain", "boundary", "interior"):
        m = regions[k] & miss[None, None, :]
        out[f"mae_{k}"] = float(e[m].mean()) if m.any() else float("nan")
    if tumour is not None:
        m = tumour & miss[None, None, :]
        out["mae_tumour_proxy"] = float(e[m].mean()) if m.any() else float("nan")
    return out


def gpu_region_mae(x_t, gt_t, mask_t):
    """x_t, gt_t (D,H,W) torch; mask_t bool (D,H,W) -> scalar MAE (GPU, for fast loops)."""
    return float((x_t - gt_t).abs()[mask_t].mean())


# --------------------------------------------------------------------------- ROIs
SIZE = 16; HALF = 8; MIN_BRAIN_FRAC = 0.15


def select_rois(vol, ret, D, brain_thr=0.02):
    """Copy of IR3C_Brats_XAI_MI/scripts/rois.py (deterministic; never chosen by a result),
    returning the same four ROI classes with slice objects."""
    prof = M.positional_profiles(ret, D)
    brain = vol > brain_thr
    rs = set(int(r) for r in ret)
    miss = [d for d in range(D) if d not in rs]
    cand = [d for d in miss if brain[:, :, d].mean() > MIN_BRAIN_FRAC]
    if not cand:
        return {}
    z_gap = min([d for d in cand if prof["nearest"][d] == max(prof["nearest"][c] for c in cand)])
    z_near = min([d for d in cand if prof["nearest"][d] == min(prof["nearest"][c] for c in cand)])
    out = {}
    for zname, z in (("gap_centre", z_gap), ("near_acquired", z_near)):
        bm = brain[:, :, z]
        er = bm.copy()
        for ax in (0, 1):
            er &= np.roll(bm, 1, ax) & np.roll(bm, -1, ax)
        for _ in range(3):
            e2 = er.copy()
            for ax in (0, 1):
                e2 &= np.roll(er, 1, ax) & np.roll(er, -1, ax)
            er = e2
        ys, xs = np.where(bm)
        out[f"{zname}_interior"] = dict(z=int(z), cy=int(ys.mean()), cx=int(xs.mean()))
        s = vol[:, :, z].astype(np.float32)
        gy, gx = np.gradient(s)
        g = np.sqrt(gy ** 2 + gx ** 2) * er
        g[:HALF, :] = 0; g[-HALF:, :] = 0; g[:, :HALF] = 0; g[:, -HALF:] = 0
        by, bx = np.unravel_index(int(np.argmax(g)), g.shape)
        out[f"{zname}_boundary"] = dict(z=int(z), cy=int(by), cx=int(bx))
    for k, d in out.items():
        d["sl_hwd"] = (slice(d["cy"] - HALF, d["cy"] + HALF), slice(d["cx"] - HALF, d["cx"] + HALF), d["z"])
        d["sl_dhw"] = (d["z"], slice(d["cy"] - HALF, d["cy"] + HALF), slice(d["cx"] - HALF, d["cx"] + HALF))
        d["dist_to_acquired"] = float(prof["nearest"][d["z"]])
        l = max(r for r in ret if r < d["z"]); r_ = min(r for r in ret if r > d["z"])
        d["bracket"] = (int(l), int(r_))
    return out


def frozen(path, obj=None):
    """Freeze-or-load helper: write once, refuse silent overwrite."""
    if obj is None:
        return json.load(open(path))
    assert not os.path.exists(path), f"{path} is frozen; delete deliberately to recompute"
    json.dump(obj, open(path, "w"), indent=1)
    return obj
