"""
ir3c_v2/model_specs.py
======================
One place that knows, for each deep-learning reconstruction model in the BraTS comparison:

  * which checkpoint the main comparative evaluation reports;
  * how to build and load the network;
  * what its smallest repeatable INFERENCE UNIT is (the tensor the pipeline actually feeds
    the network), and how to construct one;
  * how many such units a full 240x240x153 volume costs at a given (R, family);
  * how to reconstruct a full volume through the *unmodified* adapter.

Nothing here re-implements a method. Every network, every reconstruction function and every
inference hyper-parameter is imported read-only from `comparisons/` or
`IR3C_more_comparisons/comparisons_more/`.

The models do NOT share one input representation:

    IR3C     one 3-D forward over the whole replicate-padded volume   (1,6,160,240,240)
    I3Net    a sliding window of `lr_slice_patch` acquired slices     (1,256,256,4)
    ArSSR    an RDN encoder over a z-tile + a coordinate decoder      (1,1,Kt,240,240) + (n,HW,3)
    DCSRN    a 64^3 patch (upstream granularity) or a whole volume    (1,1,64,64,64)
    SAINT    an MSR chunk of in-plane lines, then a per-slice RFN     (16,3,240,K) / (1,2,240,240)

so a single common patch shape is impossible without feeding some model an input its
architecture rejects. Each unit is therefore profiled at its own valid setting and the
difference is disclosed, exactly as the brief requires; the common ground for the models is
the measured FULL-VOLUME runtime on identical test volumes.
"""
from __future__ import annotations
import contextlib
import json
import os

import numpy as np
import torch

from .v2paths import CKPT, IR3C_RUN, MORE_DIR, PROJECT  # noqa: F401  (sys.path bootstrap)

import image_residual as IR                                   # noqa: E402
import ir2_components as C                                    # noqa: E402
from comparisons import protocol as P                         # noqa: E402
from comparisons import i3net_adapter as I3                   # noqa: E402
from comparisons import arssr_adapter as AR                   # noqa: E402

import sys                                                    # noqa: E402
if MORE_DIR not in sys.path:
    sys.path.insert(0, MORE_DIR)
from comparisons_more import saint_adapter as SA              # noqa: E402
from comparisons_more import dcsrn_adapter as DC              # noqa: E402

D = P.DEPTH                     # 153
HW = P.IN_PLANE                 # 240
SEED = 42

DCSRN_MODE = {int(k.split("_x")[1]): v["chosen_mode"]
              for k, v in json.load(open(os.path.join(
                  MORE_DIR, "metrics", "dcsrn_inference_mode.json"))).items()}
SAINT_CHUNK = 16                # configs/ir3c_more.yaml saint.inference.chunk
ARSSR_ZCHUNK, ARSSR_ZMARGIN, ARSSR_SLICE_BATCH = 16, 8, 4
I3NET_LR_SLICE_PATCH, I3NET_WINDOW_BATCH = 4, 4


# --------------------------------------------------------------------------- loaders
def load_ir3c(device="cuda"):
    ck = torch.load(CKPT["IR3C"], map_location="cpu", weights_only=False)
    m = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def load_i3net(R, device="cuda"):
    ck = torch.load(CKPT[f"I3Net_x{R}"], map_location="cpu", weights_only=False)
    m, _ = I3.build_model(int(R), I3NET_LR_SLICE_PATCH, device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def load_arssr(device="cuda"):
    ck = torch.load(CKPT["ArSSR"], map_location="cpu", weights_only=False)
    m = AR.build_model(device, AR.ENCODER_NAME, AR.FEATURE_DIM, AR.DECODER_DEPTH,
                       AR.DECODER_WIDTH)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def load_dcsrn(R, device="cuda"):
    ck = torch.load(CKPT[f"DCSRN_x{R}"], map_location="cpu", weights_only=False)
    m = DC.build_model(device, seed=SEED)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def load_saint(stage=2, device="cuda"):
    key = "SAINT_rfn" if int(stage) == 2 else "SAINT_msr"
    ck = torch.load(CKPT[key], map_location="cpu", weights_only=False)
    m, _ = SA.build_model(device, stage=int(stage))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    m.stage = int(stage)
    return m


# --------------------------------------------------------------------------- units
def ir3c_unit(device="cuda", H=HW, W=HW, Dz=D):
    """One IR3C forward: the six-channel volume, replicate-padded to a multiple of 8."""
    import torch.nn.functional as F
    x = torch.zeros(1, 6, Dz, H, W, device=device)
    pads = []
    for n in (x.shape[-1], x.shape[-2], x.shape[-3]):
        pads += [0, (-n) % C.MULT]
    if any(pads):
        x = F.pad(x, pads, mode="replicate")
    return x


def i3net_unit(device="cuda", n_lr=I3NET_LR_SLICE_PATCH):
    """One sliding window of `n_lr` acquired slices at the architecture's 256x256 extent."""
    return torch.zeros(1, 256, 256, int(n_lr), device=device)


def arssr_encoder_unit(K_tile, device="cuda", H=HW, W=HW):
    return torch.zeros(1, 1, int(K_tile), H, W, device=device)


def arssr_decoder_unit(n_slices, device="cuda", H=HW, W=HW, feat_dim=AR.FEATURE_DIM):
    """One coordinate-decoder query batch: `n_slices` HR slices x H*W coordinates."""
    feat = torch.zeros(int(n_slices), feat_dim, H, W, device=device)
    xyz = torch.zeros(int(n_slices), H * W, 3, device=device)
    return feat, xyz


def dcsrn_unit(device="cuda", roi=DC.PATCH):
    return torch.zeros(1, 1, int(roi), int(roi), int(roi), device=device)


def saint_msr_unit(K, device="cuda", chunk=SAINT_CHUNK, W=HW):
    """One `marginal_inference` chunk: `chunk` in-plane lines, each (3, W, K)."""
    return torch.zeros(int(chunk), 3, int(W), int(K), device=device)


def saint_rfn_unit(device="cuda", H=HW, W=HW):
    return torch.zeros(1, 2, H, W, device=device)


# --------------------------------------------------------------------------- unit counts
def units_per_volume(model, R, K, Dz=D, H=HW, W=HW):
    """How many inference units the REAL pipeline executes for one volume."""
    R, K = int(R), int(K)
    if model == "IR3C":
        return dict(forward=1)
    if model == "I3Net":
        return dict(window=max(0, K - I3NET_LR_SLICE_PATCH + 1))
    if model == "ArSSR":
        n_tiles = int(np.ceil(K / ARSSR_ZCHUNK))
        return dict(encoder_tile=n_tiles,
                    decoder_batch=int(np.ceil(Dz / ARSSR_SLICE_BATCH)),
                    decoder_slices=Dz)
    if model == "DCSRN":
        mode = DCSRN_MODE.get(R, "tiled64")
        if mode == "whole_volume":
            return dict(whole_volume_forward=1, mode=mode)
        roi, ov = DC.PATCH, 0.25
        step = roi * (1 - ov)
        n = 1
        for n_dim in (Dz, H, W):
            n *= max(1, int(np.ceil((n_dim - roi) / step)) + 1)
        return dict(patch64=int(n), mode=mode)
    if model == "SAINT":
        return dict(msr_chunk=2 * int(np.ceil(H / SAINT_CHUNK)), rfn_slice=Dz)
    raise KeyError(model)


# --------------------------------------------------------------------------- full volume
@contextlib.contextmanager
def _noop():
    yield


def full_volume_fn(model, R, net, device="cuda"):
    """Return `f(gt_hw_d, ret) -> reconstruction`, using the UNMODIFIED adapter."""
    R = int(R)
    if model == "IR3C":
        from ir3c_ablation1 import components_ablation1 as CA

        def f(gt, ret):
            x, _, _, _ = CA.reconstruct_x0(net, gt, ret, D, device, "linear")
            return x
        return f
    if model == "I3Net":
        return lambda gt, ret: I3.reconstruct(net, gt, ret, R, D, device,
                                              I3NET_LR_SLICE_PATCH, I3NET_WINDOW_BATCH)
    if model == "ArSSR":
        return lambda gt, ret: AR.reconstruct(net, gt, ret, D, device, ARSSR_ZCHUNK,
                                              ARSSR_ZMARGIN, ARSSR_SLICE_BATCH)
    if model == "DCSRN":
        mode = DCSRN_MODE.get(R, "tiled64")
        return lambda gt, ret: DC.reconstruct(net, gt, ret, R, D, device, mode=mode)
    if model == "SAINT":
        return lambda gt, ret: SA.reconstruct(net, gt, ret, R, D, device, stage=2,
                                              chunk=SAINT_CHUNK)
    raise KeyError(model)


# --------------------------------------------------------------------------- disclosure
UNIT_DOC = {
    "IR3C": ("one 3-D forward over the whole replicate-padded six-channel volume; IR3C uses "
             "NO sliding window, so one unit == one volume"),
    "I3Net": ("one sliding window of 4 consecutive ACQUIRED slices at the architecture's "
              "mandatory 256x256 in-plane extent; windows overlap and are averaged"),
    "ArSSR": ("two separable units: (a) the RDN encoder on one z-tile of 16 acquired slices "
              "(+8-slice margin), (b) the coordinate decoder on a batch of 4 HR slices x "
              "240x240 query coordinates"),
    "DCSRN": ("one 64^3 patch (upstream NII2NPY granularity) for the tiled mode, or one "
              "whole-volume forward for the whole_volume mode; the mode actually reported "
              "per scale is read from IR3C_more_comparisons/metrics/dcsrn_inference_mode.json"),
    "SAINT": ("two separable units: (a) one MSR `marginal_inference` chunk of 16 in-plane "
              "lines, each a (3, 240, K) 2-D image, (b) one RFN fusion forward on a single "
              "(2, 240, 240) slice"),
}

CHECKPOINT_OF = {
    "IR3C": CKPT["IR3C"],
    "I3Net_x2": CKPT["I3Net_x2"], "I3Net_x4": CKPT["I3Net_x4"], "I3Net_x8": CKPT["I3Net_x8"],
    "ArSSR": CKPT["ArSSR"],
    "DCSRN_x2": CKPT["DCSRN_x2"], "DCSRN_x4": CKPT["DCSRN_x4"], "DCSRN_x8": CKPT["DCSRN_x8"],
    "SAINT_msr": CKPT["SAINT_msr"], "SAINT_rfn": CKPT["SAINT_rfn"],
}
