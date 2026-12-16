"""
ir1_corrected_inference.py
==========================
CORRECTED IR1 inference (Phase A finding A2).

The original IR1 inference path tiles the volume with
`monai.inferers.sliding_window_inference(roi=(64,128,128), overlap=0.25, mode="gaussian")`.
The network uses `norm="instance"`, and instance normalization computes its statistics over
**each tile's own spatial extent**. A tile therefore sees different mean/variance from the
full volume, so the tiled prediction is not the prediction the network would have made on
the whole volume — and, measured on the trained IR1 checkpoint, tiling costs real SSIM
(`sliding_window_inference_audit.csv`).

The correction is to run the network on the WHOLE volume in a single window. A MONAI U-Net
with three stride-2 levels requires every spatial dimension to be divisible by 8; D=153 is
not, so the input is replicate-padded up to the next multiple of 8 and the raw output is
cropped back. Measured peak memory for a 153x240x240 volume is ~0.9 GB and it is *faster*
than tiling, so there is no reason to tile at inference time.

This module is NEW code. `image_residual/inference.py` and the completed IR1 run are left
untouched; the original tiled result stays on record as the "original inference" arm.
"""
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn.functional as F

import image_residual as IR

MULT = 8          # 2 ** len(strides) for the IR1 U-Net


@torch.inference_mode()
def raw_direct(model, x6_t):
    """Whole-volume raw network output with replicate padding to a multiple of 8."""
    pads = []
    for n in (x6_t.shape[-1], x6_t.shape[-2], x6_t.shape[-3]):
        pads += [0, (-n) % MULT]
    padded = F.pad(x6_t, pads, mode="replicate") if any(pads) else x6_t
    raw = model.raw(padded)
    return raw[..., :x6_t.shape[-3], :x6_t.shape[-2], :x6_t.shape[-1]].contiguous()


@torch.inference_mode()
def reconstruct_volume_direct(model, vol_hw_d, ret, D, device):
    """Corrected replacement for `image_residual.inference.reconstruct_volume`.

    Identical composition — only the way the raw field is produced changes:

        delta_pred    = residual_scale * tanh(raw_direct(x6))
        x_pred        = clip(x_linear + missing_mask * delta_pred, 0, 1)
        x_pred[known] = x_sparse[known]

    Returns (x_pred_hw_d, x_linear_hw_d, delta_hw_d, info).
    """
    model.eval()
    x6, x_lin, known_hw_d, missing_hw_d = IR.inputs.build_input_channels(vol_hw_d, ret, D)
    x6_t = torch.from_numpy(x6)[None].to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    raw = raw_direct(model, x6_t)
    delta = model.residual_scale * torch.tanh(raw)
    dt = time.time() - t0
    peak = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else float("nan")

    miss_t = torch.from_numpy(np.moveaxis(missing_hw_d, 2, 0))[None, None].to(device)
    delta_hw_d = np.moveaxis((miss_t * delta)[0, 0].cpu().numpy(), 0, 2).astype(np.float32)
    del raw, delta, miss_t, x6_t
    if device == "cuda":
        torch.cuda.empty_cache()

    known = np.zeros(D, bool)
    for r in ret:
        known[int(r)] = True
    x = np.clip(x_lin + delta_hw_d, 0.0, 1.0).astype(np.float32)
    x[:, :, known] = vol_hw_d[:, :, known]
    return (x, x_lin.astype(np.float32), delta_hw_d,
            dict(runtime_s=dt, peak_gb=peak, inference="direct_full_volume_replicate_padded",
                 pad_to_multiple=MULT))
