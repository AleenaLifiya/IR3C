"""
ir3cx/core.py -- backbone-agnostic IR3C forward/inference.

These are `ir2_components.forward_padded` and `components_ablation1.reconstruct_x0` with ONE
generalisation: the replicate-padding multiple comes from the model (`model.pad_multiple`, an
int or a per-axis (D,H,W) tuple) instead of the module constant MULT=8. For the original
architecture pad_multiple == 8, and scripts/equivalence_core.py asserts bit-identity with the
audited functions.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ir3cx.orig import ir2_components as C
from ir3cx.orig import interpolants as ITP


def _mult_dhw(model):
    m = getattr(model, "pad_multiple", C.MULT)
    return (m, m, m) if isinstance(m, int) else tuple(int(v) for v in m)


def pad_amounts(shape_dhw, mult_dhw):
    """F.pad order (W, H, D), each (0, pad_after) -- identical construction to the original."""
    pads = []
    for n, m in zip(reversed(shape_dhw), reversed(mult_dhw)):
        pads += [0, (-n) % m]
    return pads


def raw_padded(model, x6):
    D, H, W = x6.shape[-3:]
    pads = pad_amounts((D, H, W), _mult_dhw(model))
    padded = F.pad(x6, pads, mode="replicate") if any(pads) else x6
    return model.raw(padded)[..., :D, :H, :W]


def forward_padded(model, x6, x_linear, missing, clip=True):
    raw = raw_padded(model, x6).contiguous()
    d = model.residual_scale * torch.tanh(raw)
    x = x_linear + missing * d
    if clip:
        x = torch.clamp(x, 0.0, 1.0)
    return x, d


@torch.inference_mode()
def reconstruct(model, vol_hw_d, ret, D, device, kind="linear", return_raw=False):
    """Whole-volume inference. Returns (x, x0, delta_hw_d, meta); meta carries pre-clip
    diagnostics (x_preclip extrema / clip fractions) without changing the output."""
    model.eval()
    x6 = None
    x0 = ITP.build_x0(vol_hw_d, ret, kind, D)
    x6, x_0, missing_hw_d = C.build_channels_ir2(vol_hw_d, ret, D, x_linear=x0)
    x6_t = torch.from_numpy(x6)[None].to(device)
    raw = raw_padded(model, x6_t)
    delta = (model.residual_scale * torch.tanh(raw))[0, 0].float().cpu().numpy()
    delta_hw_d = np.moveaxis(delta, 0, 2).astype(np.float32) * missing_hw_d
    raw_np = np.moveaxis(raw[0, 0].float().cpu().numpy(), 0, 2) if return_raw else None
    del raw, x6_t
    known = np.zeros(D, bool)
    known[np.asarray(ret, int)] = True
    pre = (x_0 + delta_hw_d).astype(np.float32)
    x = np.clip(pre, 0.0, 1.0).astype(np.float32)
    x[:, :, known] = vol_hw_d[:, :, known]
    meta = dict(inference="ir3cx_full_volume", initial_interpolation=str(kind),
                x_preclip=pre, raw=raw_np)
    return x, x_0.astype(np.float32), delta_hw_d, meta
