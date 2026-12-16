"""
ir3c_ablation1/components_ablation1.py
======================================
The x0-parameterised inference path.

`ir2_components.reconstruct_ir2` is the base IR3 inference function. Its body is unchanged
here EXCEPT for one line -- the one that builds the interpolant -- because that line is the
experimental variable. Every other operation (replicate padding to a multiple of 8, the
cropped-back forward, the bounded residual `s*tanh`, masking the residual to missing slices,
the [0,1] clip, and the bit-exact hard copy of acquired slices) is reproduced verbatim, and
the loss / channel builders / `forward_padded` used in training are the ORIGINAL code objects
imported from `ir2_components`.

A regression test (`tests/test_ir3c_ablation1.py`) asserts that
`reconstruct_x0(..., kind="linear")` is bit-identical to
`ir2_components.reconstruct_ir2(...)` for the same model and mask, which is what makes the
"only x0 changed" claim checkable rather than asserted.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F

import ir2_components as C                     # read-only: MULT, profiles_log, loss, ...
from image_residual import inputs as IN         # read-only
from . import interpolants as ITP


def build_channels_x0(vol_hw_d, ret, D, kind):
    """IR2 six-channel input over a whole volume, with x0 from `kind`.

    Delegates to the ORIGINAL `ir2_components.build_channels_ir2`, which already takes the
    interpolant as an argument -- so the channel order, the log-scaled positional profiles
    and the dtypes cannot drift from the base implementation.
    """
    x0 = ITP.build_x0(vol_hw_d, ret, kind, D)
    return C.build_channels_ir2(vol_hw_d, ret, D, x_linear=x0)


@torch.inference_mode()
def reconstruct_x0(model, vol_hw_d, ret, D, device, kind, return_delta=True):
    """Whole-volume inference, identical to `ir2_components.reconstruct_ir2` except that x0
    is `kind` instead of hard-coded linear.

    Returns (x, x0, delta_hw_d, meta) exactly as the base function does.
    """
    model.eval()
    x6, x_0, missing_hw_d = build_channels_x0(vol_hw_d, ret, D, kind)
    x6_t = torch.from_numpy(x6)[None].to(device)
    pads = []
    for n in (x6_t.shape[-1], x6_t.shape[-2], x6_t.shape[-3]):
        pads += [0, (-n) % C.MULT]
    padded = F.pad(x6_t, pads, mode="replicate") if any(pads) else x6_t
    raw = model.raw(padded)[..., :D, :vol_hw_d.shape[0], :vol_hw_d.shape[1]]
    delta = (model.residual_scale * torch.tanh(raw))[0, 0].float().cpu().numpy()
    delta_hw_d = np.moveaxis(delta, 0, 2).astype(np.float32)
    delta_hw_d = delta_hw_d * missing_hw_d
    del raw, x6_t, padded
    if device == "cuda":
        torch.cuda.empty_cache()
    known = np.zeros(D, bool)
    for r in ret:
        known[int(r)] = True
    x = np.clip(x_0 + delta_hw_d, 0.0, 1.0).astype(np.float32)
    x[:, :, known] = vol_hw_d[:, :, known]          # exact hard copy
    meta = dict(inference="ir2_full_volume", initial_interpolation=str(kind))
    return x, x_0.astype(np.float32), (delta_hw_d if return_delta else None), meta


def residual_stats(x, x0, delta, gt, ret, D):
    """SS20 residual behaviour, on missing slices only. No new metric families: these are
    plain means of |delta| and of the x0 error, so 'did the model have to work harder from a
    worse start?' is answerable without inventing anything."""
    miss = np.asarray(sorted(int(z) for z in range(D) if not np.isin(z, np.asarray(ret))), dtype=int)
    if miss.size == 0:
        return {}
    g = gt[:, :, miss]; brain = g > 0
    d = np.abs(delta[:, :, miss]); e0 = np.abs(x0[:, :, miss] - g); e1 = np.abs(x[:, :, miss] - g)
    den = float(e0[brain].mean()) if brain.any() else float("nan")
    return dict(
        mean_abs_residual_missing=float(d.mean()),
        mean_abs_residual_missing_brain=float(d[brain].mean()) if brain.any() else float("nan"),
        mean_abs_x0_error_missing_brain=den,
        mean_abs_final_error_missing_brain=float(e1[brain].mean()) if brain.any() else float("nan"),
        residual_to_x0_error_ratio=(float(d[brain].mean()) / den) if (brain.any() and den > 0) else float("nan"),
        max_abs_residual_missing=float(d.max()),
        frac_tanh_saturated=float((d > 0.99 * float(np.asarray(0.5848854780197144))).mean()))
