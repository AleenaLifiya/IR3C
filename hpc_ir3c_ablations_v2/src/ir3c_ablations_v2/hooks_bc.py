"""
ir3c_ablations_v2/hooks_bc.py
=============================
The Ablation-B (loss) and Ablation-C (sampling / channels) hooks.

`image_residual/losses.py` and `ir2_components.py` are PROTECTED and are not edited. Two of
the five objective weights are already parameters of `ir2_components.ir2_loss`
(`lambda_structure`, `w_background`); the other two are module constants
(`losses.GRAD_W = 0.05`, `losses.RESID_W = 0.001`). Ablation B3 needs `grad_weight` to be a
variable, so this module reproduces `ir2_loss` with that weight parameterised and NOTHING
else changed -- same terms, same order, same `CHARB_EPS`, same fp32 SSIM outside autocast,
and the same original `LOSS.*` and `SL.structure_loss` code objects for every term.

Ablation C changes what the network sees rather than what it optimises:

  C1_uniform_only    `uniform_prob = 1.0` in the training mask draw. One argument of the
                     ORIGINAL `ir2_components.sample_mask_weighted`, so nothing is copied.
  C2_no_positional   input channels 2-5 zeroed in BOTH the training patch builder and the
                     inference channel builder. Zeroing, not resizing: the first convolution
                     computes w*0 = 0, so it is mathematically identical to removing the
                     channels, while `in_channels=6` keeps the SHARED INITIALISATION loading
                     bit-identically and every other arm comparable. A genuine 2-channel
                     model would need a different first-layer init and would break the
                     shared-init protocol.

`assert_c2_zeroed` is the gate the spec demands: channels 2-5 must be exactly zero in a
sampled TRAINING batch *and* in a sampled INFERENCE volume. A channel zeroed at train but
not at test is the obvious way to get this silently wrong.
"""
from __future__ import annotations

import numpy as np
import torch

import ir2_components as C                       # protected, read-only
import ir1b1_structure_loss as SL                # protected, read-only
from image_residual import losses as LOSS        # protected, read-only

POSITIONAL_CHANNELS = (2, 3, 4, 5)


# ------------------------------------------------------------------ Ablation B
def ir2_loss_weighted(x_pred, delta, gt, missing_mask, brain_mask,
                      lambda_structure, w_background, grad_weight=LOSS.GRAD_W,
                      residual_weight=LOSS.RESID_W):
    """`ir2_components.ir2_loss` with `grad_weight` and `residual_weight` parameterised.

    Reproduced rather than imported ONLY because those two are module constants in a
    protected file. Every term is the original code object:

        total = charbonnier(missing AND brain)
              + w_background   * charbonnier(missing AND NOT brain)
              + lambda_structure * (1 - SSIM(full slice))
              + grad_weight    * grad_mae(missing AND brain)
              + residual_weight * mean|delta|(missing)

    With the defaults it is bit-identical to the original; `tests/` asserts that.
    """
    region_brain = missing_mask * brain_mask
    region_bg = missing_mask * (1.0 - brain_mask)
    ch = LOSS.charbonnier(x_pred, gt, region_brain)
    ch_bg = LOSS.charbonnier(x_pred, gt, region_bg)
    gm = LOSS.grad_mae(x_pred, gt, region_brain)
    rm = LOSS.residual_magnitude(delta, missing_mask)
    with torch.cuda.amp.autocast(enabled=False):
        st, n_valid = SL.structure_loss(x_pred.float(), gt.float(), missing_mask.float(),
                                        brain_mask.float())
    total = (ch + w_background * ch_bg + lambda_structure * st
             + grad_weight * gm + residual_weight * rm)
    terms = dict(charbonnier=float(ch.detach()), charbonnier_bg=float(ch_bg.detach()),
                 structure=float(st.detach()), grad_mae=float(gm.detach()),
                 residual_magnitude=float(rm.detach()),
                 lambda_structure=float(lambda_structure),
                 w_background=float(w_background), grad_weight=float(grad_weight),
                 residual_weight=float(residual_weight),
                 ssim_valid_slices=int(n_valid), total=float(total.detach()))
    return total, terms


def assert_loss_identity_at_defaults(device="cpu", seed=0, atol=0.0):
    """`ir2_loss_weighted` at IR3C's weights == the protected `ir2_loss`, exactly."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    shp = (1, 1, 8, 32, 32)
    x = torch.rand(shp, generator=g).to(device)
    gt = torch.rand(shp, generator=g).to(device)
    d = torch.rand(shp, generator=g).to(device) * 0.1
    m = (torch.rand(shp, generator=g) > 0.5).float().to(device)
    b = (gt > 0.4).float()
    a, ta = C.ir2_loss(x, d, gt, m, b, 0.10, 0.30)
    e, te = ir2_loss_weighted(x, d, gt, m, b, 0.10, 0.30)
    diff = float((a - e).abs().max())
    ok = diff <= atol
    return dict(passed=bool(ok), max_abs_diff=diff,
                original_total=ta["total"], wrapper_total=te["total"])


# ------------------------------------------------------------------ Ablation C
def zero_positional_np(x6):
    """Zero channels 2-5 of a (C, ...) or (B, C, ...) numpy array, out of place."""
    a = np.array(x6, copy=True)
    ax = 1 if a.ndim >= 5 else 0
    for c in POSITIONAL_CHANNELS:
        if ax == 0:
            a[c] = 0.0
        else:
            a[:, c] = 0.0
    return a


def zero_positional_torch(x6):
    """Zero channels 2-5 of a (B, C, D, H, W) tensor, out of place."""
    t = x6.clone()
    t[:, list(POSITIONAL_CHANNELS)] = 0.0
    return t


def build_patch_c2(vol, x0, profiles, D, y0, x0_off, hp, wp):
    """`ir2_components.build_patch_ir2` with channels 2-5 zeroed. The ORIGINAL builder runs
    first, so the channel order, dtypes and log-scaled profiles cannot drift."""
    out = list(C.build_patch_ir2(vol, x0, profiles, D, y0, x0_off, hp, wp))
    out[0] = zero_positional_np(out[0])
    return tuple(out)


def build_channels_c2(vol_hw_d, ret, D, x_linear=None):
    """`ir2_components.build_channels_ir2` with channels 2-5 zeroed (inference path)."""
    if x_linear is None:
        x6, x0, missing = C.build_channels_ir2(vol_hw_d, ret, D)
    else:
        x6, x0, missing = C.build_channels_ir2(vol_hw_d, ret, D, x_linear=x_linear)
    return zero_positional_np(x6), x0, missing


def assert_c2_zeroed(train_batch_x6, inference_x6):
    """The blocking gate: channels 2-5 are EXACTLY zero on both paths.

    A channel zeroed at train but not at test is the obvious way to get C2 silently wrong,
    so both are asserted together and the measured maxima are returned either way.
    """
    def _max(a, ax):
        arr = np.asarray(a)
        return float(max(np.abs(arr[c] if ax == 0 else arr[:, c]).max()
                         for c in POSITIONAL_CHANNELS))
    tr = np.asarray(train_batch_x6)
    inf = np.asarray(inference_x6)
    tr_max = _max(tr, 1 if tr.ndim >= 5 else 0)
    inf_max = _max(inf, 1 if inf.ndim >= 5 else 0)
    return dict(passed=bool(tr_max == 0.0 and inf_max == 0.0),
                train_max_abs_positional=tr_max,
                inference_max_abs_positional=inf_max,
                channels=list(POSITIONAL_CHANNELS))


def sample_mask_for_arm(D, rng, strides, stride_weights, uniform_prob):
    """The ORIGINAL `ir2_components.sample_mask_weighted`; C1 and C3 only change arguments."""
    return C.sample_mask_weighted(D, rng, list(strides), list(stride_weights),
                                  uniform_prob=float(uniform_prob))
