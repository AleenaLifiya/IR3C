"""
ir3c_ablations_v2/composition.py
================================
The Ablation-A composition variants: the ONE thing that differs between arms.

`image_residual/model.py` and `ir2_components.py` are PROTECTED and are not edited. The two
functions that hard-code IR3C's composition --

    ir2_components.forward_padded        (training)
    ir3c_ablation1.components_ablation1.reconstruct_x0   (inference)

-- are reproduced here with the composition parameterised and NOTHING else changed: the
same replicate padding to a multiple of 8, the same crop back, the same missing-mask
gating, the same [0,1] clip, the same bit-exact hard copy of acquired slices at inference,
and the same input-channel builder (the ORIGINAL `ir2_components.build_channels_ir2` and
`build_patch_ir2` objects, imported not copied).

`test_composition_identity.py` asserts that the `A0_ir3c` path here is bit-identical to the
protected originals, which is what makes "only the composition changed" checkable rather
than asserted.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ir2_components as C                          # protected, read-only
from image_residual import model as IRM             # protected, read-only

from .arms import ARMS


def composition_of(arm):
    """The composition spec for ANY arm, across ablations A, B and C.

    Only Ablation A varies the composition. Ablation B changes the objective and Ablation C
    changes the training mask distribution or the input channels -- both keep IR3C's
    composition exactly, so they resolve to the control's spec. Resolving here (rather than
    indexing the A-only registry) is what lets one trainer serve all three.
    """
    if arm in ARMS:
        return ARMS[arm]
    from . import arms as _A
    for key in ("B", "C"):
        ab = getattr(_A, "ALL_ABLATIONS", {}).get(key)
        if ab and arm in ab["arms"]:
            return ARMS[_A.CONTROL]          # IR3C's own composition, unchanged
    raise KeyError(f"unknown arm {arm!r}")


# --------------------------------------------------------------------------- build
def build_arm_model(arm, residual_scale, arch, device, shared_state=None,
                    head_seed=42):
    """Build the arm's network.

    The architecture is IR3C's, unchanged, for every arm -- only the HEAD INITIALISATION
    can differ, and only for `A2_nonzero_init` and `A3_direct`. The UNet body always loads
    the shared seed-42 initialisation bit-identically, which is what keeps the arms
    comparable and is checked by a preflight gate.
    """
    spec = composition_of(arm)
    model = IRM.build_ir1(float(residual_scale), arch=arch).to(device)
    if shared_state is not None:
        model.load_state_dict(shared_state)
    if spec["head_init"] == "default":
        # PyTorch's default Conv3d init (Kaiming uniform), from a DEDICATED generator so
        # it cannot consume or perturb the stream any other arm uses.
        g = torch.Generator(device="cpu").manual_seed(int(head_seed))
        w = torch.empty_like(model.head.weight, device="cpu")
        b = torch.empty_like(model.head.bias, device="cpu")
        nn.init.kaiming_uniform_(w, a=5 ** 0.5, generator=g)
        fan_in = model.head.weight.shape[1]
        for k in model.head.weight.shape[2:]:
            fan_in *= k
        bound = 1.0 / (fan_in ** 0.5) if fan_in > 0 else 0.0
        nn.init.uniform_(b, -bound, bound, generator=g)
        with torch.no_grad():
            model.head.weight.copy_(w.to(model.head.weight.device))
            model.head.bias.copy_(b.to(model.head.bias.device))
    return model


def body_state(state_dict):
    """The UNet body only (everything except the 1x1x1 head), for the sha comparison."""
    return {k: v for k, v in state_dict.items() if not k.startswith("head.")}


# --------------------------------------------------------------------------- compose
def compose(arm, model, raw, x0, missing, clip=True):
    """Turn the network's raw output into (x_pred, delta) under the arm's rules.

    Returns delta as the quantity the 0.001*mean|delta| objective term consumes. For the
    unanchored arm that is the IMPLIED residual x_pred - x0, so the objective keeps the
    same functional form across every arm (IR3C_ablations_V2.md §3.2).
    """
    spec = composition_of(arm)
    if spec["bound"] == "tanh":
        d = model.residual_scale * torch.tanh(raw)
    else:
        d = raw
    if spec["anchor"]:
        x = x0 + missing * d
        if clip:
            x = torch.clamp(x, 0.0, 1.0)
        return x, d
    x = torch.clamp(raw, 0.0, 1.0) if clip else raw
    return x, (x - x0)


def forward_padded_arm(arm, model, x6, x0, missing, clip=True):
    """`ir2_components.forward_padded` with the composition parameterised.

    Padding, cropping and the [0,1] clip are byte-for-byte the original's; training must
    pad exactly the way inference does because `norm='instance'` computes its statistics
    over whatever extent it is given.
    """
    pads = []
    for n in (x6.shape[-1], x6.shape[-2], x6.shape[-3]):
        pads += [0, (-n) % C.MULT]
    padded = F.pad(x6, pads, mode="replicate") if any(pads) else x6
    raw = model.raw(padded)
    raw = raw[..., :x6.shape[-3], :x6.shape[-2], :x6.shape[-1]].contiguous()
    return compose(arm, model, raw, x0, missing, clip=clip)


@torch.inference_mode()
def reconstruct_arm(arm, model, vol_hw_d, ret, D, device, return_delta=True):
    """Whole-volume inference, arm-parameterised.

    Identical to `ir3c_ablation1.components_ablation1.reconstruct_x0(kind='linear')` except
    for the composition. `hardcopy=True` for EVERY arm including `A3_direct`, so the
    acquired slices are identical across arms and the only difference is the predicted
    missing slices.
    """
    model.eval()
    x6, x_0, missing_hw_d = C.build_channels_ir2(vol_hw_d, ret, D)
    x6_t = torch.from_numpy(x6)[None].to(device)
    pads = []
    for n in (x6_t.shape[-1], x6_t.shape[-2], x6_t.shape[-3]):
        pads += [0, (-n) % C.MULT]
    padded = F.pad(x6_t, pads, mode="replicate") if any(pads) else x6_t
    raw = model.raw(padded)[..., :D, :vol_hw_d.shape[0], :vol_hw_d.shape[1]]
    raw_np = raw[0, 0].float().cpu().numpy()
    raw_hw_d = np.moveaxis(raw_np, 0, 2).astype(np.float32)
    del raw, x6_t, padded
    if device == "cuda":
        torch.cuda.empty_cache()

    spec = composition_of(arm)
    s = float(model.residual_scale.item())
    if spec["bound"] == "tanh":
        d_hw_d = (s * np.tanh(raw_hw_d)).astype(np.float32)
    else:
        d_hw_d = raw_hw_d.astype(np.float32)

    known = np.zeros(D, bool)
    for r in ret:
        known[int(r)] = True

    if spec["anchor"]:
        d_hw_d = d_hw_d * missing_hw_d
        x = np.clip(x_0 + d_hw_d, 0.0, 1.0).astype(np.float32)
    else:
        x = np.clip(raw_hw_d, 0.0, 1.0).astype(np.float32)
        d_hw_d = (x - x_0).astype(np.float32) * missing_hw_d
    x[:, :, known] = vol_hw_d[:, :, known]          # exact hard copy, EVERY arm
    meta = dict(inference="ir2_full_volume", arm=str(arm),
                anchor=bool(spec["anchor"]), bound=str(spec["bound"]),
                head_init=str(spec["head_init"]), hardcopy=True)
    return x, x_0.astype(np.float32), (d_hw_d if return_delta else None), meta


def residual_stats(x, x0, delta, gt, ret, D, residual_scale=0.5848854780197144):
    """The §20 residual-behaviour quantities, on missing slices only."""
    keep = set(int(z) for z in np.asarray(ret).ravel())
    miss = np.asarray([z for z in range(int(D)) if z not in keep], dtype=int)
    if miss.size == 0:
        return {}
    g = gt[:, :, miss]
    brain = g > 0
    d = np.abs(delta[:, :, miss])
    e0 = np.abs(x0[:, :, miss] - g)
    e1 = np.abs(x[:, :, miss] - g)
    den = float(e0[brain].mean()) if brain.any() else float("nan")
    return dict(
        mean_abs_residual_missing=float(d.mean()),
        mean_abs_residual_missing_brain=float(d[brain].mean()) if brain.any() else float("nan"),
        mean_abs_x0_error_missing_brain=den,
        mean_abs_final_error_missing_brain=float(e1[brain].mean()) if brain.any() else float("nan"),
        residual_to_x0_error_ratio=(float(d[brain].mean()) / den)
        if (brain.any() and den > 0) else float("nan"),
        max_abs_residual_missing=float(d.max()),
        frac_tanh_saturated=float((d > 0.99 * float(residual_scale)).mean()))
