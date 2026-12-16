"""
ir3cx/models.py -- IR3C backbones for the architecture study.

Every variant is an `IR1ResidualUNet` (the audited IR3C wrapper, copied into ir3cx.orig) whose
`.unet` backbone is swapped. The wrapper is NOT modified, so all of the following are shared
by construction across variants:

    raw        = head(unet(x6))                      head: Conv3d(1,1,1x1x1), ZERO-initialised
    delta      = residual_scale * tanh(raw)          residual_scale = 0.5848854780197144 (buffer)
    x_preclip  = x0 + missing * delta
    x          = clip(x_preclip, 0, 1);  x[acquired] = x_sparse[acquired]   (inference)

Variants
--------
original    MONAI UNet, channels (32,64,128,256), strides (2,2,2), num_res_units=2,
            instance norm, PReLU -- the audited IR3 checkpoint architecture.
depthwise   the SAME MONAI module tree with every spatial Conv3d (kernel > 1) replaced by
            depthwise Conv3d(C_in, C_in, k, stride, padding, dilation, groups=C_in, bias=False)
            -> pointwise Conv3d(C_in, C_out, 1, bias=<original bias flag>). No activation or
            norm between the two. ConvTranspose3d, the existing 1x1x1 projection and the head
            are untouched. Norm/activation (MONAI ADN) placement is unchanged because the
            replacement happens inside MONAI's `Convolution.conv` slot.
nnunet      dynamic_network_architectures.PlainConvUNet, topology from nnU-Net's own
            `get_pool_and_conv_props` on training-only statistics (see nnunet_plan.py);
            num_classes=1 continuous output, deep supervision OFF, no softmax/argmax.
simplified  defined after Stage A (see simplify.py); physical removal, not a runtime mask.

Padding: whole-volume replicate padding to a multiple of `pad_multiple` (8 for the original
3-level U-Net, = the audited `ir2_components.MULT`; the product of strides for others).
"""
from __future__ import annotations

import copy
import json
import os

import torch
import torch.nn as nn

from ir3cx.orig.image_residual.model import IR1ResidualUNet

ORIGINAL_ARCH = dict(spatial_dims=3, in_channels=6, out_channels=1, channels=[32, 64, 128, 256],
                     strides=[2, 2, 2], num_res_units=2, norm="instance", act="PRELU", dropout=0.0)
RESIDUAL_SCALE = 0.5848854780197144
SUITE = "/path/to/IR3C/IR3C_Brats_Architecture_XAI_MI_V2"


# --------------------------------------------------------------------------- #
#  depthwise-separable conversion
# --------------------------------------------------------------------------- #
class DepthwiseSeparableConv3d(nn.Module):
    """depthwise spatial conv (groups=C_in, multiplier 1, no bias) -> pointwise 1x1x1 mixing.
    The original layer's bias (if any) is carried by the pointwise conv, so the composite has
    the same affine form as the layer it replaces."""

    def __init__(self, ref: nn.Conv3d):
        super().__init__()
        cin, cout = ref.in_channels, ref.out_channels
        self.depthwise = nn.Conv3d(cin, cin, ref.kernel_size, stride=ref.stride, padding=ref.padding,
                                   dilation=ref.dilation, groups=cin, bias=False,
                                   padding_mode=ref.padding_mode)
        self.pointwise = nn.Conv3d(cin, cout, 1, bias=ref.bias is not None)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


def to_depthwise(unet: nn.Module):
    """In-place replacement of every spatial nn.Conv3d (any kernel dim > 1) in `unet`.
    Returns the list of replaced layers with their geometry, for the audit."""
    replaced = []
    for name, mod in list(unet.named_modules()):
        for cname, child in list(mod.named_children()):
            if type(child) is nn.Conv3d and any(k > 1 for k in child.kernel_size):
                assert child.groups == 1, f"{name}.{cname} already grouped"
                setattr(mod, cname, DepthwiseSeparableConv3d(child))
                replaced.append(dict(layer=f"{name}.{cname}".lstrip("."), cin=child.in_channels,
                                     cout=child.out_channels, k=list(child.kernel_size),
                                     stride=list(child.stride), padding=list(child.padding),
                                     dilation=list(child.dilation), bias=child.bias is not None))
    return replaced


# --------------------------------------------------------------------------- #
#  nnU-Net-configured backbone
# --------------------------------------------------------------------------- #
def nnunet_backbone(plan: dict):
    """PlainConvUNet with deep supervision OFF. Its decoder then evaluates only the LAST
    1x1x1 output conv; the lower-resolution deep-supervision output convs (seg_layers[:-1])
    are dead parameters, so they are replaced by Identity (never called) to keep parameter
    counts and weight decay honest. Verified by the gradient-flow gate."""
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    a = plan["arch_kwargs"]
    net = _plain(PlainConvUNet, a)
    for i in range(len(net.decoder.seg_layers) - 1):
        net.decoder.seg_layers[i] = nn.Identity()
    return net


def _plain(PlainConvUNet, a):
    return PlainConvUNet(
        input_channels=6, n_stages=a["n_stages"], features_per_stage=a["features_per_stage"],
        conv_op=nn.Conv3d, kernel_sizes=a["kernel_sizes"], strides=a["strides"],
        n_conv_per_stage=a["n_conv_per_stage"], num_classes=1,
        n_conv_per_stage_decoder=a["n_conv_per_stage_decoder"], conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
        dropout_op=None, dropout_op_kwargs=None, nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True}, deep_supervision=False)


def load_nnunet_plan():
    return json.load(open(os.path.join(SUITE, "configs", "nnunet_plan.json")))


# --------------------------------------------------------------------------- #
#  factory
# --------------------------------------------------------------------------- #
def build(variant: str, residual_scale: float = RESIDUAL_SCALE, spec: dict | None = None):
    """Return an IR1ResidualUNet-compatible model with `.variant`, `.pad_multiple` and
    `.arch` set. The head is zero-initialised by the wrapper for every variant."""
    m = IR1ResidualUNet(residual_scale, copy.deepcopy(ORIGINAL_ARCH))
    m.variant = variant
    m.pad_multiple = 8
    m.replaced_layers = []
    if variant == "original":
        pass
    elif variant == "depthwise":
        m.replaced_layers = to_depthwise(m.unet)
        m.arch = dict(m.arch, conv="depthwise_separable(dw groups=C_in, no bias)->pw 1x1x1",
                      n_replaced=len(m.replaced_layers))
    elif variant == "nnunet":
        plan = spec or load_nnunet_plan()
        m.unet = nnunet_backbone(plan)
        mult = [1, 1, 1]
        for s in plan["arch_kwargs"]["strides"]:
            mult = [a * b for a, b in zip(mult, s)]
        m.pad_multiple = tuple(int(v) for v in mult)          # per axis (D, H, W)
        m.arch = dict(backbone="nnunet_PlainConvUNet", plan_sha256=plan.get("sha256"),
                      **{k: plan["arch_kwargs"][k] for k in ("n_stages", "features_per_stage",
                                                            "kernel_sizes", "strides")})
    elif variant == "simplified":
        from ir3cx import simplify
        m = simplify.build_simplified(residual_scale, spec)
    else:
        raise ValueError(variant)
    # the head must be zero at init whatever the backbone (audited convention)
    assert float(m.head.weight.abs().sum() + m.head.bias.abs().sum()) == 0.0
    return m


def param_counts(m):
    tot = sum(p.numel() for p in m.parameters())
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return dict(total=int(tot), trainable=int(tr), buffers=int(sum(b.numel() for b in m.buffers())))
