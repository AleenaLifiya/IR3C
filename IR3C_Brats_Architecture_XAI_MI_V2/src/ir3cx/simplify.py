"""
ir3cx/simplify.py -- STRUCTURAL simplifications of the original MONAI U-Net backbone.

spec = {"channels": [32,64,128,256], "remove_skips": ["S1"|"S2"|"S3", ...]}

* width change: MONAI UNet built with the given `channels` (affects that level's encoder AND
  the decoder that consumes it, which is what a narrower U-Net level is);
* skip removal at level L: MONAI's `Sequential(down, SkipConnection(sub), up)` becomes
  `Sequential(down, sub, up)` and `up` is rebuilt by MONAI's own `_get_up_layer` with the
  copy's channels removed from its input -- real tensors, real parameters removed, consistent
  shapes; normalisation and residual topology are MONAI's.
A runtime zero mask is NOT used anywhere here (that is an intervention, not an architecture).
The site table is regenerated so that every role-named site still points at the right module.
"""
from __future__ import annotations

import copy

import torch.nn as nn

from ir3cx.orig.image_residual.model import IR1ResidualUNet

ORIG = dict(spatial_dims=3, in_channels=6, out_channels=1, channels=[32, 64, 128, 256],
            strides=[2, 2, 2], num_res_units=2, norm="instance", act="PRELU", dropout=0.0)
LEVEL_PATH = {"S1": "model", "S2": "model.1.submodule", "S3": "model.1.submodule.1.submodule"}


def _get(root, path):
    m = root
    for p in path.split("."):
        m = m[int(p)] if p.isdigit() else getattr(m, p)
    return m


def build_simplified(residual_scale, spec):
    spec = dict(spec or {})
    arch = copy.deepcopy(ORIG)
    arch["channels"] = list(spec.get("channels", ORIG["channels"]))
    m = IR1ResidualUNet(residual_scale, arch)
    u = m.unet
    ch = arch["channels"]
    removed = []
    # process deepest first so outer paths stay valid while editing
    for lvl in sorted(spec.get("remove_skips", []), key=lambda s: -int(s[1])):
        L = int(lvl[1])                                   # 1 = top
        seq = _get(u, LEVEL_PATH[lvl])                    # Sequential(down, SkipConnection, up)
        assert isinstance(seq[1], nn.Module) and type(seq[1]).__name__ == "SkipConnection", lvl
        c_skip = ch[L - 1]                                 # the encoder copy at this level
        up_old = seq[2]
        cin_old = _first_conv(up_old).in_channels
        is_top = (L == 1)
        outc = arch["out_channels"] if is_top else ch[L - 2]
        seq[1] = seq[1].submodule                          # drop the copy branch
        seq[2] = u._get_up_layer(cin_old - c_skip, outc, arch["strides"][L - 1], is_top)
        removed.append(dict(level=lvl, copy_channels=c_skip, up_in_before=cin_old, up_in_after=cin_old - c_skip))
    m.variant = "simplified"; m.pad_multiple = 8
    m.arch = dict(arch, remove_skips=list(spec.get("remove_skips", [])), removed=removed)
    m.replaced_layers = []
    m.site_spec = site_spec(spec)
    nn.init.zeros_(m.head.weight); nn.init.zeros_(m.head.bias)
    return m


def _first_conv(mod):
    for x in mod.modules():
        if isinstance(x, (nn.Conv3d, nn.ConvTranspose3d)):
            return x


def site_spec(spec):
    """Role-named sites for a (possibly) simplified MONAI tree."""
    rs = set(spec.get("remove_skips", []))
    ch = list(spec.get("channels", ORIG["channels"]))
    # path to each level's Sequential and to its middle element
    p1 = "model"; mid1 = "model.1" + ("" if "S1" in rs else ".submodule")
    p2 = mid1; mid2 = p2 + ".1" + ("" if "S2" in rs else ".submodule")
    p3 = mid2; mid3 = p3 + ".1" + ("" if "S3" in rs else ".submodule")
    t = {
        "E1": dict(name=f"{p1}.0", role="encoder", scale=2, skip=None),
        "E2": dict(name=f"{p2}.0", role="encoder", scale=4, skip=None),
        "E3": dict(name=f"{p3}.0", role="encoder", scale=8, skip=None),
        "B": dict(name=mid3, role="bottleneck", scale=8, skip=None),
        "D3": dict(name=f"{p3}.2", role="decoder", scale=4, skip=None),
        "D2": dict(name=f"{p2}.2", role="decoder", scale=2, skip=None),
    }
    for lvl, pth, c in (("S1", "model.1", ch[0]), ("S2", p2 + ".1", ch[1]), ("S3", p3 + ".1", ch[2])):
        if lvl not in rs:
            t[lvl] = dict(name=pth, role="skip_concat", scale={"S1": 2, "S2": 4, "S3": 8}[lvl], skip=c)
    return t


# --------------------------------------------------------------------------- MACs
def count_macs(model, input_shape=(1, 6, 160, 240, 240)):
    """Hook-based multiply-accumulate count for ONE forward of `model.raw` at `input_shape`
    (the padded IR3C grid). Conv3d / ConvTranspose3d are counted exactly
    (out_voxels * k^3 * Cin/groups * Cout for conv; in_voxels * k^3 * Cin * Cout/groups for convT).
    Norm / activation / add / concat are listed as elementwise ops (not MACs). Any other module
    type with parameters is reported as UNSUPPORTED (never counted as zero cost silently)."""
    import torch
    macs = {"conv": 0, "convT": 0}; elem = {}; unsupported = set()

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv3d):
            k = mod.kernel_size[0] * mod.kernel_size[1] * mod.kernel_size[2]
            macs["conv"] += out.numel() // out.shape[0] * k * mod.in_channels // mod.groups
        elif isinstance(mod, nn.ConvTranspose3d):
            k = mod.kernel_size[0] * mod.kernel_size[1] * mod.kernel_size[2]
            macs["convT"] += inp[0].numel() // inp[0].shape[0] * k * mod.out_channels // mod.groups
        else:
            n = type(mod).__name__
            elem[n] = elem.get(n, 0) + out.numel() // out.shape[0]

    hs = []
    for mod in model.modules():
        if len(list(mod.children())) == 0:
            if isinstance(mod, (nn.Conv3d, nn.ConvTranspose3d, nn.InstanceNorm3d, nn.PReLU, nn.LeakyReLU,
                                nn.Identity, nn.Dropout, nn.Dropout3d)):
                hs.append(mod.register_forward_hook(hook))
            elif any(True for _ in mod.parameters(recurse=False)):
                unsupported.add(type(mod).__name__)
    dev = next(model.parameters()).device
    with torch.no_grad():
        model.raw(torch.zeros(input_shape, device=dev))
    for h in hs:
        h.remove()
    return dict(macs_total=int(macs["conv"] + macs["convT"]), macs_conv=int(macs["conv"]),
                macs_convT=int(macs["convT"]), elementwise_outputs=elem, unsupported=sorted(unsupported),
                input_shape=list(input_shape),
                convention="MAC = one multiply-accumulate; FLOPs ~= 2 x MACs; bias adds, norms, "
                           "activations, residual adds and concatenations excluded from MACs and "
                           "listed as elementwise outputs")
