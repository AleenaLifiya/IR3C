#!/usr/bin/env python
"""
P3 (IR3C_paper_TODO.md): train one formulation / loss-term ablation arm locally.

Runs `hpc_ir3c_ablations_v2/scripts/train_arm.py::train` UNMODIFIED, with three runtime
patches (the package folder is protected and is not edited; outputs go to IR3C_HPC_OUT):

1. C2 inference-path fix. The package zeroes channels 2-5 in the TRAINING patch builder
   only; `composition.reconstruct_arm` (used by validation, hence checkpoint selection, and
   by evaluation) calls `ir2_components.build_channels_ir2` itself, so a C2 model would be
   validated on positional channels it never saw. For every zero-positional arm the
   inference channel builder is replaced by its zeroed version, and a gate asserts the
   zeroing on both paths before training starts.
2. New arm `C4_binary_mask`: geometry profiles replaced by the binary acquired mask, i.e.
   channel 2 (known, k_z) kept and channels 3-5 (alpha, local gap, nearest) zeroed, on both
   paths. Same mechanism as C2, so the shared initialisation still loads bit-identically.
3. Seed variants `<arm>_s<seed>` (e.g. A0_ir3c_s43). Seed s replaces 42 everywhere the
   package uses it: model initialisation (torch.manual_seed(s) + build_ir1, which for s=42
   reproduces checkpoints/initial_model.pt bit-exactly), the numpy stream driving masks,
   epoch order and patches, and the head generator of default-init arms. A0_ir3c_s<seed> is
   a real training (the seed-42 A0 is reused from runs/IR3C_brats_ablation1).
4. A3_direct is trained on its UNCLAMPED output (clamp to [0,1] at inference only). The
   package clamps during training, so a default head init whose output is negative
   everywhere (seed 43: bias -0.607, raw < 0 at 100% of voxels) gets zero gradient and can
   never train. Applied to every A3 seed (user decision 2026-11-14); anchored arms keep the
   package's clamped training.

    python p3_train_arm.py --arm C2_no_positional --stop-epoch 10
"""
from __future__ import annotations
import argparse
import importlib.util
import os
import re
import sys

PKG = "/path/to/IR3C/hpc_ir3c_ablations_v2"
sys.path.insert(0, os.path.join(PKG, "scripts"))
from _bootstrap import *                                       # noqa: E402,F403
import ir2_components as C                                     # noqa: E402
from image_residual import model as IRM                        # noqa: E402

_spec = importlib.util.spec_from_file_location("train_arm",
                                               os.path.join(PKG, "scripts", "train_arm.py"))
TA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TA)

BINARY_ARM = "C4_binary_mask"
ARMS.C_ARMS[BINARY_ARM] = dict(
    uniform_prob=0.5, zero_positional=True, strides=[2, 4, 8],
    stride_weights=[0.30, 0.35, 0.35], reused=False, control=False,
    description="Geometry profiles replaced by the binary acquired mask: channel 2 (k_z) "
                "kept, channels 3-5 (alpha, local gap, nearest) zeroed on both the training "
                "and the inference path. Added for the MedIA formulation ablation (P3).",
    declared_keys=["zero_positional", "positional_channels"])
ARMS.C_TRAIN_ARMS.append(BINARY_ARM)


def register(arm):
    """Resolve the arm name; register a seed alias if it is one. Returns (base, seed)."""
    m = re.fullmatch(r"(.+)_s(\d+)", arm)
    base, seed = (m.group(1), int(m.group(2))) if m else (arm, 42)
    key, spec, ab = arm_spec(base)
    if seed != 42:
        ab["arms"][arm] = dict(spec, reused=False, control=False, seed=seed,
                               description=f"{base} retrained with seed {seed}. "
                                           + spec["description"])
    return base, seed


def install_zeroing(channels):
    HB.POSITIONAL_CHANNELS = tuple(channels)
    orig = C.build_channels_ir2

    def build_channels_zeroed(vol_hw_d, ret, D, x_linear=None):
        x6, x0, miss = orig(vol_hw_d, ret, D, x_linear=x_linear)
        return HB.zero_positional_np(x6), x0, miss
    C.build_channels_ir2 = build_channels_zeroed

    # gate: both paths zero exactly `channels`, and leave channel 2 alone for the binary arm
    D_ = PR.DEPTH
    ret = list(range(0, D_, 4))
    vol = np.random.RandomState(0).rand(16, 16, D_).astype(np.float32)
    x6_inf = C.build_channels_ir2(vol, ret, D_)[0]
    pr = C.profiles_log(ret, D_)
    x6_tr = HB.build_patch_c2(vol, vol, pr, D_, 0, 0, 16, 16)[0]
    for name, x6 in (("inference", x6_inf), ("train", x6_tr)):
        for c in range(2, 6):
            mx = float(np.abs(x6[c]).max())
            if c in channels:
                assert mx == 0.0, f"{name} channel {c} not zeroed ({mx})"
            else:
                assert mx > 0.0, f"{name} channel {c} unexpectedly zero"
    log(f"zeroing gate PASSED: channels {list(channels)} zero on train and inference paths")


def install_seed(seed):
    TA.BASE_CFG["seed"] = seed
    orig_build = CM.build_arm_model

    def load_init():
        ck = load_shared_init()
        torch.manual_seed(seed)
        m = IRM.build_ir1(float(ck["residual_scale"]), arch=ck["arch"])
        return dict(ck, state_dict=m.state_dict(), model_initialization_seed=seed)

    def build(arm, residual_scale, arch, device, shared_state=None, head_seed=42):
        return orig_build(arm, residual_scale, arch, device, shared_state=shared_state,
                          head_seed=seed)
    TA.load_shared_init = load_init
    CM.build_arm_model = build
    log(f"seed {seed}: model init, data/mask stream and head generator re-seeded")


def install_unclamped_direct(arm):
    orig = CM.forward_padded_arm

    def forward(arm_, model, x6, x0, missing, clip=True):
        return orig(arm_, model, x6, x0, missing, clip=False)
    CM.forward_padded_arm = forward
    assert not CM.composition_of(arm)["anchor"]
    log(f"{arm}: training loss on the unclamped direct output (clamp at inference only)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--stop-epoch", type=int, default=10)
    ap.add_argument("--limit-train", type=int, default=0,
                    help="smoke only -- never used for a reported run")
    a = ap.parse_args()
    base, seed = register(a.arm)
    spec = arm_spec(a.arm)[1]
    if base == BINARY_ARM:
        install_zeroing((3, 4, 5))
    elif spec.get("zero_positional"):
        install_zeroing((2, 3, 4, 5))
    if seed != 42:
        install_seed(seed)
    if base == "A3_direct":
        install_unclamped_direct(a.arm)
    log(f"P3 wrapper: arm {a.arm} (base {base}, seed {seed}), stop epoch {a.stop_epoch}, "
        f"out {P.OUT_ROOT}")
    PR.seed_everything(seed)
    return TA.train(a.arm, a.stop_epoch, False, a.limit_train)


if __name__ == "__main__":
    raise SystemExit(main())
