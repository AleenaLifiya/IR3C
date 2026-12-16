"""
IR3C_SliceReject — motion-driven slice rejection on IXI-tiny.

Scenario: a scan is acquired with uniform through-plane spacing (base R), then a fraction
p of the acquired slices is DISCARDED (motion-corrupted), leaving an irregular mask. This
is the routine situation in fetal / paediatric / uncooperative-patient MRI and in
diffusion MRI slice drop-out.

    base R in {2, 4}                   SAINT's best case (R=2) and the R=4 tie (IR3C_VBM)
    p in {0, 0.1, 0.2, 0.3}            fraction of acquired INTERIOR slices rejected
    pattern in {random, burst}         independent rejections / motion events that reject
                                       2-3 consecutive acquired slices
The first and last acquired slice are never rejected, so no method ever extrapolates.
Each subject gets its own deterministic mask (seeded by subject|R|pattern|p); every method
sees the same mask for that subject.

Methods
-------
linear, bicubic        on the slices that survived
ArSSR, DCSRNmix        IXI-fine-tuned (IR3C_experiments_V2 Stage 2); both accept irregular
                       masks natively. DCSRNmix uses its base-R model, best-trained ckpt.
SAINT_impute           workaround A: fill rejected slices by linear interpolation from the
                       surviving ones, so the stack is uniform again; run SAINT at base R
SAINT_subset           workaround B: keep the stride-2R uniform subset (phase 0 or R, the one
                       with fewer rejections), fill its rejected members by linear
                       interpolation, run SAINT at 2R
IR3C                   IR3C_IXI on the surviving slices, unchanged
Every method's output carries the truly acquired slices bit-exactly (hard copy), so all
methods are scored on exactly the same missing slices.
"""
from __future__ import annotations

import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJECT, "IR3C_VBM"))
import vbm_common as V                                       # noqa: E402  (paths, segmenter)

V2 = os.path.join(PROJECT, "IR3C_experiments_V2")
sys.path.insert(0, os.path.join(V2, "stage2_finetune"))

OUT = os.path.join(PROJECT, "runs", "IR3C_SliceReject")
BASES = [2, 4]
PS = [0.0, 0.1, 0.2, 0.3]
PATTERNS = ["random", "burst"]
METHODS = ["linear", "bicubic", "ArSSR", "DCSRNmix", "SAINT_impute", "SAINT_subset", "IR3C"]
LABEL = {"linear": "Linear", "bicubic": "Bicubic", "ArSSR": "ArSSR",
         "DCSRNmix": "DCSRN (mixed)†", "SAINT_impute": "SAINT + impute (A)",
         "SAINT_subset": "SAINT on uniform subset (B)", "IR3C": "IR3C (proposed)"}


def conditions():
    out = []
    for R in BASES:
        out.append((R, "none", 0.0))
        for pat in PATTERNS:
            for p in PS[1:]:
                out.append((R, pat, p))
    return out


def cond_key(R, pat, p):
    return f"R{R}_{pat}_p{int(round(100 * p)):02d}"


def reject_mask(base_ret, subject, R, pattern, p):
    """Surviving acquired slices after rejecting a fraction p of the interior ones."""
    base = sorted(int(r) for r in base_ret)
    if p == 0 or pattern == "none":
        return base, []
    interior = base[1:-1]
    n_drop = int(round(p * len(interior)))
    rng = np.random.RandomState(zlib.crc32(f"{subject}|{R}|{pattern}|{p:.2f}".encode()))
    if pattern == "random":
        drop = set(rng.choice(interior, n_drop, replace=False).tolist())
    else:   # burst: motion events each rejecting 2-3 consecutive acquired slices
        drop = set()
        idx = np.arange(len(interior))
        tries = 0
        while len(drop) < n_drop and tries < 10000:
            tries += 1
            L = int(rng.choice([2, 3]))
            L = min(L, n_drop - len(drop))
            s = int(rng.randint(0, len(interior) - L + 1))
            run = [interior[i] for i in idx[s:s + L]]
            if any(r in drop for r in run):
                continue
            drop.update(run)
    keep = [z for z in base if z not in drop]
    return keep, sorted(drop)


# --------------------------------------------------------------------------- #
#  SAINT workarounds
# --------------------------------------------------------------------------- #
def _linear_fill(vol_hw_d, ret, D, PI):
    """The linear interpolant from the surviving slices only (input-only function)."""
    return PI.interpolate_baseline(vol_hw_d, ret, "linear", D)


def saint_impute(saint_fn, gt, base_ret, keep, R, D, PI):
    lin = _linear_fill(gt, keep, D, PI)             # depends on gt[:, :, keep] only
    out = saint_fn(lin, base_ret, R)                # SAINT reads lin[:, :, base_ret] only
    out[:, :, keep] = gt[:, :, keep]
    return out


def saint_subset(saint_fn, gt, base_ret, keep, R, D, PI):
    """Uniform stride-2R subset of the base grid, phase 0 or phase R (fewer rejections).
    Phase R is run on the volume cropped to start at slice R (SAINT needs phase 0 at index
    0); the first R slices then come from the linear interpolant of the surviving slices."""
    lin = _linear_fill(gt, keep, D, PI)
    ks = set(keep)
    best = None
    for ph in (0, R):
        sub = [z for z in base_ret if (z - base_ret[0] - ph) % (2 * R) == 0 and z >= ph]
        n_rej = sum(z not in ks for z in sub)
        if best is None or n_rej < best[1]:
            best = (ph, n_rej, sub)
    ph, _, sub = best
    # V2's SAINT wrapper fills the short gap after the uniform run from the next "acquired"
    # slice; append the last base-grid slice as that anchor (its value comes from `lin`,
    # i.e. from surviving slices only).
    if base_ret[-1] > sub[-1]:
        sub = sub + [base_ret[-1]]
    out = lin.copy()
    if ph == 0:
        out = saint_fn(lin, sub, 2 * R)
    else:
        part = saint_fn(lin[:, :, ph:].copy(), [z - ph for z in sub], 2 * R, D - ph)
        out[:, :, ph:] = part
    out[:, :, keep] = gt[:, :, keep]
    return out, dict(phase=int(ph), subset_rejected=int(best[1]), subset_size=len(best[2]))
