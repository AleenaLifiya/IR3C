"""
IR3C_SliceReject_all — motion-driven slice rejection on BraTS-GLI, IXI-tiny and OAIZIB,
with every baseline, at BUDGET-MATCHED checkpoints.

Scenario (unchanged from IR3C_SliceReject): a scan is acquired with uniform through-plane
spacing (base R), then a fraction p of the acquired interior slices is DISCARDED
(motion-corrupted), leaving an irregular mask. The mask generator is IMPORTED from
IR3C_SliceReject, so the IXI masks are bit-identical to that experiment's.

    base R in {2, 4};  p in {0, 0.1, 0.2, 0.3};  pattern in {random, burst}

Methods (identical list on every dataset)
-----------------------------------------
linear, bicubic         on the surviving slices
ArSSR                   arbitrary-scale, accepts irregular masks natively (ArSSR_slowlr)
DCSRNmix                DCSRN trained on MIXED masks (U0-U6) -- accepts irregular masks;
                        its base-R model is used. (The U0-only DCSRN is not carried.)
I3Net_impute / SAINT_impute
                        workaround A for the two uniform-only methods: fill the rejected
                        slices by linear interpolation from the survivors, run the method at
                        base R
I3Net_subset / SAINT_subset
                        workaround B: keep the stride-2R uniform subset of the base grid
                        (phase 0 or R, whichever lost fewer slices), fill its rejected
                        members by linear interpolation, run the method at 2R on the exactly
                        uniform run; slices outside that run come from the same interpolant
IR3C                    the BUDGET-MATCHED IR3C (BraTS: IR3_matched, step 12,510; IXI/OAIZIB:
                        fine-tuned FROM IR3_matched, runs/*_matchedinit)
IR3C_full               reference only: the full-budget IR3C (BraTS step 28,773 and the
                        fine-tunes that started from it). Never in a headline claim.

Every output carries the truly acquired slices bit-exactly, so all methods are scored on
exactly the same missing slices.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
OUT_ROOT = os.path.join(PROJECT, "runs", "IR3C_SliceReject_all")
DATASETS = ["IXI", "BraTS", "OAIZIB"]

# the mask generator and the condition grid are imported, never copied
sys.path.insert(0, os.path.join(PROJECT, "IR3C_SliceReject"))
import sr_common as SR                                       # noqa: E402

BASES = SR.BASES
PS = SR.PS
PATTERNS = SR.PATTERNS
conditions = SR.conditions
cond_key = SR.cond_key
reject_mask = SR.reject_mask

METHODS = ["linear", "bicubic", "ArSSR", "DCSRNmix", "I3Net_impute", "I3Net_subset",
           "SAINT_impute", "SAINT_subset", "IR3C", "IR3C_full"]
HEADLINE = [m for m in METHODS if m != "IR3C_full"]
LABEL = {"linear": "Linear", "bicubic": "Bicubic", "ArSSR": "ArSSR",
         "DCSRNmix": "DCSRN (mixed)", "I3Net_impute": "I3Net + impute (A)",
         "I3Net_subset": "I3Net on uniform subset (B)",
         "SAINT_impute": "SAINT + impute (A)", "SAINT_subset": "SAINT on uniform subset (B)",
         "IR3C": "IR3C (proposed, matched budget)", "IR3C_full": "IR3C (full budget, ref.)"}
DS_LABEL = {"BraTS": "BraTS-GLI (FLAIR)", "IXI": "IXI-tiny (T1)", "OAIZIB": "OAIZIB (knee DESS)"}

# NIfTI reconstructions are written for the showcase subjects only (every condition x
# method); no condition is written for every subject (Aleena, 2026-10-16: cap at 5)
NIFTI_ALL_SUBJECT_CONDS = []
N_SHOWCASE = 5          # first N subjects in test-split order (fixed before any result)


def out_dir(ds, *a):
    p = os.path.join(OUT_ROOT, ds, *a)
    return p


# --------------------------------------------------------------------------- #
#  the two uniformisation workarounds, generic over any uniform-only method
#     ufn(vol_hw_d, ret_uniform, R, Dz) -> (H, W, Dz); reads vol only at ret_uniform
# --------------------------------------------------------------------------- #
def impute_A(ufn, lin, base_ret, R, D):
    """Workaround A. `lin` is the linear interpolant from the SURVIVING slices only; the
    method reads it on the base grid (survivors = truth, rejected = interpolated)."""
    return ufn(lin, list(base_ret), int(R), int(D))


def subset_B(ufn, lin, base_ret, keep, R, D):
    """Workaround B. The stride-2R subset of the base grid, phase 0 or R (fewer rejected
    members wins; tie -> phase 0), truncated to its exactly-uniform run. The method runs on
    that run (cropped so it starts at index 0); everything outside the run is the linear
    interpolant of the survivors."""
    base = sorted(int(z) for z in base_ret)
    bs, ks = set(base), set(int(z) for z in keep)
    best = None
    for ph in (0, int(R)):
        s0 = base[0] + ph
        run = []
        z = s0
        while z in bs:
            run.append(z)
            z += 2 * int(R)
        if len(run) < 2:
            continue
        n_rej = sum(z not in ks for z in run)
        if best is None or n_rej < best[1]:
            best = (ph, n_rej, run)
    ph, n_rej, run = best
    a, b = run[0], run[-1]
    out = np.array(lin, np.float32, copy=True)
    part = ufn(np.ascontiguousarray(lin[:, :, a:b + 1]), [z - a for z in run],
               2 * int(R), b - a + 1)
    out[:, :, a:b + 1] = part
    return out, dict(phase=int(ph), subset_rejected=int(n_rej), subset_size=len(run),
                     subset_span=f"{a}-{b}")
