"""
IR3C_LPIPS/downstream_ext.py
============================
Adds SAINT, DCSRN and DCSRN_mixed to the existing BraTS downstream tumour-
segmentation evaluation, and fuses the LPIPS measurement into the same pass.

Why it is written as a patch rather than an edit
------------------------------------------------
`downstream_ir3c/` is a validated pipeline and must not be modified. Everything
protocol-bearing -- the restoration adapter, the hard-copy check, the frozen
segmenter, the region metrics, the reference-reload logic -- is reused untouched.
This module only:

  1. appends three entries to `ds_common.METHODS` / `RECON_METHODS`, and
  2. teaches `Reconstructors.reconstruct` three new branches, delegating to the
     same adapters `IR3C_more_comparisons` used, and
  3. wraps `restore_to_original_nifti` so that LPIPS is computed on the EXACT
     array that is about to be written out and segmented.

(3) is what makes this one pass instead of two. The reconstruction is the whole
cost (SAINT 8.9 s/cell, DCSRN 4.0 s/cell); LPIPS on top is ~0.08 s/cell. It also
gives a stronger guarantee than running the two jobs separately would: the LPIPS
number and the Dice number provably describe the same voxels.

The new methods are evaluated on the downstream grid -- U0, R in {2,4,8}, the 88
held-out subjects -- which is exactly the grid SAINT and DCSRN were tested on, so
their reconstruction metrics, their LPIPS and their Dice all share one cell set.

Run through `IR3C_LPIPS/run_downstream_ext.py`, never directly.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

PROJECT = "/path/to/IR3C"
EXP_MORE = os.path.join(PROJECT, "IR3C_more_comparisons")
DS_DIR = os.path.join(PROJECT, "downstream_ir3c")
for _d in (PROJECT, EXP_MORE, DS_DIR, os.path.join(PROJECT, "X-Diffusion", "scripts")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

NEW_METHODS = [
    ("DCSRN",       "DCSRN",             "learned"),
    ("DCSRN_mixed", "DCSRN (mixed-mask)", "learned"),
    ("SAINT",       "SAINT",             "learned"),
]

#: LPIPS rows harvested during the run, flushed by the driver
LPIPS_ROWS = []

_NAME_RE = re.compile(r"^(?P<subj>.+?)_R(?P<R>\d+)_(?P<fam>U\d)_(?P<method>.+)-t2f\.nii\.gz$")


def patch(lpips_methods=None, device="cuda"):
    """Apply every patch. `lpips_methods` limits which methods get LPIPS scored."""
    import ds_common as C
    from IR3C_LPIPS import brats_methods as BM
    from IR3C_LPIPS import lpips_metric as LM

    want = set(lpips_methods or [m for m, _, _ in NEW_METHODS])

    # ---- 1. method registry ------------------------------------------------- #
    have = {m[0] for m in C.METHODS}
    for entry in NEW_METHODS:
        if entry[0] not in have:
            C.METHODS.append(entry)
    C.METHOD_KEYS[:] = [m[0] for m in C.METHODS]
    C.METHOD_LABEL.update({m[0]: m[1] for m in C.METHODS})
    C.METHOD_KIND.update({m[0]: m[2] for m in C.METHODS})
    C.RECON_METHODS[:] = [k for k, _, kind in C.METHODS if kind in ("interp", "learned")]

    # ---- 2. reconstruction branches ----------------------------------------- #
    _orig_recon = C.Reconstructors.reconstruct
    _cache = {}

    def _get(method):
        if method not in _cache:
            fn, ident, _teardown = BM.build(method)
            _cache[method] = fn
        return _cache[method]

    def reconstruct(self, method, gt01, ret, R):
        if method in ("DCSRN", "DCSRN_mixed", "SAINT"):
            return _get(method)(gt01, ret, int(R), C.FAMILY)
        return _orig_recon(self, method, gt01, ret, R)

    C.Reconstructors.reconstruct = reconstruct

    # ---- 3. LPIPS hook on the restoration call ------------------------------ #
    _orig_restore = C.restore_to_original_nifti

    def restore_to_original_nifti(recon01, prep, t2f_path, ret, out_path, **kw):
        m = _NAME_RE.match(os.path.basename(out_path))
        if m and m.group("method") in want:
            gt = prep["vol01"]
            known = np.zeros(C.DEPTH, bool)
            known[np.asarray(sorted(int(r) for r in ret), int)] = True
            miss = np.where(~known)[0].tolist()
            base = dict(dataset="brats", method=m.group("method"),
                        subject=m.group("subj"), R=int(m.group("R")),
                        nominal_R=int(m.group("R")), mask_family=m.group("fam"),
                        K_retained=len(ret), source="downstream_fused")
            for region, idx in (("missing", miss), ("whole", list(range(C.DEPTH)))):
                sc = LM.score(gt, recon01, idx, device=device)
                LPIPS_ROWS.append(dict(base, region=region, **sc))
        return _orig_restore(recon01, prep, t2f_path, ret, out_path, **kw)

    C.restore_to_original_nifti = restore_to_original_nifti
    return C
