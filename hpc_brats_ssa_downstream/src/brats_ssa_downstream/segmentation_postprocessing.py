"""Deterministic BraTS tumor-region post-processing (the nesting fix).

The MONAI ``brats_mri_segmentation`` bundle emits three INDEPENDENT sigmoid heads
(channel order ``0=TC, 1=WT, 2=ET``) thresholded independently at 0.5.  The bundle
does *not* enforce ``ET ⊆ TC ⊆ WT`` on those masks (its ``Lambdad`` only builds a
mutually-exclusive priority label map).  Raw independent thresholding therefore
produces overlapping-but-not-nested masks, which is expected model behaviour and
not a loading error.

This module implements one fixed, method-agnostic monotonic closure and the
SSA Schema-A label-map construction / round-trip.  The same rule is used for
original / sparse / nearest / linear / cubic / L3 / L4 / L5, every subject, every
stride.  See ``nesting_issue_analysis.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict

import numpy as np

try:                                    # SciPy is optional; connected-component audit degrades gracefully
    from scipy.ndimage import label as _cc_label
except Exception:                       # pragma: no cover
    _cc_label = None

# ----------------------------------------------------------------------------- #
# Channel / label conventions
# ----------------------------------------------------------------------------- #
#: MONAI brats_mri_segmentation output channel order.
OUTPUT_CHANNEL_ORDER = ("TC", "WT", "ET")   # channel 0=TC, 1=WT, 2=ET

#: SSA Schema-A *prediction* integer label convention (Part 4).
#: 0 background, 1 non-enhancing/necrotic core, 2 edema, 3 enhancing tumour.
SSA_SCHEMA_A = {"background": 0, "ncr_net": 1, "edema": 2, "enhancing_tumor": 3}


# ----------------------------------------------------------------------------- #
# Raw region extraction
# ----------------------------------------------------------------------------- #
def probabilities_to_raw_masks(prob_3ch: np.ndarray, threshold: float = 0.5) -> Dict[str, np.ndarray]:
    """Three-channel probabilities/logits-after-sigmoid → raw boolean TC/WT/ET.

    ``prob_3ch`` has shape ``(3, H, W, D)`` in bundle channel order (TC, WT, ET).
    Thresholding is applied INDEPENDENTLY per channel exactly as the official
    bundle does; no nesting is imposed here.
    """
    prob = np.asarray(prob_3ch)
    if prob.ndim != 4 or prob.shape[0] != 3:
        raise ValueError(f"expected (3,H,W,D) probabilities, got {prob.shape}")
    disc = prob >= threshold
    return {"TC": np.ascontiguousarray(disc[0]).astype(bool),
            "WT": np.ascontiguousarray(disc[1]).astype(bool),
            "ET": np.ascontiguousarray(disc[2]).astype(bool)}


def is_boolean_mask(a: np.ndarray) -> bool:
    """True iff ``a`` is a valid boolean mask (bool dtype or strictly {0,1})."""
    a = np.asarray(a)
    if a.dtype == bool:
        return True
    if not np.issubdtype(a.dtype, np.number):
        return False
    u = np.unique(a)
    return bool(np.all(np.isin(u, (0, 1))))


def raw_nesting_valid(raw: Dict[str, np.ndarray]) -> Dict[str, bool]:
    """Diagnostic nesting flags on the RAW masks (may legitimately be False)."""
    TC, WT, ET = raw["TC"].astype(bool), raw["WT"].astype(bool), raw["ET"].astype(bool)
    et_in_tc = bool(int((ET & ~TC).sum()) == 0)
    tc_in_wt = bool(int((TC & ~WT).sum()) == 0)
    return {"ET_in_TC": et_in_tc, "TC_in_WT": tc_in_wt, "nested": et_in_tc and tc_in_wt}


# ----------------------------------------------------------------------------- #
# The fixed monotonic closure (Part 2)
# ----------------------------------------------------------------------------- #
def apply_nesting_closure(raw: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Deterministic monotonic closure guaranteeing ``ET ⊆ TC ⊆ WT``.

        ET_final = ET_raw
        TC_final = TC_raw | ET_final
        WT_final = WT_raw | TC_final

    One fixed rule for every method / subject / stride.  Never chosen by Dice.
    """
    TC_raw = np.asarray(raw["TC"]).astype(bool)
    WT_raw = np.asarray(raw["WT"]).astype(bool)
    ET_raw = np.asarray(raw["ET"]).astype(bool)
    ET_final = ET_raw
    TC_final = TC_raw | ET_final
    WT_final = WT_raw | TC_final
    return {"TC": TC_final, "WT": WT_final, "ET": ET_final}


def final_nesting_valid(final: Dict[str, np.ndarray]) -> bool:
    f = raw_nesting_valid(final)
    return bool(f["nested"])


def _n_components(mask: np.ndarray) -> int:
    mask = np.asarray(mask).astype(bool)
    if not mask.any():
        return 0
    if _cc_label is None:
        return -1                       # scipy unavailable; sentinel
    _, n = _cc_label(mask)
    return int(n)


@dataclass
class NestingAudit:
    """Per-inference closure audit record (Part 2)."""
    subject: str = ""
    stride: str = ""
    method: str = ""
    # voxel counts
    TC_raw_vox: int = 0
    WT_raw_vox: int = 0
    ET_raw_vox: int = 0
    TC_final_vox: int = 0
    WT_final_vox: int = 0
    ET_final_vox: int = 0
    et_added_to_tc: int = 0             # ET voxels added into TC by closure
    tc_added_to_wt: int = 0            # TC voxels added into WT by closure
    pct_tc_changed: float = 0.0        # % of final TC changed by closure
    pct_wt_changed: float = 0.0        # % of final WT changed by closure
    pct_et_changed: float = 0.0        # % of final ET changed (always 0 by construction)
    # nesting validity
    raw_ET_in_TC: bool = False
    raw_TC_in_WT: bool = False
    raw_nested: bool = False
    final_nested: bool = False
    # connected components
    TC_cc_raw: int = 0
    TC_cc_final: int = 0
    WT_cc_raw: int = 0
    WT_cc_final: int = 0
    ET_cc_raw: int = 0
    ET_cc_final: int = 0

    def as_row(self) -> dict:
        return asdict(self)


def audit_closure(raw: Dict[str, np.ndarray], final: Dict[str, np.ndarray],
                  subject: str = "", stride: str = "", method: str = "") -> NestingAudit:
    """Full audit of what the closure changed for one inference."""
    TC_r, WT_r, ET_r = (raw["TC"].astype(bool), raw["WT"].astype(bool), raw["ET"].astype(bool))
    TC_f, WT_f, ET_f = (final["TC"].astype(bool), final["WT"].astype(bool), final["ET"].astype(bool))
    rn = raw_nesting_valid(raw)
    et_added = int((TC_f & ~TC_r).sum())
    tc_added = int((WT_f & ~WT_r).sum())
    tc_final_vox = int(TC_f.sum())
    wt_final_vox = int(WT_f.sum())
    et_final_vox = int(ET_f.sum())
    return NestingAudit(
        subject=subject, stride=str(stride), method=method,
        TC_raw_vox=int(TC_r.sum()), WT_raw_vox=int(WT_r.sum()), ET_raw_vox=int(ET_r.sum()),
        TC_final_vox=tc_final_vox, WT_final_vox=wt_final_vox, ET_final_vox=et_final_vox,
        et_added_to_tc=et_added, tc_added_to_wt=tc_added,
        pct_tc_changed=float(100.0 * et_added / tc_final_vox) if tc_final_vox else 0.0,
        pct_wt_changed=float(100.0 * tc_added / wt_final_vox) if wt_final_vox else 0.0,
        pct_et_changed=0.0,
        raw_ET_in_TC=rn["ET_in_TC"], raw_TC_in_WT=rn["TC_in_WT"], raw_nested=rn["nested"],
        final_nested=final_nesting_valid(final),
        TC_cc_raw=_n_components(TC_r), TC_cc_final=_n_components(TC_f),
        WT_cc_raw=_n_components(WT_r), WT_cc_final=_n_components(WT_f),
        ET_cc_raw=_n_components(ET_r), ET_cc_final=_n_components(ET_f),
    )


# ----------------------------------------------------------------------------- #
# Integer label map (Part 4) — SSA Schema A
# ----------------------------------------------------------------------------- #
def masks_to_labelmap(final: Dict[str, np.ndarray]) -> np.ndarray:
    """Nested final masks → mutually-exclusive SSA Schema-A integer label map.

        labelmap[WT_final] = 2   (edema)
        labelmap[TC_final] = 1   (ncr/net core)
        labelmap[ET_final] = 3   (enhancing tumour)

    Order matters: ET overwrites TC, TC overwrites WT/edema.  Requires nested
    input (call :func:`apply_nesting_closure` first).
    """
    WT = np.asarray(final["WT"]).astype(bool)
    TC = np.asarray(final["TC"]).astype(bool)
    ET = np.asarray(final["ET"]).astype(bool)
    lab = np.zeros(WT.shape, dtype=np.uint8)
    lab[WT] = SSA_SCHEMA_A["edema"]            # 2
    lab[TC] = SSA_SCHEMA_A["ncr_net"]          # 1
    lab[ET] = SSA_SCHEMA_A["enhancing_tumor"]  # 3
    return lab


def labelmap_to_masks(labelmap: np.ndarray) -> Dict[str, np.ndarray]:
    """Inverse of :func:`masks_to_labelmap` for SSA Schema-A prediction labels."""
    lab = np.asarray(labelmap)
    et = lab == SSA_SCHEMA_A["enhancing_tumor"]              # 3
    tc = (lab == SSA_SCHEMA_A["ncr_net"]) | et               # 1 ∪ 3
    wt = lab > 0                                              # any tumour label
    return {"TC": tc.astype(bool), "WT": wt.astype(bool), "ET": et.astype(bool)}


def labelmap_roundtrip_ok(final: Dict[str, np.ndarray]) -> bool:
    """final masks → labelmap → masks reproduces WT, TC and ET exactly."""
    lab = masks_to_labelmap(final)
    back = labelmap_to_masks(lab)
    return bool(
        np.array_equal(back["WT"], np.asarray(final["WT"]).astype(bool))
        and np.array_equal(back["TC"], np.asarray(final["TC"]).astype(bool))
        and np.array_equal(back["ET"], np.asarray(final["ET"]).astype(bool))
    )


# ----------------------------------------------------------------------------- #
# Ground-truth region extraction (SSA Schema A integer seg → regions)
# ----------------------------------------------------------------------------- #
def gt_labelmap_to_regions(seg: np.ndarray, et_label: int = 3) -> Dict[str, np.ndarray]:
    """SSA Schema-A GT integer labels → boolean WT/TC/ET.

    WT = all tumour (labels > 0); TC = ncr/net(1) ∪ ET(et_label); ET = et_label.
    Ground-truth regions are already nested by construction.
    """
    seg = np.asarray(seg)
    et = seg == et_label
    tc = (seg == 1) | et
    wt = seg > 0
    return {"TC": tc.astype(bool), "WT": wt.astype(bool), "ET": et.astype(bool)}
