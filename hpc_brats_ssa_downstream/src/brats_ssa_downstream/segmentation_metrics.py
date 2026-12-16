"""Segmentation metrics: WT/TC/ET Dice, spacing-aware HD95, sensitivity,
precision, tumour-volume error, connected components, lesion disappearance,
new-component count.  Operates directly on boolean region masks (Part 15).

Empty-mask conventions (documented, never silently 0):
  * Dice          : both empty → 1.0; exactly one empty → 0.0
  * sensitivity   : GT empty → nan
  * precision     : pred empty → nan
  * HD95          : both empty → nan; exactly one empty → +inf (penalty)
  * vol_pct_err   : GT volume 0 → nan
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion, label as cc_label, center_of_mass

REGIONS = ("WT", "TC", "ET")


def dice(pred, gt) -> float:
    pred = np.asarray(pred).astype(bool); gt = np.asarray(gt).astype(bool)
    s = int(pred.sum()) + int(gt.sum())
    if s == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, gt).sum() / s)


def sensitivity(pred, gt) -> float:
    pred = np.asarray(pred).astype(bool); gt = np.asarray(gt).astype(bool)
    if gt.sum() == 0:
        return float("nan")
    return float(np.logical_and(pred, gt).sum() / gt.sum())


def precision(pred, gt) -> float:
    pred = np.asarray(pred).astype(bool); gt = np.asarray(gt).astype(bool)
    if pred.sum() == 0:
        return float("nan")
    return float(np.logical_and(pred, gt).sum() / pred.sum())


def _surface(mask):
    mask = np.asarray(mask).astype(bool)
    if not mask.any():
        return mask
    er = binary_erosion(mask, iterations=1, border_value=0)
    return np.logical_and(mask, np.logical_not(er))


def hd95(pred, gt, spacing) -> float:
    pred = np.asarray(pred).astype(bool); gt = np.asarray(gt).astype(bool)
    pe, ge = pred.any(), gt.any()
    if not pe and not ge:
        return float("nan")
    if pe != ge:
        return float("inf")
    sp, sg = _surface(pred), _surface(gt)
    dt_to_gt = distance_transform_edt(np.logical_not(sg), sampling=spacing)
    dt_to_pred = distance_transform_edt(np.logical_not(sp), sampling=spacing)
    d = np.concatenate([dt_to_gt[sp], dt_to_pred[sg]])
    return float(np.percentile(d, 95))


def region_volume_mm3(mask, spacing) -> float:
    return float(np.asarray(mask).astype(bool).sum() * float(np.prod(spacing)))


def n_components(mask) -> int:
    _, n = cc_label(np.asarray(mask).astype(bool))
    return int(n)


def centroid_dist_mm(pred, gt, spacing) -> float:
    pred = np.asarray(pred).astype(bool); gt = np.asarray(gt).astype(bool)
    if not pred.any() or not gt.any():
        return float("nan")
    cp = np.array(center_of_mass(pred)); cg = np.array(center_of_mass(gt))
    return float(np.linalg.norm((cp - cg) * np.array(spacing)))


def lesion_disappearance(pred, gt) -> int:
    """1 if GT has tumour but the prediction is entirely empty for this region."""
    pred = np.asarray(pred).astype(bool); gt = np.asarray(gt).astype(bool)
    return int(bool(gt.any()) and not pred.any())


def new_component_count(pred, gt) -> int:
    """Number of predicted connected components not overlapping any GT voxel
    (spurious 'new' lesions).  0 if GT covers all predicted components."""
    pred = np.asarray(pred).astype(bool); gt = np.asarray(gt).astype(bool)
    if not pred.any():
        return 0
    lab, n = cc_label(pred)
    new = 0
    for c in range(1, n + 1):
        comp = lab == c
        if not np.logical_and(comp, gt).any():
            new += 1
    return int(new)


def region_metrics(pred_regions: Dict[str, np.ndarray], gt_regions: Dict[str, np.ndarray],
                   spacing) -> dict:
    """Full metric row for one inference given boolean pred & GT region masks."""
    row: dict = {}
    for R in REGIONS:
        p, g = np.asarray(pred_regions[R]).astype(bool), np.asarray(gt_regions[R]).astype(bool)
        row[f"{R}_dice"] = dice(p, g)
        row[f"{R}_hd95"] = hd95(p, g, spacing)
        row[f"{R}_sensitivity"] = sensitivity(p, g)
        row[f"{R}_precision"] = precision(p, g)
        row[f"{R}_vol_pred_mm3"] = region_volume_mm3(p, spacing)
        row[f"{R}_vol_gt_mm3"] = region_volume_mm3(g, spacing)
        gv = row[f"{R}_vol_gt_mm3"]
        row[f"{R}_vol_pct_err"] = float((row[f"{R}_vol_pred_mm3"] - gv) / gv * 100.0) if gv > 0 else float("nan")
        row[f"{R}_components_pred"] = n_components(p)
        row[f"{R}_components_gt"] = n_components(g)
        row[f"{R}_lesion_disappearance"] = lesion_disappearance(p, g)
        row[f"{R}_new_components"] = new_component_count(p, g)
    row["WT_centroid_dist_mm"] = centroid_dist_mm(pred_regions["WT"], gt_regions["WT"], spacing)
    return row
