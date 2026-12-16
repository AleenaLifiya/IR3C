"""
ir3c_v2/nmse.py
===============
The IR3C_experiments_V2 normalised-mean-squared-error definition.

    NMSE = sum_i (xhat_i - x_i)^2 / sum_i (x_i)^2

computed over the SAME evaluation region, mask, cropping, denormalisation and data range as
every other reconstruction metric in this project (`comparisons.protocol.evaluate_volume` ->
`ir1_audit_common.volume_metrics`), **per volume**, and only then averaged across volumes.

Relationship to the existing implementation
-------------------------------------------
`ir1_audit_common.volume_metrics` already computes exactly this quantity and stores it as the
`nmse` column of every per-volume results CSV in the project:

    nmse = float(d2[mask].sum() / (float((gt[mask] ** 2).sum()) + 1e-12))

This module is an INDEPENDENT re-implementation used to (a) validate that definition,
(b) score any new V2 prediction, and (c) prove that the stored column reproduces it. The
`eps` guard is made explicit rather than inherited, and the zero-energy denominator is
handled by an explicit, documented policy instead of silently returning a huge number.

Zero-energy policy
------------------
If sum(x^2) == 0 over the evaluation region, NMSE is undefined. `nmse()` returns
`float('nan')` and `zero_energy=True`, and such volumes are counted and reported separately
rather than being averaged in. (`legacy_eps` mode reproduces the project's historical
`+1e-12` behaviour bit-for-bit, which is what the reproduction check uses.)
"""
from __future__ import annotations
import numpy as np

EPS_LEGACY = 1e-12


def nmse(pred, gt, mask=None, *, legacy_eps=False, return_parts=False):
    """Per-volume NMSE over `mask` (bool array broadcastable to `pred`/`gt`).

    Parameters
    ----------
    pred, gt : array_like, same shape
    mask     : bool array or None (None == every voxel of the given arrays)
    legacy_eps : reproduce `ir1_audit_common`'s `denominator + 1e-12`
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")
    if mask is None:
        p, g = pred.ravel(), gt.ravel()
    else:
        m = np.asarray(mask, dtype=bool)
        if m.shape != pred.shape:
            m = np.broadcast_to(m, pred.shape)
        p, g = pred[m], gt[m]
    if p.size == 0:
        out = dict(nmse=float("nan"), numerator=0.0, denominator=0.0, n_voxels=0,
                   zero_energy=True, empty_region=True)
        return out if return_parts else out["nmse"]
    num = float(((p - g) ** 2).sum())
    den = float((g ** 2).sum())
    zero = den <= 0.0
    if legacy_eps:
        val = num / (den + EPS_LEGACY)
    else:
        val = float("nan") if zero else num / den
    out = dict(nmse=float(val), numerator=num, denominator=den, n_voxels=int(p.size),
               zero_energy=bool(zero), empty_region=False)
    return out if return_parts else out["nmse"]


def nmse_volume(pred_hw_d, gt_hw_d, ret, D, region="missing", *, legacy_eps=False,
                return_parts=False):
    """NMSE on one volume using the project's own region and foreground conventions.

    region="missing" scores ONLY the reconstructed slices (the primary region everywhere in
    this project); region="whole" scores every slice. The foreground mask is `gt > 0`, which
    is what `ir1_audit_common.volume_metrics` uses for `psnr_masked`, `mae` and `nmse`.
    """
    import ir1_audit_common as AC                     # read-only
    pred = np.asarray(pred_hw_d, np.float32)
    gt = np.asarray(gt_hw_d, np.float32)
    if region == "missing":
        idx = AC_missing(ret, D)
    else:
        idx = np.arange(int(D), dtype=int)
    p = pred[:, :, idx]
    g = gt[:, :, idx]
    fg = g > 0
    return nmse(p, g, fg, legacy_eps=legacy_eps, return_parts=return_parts)


def AC_missing(ret, D):
    keep = set(int(r) for r in np.asarray(ret).ravel())
    return np.asarray([z for z in range(int(D)) if z not in keep], dtype=int)


def aggregate(per_volume_values):
    """Mean +/- sd ACROSS VOLUMES, n, and the count of undefined volumes."""
    v = np.asarray([x for x in per_volume_values], dtype=float)
    ok = np.isfinite(v)
    return dict(mean=float(v[ok].mean()) if ok.any() else float("nan"),
                sd=float(v[ok].std(ddof=1)) if ok.sum() > 1 else 0.0,
                n=int(ok.sum()), n_undefined=int((~ok).sum()))


def pooled(numerators, denominators):
    """The POOLED NMSE across volumes -- reported separately and always labelled as such.
    It is NOT the mean of the per-volume values and must never be substituted for it."""
    num = float(np.sum(numerators))
    den = float(np.sum(denominators))
    return float("nan") if den <= 0 else num / den
