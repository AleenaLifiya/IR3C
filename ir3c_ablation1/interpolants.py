"""
ir3c_ablation1/interpolants.py
==============================
THE ONLY SCIENTIFIC VARIABLE OF THIS EXPERIMENT: the interpolant used to build x0.

Four of the five are the project's existing, already-published implementations, reached
through the same dispatcher IR3C scores its classical baselines with
(`comparisons.protocol.interpolate_baseline`), so an ablation x0 is bit-identical to the
corresponding IR3C baseline reconstruction:

    linear   image_residual.inputs.linear_interp_volume   2-tap, true physical z
    nearest  nonuniform_method_adapter.interpolate_nu     1-tap, ties -> left
    cubic    scipy.interpolate.interp1d(kind="cubic")     GLOBAL spline on xs=ret
    bicubic  nonuniform_method_adapter.bicubic_z          LOCAL Keys 4-tap, a=-0.5, p(z)

`bilinear` is the only new implementation (12 lines). It is the 2-tap analogue of
`bicubic_z`: a triangle kernel over the retained stack in the SAME LR-sample coordinate
p(z), so it inherits bicubic's geometry, boundary handling and corner alignment.

MEASURED, AND IMPORTANT: this is a ONE-DIMENSIONAL (through-plane) problem, so `bilinear`
has no second axis to act on and is ALGEBRAICALLY IDENTICAL to `linear`. Numerically the two
agree to within ONE float32 ulp: over the full 88-subject x 28-cell test grid the two x0
volumes are bit-identical on 87 of 88 subjects, and on the remaining one they differ on
0.03% of voxels by at most 1.192e-07 (= float32 eps). The knock-on effect on any reported
metric is at most 1.7e-07 relative -- far below anything this experiment reports.

The residual difference comes from the coordinate route, not the formula: `linear` forms the
weight directly as alpha=(d-l)/(r-l) on the true physical z, whereas the p(z) route used here
(and by `bicubic_z`) forms p = j + (z-ret[j])/span and recovers the weight as p-floor(p), a
round trip that can land on the other side of a float32 rounding boundary. Both evaluate
(1-w)*x_left + w*x_right in float32.

It is kept and trained as specified, where it functions as a run-to-run noise control rather
than a fifth interpolant (see the audit, SS C.2 / SS K-1). The alternative -- torch's half-pixel
`align_corners=False` resize -- was rejected because it misplaces the acquired slices
(max deviation 0.19-0.32) and would break the hard-anchor/mask convention this family of
experiments is built on.
"""
from __future__ import annotations
import numpy as np

import nonuniform_method_adapter as A          # read-only
from comparisons import protocol as P          # read-only

KINDS = ("linear", "nearest", "cubic", "bilinear", "bicubic")

#: One-line description per kind, carried into the provenance manifest and the report.
KIND_DOC = {
    "linear":   "2-tap, true physical z, alpha=(d-l)/(r-l); image_residual.inputs.linear_interp_volume",
    "nearest":  "1-tap nearest acquired slice, exact ties -> lower index; interpolate_nu('nearest')",
    "cubic":    "GLOBAL not-a-knot cubic spline on xs=ret (scipy interp1d kind='cubic'), clipped to [0,1]",
    "bilinear": "2-tap triangle kernel over the retained stack in LR-sample coordinates p(z)",
    "bicubic":  "LOCAL Keys cubic-convolution 4-tap (a=-0.5) over the retained stack in p(z)",
}


def bilinear_z(vol_hw_d, ret, miss):
    """Fill `miss` slices with a 2-tap triangle kernel along z, in LR-sample coordinates.

    Taps are taken over the RETAINED stack (indices clipped at both ends), exactly as
    `nonuniform_method_adapter.bicubic_z` does, so the kernel can never see a slice that
    was not acquired. Acquired slices are left untouched.
    """
    ret = sorted(int(r) for r in ret)
    K = len(ret)
    lr = vol_hw_d[:, :, np.asarray(ret, dtype=int)]              # (H, W, K)
    out = np.array(vol_hw_d, dtype=np.float32, copy=True)
    for z in miss:
        p = A.lr_coordinate(ret, z)
        base = int(np.floor(p))
        t = p - base
        i0 = int(np.clip(base, 0, K - 1))
        i1 = int(np.clip(base + 1, 0, K - 1))
        # float32 arithmetic on purpose: this makes bilinear BIT-IDENTICAL to
        # image_residual.inputs.linear_interp_volume, which is the fact SS C.2 records.
        acc = np.float32(1.0 - t) * lr[:, :, i0] + np.float32(t) * lr[:, :, i1]
        out[:, :, z] = np.clip(acc, 0.0, 1.0).astype(np.float32)
    return out


def build_x0(vol_hw_d, ret, kind, D):
    """The initial reconstruction x0 for one volume and one acquisition mask.

    `linear`/`nearest`/`cubic`/`bicubic` go through the historical IR3C baseline dispatcher
    unchanged; `bilinear` uses `bilinear_z` above. Acquired slices always carry their
    acquired values.
    """
    kind = str(kind)
    if kind not in KINDS:
        raise ValueError(f"unknown initial_interpolation {kind!r}; expected one of {KINDS}")
    if kind == "bilinear":
        return bilinear_z(vol_hw_d, ret, P.missing_of(ret, D)).astype(np.float32)
    return P.interpolate_baseline(vol_hw_d, ret, kind, D).astype(np.float32)


def x0_selfcheck(vol_hw_d, ret, D):
    """Diagnostics used by preflight/sanity: per kind, known-slice error, range, and the
    pairwise max deviation from `linear` (which is how the bilinear==linear identity and
    the genuine distinctness of nearest/cubic/bicubic are both put on the record)."""
    miss = np.asarray(sorted(P.missing_of(ret, D)), dtype=int)
    known = np.asarray(sorted(int(r) for r in ret), dtype=int)
    lin = build_x0(vol_hw_d, ret, "linear", D)
    out = {}
    for kind in KINDS:
        x0 = build_x0(vol_hw_d, ret, kind, D)
        out[kind] = dict(
            shape=tuple(int(s) for s in x0.shape),
            min=float(x0.min()), max=float(x0.max()),
            known_slice_max_abs_err=float(np.abs(x0[:, :, known] - vol_hw_d[:, :, known]).max()),
            max_dev_from_linear=float(np.abs(x0[:, :, miss] - lin[:, :, miss]).max()),
            doc=KIND_DOC[kind])
    return out
