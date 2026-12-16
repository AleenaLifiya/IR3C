"""
IR3C_LPIPS/lpips_metric.py
==========================
The single LPIPS definition used by every dataset in the IR3C_LPIPS experiment.

Convention (deliberately identical to the project's existing
`ldm.models.diffusion.fidelity_metrics.get_lpips`, so any LPIPS number already
printed anywhere in this project stays comparable):

  * backbone      AlexNet, lpips v0.1 linear weights (`lpips.LPIPS(net='alex')`)
  * input         a 2-D axial slice already in [0,1]; clipped to [0,1], mapped to
                  [-1,1] via 2x-1, then replicated grey -> 3 channels
  * no resizing, no per-slice re-normalisation -- the volume-level [0,1] scaling
    that PSNR/SSIM were computed on is kept, so LPIPS scores the same pixels
  * lower is better

The only thing added here is batching: slices are pushed through the network in
chunks instead of one at a time, which is what makes a full-grid LPIPS sweep
affordable. Batching changes nothing mathematically (LPIPS has no cross-sample
term); `selftest_batch_invariance` asserts that.

Two aggregates are reported per (volume, region):

  lpips        mean over NON-EMPTY slices (>= MIN_SLICE_FG_VOXELS brain voxels).
               This matches how the project's existing masked metrics aggregate
               and is the number to report.
  lpips_all    mean over every slice in the region, including air-only slices.
               Kept as a diagnostic: air-only slices are near-identical for all
               methods and dilute the metric.
"""
from __future__ import annotations

import numpy as np
import torch

# same "a slice is empty" threshold the rest of the project uses
MIN_SLICE_FG_VOXELS = 50

NET = "alex"
_CACHE = {}


def get_net(device="cuda"):
    """Cached, frozen LPIPS-AlexNet."""
    key = (device, NET)
    if key not in _CACHE:
        import lpips as _lpips_mod
        m = _lpips_mod.LPIPS(net=NET, verbose=False).to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        _CACHE[key] = m
    return _CACHE[key]


def _to_batch(arr_hwk, device):
    """(H,W,K) float in [0,1] -> (K,3,H,W) float32 in [-1,1] on `device`."""
    a = np.clip(np.asarray(arr_hwk, dtype=np.float32), 0.0, 1.0)
    a = np.ascontiguousarray(a.transpose(2, 0, 1)[:, None]) * 2.0 - 1.0
    return torch.from_numpy(a).repeat(1, 3, 1, 1).to(device, non_blocking=True)


def per_slice(gt_hwd, pred_hwd, idx, device="cuda", batch=32):
    """Per-slice LPIPS over the slice indices `idx`.

    Returns (values, nonempty_flags) as float64 / bool arrays of length len(idx).
    """
    idx = np.asarray(sorted(int(i) for i in idx), dtype=int)
    if idx.size == 0:
        return np.zeros(0), np.zeros(0, bool)
    g = np.asarray(gt_hwd, np.float32)[:, :, idx]
    p = np.asarray(pred_hwd, np.float32)[:, :, idx]
    nonempty = (g > 0.0).reshape(-1, idx.size).sum(0) >= MIN_SLICE_FG_VOXELS

    net = get_net(device)
    vals = np.empty(idx.size, np.float64)
    with torch.no_grad():
        for i in range(0, idx.size, batch):
            a = _to_batch(g[:, :, i:i + batch], device)
            b = _to_batch(p[:, :, i:i + batch], device)
            vals[i:i + batch] = net(a, b).flatten().double().cpu().numpy()
    return vals, nonempty


def score(gt_hwd, pred_hwd, idx, device="cuda", batch=32):
    """LPIPS summary for one (volume, region). See module docstring."""
    vals, nonempty = per_slice(gt_hwd, pred_hwd, idx, device=device, batch=batch)
    n = int(vals.size)
    if n == 0:
        return dict(lpips=np.nan, lpips_all=np.nan, lpips_median=np.nan,
                    lpips_max=np.nan, n_lpips_slices=0, n_lpips_slices_nonempty=0)
    ne = vals[nonempty]
    return dict(
        lpips=float(ne.mean()) if ne.size else float("nan"),
        lpips_all=float(vals.mean()),
        lpips_median=float(np.median(ne)) if ne.size else float("nan"),
        lpips_max=float(ne.max()) if ne.size else float("nan"),
        n_lpips_slices=n,
        n_lpips_slices_nonempty=int(nonempty.sum()),
    )


def selftest_batch_invariance(device="cuda", tol=1e-5):
    """Assert batched LPIPS == unbatched LPIPS, so `batch` is a pure speed knob."""
    rng = np.random.RandomState(0)
    g = rng.rand(64, 64, 11).astype(np.float32)
    p = np.clip(g + rng.randn(64, 64, 11).astype(np.float32) * 0.05, 0, 1)
    idx = list(range(11))
    a, _ = per_slice(g, p, idx, device=device, batch=32)
    b, _ = per_slice(g, p, idx, device=device, batch=1)
    d = float(np.abs(a - b).max())
    assert d <= tol, f"LPIPS batch invariance violated: max|diff| = {d:.3e}"
    return d
