"""
ir3cx/xai.py -- differentiable, decomposed IR3C for ANY interpolant and ANY backbone.

Generalises IR3C_Brats_XAI_MI/scripts/xai_core.py (copied logic, re-implemented here):

  acq (K,H,W acquired intensities)
    -> anchor_unclipped = W @ acq          W = EXACT interpolation operator (D x K) for `kind`
    -> anchor = clip(anchor_unclipped)     ONLY where production clips (bilinear, bicubic, cubic)
    -> x6 = [sparse, anchor, known, alpha, gap_n, near_n]   (the anchor IS the input channel)
    -> raw = head(unet(pad(x6)))            backbone-agnostic padding (core.raw_padded)
    -> delta = s*tanh(raw); delta_m = delta*missing
    -> pre_dc = anchor + delta_m ; final = clip(pre_dc) ; final[acquired] = acq   (hard copy)

The interpolation operator is linear in the acquired data, so W is exact (float64), including
the Keys weights in index coordinates p(z), boundary clamping, and the not-a-knot spline basis.
FIDELITY IS NOT ASSUMED: `verify()` compares every tensor with the production inference
(core.reconstruct -> interpolants.build_x0) and the result gates every use.
Positional channels depend on the mask only and are constant along any IG path.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import interp1d

from ir3cx import core, models
from ir3cx.orig import ir2_components as C
from ir3cx.orig import nonuniform_method_adapter as A
from ir3cx.orig import protocol as P

D_DEFAULT = 153
CLIPPED_KINDS = ("bilinear", "bicubic", "cubic")       # production applies np.clip(·,0,1) to x0


# --------------------------------------------------------------------------- operator
def interp_weights(ret, kind, D=D_DEFAULT):
    """W[z, k]: weight of acquired slice ret[k] in output slice z (float64, exact)."""
    ret = sorted(int(r) for r in ret)
    K = len(ret)
    W = np.zeros((D, K))
    pos = {r: k for k, r in enumerate(ret)}
    for r, k in pos.items():
        W[r, k] = 1.0
    miss = P.missing_of(ret, D)
    if kind == "cubic":
        f = interp1d(np.asarray(ret, float), np.eye(K), kind="cubic", axis=1)
        for z in miss:
            W[z] = f(float(z))
        return W
    for z in miss:
        l, r = A.neighbours(ret, z)
        if kind == "linear":
            a = (z - l) / (r - l)
            W[z, pos[l]], W[z, pos[r]] = 1 - a, a
        elif kind == "nearest":
            W[z, pos[l] if (z - l) <= (r - z) else pos[r]] = 1.0
        elif kind in ("bilinear", "bicubic"):
            p = A.lr_coordinate(ret, z)
            b = int(np.floor(p)); t = p - b
            if kind == "bilinear":
                idx = np.clip([b, b + 1], 0, K - 1); w = np.array([1 - t, t])
            else:
                idx = np.clip([b - 1, b, b + 1, b + 2], 0, K - 1)
                w = A.keys_kernel(np.array([t + 1.0, t, 1.0 - t, 2.0 - t])); w = w / w.sum()
            for wi, ii in zip(w, idx):
                W[z, ii] += wi
        else:
            raise ValueError(kind)
    return W


class Preprocess:
    def __init__(self, ret, kind, D=D_DEFAULT, device="cuda"):
        self.ret = sorted(int(r) for r in ret); self.kind = kind; self.D = D; self.device = device
        self.W = torch.from_numpy(interp_weights(self.ret, kind, D)).to(device)          # float64
        known = np.zeros(D, bool); known[self.ret] = True
        self.known_np = known
        self.known_t = torch.from_numpy(known.astype(np.float32)).to(device)
        pr = C.profiles_log(self.ret, D)
        self.prof = {k: torch.from_numpy(np.asarray(v, np.float32)).to(device) for k, v in pr.items()}
        self.rows = torch.from_numpy(np.asarray(self.ret, np.int64)).to(device)

    def _taps(self):
        """Per missing slice, the production taps (positions within ret) and weights, in the
        production dtype and summation order (see anchor())."""
        if hasattr(self, "_tap_cache"):
            return self._tap_cache
        ret, K, D = self.ret, len(self.ret), self.D
        pos = {r: k for k, r in enumerate(ret)}
        taps = []
        for z in P.missing_of(ret, D):
            if self.kind in ("linear", "nearest"):
                l, r = A.neighbours(ret, z)
                if self.kind == "linear":
                    a = (z - l) / (r - l)
                    taps.append((z, [pos[l], pos[r]], [1 - a, a]))
                else:
                    taps.append((z, [pos[l] if (z - l) <= (r - z) else pos[r]], [1.0]))
            elif self.kind in ("bilinear", "bicubic"):
                p_ = A.lr_coordinate(ret, z); b = int(np.floor(p_)); t = p_ - b
                if self.kind == "bilinear":
                    taps.append((z, [int(np.clip(b, 0, K - 1)), int(np.clip(b + 1, 0, K - 1))], [1.0 - t, t]))
                else:
                    idx = np.clip([b - 1, b, b + 1, b + 2], 0, K - 1)
                    w = A.keys_kernel(np.array([t + 1.0, t, 1.0 - t, 2.0 - t])); w = w / w.sum()
                    taps.append((z, [int(i) for i in idx], [float(v) for v in w]))
        self._tap_cache = taps
        return taps

    def anchor(self, acq):
        """Production-exact anchor. TF32 convolutions downstream turn a 1-ulp difference here
        into ~1e-4 output differences, so the arithmetic mirrors production exactly:
          linear   float32: f32(1-a)*l + f32(a)*r          (image_residual.inputs)
          bilinear float32: f32(1-t)*lo + f32(t)*hi          (interpolants.bilinear_z)
          nearest  copy
          bicubic  float32 tap products, float64 sequential accumulation, -> float32, clip
          cubic    float64 spline basis (scipy interp1d not-a-knot), -> float32, clip
        Gradients are those of the same linear operator."""
        if self.kind == "cubic":
            un = torch.einsum("dk,khw->dhw", self.W, acq.double()).float()
        else:
            out = self.sparse(acq)
            rows = []
            for z, idx, w in self._taps():
                if self.kind in ("linear", "bilinear"):
                    v = (acq[idx[0]] * torch.tensor(np.float32(w[0]), device=acq.device, dtype=acq.dtype)
                         + acq[idx[1]] * torch.tensor(np.float32(w[1]), device=acq.device, dtype=acq.dtype))
                elif self.kind == "nearest":
                    v = acq[idx[0]]
                else:
                    acc = torch.zeros_like(acq[0], dtype=torch.float64)
                    for wi, ii in zip(w, idx):
                        # numpy: float64 scalar * float32 array -> float32 product, then += into
                        # the float64 accumulator (value-based casting, measured)
                        prod = acq[ii] * torch.tensor(np.float32(wi), device=acq.device, dtype=acq.dtype)
                        acc = acc + prod.double()
                    v = acc.float()
                rows.append((z, v))
            zs = torch.tensor([z for z, _ in rows], device=acq.device, dtype=torch.long)
            un = out.index_copy(0, zs, torch.stack([v for _, v in rows], 0)) if rows else out
        cl = torch.clamp(un, 0.0, 1.0) if self.kind in CLIPPED_KINDS else un
        return un, cl

    def sparse(self, acq):
        out = acq.new_zeros((self.D,) + tuple(acq.shape[1:]))
        return out.index_copy(0, self.rows, acq)

    def channels(self, acq, anchor=None, sparse=None):
        D, H, W = self.D, int(acq.shape[1]), int(acq.shape[2])
        un, cl = self.anchor(acq)
        a = cl if anchor is None else anchor
        s = self.sparse(acq) if sparse is None else sparse
        bc = lambda v: v.view(D, 1, 1).expand(D, H, W)
        x6 = torch.stack([s, a, bc(self.prof["known"]), bc(self.prof["alpha"]),
                          bc(self.prof["gap_n"]), bc(self.prof["near_n"])], 0)
        return x6[None], un, cl


class Decomposed(torch.nn.Module):
    """net + exact interpolation operator, every intermediate exposed."""

    def __init__(self, net, pre: Preprocess):
        super().__init__()
        self.net = net; self.pre = pre

    def forward(self, acq, corr_input=None):
        """`corr_input=(acq_c)` feeds a DIFFERENT acquired array to the correction branch only
        (context interventions); the anchor and the hard copy always use `acq`."""
        x6_src = acq if corr_input is None else corr_input
        x6, _, _ = self.pre.channels(x6_src)
        un, anchor = self.pre.anchor(acq)
        raw = core.raw_padded(self.net, x6)[0, 0]
        delta = self.net.residual_scale * torch.tanh(raw)
        miss = (1.0 - self.pre.known_t).view(-1, 1, 1)
        dm = delta * miss
        pre_dc = anchor + dm
        fin = torch.clamp(pre_dc, 0.0, 1.0)
        k = self.pre.known_t.view(-1, 1, 1)
        fin = torch.where(k > 0.5, self.pre.sparse(acq), fin)
        return dict(anchor_unclipped=un, anchor=anchor, raw=raw, delta=delta, delta_masked=dm,
                    pre_dc=pre_dc, final=fin)


# --------------------------------------------------------------------------- loading
def load_checkpoint(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    variant = ck.get("variant", "original")
    spec = ck.get("simplified_spec")
    if variant == "simplified" and spec is None:
        # the trainer stores the simplified architecture in `arch` (channels + removed skips)
        ar = ck.get("arch") or {}
        spec = dict(channels=list(ar.get("channels", [32, 64, 128, 256])), remove_skips=list(ar.get("remove_skips", [])))
    m = models.build(variant, residual_scale=float(ck["residual_scale"]), spec=spec)
    m.load_state_dict(ck["state_dict"])
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    kind = ck.get("initial_interpolation", "linear")
    if kind in (None, "linear (implicit, IR3)"):
        kind = "linear"
    return m, dict(path=path, variant=variant, kind=kind, epoch=ck.get("epoch"), step=ck.get("step"))


def acq_of(gt_hwd, ret, device="cuda"):
    return torch.from_numpy(np.moveaxis(gt_hwd, 2, 0)[np.asarray(sorted(ret))].copy()).to(device)


def to_hwd(t):
    return np.moveaxis(t.detach().float().cpu().numpy(), 0, 2)


@torch.no_grad()
def verify(net, kind, gt, ret, D=D_DEFAULT, device="cuda"):
    """max |difference| of final / anchor / delta vs production inference."""
    x, x0, d, _ = core.reconstruct(net, gt, ret, D, device, kind)
    o = Decomposed(net, Preprocess(ret, kind, D, device))(acq_of(gt, ret, device))
    return dict(final=float(np.abs(to_hwd(o["final"]) - x).max()),
                anchor=float(np.abs(to_hwd(o["anchor"]) - x0).max()),
                delta=float(np.abs(to_hwd(o["delta_masked"]) - d).max()))


def smoothed_baseline(a, k=15, sigma=6.0):
    """Original XAI protocol: heavy in-plane Gaussian (k=15, sigma=6) of the SAME acquisitions."""
    x = torch.arange(k, device=a.device, dtype=a.dtype) - k // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    y = F.conv2d(a[:, None], g.view(1, 1, 1, k), padding=(0, k // 2))
    return F.conv2d(y, g.view(1, 1, k, 1), padding=(k // 2, 0))[:, 0]
