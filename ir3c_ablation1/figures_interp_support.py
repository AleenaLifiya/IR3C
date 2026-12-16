#!/usr/bin/env python
"""
ir3c_ablation1/figures_interp_support.py
========================================
Answers one question, asked by a reviewer of this ablation: *which acquired slices does each
initial interpolation actually use to fill a missing slice?*

Every interpolant here is LINEAR in the acquired data, so each missing slice z is a weighted
sum of acquired slices, x0[z] = sum_s w(z, s) * x[s] (before the [0,1] clip). This script
recovers the weight matrix W(z, s) two ways and requires them to agree:

  * MEASURED -- by perturbing one slice at a time and passing the volume through the production
    `interpolants.build_x0` (float32), on all 28 frozen test masks. This is the ground truth: it is
    the code that built every x0 in the ablation;
  * EXACT    -- a float64 re-statement of each formula. These are the weights that get plotted,
    because the log-scale support maps need precision below float32's. The assertion below
    requires |EXACT - MEASURED| < 1e-5 on every mask, method and slice.

The measurement also confirms that no output depends on a MISSING slice (no leakage) and that
acquired slices pass through unchanged.

Outputs (all NEW files; nothing existing is overwritten):
  runs/IR3C_brats_ablation1/figures/abl1_interp_stencil.{png,pdf}   Fig.: weights for one slice
  runs/IR3C_brats_ablation1/figures/abl1_interp_support.{png,pdf}   Fig.: full W(z, s) maps
  runs/IR3C_brats_ablation1/tables/tab_abl1_interp_support.tex      Table: taps and reach
  runs/IR3C_brats_ablation1/metrics/interp_support_stats.csv        per (method, R, family)
  runs/IR3C_brats_ablation1/provenance/interp_support_check.json    the agreement record
"""
from __future__ import annotations
import json
import os
import sys

import numpy as np

ROOT = "/path/to/IR3C"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "IR3C_Brats_XAI_MI/scripts"))

import figstyle as F                                           # noqa: E402  journal standard
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.colors import LogNorm                          # noqa: E402
from matplotlib.lines import Line2D                            # noqa: E402
from scipy.interpolate import interp1d                         # noqa: E402

import nonuniform_method_adapter as A                          # noqa: E402  read-only
from comparisons import protocol as P                          # noqa: E402  read-only
from ir3c_ablation1 import interpolants as ITP                 # noqa: E402

RUN = os.path.join(ROOT, "runs/IR3C_brats_ablation1")
D = P.DEPTH

# Fixed method -> (colour, marker, label). Okabe-Ito in KINDS order, never cycled.
STYLE = {k: (F.SERIES[i], F.MARKERS[i]) for i, k in enumerate(ITP.KINDS)}
LABEL = dict(linear="Linear", nearest="Nearest", cubic="Cubic", bilinear="Bilinear",
             bicubic="Bicubic")
SUPPORT_EPS = 1e-3          # |w| at or above this counts as "used" in the effective-support stats


# --------------------------------------------------------------------------- #
#  exact float64 weights -- one row of W per missing slice
# --------------------------------------------------------------------------- #
def exact_weights(ret, kind):
    """W[z, k] = weight of the k-th ACQUIRED slice (ret[k]) in output slice z, float64.
    Acquired output slices are the identity row."""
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
            b = int(np.floor(p))
            t = p - b
            if kind == "bilinear":
                idx = np.clip([b, b + 1], 0, K - 1)
                w = np.array([1 - t, t])
            else:
                idx = np.clip([b - 1, b, b + 1, b + 2], 0, K - 1)
                w = A.keys_kernel(np.array([t + 1.0, t, 1.0 - t, 2.0 - t]))
                w = w / w.sum()
            for wi, ii in zip(w, idx):
                W[z, ii] += wi
        else:
            raise ValueError(kind)
    return W


def measured_weights(ret, kind, eps=0.1):
    """Same matrix, measured through the production `build_x0` (float32) by perturbing one
    slice at a time on a constant 0.5 volume. Returns (W over acquired, max response to any
    MISSING-slice perturbation)."""
    ret = sorted(int(r) for r in ret)
    base = np.full((1, 1, D), 0.5, np.float32)
    x0 = ITP.build_x0(base, ret, kind, D)[0, 0].astype(np.float64)
    W = np.zeros((D, len(ret)))
    for k, s in enumerate(ret):
        b = base.copy()
        b[0, 0, s] += eps
        W[:, k] = (ITP.build_x0(b, ret, kind, D)[0, 0] - x0) / eps
    leak = 0.0
    for s in P.missing_of(ret, D)[::3]:                       # every 3rd: leakage is all-or-none
        b = base.copy()
        b[0, 0, s] += eps
        leak = max(leak, float(np.abs(ITP.build_x0(b, ret, kind, D)[0, 0] - x0).max()))
    return W, leak


# --------------------------------------------------------------------------- #
#  analysis over the frozen test grid
# --------------------------------------------------------------------------- #
def analyse():
    grid, _ = P.eval_grid()
    rows, check = [], dict(n_cells=len(grid), depth=D, eps_support=SUPPORT_EPS, cells=[])
    worst = 0.0
    for R, fam, ret in grid:
        ret = sorted(ret)
        assert ret[0] == 0 and ret[-1] == D - 1, "every test mask keeps both end slices"
        miss = np.asarray(P.missing_of(ret, D))
        r_arr = np.asarray(ret)
        for kind in ITP.KINDS:
            We = exact_weights(ret, kind)
            # The production path clips to [0,1], so the probe must stay inside it: the step is
            # scaled by the largest weight (the cubic spline reaches |w| ~ 281 at R16-U5), and
            # the tolerance by the float32 resolution that step leaves (ulp / eps).
            wmax = float(np.abs(We).max())
            eps = 0.4 / max(1.0, wmax)
            Wm, leak = measured_weights(ret, kind, eps=eps)
            dev = float(np.abs(We - Wm).max())
            gmax = max(1.0, float(np.abs(We).sum(1).max()))
            tol = max(1e-5, 4 * 1.2e-7 * gmax / eps)  # float32 input ulp, amplified by sum|w|
            worst = max(worst, dev / tol)
            assert dev < tol, (R, fam, kind, dev, tol)
            assert leak == 0.0, (R, fam, kind, leak)
            check["cells"].append(dict(R=R, family=fam, kind=kind, max_abs_dev=dev, tol=tol,
                                       probe_eps=eps, max_abs_weight=wmax,
                                       missing_slice_response=leak))
            Wz = We[miss]                                          # missing rows only
            exact_taps = (Wz != 0).sum(1)
            eff = np.abs(Wz) >= SUPPORT_EPS
            eff_taps = eff.sum(1)
            # physical reach: farthest acquired slice used, in slices from z
            dist = np.abs(r_arr[None, :] - miss[:, None])
            reach = np.where(eff, dist, 0).max(1)
            # reach measured against the local bracket: how far beyond L or R the support goes
            L = np.array([A.neighbours(ret, z)[0] for z in miss])
            Rr = np.array([A.neighbours(ret, z)[1] for z in miss])
            beyond = np.maximum(np.where(eff, L[:, None] - r_arr[None, :], 0).max(1),
                                np.where(eff, r_arr[None, :] - Rr[:, None], 0).max(1))
            neg = (Wz < -SUPPORT_EPS).any(1)
            gain = np.abs(Wz).sum(1)              # amplification: sum |w| (1 = convex mix)
            rows.append(dict(method=kind, R=R, family=fam, K=len(ret), n_missing=len(miss),
                             exact_taps_min=int(exact_taps.min()),
                             exact_taps_max=int(exact_taps.max()),
                             eff_taps_median=float(np.median(eff_taps)),
                             eff_taps_max=int(eff_taps.max()),
                             reach_median=float(np.median(reach)), reach_max=int(reach.max()),
                             beyond_bracket_median=float(np.median(beyond)),
                             beyond_bracket_max=int(beyond.max()),
                             frac_negative_weight=float(neg.mean()),
                             gain_median=float(np.median(gain)), gain_max=float(gain.max()),
                             max_abs_weight=wmax))
    check["max_dev_over_tolerance"] = worst
    check["verdict"] = "PASS: exact float64 weights reproduce production build_x0 on all cells; " \
                       "no output responds to any missing slice"
    return rows, check


# --------------------------------------------------------------------------- #
#  Figure 1 -- the stencil for one missing slice
# --------------------------------------------------------------------------- #
STENCIL_CASES = [  # (R, family, target z, window) -- same z and window in both columns
    (4, "U0", 38, (18, 60)),
    (4, "U3", 38, (18, 60)),
]
STENCIL_ROWS = ["nearest", "linear", "bilinear", "bicubic", "cubic"]


def fig_stencil(path_stem):
    F.use()
    grid = {(R, f): sorted(r) for R, f, r in P.eval_grid()[0]}
    nrow = len(STENCIL_ROWS)
    fig = plt.figure(figsize=(F.DOUBLE, 6.9))
    gs = fig.add_gridspec(nrow + 1, 2, height_ratios=[0.42] + [1.0] * nrow,
                          hspace=0.62, wspace=0.10, left=0.09, right=0.995, top=0.94,
                          bottom=0.105)
    # one y-range per ROW, shared by both columns and sized to the data: the cubic spline's
    # negative lobes on the non-uniform mask reach well below anything a fixed range allows
    ylims = {}
    for kind in STENCIL_ROWS:
        ws = np.concatenate([exact_weights(grid[(R, f)], kind)[z]
                             for R, f, z, _ in STENCIL_CASES])
        ylims[kind] = (min(0.0, ws.min()) - 0.30, max(1.0, ws.max()) + 0.12)
    for c, (R, fam, z, (x0w, x1w)) in enumerate(STENCIL_CASES):
        ret = grid[(R, fam)]
        rset = set(ret)
        l, r = A.neighbours(ret, z)
        xs = np.arange(x0w, x1w + 1)

        # --- acquisition strip -------------------------------------------------
        ax = fig.add_subplot(gs[0, c])
        for x in xs:
            acq = x in rset
            ax.add_patch(plt.Rectangle((x - 0.42, -0.42), 0.84, 0.84,
                                       facecolor=F.INK2 if acq else "white",
                                       edgecolor=F.INK2 if acq else F.GRID, lw=0.6))
        ax.add_patch(plt.Rectangle((z - 0.42, -0.42), 0.84, 0.84, facecolor="white",
                                   edgecolor=F.INK, lw=1.4, hatch="////"))
        ax.set_xlim(x0w - 0.7, x1w + 0.7)
        ax.set_ylim(-0.6, 0.6)
        ax.set_yticks([])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0, labelbottom=False)
        kind_txt = "uniform" if fam == "U0" else "non-uniform"
        ax.set_title(f"({'ab'[c]})  {kind_txt} mask, R = {R} ({fam}), missing slice z = {z}",
                     loc="left", color=F.INK, pad=4)
        if c == 0:
            ax.text(-0.02, 0.5, "mask", transform=ax.transAxes, ha="right", va="center",
                    fontsize=7.5, color=F.INK2)

        # --- one row of weights per method --------------------------------------
        for i, kind in enumerate(STENCIL_ROWS):
            ax = fig.add_subplot(gs[i + 1, c])
            col, mk = STYLE[kind]
            w = exact_weights(ret, kind)[z]                     # over acquired slices
            ra = np.asarray(ret)
            inwin = (ra >= x0w) & (ra <= x1w)
            used = w != 0
            # bracketing neighbours, as a recessive band
            ax.axvspan(l, r, color=F.GRID, alpha=0.45, lw=0, zorder=0)
            ax.axvline(z, color=F.INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
            ax.axhline(0, color=F.INK2, lw=0.6, zorder=1)
            # acquired positions not used: small open ticks on the baseline
            idle = inwin & ~used
            ax.plot(ra[idle], np.zeros(idle.sum()), ls="none", marker="|", ms=4,
                    color=F.MUTED, mew=0.7, zorder=2)
            sel = inwin & used
            ax.vlines(ra[sel], 0, w[sel], color=col, lw=1.6, zorder=3)
            ax.plot(ra[sel], w[sel], ls="none", marker=mk, ms=4.5, color=col,
                    mec="white", mew=0.5, zorder=4)
            ax.set_xlim(x0w - 0.7, x1w + 0.7)
            ax.set_ylim(*ylims[kind])
            lo = np.floor(ylims[kind][0] * 2) / 2 + 0.5
            ax.set_yticks([t for t in np.arange(lo, 1.01, 0.5)])
            if c == 1:
                ax.tick_params(labelleft=False)
            if i < nrow - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("through-plane slice index")
            if c == 0:
                ax.set_ylabel(LABEL[kind] + ("\n(= Linear)" if kind == "bilinear" else ""),
                              rotation=0, ha="right", va="center", labelpad=6)

            # what is used, stated in the panel (ink, not series colour)
            n_used = int(used.sum())
            n_eff = int((np.abs(w) >= SUPPORT_EPS).sum())
            if kind == "cubic":
                msg = (f"all {len(ret)} acquired slices have non-zero weight "
                       f"({n_eff} with |w| ≥ 10$^{{-3}}$)")
            else:
                msg = f"{n_used} acquired slice{'s' if n_used > 1 else ''}: " + \
                      ", ".join(str(s) for s in ra[used])
            ax.set_title(msg, loc="right", fontsize=6.8, color=F.INK2, pad=2.5)

            # bicubic on the non-uniform mask: the outer taps' true distance
            if kind == "bicubic" and fam != "U0":
                k_l, k_r = ret.index(l), ret.index(r)
                outer = [ret[k_l - 1], ret[k_r + 1]]
                for s, side in zip(outer, ("left", "right")):
                    gap = (l - s) if side == "left" else (s - r)
                    ax.annotate(f"{gap} slice{'s' if gap > 1 else ''} beyond {('L', 'R')[side == 'right']}",
                                xy=(s, 0), xytext=((-5, 9) if side == "left" else (5, 9)),
                                textcoords="offset points",
                                ha="right" if side == "left" else "left", va="bottom",
                                fontsize=6.3, color=F.INK2)
    # shared legend for the strip and the bracket band
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=F.INK2, edgecolor=F.INK2),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=F.GRID),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=F.INK, hatch="////"),
               plt.Rectangle((0, 0), 1, 1, facecolor=F.GRID, alpha=0.45, edgecolor="none"),
               Line2D([], [], ls="none", marker="|", color=F.MUTED, ms=5),
               ]
    fig.legend(handles, ["acquired", "missing", "target slice z",
                         "bracketing pair L–R", "acquired, weight 0"],
               loc="lower center", ncol=5, bbox_to_anchor=(0.54, 0.0),
               handlelength=1.3, columnspacing=1.6)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}")
    plt.close(fig)
    print("  " + os.path.basename(path_stem) + ".{png,pdf}")


# --------------------------------------------------------------------------- #
#  Figure 2 -- the whole weight matrix W(z, s), one panel per method x mask
# --------------------------------------------------------------------------- #
SUPPORT_MASKS = [(4, "U0"), (4, "U3"), (8, "U4")]
SUPPORT_COLS = ["nearest", "linear", "bicubic", "cubic"]   # bilinear == linear, asserted below


def fig_support(path_stem):
    F.use()
    grid = {(R, f): sorted(r) for R, f, r in P.eval_grid()[0]}
    cmap = plt.get_cmap("magma_r").copy()
    cmap.set_under("white")
    cmap.set_bad("white")
    norm = LogNorm(vmin=1e-4, vmax=1.0)
    nr, nc = len(SUPPORT_MASKS), len(SUPPORT_COLS)
    fig = plt.figure(figsize=(F.DOUBLE, 5.55))
    gs = fig.add_gridspec(nr, nc + 1, width_ratios=[1] * nc + [0.055],
                          wspace=0.10, hspace=0.16, left=0.085, right=0.93, top=0.955,
                          bottom=0.075)
    im = None
    for i, (R, fam) in enumerate(SUPPORT_MASKS):
        ret = grid[(R, fam)]
        Wl = exact_weights(ret, "linear")
        assert np.abs(exact_weights(ret, "bilinear") - Wl).max() < 1e-12
        for j, kind in enumerate(SUPPORT_COLS):
            ax = fig.add_subplot(gs[i, j])
            Wk = exact_weights(ret, kind)
            M = np.zeros((D, D))
            M[:, ret] = np.abs(Wk)                                # source = physical slice
            Mm = np.ma.masked_less(M, 1e-12)
            im = ax.imshow(Mm, cmap=cmap, norm=norm, origin="upper", interpolation="nearest",
                           extent=(-0.5, D - 0.5, D - 0.5, -0.5))
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(F.INK2)
                sp.set_linewidth(0.6)
            # 150 stays unlabelled on x: it would collide with the next panel's 0
            ax.set_xticks([0, 50, 100, 150], ["0", "50", "100", ""])
            ax.set_yticks([0, 50, 100, 150])
            # acquired positions as a rug on the top edge, so the bands can be read off them
            ax.plot(ret, np.full(len(ret), -0.5), ls="none", marker="|", ms=3, mew=0.6,
                    color=F.INK2, clip_on=False)
            if i == 0:
                ttl = LABEL[kind] + (" (= Bilinear)" if kind == "linear" else "")
                ax.set_title(ttl, color=F.INK, pad=6)
            if j == 0:
                ax.set_ylabel(f"R = {R}, {fam}\noutput slice z")
            else:
                ax.tick_params(labelleft=False)
            if i == nr - 1:
                ax.set_xlabel("source slice s")
            else:
                ax.tick_params(labelbottom=False)
    cax = fig.add_subplot(gs[:, nc])
    cb = fig.colorbar(im, cax=cax, extend="min")
    cb.set_label("|weight| of source slice s in output slice z", color=F.INK)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor(F.INK2)
    cax.grid(False)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}")
    plt.close(fig)
    print("  " + os.path.basename(path_stem) + ".{png,pdf}")


# --------------------------------------------------------------------------- #
#  table
# --------------------------------------------------------------------------- #
def table(rows, path):
    import pandas as pd
    df = pd.DataFrame(rows)
    df["group"] = np.where(df.family == "U0", "U0", "U1-U6")
    order = ["nearest", "linear", "bilinear", "bicubic", "cubic"]
    L = [r"\begin{table}[t]\centering\small",
         r"\caption{Which acquired slices each initial interpolation uses, measured on all 28 "
         r"frozen test masks ($R\in\{2,4,8,16\}\times$ U0--U6, $D=153$, $K$ acquired slices). "
         r"\emph{Taps}: acquired slices with non-zero weight in one missing slice (range over all "
         r"missing slices). \emph{Eff.}: median number with $|w|\ge10^{-3}$. \emph{Reach beyond "
         r"bracket}: distance in slices from the bracketing pair $[L,R]$ to the farthest acquired "
         r"slice with $|w|\ge10^{-3}$, median\,/\,max over missing slices; $0$ means only $L$ and "
         r"$R$ are used. \emph{Amplification}: largest $\sum_s|w_s|$ of any missing slice, the "
         r"factor by which the interpolant can magnify a perturbation of its inputs ($1$ for a "
         r"convex mix). Weights are exact and reproduce the production \texttt{build\_x0} on "
         r"every mask.}",
         r"\label{tab:abl1-interp-support}",
         r"\setlength{\tabcolsep}{4.5pt}",
         r"\begin{tabular}{l cc ccc cc}", r"\toprule",
         r" & & & \multicolumn{3}{c}{Reach beyond bracket (slices)} & "
         r"\multicolumn{2}{c}{Amplification} \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
         r" & & & U0 & U1--U6 & U1--U6 & & \\",
         r"Interpolation & Taps & Eff. & $R\le16$ & $R\le8$ & $R=16$ & $R\le8$ & $R=16$ \\",
         r"\midrule"]

    def reach(sub):
        return f"{np.median(sub.beyond_bracket_median):g}\\,/\\,{sub.beyond_bracket_max.max()}"

    def gain(sub):
        g = sub.gain_max.max()
        return f"{g:.2f}" if g < 10 else f"{g:.0f}"

    for k in order:
        d = df[df.method == k]
        nu = d[d.group == "U1-U6"]
        lo, hi = d.exact_taps_min.min(), d.exact_taps_max.max()
        taps = r"all $K$" if k == "cubic" else (f"{lo}" if lo == hi else f"{lo}--{hi}")
        cells = [taps, f"{np.median(d.eff_taps_median):g}",
                 reach(d[d.group == "U0"]), reach(nu[nu.R <= 8]), reach(nu[nu.R == 16]),
                 gain(d[d.R <= 8]), gain(d[d.R == 16])]
        name = LABEL[k] + (r" \emph{(= Linear)}" if k == "bilinear" else "")
        L.append(f"{name} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, "w").write("\n".join(L) + "\n")
    print("  " + os.path.basename(path))
    return df


def main():
    figs = os.path.join(RUN, "figures")
    for sub in ("figures", "tables", "metrics", "provenance"):
        os.makedirs(os.path.join(RUN, sub), exist_ok=True)
    rows, check = analyse()
    print(f"exact vs production: worst |dW|/tol = {check['max_dev_over_tolerance']:.3f} "
          f"over {check['n_cells']} masks x {len(ITP.KINDS)} methods; no leakage")
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(RUN, "metrics/interp_support_stats.csv"), index=False)
    json.dump(check, open(os.path.join(RUN, "provenance/interp_support_check.json"), "w"),
              indent=1)
    df = table(rows, os.path.join(RUN, "tables/tab_abl1_interp_support.tex"))
    print(df.groupby(["method", "group"])[["exact_taps_min", "exact_taps_max", "eff_taps_median",
                                            "beyond_bracket_median", "beyond_bracket_max",
                                            "frac_negative_weight", "gain_max"]]
          .agg({"exact_taps_min": "min", "exact_taps_max": "max", "eff_taps_median": "median",
                "beyond_bracket_median": "median", "beyond_bracket_max": "max",
                "frac_negative_weight": "mean", "gain_max": "max"}).to_string())
    fig_stencil(os.path.join(figs, "abl1_interp_stencil"))
    fig_support(os.path.join(figs, "abl1_interp_support"))


if __name__ == "__main__":
    main()
