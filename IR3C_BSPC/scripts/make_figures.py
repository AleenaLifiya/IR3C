#!/usr/bin/env python
"""Write every data figure of the IR3C MedIA manuscript.

Run:  python scripts/make_figures.py

Style follows IR3C_Brats_XAI_MI/scripts/figstyle.py (Okabe-Ito in fixed order, markers as a
second encoding, recessive axes), with two changes for the Elsevier two-column layout: STIX serif
to match the journal body font, and widths set to the two-column journal column (3.30 in) and text
block (6.84 in) so figures are drawn at the size they are printed.

Rules applied to every panel
  * every plotted mean has a 95% confidence interval across subjects;
  * ticks only at values that were actually run;
  * one shared intensity window and one shared error scale per image figure;
  * no titles inside figures; the caption carries the description;
  * qualitative examples use a rule fixed before looking at images (median subject).
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import nibabel as nib
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

# ------------------------------------------------------------------ style
BLUE, VERM, GREEN, PURPLE, ORANGE, SKY = ("#0072B2", "#D55E00", "#009E73", "#CC79A7",
                                          "#E69F00", "#56B4E9")
GREY, INK, INK2, MUTED, GRIDC = "#8a8f98", "#1a1a1a", "#4b5563", "#6b7280", "#dde1e6"
SINGLE, DOUBLE = 3.30, 6.84

# one identity per method, used in every figure
STYLE = {
    "IR3C":    dict(color=BLUE,   marker="o", ls="-",  lw=1.8, zorder=6),
    "SAINT":   dict(color=VERM,   marker="s", ls="-",  lw=1.3, zorder=5),
    "SAINT-B": dict(color=VERM,   marker="s", ls="--", lw=1.1, zorder=5, mfc="white"),
    "I3Net":   dict(color=GREEN,  marker="^", ls="-",  lw=1.3, zorder=4),
    "I3Net-B": dict(color=GREEN,  marker="^", ls="--", lw=1.1, zorder=4, mfc="white"),
    "ArSSR":   dict(color=PURPLE, marker="D", ls="-",  lw=1.3, zorder=4),
    "DCSRN":   dict(color=ORANGE, marker="v", ls="-",  lw=1.3, zorder=3),
    "Linear":  dict(color=GREY,   marker="",  ls="-",  lw=1.2, zorder=2),
    "Bicubic": dict(color=GREY,   marker="",  ls=":",  lw=1.2, zorder=2),
    "Cubic spline": dict(color=GREY, marker="x", ls="--", lw=1.0, zorder=2),
}
LABEL = {"I3Net": "I$^3$Net", "I3Net-B": "I$^3$Net-subset",
         "SAINT-B": "SAINT-subset", "IR3C": "IR3C (ours)"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRIDC, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.markersize": 3.6, "legend.frameon": False, "legend.handlelength": 2.2,
    "figure.dpi": 300, "savefig.dpi": 600, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.015, "text.color": INK, "axes.labelcolor": INK,
    "pdf.fonttype": 42,
})


def save(fig, name, width=None):
    """Save at a fixed page width (default: the journal's double-column width), so every
    figure is included at the same scale and its lettering prints at the same size. The
    content is cropped tightly in height and centred horizontally in the fixed width."""
    from matplotlib.transforms import Bbox
    os.makedirs(C.FIGS, exist_ok=True)
    width = DOUBLE if width is None else width
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.015)
    if tb.width > width + 1e-3:
        print(f"  WARNING {name}: content {tb.width:.2f} in wider than {width:.2f} in")
        width = tb.width
    cx = 0.5 * (tb.x0 + tb.x1)
    bb = Bbox([[cx - width / 2, tb.y0], [cx + width / 2, tb.y1]])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(C.FIGS, f"{name}.{ext}"), bbox_inches=bb)
    plt.close(fig)
    print(f"  figs/{name}.pdf")


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=8.5, fontweight="bold",
            ha="right", va="bottom")


def ci(s):
    s = np.asarray(s, float)
    n = len(s)
    return float(stats.t.ppf(0.975, n - 1) * s.std(ddof=1) / np.sqrt(n))


def plot_series(ax, x, means, cis, key, label=None, dx=0.0):
    st = dict(STYLE[key])
    mfc = st.pop("mfc", st["color"])
    z = st.pop("zorder")
    ax.errorbar(np.asarray(x, float) + dx, means, yerr=cis, color=st["color"],
                marker=st["marker"] or None, ls=st["ls"], lw=st["lw"], mfc=mfc,
                mec=st["color"], mew=0.8, capsize=1.6, elinewidth=0.7, zorder=z,
                label=label or LABEL.get(key, key))


def legend_handles(keys):
    hs = []
    for k in keys:
        st = STYLE[k]
        hs.append(Line2D([], [], color=st["color"], marker=st["marker"] or None, ls=st["ls"],
                         lw=st["lw"], mfc=st.get("mfc", st["color"]), mec=st["color"],
                         mew=0.8, label=LABEL.get(k, k)))
    return hs


SPEC_KEY = {"DCSRN": "DCSRN", "ArSSR": "ArSSR", "I3Net": "I$^3$Net", "SAINT": "SAINT",
            "IR3C": "IR3C", "Linear": "Linear", "Bicubic": "Bicubic",
            "Cubic spline": "Cubic spline"}


# =========================================================================== Fig. 1
def fig_sampling():
    """Job: show the reader the acquisition problem before any method or result.

    (a) the seven frozen test-mask families at R=4 on the BraTS depth;
    (b) slice rejection from a uniform R=2 acquisition.
    The geometry profiles are drawn separately (fig_profiles, appendix), because the
    ablations show they are not what makes the method work.
    """
    z = np.load(os.path.join(C.ROOT, "runs/IR3C_brats_ablation1/config/test_masks.npz"),
                allow_pickle=True)
    D = 153

    def as_ret(a):
        a = np.asarray(a)
        if a.dtype == bool or (a.size == D and set(np.unique(a)) <= {0, 1}):
            return np.flatnonzero(a)
        return np.sort(a.astype(int).ravel())

    sys.path.insert(0, os.path.join(C.ROOT, "IR3C_SliceReject"))
    sys.path.insert(0, C.ROOT)
    import sr_common as SR  # noqa: E402
    import nonuniform_masks as NM  # noqa: E402

    names = {"U0": "U0  uniform", "U1": "U1  mild jitter", "U2": "U2  strong jitter",
             "U3": "U3  random", "U4": "U4  clustered", "U5": "U5  centre-dense",
             "U6": "U6  mixed run lengths"}
    fig = plt.figure(figsize=(DOUBLE, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1], wspace=0.56, left=0.145,
                          right=0.985, top=0.93, bottom=0.16)
    ax = fig.add_subplot(gs[0, 0])
    for i, f in enumerate(C.FAMILIES):
        ret = as_ret(z[f"R4_{f}"])
        y = len(C.FAMILIES) - 1 - i
        ax.add_patch(Rectangle((-0.5, y - 0.36), D, 0.72, color="#eef1f4", lw=0))
        ax.vlines(ret, y - 0.36, y + 0.36, color=INK, lw=0.75)
        g = NM.gap_statistics(list(ret), D)
        ax.text(D + 3, y, f"{g['max_gap']:d}", va="center", ha="left", fontsize=7,
                color=INK2)
    ax.text(D + 3, len(C.FAMILIES) - 0.45, "longest\ngap", va="bottom", ha="left",
            fontsize=7, color=MUTED, linespacing=0.95)
    ax.set_yticks(range(len(C.FAMILIES)))
    ax.set_yticklabels([names[f] for f in C.FAMILIES[::-1]], fontsize=7)
    ax.set_xlim(-1, D + 16)
    ax.set_ylim(-0.6, len(C.FAMILIES) - 0.4)
    ax.set_xticks([0, 50, 100, 150])
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Slice index (153 slices, $R=4$)")
    panel(ax, "a", x=-0.36, y=1.06)

    # (b) rejection: same row height as (a); the free space below holds the colour key
    axb = fig.add_subplot(gs[0, 1])
    base = NM.uniform_retained(D, 2)
    subj = "BraTS-GLI-00047-000"
    rows = [("uniform, $R=2$", base, []),
            ("20% random", *SR.reject_mask(base, subj, 2, "random", 0.2)),
            ("20% burst", *SR.reject_mask(base, subj, 2, "burst", 0.2))]
    for i, (nm, keep, drop) in enumerate(rows):
        y = len(C.FAMILIES) - 1 - i
        axb.add_patch(Rectangle((-0.5, y - 0.36), D, 0.72, color="#eef1f4", lw=0))
        axb.vlines(keep, y - 0.36, y + 0.36, color=INK, lw=0.6)
        if drop:
            axb.vlines(drop, y - 0.36, y + 0.36, color=VERM, lw=1.0)
    n = len(C.FAMILIES)
    axb.set_yticks([n - 1 - i for i in range(len(rows))])
    axb.set_yticklabels([r[0] for r in rows], fontsize=7)
    axb.set_xlim(-1, D + 2)
    axb.set_ylim(-0.6, n - 0.4)
    axb.set_xticks([0, 50, 100, 150])
    axb.tick_params(axis="y", length=0)
    axb.grid(False)
    axb.spines["left"].set_visible(False)
    axb.set_xlabel("Slice index")
    axb.legend(handles=[Line2D([], [], color=INK, lw=1.4, label="acquired and kept"),
                        Line2D([], [], color=VERM, lw=1.8, label="acquired and rejected")],
               loc="lower left", bbox_to_anchor=(0.0, 0.02), handlelength=1.2, fontsize=7)
    panel(axb, "b", x=-0.30, y=1.06)

    save(fig, "fig1_sampling")


def fig_profiles():
    """Job: explain the four geometry profiles to a reader who has never seen them. A worked
    example: a short window of a real test mask, one cell per slice, with the value of every
    profile written in its cell (in slices for g and d; the network receives them
    log-compressed). Cell shading repeats the value, so the pattern of each profile across a
    gap is visible at a glance."""
    z = np.load(os.path.join(C.ROOT, "runs/IR3C_brats_ablation1/config/test_masks.npz"),
                allow_pickle=True)
    D = 153
    ret = [int(v) for v in np.sort(np.asarray(z["R4_U3"]).astype(int).ravel())]
    import image_residual.masks as M  # noqa: E402
    prof = M.positional_profiles(ret, D)
    lo, hi = 55, 73                    # kept 55, 60, 64, 70, 72: gaps of 5, 4, 6 and 2
    zz = np.arange(lo, hi)
    kept = set(r for r in ret if lo <= r < hi)
    rows = [("slice $z$", None, None, None),
            ("kept slice $k_z$", prof["known"], INK, "{:.0f}"),
            ("relative position $\\alpha_z$", prof["alpha"], BLUE, "{:.2f}"),
            ("gap length $g_z$", prof["local_gap"], VERM, "{:.0f}"),
            ("distance to nearest kept $d_z$", prof["nearest"], GREEN, "{:.0f}")]
    from matplotlib.colors import to_rgb
    fig, ax = plt.subplots(figsize=(DOUBLE, 1.75))
    n = len(rows)
    for i, (nm, v, col, fmt) in enumerate(rows):
        y = n - 1 - i
        ax.text(lo - 0.75, y, nm, ha="right", va="center", fontsize=8, color=INK)
        top = None if v is None else max(float(v[lo:hi].max()), 1e-9)
        for zi in zz:
            k = zi in kept
            if v is None:
                fc, txt, tc = (INK if k else "#eef1f4"), str(zi), ("white" if k else INK)
            else:
                val = float(v[zi])
                if k and nm.startswith("kept"):
                    fc, tc = INK, "white"
                elif k:
                    fc, tc = "#f4f5f7", MUTED
                else:
                    a = 0.12 + 0.55 * val / top
                    fc = tuple(1 - a * (1 - c) for c in to_rgb(col)); tc = INK
                txt = fmt.format(val)
                if fmt == "{:.2f}":
                    txt = "0" if val == 0 else txt.lstrip("0")
            ax.add_patch(Rectangle((zi - 0.47, y - 0.42), 0.94, 0.84, color=fc, lw=0))
            ax.text(zi, y, txt, ha="center", va="center", fontsize=7, color=tc)
    ax.set_xlim(lo - 0.5, hi - 0.5)
    ax.set_ylim(-0.6, n - 0.4)
    ax.axis("off")
    fig.subplots_adjust(left=0.30, right=0.995, bottom=0.03, top=0.97)
    save(fig, "figA_profiles")


# =========================================================================== Fig. 3
def fig_uniform():
    """Job: show how each learned method compares with linear interpolation as R grows,
    per dataset, on the uniform grid where every method is defined."""
    keys = ["DCSRN", "ArSSR", "I3Net", "SAINT", "IR3C"]
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.05), sharey=False)
    for j, (ax, ds) in enumerate(zip(axs, C.DATASETS)):
        specs = dict(C.method_specs(ds))
        for k_i, k in enumerate(keys):
            m, e = [], []
            for R in C.TRAIN_R:
                a = C.per_subject(ds, specs[SPEC_KEY[k]], ["U0"], [R])
                b = C.per_subject(ds, specs["Linear"], ["U0"], [R])
                d = (a - b).dropna()
                m.append(d.mean()); e.append(ci(d))
            plot_series(ax, [0, 1, 2], m, e, k, dx=(k_i - 2) * 0.045)
        ax.axhline(0, color=GREY, lw=0.9, zorder=1)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["2", "4", "8"])
        ax.set_xlim(-0.3, 2.3)
        ax.set_xlabel("Reduction factor $R$")
        if j == 0:
            ax.set_ylabel(r"$\Delta$PSNR vs. linear (dB)")
        ax.set_title(C.DS_LABEL[ds], loc="left", fontsize=7.5, color=INK, pad=3)
        panel(ax, "abc"[j], x=-0.04, y=1.0)
    axs[1].legend(handles=legend_handles(keys + ["Linear"]), ncol=6, loc="upper center",
                  bbox_to_anchor=(0.5, -0.30), columnspacing=1.3)
    fig.subplots_adjust(wspace=0.28)
    save(fig, "fig3_uniform")


# =========================================================================== Fig. 4
def fig_families():
    """Job: show that the IR3C margin holds on every irregular family and is largest where
    gaps are longest, alongside the methods that can be run there."""
    keys = ["Cubic spline", "DCSRN", "SAINT", "ArSSR", "I3Net", "IR3C"]
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.1), sharey=False)
    x = np.arange(len(C.FAMILIES))
    for j, (ax, ds) in enumerate(zip(axs, C.DATASETS)):
        specs = dict(C.method_specs(ds))
        for k_i, k in enumerate(keys):
            m, e = [], []
            for f in C.FAMILIES:
                a = C.per_subject(ds, specs[SPEC_KEY[k]], [f])
                b = C.per_subject(ds, specs["Linear"], [f])
                d = (a - b).dropna()
                m.append(d.mean()); e.append(ci(d))
            plot_series(ax, x, m, e, k, dx=(k_i - 2.5) * 0.06)
        ax.axhline(0, color=GREY, lw=0.9, zorder=1)
        ax.axvspan(-0.5, 0.5, color="#f3f5f7", zorder=0, lw=0)
        ax.set_xticks(x); ax.set_xticklabels(C.FAMILIES)
        ax.set_xlim(-0.5, len(C.FAMILIES) - 0.5)
        ax.set_xlabel("Sampling family")
        if j == 0:
            ax.set_ylabel(r"$\Delta$PSNR vs. linear (dB)")
        ax.set_title(C.DS_LABEL[ds], loc="left", fontsize=7.5, color=INK, pad=3)
        panel(ax, "abc"[j], x=-0.04, y=1.0)
    hs = legend_handles(keys + ["Linear"])
    for h in hs:   # U1-U6 through the imputation workaround (P12)
        if h.get_label() in ("SAINT", "I$^3$Net"):
            h.set_label(h.get_label() + "-imputation")
    axs[1].legend(handles=hs, ncol=7, loc="upper center",
                  bbox_to_anchor=(0.5, -0.30), columnspacing=1.0)
    fig.subplots_adjust(wspace=0.28)
    save(fig, "fig4_families")


# =========================================================================== Fig. 5
def fig_rejection():
    """Job: show the crossover. Absolute PSNR against the rejected fraction, per dataset,
    base factor and rejection pattern, for the methods that matter."""
    meth = [("linear", "Linear"), ("ArSSR", "ArSSR"), ("I3Net_impute", "I3Net"),
            ("SAINT_impute", "SAINT"), ("IR3C", "IR3C")]
    ps = [0.0, 0.1, 0.2, 0.3]
    combos = [(2, "random"), (2, "burst"), (4, "random"), (4, "burst")]
    dss = ["BraTS", "OAIZIB", "IXI"]
    fig, axs = plt.subplots(len(dss), 4, figsize=(DOUBLE, 5.6), sharex=True)
    for i, ds in enumerate(dss):
        for j, (R, pat) in enumerate(combos):
            ax = axs[i, j]
            for k_i, (m, key) in enumerate(meth):
                mu, e = [], []
                for p in ps:
                    s = C.sr_per_subject(ds, m, R, pat, p)
                    mu.append(s.mean()); e.append(ci(s))
                plot_series(ax, np.array(ps) * 100, mu, e, key,
                            label=("SAINT-imputation" if key == "SAINT" else
                                   "I$^3$Net-imputation" if key == "I3Net" else None),
                            dx=(k_i - 2) * 0.35)
            ax.set_xticks([0, 10, 20, 30])
            ax.set_xlim(-2.5, 32.5)
            if i == len(dss) - 1:
                ax.set_xlabel("Rejected slices (%)")
            if j == 0:
                ax.set_ylabel(f"{C.DS_LABEL[ds]}\nPSNR (dB)")
            if i == 0:
                ax.set_title(f"$R={R}$, {pat}", fontsize=7.5, color=INK)
            panel(ax, "abcdefghijkl"[i * 4 + j], x=-0.06)
    hs = legend_handles(["Linear", "ArSSR", "I3Net", "SAINT", "IR3C"])
    hs[2].set_label("I$^3$Net-imputation"); hs[3].set_label("SAINT-imputation")
    fig.legend(handles=hs, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.025),
               columnspacing=1.2)
    fig.subplots_adjust(wspace=0.32, hspace=0.22, bottom=0.10)
    save(fig, "fig5_rejection")


# =========================================================================== Fig. 6
def fig_downstream():
    """Job: show downstream consistency on the brain-masked pipeline against the per-R
    ceiling of a perfect reconstruction (P11 + P14): SAINT and IR3C sit together, closest to
    the ceiling, and every method falls away from it as R grows."""
    import pandas as pd
    d = C.ds_p11()
    ce = pd.read_csv(os.path.join(C.ROOT, "runs/IR3C_MedIA_P14_roundtrip_ceiling/"
                                          "per_volume.csv"))
    allm = [("linear", "Linear"), ("bicubic", "Bicubic"), ("DCSRN_mixed", "DCSRN"),
            ("SAINT", "SAINT"), ("ArSSR", "ArSSR"), ("I3Net", "I3Net"),
            ("IR3_matched", "IR3C")]
    # rule: the three methods with the highest mean Dice over WT, TC, ET and R in {2,4,8}
    score = {m: d[(d.method == m) & d.R.isin(C.TRAIN_R)][["WT_dice", "TC_dice", "ET_dice"]]
             .mean().mean() for m, _ in allm}
    top = sorted(score, key=score.get, reverse=True)[:3]
    meth = [x for x in allm if x[0] in top]
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.05))
    for j, (ax, k) in enumerate(zip(axs, ("WT", "TC", "ET"))):
        for k_i, (m, key) in enumerate(meth):
            mu, e = [], []
            for R in C.TRAIN_R:
                s = d[(d.method == m) & (d.R == R)][f"{k}_dice"].dropna()
                mu.append(s.mean()); e.append(ci(s))
            plot_series(ax, [0, 1, 2], mu, e, key, dx=(k_i - 1) * 0.06)
        cl = [ce[ce.R == R][f"{k}_dice"].mean() for R in C.TRAIN_R]
        ax.plot([0, 1, 2], cl, color=INK2, lw=0.8, ls=(0, (1, 1.5)), marker="_", ms=8, zorder=1)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["2", "4", "8"])
        ax.set_xlim(-0.3, 2.3)
        ax.set_ylim(0.930, 1.0)
        ax.set_yticks(np.arange(0.93, 0.995, 0.01))
        ax.set_xlabel("Reduction factor $R$")
        if j == 0:
            ax.set_ylabel("Dice vs. complete-input prediction")
        ax.set_title({"WT": "Whole Tumour", "TC": "Tumour Core",
                      "ET": "Enhancing Tumour"}[k], loc="left", fontsize=7.5, pad=3)
        panel(ax, "abc"[j], x=-0.04, y=1.0)
    hs = legend_handles([k for _, k in meth])
    hs.append(Line2D([], [], color=INK2, lw=0.8, ls=(0, (1, 1.5)),
                     label="ceiling (complete FLAIR)"))
    axs[1].legend(handles=hs,
                  ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.30), columnspacing=1.4)
    fig.subplots_adjust(wspace=0.28)
    save(fig, "fig6_downstream")
    return dict(top3=top, score=score)


# =========================================================================== qualitative
SR_NII = os.path.join(C.ROOT, "runs/IR3C_SliceReject_all/BraTS/nifti")
QUAL_SUBJ = "BraTS-GLI-00080-001"   # IR3C ahead of SAINT on both rows (uniform R4, 30% burst)


def _nii(*p):
    root = SR_NII
    if C.FULLVAL and len(p) == 3 and p[1] in ("SAINT_impute", "I3Net_impute"):
        root = os.path.join(C.P21, "nifti")          # changed picks (P21)
    return np.asanyarray(nib.load(os.path.join(root, *p)).dataobj).astype(np.float32)


def _crop_box(gt, axis):
    m = (gt > 0.02).any(axis=axis)
    ys, xs = np.where(m)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def fig_qualitative():
    """Job: show what the numbers mean on one typical subject along the reconstruction
    axis, where through-plane quality is visible: uniform R=4, then the same acquisition
    after 30% burst rejection. Error is shown on missing slices only, because acquired
    slices are copied exactly by every method."""
    # one classical method, SAINT (strongest comparator at R=4 on BraTS-GLI) and IR3C
    cols = [("linear", "Linear"), ("SAINT_impute", "SAINT"), ("IR3C", "IR3C (ours)")]
    conds = [("R4_none_p00", "$R=4$, uniform"), ("R4_burst_p30", "$R=4$, 30% burst")]
    masks = json.load(open(os.path.join(SR_NII, "masks", f"{QUAL_SUBJ}.json")))
    gt = _nii("GT", f"{QUAL_SUBJ}.nii.gz")
    fg = gt > 0
    D = gt.shape[2]
    # rule fixed in advance: the sagittal plane with the largest foreground area
    x_sag = int(np.argmax(fg.sum(axis=(1, 2))))
    sag_gt = gt[x_sag, :, :].T                            # rows = slice index z
    cols_fg = np.where((sag_gt > 0.02).any(axis=0))[0]
    rows_fg = np.where((sag_gt > 0.02).any(axis=1))[0]
    r0, r1 = max(rows_fg.min() - 2, 0), min(rows_fg.max() + 3, D)
    c0, c1 = max(cols_fg.min() - 2, 0), cols_fg.max() + 3
    sag_gt = sag_gt[r0:r1, c0:c1]

    data = {}
    for ck, _ in conds:
        keep = np.array(masks[ck]["keep"])
        miss = np.ones(D, bool); miss[keep] = False
        miss = miss[r0:r1]
        for m, _ in cols:
            rec = _nii(ck, m, f"{QUAL_SUBJ}.nii.gz")[x_sag, :, :].T[r0:r1, c0:c1]
            e = np.abs(rec - sag_gt)
            valid = (sag_gt > 0) & miss[:, None]
            e_show = np.where(valid, e, np.nan)
            data[(ck, m)] = (rec, e_show, float(e[valid].mean()))
        data[ck] = (keep, masks[ck]["drop"])
    allerr = np.concatenate([data[(ck, m)][1][np.isfinite(data[(ck, m)][1])]
                             for ck, _ in conds for m, _ in cols])
    vmax = float(np.percentile(allerr, 99))

    # upright full-width figure (figure*): four columns at the full text width
    ncol = len(cols) + 1
    h = sag_gt.shape[0] / sag_gt.shape[1]
    WIDE = DOUBLE
    wcol = (WIDE - 0.7) / ncol
    fig = plt.figure(figsize=(WIDE, wcol * h * 4 + 0.75))
    gs = fig.add_gridspec(4, ncol + 1, width_ratios=[1] * ncol + [0.04],
                          wspace=0.03, hspace=0.04, left=0.045, right=0.955, top=0.955,
                          bottom=0.075)
    cmap_err = plt.get_cmap("inferno").copy()
    cmap_err.set_bad("black")

    def show(r, c, img, cmap="gray", vmax_=1.0):
        a = fig.add_subplot(gs[r, c])
        im = a.imshow(img, cmap=cmap, vmin=0, vmax=vmax_, origin="lower",
                      interpolation="nearest", aspect="equal")
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
        return a, im

    for i, (ck, lab) in enumerate(conds):
        keep, drop = data[ck]
        a, _ = show(2 * i, 0, sag_gt)
        if i == 0:
            a.set_title("Reference", fontsize=7.5)
        a.set_ylabel(lab, fontsize=7)
        # acquired slices (ink) and rejected slices (vermillion) as ticks on the left edge
        w = sag_gt.shape[1]
        for zk in keep:
            if r0 <= zk < r1:
                a.plot([-0.5, 0.035 * w], [zk - r0, zk - r0], color="#9aa3ad", lw=0.45)
        for zd in drop:
            if r0 <= zd < r1:
                a.plot([-0.5, 0.07 * w], [zd - r0, zd - r0], color=VERM, lw=0.9)
        a2 = fig.add_subplot(gs[2 * i + 1, 0]); a2.axis("off")
        for j, (m, nm) in enumerate(cols, start=1):
            rec, e, mae = data[(ck, m)]
            a, _ = show(2 * i, j, rec)
            if i == 0:
                a.set_title(nm, fontsize=7.5, fontweight="bold" if m == "IR3C" else "normal")
            a, im = show(2 * i + 1, j, e, cmap=cmap_err, vmax_=vmax)
            a.text(0.97, 0.04, f"MAE {mae:.4f}", transform=a.transAxes, ha="right",
                   va="bottom", color="white", fontsize=7)
        cax = fig.add_subplot(gs[2 * i + 1, ncol])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=7, length=2)
        cb.outline.set_linewidth(0.4)
        cb.set_label("|error|", fontsize=7)
    key = [Line2D([], [], color="#9aa3ad", lw=1.6,
                  label="acquired slice, kept (input to every method)"),
           Line2D([], [], color=VERM, lw=2.4,
                  label="acquired slice, rejected (reconstructed)"),
           Rectangle((0, 0), 1, 1, facecolor="black", edgecolor=INK2, lw=0.5,
                     label="no mark: slice never acquired (reconstructed)")]
    fig.legend(handles=key, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               fontsize=7.5, handlelength=2.0, title="Marks on the left edge of the reference",
               title_fontsize=7.5)
    save(fig, "fig7_qualitative")
    return dict(x_sag=x_sag, vmax=vmax, n_drop=len(masks["R4_burst_p30"]["drop"]),
                mae={f"{ck}:{m}": data[(ck, m)][2] for ck, _ in conds for m, _ in cols})


# =========================================================================== placeholder
# =========================================================================== Fig. 8
P6_DIR = os.path.join(C.ROOT, "runs/IR3C_MedIA_P6_gap_error")
P25_DIR = os.path.join(C.ROOT, "runs/IR3C_BSPC_P25_gap_saint_families")
G_BINS = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 7), (8, 11), (12, 15), (16, 23), (24, 35),
          (36, 999)]
D_BINS = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 9), (10, 15), (16, 999)]
GAP_MIN_SUBJ = 20      # a bin is drawn only if at least this many subjects contribute


def _bin_label(lo, hi):
    return str(lo) if lo == hi else (f"{lo}+" if hi >= 999 else f"{lo}\u2013{hi}")


def gap_table(min_subj=GAP_MIN_SUBJ):
    """Per (mask set, method, geometry variable, bin): PSNR pooled within subject over the
    slices of that bin (SE and foreground counts summed first), then the paired difference
    to linear interpolation, mean and 95% CI across subjects. Slices with no foreground and
    edge slices (no kept slice on one side) are excluded."""
    import glob
    import pandas as pd
    fs = sorted(glob.glob(os.path.join(P6_DIR, "per_slice", "*.csv.gz")))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if C.FULLVAL and os.path.exists(os.path.join(C.P20, "gap", "DONE")):
        # changed SAINT / I3Net picks: their per-slice rows come from P20 (same code)
        n = C.p20("gap")
        k = pd.MultiIndex.from_frame(n[["kind", "cond", "method"]].drop_duplicates())
        drop = pd.MultiIndex.from_frame(d[["kind", "cond", "method"]]).isin(k)
        d = pd.concat([d[~drop], n], ignore_index=True)
    if os.path.exists(os.path.join(P25_DIR, "DONE")):
        # SAINT-imputation on U1-U6 (P25, P18 pick); with native SAINT on U0 it forms one
        # series, as in the sampling-family figure
        p25 = pd.concat([pd.read_csv(f) for f in
                         sorted(glob.glob(os.path.join(P25_DIR, "*.csv.gz")))],
                        ignore_index=True)
        u0 = (d.kind == "grid") & (d.method == "SAINT")
        d.loc[u0, "method"] = "SAINT_impute"
        d = pd.concat([d, p25], ignore_index=True)
    d = d[(d.n_fg > 0) & (d.edge == 0)]
    d["set"] = d.kind.map({"grid": "families", "reject": "rejection"})
    out = []
    for var, bins in (("g_z", G_BINS), ("d_z", D_BINS)):
        b = np.full(len(d), -1)
        for k, (lo, hi) in enumerate(bins):
            b[(d[var] >= lo).values & (d[var] <= hi).values] = k
        d["bin"] = b
        g = d.groupby(["set", "method", "subject", "bin"])[["se_sum", "n_fg"]].sum()
        g["psnr"] = 10 * np.log10(1.0 / (g.se_sum / g.n_fg + 1e-12))
        g = g.psnr.unstack("method")
        for (st, k), sub in g.groupby(level=["set", "bin"]):
            for m in sub.columns:
                pair = (sub[m] - sub["linear"]).dropna()
                if m == "linear" or len(pair) < min_subj:
                    continue
                out.append(dict(set=st, var=var, bin=int(k),
                                label=_bin_label(*bins[int(k)]), method=m,
                                n_subj=len(pair), psnr=float(sub[m].dropna().mean()),
                                psnr_linear=float(sub["linear"].dropna().mean()),
                                delta=float(pair.mean()),
                                ci=ci(pair) if len(pair) > 1 else np.nan))
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(P6_DIR, "gap_bins_summary.csv"), index=False)
    return t, len(fs)


def fig_gap(min_subj=GAP_MIN_SUBJ):
    """Job: show that IR3C's margin over linear interpolation grows with the local gap, on
    the protocol families and on the rejection masks, for every applicable method."""
    t, n_subj = gap_table(min_subj)
    meth = {"families": [("cubic", "Cubic spline"), ("bicubic", "Bicubic"),
                         ("DCSRNmix", "DCSRN"), ("ArSSR", "ArSSR"),
                         ("SAINT_impute", "SAINT"), ("IR3C", "IR3C")],
            "rejection": [("bicubic", "Bicubic"), ("DCSRNmix", "DCSRN"), ("ArSSR", "ArSSR"),
                          ("SAINT_impute", "SAINT"), ("IR3C", "IR3C")]}
    rows = [("families", "U0\u2013U6 test masks"), ("rejection", "rejection masks")]
    cols = [("g_z", "Missing slices in the gap, $m_z=g_z-1$", G_BINS),
            ("d_z", "Distance to nearest kept slice $d_z$ (slices)", D_BINS)]
    fig, axs = plt.subplots(2, 2, figsize=(DOUBLE, 3.9))
    for i, (st, rl) in enumerate(rows):
        for j, (var, xl, bins) in enumerate(cols):
            ax = axs[i, j]
            ax.axhline(0, color=GREY, lw=1.0, zorder=1)
            ms = meth[st]
            for k_i, (m, key) in enumerate(ms):
                z = t[(t.set == st) & (t["var"] == var) & (t.method == m)].sort_values("bin")
                if z.empty:
                    continue
                plot_series(ax, z.bin.values, z.delta.values, z.ci.values, key,
                            label=("SAINT-imputation" if key == "SAINT" else None),
                            dx=(k_i - (len(ms) - 1) / 2) * 0.07)
            used = sorted(t[(t.set == st) & (t["var"] == var)].bin.unique())
            ax.set_xticks(used)
            ax.set_xticklabels([_bin_label(*bins[k]) for k in used], fontsize=7,
                               rotation=(30 if len(used) > 8 else 0))
            ax.set_xlim(min(used) - 0.4, max(used) + 0.4)
            if i == 1:
                ax.set_xlabel(xl)
            if j == 0:
                ax.set_ylabel(f"{rl}\n\u0394PSNR vs. linear (dB)")
            panel(ax, "abcd"[i * 2 + j], x=-0.04)
    hs = legend_handles(["Linear", "Cubic spline", "Bicubic", "DCSRN", "ArSSR", "SAINT",
                         "IR3C"])
    hs[0].set_label("Linear (zero line)"); hs[5].set_label("SAINT-imputation")
    fig.legend(handles=hs, ncol=7, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               columnspacing=1.0)
    fig.subplots_adjust(wspace=0.2, hspace=0.34, bottom=0.15)
    save(fig, "fig8_gap")
    return n_subj


if __name__ == "__main__":
    fig_sampling()
    fig_profiles()
    fig_uniform()
    fig_families()
    fig_rejection()
    top3 = fig_downstream()
    try:
        info = fig_qualitative()
    except FileNotFoundError as e:   # image figures need the reconstructed volumes (not released)
        print(f"skipped fig_qualitative: {e}")
        info = {}
    fig_gap()
    with open(os.path.join(C.PAPER, "scripts", "figure_provenance.json"), "w") as fh:
        json.dump(dict(qualitative_subject=QUAL_SUBJ, downstream=top3, **info), fh, indent=1)
