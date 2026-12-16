"""
Stage 3 — figures.

fig_vbm_main      the IR3C analogue of Kang et al. 2021 Fig. 5:
                  (a) GM-density difference vs reference, FWE-corrected t-map rendered on the
                      fsaverage6 cortical surface (L/R lateral, L/R medial), one column per
                      method, shared colour scale; grey = no significant difference
                  (b) the same comparison for WM, on axial slices over the cohort-mean T1
                      (WM is not cortical, so a surface render would hide it)
fig_vbm_strides   GM surface maps for every method x R (2, 4, 8)
fig_vbm_summary   GM: significant-volume fraction, mean |delta GM probability| (effect
                  size) and total-GM volume bias (95 % CI) vs slice gap, all methods
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import vbm_common as V
sys.path.insert(0, os.path.join(V.PROJECT, "IR3C_Brats_XAI_MI", "scripts"))
import figstyle as FS                                          # noqa: E402
import matplotlib                                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
import nibabel as nib                                          # noqa: E402
import pandas as pd                                            # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from nilearn import datasets, surface, plotting                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=4, help="slice-decimation factor for the main fig")
args, _ = ap.parse_known_args()

FS.use()
FIG = os.path.join(V.OUT, "figures")
CACHE = os.path.join(FIG, "_views")
os.makedirs(CACHE, exist_ok=True)
MAPS = os.path.join(V.OUT, "maps")
man = json.load(open(os.path.join(V.OUT, "seg", "manifest.json")))
summ = pd.read_csv(os.path.join(V.OUT, "stage2_summary.csv"))
fsavg = datasets.fetch_surf_fsaverage("fsaverage6")

# The paper's scale: cyan->blue for underestimation, red->yellow for overestimation, grey
# in the middle. The grey band is the non-significant range |t| < t_crit, so a vertex is
# coloured only if it survived FWE + cluster extent.
GREY = "#bdbdbd"
def make_cmap(vmax, tcrit):
    """Grey exactly over |t| < t_crit (not significant); blue->cyan and red->yellow ramps
    start AT +-t_crit, so every coloured pixel survived FWE + cluster extent."""
    f = 0.5 * tcrit / vmax
    lo, hi = 0.5 - f, 0.5 + f
    return LinearSegmentedColormap.from_list(
        "kang", [(0.0, "#00e5ff"), (lo * 0.55, "#0040ff"), (lo - 1e-4, "#0000e0"),
                 (lo, GREY), (hi, GREY), (hi + 1e-4, "#e00000"),
                 (hi + (1 - hi) * 0.45, "#ff5500"), (1.0, "#ffef00")])


def tthr(tissue, m, R):
    return nib.load(os.path.join(MAPS, f"tthr_{tissue}_{m}_R{R}.nii.gz"))


def autocrop(img, pad=4):
    nz = np.where((img[..., :3] < 0.985).any(-1))
    if nz[0].size == 0:
        return img
    y0, y1, x0, x1 = nz[0].min(), nz[0].max(), nz[1].min(), nz[1].max()
    return img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]


VIEWS = [("left", "lateral"), ("right", "lateral"), ("left", "medial"), ("right", "medial")]


def surf_views(img, vmax, tcrit, tag):
    """Render the four standard views of a thresholded t-map; cached as PNG arrays."""
    out = []
    for hemi, view in VIEWS:
        fn = os.path.join(CACHE, f"{tag}_{hemi}_{view}_{vmax:.2f}_{tcrit:.3f}.png")
        if not os.path.exists(fn):
            pial, white = fsavg[f"pial_{hemi}"], fsavg[f"white_{hemi}"]
            # Sample 7 points between the white and pial surfaces. A vertex is coloured
            # when the MAJORITY of its depth samples lie in a surviving (FWE + extent)
            # voxel; its colour is the mean t over the significant samples' sign, held
            # at >= t_crit so it never falls into the grey "n.s." band of the scale.
            thr = img.get_fdata()
            kw = dict(inner_mesh=white, kind="depth", n_samples=7, interpolation="nearest")
            sig = surface.vol_to_surf(nib.Nifti1Image((thr != 0).astype(np.float32),
                                                      img.affine), pial, **kw)
            tv = surface.vol_to_surf(img, pial, **kw)
            frac = np.nan_to_num(sig)
            tmean = np.nan_to_num(tv) / np.maximum(frac, 1e-6)  # mean over sig samples
            tex = np.where(frac >= 0.5, np.sign(tmean) * np.maximum(np.abs(tmean), tcrit),
                           0.0)
            f = plt.figure(figsize=(4, 3), dpi=220)
            plotting.plot_surf_stat_map(
                fsavg[f"pial_{hemi}"], tex, hemi=hemi, view=view,
                bg_map=fsavg[f"sulc_{hemi}"], bg_on_data=True, darkness=0.55,
                cmap=make_cmap(vmax, tcrit), vmax=vmax, symmetric_cbar=True, threshold=1e-3,
                colorbar=False, figure=f)
            f.savefig(fn, dpi=220, facecolor="white")
            plt.close(f)
        out.append(autocrop(plt.imread(fn)))
    return out


def put(ax, im):
    ax.imshow(im, interpolation="lanczos")
    ax.set_axis_off()


def surface_block(fig, gs_cell, img, vmax, tcrit, tag, title=None, letters=True):
    sub = gs_cell.subgridspec(2, 2, wspace=0.0, hspace=0.0)
    ims = surf_views(img, vmax, tcrit, tag)
    axs = []
    for k, im in enumerate(ims):
        ax = fig.add_subplot(sub[k // 2, k % 2])
        put(ax, im)
        axs.append(ax)
    if letters:
        axs[0].text(0.02, 1.0, "L", transform=axs[0].transAxes, fontweight="bold",
                    fontsize=8, va="top")
        axs[1].text(0.98, 1.0, "R", transform=axs[1].transAxes, fontweight="bold",
                    fontsize=8, va="top", ha="right")
    if title:
        axs[0].text(1.0, 1.12, title, transform=axs[0].transAxes, ha="center",
                    va="bottom", fontsize=8.5)
    return axs


def colorbar(fig, rect, vmax, tcrit, label):
    cax = fig.add_axes(rect)
    norm = Normalize(-vmax, vmax)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=make_cmap(vmax, tcrit)), cax=cax,
                      orientation="horizontal")
    t = [-vmax, -tcrit, tcrit, vmax]
    cb.set_ticks(t)
    cb.set_ticklabels([f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}" for v in t])
    cb.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=7, length=2)
    cax.set_title(label, fontsize=7.5, pad=2)
    return cax


def vmax_of(tissue, R, methods=None):
    v = summ[(summ.tissue == tissue) & (summ.R == R)
             & summ.method.isin(methods or V.CLASSICAL)]
    return float(np.ceil(max(v.t_max.max(), -v.t_min.min())))


def tcrit_of(tissue, R, methods=None):
    v = summ[(summ.tissue == tissue) & (summ.R == R)
             & summ.method.isin(methods or V.CLASSICAL)]
    return float(v.t_crit_fwe.max())


# --------------------------------------------------------------------------- #
#  cohort-mean T1 underlay for the slice panels
# --------------------------------------------------------------------------- #
def mean_t1():
    fn = os.path.join(V.OUT, "maps", "mean_T1.nii.gz")
    if not os.path.exists(fn):
        from ir3c_ixi import protocol_ixi as PI
        files = PI.load_splits(V.SRC_RUN)["test"]
        acc = np.mean([np.moveaxis(PI.prepare_one(f)["vol01"], 2, 0) for f in files], 0)
        nib.save(nib.Nifti1Image(acc.astype(np.float32), np.array(man["affine"])), fn)
    return nib.load(fn).get_fdata()


AX_SLICES = [22, 30, 38, 46, 54, 62]       # array axis 0 = S (inferior -> superior)


def slice_block(fig, gs_cell, tissue, m, R, vmax, tcrit, under, title=None):
    sub = gs_cell.subgridspec(2, 3, wspace=0.02, hspace=0.02)
    t = tthr(tissue, m, R).get_fdata()
    norm = Normalize(-vmax, vmax)
    for k, z in enumerate(AX_SLICES):
        ax = fig.add_subplot(sub[k // 3, k % 3])
        # axis 1 = R..L? (axcodes S R A): show A up, patient-left on the right (radiological)
        u = np.rot90(under[z])
        o = np.rot90(t[z])
        ax.imshow(u, cmap="gray", vmin=0, vmax=np.percentile(under, 99.5),
                  aspect=man["zooms"][2] / man["zooms"][1], interpolation="bilinear")
        ov = np.ma.masked_where(o == 0, o)
        ax.imshow(ov, cmap=make_cmap(vmax, tcrit), norm=norm, aspect=man["zooms"][2] / man["zooms"][1],
                  interpolation="nearest")
        ax.set_axis_off()
        if k == 0:     # neurological convention: patient left on image left
            ax.text(0.04, 0.96, "L", transform=ax.transAxes, color="white", fontsize=6.5,
                    fontweight="bold", va="top")
            ax.text(0.96, 0.96, "R", transform=ax.transAxes, color="white", fontsize=6.5,
                    fontweight="bold", va="top", ha="right")
        if k == 0 and title:
            ax.text(1.5, 1.08, title, transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=8.5)


# fixed per-method style, identical in every figure: classical = grey dashed, deep-learning
# baselines = Okabe-Ito colours, IR3C = blue, thick. Marker is the secondary encoding.
STYLE = {
    "linear":   dict(color="#8a8a8a", marker="o", ls="--"),
    "bicubic":  dict(color="#4b4b4b", marker="s", ls="--"),
    "I3Net":    dict(color=FS.SKY,    marker="^", ls="-"),
    "ArSSR":    dict(color=FS.GREEN,  marker="D", ls="-"),
    "DCSRN":    dict(color=FS.PURPLE, marker="v", ls="-"),
    "DCSRNmix": dict(color=FS.ORANGE, marker="P", ls="-"),
    "SAINT":    dict(color=FS.VERM,   marker="X", ls="-"),
    "IR3C_IXI": dict(color=FS.BLUE,   marker="o", ls="-", lw=2.4, ms=5.5, zorder=5),
}


def _save(fig, name):
    out = os.path.join(FIG, name)
    fig.savefig(out + ".png", dpi=400)
    fig.savefig(out + ".pdf")
    plt.close(fig)
    print("  wrote", out + ".png")


# =========================================================================== #
#  classical-only figures (linear / bicubic / IR3C) -- the first version
# =========================================================================== #
def fig_main(R):
    M = V.CLASSICAL
    vg, tg = vmax_of("GM", R, M), tcrit_of("GM", R, M)
    vw, tw = vmax_of("WM", R, M), tcrit_of("WM", R, M)
    under = mean_t1()
    fig = plt.figure(figsize=(FS.DOUBLE, 5.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.82], hspace=0.42,
                          left=0.03, right=0.99, top=0.94, bottom=0.07)
    ga = gs[0].subgridspec(1, 3, wspace=0.10)
    gb = gs[1].subgridspec(1, 3, wspace=0.10)
    for j, m in enumerate(M):
        surface_block(fig, ga[j], tthr("GM", m, R), vg, tg, f"GM_{m}_R{R}",
                      title=V.METHOD_LABEL[m])
        slice_block(fig, gb[j], "WM", m, R, vw, tw, under, title=V.METHOD_LABEL[m])
    fig.text(0.0, 0.985, "(a)", fontweight="bold", fontsize=9, va="top")
    fig.text(0.0, 0.47, "(b)", fontweight="bold", fontsize=9, va="top")
    colorbar(fig, [0.36, 0.515, 0.28, 0.012], vg, tg, r"$t$-value (GM)")
    colorbar(fig, [0.36, 0.035, 0.28, 0.012], vw, tw, r"$t$-value (WM)")
    _save(fig, f"fig_vbm_main_R{R}")


def fig_strides(M=None, name="fig_vbm_strides_GM"):
    M = M or V.CLASSICAL
    vmax = max(vmax_of("GM", R, M) for R in V.STRIDES)
    tc = max(tcrit_of("GM", R, M) for R in V.STRIDES)
    fig = plt.figure(figsize=(FS.DOUBLE * len(M) / 3, 6.6))
    gs = fig.add_gridspec(3, len(M), wspace=0.10, hspace=0.22, left=0.07 * 3 / len(M),
                          right=0.99, top=0.95, bottom=0.08)
    for i, R in enumerate(V.STRIDES):
        for j, m in enumerate(M):
            surface_block(fig, gs[i, j], tthr("GM", m, R), vmax, tc, f"GM_{m}_R{R}",
                          title=V.METHOD_LABEL[m] if i == 0 else None, letters=(i == 0))
        fig.text(0.01 * 3 / len(M), 0.95 - (i + 0.5) * 0.87 / 3,
                 f"R = {R}\n({R * 2.18:.2f} mm)", rotation=90, va="center", ha="center",
                 fontsize=8)
    colorbar(fig, [0.5 - 0.14 * 3 / len(M), 0.035, 0.28 * 3 / len(M), 0.012], vmax, tc,
             r"$t$-value (GM)")
    _save(fig, name)


def fig_strides_tall(M, name):
    """Full-page supplementary: one row per method, one column per R, shared scale."""
    vmax = max(vmax_of("GM", R, M) for R in V.STRIDES)
    tc = max(tcrit_of("GM", R, M) for R in V.STRIDES)
    fig = plt.figure(figsize=(FS.DOUBLE, 1.13 * len(M) + 0.8))
    gs = fig.add_gridspec(len(M), 3, wspace=0.06, hspace=0.10, left=0.13, right=0.995,
                          top=1 - 0.30 / (1.13 * len(M) + 0.8),
                          bottom=0.55 / (1.13 * len(M) + 0.8))
    for i, m in enumerate(M):
        for j, R in enumerate(V.STRIDES):
            surface_block(fig, gs[i, j], tthr("GM", m, R), vmax, tc, f"GM_{m}_R{R}",
                          title=(f"R = {R} ({R * 2.18:.2f} mm)" if i == 0 else None),
                          letters=(i == 0 and j == 0))
        lab = V.METHOD_LABEL[m].replace(" interpolation", "")
        if m in ("DCSRN", "DCSRNmix"):
            lab += "\u2020"
        y = gs[i, 0].get_position(fig)
        fig.text(0.065, (y.y0 + y.y1) / 2, lab.replace(" (", "\n("), ha="center",
                 va="center", fontsize=8, rotation=90)
    colorbar(fig, [0.40, 0.18 / (1.13 * len(M) + 0.8), 0.28, 0.006], vmax, tc,
             r"$t$-value (GM)")
    _save(fig, name)


def fig_summary(M=None, name="fig_vbm_summary"):
    M = M or V.CLASSICAL
    vol = pd.read_csv(os.path.join(V.OUT, "stage2_volumes.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(FS.DOUBLE, 2.45))
    gaps = [R * 2.18 for R in V.STRIDES]
    ref = vol[(vol.tissue == "GM") & (vol.key == "reference")].set_index("subject")
    for m in M:
        st = dict(STYLE[m])
        kw = dict(color=st["color"], marker=st["marker"], ls=st["ls"],
                  lw=st.get("lw", 1.4), ms=st.get("ms", 4.2), zorder=st.get("zorder", 3),
                  label=V.METHOD_LABEL[m])
        s = summ[(summ.method == m) & (summ.tissue == "GM")].sort_values("R")
        axs[0].plot(gaps, 100 * s.sig_frac_of_mask, **kw)
        axs[1].plot(gaps, s.mean_abs_dprob, **kw)
        mu, ci = [], []
        for R in V.STRIDES:
            x = vol[(vol.tissue == "GM") & (vol.key == f"{m}_R{R}")].set_index("subject")
            d = (x.volume_ml - ref.volume_ml.loc[x.index]).values
            mu.append(d.mean())
            ci.append(1.96 * d.std(ddof=1) / np.sqrt(len(d)))
        axs[2].errorbar(gaps, mu, yerr=ci, capsize=2, **kw)
    axs[2].axhline(0, color=FS.INK2, lw=0.7)
    axs[1].set_ylim(bottom=0)
    FS.finish(axs[0], "Slice gap (mm)", "GM mask with significant\ndifference (%)")
    FS.finish(axs[1], "Slice gap (mm)", "Mean |\u0394 GM probability|\n(effect size)")
    FS.finish(axs[2], "Slice gap (mm)", "Total GM volume bias\nvs reference (mL, 95% CI)")
    for k, ax in enumerate(axs):
        ax.set_xticks(gaps)
        ax.set_xticklabels([f"{g:.2f}" for g in gaps])
        FS.panel(ax, "abc"[k], dx=-0.30)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(4, len(M)),
               bbox_to_anchor=(0.5, -0.07 if len(M) <= 4 else -0.14))
    fig.tight_layout(w_pad=1.6)
    _save(fig, name)


# =========================================================================== #
#  all methods (classical + deep-learning baselines + IR3C)
# =========================================================================== #
def fig_all(R):
    """(a) GM surface t-maps and (b) WM axial t-maps, 8 methods on a 2 x 4 grid each,
    ONE colour scale per tissue shared by all 8 methods."""
    M = V.METHODS
    for tissue in ("GM", "WM"):
        vmax, tc = vmax_of(tissue, R, M), tcrit_of(tissue, R, M)
        fig = plt.figure(figsize=(FS.DOUBLE, 4.25 if tissue == "GM" else 3.9))
        gs = fig.add_gridspec(2, 4, wspace=0.08, hspace=0.30, left=0.01, right=0.99,
                              top=0.93, bottom=0.11)
        under = mean_t1() if tissue == "WM" else None
        for j, m in enumerate(M):
            title = V.METHOD_LABEL[m].replace(" interpolation", "")
            if m in ("DCSRN", "DCSRNmix"):
                title += "\u2020"
            if tissue == "GM":
                surface_block(fig, gs[j // 4, j % 4], tthr("GM", m, R), vmax, tc,
                              f"GM_{m}_R{R}", title=title, letters=(j == 0))
            else:
                slice_block(fig, gs[j // 4, j % 4], "WM", m, R, vmax, tc, under,
                            title=title)
        colorbar(fig, [0.36, 0.035, 0.28, 0.014], vmax, tc, rf"$t$-value ({tissue})")
        _save(fig, f"fig_vbm_all_{tissue}_R{R}")


def table_all(R):
    """One row per method at this R: anatomy metrics next to the image metric (PSNR)."""
    vol = pd.read_csv(os.path.join(V.OUT, "stage2_volumes.csv"))
    psnr = {}
    pv = pd.read_csv(os.path.join(V.OUT, "stage1_provenance.csv"))
    for m in V.CLASSICAL:
        psnr[m] = pv[(pv.method == m) & (pv.R == R)].psnr.mean()
    for m in V.DL_BASELINES:
        psnr[m] = pd.read_csv(os.path.join(V.OUT, f"stage1b_provenance_{m}_R{R}.csv")).psnr.mean()
    rows = []
    for m in V.METHODS:
        row = dict(method=V.METHOD_LABEL[m], psnr_db=psnr[m])
        for t in ("GM", "WM", "CSF"):
            s = summ[(summ.method == m) & (summ.tissue == t) & (summ.R == R)].iloc[0]
            ref = vol[(vol.tissue == t) & (vol.key == "reference")].set_index("subject").volume_ml
            x = vol[(vol.tissue == t) & (vol.key == f"{m}_R{R}")].set_index("subject").volume_ml
            x = x.loc[ref.index]
            row.update({f"{t}_sig_pct": 100 * s.sig_frac_of_mask,
                        f"{t}_peak_abs_t": max(s.t_max, -s.t_min),
                        f"{t}_mean_abs_dprob": s.mean_abs_dprob,
                        f"{t}_vol_bias_ml": float((x - ref).mean()),
                        f"{t}_vol_r": float(np.corrcoef(x, ref)[0, 1])})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(V.OUT, f"table_vbm_all_R{R}.csv"), index=False)
    print(df[["method", "psnr_db", "GM_sig_pct", "GM_peak_abs_t", "GM_mean_abs_dprob",
              "GM_vol_bias_ml", "GM_vol_r", "WM_sig_pct", "CSF_vol_bias_ml"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    fig_main(args.R)
    fig_strides()
    fig_summary()
    have_dl = all(os.path.exists(os.path.join(V.OUT, "seg", f"{m}_R{R}.npz"))
                  for m in V.DL_BASELINES for R in V.STRIDES)
    if have_dl and set(V.DL_BASELINES) <= set(summ.method):
        fig_all(args.R)
        fig_strides_tall(V.METHODS, "fig_vbm_all_strides_GM")
        fig_summary(V.METHODS, "fig_vbm_all_summary")
        for R in V.STRIDES:
            table_all(R)
