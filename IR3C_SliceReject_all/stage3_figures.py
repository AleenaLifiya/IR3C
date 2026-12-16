"""
Stage 3 — figures (figstyle.py journal standard).

    python stage3_figures.py --dataset DS [--smoke]     per-dataset figures
    python stage3_figures.py --cross                    cross-dataset summary

Per dataset (runs/IR3C_SliceReject_all/<DS>/figures/)
  fig_sra_<DS>_main        2 x 4: PSNR / SSIM on missing slices vs % rejected, 95 % CI;
                           columns (R=2, random) (R=2, burst) (R=4, random) (R=4, burst)
  fig_sra_<DS>_gap         IR3C - each competitor (paired dB, 95 % CI)
  fig_sra_<DS>_example_*   qualitative: through-plane reformat of a showcase subject,
                           kept / rejected slices marked, every method + |error|. Built
                           from the written NIfTI files, i.e. exactly the shipped volumes.
  fig_sra_IXI_vbm          GM significant area / per-scan GM error / GM volume bias
  fig_sra_IXI_surface_*    GM t-maps on the cortical surface (IR3C_VBM renderer)
  fig_sra_BraTS_vba        intensity VBA: significant area / per-scan |Δ intensity|
  fig_sra_BraTS_vbamap_*   axial t-map montage over the mean reference
Cross (runs/IR3C_SliceReject_all/figures/)
  fig_sra_cross_best       IR3C - best competitor per condition, all three datasets
  fig_sra_cross_psnr       3 x 4 PSNR grid
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import sra_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=C.DATASETS)
ap.add_argument("--cross", action="store_true")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

sys.path.insert(0, os.path.join(C.PROJECT, "IR3C_Brats_XAI_MI", "scripts"))
import figstyle as FS                                        # noqa: E402
FS.use()
import matplotlib.pyplot as plt                              # noqa: E402
import nibabel as nib                                        # noqa: E402
import pandas as pd                                          # noqa: E402
from matplotlib.lines import Line2D                          # noqa: E402

GREY, DGREY = "#8a8a8a", "#4b4b4b"
STYLE = {"linear": dict(color=GREY, marker="o", ls="--"),
         "bicubic": dict(color=DGREY, marker="s", ls="--"),
         "ArSSR": dict(color=FS.GREEN, marker="D", ls="-"),
         "DCSRNmix": dict(color=FS.ORANGE, marker="P", ls="-"),
         "I3Net_impute": dict(color=FS.SKY, marker="^", ls="-"),
         "I3Net_subset": dict(color=FS.SKY, marker="v", ls=":"),
         "SAINT_impute": dict(color=FS.VERM, marker="X", ls="-"),
         "SAINT_subset": dict(color=FS.PURPLE, marker="v", ls=":"),
         "IR3C": dict(color=FS.BLUE, marker="o", ls="-", lw=2.4, ms=5.5, zorder=6),
         "IR3C_full": dict(color=FS.BLUE, marker="o", ls=(0, (1, 1)), lw=1.0, ms=3.5,
                           mfc="white", zorder=5)}
PANELS = [(2, "random"), (2, "burst"), (4, "random"), (4, "burst")]
DS_COLOR = {"BraTS": FS.VERM, "IXI": FS.BLUE, "OAIZIB": FS.GREEN}
DS_MARK = {"BraTS": "s", "IXI": "o", "OAIZIB": "D"}


def kw(m, label=True):
    s = STYLE[m]
    return dict(color=s["color"], marker=s["marker"], ls=s["ls"], lw=s.get("lw", 1.3),
                ms=s.get("ms", 3.8), zorder=s.get("zorder", 3),
                mfc=s.get("mfc", s["color"]), label=C.LABEL[m] if label else None)


def series(df, R, pat, m=None, col="method"):
    z = df[(df.base_R == R) & ((df.pattern == pat) | (df.p == 0))]
    if m is not None:
        z = z[z[col] == m]
    z = z.sort_values("p")
    return 100 * z.p.values, z


def legend_below(fig, methods, y=-0.02, ncol=5):
    h = [Line2D([], [], **kw(m)) for m in methods]
    fig.legend(handles=h, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y),
               frameon=False)


def save(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, name + ".png"), dpi=400, bbox_inches="tight")
    fig.savefig(os.path.join(folder, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name, flush=True)


def colhead(ax, R, pat, letter=None):
    ax.set_title((f"({letter})  " if letter else "") + f"R = {R}, {pat}", loc="left",
                 pad=6, fontsize=8.5)


def letters(axs, ncol=4):
    """Letters for every row except the first (whose letters sit in the column titles)."""
    for k, ax in enumerate(np.atleast_2d(axs)[1:].flat, start=ncol):
        FS.panel(ax, "abcdefghijkl"[k], dx=-0.26 if k % ncol == 0 else -0.14)


# =========================================================================== per dataset
def per_dataset(DS):
    OUT = C.out_dir(DS, "smoke") if args.smoke else C.out_dir(DS)
    FIG = os.path.join(OUT, "figures")
    ps = pd.read_csv(os.path.join(OUT, "psnr_summary.csv"))
    pair = pd.read_csv(os.path.join(OUT, "paired_vs_ir3c.csv"))
    man = json.load(open(os.path.join(OUT, "manifest.json")))
    tag = f"fig_sra_{DS}"

    # ---------------------------------------------------------------- main
    fig, axs = plt.subplots(2, 4, figsize=(FS.DOUBLE, 4.3), sharex=True)
    for j, (R, pat) in enumerate(PANELS):
        for m in C.METHODS:
            x, z = series(ps, R, pat, m)
            axs[0, j].errorbar(x, z.psnr, yerr=z.psnr_ci95, capsize=1.4, **kw(m))
            axs[1, j].errorbar(x, z.ssim, yerr=z.ssim_ci95, capsize=1.4, **kw(m))
        colhead(axs[0, j], R, pat, "abcd"[j])
        axs[1, j].set_xticks([0, 10, 20, 30])
    axs[0, 0].set_ylabel("PSNR, missing\nslices (dB)")
    axs[1, 0].set_ylabel("SSIM, missing\nslices")
    letters(axs)
    fig.supxlabel("Acquired slices rejected (%)", fontsize=8, y=0.01)
    fig.suptitle(f"{C.DS_LABEL[DS]}: n = {int(ps.n.max())} test subjects", fontsize=9,
                 y=1.0)
    fig.tight_layout(h_pad=0.9, w_pad=0.5)
    legend_below(fig, C.METHODS, y=-0.0)
    save(fig, FIG, tag + "_main")

    # ---------------------------------------------------------------- gap
    comp = [m for m in C.METHODS if m != "IR3C"]
    fig, axs = plt.subplots(1, 4, figsize=(FS.DOUBLE, 2.4), sharey=True)
    for j, (R, pat) in enumerate(PANELS):
        for m in comp:
            x, z = series(pair, R, pat, m, col="competitor")
            axs[j].errorbar(x, z.delta_db, yerr=z.ci95, capsize=1.4, **kw(m))
        axs[j].axhline(0, color=FS.INK2, lw=0.8)
        colhead(axs[j], R, pat, "abcd"[j])
        axs[j].set_xticks([0, 10, 20, 30])
        axs[j].set_xlabel("Rejected (%)")
    axs[0].set_ylabel("IR3C − competitor\nPSNR (dB, 95% CI)")
    fig.tight_layout(w_pad=0.5)
    legend_below(fig, comp, y=-0.06, ncol=5)
    save(fig, FIG, tag + "_gap")

    # ---------------------------------------------------------------- qualitative
    for ck in ("R2_burst_p30", "R4_burst_p30", "R4_random_p30"):
        try:
            fig_example(DS, OUT, FIG, man, ck)
        except FileNotFoundError as e:
            print("  [skip example]", ck, e, flush=True)

    if DS == "IXI" and os.path.exists(os.path.join(OUT, "vbm_summary.csv")):
        fig_ixi_vbm(OUT, FIG)
    if DS == "BraTS" and os.path.exists(os.path.join(OUT, "vba_summary.csv")):
        fig_brats_vba(OUT, FIG)


# ------------------------------------------------------------------ qualitative
QUAL = ["linear", "ArSSR", "DCSRNmix", "I3Net_impute", "I3Net_subset", "SAINT_impute",
        "SAINT_subset", "IR3C"]
SHORT = {"linear": "Linear", "ArSSR": "ArSSR", "DCSRNmix": "DCSRN\n(mixed)",
         "I3Net_impute": "I3Net\n+ impute (A)", "I3Net_subset": "I3Net\nsubset (B)",
         "SAINT_impute": "SAINT\n+ impute (A)", "SAINT_subset": "SAINT\nsubset (B)",
         "IR3C": "IR3C\n(matched)"}


def _geom(DS):
    """(through-plane axis in raw NIfTI, in-plane axis to cut, row/col mm aspect)."""
    if DS == "BraTS":
        return 2, 1, 1.0
    if DS == "IXI":
        from ir3c_ixi import protocol_ixi as PI
        return PI.THROUGH_PLANE_AXIS, 1, PI.THROUGH_PLANE_SPACING_MM / PI.SPACING_MM[1]
    from ir3c_oaizib import protocol_oaizib as PO
    return PO.THROUGH_PLANE_AXIS, 1, PO.THROUGH_PLANE_SPACING_MM / 0.3646


def fig_example(DS, OUT, FIG, man, ck):
    met = pd.read_csv(os.path.join(OUT, "metrics.csv"))
    w = met[met.cond == ck].pivot(index="subject", columns="method", values="psnr")
    show = [s for s in man["showcase"] if s in w.index]
    # among the showcase subjects (fixed before any result), the median IR3C gain over
    # the best competitor in this condition
    comp = w[[m for m in QUAL if m != "IR3C"]].max(1)
    gain = (w.loc[show, "IR3C"] - comp.loc[show]).sort_values()
    subj = gain.index[len(gain) // 2]
    ax_tp, cut_axis, asp = _geom(DS)
    to_p = lambda img: np.moveaxis(np.asanyarray(img.dataobj, np.float32), ax_tp, 2)
    gt = to_p(nib.load(os.path.join(OUT, "nifti", "GT", f"{subj}.nii.gz")))
    rec = {m: to_p(nib.load(os.path.join(OUT, "nifti", ck, m, f"{subj}.nii.gz")))
           for m in QUAL}
    mk = json.load(open(os.path.join(OUT, "nifti", "masks", f"{subj}.json")))[ck]
    keep, drop = set(mk["keep"]), set(mk["drop"])
    # cut through the in-plane centre of mass so the reformat crosses the anatomy
    prof = gt.sum(axis=tuple(a for a in range(3) if a != cut_axis))
    c = int(round((np.arange(len(prof)) * prof).sum() / max(prof.sum(), 1e-9)))
    view = lambda v: np.take(v, c, axis=cut_axis).T[::-1]          # rows = slices
    D = gt.shape[2]
    vm = float(np.percentile(gt[gt > 0], 99.5)) if (gt > 0).any() else 1.0
    n = len(QUAL) + 1
    cols = view(gt).shape[1]
    ph = (FS.DOUBLE * 0.91 / n) * min(1.6, asp * D / cols)     # panel height (in)
    fig, axs = plt.subplots(2, n, figsize=(FS.DOUBLE, 2 * ph + 0.75))
    axs[0, 0].imshow(view(gt), cmap="gray", vmin=0, vmax=vm, aspect=asp)
    axs[0, 0].set_title("Reference", fontsize=7)
    for z in range(D):
        col = "#1f9e3a" if z in keep else ("#d62728" if z in drop else None)
        if col:
            axs[0, 0].plot([-0.07 * view(gt).shape[1], -0.01 * view(gt).shape[1]],
                           [D - 1 - z] * 2, color=col, lw=0.6, solid_capstyle="butt",
                           clip_on=False)
    axs[1, 0].axis("off")
    R_, pat_, p_ = ck.split("_")
    fig.legend(handles=[Line2D([], [], color="#1f9e3a", lw=1.5, label="acquired, kept"),
                        Line2D([], [], color="#d62728", lw=1.5, label="acquired, rejected")],
               title=f"{subj} · R = {R_[1:]}, {int(p_[1:])}% {pat_} rejection · "
                     "slice ticks on the reference (unticked = never acquired):",
               title_fontsize=6, fontsize=6, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 0.02), frameon=False)
    emax = 0.25
    im = None
    for j, m in enumerate(QUAL, start=1):
        axs[0, j].imshow(view(rec[m]), cmap="gray", vmin=0, vmax=vm, aspect=asp)
        axs[0, j].set_title(f"{SHORT[m]}\n{w.loc[subj, m]:.2f} dB", fontsize=6.3,
                            fontweight="bold" if m == "IR3C" else None)
        im = axs[1, j].imshow(np.abs(view(rec[m]) - view(gt)), cmap="magma", vmin=0,
                              vmax=emax, aspect=asp)
    for a in axs.flat:
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
    axs[1, 1].set_ylabel("|error|", fontsize=7, labelpad=2)
    fig.subplots_adjust(left=0.02, right=0.93, top=0.84, bottom=0.03, wspace=0.04,
                        hspace=0.06)
    p1 = axs[1, -1].get_position()
    cax = fig.add_axes([0.94, p1.y0, 0.010, p1.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.1, 0.2])
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.4)
    save(fig, FIG, f"fig_sra_{DS}_example_{ck}")


# ------------------------------------------------------------------ IXI VBM
def fig_ixi_vbm(OUT, FIG):
    vbm = pd.read_csv(os.path.join(OUT, "vbm_summary.csv"))
    gm = vbm[vbm.tissue == "GM"]
    n_sub = len(json.load(open(os.path.join(OUT, "manifest.json")))["subjects"])
    fig, axs = plt.subplots(3, 4, figsize=(FS.DOUBLE, 6.0), sharex=True)
    for j, (R, pat) in enumerate(PANELS):
        for m in C.METHODS:
            x, z = series(gm, R, pat, m)
            axs[0, j].plot(x, 100 * z.sig_frac_of_mask, **kw(m))
            axs[1, j].plot(x, z.mean_abs_dprob, **kw(m))
            axs[2, j].errorbar(x, z.vol_bias_ml, yerr=1.96 * z.vol_err_sd_ml / np.sqrt(n_sub),
                               capsize=1.4, **kw(m))
        axs[2, j].axhline(0, color=FS.INK2, lw=0.7)
        colhead(axs[0, j], R, pat, "abcd"[j])
        axs[2, j].set_xticks([0, 10, 20, 30])
    axs[0, 0].set_ylabel("GM with significant\ngroup difference (%)")
    axs[1, 0].set_ylabel("Mean |Δ GM prob.|\n(per-scan error)")
    axs[2, 0].set_ylabel("Total-GM bias\n(mL, 95% CI)")
    letters(axs)
    fig.supxlabel("Acquired slices rejected (%)", fontsize=8, y=0.005)
    fig.tight_layout(h_pad=0.9, w_pad=0.5)
    legend_below(fig, C.METHODS, y=-0.0)
    save(fig, FIG, "fig_sra_IXI_vbm")
    try:
        fig_ixi_surface(OUT, FIG, vbm)
    except Exception as e:                       # nilearn surface rendering is optional
        print("  [skip surface]", repr(e), flush=True)


def fig_ixi_surface(OUT, FIG, vbm, p=0.3, pat="burst"):
    sys.path.insert(0, os.path.join(C.PROJECT, "IR3C_VBM"))
    import stage3_figures as VF                              # IR3C_VBM renderer
    VF.CACHE = os.path.join(FIG, "_views")
    os.makedirs(VF.CACHE, exist_ok=True)
    M = ["linear", "ArSSR", "DCSRNmix", "I3Net_impute", "SAINT_impute", "IR3C"]
    conds = [C.cond_key(R, pat, p) for R in C.BASES]
    sub = vbm[(vbm.tissue == "GM") & vbm.cond.isin(conds) & vbm.method.isin(M)]
    vmax = float(np.ceil(max(sub.t_max.max(), -sub.t_min.min())))
    tc = float(sub.t_crit_fwe.max())
    fig = plt.figure(figsize=(FS.DOUBLE, 3.3))
    gs = fig.add_gridspec(2, len(M), wspace=0.05, hspace=0.30, left=0.06, right=0.995,
                          top=0.88, bottom=0.12)
    for i, ck in enumerate(conds):
        for j, m in enumerate(M):
            img = nib.load(os.path.join(OUT, "maps", f"tthr_GM_{ck}__{m}.nii.gz"))
            VF.surface_block(fig, gs[i, j], img, vmax, tc, f"SRA_{ck}_{m}",
                             title=(SHORT[m] if i == 0 else None), letters=(i == 0 and j == 0))
        y = gs[i, 0].get_position(fig)
        fig.text(0.02, (y.y0 + y.y1) / 2, f"R = {C.BASES[i]}\n{int(100 * p)}% {pat}",
                 rotation=90, ha="center", va="center", fontsize=7.5)
    VF.colorbar(fig, [0.37, 0.04, 0.28, 0.014], vmax, tc, r"$t$-value (GM)")
    save(fig, FIG, f"fig_sra_IXI_surface_{pat}{int(100 * p)}")


# ------------------------------------------------------------------ BraTS VBA
def fig_brats_vba(OUT, FIG):
    vba = pd.read_csv(os.path.join(OUT, "vba_summary.csv"))
    fig, axs = plt.subplots(2, 4, figsize=(FS.DOUBLE, 4.2), sharex=True)
    for j, (R, pat) in enumerate(PANELS):
        for m in C.METHODS:
            x, z = series(vba, R, pat, m)
            axs[0, j].plot(x, 100 * z.sig_frac_of_mask, **kw(m))
            axs[1, j].plot(x, z.per_scan_abs_err, **kw(m))
        colhead(axs[0, j], R, pat, "abcd"[j])
        axs[1, j].set_xticks([0, 10, 20, 30])
    axs[0, 0].set_ylabel("Brain with significant\nintensity bias (%)")
    axs[1, 0].set_ylabel("Mean |Δ intensity|\n(per scan, 2-mm grid)")
    letters(axs)
    fig.supxlabel("Acquired slices rejected (%)", fontsize=8, y=0.005)
    fig.tight_layout(h_pad=0.9, w_pad=0.5)
    legend_below(fig, C.METHODS, y=-0.0)
    save(fig, FIG, "fig_sra_BraTS_vba")

    # axial montage of thresholded t over the mean 2-mm reference
    man = json.load(open(os.path.join(OUT, "manifest.json")))
    gt = np.stack([np.load(os.path.join(OUT, "vba", f"{s}.npz"))["GT"]
                   for s in man["subjects"]]).astype(np.float32).mean(0)
    M = ["linear", "ArSSR", "DCSRNmix", "I3Net_impute", "SAINT_impute", "IR3C"]
    zs = [22, 32, 42, 52]
    for ck in ("R4_burst_p30", "R2_burst_p30"):
        T = {m: np.asanyarray(nib.load(os.path.join(OUT, "maps",
                                                    f"tthr_INT_{ck}__{m}.nii.gz")).dataobj)
             for m in M}
        vmax = max(1.0, float(np.ceil(max(np.abs(t).max() for t in T.values()))))
        fig, axs = plt.subplots(len(zs), len(M), figsize=(FS.DOUBLE, 5.0))
        im = None
        for j, m in enumerate(M):
            for i, z in enumerate(zs):
                a = axs[i, j]
                a.imshow(np.rot90(gt[:, :, z]), cmap="gray", vmin=0, vmax=0.8)
                t = np.rot90(T[m][:, :, z]).astype(float)
                t[t == 0] = np.nan
                im = a.imshow(t, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                a.set_xticks([])
                a.set_yticks([])
                a.grid(False)
                for sp in a.spines.values():
                    sp.set_visible(False)
            axs[0, j].set_title(SHORT[m], fontsize=6.5)
        for i, z in enumerate(zs):
            axs[i, 0].set_ylabel(f"z = {2 * z} mm", fontsize=6.5)
        fig.subplots_adjust(left=0.04, right=0.92, top=0.92, bottom=0.02, wspace=0.03,
                            hspace=0.03)
        cax = fig.add_axes([0.935, 0.25, 0.012, 0.5])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("t (recon − ref.), FWE p < 0.005", fontsize=6.5)
        cb.ax.tick_params(labelsize=6)
        save(fig, FIG, f"fig_sra_BraTS_vbamap_{ck}")


# =========================================================================== cross
def cross():
    FIG = os.path.join(C.OUT_ROOT, "figures")
    have = [d for d in C.DATASETS if os.path.exists(os.path.join(C.out_dir(d),
                                                                 "ir3c_vs_best_competitor.csv"))]
    bc = pd.concat([pd.read_csv(os.path.join(C.out_dir(d), "ir3c_vs_best_competitor.csv"))
                    for d in have])
    fig, axs = plt.subplots(1, 4, figsize=(FS.DOUBLE, 2.5), sharey=True)
    for j, (R, pat) in enumerate(PANELS):
        for d in have:
            x, z = series(bc[bc.dataset == d], R, pat)
            axs[j].errorbar(x, z.delta_db, yerr=z.ci95, capsize=1.6, color=DS_COLOR[d],
                            marker=DS_MARK[d], lw=1.6, ms=4.5, label=C.DS_LABEL[d])
        axs[j].axhline(0, color=FS.INK2, lw=0.8)
        colhead(axs[j], R, pat, "abcd"[j])
        axs[j].set_xticks([0, 10, 20, 30])
        axs[j].set_xlabel("Rejected (%)")
    axs[0].set_ylabel("IR3C − best competitor\nPSNR (dB, 95% CI)")
    fig.tight_layout(w_pad=0.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.02), frameon=False)
    save(fig, FIG, "fig_sra_cross_best")

    fig, axs = plt.subplots(len(have), 4, figsize=(FS.DOUBLE, 1.9 * len(have) + 0.6),
                            sharex=True, squeeze=False)
    for i, d in enumerate(have):
        ps = pd.read_csv(os.path.join(C.out_dir(d), "psnr_summary.csv"))
        for j, (R, pat) in enumerate(PANELS):
            for m in C.METHODS:
                x, z = series(ps, R, pat, m)
                axs[i, j].errorbar(x, z.psnr, yerr=z.psnr_ci95, capsize=1.2, **kw(m))
            if i == 0:
                colhead(axs[i, j], R, pat, "abcd"[j])
        axs[i, 0].set_ylabel(f"{d}\nPSNR (dB)")
    for j in range(4):
        axs[-1, j].set_xticks([0, 10, 20, 30])
    letters(axs)
    fig.supxlabel("Acquired slices rejected (%)", fontsize=8, y=0.005)
    fig.tight_layout(h_pad=0.8, w_pad=0.5)
    legend_below(fig, C.METHODS, y=-0.0)
    save(fig, FIG, "fig_sra_cross_psnr")


if __name__ == "__main__":
    if args.cross:
        cross()
    if args.dataset:
        per_dataset(args.dataset)
