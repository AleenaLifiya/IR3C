"""
Stage 3 — figures.

fig_sr_main         2 x 4: rows = PSNR on missing slices / GM area with significant
                    difference; columns = (R=2, random), (R=2, burst), (R=4, random),
                    (R=4, burst); x = fraction of acquired slices rejected; 95 % CIs.
fig_sr_gap          IR3C minus each competitor (dB, paired 95 % CI) vs rejected fraction
fig_sr_surface      GM surface t-maps at 30 % burst rejection, R=2 and R=4, five methods
fig_sr_example      one subject, coronal reformat (through-plane vertical): rejected slices
                    marked, reconstruction + |error| for linear / SAINT (A) / IR3C
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import sr_common as C
V = C.V
sys.path.insert(0, os.path.join(C.PROJECT, "IR3C_VBM"))
import stage3_figures as VF                                  # noqa: E402  (style + renderers)
FS = VF.FS
import matplotlib.pyplot as plt                              # noqa: E402
import nibabel as nib                                        # noqa: E402
import pandas as pd                                          # noqa: E402
from matplotlib.lines import Line2D                          # noqa: E402

OUT = C.OUT
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
VF.CACHE = os.path.join(FIG, "_views")
os.makedirs(VF.CACHE, exist_ok=True)
ps = pd.read_csv(os.path.join(OUT, "psnr_summary.csv"))
pair = pd.read_csv(os.path.join(OUT, "paired_vs_ir3c.csv"))
vbm = pd.read_csv(os.path.join(OUT, "vbm_summary.csv"))

STYLE = {"linear": dict(color="#8a8a8a", marker="o", ls="--"),
         "bicubic": dict(color="#4b4b4b", marker="s", ls="--"),
         "ArSSR": dict(color=FS.GREEN, marker="D", ls="-"),
         "DCSRNmix": dict(color=FS.ORANGE, marker="P", ls="-"),
         "SAINT_impute": dict(color=FS.VERM, marker="X", ls="-"),
         "SAINT_subset": dict(color=FS.PURPLE, marker="v", ls=":"),
         "IR3C": dict(color=FS.BLUE, marker="o", ls="-", lw=2.4, ms=5.5, zorder=5)}
PANELS = [(2, "random"), (2, "burst"), (4, "random"), (4, "burst")]


def kw(m, label=True):
    s = STYLE[m]
    return dict(color=s["color"], marker=s["marker"], ls=s["ls"], lw=s.get("lw", 1.4),
                ms=s.get("ms", 4.0), zorder=s.get("zorder", 3),
                label=C.LABEL[m] if label else None)


def series(df, R, pat, m, col):
    """x = rejected fraction (%), including the shared p=0 point."""
    z = df[(df.base_R == R) & (df.method == m) & ((df.pattern == pat) | (df.p == 0))]
    z = z.sort_values("p")
    return 100 * z.p.values, z


def legend_below(fig, methods, y=-0.02, ncol=4):
    h = [Line2D([], [], **kw(m)) for m in methods]
    fig.legend(handles=h, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y),
               frameon=False)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=400, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


def fig_main():
    """Rows: image fidelity, per-voxel anatomical error (effect size), and the group-level
    significance map extent. The last two answer different questions: effect size is how
    wrong each scan is; significant area is how CONSISTENT the error is across subjects."""
    fig, axs = plt.subplots(3, 4, figsize=(FS.DOUBLE, 6.0), sharex=True)
    gm = vbm[vbm.tissue == "GM"]
    for j, (R, pat) in enumerate(PANELS):
        for m in C.METHODS:
            x, z = series(ps, R, pat, m, "psnr")
            axs[0, j].errorbar(x, z.psnr, yerr=z.psnr_ci95, capsize=1.5, **kw(m))
            x, z = series(gm, R, pat, m, "eff")
            axs[1, j].plot(x, z.mean_abs_dprob, **kw(m))
            axs[2, j].plot(x, 100 * z.sig_frac_of_mask, **kw(m))
        axs[0, j].set_title(f"R = {R}, {pat}", loc="center", pad=8)
        axs[2, j].set_xticks([0, 10, 20, 30])
    axs[0, 0].set_ylabel("PSNR, missing\nslices (dB)")
    axs[1, 0].set_ylabel("Mean |\u0394 GM prob.|\n(per-scan error)")
    axs[2, 0].set_ylabel("GM with significant\ngroup bias (%)")
    for k, ax in enumerate(axs.flat):
        FS.panel(ax, "abcdefghijkl"[k], dx=-0.24 if k % 4 == 0 else -0.14)
    fig.supxlabel("Acquired slices rejected (%)", fontsize=8, y=0.005)
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    legend_below(fig, C.METHODS, y=-0.01)
    save(fig, "fig_sr_main")


def fig_volume():
    """Per-subject total-GM volume error: mean (systematic bias) and SD across subjects
    (precision). A constant bias is correctable by calibration; spread is not."""
    vs = pd.read_csv(os.path.join(OUT, "volume_error_summary.csv"))
    vs = vs[vs.tissue == "GM"].merge(
        ps[["cond", "base_R", "pattern", "p"]].drop_duplicates(), on="cond")
    fig, axs = plt.subplots(2, 4, figsize=(FS.DOUBLE, 4.1), sharex=True)
    for j, (R, pat) in enumerate(PANELS):
        for m in C.METHODS:
            x, z = series(vs, R, pat, m, "bias")
            axs[0, j].plot(x, z.bias, **kw(m))
            axs[1, j].plot(x, z.sd, **kw(m))
        axs[0, j].axhline(0, color=FS.INK2, lw=0.7)
        axs[0, j].set_title(f"R = {R}, {pat}", loc="center", pad=8)
        axs[1, j].set_xticks([0, 10, 20, 30])
    axs[0, 0].set_ylabel("Total-GM bias, mean\nover subjects (mL)")
    axs[1, 0].set_ylabel("Total-GM error, SD\nover subjects (mL)")
    for k, ax in enumerate(axs.flat):
        FS.panel(ax, "abcdefgh"[k], dx=-0.24 if k % 4 == 0 else -0.14)
    fig.supxlabel("Acquired slices rejected (%)", fontsize=8, y=0.005)
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    legend_below(fig, C.METHODS, y=-0.01)
    save(fig, "fig_sr_volume")


def fig_gap():
    fig, axs = plt.subplots(1, 4, figsize=(FS.DOUBLE, 2.25), sharey=True)
    comp = [m for m in C.METHODS if m != "IR3C"]
    for j, (R, pat) in enumerate(PANELS):
        for m in comp:
            z = pair[(pair.base_R == R) & (pair.competitor == m)
                     & ((pair.pattern == pat) | (pair.p == 0))].sort_values("p")
            axs[j].errorbar(100 * z.p, z.delta_db, yerr=z.ci95, capsize=1.5, **kw(m))
        axs[j].axhline(0, color=FS.INK2, lw=0.8)
        axs[j].set_title(f"R = {R}, {pat}", loc="center", pad=8)
        axs[j].set_xticks([0, 10, 20, 30])
        axs[j].set_xlabel("Rejected (%)")
        FS.panel(axs[j], "abcd"[j], dx=-0.25 if j == 0 else -0.12)
    axs[0].set_ylabel("IR3C − competitor\nPSNR (dB, 95% CI)")
    fig.tight_layout(w_pad=0.5)
    legend_below(fig, comp, y=-0.04, ncol=3)
    save(fig, "fig_sr_gap")


def fig_surface(p=0.3, pat="burst"):
    M = ["linear", "ArSSR", "SAINT_impute", "SAINT_subset", "IR3C"]
    conds = [C.cond_key(R, pat, p) for R in C.BASES]
    sub = vbm[(vbm.tissue == "GM") & vbm.cond.isin(conds) & vbm.method.isin(M)]
    vmax = float(np.ceil(max(sub.t_max.max(), -sub.t_min.min())))
    tc = float(sub.t_crit_fwe.max())
    fig = plt.figure(figsize=(FS.DOUBLE, 3.5))
    gs = fig.add_gridspec(2, len(M), wspace=0.06, hspace=0.28, left=0.07, right=0.995,
                          top=0.90, bottom=0.12)
    for i, ck in enumerate(conds):
        for j, m in enumerate(M):
            img = nib.load(os.path.join(OUT, "maps", f"tthr_GM_{ck}__{m}.nii.gz"))
            VF.surface_block(fig, gs[i, j], img, vmax, tc, f"SR_{ck}_{m}",
                             title=(C.LABEL[m].replace(" on uniform subset", "\non subset")
                                    .replace(" + impute", "\n+ impute") if i == 0 else None),
                             letters=(i == 0 and j == 0))
        y = gs[i, 0].get_position(fig)
        fig.text(0.025, (y.y0 + y.y1) / 2, f"R = {C.BASES[i]}\n{int(100 * p)}% {pat}",
                 rotation=90, ha="center", va="center", fontsize=8)
    VF.colorbar(fig, [0.37, 0.04, 0.28, 0.014], vmax, tc, r"$t$-value (GM)")
    save(fig, f"fig_sr_surface_{pat}{int(100 * p)}")


def fig_example(R=2, pat="burst", p=0.3, subj_idx=None):
    """Coronal reformat (through-plane axis vertical) of the median-IR3C-gain subject."""
    from ir3c_ixi import protocol_ixi as PI
    import sr_models as SM
    met = pd.read_csv(os.path.join(OUT, "metrics.csv"))
    ck = C.cond_key(R, pat, p)
    w = met[met.cond == ck].pivot(index="subject", columns="method", values="psnr")
    gain = (w["IR3C"] - w["SAINT_impute"]).sort_values()
    subj = gain.index[len(gain) // 2]
    files = {PI.subject_of(f): f for f in PI.load_splits(V.SRC_RUN)["test"]}
    gt = PI.prepare_one(files[subj], PI.DEPTH)["vol01"]
    base = PI.load_frozen_masks(V.SRC_RUN, "test")[f"R{R}_U0"]
    keep, drop = C.reject_mask(base, subj, R, pat, p)
    M = ["linear", "SAINT_impute", "IR3C"]
    rec = {m: SM.recon(m, gt, base, keep, R)[0] for m in M}
    y = gt.shape[1] // 2 - 3                        # coronal plane through the ventricles
    view = lambda v: v[:, y, :].T[::-1]             # rows = slices (superior up), cols = R-L
    asp = PI.THROUGH_PLANE_SPACING_MM / PI.SPACING_MM[1]     # row (S-I) / column (R-L) mm
    fig, axs = plt.subplots(2, 4, figsize=(FS.DOUBLE, 3.6))
    vm = np.percentile(gt, 99.5)
    axs[0, 0].imshow(view(gt), cmap="gray", vmin=0, vmax=vm, aspect=asp)
    axs[0, 0].set_title("Reference", fontsize=8)
    # mark the acquired, rejected and never-acquired slices along the left edge
    D = gt.shape[2]
    for z in range(D):
        c = "#1f9e3a" if z in keep else ("#d62728" if z in drop else None)
        if c:
            axs[0, 0].plot([-2.2, -0.8], [D - 1 - z] * 2, color=c, lw=1.0,
                           solid_capstyle="butt", clip_on=False)
    axs[1, 0].axis("off")
    axs[1, 0].text(0.0, 0.85, "left-edge ticks:", fontsize=7, transform=axs[1, 0].transAxes)
    axs[1, 0].text(0.0, 0.68, "— acquired, kept", color="#1f9e3a", fontsize=7,
                   transform=axs[1, 0].transAxes)
    axs[1, 0].text(0.0, 0.52, "— acquired, rejected", color="#d62728", fontsize=7,
                   transform=axs[1, 0].transAxes)
    axs[1, 0].text(0.0, 0.30, f"{subj}\nR = {R}, {int(100 * p)}% {pat}\n"
                   f"(median IR3C gain over SAINT A)", fontsize=6.5, color=FS.MUTED,
                   transform=axs[1, 0].transAxes, va="top")
    emax = 0.25
    for j, m in enumerate(M, start=1):
        axs[0, j].imshow(view(rec[m]), cmap="gray", vmin=0, vmax=vm, aspect=asp)
        axs[0, j].set_title(f"{C.LABEL[m]}\n{w.loc[subj, m]:.2f} dB", fontsize=8)
        im = axs[1, j].imshow(np.abs(view(rec[m]) - view(gt)), cmap="magma", vmin=0,
                              vmax=emax, aspect=asp)
    for ax in axs.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[1, 1].set_ylabel("|error|", fontsize=8)
    cax = fig.add_axes([0.93, 0.08, 0.012, 0.36])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.1, 0.2])
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.4)
    fig.subplots_adjust(left=0.03, right=0.92, top=0.88, bottom=0.04, wspace=0.05,
                        hspace=0.12)
    save(fig, f"fig_sr_example_R{R}_{pat}{int(100 * p)}")


def fig_calibration(calib="SEL", tissue="GM"):
    """Mean |total-tissue volume error| per subject on TEST, before (C0) and after the
    validation-fitted calibration, every method calibrated identically."""
    cs = pd.read_csv(os.path.join(OUT, "calib_test_summary.csv"))
    cs = cs[cs.tissue == tissue]
    fig, axs = plt.subplots(2, 4, figsize=(FS.DOUBLE, 4.1), sharex=True, sharey=True)
    for j, (R, pat) in enumerate(PANELS):
        for m in C.METHODS:
            for i, c in enumerate(("C0", calib)):
                x, z = series(cs, R, pat, m, c)
                axs[i, j].plot(x, z[f"mae_{c}"], **kw(m))
        axs[0, j].set_title(f"R = {R}, {pat}", loc="center", pad=8)
        axs[1, j].set_xticks([0, 10, 20, 30])
    axs[0, 0].set_ylabel(f"Before calibration\nmean |{tissue} vol. error| (mL)")
    axs[1, 0].set_ylabel(f"After calibration\nmean |{tissue} vol. error| (mL)")
    for k, ax in enumerate(axs.flat):
        ax.set_ylim(bottom=0)
        FS.panel(ax, "abcdefgh"[k], dx=-0.24 if k % 4 == 0 else -0.14)
    fig.supxlabel("Acquired slices rejected (%)", fontsize=8, y=0.005)
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    legend_below(fig, C.METHODS, y=-0.01)
    save(fig, f"fig_sr_calibration_{tissue}_{calib}")


if __name__ == "__main__":
    fig_main()
    fig_volume()
    fig_gap()
    fig_surface()
    fig_example()
    if os.path.exists(os.path.join(OUT, "calib_test_summary.csv")):
        for t in ("GM", "WM", "CSF"):
            fig_calibration(tissue=t)
