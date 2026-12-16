"""
ir3c_ablation1/qualitative_ablation1.py
=======================================
Qualitative figures (SS31--SS34).

Rules honoured:
  * the SAME subject, R, mask family, missing-slice indices, crop, window and scale for
    every method -- one shared `imshow(vmin=0, vmax=1)` and one shared error `vmax` computed
    across ALL methods and both stages, so no panel is normalised on its own (SS34);
  * COMPLETE missing-slice montages, paginated, never a cherry-picked slice (SS32);
  * initial interpolation next to its own final IR3C output, grouped per method (SS31);
  * sagittal and coronal through-plane views at identical coordinates (SS33).

Subjects are chosen deterministically from VALIDATION-independent criteria that do not
involve looking at which method wins: the first test subject, and the test subject whose
linear-interpolation PSNR is closest to the median (a "typical" case).
"""
from __future__ import annotations
import json
import os

import numpy as np
import pandas as pd

from comparisons import protocol as P
from . import interpolants as ITP
from . import components_ablation1 as CA

EXP = "IR3C_brats_ablation1"
CELLS = [(8, "U0"), (4, "U4")]          # primary (uniform) + a clustered stress case
FULL_MONTAGE_CELL = (8, "U0")           # the cell shown as a complete missing-slice montage
PRETTY = dict(linear="Linear", nearest="Nearest", cubic="Cubic", bilinear="Bilinear",
              bicubic="Bicubic")


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def pick_subjects(rd, project, cfg, n=2):
    files = P.load_splits()["test"]
    chosen = [files[0]]
    f = os.path.join(rd, "metrics", "results_interpolation_only_linear.csv")
    if os.path.exists(f) and n > 1:
        d = pd.read_csv(f)
        d = d[(d.region == "missing") & (d.nominal_R.isin([2, 4, 8]))]
        pv = d.groupby("subject").psnr_masked.mean()
        med = pv.sub(pv.median()).abs().idxmin()
        for p in files:
            if P.subject_of(p) == med and p not in chosen:
                chosen.append(p)
                break
    return chosen[:n]


def _load_models(rd, cfg, device):
    import torch
    import image_residual as IR
    out = {}
    for v in list(cfg.variants):
        sel = os.path.join(rd, "metrics", f"selected_{v}.json")
        if not os.path.exists(sel):
            continue
        s = json.load(open(sel))
        ck = torch.load(os.path.join(rd, s["selected_path"]), map_location="cpu",
                        weights_only=False)
        m = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        out[v] = (m, s)
    return out


def _reconstruct_all(models, gt, ret, D, device, variants):
    """x0 and final prediction for every variant, on ONE volume and ONE mask."""
    res = {}
    for v in variants:
        x0 = ITP.build_x0(gt, ret, v, D)
        if v in models:
            x, _, delta, _ = CA.reconstruct_x0(models[v][0], gt, ret, D, device, v)
        else:
            x, delta = x0.copy(), np.zeros_like(x0)
        res[v] = dict(x0=x0, final=x, delta=delta)
    return res


# --------------------------------------------------------------------------- #
#  figures
# --------------------------------------------------------------------------- #
def _display_slices(gt, miss, n_cols):
    """Evenly spaced missing slices WITHIN the brain extent.

    Deterministic and method-independent: the extent comes from the GROUND TRUTH foreground
    only, so it is the same set of slices for every variant and cannot favour anyone. Slices
    outside the brain are all-zero in the ground truth and would waste columns; the complete
    set, including them, is in the full missing-slice montages (SS32).
    """
    fg = np.array([(gt[:, :, z] > 0).sum() for z in miss])
    keep = miss[fg > 0.02 * fg.max()] if fg.max() > 0 else miss
    if len(keep) < n_cols:
        keep = miss
    return keep[np.linspace(0, len(keep) - 1, n_cols).round().astype(int)]


def fig_compact(gt, ret, res, subject, R, fam, D, outdir, variants, n_cols=6):
    """SS31: GT / sparse / (x0, final) per method, on the same missing slices."""
    plt = _mpl()
    miss = np.asarray(sorted(P.missing_of(ret, D)), dtype=int)
    idx = _display_slices(gt, miss, n_cols)
    sparse = np.zeros_like(gt); sparse[:, :, np.asarray(sorted(ret), int)] = \
        gt[:, :, np.asarray(sorted(ret), int)]
    rows = [("Ground truth", gt), ("Sparse input\n(no data at these $z$)", sparse)]
    for v in variants:
        rows.append((f"{PRETTY[v]} interp ($x_0$)", res[v]["x0"]))
        rows.append((f"IR3C --- {PRETTY[v]} init", res[v]["final"]))
    fig, ax = plt.subplots(len(rows), len(idx), figsize=(2.0 * len(idx), 2.0 * len(rows)))
    for i, (name, vol) in enumerate(rows):
        for j, z in enumerate(idx):
            a = ax[i, j]
            a.imshow(vol[:, :, z].T, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title(f"z = {z}", fontsize=9)
            if j == 0:
                a.set_ylabel(name, fontsize=8)
        if i % 2 == 0 and i >= 2:
            for s in ax[i, 0].spines.values():
                s.set_color("#1f77b4"); s.set_linewidth(2)
    fig.suptitle(f"{EXP} --- {subject}, R={R}, {fam}: initial interpolation vs its own "
                 f"IR3C output\n(identical subject, mask, slices, crop and window [0,1] in "
                 f"every panel; missing slices spanning the brain extent)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = os.path.join(outdir, f"qual_compact_{subject}_R{R}_{fam}.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    return p


def fig_full_missing_montage(gt, ret, res, subject, R, fam, D, outdir, variants,
                             per_page=48, cols=12):
    """SS32: EVERY missing slice, for GT and for each method's x0 and final output."""
    plt = _mpl()
    miss = np.asarray(sorted(P.missing_of(ret, D)), dtype=int)
    panels = [("GT", gt)]
    for v in variants:
        panels.append((f"x0_{v}", res[v]["x0"]))
        panels.append((f"final_{v}", res[v]["final"]))
    written = []
    for tag, vol in panels:
        for page, start in enumerate(range(0, len(miss), per_page)):
            zs = miss[start:start + per_page]
            rows = int(np.ceil(len(zs) / cols))
            fig, ax = plt.subplots(rows, cols, figsize=(1.25 * cols, 1.25 * rows))
            ax = np.atleast_2d(ax)
            for k in range(rows * cols):
                a = ax[k // cols, k % cols]
                a.set_xticks([]); a.set_yticks([])
                if k < len(zs):
                    a.imshow(vol[:, :, zs[k]].T, cmap="gray", vmin=0, vmax=1,
                             interpolation="nearest")
                    a.set_title(f"{zs[k]}", fontsize=6, pad=1)
                else:
                    a.axis("off")
            lbl = ("Ground truth" if tag == "GT" else
                   (f"{PRETTY[tag[3:]]} interpolation ($x_0$)" if tag.startswith("x0_")
                    else f"IR3C --- {PRETTY[tag[6:]]} init"))
            fig.suptitle(f"{subject}  R={R} {fam}  --- {lbl}  --- ALL missing slices, "
                         f"page {page+1}/{int(np.ceil(len(miss)/per_page))} "
                         f"(slices {zs[0]}-{zs[-1]} of {len(miss)} missing)", fontsize=9)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            p = os.path.join(outdir, f"qual_full_missing_{subject}_R{R}_{fam}_{tag}"
                                     f"_p{page+1}.png")
            fig.savefig(p, dpi=110, bbox_inches="tight"); plt.close(fig)
            written.append(p)
    return written


def fig_error_maps(gt, ret, res, subject, R, fam, D, outdir, variants, n_cols=6):
    """SS34: |x0 - GT| above |final - GT| for every method, ONE shared colour scale."""
    plt = _mpl()
    miss = np.asarray(sorted(P.missing_of(ret, D)), dtype=int)
    idx = _display_slices(gt, miss, n_cols)
    errs = {}
    vmax = 0.0
    for v in variants:
        e0 = np.abs(res[v]["x0"] - gt); e1 = np.abs(res[v]["final"] - gt)
        errs[v] = (e0, e1)
        vmax = max(vmax, float(e0[:, :, idx].max()), float(e1[:, :, idx].max()))
    vmax = float(np.percentile(np.concatenate([errs[v][0][:, :, idx].ravel() for v in variants]
                                              + [errs[v][1][:, :, idx].ravel() for v in variants]),
                              99.9))
    rows = []
    for v in variants:
        rows.append((f"{PRETTY[v]} $x_0$ error", errs[v][0]))
        rows.append((f"IR3C {PRETTY[v]}-init error", errs[v][1]))
    fig, ax = plt.subplots(len(rows), len(idx), figsize=(2.0 * len(idx), 2.0 * len(rows)))
    im = None
    for i, (name, vol) in enumerate(rows):
        for j, z in enumerate(idx):
            a = ax[i, j]
            im = a.imshow(vol[:, :, z].T, cmap="inferno", vmin=0, vmax=vmax,
                          interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title(f"z = {z}", fontsize=9)
            if j == 0:
                a.set_ylabel(name, fontsize=8)
    fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.6,
                 label=f"|error| (shared scale, 0 to {vmax:.3f})")
    fig.suptitle(f"{EXP} --- {subject}, R={R}, {fam}: error maps on a COMMON scale "
                 f"(no per-panel normalisation)", fontsize=11)
    p = os.path.join(outdir, f"qual_error_{subject}_R{R}_{fam}.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    return p


def fig_through_plane(gt, ret, res, subject, R, fam, D, outdir, variants):
    """SS33: sagittal + coronal cuts at identical coordinates -- where staircase / smoothing
    artefacts along z actually live."""
    plt = _mpl()
    H, W, _ = gt.shape
    sag, cor = H // 2, W // 2
    views = [("Sagittal (x = %d)" % sag, lambda v: v[sag, :, :].T),
             ("Coronal (y = %d)" % cor, lambda v: v[:, cor, :].T)]
    rows = [("Ground truth", gt)]
    for v in variants:
        rows.append((f"{PRETTY[v]} $x_0$", res[v]["x0"]))
        rows.append((f"IR3C --- {PRETTY[v]} init", res[v]["final"]))
    fig, ax = plt.subplots(len(rows), 2, figsize=(9, 1.9 * len(rows)))
    for i, (name, vol) in enumerate(rows):
        for j, (vn, fn) in enumerate(views):
            a = ax[i, j]
            a.imshow(fn(vol), cmap="gray", vmin=0, vmax=1, aspect="auto",
                     interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title(vn, fontsize=10)
            if j == 0:
                a.set_ylabel(name, fontsize=8)
    fig.suptitle(f"{EXP} --- {subject}, R={R}, {fam}: through-plane views, identical "
                 f"coordinates and window", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = os.path.join(outdir, f"qual_throughplane_{subject}_R{R}_{fam}.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    return p


# --------------------------------------------------------------------------- #
def build_all(rd, cfg, project, log=print):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    D = int(cfg.depth)
    variants = list(cfg.variants)
    outdir = os.path.join(rd, "figures")
    os.makedirs(outdir, exist_ok=True)
    models = _load_models(rd, cfg, device)
    if not models:
        log("[qualitative] no selected checkpoints yet -- nothing to draw")
        return
    subjects = pick_subjects(rd, project, cfg, n=2)
    index = []
    for path in subjects:
        prep = P.prepare_one(path)
        gt = prep["vol01"]; s = prep["subject"]
        for (R, fam) in CELLS:
            ret = P.build_mask(D, R, fam)
            res = _reconstruct_all(models, gt, ret, D, device, variants)
            index.append(dict(figure=os.path.relpath(
                fig_compact(gt, ret, res, s, R, fam, D, outdir, variants), project),
                kind="compact_comparison", subject=s, R=R, mask_family=fam))
            index.append(dict(figure=os.path.relpath(
                fig_error_maps(gt, ret, res, s, R, fam, D, outdir, variants), project),
                kind="error_maps_common_scale", subject=s, R=R, mask_family=fam))
            index.append(dict(figure=os.path.relpath(
                fig_through_plane(gt, ret, res, s, R, fam, D, outdir, variants), project),
                kind="through_plane", subject=s, R=R, mask_family=fam))
            if (R, fam) == FULL_MONTAGE_CELL:
                for p in fig_full_missing_montage(gt, ret, res, s, R, fam, D, outdir, variants):
                    index.append(dict(figure=os.path.relpath(p, project),
                                      kind="full_missing_slice_montage", subject=s, R=R,
                                      mask_family=fam))
            log(f"[qualitative] {s} R={R} {fam}: done")
        del prep, gt
    pd.DataFrame(index).to_csv(os.path.join(rd, "figures", "qualitative_index.csv"),
                               index=False)
    log(f"[qualitative] {len(index)} figures -> {os.path.relpath(outdir, project)}")
