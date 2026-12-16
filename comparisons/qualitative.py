"""
comparisons/qualitative.py
==========================
Qualitative comparison for IR3C (ir3_comparisons.md §10).

The brief is explicit: "Show the entire volume --- missing slices", and NOT a handful of
favourable hand-picked slices. This module therefore produces, for each selected cell:

  1. `montage_*`  -- EVERY missing axial slice of the volume, in index order, paginated,
                     one row per method, identical ordering and identical intensity window
                     (vmin=0, vmax=1) for every panel. Acquired slices are shown in the
                     sparse-input row and labelled, so observed vs reconstructed is
                     unambiguous.
  2. `error_*`    -- the same montage as |prediction - ground truth| on one shared scale.
  3. `reformat_*` -- sagittal and coronal reformats through the FULL volume. One image per
                     method shows through-plane continuity across all 153 slices at once;
                     this is where staircasing, blurring and discontinuities are visible.
  4. `zoom_*`     -- enlarged representative slices, as an ADDITION, never a replacement.

Nothing here selects slices by score.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import protocol as P

VMIN, VMAX = 0.0, 1.0
ERR_MAX = 0.35


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _predictions(gt, ret, R, fam, D, device, ir3_models, arssr, i3net):
    """Every method's reconstruction of one cell, in the fixed display order."""
    from . import arssr_adapter as AR
    from . import i3net_adapter as I3
    import ir2_components as C2
    out = {"Ground truth": gt}
    sparse = np.zeros_like(gt)
    sparse[:, :, sorted(int(r) for r in ret)] = gt[:, :, sorted(int(r) for r in ret)]
    out["Sparse input"] = sparse
    for kind in ("nearest", "linear", "cubic"):
        out[kind.capitalize()] = P.interpolate_baseline(gt, ret, kind, D)
    for tag, m in ir3_models.items():
        out[tag] = C2.reconstruct_ir2(m, gt, ret, D, device)[0]
    if arssr is not None:
        out["ArSSR"] = AR.reconstruct(arssr[0], gt, ret, D, device, **arssr[1])
    if i3net is not None and int(R) in i3net and fam == "U0":
        out["I3Net"] = I3.reconstruct(i3net[int(R)], gt, ret, int(R), D, device)
    return out


def _grid_page(preds, zs, ret_set, title, path, error=False, gt=None):
    plt = _mpl()
    names = list(preds.keys())
    nr, nc = len(names), len(zs)
    fig, axes = plt.subplots(nr, nc, figsize=(1.30 * nc, 1.38 * nr), squeeze=False)
    for i, nm in enumerate(names):
        for j, z in enumerate(zs):
            ax = axes[i][j]
            img = preds[nm][:, :, z]
            if error and nm not in ("Ground truth", "Sparse input"):
                ax.imshow(np.abs(img - gt[:, :, z]).T, cmap="inferno", vmin=0, vmax=ERR_MAX)
            else:
                ax.imshow(img.T, cmap="gray", vmin=VMIN, vmax=VMAX)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                acq = z in ret_set
                ax.set_title(f"z={z}" + ("\nACQ" if acq else ""), fontsize=7.0,
                             color=("tab:green" if acq else "black"), pad=1.5)
            if j == 0:
                ax.set_ylabel(nm, fontsize=8.0, rotation=0, ha="right", va="center",
                              labelpad=3)
    fig.suptitle(title, fontsize=11)
    fig.subplots_adjust(left=0.115, right=0.995, top=0.90, bottom=0.005,
                        wspace=0.02, hspace=0.06)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _reformat(preds, ret, title, path, D):
    """Sagittal + coronal reformats: the WHOLE volume in one picture per method."""
    plt = _mpl()
    names = list(preds.keys())
    H, W, _ = preds[names[0]].shape
    ys, xs = H // 2, W // 2
    fig, axes = plt.subplots(2, len(names), figsize=(2.1 * len(names), 5.0), squeeze=False)
    for j, nm in enumerate(names):
        v = preds[nm]
        axes[0][j].imshow(v[:, xs, :].T, cmap="gray", vmin=VMIN, vmax=VMAX, aspect="auto")
        axes[1][j].imshow(v[ys, :, :].T, cmap="gray", vmin=VMIN, vmax=VMAX, aspect="auto")
        axes[0][j].set_title(nm, fontsize=8)
        for r in (0, 1):
            axes[r][j].set_xticks([]); axes[r][j].set_yticks([])
        if j == 0:
            axes[0][j].set_ylabel("sagittal\n(z along y)", fontsize=7)
            axes[1][j].set_ylabel("coronal\n(z along y)", fontsize=7)
    for r in (0, 1):
        for z in sorted(int(x) for x in ret):
            axes[r][0].axhline(z, color="tab:green", lw=0.25, alpha=0.55)
    fig.suptitle(title + "   (green lines on the left panel = acquired slices)", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _zoom(preds, gt, z, box, title, path):
    plt = _mpl()
    y0, y1, x0, x1 = box
    names = list(preds.keys())
    fig, axes = plt.subplots(2, len(names), figsize=(1.85 * len(names), 4.0), squeeze=False)
    for j, nm in enumerate(names):
        crop = preds[nm][y0:y1, x0:x1, z]
        axes[0][j].imshow(crop.T, cmap="gray", vmin=VMIN, vmax=VMAX)
        axes[0][j].set_title(nm, fontsize=8)
        e = np.abs(crop - gt[y0:y1, x0:x1, z])
        axes[1][j].imshow(e.T, cmap="inferno", vmin=0, vmax=ERR_MAX)
        for r in (0, 1):
            axes[r][j].set_xticks([]); axes[r][j].set_yticks([])
    axes[1][0].set_ylabel("|error|", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_all(run_dir, cfg, D, device, load_ir3):
    """Generate every qualitative figure. Called from run_ir3c.py."""
    import torch
    from . import arssr_adapter as AR
    from . import i3net_adapter as I3
    from omegaconf import OmegaConf

    outdir = os.path.join(run_dir, "qualitative")
    os.makedirs(outdir, exist_ok=True)
    per_page = int(cfg.qualitative.slices_per_page)

    ir3_models = {}
    for tag, cap in (("IR3 (matched)", int(cfg.budget.total_steps)), ("IR3 (full)", None)):
        try:
            ir3_models[tag] = load_ir3(cap)[0]
        except Exception as e:      # pragma: no cover
            print(f"[qual] IR3 {tag} unavailable: {e}")

    arssr = None
    sel_a = os.path.join(run_dir, "selected_arssr.json")
    if os.path.exists(sel_a):
        sel = json.load(open(sel_a))
        ck = torch.load(os.path.join(run_dir, sel["selected_path"]), map_location="cpu",
                        weights_only=False)
        net = AR.build_model(device, str(cfg.arssr.encoder_name), int(cfg.arssr.feature_dim),
                             int(cfg.arssr.decoder_depth), int(cfg.arssr.decoder_width))
        net.load_state_dict(ck["state_dict"]); net.eval()
        arssr = (net, OmegaConf.to_container(cfg.arssr.inference))

    i3net = {}
    for R in list(cfg.i3net.scales):
        f = os.path.join(run_dir, f"selected_i3net_x{int(R)}.json")
        if os.path.exists(f):
            sel = json.load(open(f))
            ck = torch.load(os.path.join(run_dir, sel["selected_path"]), map_location="cpu",
                            weights_only=False)
            m, _ = I3.build_model(int(R), int(cfg.i3net.lr_slice_patch), device)
            m.load_state_dict(ck["state_dict"]); m.eval()
            i3net[int(R)] = m
    i3net = i3net or None

    sp = P.load_splits()
    by_subj = {P.subject_of(p): p for p in sp["test"]}
    index = []
    for subj in list(cfg.qualitative.subjects):
        if subj not in by_subj:
            print(f"[qual] {subj} not in the test split; skipped")
            continue
        gt = P.prepare_one(by_subj[subj])["vol01"]
        for R, fam in [tuple(c) for c in cfg.qualitative.cells]:
            R = int(R)
            ret = P.build_mask(D, R, fam)
            ret_set = set(int(r) for r in ret)
            preds = _predictions(gt, ret, R, fam, D, device, ir3_models, arssr, i3net)
            miss = P.missing_of(ret, D)
            stem = f"{subj}_R{R}_{fam}"

            # 1 + 2: EVERY slice of the volume in index order, paginated.
            # Acquired slices are included and marked, so observed and reconstructed are
            # never confused, and no slice is omitted or cherry-picked.
            allz = list(range(D))
            pages = [allz[i:i + per_page] for i in range(0, len(allz), per_page)]
            for pi, zs in enumerate(pages):
                t = (f"{subj}  R={R}  {fam}  --  slices {zs[0]}-{zs[-1]} of the COMPLETE "
                     f"volume (page {pi+1}/{len(pages)}; {len(miss)} of {D} slices are "
                     f"missing and reconstructed, the rest are acquired and marked ACQ)")
                f1 = os.path.join(outdir, f"montage_{stem}_p{pi+1:02d}.png")
                _grid_page(preds, zs, ret_set, t, f1)
                index.append(dict(kind="montage_all_slices", subject=subj, R=R,
                                  family=fam, page=pi + 1, n_pages=len(pages),
                                  z_from=zs[0], z_to=zs[-1], file=os.path.basename(f1)))
                f2 = os.path.join(outdir, f"error_{stem}_p{pi+1:02d}.png")
                _grid_page(preds, zs, ret_set, t + "  --  |error|", f2, error=True, gt=gt)
                index.append(dict(kind="error_map_all_slices", subject=subj, R=R,
                                  family=fam, page=pi + 1, n_pages=len(pages),
                                  z_from=zs[0], z_to=zs[-1], file=os.path.basename(f2)))

            # 3: whole-volume reformats
            f3 = os.path.join(outdir, f"reformat_{stem}.png")
            _reformat(preds, ret, f"{subj}  R={R}  {fam}  --  through-plane reformats "
                                  f"of the COMPLETE volume ({D} slices)", f3, D)
            index.append(dict(kind="whole_volume_reformat", subject=subj, R=R, family=fam,
                              page=1, n_pages=1, z_from=0, z_to=D - 1,
                              file=os.path.basename(f3)))

            # 4: zooms at the hardest missing slices (chosen by GAP, never by score)
            prof = P.IR.masks.positional_profiles(ret, D)
            hard = sorted(miss, key=lambda z: (-prof["nearest"][z], z))
            for k, z in enumerate(hard[:int(cfg.qualitative.zoom_examples)]):
                m2 = gt[:, :, z] > 0
                if not m2.any():
                    continue
                ys, xs = np.where(m2)
                cy, cx = int(ys.mean()), int(xs.mean())
                box = (max(0, cy - 48), min(gt.shape[0], cy + 48),
                       max(0, cx - 48), min(gt.shape[1], cx + 48))
                f4 = os.path.join(outdir, f"zoom_{stem}_z{z}.png")
                _zoom(preds, gt, z, box, f"{subj}  R={R}  {fam}  z={z}  "
                                         f"(distance to nearest acquired slice = "
                                         f"{int(prof['nearest'][z])})", f4)
                index.append(dict(kind="zoom", subject=subj, R=R, family=fam, page=k + 1,
                                  n_pages=int(cfg.qualitative.zoom_examples), z_from=z,
                                  z_to=z, file=os.path.basename(f4)))
            print(f"[qual] {stem}: {len(pages)} montage pages + error maps + reformat",
                  flush=True)
    pd.DataFrame(index).to_csv(os.path.join(run_dir, "qualitative_index.csv"), index=False)
    print(f"[qual] {len(index)} figures -> {outdir}", flush=True)
