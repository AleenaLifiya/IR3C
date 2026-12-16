"""
IR3C_more_comparisons/comparisons_more/qualitative_more.py
==========================================================
The qualitative comparison, extended with SAINT and DCSRN.

Everything that could bias a visual comparison is inherited, not re-chosen:

  * the SAME two held-out subjects and the SAME two cells the IR3C run used
    (`BraTS-GLI-00001-001`, `BraTS-GLI-00027-000`; `(R=4, U0)` and `(R=8, U0)`), fixed in
    `configs/ir3c_comparisons.yaml` before any method here was trained;
  * the SAME display convention as `comparisons/qualitative.py`: `cmap="gray"`,
    `vmin=0`, `vmax=1`, images transposed (`img.T`), error maps `cmap="inferno"` on the ONE
    shared scale `[0, 0.35]`, acquired slices labelled `ACQ` in green;
  * the SAME crop -- none. Every method's output is (240, 240, 153) on the same grid, so
    the panels are pixel-aligned by construction, which `_assert_aligned` re-checks.

No example is selected on test performance, and the same slices are shown for every method.
"""
from __future__ import annotations

import gc
import json
import os

import numpy as np
import pandas as pd

from . import protocol_more as PM
from comparisons import protocol as P

VMIN, VMAX = 0.0, 1.0
ERR_MAX = 0.35

# prompt §11 display order
ORDER = ["Sparse input", "Linear", "DCSRN (BraTS-trained)", "SAINT (BraTS-trained)",
         "ArSSR", "I3Net", "IR3C", "Ground truth"]


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _assert_aligned(preds, gt):
    """Every panel must be the same array shape on the same grid; no crop, no resize."""
    for k, v in preds.items():
        assert v.shape == gt.shape, f"{k}: {v.shape} != {gt.shape}"
        assert np.isfinite(v).all(), f"{k}: non-finite values"
    return True


# --------------------------------------------------------------------------- #
#  model loading -- the prior run's checkpoints are opened READ-ONLY
# --------------------------------------------------------------------------- #
def _load_prior_models(device, D):
    import torch
    from comparisons import arssr_adapter as AR
    from comparisons import i3net_adapter as I3
    import image_residual as IR
    import ir2_components as C2
    from omegaconf import OmegaConf

    run = PM.IR3C_RUN
    cfg = OmegaConf.load(PM.IR3C_CONFIG)
    out = {}

    # ---- ArSSR
    sel = json.load(open(os.path.join(run, "selected_arssr.json")))
    ck = torch.load(os.path.join(run, sel["selected_path"]), map_location="cpu",
                    weights_only=False)
    net = AR.build_model(device, str(cfg.arssr.encoder_name), int(cfg.arssr.feature_dim),
                         int(cfg.arssr.decoder_depth), int(cfg.arssr.decoder_width))
    net.load_state_dict(ck["state_dict"]); net.eval()
    inf = OmegaConf.to_container(cfg.arssr.inference)
    out["ArSSR"] = lambda gt, ret, R, fam, n=net: AR.reconstruct(n, gt, ret, D, device, **inf)

    # ---- I3Net (one specialist per scale)
    i3 = {}
    for R in list(cfg.i3net.scales):
        s = json.load(open(os.path.join(run, f"selected_i3net_x{int(R)}.json")))
        c = torch.load(os.path.join(run, s["selected_path"]), map_location="cpu",
                       weights_only=False)
        m, _ = I3.build_model(int(R), int(cfg.i3net.lr_slice_patch), device)
        m.load_state_dict(c["state_dict"]); m.eval()
        i3[int(R)] = m
    out["I3Net"] = lambda gt, ret, R, fam: I3.reconstruct(
        i3[int(R)], gt, ret, int(R), D, device, int(cfg.i3net.lr_slice_patch))

    # ---- IR3 at its published full budget (the project's own model, named IR3C here)
    sel3 = json.load(open(os.path.join(run, "selected_IR3_full.json")))
    ir3_run = os.path.join(PM.PROJECT, str(cfg.ir3_run))
    c3 = torch.load(os.path.join(ir3_run, sel3["selected_path"]), map_location="cpu",
                    weights_only=False)
    m3 = IR.model.build_ir1(c3["residual_scale"], arch=c3.get("arch")).to(device)
    m3.load_state_dict(c3["state_dict"]); m3.eval()
    out["IR3C"] = lambda gt, ret, R, fam, m=m3: C2.reconstruct_ir2(m, gt, ret, D, device)[0]
    return out, dict(arssr=sel, i3net={int(r): int(r) for r in cfg.i3net.scales},
                     ir3=sel3)


def _load_new_models(exp_dir, device, D, cfg):
    import torch
    from . import saint_adapter as SA
    from . import dcsrn_adapter as DC
    out, prov = {}, {}

    s = json.load(open(os.path.join(exp_dir, "metrics", "selected_SAINT_rfn.json")))
    ck = torch.load(os.path.join(exp_dir, s["selected_path"]), map_location="cpu",
                    weights_only=False)
    net, _ = SA.build_model(device, stage=2)
    net.load_state_dict(ck["state_dict"]); net.eval()
    chunk = int(cfg.saint.inference.chunk)
    out["SAINT (BraTS-trained)"] = lambda gt, ret, R, fam: SA.reconstruct(
        net, gt, ret, int(R), D, device, stage=2, chunk=chunk)
    prov["SAINT"] = s

    dcs = {}
    for R in [int(r) for r in cfg.dcsrn.scales]:
        sd = json.load(open(os.path.join(exp_dir, "metrics", f"selected_DCSRN_x{R}.json")))
        c = torch.load(os.path.join(exp_dir, sd["selected_path"]), map_location="cpu",
                       weights_only=False)
        m = DC.build_model(device); m.load_state_dict(c["state_dict"]); m.eval()
        dcs[R] = m
        prov[f"DCSRN_x{R}"] = sd
    out["DCSRN (BraTS-trained)"] = lambda gt, ret, R, fam: DC.reconstruct(
        dcs[int(R)], gt, ret, int(R), D, device)
    return out, prov


# --------------------------------------------------------------------------- #
#  figures
# --------------------------------------------------------------------------- #
def _grid_page(preds, zs, ret_set, title, path, error=False, gt=None):
    plt = _mpl()
    names = [n for n in ORDER if n in preds]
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
                ax.set_ylabel(nm, fontsize=7.4, rotation=0, ha="right", va="center",
                              labelpad=3)
    fig.suptitle(title, fontsize=11)
    fig.subplots_adjust(left=0.165, right=0.995, top=0.90, bottom=0.005,
                        wspace=0.02, hspace=0.06)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _reformat(preds, ret, title, path):
    plt = _mpl()
    names = [n for n in ORDER if n in preds]
    H, W, _ = preds[names[0]].shape
    ys, xs = H // 2, W // 2
    fig, axes = plt.subplots(2, len(names), figsize=(2.1 * len(names), 5.0), squeeze=False)
    for j, nm in enumerate(names):
        v = preds[nm]
        axes[0][j].imshow(v[:, xs, :].T, cmap="gray", vmin=VMIN, vmax=VMAX, aspect="auto")
        axes[1][j].imshow(v[ys, :, :].T, cmap="gray", vmin=VMIN, vmax=VMAX, aspect="auto")
        axes[0][j].set_title(nm, fontsize=7.5)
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


def _compact(preds, gt, zs, ret_set, title, path):
    """One page for the report: a few missing slices, image row + error row."""
    plt = _mpl()
    names = [n for n in ORDER if n in preds]
    fig, axes = plt.subplots(2, len(names) * len(zs) // len(zs), figsize=(1.5, 1.5))
    plt.close(fig)
    nr, nc = 2 * len(zs), len(names)
    fig, axes = plt.subplots(nr, nc, figsize=(1.35 * nc, 1.40 * nr), squeeze=False)
    for zi, z in enumerate(zs):
        for j, nm in enumerate(names):
            a = axes[2 * zi][j]
            a.imshow(preds[nm][:, :, z].T, cmap="gray", vmin=VMIN, vmax=VMAX)
            a.set_xticks([]); a.set_yticks([])
            if zi == 0:
                a.set_title(nm, fontsize=7.2)
            if j == 0:
                a.set_ylabel(f"z={z}", fontsize=7.5)
            b = axes[2 * zi + 1][j]
            if nm in ("Ground truth", "Sparse input"):
                b.imshow(np.zeros_like(preds[nm][:, :, z]).T, cmap="inferno",
                         vmin=0, vmax=ERR_MAX)
            else:
                b.imshow(np.abs(preds[nm][:, :, z] - gt[:, :, z]).T, cmap="inferno",
                         vmin=0, vmax=ERR_MAX)
            b.set_xticks([]); b.set_yticks([])
            if j == 0:
                b.set_ylabel("|error|", fontsize=7)
    fig.suptitle(title + f"   (error maps share one scale, 0 to {ERR_MAX})", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=170)
    plt.close(fig)


def make_all(exp_dir, cfg, D, device):
    outdir = os.path.join(exp_dir, "figures")
    os.makedirs(outdir, exist_ok=True)
    per_page = int(cfg.qualitative.slices_per_page)

    prior, prov_prior = _load_prior_models(device, D)
    new, prov_new = _load_new_models(exp_dir, device, D, cfg)
    json.dump(dict(prior=str(prov_prior), new=prov_new,
                   note="Qualitative reconstructions are regenerated from the SELECTED "
                        "checkpoints of each method. The prior run's checkpoints are opened "
                        "read-only; no stored metric is recomputed or overwritten."),
              open(os.path.join(exp_dir, "figures", "qualitative_models.json"), "w"),
              indent=2, default=str)

    sp = P.load_splits()
    by_subject = {P.subject_of(f): f for f in sp["test"]}
    rows = []
    for subj in [str(s) for s in cfg.qualitative.subjects]:
        assert subj in by_subject, f"{subj} is not a held-out TEST subject"
        prep = P.prepare_one(by_subject[subj])
        gt = np.asarray(prep["vol01"], np.float32)
        for (R, fam) in [(int(a), str(b)) for a, b in cfg.qualitative.cells]:
            ret = P.build_mask(D, R, fam)
            ret_set = set(int(r) for r in ret)
            miss = P.missing_of(ret, D)

            preds = {}
            sparse = np.zeros_like(gt)
            sparse[:, :, sorted(ret_set)] = gt[:, :, sorted(ret_set)]
            preds["Sparse input"] = sparse
            preds["Linear"] = P.interpolate_baseline(gt, ret, "linear", D)
            for k, fn in list(new.items()) + list(prior.items()):
                preds[k] = np.asarray(fn(gt, ret, R, fam), np.float32)
            preds["Ground truth"] = gt
            _assert_aligned(preds, gt)

            tag = f"{subj}_R{R}_{fam}"
            # 1. every missing slice, paginated
            pages = [miss[i:i + per_page] for i in range(0, len(miss), per_page)]
            for pi, zs in enumerate(pages, 1):
                f = os.path.join(outdir, f"more_montage_{tag}_p{pi:02d}.png")
                _grid_page(preds, zs, ret_set,
                           f"{subj}  R={R} {fam}  missing slices {zs[0]}-{zs[-1]} "
                           f"(page {pi}/{len(pages)})", f)
                rows.append(dict(kind="montage_all_missing_slices", subject=subj, R=R,
                                 family=fam, page=pi, n_pages=len(pages), z_from=zs[0],
                                 z_to=zs[-1], file=os.path.relpath(f, exp_dir)))
                f2 = os.path.join(outdir, f"more_error_{tag}_p{pi:02d}.png")
                _grid_page(preds, zs, ret_set,
                           f"{subj}  R={R} {fam}  |prediction - ground truth|, shared scale "
                           f"0-{ERR_MAX} (page {pi}/{len(pages)})", f2, error=True, gt=gt)
                rows.append(dict(kind="error_map_all_missing_slices", subject=subj, R=R,
                                 family=fam, page=pi, n_pages=len(pages), z_from=zs[0],
                                 z_to=zs[-1], file=os.path.relpath(f2, exp_dir)))
            # 2. through-plane reformats
            f3 = os.path.join(outdir, f"more_reformat_{tag}.png")
            _reformat(preds, ret, f"{subj}  R={R} {fam}  sagittal and coronal reformats "
                                  "through the full 153-slice volume", f3)
            rows.append(dict(kind="reformat", subject=subj, R=R, family=fam, page=1,
                             n_pages=1, z_from=0, z_to=D - 1,
                             file=os.path.relpath(f3, exp_dir)))
            # 3. the compact report page: the 3 missing slices FARTHEST from an acquired one
            dist = np.array([min(abs(z - r) for r in ret_set) for z in miss])
            pick = [int(miss[i]) for i in np.argsort(-dist, kind="stable")[:3]]
            pick = sorted(pick)
            f4 = os.path.join(outdir, f"more_compact_{tag}.png")
            _compact(preds, gt, pick, ret_set,
                     f"{subj}  R={R} {fam}  hardest missing slices (farthest from an "
                     "acquired slice)", f4)
            rows.append(dict(kind="compact", subject=subj, R=R, family=fam, page=1,
                             n_pages=1, z_from=pick[0], z_to=pick[-1],
                             file=os.path.relpath(f4, exp_dir),
                             note="slices chosen by DISTANCE TO THE NEAREST ACQUIRED SLICE, "
                                  "a property of the mask alone -- never by score"))
            print(f"[qualitative] {tag}: {len(pages)} pages + reformat + compact",
                  flush=True)
            del preds
            gc.collect()
        del prep, gt
        gc.collect()
    g = make_geometry_figure(exp_dir, D, [int(r) for r in cfg.applicable_strides])
    rows.append(dict(kind="geometry", subject=P.subject_of(sp["test"][0]), R=0,
                     family="U0", page=1, n_pages=1, z_from=0, z_to=D - 1,
                     file=os.path.relpath(g, exp_dir),
                     note="visual proof of the 1x1xR through-plane-only degradation"))
    print(f"[qualitative] geometry figure -> {os.path.relpath(g, exp_dir)}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(exp_dir, "figures", "qualitative_index.csv"),
                              index=False)
    return rows


# --------------------------------------------------------------------------- #
#  geometry figure: visual proof of the 1 x 1 x R through-plane-only degradation
# --------------------------------------------------------------------------- #
def make_geometry_figure(exp_dir, D=153, strides=(2, 4, 8), subject_index=0):
    """Show the DCSRN input pipeline on a real held-out subject.

    Left column: the SAME anatomical axial slice at every stage -- identical pixel grid,
    identical content, because the in-plane axes are never touched. Right column: the
    coronal reformat, whose through-plane extent is the only thing that changes.
    """
    from . import dcsrn_adapter as DC
    plt = _mpl()
    sp = P.load_splits()
    prep = P.prepare_one(sp["test"][int(subject_index)])
    gt = np.asarray(prep["vol01"], np.float32)
    subj = prep["subject"]
    H, W, _ = gt.shape
    ys = H // 2
    z0 = D // 2

    panels = [("HR reference", gt, z0, None)]
    for R in strides:
        ret = sorted(int(r) for r in P.build_mask(D, R, "U0"))
        lo = DC.decimate(gt, ret)
        j = int(np.argmin([abs(r - z0) for r in ret]))     # the acquired slice nearest z0
        panels.append((f"$1\\times1\\times{R}$ decimated", lo, j, ret[j]))
    for R in strides:
        ret = sorted(int(r) for r in P.build_mask(D, R, "U0"))
        hi = DC.build_lr_volume(gt, ret, D)
        panels.append((f"$1\\times1\\times{R}$ interpolated", hi, z0, z0))

    fig, axes = plt.subplots(len(panels), 2, figsize=(7.6, 1.62 * len(panels)),
                             squeeze=False, gridspec_kw=dict(width_ratios=[1.0, 1.25]))
    for i, (name, vol, zi, zhr) in enumerate(panels):
        a, b = axes[i][0], axes[i][1]
        a.imshow(vol[:, :, zi].T, cmap="gray", vmin=VMIN, vmax=VMAX, aspect="equal")
        b.imshow(vol[ys, :, :].T, cmap="gray", vmin=VMIN, vmax=VMAX, aspect="auto")
        lab = f"axial, HR z={zhr if zhr is not None else zi}  ({vol.shape[0]}x{vol.shape[1]})"
        a.set_title(lab, fontsize=7.5)
        b.set_title(f"coronal reformat  ({vol.shape[1]}x{vol.shape[2]})", fontsize=7.5)
        for ax in (a, b):
            ax.set_xticks([]); ax.set_yticks([])
        a.set_ylabel(name, fontsize=7.5, rotation=0, ha="right", va="center", labelpad=4)
    fig.suptitle(
        f"DCSRN input pipeline, held-out subject {subj}: the SLICE axis is the only axis "
        "that changes.\nIn-plane stays 240x240 at every stage; the slice count goes "
        "153 -> {77, 39, 20} -> 153; every acquired slice is bit-identical.",
        fontsize=8.5)
    fig.tight_layout(rect=[0.11, 0, 1, 0.945])
    out = os.path.join(exp_dir, "figures", "more_geometry_degradation.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out
