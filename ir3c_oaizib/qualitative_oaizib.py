"""
ir3c_oaizib/qualitative_oaizib.py
=================================
Qualitative comparison for IR3C_OAIZIB_09Sept (§39–§42).

The panel renderers are IMPORTED from `comparisons/qualitative.py` — `_grid_page` and
`_zoom` — so every OAIZIB figure uses byte-identical visualisation settings to
the IR3C figures: `vmin=0, vmax=1` grey for images, `inferno` with a **shared** `vmax=0.35`
for error maps, the same panel geometry, the same acquired-slice marking. Only the set of
methods and the OAIZIB geometry differ. The one exception is `_reformat_oaizib` below, a
copy of IR3C's `_reformat` whose only change is two axis labels made explicit for the
OAIZIB grid; its rendering parameters are unchanged.

What is produced, per (subject, R, family) cell:

  1. `montage_*`  every slice of the volume in index order, paginated, one row per method,
                  identical slice order / crop / intensity window for every method.
                  Acquired slices are included and labelled ACQ, so observed and
                  reconstructed are never confused and **no missing slice is omitted**.
  2. `error_*`    the same pages as |prediction − ground truth| on ONE shared scale, so
                  relative error magnitude between methods is preserved.
  3. `reformat_*` through-plane reformats of the complete volume — the view in which
                  staircasing, over-smoothing and discontinuity are visible.
  4. `zoom_*`     enlarged slices, chosen by distance to the nearest acquired slice
                  (i.e. by difficulty, from the mask alone) and NEVER by score. An
                  addition to the complete montage, never a replacement.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import torch

from comparisons.qualitative import _grid_page, _zoom       # identical renderers
from comparisons.qualitative import VMIN, VMAX
from . import protocol_oaizib as PO
from .reporting_oaizib import PRETTY, DISPLAY_ORDER


def _reformat_oaizib(preds, ret, title, path, D):
    """Through-plane reformats. A relabelled copy of `comparisons.qualitative._reformat`.

    The ONLY difference is the two y-axis labels. IR3C's version calls the `(H, z)` plane
    "sagittal" and the `(W, z)` plane "coronal", which is correct for a BraTS array whose
    in-plane axes are (L-R, P-A). The OAIZIB affine is real (RAS) and the anatomy IS
    recoverable, and it is different: the raw array is (R-L, A-P, S-I) and
    `prepare_volume(axis=0)` moves the R-L axis last, so the prepared array is
    (H, W, z) = (A-P, S-I, R-L) with z = the RECONSTRUCTION axis. The `(H, z)` plane at
    mid-W is therefore an AXIAL reformat (A-P against R-L) and the `(W, z)` plane at mid-H
    a CORONAL one (S-I against R-L). Both contain the reconstruction axis, which is what
    §41 requires: staircasing, over-smoothing and through-plane discontinuity are visible
    in exactly these two views. The labels are corrected rather than inherited, because an
    inherited label would be wrong. Geometry, colormap, intensity window (vmin=0, vmax=1),
    aspect and the acquired-slice markers are byte-identical to IR3C's.

    OAIZIB slices are 0.7 mm apart through-plane and 0.3646 mm (or 0.7292 mm under
    pipeline B) in plane, so `aspect="auto"` stretches these reformats rather than showing
    them at true anatomical proportions. That is inherited from IR3C's renderer and left
    unchanged so the figures stay directly comparable with the BraTS, OAI and IXI ones.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
            axes[0][j].set_ylabel(f"AXIAL\n(A-P, R-L) at S-I={xs}\n(R-L = recon axis, y)",
                                  fontsize=7)
            axes[1][j].set_ylabel(f"CORONAL\n(S-I, R-L) at A-P={ys}\n(R-L = recon axis, y)",
                                  fontsize=7)
    for r in (0, 1):
        for z in sorted(int(x) for x in ret):
            axes[r][0].axhline(z, color="tab:green", lw=0.25, alpha=0.55)
    fig.suptitle(title + "   (green lines on the left panel = acquired slices)", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _predictions(gt, ret, D, device, zs_model, ft_model):
    """Every method's reconstruction of one cell, in the fixed display order.

    Ground truth, the sparse input, all four classical baselines, IR3C zero-shot and
    IR3C OAIZIB-fine-tuned are produced from the SAME `gt` and the SAME `ret`, so every panel
    of every figure shows the same subject, the same R, the same missing slices, the same
    slice order, the same crop and the same intensity window (§39).
    """
    ret_s = sorted(int(r) for r in ret)
    out = {"Ground truth": gt}
    sparse = np.zeros_like(gt)
    sparse[:, :, ret_s] = gt[:, :, ret_s]
    out["Sparse input"] = sparse
    for kind in PO.BASELINES:                     # nearest, linear, cubic, bicubic
        out[PRETTY[kind]] = PO.interpolate_baseline(gt, ret, kind, D)
    out[PRETTY["IR3C_zeroshot"]] = PO.reconstruct(zs_model, gt, ret, D, device)
    out[PRETTY["IR3C_OAIZIB"]] = PO.reconstruct(ft_model, gt, ret, D, device)
    return out


def _load_finetuned(run_dir, device):
    import image_residual as IR
    ck = torch.load(os.path.join(run_dir, f"{PO.RUN_ID}_best_checkpoint.pt"),
                    map_location="cpu", weights_only=False)
    m = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def measure_runtime(run_dir, cfg, D, device, n_volumes=10):
    """Inference time per volume for every method, on identical inputs (§38)."""
    sp = PO.load_splits(run_dir)
    files = sp["test"][:int(n_volumes)]
    masks = PO.load_frozen_masks(run_dir, "test")
    ret = masks["R4_U0"]
    zs_model, _, _ = PO.load_ir3c_source_model(device)
    ft_model = _load_finetuned(run_dir, device)
    n_par = int(sum(p.numel() for p in ft_model.parameters()))

    def timed(fn, gt):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        fn(gt)
        if device == "cuda":
            torch.cuda.synchronize()
        return time.time() - t0

    runners = {k: (lambda g, k=k: PO.interpolate_baseline(g, ret, k, D))
               for k in PO.BASELINES}
    runners["IR3C_zeroshot"] = lambda g: PO.reconstruct(zs_model, g, ret, D, device)
    runners["IR3C_OAIZIB"] = lambda g: PO.reconstruct(ft_model, g, ret, D, device)

    gts = [PO.prepare_one(f, D)["vol01"] for f in files]
    for fn in runners.values():                    # warm-up, excluded from timing
        fn(gts[0])
    res = {}
    for name, fn in runners.items():
        ts = [timed(fn, g) for g in gts]
        res[name] = dict(mean=float(np.mean(ts)), sd=float(np.std(ts, ddof=1)),
                         n=len(ts),
                         params=(f"{n_par:,}" if name.startswith("IR3C") else "0"))
    out = dict(run_id=PO.RUN_ID, cell="R=4, U0", device=device,
               volume_shape=[int(x) for x in gts[0].shape],
               note=("Wall-clock seconds for one whole-volume reconstruction, measured on "
                     "the SAME 10 OAIZIB test volumes and the SAME mask for every method, on one "
                     "NVIDIA GB10. Interpolation baselines run on CPU (NumPy); the two "
                     "learned models run on GPU. These are different devices, so the "
                     "numbers are reported side by side but are NOT a like-for-like "
                     "hardware comparison."),
               methods=res)
    p = os.path.join(run_dir, "provenance", f"runtime_{PO.RUN_ID}.json")
    json.dump(out, open(p, "w"), indent=2)
    print(f"[qual] runtime -> {os.path.basename(p)}", flush=True)
    del zs_model, ft_model
    torch.cuda.empty_cache()
    return out


def make_all(run_dir, cfg, D, device):
    outdir = os.path.join(run_dir, "figures", "qualitative")
    os.makedirs(outdir, exist_ok=True)
    per_page = int(cfg.qualitative.slices_per_page)

    zs_model, _, _ = PO.load_ir3c_source_model(device)
    ft_model = _load_finetuned(run_dir, device)

    sp = PO.load_splits(run_dir)
    test_files = sp["test"]
    # Subjects are the FIRST n by sorted ID. Chosen before any score is looked at.
    chosen = test_files[:int(cfg.qualitative.n_subjects)]
    masks = PO.load_frozen_masks(run_dir, "test")

    index = []
    for f in chosen:
        subj = PO.subject_of(f)
        gt = PO.prepare_one(f, D)["vol01"]
        for cell in cfg.qualitative.cells:
            R, fam = int(cell[0]), str(cell[1])
            ret = masks[f"R{R}_{fam}"]
            ret_set = set(int(r) for r in ret)
            preds = _predictions(gt, ret, D, device, zs_model, ft_model)
            miss = PO.missing_of(ret, D)
            stem = f"{subj}_R{R}_{fam}"

            allz = list(range(D))
            pages = [allz[i:i + per_page] for i in range(0, len(allz), per_page)]
            for pi, zs in enumerate(pages):
                t = (f"{subj}  R={R}  {fam}  --  slices {zs[0]}-{zs[-1]} of the COMPLETE "
                     f"volume (page {pi + 1}/{len(pages)}; {len(miss)} of {D} slices are "
                     f"missing and reconstructed, the rest are acquired and marked ACQ)")
                f1 = os.path.join(outdir, f"montage_{stem}_p{pi + 1:02d}.png")
                _grid_page(preds, zs, ret_set, t, f1)
                index.append(dict(kind="montage_all_slices", subject=subj, R=R, family=fam,
                                  page=pi + 1, n_pages=len(pages), z_from=zs[0],
                                  z_to=zs[-1], file=os.path.relpath(f1, run_dir)))
                f2 = os.path.join(outdir, f"error_{stem}_p{pi + 1:02d}.png")
                _grid_page(preds, zs, ret_set, t + "  --  |error| (shared scale 0-0.35)",
                           f2, error=True, gt=gt)
                index.append(dict(kind="error_map_all_slices", subject=subj, R=R,
                                  family=fam, page=pi + 1, n_pages=len(pages),
                                  z_from=zs[0], z_to=zs[-1],
                                  file=os.path.relpath(f2, run_dir)))

            f3 = os.path.join(outdir, f"reformat_{stem}.png")
            _reformat_oaizib(preds, ret, f"{subj}  R={R}  {fam}  --  through-plane reformats of "
                                  f"the COMPLETE volume ({D} slices)", f3, D)
            index.append(dict(kind="through_plane_reformat", subject=subj, R=R, family=fam,
                              page=1, n_pages=1, z_from=0, z_to=D - 1,
                              file=os.path.relpath(f3, run_dir)))

            prof = PO.IR.masks.positional_profiles(ret, D)
            hard = sorted(miss, key=lambda z: (-prof["nearest"][z], z))
            for k, z in enumerate(hard[:int(cfg.qualitative.zoom_examples)
                                       if "zoom_examples" in cfg.qualitative else 3]):
                m2 = gt[:, :, z] > 0
                if not m2.any():
                    continue
                ys, xs = np.where(m2)
                cy, cx = int(ys.mean()), int(xs.mean())
                half = int(cfg.qualitative.zoom_half_extent
                           if "zoom_half_extent" in cfg.qualitative else 16)
                box = (max(0, cy - half), min(gt.shape[0], cy + half),
                       max(0, cx - half), min(gt.shape[1], cx + half))
                f4 = os.path.join(outdir, f"zoom_{stem}_z{z}.png")
                _zoom(preds, gt, z, box,
                      f"{subj}  R={R}  {fam}  z={z}  (distance to nearest acquired slice "
                      f"= {int(prof['nearest'][z])})", f4)
                index.append(dict(kind="zoom", subject=subj, R=R, family=fam, page=k + 1,
                                  n_pages=3, z_from=z, z_to=z,
                                  file=os.path.relpath(f4, run_dir)))
            print(f"[qual] {stem}: {len(pages)} montage pages + error maps + reformat",
                  flush=True)

    pd.DataFrame(index).to_csv(os.path.join(run_dir, f"{PO.RUN_ID}_qualitative_index.csv"),
                               index=False)
    print(f"[qual] {len(index)} figures -> {outdir}", flush=True)
    del zs_model, ft_model
    torch.cuda.empty_cache()
    measure_runtime(run_dir, cfg, D, device)
    return index
