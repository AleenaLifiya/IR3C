"""
ir3c_oaizib/prep_probe.py
=========================
The preprocessing sanity comparison of §12, and nothing more.

The previous OAI transfer produced unexpectedly poor absolute PSNR/SSIM, and §7 asks
whether a better-controlled preprocessing pipeline improves domain compatibility. This
module answers that with a SMALL, pre-registered, VALIDATION-ONLY comparison of the two
candidate in-plane pipelines defined in `protocol_oaizib.PIPELINES`:

    A_native   384 x 384 x 160 @ 0.3646 x 0.3646 x 0.700 mm   (no resampling at all)
    B_iso192   192 x 192 x 160 @ 0.7292 x 0.7292 x 0.700 mm   (exact 2x2 in-plane block
                                                               mean; anisotropy 0.96)

A third candidate -- any form of cropping -- was rejected in the dataset audit without
being run, on measured evidence: the knee fills the field of view, so a 256 x 256 centre
crop discards ~45 % of the imaged anatomy and an image-based bounding box is a no-op.
Segmentation-label ROI cropping is forbidden outright by §5. No fourth candidate is
considered: §12 explicitly forbids a large preprocessing search.

NEITHER candidate resamples the reconstruction axis. That is the point of the design and
is asserted here as a check, not assumed.

THE PRE-REGISTERED CRITERION (fixed in the config before this runs)
------------------------------------------------------------------
Absolute PSNR cannot be compared across the two grids: the pipeline-B target is smoother,
so every method -- including linear interpolation -- scores higher on it, and picking the
larger number would select pipeline B for a reason unrelated to domain compatibility. The
criterion is instead the WITHIN-GRID margin of the untouched IR3C checkpoint over linear
interpolation,

    margin = mean over the validation matrix of [ PSNR(IR3C zero-shot) - PSNR(linear) ]

with the SSIM margin as the tie-break. Both terms are computed on the same grid, the same
volumes and the same frozen masks, so the target-smoothness confound largely cancels and
what is left is how much the model's learned prior actually buys on that geometry. The
residual confound is reported as a limitation rather than claimed to be zero.

Only the untouched IR3C checkpoint is used here -- no weights are updated, no TEST volume
is read, and the fine-tuned model does not exist yet. The chosen pipeline is written to
`IR3C_OAIZIB_09Sept_preprocessing_selection.json` and every later stage reads it from
there, so training, validation, test, zero-shot, fine-tuned and all four classical
baselines are guaranteed to see byte-identical preprocessing (§8, §31).
"""
from __future__ import annotations

import gc
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from . import protocol_oaizib as PO


def _assert_axis_untouched(path, D):
    """Prove, per pipeline, that the reconstruction axis is bit-identical to pipeline A's.

    Slice k of the pipeline-B array must be exactly the 2x2 block mean of slice k of the
    pipeline-A array -- i.e. a function of that one slice alone. If any through-plane
    interpolation had crept in, a slice would depend on its neighbours and this would fail.
    """
    a = PO.prepare_one(path, D, "A_native")["vol01"]
    b = PO.prepare_one(path, D, "B_iso192")["vol01"]
    ok_shape = (a.shape == (384, 384, D) and b.shape == (192, 192, D))
    worst = 0.0
    for k in (0, D // 3, D // 2, D - 1):
        ref = a[:, :, k].reshape(192, 2, 192, 2).mean(axis=(1, 3))
        worst = max(worst, float(np.abs(ref - b[:, :, k]).max()))
    return dict(shapes_ok=bool(ok_shape), depth_A=int(a.shape[2]), depth_B=int(b.shape[2]),
                max_abs_slicewise_deviation=worst,
                through_plane_untouched=bool(ok_shape and worst < 1e-6),
                subject=PO.subject_of(path))


@torch.no_grad()
def run(run_dir, cfg, device="cuda", D=PO.DEPTH):
    val_files = PO.load_splits(run_dir)["val"]
    strides = [int(x) for x in cfg.val_strides]
    fams = list(cfg.families)
    masks = PO.load_frozen_masks(run_dir, "val")
    cells = [(R, fam, masks[f"R{R}_{fam}"]) for R in strides for fam in fams]

    axis_checks = [_assert_axis_untouched(f, D) for f in val_files[:3]]
    if not all(c["through_plane_untouched"] for c in axis_checks):
        raise SystemExit(f"[prepprobe] through-plane axis NOT preserved: {axis_checks}")
    print(f"[prepprobe] through-plane axis verified untouched on "
          f"{len(axis_checks)} validation volumes (max slice-wise deviation "
          f"{max(c['max_abs_slicewise_deviation'] for c in axis_checks):.2e})", flush=True)

    model, sel, _ = PO.load_ir3c_source_model(device)
    rows = []
    for pipe in [str(p) for p in cfg.preprocessing.candidates]:
        PO.set_pipeline(pipe)
        spec = PO.pipeline_spec()
        t0 = time.time()
        print(f"\n[prepprobe] === {pipe}: {spec['in_plane'][0]}x{spec['in_plane'][1]}x{D} "
              f"@ {spec['in_plane_mm']} mm in-plane, anisotropy {spec['anisotropy']} ===",
              flush=True)
        for i, f in enumerate(val_files):
            prep = PO.prepare_one(f, D)
            gt = prep["vol01"]
            for (R, fam, ret) in cells:
                zs = PO.evaluate_volume(PO.reconstruct(model, gt, ret, D, device), gt, ret,
                                        D, region="missing")
                li = PO.evaluate_volume(PO.interpolate_baseline(gt, ret, "linear", D), gt,
                                        ret, D, region="missing")
                bi = PO.evaluate_volume(PO.interpolate_baseline(gt, ret, "bicubic", D), gt,
                                        ret, D, region="missing")
                rows.append(dict(pipeline=pipe, subject=prep["subject"], R=int(R),
                                 mask_family=fam,
                                 in_plane_mm=spec["in_plane_mm"],
                                 anisotropy=spec["anisotropy"],
                                 zs_psnr=zs["psnr_masked"], zs_ssim=zs["ssim"],
                                 lin_psnr=li["psnr_masked"], lin_ssim=li["ssim"],
                                 bic_psnr=bi["psnr_masked"], bic_ssim=bi["ssim"],
                                 margin_psnr=zs["psnr_masked"] - li["psnr_masked"],
                                 margin_ssim=zs["ssim"] - li["ssim"],
                                 zs_bg_haze=zs["bg_haze"], lin_bg_haze=li["bg_haze"]))
            if (i + 1) % 5 == 0 or i == 0:
                el = time.time() - t0
                print(f"[prepprobe] {pipe}: {i + 1}/{len(val_files)} volumes  {el:.0f}s  "
                      f"ETA {el / (i + 1) * (len(val_files) - i - 1) / 60:.1f} min",
                      flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(run_dir, str(cfg.preprocessing.probe_file)), index=False)

    # per-subject first, then across subjects -- the project's standard aggregation
    per_sub = df.groupby(["pipeline", "subject"], as_index=False).mean(numeric_only=True)
    summ = per_sub.groupby("pipeline").agg(
        n_subjects=("margin_psnr", "size"),
        margin_psnr_mean=("margin_psnr", "mean"), margin_psnr_sd=("margin_psnr", "std"),
        margin_ssim_mean=("margin_ssim", "mean"), margin_ssim_sd=("margin_ssim", "std"),
        zs_psnr_mean=("zs_psnr", "mean"), zs_psnr_sd=("zs_psnr", "std"),
        lin_psnr_mean=("lin_psnr", "mean"), lin_psnr_sd=("lin_psnr", "std"),
        bic_psnr_mean=("bic_psnr", "mean"), bic_psnr_sd=("bic_psnr", "std"),
        zs_ssim_mean=("zs_ssim", "mean"), lin_ssim_mean=("lin_ssim", "mean"),
        zs_bg_haze_mean=("zs_bg_haze", "mean"),
    ).reset_index().sort_values(["margin_psnr_mean", "margin_ssim_mean"], ascending=False)
    summ.to_csv(os.path.join(run_dir, "tables",
                             f"{PO.RUN_ID}_preprocessing_probe_summary.csv"), index=False)

    best = str(summ.iloc[0].pipeline)
    out = dict(
        run_id=PO.RUN_ID,
        selected_pipeline=best,
        selected_spec=PO.pipeline_spec(best),
        candidates={p: PO.pipeline_spec(p) for p in
                    [str(x) for x in cfg.preprocessing.candidates]},
        rejected_without_running=dict(C_crop=str(cfg.preprocessing.C_crop)),
        criterion=str(cfg.preprocessing.selection.metric),
        tie_break=str(cfg.preprocessing.selection.tie_break),
        criterion_rationale=str(cfg.preprocessing.selection.rationale),
        split_used="validation",
        n_val_subjects=int(len(val_files)),
        n_cells_per_subject=len(cells),
        per_pipeline={r.pipeline: dict(
            margin_psnr_mean=float(r.margin_psnr_mean),
            margin_psnr_sd=float(r.margin_psnr_sd),
            margin_ssim_mean=float(r.margin_ssim_mean),
            margin_ssim_sd=float(r.margin_ssim_sd),
            zero_shot_psnr_mean=float(r.zs_psnr_mean),
            linear_psnr_mean=float(r.lin_psnr_mean),
            bicubic_psnr_mean=float(r.bic_psnr_mean),
            zero_shot_ssim_mean=float(r.zs_ssim_mean),
            linear_ssim_mean=float(r.lin_ssim_mean),
            zero_shot_bg_haze_mean=float(r.zs_bg_haze_mean))
            for _, r in summ.iterrows()},
        through_plane_axis_checks=axis_checks,
        source_checkpoint=sel["selected_abs_path"],
        test_data_read=False,
        note=("Frozen BEFORE any test metric is computed. Every later stage activates this "
              "pipeline through protocol_oaizib.load_selected_pipeline(), so training, "
              "validation, test, zero-shot, fine-tuned and all four classical baselines "
              "share byte-identical preprocessing. Absolute PSNR is not comparable across "
              "the two rows of this table -- only the margins are; see criterion_rationale."))
    json.dump(out, open(PO.selection_path(run_dir), "w"), indent=2, default=str)

    print("\n[prepprobe] validation summary (per-subject means, then across subjects):")
    print(summ.round(4).to_string(index=False))
    print(f"\n[prepprobe] SELECTED: {best}  "
          f"(margin over linear {out['per_pipeline'][best]['margin_psnr_mean']:+.3f} dB, "
          f"SSIM {out['per_pipeline'][best]['margin_ssim_mean']:+.4f})", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out, df, summ
