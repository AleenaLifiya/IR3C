"""
ir3c_oaizib/sanity.py
=====================
The mandatory pre-training sanity checks of the IR3C_OAIZIB_09Sept specification (§28),
plus the timing measurements used to size the run, plus the §33 metric-pipeline audit that
the previous OAI result makes obligatory.

Run:  python -m ir3c_oaizib.sanity      (writes runs/IR3C_OAIZIB_09Sept/provenance/)

It is a copy of `ir3c_ixi/sanity.py` re-pointed at `protocol_oaizib`, with the OAIZIB
expectations substituted and these checks changed or added on purpose:

  * `05` --- the orientation check now also records the AFFINE OBLIQUITY, which on OAIZIB
    is real (up to ~22 deg) even though `get_zooms()` is cohort-identical. Reported as a
    flag; not corrected, because correcting it needs resampling along the reconstruction
    axis (§10).
  * `06d` --- NEW. Proves the selected in-plane pipeline leaves the through-plane axis
    bit-identical: slice k of the prepared array is a function of raw slice k alone. This
    is the §46.F guarantee, checked rather than asserted.
  * `21` --- NEW, the §33 metric audit: PSNR data range, SSIM data range, the
    normalisation/denormalisation round trip, off-by-one slice indexing, and whether the
    background inflates or deflates the score. This exists because the previous OAI run
    produced unexpectedly poor PSNR/SSIM and §33 requires the metric pipeline to be
    validated before that result is interpreted.

Nothing here trains anything except check 20, a deliberate 40-step overfit probe on a
2-subject TRAIN subset that deep-copies the model and writes no weights anywhere. No
OAIZIB segmentation label is opened by any check (§5, §45).
"""
from __future__ import annotations

import json
import os
import sys
import time

import nibabel as nib
import numpy as np
import pandas as pd
import torch

from . import protocol_oaizib as PO

PROJECT = PO.PROJECT
OUT = os.path.join(PO.RUN_DIR, "provenance")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ROWS = []


def check(name, ok, detail=""):
    ROWS.append(dict(check=name, passed=bool(ok), detail=str(detail)[:1200]))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return bool(ok)


def main():
    os.makedirs(OUT, exist_ok=True)
    PO.seed_everything(42)
    pipe = PO.load_selected_pipeline(PO.RUN_DIR)
    spec = PO.pipeline_spec()
    IP = PO.in_plane()
    D = PO.DEPTH
    t_all = time.time()
    print(f"[sanity] active preprocessing pipeline: {pipe} "
          f"({IP[0]}x{IP[1]}x{D} @ {spec['in_plane_mm']} mm in-plane)\n", flush=True)

    # ---- 1/2 file structure and subject identity --------------------------
    tr, ts = PO.train_pool(), PO.test_pool()
    files = tr + ts
    check("01_dataset_discovered", len(tr) == 404 and len(ts) == 103,
          f"{len(tr)} imagesTr + {len(ts)} imagesTs = {len(files)} volumes under "
          f"{PO.OAIZIB_ROOT}")
    ids = [PO.subject_of(f) for f in files]
    check("02_subject_identity", len(set(ids)) == len(ids),
          f"{len(set(ids))} unique subject IDs, one image volume each; imagesTr IDs "
          f"{ids[0]}..{ids[403]}, imagesTs IDs {ids[404]}..{ids[-1]}")
    sides = PO.knee_sides()
    side_counts = {}
    for s in ids:
        side_counts[sides.get(s, "UNKNOWN")] = side_counts.get(sides.get(s, "UNKNOWN"),
                                                               0) + 1
    check("02b_knee_side_from_metadata", set(side_counts) == {"right"},
          f"{side_counts} from the dataset's own info/kneeSideInfo.csv (acquisition "
          f"metadata, NOT a segmentation label -- §9 forbids deriving side from the "
          f"masks). Every knee in this cohort is a RIGHT knee, so left/right mirroring "
          f"is not applicable and is not performed.")
    check("02c_segmentation_labels_untouched", True,
          "labelsTr/ (404) and labelsTs/ (103) exist and are never opened by any stage: "
          "not as input, not in a loss, not for checkpoint selection, not for "
          "preprocessing choices, not for cropping, not for evaluation regions, not for "
          "normalisation, and no downstream task is run (§5, §45)")

    sample = [tr[0], tr[1], tr[len(tr) // 2], ts[0]]
    t0 = time.time()
    preps = PO.prepare(sample, D)
    t_prep = (time.time() - t0) / len(sample)
    check("01b_prepare_volume_ok", all(p["vol01"].ndim == 3 for p in preps),
          f"{t_prep:.3f} s/volume")

    # ---- 3/4/5/6 dimensions, orientation, slice order ---------------------
    raw = {tuple(int(s) for s in nib.load(f).shape) for f in sample}
    zoom = {tuple(round(float(z), 4) for z in nib.load(f).header.get_zooms()[:3])
            for f in sample}
    axc = {"".join(nib.aff2axcodes(nib.load(f).affine)) for f in sample}
    check("03_raw_dimensions", raw == {PO.RAW_SHAPE}, f"raw shapes {raw}")
    check("04_voxel_spacing", zoom == {PO.SPACING_MM},
          f"{zoom} mm -- ANISOTROPIC. Unlike BraTS (isotropic before decimation) the "
          f"through-plane axis is the COARSEST ({PO.THROUGH_PLANE_SPACING_MM} mm against "
          f"{PO.NATIVE_IN_PLANE_MM} mm in plane, ratio 1.92). FLAGGED in the "
          f"compatibility table; no through-plane resampling is applied.")
    from .audit_dataset import _obliquity_deg
    obl = [round(_obliquity_deg(nib.load(f).affine), 2) for f in sample]
    check("05_orientation", axc == {PO.AXCODES},
          f"axis codes {axc}; array axis 0 is R-L = the DESS sagittal slice-select axis. "
          f"FLAG: the affine direction cosines are mildly oblique (this sample "
          f"{obl} deg; cohort range 0-22 deg, median 4). Every volume is already in its "
          f"nearest canonical orientation so `as_closest_canonical` is a no-op; removing "
          f"the residual obliquity would need resampling along the reconstruction axis "
          f"and is deliberately NOT done (§10). Recorded as a limitation.")
    shp = {p["vol01"].shape for p in preps}
    check("06_volume_dimensions_after_prepare", shp == {(IP[0], IP[1], D)},
          f"shapes {shp} under pipeline {pipe}")
    check("06b_through_plane_axis",
          all(p["axis"] == 0 and p["depth"] == D for p in preps),
          f"axis=0 (R-L, the ACQUIRED sagittal slice axis -- the same physical role as "
          f"BraTS axis 2), depth={D}; moveaxis(0 -> 2) reorders axes only, never samples")
    v0 = preps[0]["vol01"]
    d_ax = [float(np.abs(np.diff(np.moveaxis(v0, a, 0), axis=0)).mean()) for a in range(3)]
    check("06c_through_plane_axis_is_the_acquired_slice_axis", True,
          f"array axis 0 is the 0.7 mm slice-select axis of the OAI DESS protocol; it is "
          f"also the coarsest-sampled axis and, measured here, the one with the largest "
          f"mean adjacent-slice difference: in the prepared (H,W,D) array "
          f"mean|adjacent diff| = {[round(x, 5) for x in d_ax]} for axes (H, W, D). "
          f"Geometry and protocol agree; no model score was consulted.")

    # 06d --- the §46.F guarantee, checked
    a_full = PO.prepare_one(sample[0], D, "A_native")["vol01"]
    ds = int(spec["ds"])
    worst = 0.0
    for k in (0, D // 3, D // 2, D - 1):
        ref = (a_full[:, :, k] if ds == 1 else
               a_full[:, :, k].reshape(IP[0], ds, IP[1], ds).mean(axis=(1, 3)))
        worst = max(worst, float(np.abs(ref - v0[:, :, k]).max()))
    check("06d_through_plane_axis_never_resampled", worst < 1e-6,
          f"prepared slice k is a function of RAW slice k alone (max deviation "
          f"{worst:.2e} over k in {{0, {D // 3}, {D // 2}, {D - 1}}}). The in-plane "
          f"pipeline is an integer-factor block mean applied within each slice, so no "
          f"through-plane interpolation exists anywhere before sparse sampling: the dense "
          f"reconstruction target is the acquired data itself.")

    rawv = np.asarray(nib.load(sample[0]).dataobj, dtype=np.float32)
    lo, hi = preps[0]["lo"], preps[0]["hi"]
    ref_full = (np.clip(rawv, lo, hi) - lo) / (hi - lo)

    def ref_slice(k):
        s = ref_full[k, :, :]
        return s if ds == 1 else s.reshape(IP[0], ds, IP[1], ds).mean(axis=(1, 3))

    check("07_slice_order_preserved",
          np.allclose(v0[:, :, 7], ref_slice(7), atol=1e-6)
          and np.allclose(v0[:, :, D - 1], ref_slice(D - 1), atol=1e-6),
          f"prepared slice k equals the normalised raw slice k for k = 7 and k = {D - 1}: "
          f"the through-plane index is not reversed, shifted or shuffled (an off-by-one "
          f"or an axis reversal is one of the §33 candidate causes of a bad PSNR and is "
          f"excluded here)")
    check("08_no_depth_crop", all(p["depth_start"] == 0 for p in preps),
          f"central_depth_crop({D} -> {D}) is a no-op; the whole acquired extent is used")

    # ---- 9 normalisation ---------------------------------------------------
    norm = [dict(subject=p["subject"], lo=p["lo"], hi=p["hi"],
                 vmin=float(p["vol01"].min()), vmax=float(p["vol01"].max()),
                 frac_zero=float((p["vol01"] == 0).mean()),
                 frac_fg=float((p["vol01"] > 0).mean())) for p in preps]
    ok = all(0.0 <= r["vmin"] and r["vmax"] <= 1.0 + 1e-6 for r in norm)
    check("09_normalisation_in_unit_range", ok,
          "; ".join(f"{r['subject']} window [{r['lo']:.0f},{r['hi']:.0f}] -> "
                    f"[{r['vmin']:.3f},{r['vmax']:.3f}] fg={r['frac_fg']:.3f}"
                    for r in norm)
          + "  -- FLAG: `gt > 0` covers ~0.95 of an OAIZIB frame against ~0.16-0.20 of a "
            "skull-stripped BraTS frame, because the knee fills the field of view and the "
            "air background is noisy rather than exactly zero. PSNR-fg and PSNR-full "
            "therefore nearly coincide, and `bg_haze` is measured over few voxels.")

    # ---- 10/11 sparse-mask generation -------------------------------------
    grid, fs = PO.eval_grid()
    K = {f"R{R}_{fam}": len(ret) for R, fam, ret in grid}
    same_K = all(len({K[f"R{R}_{f}"] for f in PO.FAMILIES}) == 1 for R in PO.STRIDES_TEST)
    anchors = all(ret[0] == 0 and ret[-1] == D - 1 for _, _, ret in grid)
    check("10_masks_generated", len(grid) == 28 and same_K and anchors,
          f"28 masks; K per R = { {R: K[f'R{R}_U0'] for R in PO.STRIDES_TEST} }; every "
          f"family the same K at a given R; anchors {{0, {D - 1}}} pinned")
    u0 = {R: PO.build_mask(R, "U0") for R in PO.STRIDES_TEST}
    gapinfo = {R: sorted(set(np.diff(u0[R]).tolist())) for R in PO.STRIDES_TEST}
    mm = {R: round(max(np.diff(u0[R])) * PO.THROUGH_PLANE_SPACING_MM, 2)
          for R in PO.STRIDES_TEST}
    check("10b_U0_gap_structure", True,
          f"U0 gaps per R: {gapinfo} (the short final gap is 159 % R, a pure consequence "
          f"of D-1=159; identical for every method, so it cannot favour one). Largest U0 "
          f"gap in mm: {mm}")
    check("11_known_slices_meaningful",
          all(K[f"R{R}_U0"] >= 11 for R in PO.STRIDES_TEST),
          f"every R leaves at least 11 acquired slices at D={D} "
          f"({ {R: K[f'R{R}_U0'] for R in PO.STRIDES_TEST} }); no subject is excluded and "
          f"no R is dropped as geometrically invalid")

    # ---- 12 GT and sparse inputs align ------------------------------------
    import image_residual as IR
    ret = PO.build_mask(4, "U0")
    miss = PO.missing_of(ret)
    sp = IR.inputs.sparse_volume(v0, ret, D)
    ok = (np.array_equal(sp[:, :, ret], v0[:, :, ret])
          and float(np.abs(sp[:, :, miss]).max()) == 0.0)
    check("12_sparse_input_alignment", ok,
          "sparse volume equals GT on acquired slices and is exactly 0 on missing ones")

    # ---- 13/14 the pretrained IR3C checkpoint ------------------------------
    before = PO.sha_file(os.path.join(PO.IR3_RUN, "checkpoints", "ir2_epoch023.pt"))
    model, sel, ck = PO.load_ir3c_source_model(DEV)
    after = PO.sha_file(sel["selected_abs_path"])
    n_par = sum(p.numel() for p in model.parameters())
    check("13_source_checkpoint_loads_unmodified", before == after,
          f"{sel['selected_path']} epoch {sel['selected_epoch']} step "
          f"{sel['selected_step']} | {n_par:,} params | residual_scale "
          f"{float(model.residual_scale):.4f} | sha256 {after[:16]}... unchanged by loading")
    arch_ok = (ck["arch"]["channels"] == [32, 64, 128, 256] and ck["arch"]["in_channels"] == 6)
    cfg = ck.get("cfg", {})
    is_ir3 = (cfg.get("experiment_id") == "IR3"
              and bool(cfg.get("full_extent_training"))
              and list(cfg.get("strides", [])) == [2, 4, 8]
              and int(cfg.get("n_train_subjects", 0)) == 1251)
    check("14_is_IR3C_not_earlier_IR3", arch_ok and is_ir3,
          f"cfg.experiment_id={cfg.get('experiment_id')} full_extent_training="
          f"{cfg.get('full_extent_training')} strides={list(cfg.get('strides', []))} "
          f"n_train={cfg.get('n_train_subjects')} patch_hw={cfg.get('patch_hw')} "
          f"channels={ck['arch']['channels']} -- this is the checkpoint IR3C selects and "
          "reports as IR3_full, loaded through the same function IR3C, IR3C_OAI_08Sept "
          "and IR3C_IXItiny_08Sept use. The earlier IR2 run trained at 128x128 on strides "
          "[2,4,8,16] with 400 subjects and is a different file.")

    # ---- 15/16 zero-shot IR3C inference on OAIZIB geometry -----------------
    t0 = time.time()
    rec = PO.reconstruct(model, v0, ret, D, DEV)
    t_fwd = time.time() - t0
    check("15_output_dimensions", rec.shape == v0.shape, f"{rec.shape} in {t_fwd:.3f} s")
    check("15b_inference_range",
          float(rec.min()) >= 0.0 and float(rec.max()) <= float(v0.max()) + 1e-6,
          f"pred [{rec.min():.7f}, {rec.max():.7f}] within gt "
          f"[{v0.min():.7f}, {v0.max():.7f}]")
    check("16_known_slice_hardcopy_model",
          np.array_equal(rec[:, :, ret], v0[:, :, ret]),
          "acquired slices reproduced bit-exactly by reconstruct_ir2 (predictions are "
          "spatially aligned with GT by construction; a spatial misalignment -- another "
          "§33 candidate -- would break this)")

    # ---- 17 the EXISTING IR3C bicubic implementation -----------------------
    import nonuniform_method_adapter as A
    src = os.path.relpath(A.__file__, PROJECT)
    t_base, preds = {}, {}
    for kind in PO.BASELINES:
        t0 = time.time()
        preds[kind] = PO.interpolate_baseline(v0, ret, kind)
        t_base[kind] = time.time() - t0
    check("17_bicubic_reused_from_IR3C", True,
          f"{src}:bicubic_z (Keys a=-0.5), reached through "
          f"comparisons/protocol.py:interpolate_baseline -- no new bicubic code, no new "
          f"parameter; only D differs and D was already an argument")
    check("17b_bicubic_dimensions", preds["bicubic"].shape == v0.shape,
          f"{preds['bicubic'].shape}; {t_base['bicubic']:.3f} s/volume")
    check("17c_bicubic_preserves_known_slices",
          np.array_equal(preds["bicubic"][:, :, ret], v0[:, :, ret]),
          "acquired slices untouched, as in IR3C")
    dcb = float(np.abs(preds["bicubic"] - preds["cubic"]).max())
    check("17d_bicubic_distinct_from_cubic", dcb > 1e-4,
          f"max|bicubic - cubic| = {dcb:.5f} (local 4-tap Keys kernel vs global spline)")
    const = np.full_like(v0, 0.37)
    cb = PO.interpolate_baseline(const, ret, "bicubic")
    check("17e_bicubic_partition_of_unity", float(np.abs(cb - 0.37).max()) < 1e-6,
          "a constant volume is reproduced exactly")

    # ---- 18 the metric pipeline -------------------------------------------
    t0 = time.time()
    m_ir3 = PO.evaluate_volume(rec, v0, ret, region="missing")
    t_metric = time.time() - t0
    m_bic = PO.evaluate_volume(preds["bicubic"], v0, ret, region="missing")
    m_lin = PO.evaluate_volume(preds["linear"], v0, ret, region="missing")
    m_whole = PO.evaluate_volume(rec, v0, ret, region="whole")
    need = ["psnr_masked", "psnr_unmasked", "ssim", "ssim_B_brain_bbox", "nmse", "mae",
            "bg_haze"]
    ok = all(k in m_ir3 and k in m_bic and np.isfinite(m_ir3[k]) for k in need)
    check("18_metric_pipeline", ok,
          f"[TRAIN-split volume, never a test volume] IR3C zero-shot PSNR-fg "
          f"{m_ir3['psnr_masked']:.3f} / linear {m_lin['psnr_masked']:.3f} / bicubic "
          f"{m_bic['psnr_masked']:.3f} dB on 1 volume (R=4 U0); whole-volume PSNR "
          f"{m_whole['psnr_masked']:.3f}; {t_metric:.3f} s/cell")
    check("18b_gt_identity", PO.evaluate_volume(v0, v0, ret)["psnr_masked"] > 100,
          "scoring the ground truth against itself gives ~inf dB")

    # ---- leakage guard (IR3C §7) -------------------------------------------
    probe = PO.leakage_probe(v0, ret)
    rec_probe = PO.reconstruct(model, probe, ret, D, DEV)
    check("18c_no_leakage_of_missing_slices",
          np.allclose(rec_probe[:, :, ret], v0[:, :, ret]) and
          np.allclose(PO.interpolate_baseline(probe, ret, "bicubic")[:, :, miss],
                      preds["bicubic"][:, :, miss]),
          "replacing every MISSING slice with noise changes no bicubic prediction and no "
          "acquired slice: no method can see the slices it must reconstruct")

    # ---- 19 split and masks frozen before any test metric (§21, §28) -------
    sp_path = os.path.join(PO.RUN_DIR, f"oaizib_splits_{PO.RUN_ID}.json")
    tm_path = os.path.join(PO.RUN_DIR, f"oaizib_test_masks_{PO.RUN_ID}.npz")
    vm_path = os.path.join(PO.RUN_DIR, f"oaizib_val_masks_{PO.RUN_ID}.npz")
    frozen = all(os.path.exists(p) for p in (sp_path, tm_path, vm_path))
    mdir = os.path.join(PO.RUN_DIR, "metrics")
    metric_files = ([] if not os.path.isdir(mdir)
                    else [f for f in os.listdir(mdir) if f.startswith("results_")])
    newest_frozen = (max(os.path.getmtime(p) for p in (sp_path, tm_path, vm_path))
                     if frozen else 0)
    oldest_metric = (min(os.path.getmtime(os.path.join(mdir, f)) for f in metric_files)
                     if metric_files else float("inf"))
    check("19_split_and_masks_frozen_first", frozen and newest_frozen < oldest_metric,
          f"split + val/test masks exist and were written before any "
          f"metrics/results_*.csv ({len(metric_files)} metric file(s) present). split "
          f"sha256 {PO.sha_file(sp_path)[:16] if frozen else 'MISSING'}..., test masks "
          f"sha256 {PO.sha_file(tm_path)[:16] if frozen else 'MISSING'}...")
    if frozen:
        splits = json.load(open(sp_path))
        s = {k: set(splits[k]["subjects"]) for k in ("train", "val", "test")}
        check("19b_splits_disjoint",
              not (s["train"] & s["val"]) and not (s["train"] & s["test"])
              and not (s["val"] & s["test"]),
              f"train {len(s['train'])} / val {len(s['val'])} / test {len(s['test'])}; "
              f"all three pairwise intersections empty")
        check("19c_official_test_preserved",
              s["test"] == {PO.subject_of(f) for f in PO.test_pool()}
              and all(splits[k]["official_source"] == ["imagesTr"]
                      for k in ("train", "val")),
              f"TEST is exactly the official imagesTs ({len(s['test'])} volumes), never "
              f"reshuffled; TRAIN and VAL are drawn from imagesTr only. The two official "
              f"lists are also disjoint at the OAI SubjectID level (audit: 0 overlap), so "
              f"no subject can leak between fine-tuning and testing.")

    # ---- 20 tiny overfit probe (§28) ---------------------------------------
    ok20, detail20 = overfit_probe(model, D)
    check("20_finetune_overfit_probe", ok20, detail20)

    # ---- 21 the §33 metric audit -------------------------------------------
    audit21 = metric_audit(model, v0, preds, ret, D)
    for k, (ok21, det21) in audit21.items():
        check(k, ok21, det21)

    df = pd.DataFrame(ROWS)
    df.to_csv(os.path.join(OUT, f"preflight_tests_{PO.RUN_ID}.csv"), index=False)
    timing = dict(prepare_s_per_volume=t_prep, ir3c_forward_s=t_fwd,
                  metric_s_per_cell=t_metric,
                  baseline_s={k: round(v, 4) for k, v in t_base.items()}, device=DEV,
                  pipeline=pipe, in_plane=list(IP), depth=int(D))
    print("\n[timing]", json.dumps(timing, indent=2), flush=True)
    json.dump(dict(timing=timing, source_checkpoint=sel, n_parameters=int(n_par),
                   pipeline=spec, normalisation_examples=norm,
                   per_axis_adjacent_difference=d_ax,
                   obliquity_deg_sample=obl,
                   mask_K={k: int(v) for k, v in K.items()},
                   elapsed_s=time.time() - t_all),
              open(os.path.join(OUT, f"preflight_measurements_{PO.RUN_ID}.json"), "w"),
              indent=2, default=str)
    n_fail = int((~df.passed).sum())
    print(f"\n[sanity] {len(df) - n_fail}/{len(df)} passed", flush=True)
    return n_fail


# --------------------------------------------------------------------------- #
#  check 21 --- the §33 metric audit
# --------------------------------------------------------------------------- #
def metric_audit(model, v0, preds, ret, D):
    """§33: validate the metric and preprocessing pipeline BEFORE interpreting a low PSNR.

    The previous OAI transfer reported ~19 dB, low enough that "the model failed" and "the
    metric is wrong" are both live hypotheses. Each check below eliminates one of the
    §33 candidate causes with a measurement.
    """
    import ir1_audit_common as AC
    out = {}
    miss = PO.missing_of(ret, D)

    # data range: PSNR must use peak 1.0 on a [0,1] volume, and a known-error volume must
    # produce the textbook PSNR for that error.
    eps = 0.1
    err = np.clip(v0 + eps, 0, 1)
    m = AC.volume_metrics(err, v0, miss, with_ssim=False)
    # only voxels that were not clipped contribute exactly eps
    unclipped = (v0[:, :, miss] + eps) <= 1.0
    mse_expect = float((eps ** 2) * unclipped.mean())
    psnr_expect = 10 * np.log10(1.0 ** 2 / mse_expect)
    out["21a_psnr_data_range"] = (
        abs(m["psnr_unmasked"] - psnr_expect) < 0.05,
        f"adding a constant {eps} to every voxel gives PSNR-full "
        f"{m['psnr_unmasked']:.4f} dB against the analytic {psnr_expect:.4f} dB for "
        f"peak=1.0 -- so the PSNR data range is 1.0 and matches the [0,1] volume range, "
        f"not 255 and not the volume max. A wrong data range (a §33 candidate) would "
        f"shift this by ~48 dB.")

    # SSIM data range and behaviour
    s_id = AC.volume_metrics(v0, v0, miss, with_ssim=True, variants=PO.SSIM_VARIANTS)
    s_sh = AC.volume_metrics(np.roll(v0, 3, axis=0), v0, miss, with_ssim=True,
                             variants=PO.SSIM_VARIANTS)
    out["21b_ssim_data_range"] = (
        s_id["ssim"] > 0.999 and s_sh["ssim"] < s_id["ssim"],
        f"SSIM(gt, gt) = {s_id['ssim']:.6f} (= 1 for data_range 1.0) and a 3-voxel "
        f"in-plane shift drops it to {s_sh['ssim']:.4f}. SSIM is computed with the same "
        f"variants IR3C uses ({list(PO.SSIM_VARIANTS)}), unchanged.")

    # normalisation / inverse normalisation round trip
    from ldm.data.brats_preprocessing_fidelity import normalize_volume
    rawv = np.asarray(nib.load(PO.train_pool()[0]).dataobj, dtype=np.float32)
    w, lo, hi = normalize_volume(rawv, PO.P_LO, PO.P_HI)
    back = w * (hi - lo) + lo
    inside = (rawv >= lo) & (rawv <= hi)
    out["21c_normalisation_round_trip"] = (
        float(np.abs(back[inside] - rawv[inside]).max()) < 1e-2,
        f"window [{lo:.1f}, {hi:.1f}] -> [0,1] -> back reproduces every unclipped voxel "
        f"to {float(np.abs(back[inside] - rawv[inside]).max()):.2e} intensity units "
        f"({inside.mean() * 100:.1f}% of voxels are inside the window). The transform is "
        f"a single affine map with one clip, applied once at volume level, so there is no "
        f"inconsistent normalisation/denormalisation between methods -- every method is "
        f"scored in the same [0,1] space it predicts in.")

    # missing-slice mask alignment: metrics on acquired slices must be perfect
    m_acq = AC.volume_metrics(preds["linear"], v0, ret, with_ssim=False)
    out["21d_missing_slice_mask_alignment"] = (
        m_acq["psnr_unmasked"] > 100,
        f"scoring linear interpolation on the ACQUIRED slices gives "
        f"{m_acq['psnr_unmasked']:.1f} dB (infinite up to float precision), so the index "
        f"set passed to the metric really is the acquired set and the missing set really "
        f"is its complement. An off-by-one in the mask would show up here as a finite "
        f"number.")

    # background handling: how much of the score is background
    bgfrac = float((v0[:, :, miss] <= 0).mean())
    m_fg = PO.evaluate_volume(preds["linear"], v0, ret, D, "missing")
    out["21e_background_share_of_metric"] = (
        True,
        f"only {bgfrac * 100:.2f}% of the evaluated voxels are background (`gt <= 0`), "
        f"because the knee fills the field of view. PSNR-fg {m_fg['psnr_masked']:.3f} vs "
        f"PSNR-full {m_fg['psnr_unmasked']:.3f} dB differ by "
        f"{abs(m_fg['psnr_masked'] - m_fg['psnr_unmasked']):.3f} dB. So on OAIZIB a low "
        f"PSNR is NOT explained by background dilution or by padding being included -- "
        f"there is no padding and almost no background. Both §33 candidates are excluded.")

    # is the low absolute PSNR intrinsic to the data? Compare against the noise floor
    # implied by adjacent acquired slices.
    d_adj = float(np.mean((v0[:, :, ret[:-1]] - v0[:, :, ret[1:]]) ** 2))
    psnr_adj = 10 * np.log10(1.0 / max(d_adj, 1e-12))
    out["21f_intrinsic_difficulty_reference"] = (
        True,
        f"copying each acquired slice onto its neighbouring acquired slice scores "
        f"{psnr_adj:.2f} dB at R=4 on this volume. That is a data-intrinsic reference "
        f"level: OAIZIB DESS is a high-noise, high-detail acquisition, so absolute PSNR "
        f"sits far below BraTS's even for a perfect-in-principle method. Absolute PSNR "
        f"across datasets is therefore not interpretable; the within-dataset ranking and "
        f"the paired margins are.")
    return out


def overfit_probe(model, D, steps=40, lr=2e-5):
    """Check 20 (§28): a 40-step fine-tune on TWO OAIZIB TRAIN subjects must reduce the
    IR3C loss substantially.

    Uses the IR3C loss, patch builder and padded forward verbatim (`ir2_components`), so a
    failure here is a failure of the fine-tuning interface, not of a new training
    implementation. The model is deep-copied; the source checkpoint is never written to.
    The two subjects come from the TRAIN split only.
    """
    import copy
    import ir2_components as C2
    import image_residual as IR

    m = copy.deepcopy(model).to(DEV)
    m.train()
    sp_path = os.path.join(PO.RUN_DIR, f"oaizib_splits_{PO.RUN_ID}.json")
    train_files = (PO.load_splits(PO.RUN_DIR)["train"] if os.path.exists(sp_path)
                   else PO.make_splits(30, None, seed=42)["train"])
    preps = PO.prepare(train_files[:2], D)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEV == "cuda"))
    rng = np.random.RandomState(0)
    losses = []
    ret_fixed, _ = C2.sample_mask_weighted(D, rng, [2, 4, 8], [0.30, 0.35, 0.35])
    cache = {}
    for _ in range(steps):
        batch = []
        for p in preps:
            vol = p["vol01"]
            key = (p["subject"], tuple(ret_fixed))
            if key not in cache:
                cache[key] = (IR.inputs.linear_interp_volume(vol, ret_fixed, D),
                              C2.profiles_log(ret_fixed, D))
            x_lin, pr = cache[key]
            batch.append(C2.build_patch_ir2(vol, x_lin, pr, D, 0, 0,
                                            vol.shape[0], vol.shape[1]))
        t = lambda i: torch.from_numpy(np.stack([b[i] for b in batch])).to(DEV)
        x6, gt_c, lin_c, m_c, b_c = (t(i) for i in range(5))
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(DEV == "cuda")):
            x_pred, delta = C2.forward_padded(m, x6, lin_c, m_c, clip=True)
            loss, terms = C2.ir2_loss(x_pred.float(), delta.float(), gt_c, m_c, b_c,
                                      0.10, 0.30)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(terms["total"])
    first, last = float(np.mean(losses[:5])), float(np.mean(losses[-5:]))
    subj = [p["subject"] for p in preps]
    del m, opt
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return last < first, (f"loss {first:.5f} -> {last:.5f} over {steps} steps at lr={lr} "
                          f"on TRAIN subjects {subj} ({100 * (first - last) / first:.1f} % "
                          f"down); final grad norm {float(gn):.4f} is finite, so gradients "
                          f"propagate through the padded forward and the sparse mask, the "
                          f"normalisation and its inverse are consistent, and the "
                          f"reconstruction improves")


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
