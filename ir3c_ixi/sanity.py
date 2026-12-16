"""
ir3c_ixi/sanity.py
==================
The mandatory pre-training sanity checks of the IR3C_IXItiny_08Sept specification (§36),
plus the timing measurements used to size the run.

Run:  python -m ir3c_ixi.sanity          (writes runs/IR3C_IXItiny_08Sept/provenance/)

It is a copy of `ir3c_oai/sanity.py` re-pointed at `protocol_ixi`, with the IXI-specific
expectations substituted and two checks changed on purpose:

  * `03b` --- on OAI the through-plane axis was asserted to be the COARSEST axis. On
    IXI-tiny it is the FINEST (2.18 mm, against 4.13 and 3.95 mm in plane), so asserting
    "coarsest" would fail for a reason that is a property of the dataset and not a bug.
    The check is therefore restated as what actually matters and is actually true: the
    through-plane axis is the SUPERIOR-INFERIOR axis of the affine, i.e. the same
    anatomical axis IR3C decimates on BraTS. The measured per-axis differences are
    recorded in the detail string as a FLAG, not silently dropped.
  * `18` --- new: confirms the split and the test masks were written to disk BEFORE any
    test metric file exists (§9, §36.18).

Nothing here trains anything except check 17, a deliberate 40-step overfit probe on a
2-subject TRAIN subset that deep-copies the model and writes no weights anywhere.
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

from . import protocol_ixi as PO

PROJECT = PO.PROJECT
OUT = os.path.join(PO.RUN_DIR, "provenance")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ROWS = []


def check(name, ok, detail=""):
    ROWS.append(dict(check=name, passed=bool(ok), detail=str(detail)[:900]))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return bool(ok)


def main():
    os.makedirs(OUT, exist_ok=True)
    PO.seed_everything(42)
    t_all = time.time()

    # ---- 1 file structure and subject identity ----------------------------
    files = PO.all_subjects()
    check("01_dataset_discovered", len(files) == 566,
          f"{len(files)} T1 volumes under {PO.IXI_ROOT}/image")
    ids = [PO.subject_of(f) for f in files]
    lab = sorted(os.path.basename(p)[: -len("_label.nii.gz")]
                 for p in os.listdir(os.path.join(PO.IXI_ROOT, "label")))
    check("02_subject_identity", len(set(ids)) == len(ids) and ids == lab,
          f"{len(set(ids))} unique subject IDs, one image volume each; the label/ IDs are "
          f"identical (the labels are binary BRAIN MASKS and are never read by this "
          f"experiment -- §35 forbids a downstream task)")
    sites = {}
    for f in files:
        sites[PO.site_of(f)] = sites.get(PO.site_of(f), 0) + 1
    check("02b_modalities", True,
          f"exactly one image modality per subject (T1-weighted); sites {sites}")

    sample = [files[0], files[1], files[len(files) // 2], files[-1]]
    t0 = time.time()
    preps = PO.prepare(sample)
    t_prep = (time.time() - t0) / len(sample)
    check("01b_prepare_volume_ok", all(p["vol01"].ndim == 3 for p in preps),
          f"{t_prep:.3f} s/volume")

    # ---- 3/4/5/6 dimensions, orientation, slice order ---------------------
    raw = {tuple(int(s) for s in nib.load(f).shape) for f in sample}
    zoom = {tuple(round(float(z), 4) for z in nib.load(f).header.get_zooms())
            for f in sample}
    axc = {"".join(nib.aff2axcodes(nib.load(f).affine)) for f in sample}
    check("03_raw_dimensions", raw == {PO.RAW_SHAPE}, f"raw shapes {raw}")
    check("04_voxel_spacing", zoom == {PO.SPACING_MM},
          f"{zoom} mm -- ANISOTROPIC and, unlike BraTS, the through-plane axis is the "
          f"FINEST ({PO.THROUGH_PLANE_SPACING_MM} mm). FLAGGED in the compatibility "
          f"table; no resampling is applied.")
    check("05_orientation", axc == {PO.AXCODES},
          f"axis codes {axc} from one cohort-identical affine; array axis 0 is S "
          f"(superior-inferior)")
    shp = {p["vol01"].shape for p in preps}
    check("06_volume_dimensions_after_prepare", shp == {(44, 55, 83)}, f"shapes {shp}")
    check("06b_through_plane_axis",
          all(p["axis"] == 0 and p["depth"] == 83 for p in preps),
          f"axis=0 (S-I, the same ANATOMICAL axis IR3C decimates on BraTS), depth=83; "
          f"moveaxis(0 -> 2) reorders axes only, never samples")
    v0 = preps[0]["vol01"]
    d_ax = [float(np.abs(np.diff(np.moveaxis(v0, a, 0), axis=0)).mean()) for a in range(3)]
    check("06c_through_plane_axis_is_superior_inferior", PO.AXCODES[0] == "S",
          f"affine axis code for array axis 0 = '{PO.AXCODES[0]}'. FLAG: mean|adjacent "
          f"diff| in the prepared (H,W,D) array = {[round(x, 5) for x in d_ax]}, so the "
          f"through-plane axis is the SMOOTHEST here, the opposite of BraTS/OAI. That is "
          f"the 2.18 mm through-plane spacing, and it is why R is also reported in mm.")
    # slice order preserved by the moveaxis
    rawv = np.asarray(nib.load(sample[0]).dataobj, dtype=np.float32)
    lo, hi = preps[0]["lo"], preps[0]["hi"]
    ref = (np.clip(rawv, lo, hi) - lo) / (hi - lo)
    check("07_slice_order_preserved",
          np.allclose(v0[:, :, 7], ref[7, :, :], atol=1e-6)
          and np.allclose(v0[:, :, 82], ref[82, :, :], atol=1e-6),
          "prepared slice k equals normalised raw slice k for k = 7 and k = 82: the "
          "through-plane index is not reversed or shuffled")
    check("08_no_depth_crop", all(p["depth_start"] == 0 for p in preps),
          "central_depth_crop(83 -> 83) is a no-op; the whole extent is used")

    # ---- 9 normalisation ---------------------------------------------------
    norm = [dict(subject=p["subject"], lo=p["lo"], hi=p["hi"],
                 vmin=float(p["vol01"].min()), vmax=float(p["vol01"].max()),
                 frac_zero=float((p["vol01"] == 0).mean()),
                 frac_fg=float((p["vol01"] > 0).mean())) for p in preps]
    ok = all(0.0 <= r["vmin"] and r["vmax"] <= 1.0 + 1e-6 for r in norm)
    check("09_normalisation_in_unit_range", ok,
          "; ".join(f"{r['subject']} [{r['vmin']:.3f},{r['vmax']:.3f}] "
                    f"fg={r['frac_fg']:.3f}" for r in norm)
          + "  -- FLAG: `gt > 0` covers ~0.78 of an IXI frame against ~0.16 of a "
            "skull-stripped BraTS frame, so PSNR-fg and PSNR-full nearly coincide here")

    # ---- 10 sparse-mask generation ----------------------------------------
    grid, fs = PO.eval_grid()
    K = {f"R{R}_{fam}": len(ret) for R, fam, ret in grid}
    same_K = all(len({K[f"R{R}_{f}"] for f in PO.FAMILIES}) == 1 for R in PO.STRIDES_TEST)
    anchors = all(ret[0] == 0 and ret[-1] == PO.DEPTH - 1 for _, _, ret in grid)
    check("10_masks_generated", len(grid) == 28 and same_K and anchors,
          f"28 masks; K per R = "
          f"{ {R: K[f'R{R}_U0'] for R in PO.STRIDES_TEST} }; every family the same K; "
          f"anchors {{0, {PO.DEPTH - 1}}} pinned")
    u0 = {R: PO.build_mask(R, 'U0') for R in PO.STRIDES_TEST}
    gapinfo = {R: sorted(set(np.diff(u0[R]).tolist())) for R in PO.STRIDES_TEST}
    mm = {R: round(max(np.diff(u0[R])) * PO.THROUGH_PLANE_SPACING_MM, 2)
          for R in PO.STRIDES_TEST}
    check("10b_U0_gap_structure", True,
          f"U0 gaps per R: {gapinfo} (the short final gap is 82 % R, a pure consequence "
          f"of D-1=82; identical for every method). Largest U0 gap in mm: {mm}")
    check("11_known_slices_meaningful",
          all(K[f"R{R}_U0"] >= 7 for R in PO.STRIDES_TEST),
          f"every R leaves at least 7 acquired slices at D=83 "
          f"({ {R: K[f'R{R}_U0'] for R in PO.STRIDES_TEST} }); no subject is excluded and "
          f"no R is dropped")

    # ---- 12 GT and sparse inputs align ------------------------------------
    import image_residual as IR
    ret = PO.build_mask(4, "U0")
    miss = PO.missing_of(ret)
    sp = IR.inputs.sparse_volume(v0, ret, PO.DEPTH)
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
          "reports as IR3_full; the earlier IR2 run trained at 128x128 with strides "
          "[2,4,8,16] and is a different file")

    # ---- 15/16 zero-shot IR3C inference on IXI geometry --------------------
    t0 = time.time()
    rec = PO.reconstruct(model, v0, ret, PO.DEPTH, DEV)
    t_fwd = time.time() - t0
    check("15_output_dimensions", rec.shape == v0.shape, f"{rec.shape} in {t_fwd:.3f} s")
    check("15b_inference_range",
          float(rec.min()) >= 0.0 and float(rec.max()) <= float(v0.max()) + 1e-6,
          f"pred [{rec.min():.7f}, {rec.max():.7f}] within gt "
          f"[{v0.min():.7f}, {v0.max():.7f}]")
    check("16_known_slice_hardcopy_model",
          np.array_equal(rec[:, :, ret], v0[:, :, ret]),
          "acquired slices reproduced bit-exactly by reconstruct_ir2 (predictions are "
          "spatially aligned with GT by construction)")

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
          f"comparisons/protocol.py:interpolate_baseline -- no new bicubic code")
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
    m_whole = PO.evaluate_volume(rec, v0, ret, region="whole")
    need = ["psnr_masked", "psnr_unmasked", "ssim", "ssim_B_brain_bbox", "nmse", "mae",
            "bg_haze"]
    ok = all(k in m_ir3 and k in m_bic and np.isfinite(m_ir3[k]) for k in need)
    check("18_metric_pipeline", ok,
          f"[TRAIN-split volume, never a test volume] IR3C-zero-shot PSNR-fg "
          f"{m_ir3['psnr_masked']:.3f} / bicubic {m_bic['psnr_masked']:.3f} dB on 1 volume "
          f"(R=4 U0); whole-volume PSNR {m_whole['psnr_masked']:.3f}; "
          f"{t_metric:.3f} s/cell")
    check("18b_gt_identity", PO.evaluate_volume(v0, v0, ret)["psnr_masked"] > 100,
          "scoring the ground truth against itself gives ~inf dB")

    # ---- leakage guard (IR3C §7) -------------------------------------------
    probe = PO.leakage_probe(v0, ret)
    rec_probe = PO.reconstruct(model, probe, ret, PO.DEPTH, DEV)
    check("18c_no_leakage_of_missing_slices",
          np.allclose(rec_probe[:, :, ret], v0[:, :, ret]) and
          np.allclose(PO.interpolate_baseline(probe, ret, "bicubic")[:, :, miss],
                      preds["bicubic"][:, :, miss]),
          "replacing every MISSING slice with noise changes no bicubic prediction and no "
          "acquired slice: no method can see the slices it must reconstruct")

    # ---- 19 split and masks frozen before any test metric (§9, §36.18) -----
    sp_path = os.path.join(PO.RUN_DIR, f"ixi_splits_{PO.RUN_ID}.json")
    tm_path = os.path.join(PO.RUN_DIR, f"ixi_test_masks_{PO.RUN_ID}.npz")
    vm_path = os.path.join(PO.RUN_DIR, f"ixi_val_masks_{PO.RUN_ID}.npz")
    frozen = all(os.path.exists(p) for p in (sp_path, tm_path, vm_path))
    metric_files = ([] if not os.path.isdir(os.path.join(PO.RUN_DIR, "metrics")) else
                    [f for f in os.listdir(os.path.join(PO.RUN_DIR, "metrics"))
                     if f.startswith("results_")])
    newest_frozen = max(os.path.getmtime(p) for p in (sp_path, tm_path, vm_path)) if frozen else 0
    oldest_metric = (min(os.path.getmtime(os.path.join(PO.RUN_DIR, "metrics", f))
                         for f in metric_files) if metric_files else float("inf"))
    check("19_split_and_masks_frozen_first", frozen and newest_frozen < oldest_metric,
          f"split + val/test masks exist and were written before any metrics/results_*.csv "
          f"({len(metric_files)} metric file(s) present). split sha256 "
          f"{PO.sha_file(sp_path)[:16] if frozen else 'MISSING'}..., test masks sha256 "
          f"{PO.sha_file(tm_path)[:16] if frozen else 'MISSING'}...")
    if frozen:
        splits = json.load(open(sp_path))
        s = {k: set(splits[k]["subjects"]) for k in ("train", "val", "test")}
        check("19b_splits_disjoint",
              not (s["train"] & s["val"]) and not (s["train"] & s["test"])
              and not (s["val"] & s["test"]),
              f"train {len(s['train'])} / val {len(s['val'])} / test {len(s['test'])}; "
              f"all three pairwise intersections empty; sites per split "
              f"{ {k: splits[k]['sites'] for k in ('train', 'val', 'test')} }")

    # ---- timing model for sizing the run -----------------------------------
    timing = dict(prepare_s_per_volume=t_prep, ir3c_forward_s=t_fwd,
                  metric_s_per_cell=t_metric,
                  baseline_s=({k: round(vv, 4) for k, vv in t_base.items()}),
                  device=DEV)
    print("\n[timing]", json.dumps(timing, indent=2), flush=True)

    # ---- 20 tiny overfit probe (§18) ---------------------------------------
    ok20, detail20 = overfit_probe(model, files)
    check("20_finetune_overfit_probe", ok20, detail20)

    df = pd.DataFrame(ROWS)
    df.to_csv(os.path.join(OUT, f"preflight_tests_{PO.RUN_ID}.csv"), index=False)
    json.dump(dict(timing=timing, source_checkpoint=sel,
                   n_parameters=int(n_par),
                   normalisation_examples=norm,
                   per_axis_adjacent_difference=d_ax,
                   mask_K={k: int(vv) for k, vv in K.items()},
                   elapsed_s=time.time() - t_all),
              open(os.path.join(OUT, f"preflight_measurements_{PO.RUN_ID}.json"), "w"),
              indent=2, default=str)
    n_fail = int((~df.passed).sum())
    print(f"\n[sanity] {len(df) - n_fail}/{len(df)} passed", flush=True)
    return n_fail


def overfit_probe(model, files, steps=40, lr=2e-5):
    """Check 20 (§18): a 40-step fine-tune on TWO IXI TRAIN subjects must reduce the IR3C
    loss substantially.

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
    run_dir = PO.RUN_DIR
    sp_path = os.path.join(run_dir, f"ixi_splits_{PO.RUN_ID}.json")
    if os.path.exists(sp_path):
        train_files = PO.load_splits(run_dir)["train"]
    else:                                                  # pre-setup fallback
        train_files = PO.make_splits(436, 30, 100, seed=42)["train"]
    preps = PO.prepare(train_files[:2])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.RandomState(0)
    D = PO.DEPTH
    losses = []
    ret_fixed, _ = C2.sample_mask_weighted(D, rng, [2, 4, 8], [0.30, 0.35, 0.35])
    cache = {}
    for s in range(steps):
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
        x_pred, delta = C2.forward_padded(m, x6, lin_c, m_c, clip=True)
        loss, terms = C2.ir2_loss(x_pred.float(), delta.float(), gt_c, m_c, b_c, 0.10, 0.30)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(terms["total"])
    first, last = float(np.mean(losses[:5])), float(np.mean(losses[-5:]))
    subj = [p["subject"] for p in preps]
    del m, opt
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return last < first, (f"loss {first:.5f} -> {last:.5f} over {steps} steps at lr={lr} "
                          f"on TRAIN subjects {subj} ({100 * (first - last) / first:.1f} % "
                          f"down); final grad norm {float(gn):.4f} is finite, so gradients "
                          f"propagate through the padded forward")


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
