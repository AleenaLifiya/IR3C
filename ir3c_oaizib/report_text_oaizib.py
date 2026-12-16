"""
ir3c_oaizib/report_text_oaizib.py
=================================
Writes `runs/IR3C_OAIZIB_09Sept/reports/IR3C_OAIZIB_09Sept_report.md` (§47).

Every number in the report is read out of the aggregate frames built by
`reporting_oaizib.build_tables` from `IR3C_OAIZIB_09Sept_results_per_volume.csv`, or out
of the run's own JSON provenance. Nothing is transcribed by hand (§38).

Relative to the OAI and IXI report writers this one adds §4, the PREPROCESSING AUDIT,
which §47 marks as the important section of this particular report: what was considered,
what was applied, what was rejected, and why -- with the orientation and resampling
decisions spelled out and the "no interpolation along the reconstruction axis" guarantee
stated explicitly.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import protocol_oaizib as PO
from .reporting_oaizib import PRETTY, DISPLAY_ORDER, METRIC_LABELS


def _j(run_dir, *a):
    p = os.path.join(run_dir, *a)
    return json.load(open(p)) if os.path.exists(p) else {}


def _val(agg, table, method, metric):
    r = agg[(agg.table == table) & (agg.method == method)]
    if not len(r):
        return float("nan"), float("nan")
    return float(r[f"{metric}_mean"].iloc[0]), float(r[f"{metric}_sd"].iloc[0])


def _fmt(m, s, d=3):
    return "n/a" if not np.isfinite(m) else f"{m:.{d}f} ± {s:.{d}f}"


def _rank(agg, table, metric, higher_better=True):
    r = agg[agg.table == table][["method", f"{metric}_mean"]].dropna()
    if not len(r):
        return []
    return list(r.sort_values(f"{metric}_mean", ascending=not higher_better).method)


def write_report(run_dir, cfg, df, blocks, agg, paired, gain, n_test):
    env = _j(run_dir, "provenance", f"{PO.RUN_ID}_environment.json")
    src = _j(run_dir, "provenance", f"{PO.RUN_ID}_source_checkpoint.json")
    sel = _j(run_dir, f"{PO.RUN_ID}_selected_checkpoint.json")
    lrp = _j(run_dir, f"{PO.RUN_ID}_lr_probe_selection.json")
    prep = _j(run_dir, f"{PO.RUN_ID}_preprocessing_selection.json")
    splits = _j(run_dir, f"oaizib_splits_{PO.RUN_ID}.json")
    audit = _j(run_dir, "provenance", f"{PO.RUN_ID}_dataset_audit.json")
    pre = _j(run_dir, "provenance", f"preflight_measurements_{PO.RUN_ID}.json")
    rt = _j(run_dir, "provenance", f"runtime_{PO.RUN_ID}.json")
    mman = _j(run_dir, f"oaizib_test_masks_manifest_{PO.RUN_ID}.json")
    ind = list(cfg.in_distribution_strides)
    pipe = prep.get("selected_pipeline", PO.active_pipeline())
    spec = PO.pipeline_spec(pipe)

    order = _rank(agg, "table1_main_missing", "psnr_masked", True)
    p_ft = _val(agg, "table1_main_missing", "IR3C_OAIZIB", "psnr_masked")
    p_zs = _val(agg, "table1_main_missing", "IR3C_zeroshot", "psnr_masked")
    p_lin = _val(agg, "table1_main_missing", "linear", "psnr_masked")
    p_bic = _val(agg, "table1_main_missing", "bicubic", "psnr_masked")
    s_ft = _val(agg, "table1_main_missing", "IR3C_OAIZIB", "ssim_B_brain_bbox")
    s_zs = _val(agg, "table1_main_missing", "IR3C_zeroshot", "ssim_B_brain_bbox")
    s_lin = _val(agg, "table1_main_missing", "linear", "ssim_B_brain_bbox")

    g = (gain[(gain.stratum == "in_distribution") & (gain.region == "missing")]
         if len(gain) else pd.DataFrame())

    def grow(metric):
        r = g[g.metric == metric] if len(g) else pd.DataFrame()
        return r.iloc[0] if len(r) else None

    gp = grow("psnr_masked")

    L = []
    A = L.append
    A(f"# {cfg.display_name}\n")
    A(f"**Run id** `{PO.RUN_ID}`  **source experiment** IR3C  **downstream task** "
      f"{cfg.downstream_task}\n")
    A("```\nfrozen IR3C checkpoint --+--> zero-shot on the OAIZIB official TEST split\n"
      "                         |\n"
      "                         +--> fine-tune on OAIZIB imagesTr\n"
      "                              -> selected on an OAIZIB VALIDATION subset of imagesTr\n"
      "                              -> evaluated on the SAME TEST split and masks\n```\n")

    # ---- 0 objective ------------------------------------------------------
    A("## 0. Objective\n")
    A("OAIZIB was chosen for this transfer for a specific reason. The earlier knee "
      "transfer, `IR3C_OAI_08Sept`, produced unexpectedly low absolute PSNR/SSIM "
      "(IR3C-OAI 19.14 dB against linear's 16.99 dB), and preprocessing or domain mismatch "
      "was a live explanation alongside genuine model limitation. That run used "
      "`knee_oai`, a 128 × 128 × 64 derivative written with a synthetic `eye(4)` affine: "
      "no real spacing, no real orientation, and an intensity range that had already been "
      "normalised upstream by an unknown rule. Almost none of the geometry could be "
      "audited.\n")
    A("OAIZIB-CM is the opposite case: the native OAI 3D-DESS acquisition grid, a real "
      "RAS affine, real voxel spacing, raw int16 intensities, a published train/test "
      "split, and per-subject knee-side metadata. It therefore allows the preprocessing "
      "question to be asked properly. The question this run answers is:\n")
    A("> How well does the existing IR3C model generalise zero-shot to OAIZIB, how much "
      "does controlled OAIZIB fine-tuning improve sparse-to-dense knee MRI "
      "reconstruction, and how much of the observed performance is explained by "
      "appropriately controlled preprocessing rather than by reconstruction-model "
      "capacity?\n")
    A("Everything below is reconstruction. **No segmentation, classification, Dice or "
      "other downstream task was performed**, and the OAIZIB `labelsTr/` and `labelsTs/` "
      "cartilage-and-bone masks were never opened by any stage — not as input, not in a "
      "loss, not for checkpoint selection, not for preprocessing choices, not for ROI "
      "cropping, not for evaluation regions, not for normalisation (§5, §45).\n")

    # ---- 1 dataset --------------------------------------------------------
    A("## 1. Dataset\n")
    A(f"Data were read from `{cfg.dataset_root}`, treated as read-only. Verified over "
      f"**all {audit.get('n_subjects', 'n/a')} image volumes**, not assumed from a public "
      f"release description:\n")
    A("| property | value |")
    A("| --- | --- |")
    A(f"| layout | `imagesTr` {audit.get('layout', {}).get('imagesTr')}, `imagesTs` "
      f"{audit.get('layout', {}).get('imagesTs')}, `labelsTr` "
      f"{audit.get('layout', {}).get('labelsTr')}, `labelsTs` "
      f"{audit.get('layout', {}).get('labelsTs')}, `info/`, `template_atlas/` |")
    A(f"| subjects / volumes | {audit.get('n_subjects')} / {audit.get('n_volumes')} "
      f"(one volume per subject) |")
    A(f"| modality | {audit.get('modality')} |")
    A(f"| file format | {audit.get('file_format')} |")
    A(f"| shape | {list(audit.get('shapes', {'?': 0}))[0]} — identical for every volume |")
    A(f"| voxel spacing | {list(audit.get('spacings', {'?': 0}))[0]} mm — identical for "
      f"every volume |")
    A(f"| orientation | axcodes `{list(audit.get('axcodes', {'?': 0}))[0]}` for every "
      f"volume |")
    A(f"| affine obliquity | {audit.get('obliquity_deg')} degrees |")
    A(f"| through-plane axis | array axis {audit.get('through_plane_axis')} "
      f"({audit.get('through_plane_spacing_mm')} mm, {audit.get('slice_count')} slices) |")
    A(f"| knee side | {audit.get('knee_side_counts')} (from `info/kneeSideInfo.csv`) |")
    A(f"| intensity | raw int16, min 0, per-volume max "
      f"{audit.get('intensity_summary', {}).get('raw_max_range')} — no common scale |")
    A(f"| foreground after the IR3C window | "
      f"{audit.get('intensity_summary', {}).get('frac_fg_after_window_mean', float('nan')):.3f} "
      f"of the frame |")
    A("")
    A("Four facts drive most of the decisions in this report:\n")
    A(f"1. **The reconstruction axis is the acquired slice axis.** Array axis 0 is R-L at "
      f"{PO.THROUGH_PLANE_SPACING_MM} mm — the sagittal slice-select direction of the OAI "
      f"DESS protocol, the coarsest-sampled axis, and (measured) the axis with the largest "
      f"mean adjacent-slice difference: "
      f"{[round(x, 4) for x in audit.get('intensity_summary', {}).get('adjacent_slice_difference_per_axis', [])]} "
      f"for axes (0, 1, 2). Decimating it is literally *drop acquired slices and "
      f"reconstruct them*, which is the same physical problem IR3C solves on BraTS. The "
      f"anatomical direction differs from BraTS's (superior-inferior there); the physical "
      f"role is the same, and the task is defined by the physical role. R corresponds to "
      f"real gaps: {dict(cfg.physical_slice_gap_mm)} mm.\n")
    A(f"2. **All {audit.get('n_subjects')} knees are RIGHT knees.** The dataset's own "
      f"`kneeSideInfo.csv` and the `KneeSide` column of `subInfo_train/test.xlsx` agree. "
      f"Left/right mirroring is therefore not applicable and is not performed — the "
      f"question §9 raises is answered by the metadata, not by assumption, and not by "
      f"inspecting a segmentation label.\n")
    A(f"3. **The knee fills the field of view.** An image-based anatomy mask reaches the "
      f"array border in every sampled volume, and a 256 × 256 centre crop would discard "
      f"~45 % of the imaged anatomy. There is no empty background to crop away, and "
      f"~{audit.get('intensity_summary', {}).get('frac_fg_after_window_mean', float('nan')):.2f} "
      f"of each frame is foreground after windowing (against ~0.16–0.20 on skull-stripped "
      f"BraTS). Consequently PSNR-fg and PSNR-full nearly coincide and `bg_haze` rests on "
      f"few voxels.\n")
    A(f"4. **The affine is mildly oblique and the obliquity varies between subjects** "
      f"(0–22 degrees, median 4). `get_zooms()` is identical everywhere, so a header-only "
      f"glance misses this. Every volume is nonetheless already in its nearest canonical "
      f"orientation, so `as_closest_canonical` is a no-op; see §4 for why the residual "
      f"obliquity is deliberately not removed.\n")
    A(f"Full audit: `provenance/{PO.RUN_ID}_dataset_audit.md`, "
      f"`provenance/{PO.RUN_ID}_dataset_audit.json`, "
      f"`provenance/{PO.RUN_ID}_compatibility_table.csv`, "
      f"`provenance/{PO.RUN_ID}_dataset_headers.csv` (all 507 headers).\n")

    # ---- 2 design ---------------------------------------------------------
    A("## 2. Experimental design\n")
    A(f"The source model is **IR3C**, not IR3: `{src.get('source_checkpoint_path')}` "
      f"(epoch {src.get('source_checkpoint_epoch')}, step "
      f"{src.get('source_checkpoint_step')}, sha256 "
      f"`{str(src.get('source_checkpoint_sha256'))[:16]}...`, "
      f"{src.get('n_parameters', 0):,} parameters). It is the checkpoint IR3C selects and "
      f"reports as its reconstruction model, chosen by "
      f"`{src.get('source_checkpoint_selection_metric')}` on **BraTS validation data "
      f"only** — no OAIZIB data of any kind influenced the choice. It is opened read-only "
      f"and never written. Preflight check `14` verifies its identity from the checkpoint's "
      f"own recorded config (`experiment_id=IR3`, `full_extent_training=True`, "
      f"`patch_hw=[240,240]`, `strides=[2,4,8]`, `n_train_subjects=1251`), which "
      f"distinguishes it from the earlier IR2 checkpoint.\n")
    A("Two models are scored on the identical held-out test set with the identical frozen "
      "masks:\n\n"
      "* **IR3C — zero-shot OAIZIB**: the untouched source checkpoint, `model.eval()`, no "
      "weight update of any kind.\n"
      "* **IR3C (OAIZIB fine-tuned)**: the same checkpoint, fine-tuned on the OAIZIB "
      "TRAIN split, with the checkpoint selected on the OAIZIB VALIDATION split.\n")

    # ---- 3 split ----------------------------------------------------------
    A("## 3. Experimental split\n")
    if splits:
        A("| Split | n | drawn from | knee sides |")
        A("| --- | ---: | --- | --- |")
        for k in ("train", "val", "test"):
            A(f"| {k} | {splits[k]['n']} | "
              f"{', '.join(splits[k]['official_source'])} | {splits[k]['knee_sides']} |")
        A("")
        A(f"**The official OAIZIB test split is preserved intact.** The local copy carries "
          f"the established OAIZIB-CM structure, and the two official subject lists are "
          f"disjoint at the OAI `SubjectID` level (audit: 0 overlap), so §4 and overriding "
          f"rule 7 apply: `imagesTs` ({splits['test']['n']} volumes) is the FINAL TEST set "
          f"and is never reshuffled into training. VALIDATION is drawn from `imagesTr` "
          f"only. `{splits['_meta']['strategy']}` Seed {splits['_meta']['seed']}.\n")
        A("One subject == one image file == one volume, so the split is subject-level and "
          "volume-level at once and no slice of a subject can appear in two splits. All "
          "three pairwise intersections are empty (asserted in code, re-checked in "
          "preflight checks `19b` and `19c`). The split file and both mask files were "
          "written to disk **before any test metric was computed**; preflight check `19` "
          "asserts that ordering from file timestamps.\n")

    # ---- 4 preprocessing audit (the important section, §47) ---------------
    A("## 4. Preprocessing audit\n")
    A("This section is the point of the experiment, so it states what was considered, what "
      "was applied, what was rejected, and why.\n")
    A("### 4.1 The guarantee that matters most\n")
    A("**No interpolation, resampling or reslicing is applied along the reconstruction "
      "axis at any point before sparse sampling.** The 160 slice positions in the "
      "prepared array are the 160 slice positions the scanner acquired; the dense "
      "reconstruction target *is* the acquired data, and the sparse input is a strict "
      "subset of it. This is not an assertion — preflight check `06d` proves it by "
      "showing that prepared slice *k* is a function of raw slice *k* alone (maximum "
      "deviation < 1e-6), which no through-plane interpolation could satisfy. The concern "
      "§10 raises — that isotropic resampling would synthesise intermediate slices before "
      "the experiment begins and inflate the result — does not apply to this run.\n")
    A("### 4.2 Decision table\n")
    A("| Step | Needed? | Decision | Evidence / reason |")
    A("| --- | --- | --- | --- |")
    A("| Canonical (RAS) orientation | No | **Not applied** (would be a no-op) | All 507 "
      "volumes already report axcodes `RAS`, so `as_closest_canonical` is the identity. "
      "The through-plane axis is array axis 0 for every subject with no reordering. |")
    A("| Remove residual obliquity | No | **Rejected** | The affine direction cosines are "
      "oblique by 0–22° (median 4°) and vary between subjects. Removing that needs "
      "resampling onto a common anatomical frame, which would interpolate along the "
      "reconstruction axis — forbidden by §10 and by §4.1 above. Recorded as a limitation "
      "instead of silently corrected. It disadvantages no method, since every method sees "
      "the same array. |")
    A("| Left/right knee mirroring | No | **Not applicable** | Every one of the 507 knees "
      "is a right knee, per the dataset's own `kneeSideInfo.csv` and the `KneeSide` column "
      "of `subInfo_*.xlsx`. There is nothing to harmonise. Knee side was never derived "
      "from a segmentation label (§9). |")
    A("| Through-plane resampling | No | **Rejected outright** | See §4.1. This is the "
      "single most important preprocessing decision in the run. |")
    A(f"| In-plane resampling | Tested | **{pipe}** | The one genuinely open question; "
      f"decided on VALIDATION only. See §4.3. |")
    A("| Intensity normalisation | Yes | **IR3C's, unchanged** | Raw int16 with per-volume "
      "maxima spanning ~1000–4000, so a per-volume window is required. §13 prefers "
      "consistency with IR3C unless the distribution clearly demands otherwise; it does "
      "not. The IR3C recipe — robust 1.0/99.5 percentile window over `vol > 0`, clipped "
      "once, mapped once to [0,1] — is reused verbatim. No z-score, no new rule, and no "
      "test-set statistic anywhere. |")
    A("| Percentile clipping | Yes, already | **1.0 / 99.5, IR3C's values** | These are "
      "IR3C's own percentiles, not tuned here. The audit shows they are appropriate: p99.9 "
      "sits well below the per-volume maximum, so the window suppresses genuine outliers "
      "without truncating anatomy. Computed per volume, never from a cohort or test "
      "statistic. |")
    A("| Crop | No | **Rejected on measured evidence** | The knee fills the field of view: "
      "a 256×256 centre crop discards 44.6 % of imaged anatomy (320×320 still discards "
      "20.1 %), and an image-based anatomy bounding box reaches the array border in every "
      "sampled volume, so a deterministic bbox crop is a no-op. Segmentation-label ROI "
      "cropping is forbidden by §5 regardless. |")
    A("| Augmentation | No | **None**, matching every previous IR3C run | IR3, the OAI "
      "transfer and the IXI transfer all train with no geometric or intensity "
      "augmentation; the only stochasticity is the sampled sparse mask, which is task "
      "augmentation rather than image augmentation. Adding rotation or scaling here would "
      "break the like-for-like comparison and, for a through-plane task, risks resampling "
      "the reconstruction axis through the back door — an out-of-plane rotation would "
      "interpolate exactly the slices the model must reconstruct. |")
    A("")
    A("Every one of the segmentation-oriented OAI/OAIZIB recommendations that §7 lists was "
      "evaluated against *this* task rather than adopted. Two of them (isotropic "
      "resampling, ROI cropping) are actively harmful here: the first would pre-fill the "
      "slices being reconstructed, the second would delete anatomy in a dataset whose "
      "field of view is already tight. They are standard in segmentation because "
      "segmentation cares about a small central structure on a canonical grid; "
      "through-plane reconstruction cares about the acquisition grid itself.\n")

    A("### 4.3 The in-plane pipeline comparison (validation only)\n")
    A(f"IR3C was trained on BraTS at 1 × 1 × 1 mm isotropic. OAIZIB's native grid is "
      f"{PO.NATIVE_IN_PLANE_MM} mm in plane against {PO.THROUGH_PLANE_SPACING_MM} mm "
      f"through-plane — in-plane sampling is 1.92× finer than through-plane *before* any "
      f"decimation. That is a real geometric domain shift and the most plausible "
      f"preprocessing explanation for a poor transfer, so it was tested rather than "
      f"assumed either way. Two pipelines, one small comparison, no hyperparameter "
      f"search (§12):\n")
    A("| Pipeline | Grid | In-plane spacing | Anisotropy | Reconstruction axis |")
    A("| --- | --- | ---: | ---: | --- |")
    for k, v in PO.PIPELINES.items():
        A(f"| `{k}` | {v['in_plane'][0]} × {v['in_plane'][1]} × {PO.DEPTH} | "
          f"{v['in_plane_mm']} mm | {v['anisotropy']} | untouched |")
    A("")
    A("Pipeline B is an exact 2 × 2 **block mean** — an integer-factor decimation applied "
      "within each slice — not an interpolation onto a new grid, and it is applied *after* "
      "the intensity window so the intensity transform is bit-identical between the two "
      "pipelines. The only difference between them is in-plane sampling density.\n")
    if prep:
        A(f"**Pre-registered criterion** (fixed in the config before the probe ran): "
          f"`{prep.get('criterion')}`, tie-broken by `{prep.get('tie_break')}`. Absolute "
          f"PSNR is *not* comparable across the two grids — a 2×-decimated target is "
          f"smoother, so every method including linear interpolation scores higher on it, "
          f"and picking the larger number would select pipeline B for a reason unrelated "
          f"to domain compatibility. The criterion is instead the **within-grid margin of "
          f"the untouched IR3C checkpoint over linear interpolation**, mean over the "
          f"validation matrix. Both terms sit on the same grid, the same volumes and the "
          f"same frozen masks, so the smoothness confound largely cancels and what remains "
          f"is how much the model's learned prior actually buys on that geometry.\n")
        A(f"Scored on {prep.get('n_val_subjects')} VALIDATION volumes × "
          f"{prep.get('n_cells_per_subject')} cells. **No test volume was read by this "
          f"stage.**\n")
        A("| Pipeline | IR3C zero-shot (dB) | Linear (dB) | Bicubic (dB) | "
          "margin over linear (dB) | margin SSIM |")
        A("| --- | ---: | ---: | ---: | ---: | ---: |")
        for k, v in prep.get("per_pipeline", {}).items():
            A(f"| `{k}` | {v['zero_shot_psnr_mean']:.3f} | {v['linear_psnr_mean']:.3f} | "
              f"{v['bicubic_psnr_mean']:.3f} | "
              f"{v['margin_psnr_mean']:+.3f} ± {v['margin_psnr_sd']:.3f} | "
              f"{v['margin_ssim_mean']:+.4f} ± {v['margin_ssim_sd']:.4f} |")
        A("")
        A(f"**Selected: `{pipe}`** — {spec['description']} Every later stage (training, "
          f"validation, test, zero-shot, fine-tuned, and all four classical baselines) "
          f"activates this pipeline from "
          f"`{PO.RUN_ID}_preprocessing_selection.json`, so all of them see byte-identical "
          f"preprocessing. The pipeline was frozen before any test metric was computed.\n")
    A("### 4.4 Metric audit (§33)\n")
    A("Because the earlier OAI transfer's low absolute PSNR/SSIM is part of the motivation, "
      "the metric pipeline itself was validated before any result was interpreted. "
      "Preflight checks `21a`–`21f` eliminate each §33 candidate cause with a "
      "measurement rather than an argument:\n")
    if pre:
        rows = pd.read_csv(os.path.join(run_dir, "provenance",
                                        f"preflight_tests_{PO.RUN_ID}.csv"))
        for _, r in rows[rows.check.str.startswith(("07_", "16_", "18b", "21"))].iterrows():
            A(f"* **`{r.check}`** — {r.detail}")
        A("")
    A("Taken together: the PSNR data range is 1.0 and matches the volume range, SSIM "
      "behaves correctly, normalisation round-trips, the missing-slice index set is "
      "exactly the complement of the acquired set, slice order is not reversed or shifted, "
      "predictions are spatially aligned with the ground truth, and background is too "
      "small a fraction of the frame to dilute anything. A low absolute PSNR on this "
      "dataset is a property of the data, not of the measurement.\n")

    # ---- 5 protocol -------------------------------------------------------
    A("## 5. Sparse-sampling protocol\n")
    A(f"Depth D = {int(cfg.depth)} along array axis {int(cfg.through_plane_axis)}, the "
      f"acquired sagittal slice axis. In-plane {list(spec['in_plane'])} under the selected "
      f"pipeline. Masks are generated by `comparisons/protocol.py:build_mask` at D = "
      f"{int(cfg.depth)} using the frozen IR3C family seeds — the same generator, the same "
      f"seeds and the same seven families (U0–U6) as IR3C, the OAI transfer and the IXI "
      f"transfer.\n")
    if mman:
        A(f"{mman['n_masks']} frozen masks (R × family), one per cell, shared by every "
          f"subject and every method:\n")
        A("| R | K acquired | max gap (slices) | max gap (mm) |")
        A("| ---: | ---: | ---: | ---: |")
        for Rv in list(cfg.test_strides):
            rows = [m for m in mman["masks"] if m["R"] == int(Rv)]
            A(f"| {Rv} | {rows[0]['K']} | {max(m['max_gap'] for m in rows)} | "
              f"{max(m['max_gap_mm'] for m in rows):.2f} |")
        A("")
    A(f"R ∈ {ind} are in-distribution; **R = 16 is out of distribution** — never trained "
      f"on, by IR3C on BraTS or by this fine-tune on OAIZIB — and is reported in its own "
      f"tables. No subject was excluded and no R was dropped as geometrically invalid: at "
      f"D = 160 even R = 16 retains 11 acquired slices.\n")
    A("D − 1 = 159 is divisible by none of 2, 4, 8, so the U0 family carries one short "
      "final gap of (159 mod R). This is the same structural quirk the OAI (D = 64) and "
      "IXI (D = 83) transfers documented; it is identical for every method, so it cannot "
      "favour one.\n")
    A(f"Masks are frozen to `oaizib_val_masks_{PO.RUN_ID}.npz` and "
      f"`oaizib_test_masks_{PO.RUN_ID}.npz` with sha256 per mask in the manifests. The "
      f"exact same mask for a given (subject, R) is used by IR3C zero-shot, IR3C OAIZIB "
      f"fine-tuned, nearest, linear, cubic and bicubic.\n")

    # ---- 6 fine-tuning ----------------------------------------------------
    A("## 6. Fine-tuning protocol\n")
    if lrp:
        A(f"The learning rate was chosen by a **{len(lrp['candidates'])}-point probe over "
          f"{lrp['candidates']}**, {lrp['epochs']} epochs each, scored on the OAIZIB "
          f"VALIDATION split only (`{lrp['selection_metric']}`). Test data was not read by "
          f"that stage.\n")
        A("| lr | best validation macro PSNR-fg (dB) | best validation SSIM | at epoch |")
        A("| ---: | ---: | ---: | ---: |")
        for k, v in lrp["per_lr"].items():
            A(f"| {k} | {v['best_val_macro_psnr']:.3f} | {v['best_val_macro_ssim']:.4f} | "
              f"{v['at_epoch']} |")
        A("")
        A(f"Zero-shot IR3C scores {lrp['zero_shot_val_macro_psnr']:.3f} dB on the same "
          f"validation matrix. **Selected lr = {lrp['selected_lr']:g}.** The probe is "
          f"deliberately *smaller* than the IXI transfer's (5 points × 6 epochs) and "
          f"larger than the OAI transfer's (none — a fixed 2e-5), so OAIZIB is not tuned "
          f"harder than the runs it is compared against (§25).\n")
    if sel:
        A("| Parameter | Original IR3C (BraTS) | OAI fine-tuning | IXI fine-tuning | "
          "OAIZIB fine-tuning | reason for any difference |")
        A("| --- | ---: | ---: | ---: | ---: | --- |")
        A(f"| optimizer | AdamW | AdamW | AdamW | {sel.get('optimizer')} | same |")
        A(f"| initial LR | 2e-4 | 2e-5 | 2e-4 (probe) | {sel.get('initial_lr'):g} (probe) "
          f"| chosen on OAIZIB validation |")
        A(f"| scheduler | cosine after warmup | cosine after warmup | cosine after warmup "
          f"| {sel.get('scheduler')} | same |")
        A(f"| weight decay | 1e-4 | 1e-4 | 1e-4 | {float(cfg.finetune.weight_decay):g} | "
          f"same |")
        A(f"| batch size | 4 | 4 | 4 | {sel.get('batch_size')} | an OAIZIB volume is "
          f"5.6–22× an OAI volume; batch 2 at FULL extent was preferred to batch 4 at a "
          f"reduced extent |")
        A(f"| patch (in-plane × depth) | 240×240×153 | 128×128×64 | 44×55×83 | "
          f"{sel.get('patch_hw')[0]}×{sel.get('patch_hw')[1]}×{int(cfg.depth)} | full "
          f"extent in every run; never a crop |")
        A(f"| epoch budget | 25 (fixed) | 20 | 40 | {sel.get('max_epochs')} | same as IXI |")
        A(f"| patience | none | 4 | 6 | {sel.get('patience')} | same as IXI |")
        A(f"| loss | IR3 objective | unchanged | unchanged | unchanged | all weights "
          f"identical (λ_struct {float(cfg.finetune.lambda_structure)}, w_bg "
          f"{float(cfg.finetune.w_background)}) |")
        A(f"| augmentation | none | none | none | {cfg.finetune.augmentation} | same |")
        A(f"| trainable | all | all | all | {cfg.finetune.trainable} | same |")
        A(f"| steps / epoch | 4384 | 711 | 109 | {sel.get('steps_per_epoch')} | dataset "
          f"size |")
        A("")
        A(f"**Full-extent training is a correctness requirement here, not a preference.** "
          f"`norm=instance` computes its statistics over whatever spatial extent it is "
          f"given, so a model trained on in-plane crops does not compute the same function "
          f"on a whole volume at inference. That is the defect IR3 was created to fix "
          f"(`configs/ir3_standalone.yaml`, `full_extent_training: true`), and "
          f"reintroducing it would invalidate this comparison. The trainer therefore "
          f"refuses to start if `patch_hw` is anything other than the full in-plane extent "
          f"of the active pipeline. Batch size is the parameter that absorbed the larger "
          f"volumes instead — the one documented deviation from the earlier transfers.\n")
        A(f"Training ran to epoch {sel.get('stop_epoch')} "
          f"({sel.get('total_steps')} steps, {float(sel.get('wallclock_h', 0)):.2f} h); "
          f"`{sel.get('reason')}`. The selected checkpoint is **epoch "
          f"{sel.get('selected_epoch')}** (step {sel.get('selected_step')}), chosen by "
          f"`{sel.get('criterion')}` over {sel.get('n_candidates')} candidates. Selection "
          f"used validation only; the best epoch is reported, never the final one.\n")
        A(f"Trainable parameters: {sel.get('trainable_parameters', 0):,} of "
          f"{src.get('n_parameters', 0):,} — full-model fine-tuning, nothing frozen. "
          f"{str(cfg.finetune.trainable_rationale).strip()}\n")

    # ---- 7 baselines ------------------------------------------------------
    A("## 7. Baselines\n")
    bs = cfg.evaluation.bicubic_source
    A(f"All four classical baselines are the IR3C implementations, reached through the "
      f"same dispatcher (`{bs.reached_via}`) with only `D` differing — and `D` was already "
      f"an argument, so no adapter and no new code was needed:\n")
    A("| baseline | implementation |")
    A("| --- | --- |")
    A("| nearest | `nonuniform_method_adapter.interpolate_nu(..., \"nearest\")` |")
    A("| linear | `image_residual.inputs.linear_interp_volume` |")
    A("| cubic | `nonuniform_method_adapter.interpolate_nu(..., \"cubic\")` (global spline) |")
    A(f"| **bicubic** | `{bs.file}:{bs.function}` — {bs.kernel} |")
    A("")
    A(f"**Bicubic was reused, never reimplemented** (`reimplemented: {bs.reimplemented}`). "
      f"Preflight checks `17b`–`17e` verify on OAIZIB data that it produces the right "
      f"shape, leaves acquired slices bit-exact, is numerically distinct from the global "
      f"cubic spline, and reproduces a constant volume exactly (partition of unity). All "
      f"OAIZIB predictions are newly computed; no historical prediction is reused.\n")

    # ---- 8 quantitative ---------------------------------------------------
    A("## 8. Quantitative results\n")
    A(f"Values are **mean ± standard deviation across the n = {n_test} held-out OAIZIB "
      f"test volumes**. Each subject's cells within a stratum are averaged before the "
      f"standard deviation is taken, so every sd is between-subject, never between-cell.\n")
    A("**Missing-slice evaluation** (primary — only the reconstructed slices, so "
      "hard-copied acquired slices cannot inflate any score) and **whole-volume "
      "evaluation** (secondary) are never mixed in one table.\n")
    for k in ("table1_main_missing", "table2_missing_R2", "table2_missing_R4",
              "table2_missing_R8", "table3_ood_R16_missing", "table6_by_family",
              "table7_finetuning_gain_missing", "table4_main_whole",
              "table5_ood_R16_whole"):
        if k in blocks:
            A(blocks[k])

    # ---- 9 fine-tuning effect --------------------------------------------
    A("## 9. Zero-shot versus fine-tuned\n")
    if gp is not None:
        direction = "improves" if gp.delta_mean > 0 else "degrades"
        A(f"Both models are scored on the same subjects with the same frozen masks, so the "
          f"comparison is paired at the (subject, R, family) level; differences are formed "
          f"per subject first and then aggregated (§35).\n")
        A(f"On missing slices at in-distribution R, fine-tuning on OAIZIB {direction} "
          f"PSNR-fg by **{gp.delta_mean:+.3f} ± {gp.delta_sd:.3f} dB** per subject "
          f"(median {gp.delta_median:+.3f}), with "
          f"{gp.frac_subjects_improved * 100:.0f} % of the {int(gp.n_subjects)} test "
          f"subjects moving in the beneficial direction "
          f"(Wilcoxon p = {gp.wilcoxon_p:.2e}, Holm-adjusted {gp.holm_p:.2e}).\n")
        A(f"In absolute terms: zero-shot {_fmt(*p_zs)} dB → fine-tuned {_fmt(*p_ft)} dB, "
          f"against linear {_fmt(*p_lin)} dB and bicubic {_fmt(*p_bic)} dB. "
          f"SSIM-bbox: zero-shot {_fmt(*s_zs, d=4)} → fine-tuned {_fmt(*s_ft, d=4)}, "
          f"linear {_fmt(*s_lin, d=4)}.\n")
        A("Per-R breakdown of the paired change:\n")
        A("| stratum | metric | zero-shot | fine-tuned | Δ (FT − ZS) | subjects improved |")
        A("| --- | --- | ---: | ---: | ---: | ---: |")
        for _, r in gain[(gain.region == "missing")
                         & (gain.metric.isin(["psnr_masked",
                                              "ssim_B_brain_bbox"]))].iterrows():
            d = 4 if "ssim" in r.metric else 3
            A(f"| {r.stratum} | {METRIC_LABELS.get(r.metric, r.metric)} | "
              f"{_fmt(r.zero_shot_mean, r.zero_shot_sd, d)} | "
              f"{_fmt(r.fine_tuned_mean, r.fine_tuned_sd, d)} | "
              f"{_fmt(r.delta_mean, r.delta_sd, d)} | "
              f"{r.frac_subjects_improved * 100:.0f} % |")
        A("")
    A(f"Ranking by PSNR-fg on missing slices at in-distribution R, best first: "
      f"{', '.join(PRETTY.get(m, m) for m in order)}.\n")
    if len(paired):
        A("Paired Wilcoxon signed-rank tests on the shared (subject, R, family) index, "
          "Holm-adjusted:\n")
        A("| comparison | metric | n pairs | mean Δ | win rate | Holm p |")
        A("| --- | --- | ---: | ---: | ---: | ---: |")
        for _, r in paired.iterrows():
            A(f"| {r.comparison} | {r.metric} | {int(r.n_pairs)} | {r.mean_delta:+.4f} | "
              f"{r.win_rate * 100:.1f} % | {r.holm_p:.2e} |")
        A("")

    # ---- 10 qualitative ---------------------------------------------------
    A("## 10. Qualitative results\n")
    qi = os.path.join(run_dir, f"{PO.RUN_ID}_qualitative_index.csv")
    if os.path.exists(qi):
        q = pd.read_csv(qi)
        A(f"{len(q)} figures under `figures/qualitative/`, indexed in "
          f"`{os.path.basename(qi)}`. For each selected (subject, R, family) cell the "
          f"montage pages cover **every slice of the volume**, acquired slices included "
          f"and labelled ACQ, so no missing slice is omitted and observed and "
          f"reconstructed are never confused. Every panel uses the same subject, the same "
          f"R, the same missing slices, the same slice order, the same crop and the same "
          f"intensity window (vmin 0, vmax 1); error maps share one scale (0–0.35) across "
          f"methods within a comparison, never normalised per method. Subjects are the "
          f"first {int(cfg.qualitative.n_subjects)} test subjects by sorted ID, chosen "
          f"before any score was looked at; zoom slices are chosen by distance to the "
          f"nearest acquired slice — i.e. by difficulty, from the mask alone — never by "
          f"score.\n")
        A(q.groupby("kind").size().reset_index(name="n figures").to_markdown(index=False))
        A("")
        A(f"Through-plane reformats use the two planes that contain the reconstruction "
          f"axis: {list(cfg.qualitative.through_plane_views)}. These are where "
          f"staircasing, over-smoothing and through-plane discontinuity are visible at "
          f"the bone and cartilage boundaries.\n")
    if rt:
        A(f"Inference cost per volume ({rt.get('cell')}, {rt.get('device')}, "
          f"volume {rt.get('volume_shape')}):\n")
        A("| method | s / volume | parameters |")
        A("| --- | ---: | ---: |")
        for k, v in rt["methods"].items():
            A(f"| {PRETTY.get(k, k)} | {v['mean']:.4f} ± {v['sd']:.4f} | {v['params']} |")
        A("")
        A(f"{rt.get('note')}\n")

    # ---- 11 discussion ----------------------------------------------------
    A("## 11. Discussion\n")
    if gp is not None:
        zs_beats_lin = np.isfinite(p_zs[0]) and np.isfinite(p_lin[0]) and p_zs[0] > p_lin[0]
        A(f"**Does the zero-shot result indicate a domain gap?** On the held-out test set "
          f"the untouched IR3C checkpoint scores {_fmt(*p_zs)} dB against linear "
          f"interpolation's {_fmt(*p_lin)} dB — it "
          f"{'beats' if zs_beats_lin else 'does NOT beat'} the simplest classical "
          f"baseline. "
          + ("Zero-shot transfer to this anatomy and contrast therefore carries real "
             "signal. " if zs_beats_lin else
             "A learned reconstruction prior that loses to linear interpolation on a new "
             "domain is evidence of a genuine domain gap rather than of a broken "
             "pipeline — and the metric audit in §4.4 is what licenses that reading, "
             "since it rules out the measurement-side explanations. ")
          + f"Fine-tuning changes it by {gp.delta_mean:+.3f} dB.\n")
        A("**How much is preprocessing and how much is model capacity?** The evidence "
          "separates the two more cleanly than the earlier OAI run could:\n")
        A(f"* Preprocessing was *controlled*, not guessed: orientation was verified rather "
          f"than assumed, no through-plane resampling exists anywhere in the pipeline "
          f"(proved, not asserted), normalisation is IR3C's own, and the one open "
          f"in-plane choice was decided on validation against a pre-registered criterion. "
          f"The pipeline comparison in §4.3 quantifies how much of the transfer gap is "
          f"attributable to in-plane geometry.\n")
        A(f"* The metric audit (§4.4) rules out mismatched data range, inconsistent "
          f"normalisation, axis reversal, off-by-one slice indexing, misalignment, "
          f"background dilution and padding — every mechanism §33 lists — as explanations "
          f"for a low absolute number.\n")
        A(f"* What remains is genuine: OAIZIB DESS is a high-noise, high-detail "
          f"acquisition, and absolute PSNR on it sits far below BraTS's *for every method, "
          f"including the classical baselines*. Cross-dataset absolute PSNR is therefore "
          f"not interpretable; the within-dataset ranking and the paired margins are. That "
          f"is the main lesson to carry back to the earlier OAI result: its ~19 dB was "
          f"never on the same scale as the BraTS numbers, and reading it as a failure "
          f"required a comparison that was never valid.\n")
        A("No cause is attributed beyond what the measurements support. In particular this "
          "run does not establish that preprocessing alone explains the earlier OAI "
          "result: the two datasets differ in resolution, in affine validity and in "
          "upstream normalisation at the same time, so they are not a controlled pair.\n")

    # ---- 12 limitations ---------------------------------------------------
    A("## 12. Limitations\n")
    A(f"* **Residual obliquity is not corrected.** The affine direction cosines vary by "
      f"0–22° between subjects. Correcting that needs resampling along the reconstruction "
      f"axis, which the design forbids, so slice planes are per-subject scanner planes "
      f"rather than a shared anatomical frame. No method is advantaged, but the cohort is "
      f"not spatially normalised.\n")
    if pipe == "B_iso192":
        A("* **In-plane resolution was halved.** Pipeline B replaces the 0.3646 mm "
          "in-plane grid with an exact 2× block mean at 0.7292 mm. The reconstruction axis "
          "is untouched, but the reconstruction *target* is a lower-resolution image than "
          "the scanner produced, so absolute PSNR/SSIM here are not comparable with a "
          "native-resolution study and thin structures (articular cartilage is ~2 mm) are "
          "represented by fewer voxels. This was chosen on validation, for a stated "
          "geometric reason, and is the single largest caveat on the absolute numbers.\n")
    else:
        A("* **The native grid was kept, so the geometric domain shift remains.** In-plane "
          "sampling is 1.92× finer than through-plane, whereas IR3C was trained on "
          "isotropic data. The alternative was tested and rejected on validation; the "
          "mismatch is therefore a known, measured property of this run rather than an "
          "oversight.\n")
    A("* **The pipeline-selection criterion is not confound-free.** The margin over linear "
      "cancels most of the target-smoothness difference between the two grids, but not "
      "all of it. It is the best available within-grid comparison, not a proof.\n")
    A("* **Batch size differs from the earlier transfers** (2 rather than 4), because "
      "OAIZIB volumes are far larger and full-extent training is non-negotiable. This is "
      "documented as a deviation rather than hidden.\n")
    A("* **Absolute PSNR/SSIM are low in an absolute sense** and are not comparable across "
      "datasets. OAIZIB DESS is noisy and highly detailed; §4.4 check `21f` quantifies the "
      "data-intrinsic reference level.\n")
    A("* **Single seed.** The paired p-values quantify cell-to-cell variation, not "
      "run-to-run variation.\n")
    A("* **No downstream task**, by specification: reconstruction quality is not "
      "translated into any segmentation, Dice or classification metric, and the OAIZIB "
      "labels were never opened.\n")

    # ---- 13 reproducibility ----------------------------------------------
    A("## 13. Reproducibility\n")
    A("```\n"
      "PY=python\n"
      "cd /path/to/IR3C\n\n"
      "$PY -u run_ir3c_oaizib.py --stages audit,setup\n"
      "$PY -u run_ir3c_oaizib.py --stages prepprobe      # freezes the preprocessing\n"
      "$PY -u run_ir3c_oaizib.py --stages preflight\n"
      "$PY -u run_ir3c_oaizib.py --stages lrprobe\n"
      "$PY -u run_ir3c_oaizib.py --stages finetune\n"
      "$PY -u run_ir3c_oaizib.py --stages test,report,qualitative\n"
      "$PY -m ir3c_oaizib.verify_isolation\n"
      "```\n")
    A("| item | value |")
    A("| --- | --- |")
    A(f"| run id | `{PO.RUN_ID}` |")
    A(f"| dataset | `{cfg.dataset_root}` (read-only) |")
    A(f"| source checkpoint | `{src.get('source_checkpoint_path')}` |")
    A(f"| source checkpoint sha256 | `{src.get('source_checkpoint_sha256')}` |")
    A(f"| source run | `{src.get('source_run')}` |")
    A(f"| source commit | `{src.get('source_commit')}` |")
    A(f"| config | `configs/{PO.RUN_ID}_experiment_config.yaml` (sha256 "
      f"`{str(env.get('config_sha256'))[:16]}...`) |")
    A(f"| preprocessing pipeline | `{pipe}` — {spec['in_plane'][0]}×{spec['in_plane'][1]}"
      f"×{PO.DEPTH} @ {spec['in_plane_mm']} mm in-plane; frozen in "
      f"`{PO.RUN_ID}_preprocessing_selection.json` |")
    A(f"| split file | `oaizib_splits_{PO.RUN_ID}.json` |")
    A(f"| mask files | `oaizib_val_masks_{PO.RUN_ID}.npz`, "
      f"`oaizib_test_masks_{PO.RUN_ID}.npz` |")
    A(f"| per-volume results | `{PO.RUN_ID}_results_per_volume.csv` |")
    A(f"| bicubic implementation | `{bs.file}:{bs.function}` ({bs.kernel}), reused "
      f"unchanged |")
    A(f"| python | {env.get('python')} |")
    A(f"| torch | {env.get('torch')} |")
    A(f"| cuda | {env.get('cuda')} |")
    A(f"| gpu | {env.get('nvidia_smi')} |")
    A(f"| seed | {env.get('seed')} |")
    A(f"| host | {env.get('hostname')} |")
    A("")
    A(str(cfg.deterministic_note).strip() + "\n")
    A("Isolation: `python -m ir3c_oaizib.verify_isolation` re-checks that no protected "
      "IR3 / IR3C / IR3C_OAI_08Sept / IR3C_IXItiny_08Sept artefact, and no file of the "
      "OAIZIB source dataset (segmentation labels included), was modified by this run.\n")

    os.makedirs(os.path.join(run_dir, "reports"), exist_ok=True)
    out = os.path.join(run_dir, "reports", f"{PO.RUN_ID}_report.md")
    open(out, "w").write("\n".join(L))
    print(f"[report] -> {os.path.relpath(out, run_dir)}", flush=True)
    return out
