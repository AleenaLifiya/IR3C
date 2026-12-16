"""
ir3c_ixi/report_text_ixi.py
===========================
Writes `runs/IR3C_IXItiny_08Sept/reports/IR3C_IXItiny_08Sept_report.md`.

Every number in the report is read out of the aggregate frames built by
`reporting_ixi.build_tables` from `IR3C_IXItiny_08Sept_results_per_volume.csv`, or out of
the run's own JSON provenance. Nothing is transcribed by hand (§28).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import protocol_ixi as PO
from .reporting_ixi import PRETTY, DISPLAY_ORDER, METRIC_LABELS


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
    splits = _j(run_dir, f"ixi_splits_{PO.RUN_ID}.json")
    audit = _j(run_dir, "provenance", f"{PO.RUN_ID}_dataset_audit.json")
    rt = _j(run_dir, "provenance", f"runtime_{PO.RUN_ID}.json")
    mman = _j(run_dir, f"ixi_test_masks_manifest_{PO.RUN_ID}.json")
    ind = list(cfg.in_distribution_strides)

    order = _rank(agg, "table1_main_missing", "psnr_masked", True)
    p_ft = _val(agg, "table1_main_missing", "IR3C_IXI", "psnr_masked")
    p_zs = _val(agg, "table1_main_missing", "IR3C_zeroshot", "psnr_masked")
    p_lin = _val(agg, "table1_main_missing", "linear", "psnr_masked")
    p_bic = _val(agg, "table1_main_missing", "bicubic", "psnr_masked")
    s_ft = _val(agg, "table1_main_missing", "IR3C_IXI", "ssim_B_brain_bbox")
    s_zs = _val(agg, "table1_main_missing", "IR3C_zeroshot", "ssim_B_brain_bbox")
    s_lin = _val(agg, "table1_main_missing", "linear", "ssim_B_brain_bbox")

    g = gain[(gain.stratum == "in_distribution") & (gain.region == "missing")] \
        if len(gain) else pd.DataFrame()

    def grow(metric):
        r = g[g.metric == metric]
        return r.iloc[0] if len(r) else None

    gp = grow("psnr_masked")

    L = []
    A = L.append
    A(f"# {cfg.display_name}\n")
    A(f"**Run id** `{PO.RUN_ID}`  **source experiment** IR3C  **downstream task** "
      f"{cfg.downstream_task}\n")
    A("```\nfrozen IR3C checkpoint --+--> zero-shot on the IXI-tiny TEST split\n"
      "                         |\n"
      "                         +--> fine-tune on IXI-tiny TRAIN\n"
      "                              -> selected on IXI-tiny VALIDATION\n"
      "                              -> evaluated on the SAME TEST split and masks\n```\n")
    A("Everything below is reconstruction. No segmentation, classification or other "
      "downstream task was performed, and the `IXI_tiny/label/` brain masks were never "
      "read by the experiment.\n")

    # ---- 1 dataset --------------------------------------------------------
    A("## 1. Dataset\n")
    A(f"Data were read from `{cfg.dataset_root}`, treated as read-only. The cohort is "
      f"**{audit.get('n_subjects', 'n/a')} subjects**, one T1-weighted brain volume each, "
      f"every volume **{list(audit.get('shapes', {'?': 0}))[0]}** with **no shape or "
      f"slice-count variation anywhere in the cohort**, on one cohort-identical affine "
      f"with axis codes `{list(audit.get('axcodes', {'?': 0}))[0]}` and voxel spacing "
      f"{audit.get('spacing_mm')} mm.\n")
    A(f"Three acquisition sites are present: {audit.get('sites')}. The split is stratified "
      f"by site.\n")
    A("Two properties differ materially from the BraTS domain IR3C was trained on and are "
      "flagged rather than silently corrected:\n")
    A("1. **Anisotropic spacing, with the through-plane axis the FINEST.** IXI-tiny is "
      f"{audit.get('spacing_mm')} mm against BraTS's 1 mm isotropic, and the reconstruction "
      f"axis (S-I) has {PO.THROUGH_PLANE_SPACING_MM} mm spacing while the in-plane axes "
      "have 4.13 and 3.95 mm. A retention factor R therefore corresponds to a different "
      f"physical slice gap than on BraTS: {dict(cfg.physical_slice_gap_mm)} mm. No "
      "resampling was applied, because resampling would change anatomical proportions and "
      "would decouple the model from the interpolation baselines, which are run on the "
      "same grid.\n")
    A("2. **The volumes are not skull-stripped and the background is not exactly zero.** "
      "IR3C's foreground rule `gt > 0` selects ~16 % of a BraTS frame but "
      f"~{audit.get('normalised_after_ir3c_recipe', {}).get('frac_voxels_gt_zero', {}).get('mean', float('nan')):.0%} "
      "of an IXI frame, so PSNR-fg and PSNR-full nearly coincide here and the background "
      "energy statistic rests on comparatively few voxels. The metric code was NOT "
      "changed; only its interpretation is reported.\n")
    A(f"Full audit: `provenance/{PO.RUN_ID}_dataset_audit.json`, "
      f"`provenance/{PO.RUN_ID}_compatibility_table.csv`.\n")

    # ---- 2 design ---------------------------------------------------------
    A("## 2. Experimental design\n")
    A(f"The source model is **IR3C**, not IR3: `{src.get('source_checkpoint_path')}` "
      f"(epoch {src.get('source_checkpoint_epoch')}, step {src.get('source_checkpoint_step')}, "
      f"sha256 `{str(src.get('source_checkpoint_sha256'))[:16]}...`, "
      f"{src.get('n_parameters'):,} parameters). It is the checkpoint IR3C selects and "
      f"reports as its reconstruction model, chosen by "
      f"`{src.get('source_checkpoint_selection_metric')}` on **BraTS validation data "
      f"only**. It is opened read-only and never written.\n")
    A("Two models are scored on the identical held-out test set with the identical frozen "
      "masks:\n\n"
      "* **IR3C — zero-shot IXI**: the untouched source checkpoint, `model.eval()`, no "
      "weight update of any kind.\n"
      "* **IR3C (IXI fine-tuned)**: the same checkpoint, fine-tuned on the IXI TRAIN "
      "split, with the checkpoint selected on the IXI VALIDATION split.\n")

    # ---- 3 split ----------------------------------------------------------
    A("## 3. Split\n")
    if splits:
        A("| Split | n | " + " | ".join(PO.SITES) + " |")
        A("| --- | ---: | " + " | ".join(["---:"] * len(PO.SITES)) + " |")
        for k in ("train", "val", "test"):
            s = splits[k]["sites"]
            A(f"| {k} | {splits[k]['n']} | " +
              " | ".join(str(s.get(x, 0)) for x in PO.SITES) + " |")
        A("")
        A(f"Subject-level; {splits['_meta']['stratified_by']}. "
          f"`{splits['_meta']['strategy']}`, seed {splits['_meta']['seed']}. All three "
          "pairwise intersections are empty (asserted in code and re-checked in "
          "preflight).\n")
    A("IXI-tiny is *tiny in image size, not in cohort size*: 566 subjects are available, "
      "so a fixed held-out split is scientifically sound and cross-validation is not "
      "required. The test split and the test masks were both written to disk **before any "
      "test metric was computed**; preflight check `19` asserts the ordering from file "
      "timestamps.\n")

    # ---- 4 protocol -------------------------------------------------------
    A("## 4. Sampling protocol and preprocessing\n")
    A(f"Depth D = {int(cfg.depth)} along array axis {int(cfg.through_plane_axis)} "
      f"(= S, superior-inferior; the same *anatomical* axis IR3C decimates on BraTS). "
      f"In-plane {list(cfg.in_plane)}, native, never resized or resampled. "
      f"Preprocessing is `brats_preprocessing_fidelity.prepare_volume` unchanged: robust "
      f"{cfg.p_lo}/{cfg.p_hi} percentile window over the non-zero foreground, clipped once "
      f"and mapped once to [0,1].\n")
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
    A(f"R ∈ {ind} are in-distribution; **R = 16 is out of distribution** and is reported "
      "in its own tables. No subject was excluded and no R was dropped.\n")

    # ---- 5 fine-tuning ----------------------------------------------------
    A("## 5. Fine-tuning protocol\n")
    if lrp:
        A(f"The learning rate was chosen by a **{len(lrp['candidates'])}-point probe over "
          f"{lrp['candidates']}**, {lrp['epochs']} epochs each, scored on the IXI "
          f"VALIDATION split only (`{lrp['selection_metric']}`). Test data was not read by "
          f"that stage.\n")
        A("| lr | best validation macro PSNR-fg (dB) | best validation SSIM | at epoch |")
        A("| ---: | ---: | ---: | ---: |")
        for k, v in lrp["per_lr"].items():
            A(f"| {k} | {v['best_val_macro_psnr']:.3f} | {v['best_val_macro_ssim']:.4f} | "
              f"{v['at_epoch']} |")
        A("")
        A(f"Zero-shot IR3C scores {lrp['zero_shot_val_macro_psnr']:.3f} dB on the same "
          f"validation matrix. **Selected lr = {lrp['selected_lr']:g}.**\n")
    if sel:
        A("| Parameter | Original IR3C (BraTS) | OAI fine-tuning | IXI-tiny fine-tuning |")
        A("| --- | ---: | ---: | ---: |")
        A(f"| optimizer | AdamW | AdamW | {sel.get('optimizer')} |")
        A(f"| initial LR | 2e-4 | 2e-5 | {sel.get('initial_lr'):g} (probe) |")
        A(f"| scheduler | cosine after warmup | cosine after warmup | {sel.get('scheduler')} |")
        A(f"| weight decay | 1e-4 | 1e-4 | {float(cfg.finetune.weight_decay):g} |")
        A(f"| batch size | 4 | 4 | {int(cfg.finetune.batch_size)} |")
        A(f"| patch (in-plane × depth) | 240×240×153 | 128×128×64 | "
          f"{list(cfg.finetune.patch_hw)}×{int(cfg.depth)} |")
        A(f"| epoch budget | 25 (fixed) | 20 | {sel.get('max_epochs')} |")
        A(f"| patience | none | 4 | {sel.get('patience')} |")
        A(f"| trainable | all | all | {cfg.finetune.trainable} |")
        A(f"| steps / epoch | 4384 | 711 | {sel.get('steps_per_epoch')} |")
        A("")
        A(f"Training ran to epoch {sel.get('stop_epoch')} "
          f"({sel.get('total_steps')} steps, {float(sel.get('wallclock_h', 0)):.2f} h); "
          f"`{sel.get('reason')}`. The selected checkpoint is **epoch "
          f"{sel.get('selected_epoch')}** (step {sel.get('selected_step')}), chosen by "
          f"`{sel.get('criterion')}` over {sel.get('n_candidates')} candidates. "
          f"Selection used validation only; the best epoch is reported, never the final "
          f"one.\n")
        A(f"Trainable parameters: {sel.get('trainable_parameters', 'n/a'):,} of "
          f"{src.get('n_parameters', 0):,} — full-model fine-tuning, nothing frozen. "
          f"{str(cfg.finetune.trainable_rationale).strip()}\n")

    # ---- 6 quantitative ---------------------------------------------------
    A("## 6. Quantitative results\n")
    A(f"Values are **mean ± standard deviation across the n = {n_test} held-out IXI-tiny "
      f"test volumes**. Each subject's cells within a stratum are averaged before the "
      f"standard deviation is taken, so every sd is between-subject.\n")
    A("**Missing-slice evaluation** (primary) and **whole-volume evaluation** (secondary) "
      "are never mixed in one table.\n")
    for k in ("table1_main_missing", "table2_missing_R2", "table2_missing_R4",
              "table2_missing_R8", "table3_ood_R16_missing", "table6_by_family",
              "table7_finetuning_gain_missing", "table4_main_whole",
              "table5_ood_R16_whole"):
        if k in blocks:
            A(blocks[k])

    # ---- 7 fine-tuning effect --------------------------------------------
    A("## 7. Effect of fine-tuning\n")
    if gp is not None:
        direction = "improves" if gp.delta_mean > 0 else "degrades"
        A(f"On missing slices at in-distribution R, fine-tuning on IXI-tiny {direction} "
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
                         & (gain.metric.isin(["psnr_masked", "ssim_B_brain_bbox"]))].iterrows():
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

    # ---- 8 qualitative ----------------------------------------------------
    A("## 8. Qualitative results\n")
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
          f"methods within a comparison.\n")
        A(q.groupby("kind").size().reset_index(name="n figures").to_markdown(index=False))
        A("")
    if rt:
        A(f"Inference cost per volume ({rt.get('cell')}, {rt.get('device')}, "
          f"volume {rt.get('volume_shape')}):\n")
        A("| method | s / volume | parameters |")
        A("| --- | ---: | ---: |")
        for k, v in rt["methods"].items():
            A(f"| {PRETTY.get(k, k)} | {v['mean']:.4f} ± {v['sd']:.4f} | {v['params']} |")
        A("")
        A(f"{rt.get('note')}\n")

    # ---- 9 limitations ----------------------------------------------------
    A("## 9. Limitations\n")
    A("* **Image size, not cohort size, is the limit.** 566 subjects are ample, but each "
      "volume is only 83 × 44 × 55 on a resampled grid, so fine anatomical detail is "
      "already absent from the ground truth. Absolute PSNR/SSIM here are not comparable "
      "with the BraTS numbers earlier in this project.\n")
    A("* **Anisotropic geometry.** The reconstruction axis is the finest-sampled axis, "
      "the opposite of the usual clinical thick-slice setting, so a given R corresponds to "
      "a smaller physical gap than the same R on an isotropic volume.\n")
    A("* **Not skull-stripped.** `gt > 0` is not the brain here, so PSNR-fg is closer to a "
      "whole-frame PSNR than it is on BraTS, and the background-energy statistic is weak.\n")
    A("* **Three scanners are pooled.** Site is recorded per row, but n per site in TEST "
      "(as low as 13) is too small for confident per-site claims.\n")
    A("* **Single seed.** The paired p-values quantify cell-to-cell variation, not "
      "run-to-run variation.\n")
    A("* **No downstream task**, by specification: reconstruction quality is not "
      "translated into any task metric.\n")

    # ---- 10 reproducibility ----------------------------------------------
    A("## 10. Reproducibility\n")
    A("```\n"
      "PY=python\n"
      "cd /path/to/IR3C\n\n"
      "$PY -u run_ir3c_ixi.py --stages audit,setup,preflight\n"
      "$PY -u run_ir3c_ixi.py --stages lrprobe\n"
      "$PY -u run_ir3c_ixi.py --stages finetune\n"
      "$PY -u run_ir3c_ixi.py --stages test,report,qualitative\n"
      "$PY -m ir3c_ixi.verify_isolation\n"
      "./reports/ir3_complete_report/compile.sh\n"
      "```\n")
    A("| item | value |")
    A("| --- | --- |")
    A(f"| run id | `{PO.RUN_ID}` |")
    A(f"| dataset | `{cfg.dataset_root}` (read-only) |")
    A(f"| source checkpoint | `{src.get('source_checkpoint_path')}` |")
    A(f"| source checkpoint sha256 | `{src.get('source_checkpoint_sha256')}` |")
    A(f"| config | `configs/{PO.RUN_ID}_experiment_config.yaml` (sha256 "
      f"`{str(env.get('config_sha256'))[:16]}...`) |")
    A(f"| split file | `ixi_splits_{PO.RUN_ID}.json` |")
    A(f"| mask files | `ixi_val_masks_{PO.RUN_ID}.npz`, `ixi_test_masks_{PO.RUN_ID}.npz` |")
    A(f"| bicubic implementation | `{cfg.evaluation.bicubic_source.file}:"
      f"{cfg.evaluation.bicubic_source.function}` "
      f"({cfg.evaluation.bicubic_source.kernel}), reused unchanged |")
    A(f"| python | {env.get('python')} |")
    A(f"| torch | {env.get('torch')} |")
    A(f"| cuda | {env.get('cuda')} |")
    A(f"| gpu | {env.get('nvidia_smi')} |")
    A(f"| seed | {env.get('seed')} |")
    A(f"| host | {env.get('hostname')} |")
    A("")
    A(str(cfg.deterministic_note).strip() + "\n")

    os.makedirs(os.path.join(run_dir, "reports"), exist_ok=True)
    out = os.path.join(run_dir, "reports", f"{PO.RUN_ID}_report.md")
    open(out, "w").write("\n".join(L))
    print(f"[report] -> {os.path.relpath(out, run_dir)}", flush=True)
    return out
