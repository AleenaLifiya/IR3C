#!/usr/bin/env python3
"""
run_ir3c_oaizib.py --- driver for IR3C_OAIZIB_09Sept
====================================================

    frozen IR3C checkpoint --+--> zero-shot on the OAIZIB official TEST split
                             |
                             +--> fine-tune on OAIZIB imagesTr
                                  -> selected on an OAIZIB VALIDATION subset of imagesTr
                                  -> evaluated on the SAME TEST split and masks

Evaluates the existing IR3C reconstruction model zero-shot on OAIZIB knee MRI, fine-tunes
that same checkpoint on OAIZIB, and compares both against the classical through-plane
interpolation baselines established in IR3C -- including the bicubic implementation
already present in IR3C (reused, never reimplemented).

Stages
------
  audit       the OAIZIB dataset audit and the IR3C compatibility table (§3, §6)
  setup       freeze the subject-level split, the val/test masks, the environment (§18)
  prepprobe   choose the in-plane preprocessing pipeline on VALIDATION only (§12)
  preflight   the mandatory sanity checks + the §33 metric audit (ir3c_oaizib.sanity)
  lrprobe     choose the fine-tuning learning rate on VALIDATION only (§24, §25)
  finetune    fine-tune from the IR3C checkpoint on the OAIZIB TRAIN split (§23)
  test        score every method on the held-out official OAIZIB TEST split (§22, §31)
  report      per-volume CSV -> aggregate tables -> training curves -> report (§37, §38)
  qualitative all-slice montages, through-plane reformats, error maps (§39-§42)

Everything is written under runs/IR3C_OAIZIB_09Sept/. No existing IR3, IR3C,
IR3C_OAI_08Sept or IR3C_IXItiny_08Sept artefact is read for anything except provenance,
and none is ever written. No downstream task is performed and no OAIZIB segmentation
label is opened.

    python run_ir3c_oaizib.py --stages audit,setup,prepprobe
    python run_ir3c_oaizib.py --stages preflight,lrprobe,finetune
    python run_ir3c_oaizib.py --stages test,report,qualitative
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT = os.path.dirname(os.path.abspath(__file__))
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

from ir3c_oaizib import protocol_oaizib as PI      # noqa: E402
from ir3c_oaizib import trainer_oaizib as T        # noqa: E402

CFG_PATH = os.path.join(PROJECT, "configs", "IR3C_OAIZIB_09Sept_experiment_config.yaml")

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=CFG_PATH)
ap.add_argument("--run-dir", default=os.path.join(PROJECT, "runs", PI.RUN_ID))
ap.add_argument("--stages", default="audit")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--limit-test-subjects", type=int, default=0,
                help="smoke only: score the first N test subjects instead of all. Never "
                     "used for reported results.")
ap.add_argument("--limit-train-subjects", type=int, default=0,
                help="smoke only: fine-tune on the first N train subjects.")
ARGS = ap.parse_args()

CFG = OmegaConf.load(ARGS.config)
RD = ARGS.run_dir
DEV = ARGS.device
D = int(CFG.depth)
STAGES = [s.strip() for s in ARGS.stages.split(",") if s.strip()]
for sub in ("config", "checkpoints", "logs", "predictions", "metrics", "figures",
            "tables", "reports", "provenance", "lr_probe"):
    os.makedirs(os.path.join(RD, sub), exist_ok=True)
for sub in ("zero_shot", "fine_tuned", "baselines"):
    os.makedirs(os.path.join(RD, "predictions", sub), exist_ok=True)

# Activate the frozen preprocessing pipeline for every stage after `prepprobe`. Until the
# probe has run this is the conservative default (A_native, no resampling of any kind).
PIPE = PI.load_selected_pipeline(RD)

print(f"[{PI.RUN_ID}] run dir = {RD}\n[{PI.RUN_ID}] stages = {STAGES}\n"
      f"[{PI.RUN_ID}] device = {DEV}\n"
      f"[{PI.RUN_ID}] preprocessing pipeline = {PIPE} "
      f"{PI.in_plane()} x {D}", flush=True)


def _p(*a):
    return os.path.join(RD, *a)


def _patch_hw():
    """The FULL in-plane extent of the active pipeline. Never a crop: `norm=instance`
    makes the spatial extent part of the function the network computes, so training and
    inference must use the same one (configs/ir3_standalone.yaml, full_extent_training)."""
    return list(PI.in_plane())


# =========================================================================== #
#  audit  (§3, §6 -- must run before anything else)
# =========================================================================== #
def stage_audit():
    from ir3c_oaizib import audit_dataset as AD
    a, ct = AD.main()
    json.dump(dict(n_subjects=a["n_subjects"], shape=list(a["shapes"])[0],
                   spacing_mm=list(a["spacings"])[0], axcodes=list(a["axcodes"])[0],
                   obliquity_deg=a["obliquity_deg"],
                   knee_sides=a["knee_side_counts"],
                   official_split=dict(train=a["layout"]["imagesTr"],
                                       test=a["layout"]["imagesTs"]),
                   n_incompatible=int((ct["Compatible"].str.startswith("No")).sum())),
              open(_p("provenance", f"{PI.RUN_ID}_audit_summary.json"), "w"), indent=2)


# =========================================================================== #
#  setup
# =========================================================================== #
def stage_setup():
    PI.seed_everything(int(CFG.seed))

    n_train = CFG.split.n_train
    split_path, sp = PI.freeze_splits(RD, int(CFG.split.n_val),
                                      None if n_train is None else int(n_train),
                                      int(CFG.split.seed))
    print(f"[setup] split -> {os.path.basename(split_path)}: "
          f"train {len(sp['train'])} / val {len(sp['val'])} / test {len(sp['test'])} "
          f"(TEST = the official imagesTs, preserved intact)", flush=True)

    val_npz, val_rows = PI.freeze_masks(RD, "val", list(CFG.val_strides))
    test_npz, test_rows = PI.freeze_masks(RD, "test", list(CFG.test_strides))
    print(f"[setup] masks -> {os.path.basename(val_npz)} ({len(val_rows)} masks), "
          f"{os.path.basename(test_npz)} ({len(test_rows)} masks)", flush=True)

    env = PI.environment_manifest()
    env.update(run_id=PI.RUN_ID,
               command=" ".join([sys.executable] + sys.argv),
               config=os.path.relpath(ARGS.config, PROJECT),
               config_sha256=PI.sha_file(ARGS.config),
               seed=int(CFG.seed),
               dataset_root=str(CFG.dataset_root),
               source_experiment="IR3C",
               ir3c_run=str(CFG.ir3c_run),
               ir3_run=str(CFG.ir3_run),
               oai_run=str(CFG.oai_run),
               ixi_run=str(CFG.ixi_run),
               hostname=platform.node(),
               cpu_count=os.cpu_count(),
               total_ram_gb=round(os.sysconf("SC_PAGE_SIZE") *
                                  os.sysconf("SC_PHYS_PAGES") / 1e9, 1))
    try:
        env["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        env["nvidia_smi"] = "UNAVAILABLE"
    json.dump(env, open(_p("provenance", f"{PI.RUN_ID}_environment.json"), "w"), indent=2)

    OmegaConf.save(CFG, _p("config", f"{PI.RUN_ID}_experiment_config.yaml"))

    model, sel, ck = PI.load_ir3c_source_model("cpu")
    src = dict(
        lineage="IR3C -> (zero-shot | OAIZIB fine-tuning) -> IR3C_OAIZIB_09Sept",
        source_run="IR3C (runs/brats_ir3c_20260902)",
        source_checkpoint_path=os.path.relpath(sel["selected_abs_path"], PROJECT),
        source_checkpoint_sha256=sel["selected_sha256"],
        source_checkpoint_epoch=int(sel["selected_epoch"]),
        source_checkpoint_step=int(sel["selected_step"]),
        source_checkpoint_selection_metric=sel["criterion"],
        source_val_macro_psnr=float(sel["selected_macro_psnr"]),
        source_val_macro_ssim=float(sel["selected_macro_ssim"]),
        source_commit=env.get("repo_main_commit"),
        architecture=ck["arch"],
        residual_scale=float(ck["residual_scale"]),
        n_parameters=int(sum(p.numel() for p in model.parameters())),
        read_only=True,
        identity_check=dict(
            experiment_id_in_checkpoint=ck.get("cfg", {}).get("experiment_id"),
            full_extent_training=ck.get("cfg", {}).get("full_extent_training"),
            train_strides=list(ck.get("cfg", {}).get("strides", [])),
            n_train_subjects=ck.get("cfg", {}).get("n_train_subjects"),
            patch_hw=list(ck.get("cfg", {}).get("patch_hw", []))),
        note=("Source checkpoint = IR3C, NOT IR3. This is the checkpoint the IR3C "
              "experiment selects and reports as its reconstruction model ('IR3_full' in "
              "runs/brats_ir3c_20260902/selected_IR3_full.json), loaded through the same "
              "function IR3C, IR3C_OAI_08Sept and IR3C_IXItiny_08Sept use. It is NOT an "
              "earlier IR3/IR2/IR1 checkpoint: the IR2 run trained at 128x128 in-plane on "
              "strides [2,4,8,16] with 400 subjects, whereas this checkpoint records "
              "full_extent_training=True, patch_hw=[240,240], strides=[2,4,8], "
              "n_train_subjects=1251. It is opened read-only and never written. It was "
              "selected on BraTS validation data alone; no OAIZIB data influenced it."))
    json.dump(src, open(_p("provenance", f"{PI.RUN_ID}_source_checkpoint.json"), "w"),
              indent=2, default=str)
    print(f"[setup] source checkpoint: {src['source_checkpoint_path']} "
          f"(epoch {src['source_checkpoint_epoch']}, step {src['source_checkpoint_step']}, "
          f"sha256 {src['source_checkpoint_sha256'][:16]}...)", flush=True)

    json.dump(dict(experiment_id=PI.RUN_ID, source_experiment="IR3C",
                   date=str(CFG.date_started), display_name=str(CFG.display_name),
                   splits={k: len(v) for k, v in sp.items()},
                   official_test_preserved=True,
                   n_val_masks=len(val_rows), n_test_masks=len(test_rows),
                   methods=list(CFG.evaluation.methods),
                   downstream_task="none",
                   segmentation_labels_read=False,
                   seed=int(CFG.seed)),
              open(_p(f"{PI.RUN_ID}_run_manifest.json"), "w"), indent=2)
    del model
    gc.collect()


# =========================================================================== #
#  preprocessing probe (§12) -- VALIDATION only, TEST never touched
# =========================================================================== #
def stage_prepprobe():
    from ir3c_oaizib import prep_probe as PP
    PI.seed_everything(int(CFG.seed))
    out, _, _ = PP.run(RD, CFG, DEV, D)
    PI.set_pipeline(out["selected_pipeline"])
    globals()["PIPE"] = out["selected_pipeline"]


# =========================================================================== #
#  preflight
# =========================================================================== #
def stage_preflight():
    from ir3c_oaizib import sanity
    n_fail = sanity.main()
    if n_fail:
        raise SystemExit(f"[preflight] {n_fail} check(s) FAILED; not proceeding")


# =========================================================================== #
#  shared fine-tuning setup
# =========================================================================== #
def _ft_block():
    ft = OmegaConf.to_container(CFG.finetune, resolve=True)
    ft["patch_hw"] = _patch_hw()
    ft["_strides"] = list(CFG.train_strides)
    ft["_stride_weights"] = list(CFG.train_stride_weights)
    ft["_uniform_prob"] = float(CFG.train_uniform_prob)
    ft["_pipeline"] = PI.active_pipeline()
    return ft


def _prepare_train_val():
    sp = PI.load_splits(RD)
    train_files = sp["train"]
    if ARGS.limit_train_subjects:
        train_files = train_files[: int(ARGS.limit_train_subjects)]
        print(f"[ft] SMOKE: first {len(train_files)} train subjects only", flush=True)
    t0 = time.time()
    print(f"[ft] preparing {len(sp['val'])} val volumes ...", flush=True)
    val_preps = PI.prepare(sp["val"], D)
    print(f"[ft] preparing {len(train_files)} train volumes ...", flush=True)
    train_preps = PI.prepare(train_files, D)
    gb = sum(p["vol01"].nbytes for p in train_preps + val_preps) / 1e9
    print(f"[ft] preprocessing done in {time.time() - t0:.0f}s ({gb:.1f} GB resident)",
          flush=True)
    masks = PI.load_frozen_masks(RD, "val")
    val_matrix = [(int(R), fam, masks[f"R{R}_{fam}"])
                  for R in list(CFG.val_strides) for fam in list(CFG.families)]
    print(f"[ft] validation matrix: {len(val_preps)} subjects x {len(val_matrix)} cells "
          f"= {len(val_preps) * len(val_matrix)} cells", flush=True)
    return train_preps, val_preps, val_matrix


# =========================================================================== #
#  learning-rate probe (§24, §25) -- VALIDATION only, TEST never touched
# =========================================================================== #
def stage_lrprobe():
    if not bool(CFG.lr_probe.enabled):
        print("[lrprobe] disabled in config", flush=True)
        return
    train_preps, val_preps, val_matrix = _prepare_train_val()
    n_probe_val = CFG.lr_probe.get("n_val_subjects", None)
    if n_probe_val:
        val_preps = val_preps[: int(n_probe_val)]
        print(f"[lrprobe] ranking on the first {len(val_preps)} validation volumes "
              f"({len(val_preps) * len(val_matrix)} cells); the final fine-tuning run uses "
              f"the FULL validation matrix for checkpoint selection", flush=True)
    rows = []
    for lr in [float(x) for x in CFG.lr_probe.candidates]:
        PI.seed_everything(int(CFG.seed))
        tag = f"lr{lr:.0e}".replace("-", "m").replace("+", "p")
        sub = _p("lr_probe", tag)
        for s in ("checkpoints", "logs", "provenance"):
            os.makedirs(os.path.join(sub, s), exist_ok=True)
        ft = _ft_block()
        ft["lr"] = lr
        ft["max_epochs"] = int(CFG.lr_probe.epochs)
        ft["patience"] = int(CFG.lr_probe.epochs)      # never early-stop inside the probe
        model, sel, _ = PI.load_ir3c_source_model(DEV)
        model.train()
        print(f"\n[lrprobe] === lr = {lr:g} for {ft['max_epochs']} epochs ===", flush=True)
        hist, per_ckpt, _, plan, _ = T.finetune(model, train_preps, val_preps, val_matrix,
                                                ft, sub, DEV, sel, D=D, seed=int(CFG.seed))
        pc = pd.DataFrame(per_ckpt)
        pc.insert(0, "lr", lr)
        rows.append(pc)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    allp = pd.concat(rows, ignore_index=True)
    allp.to_csv(_p(str(CFG.lr_probe.file)), index=False)

    trained = allp[allp.step > 0]
    best_per_lr = (trained.sort_values("macro_psnr", ascending=False)
                   .groupby("lr", as_index=False).first()
                   .sort_values("macro_psnr", ascending=False))
    best_lr = float(best_per_lr.iloc[0].lr)
    zero_shot = float(allp[allp.step == 0].macro_psnr.iloc[0])
    out = dict(candidates=[float(x) for x in CFG.lr_probe.candidates],
               epochs=int(CFG.lr_probe.epochs),
               selected_lr=best_lr,
               selection_metric="max macro foreground PSNR on the OAIZIB VALIDATION "
                                "matrix (missing slices), over the probe budget",
               zero_shot_val_macro_psnr=zero_shot,
               preprocessing_pipeline=PI.active_pipeline(),
               per_lr={f"{r.lr:g}": dict(best_val_macro_psnr=float(r.macro_psnr),
                                         best_val_macro_ssim=float(r.macro_ssim),
                                         at_epoch=int(r.epoch))
                       for _, r in best_per_lr.iterrows()},
               note=("TEST data was not read by this stage. The probe writes only into "
                     "runs/IR3C_OAIZIB_09Sept/lr_probe/."))
    json.dump(out, open(_p(f"{PI.RUN_ID}_lr_probe_selection.json"), "w"), indent=2)
    print(f"[lrprobe] selected lr = {best_lr:g}\n{json.dumps(out, indent=2)}", flush=True)


def _selected_lr():
    p = _p(f"{PI.RUN_ID}_lr_probe_selection.json")
    if CFG.finetune.lr is not None:
        return float(CFG.finetune.lr)
    if not os.path.exists(p):
        raise SystemExit("[ft] no learning rate: run --stages lrprobe first, or set "
                         "finetune.lr in the config")
    return float(json.load(open(p))["selected_lr"])


# =========================================================================== #
#  fine-tuning
# =========================================================================== #
def stage_finetune():
    PI.seed_everything(int(CFG.seed))
    ft = _ft_block()
    ft["lr"] = _selected_lr()
    print(f"[ft] learning rate = {ft['lr']:g} (from the validation-only probe)", flush=True)
    train_preps, val_preps, val_matrix = _prepare_train_val()

    model, sel, _ = PI.load_ir3c_source_model(DEV)
    model.train()

    hist, per_ckpt, metas, plan, stop = T.finetune(
        model, train_preps, val_preps, val_matrix, ft, RD, DEV, sel, D=D,
        seed=int(CFG.seed))

    pd.DataFrame(hist).to_csv(_p(f"{PI.RUN_ID}_training_log.csv"), index=False)
    pd.DataFrame(metas).groupby(["mask_family", "R"]).size().reset_index(name="n") \
        .to_csv(_p("logs", f"{PI.RUN_ID}_training_mask_distribution.csv"), index=False)

    df_sel, sel_out = PI.select_checkpoint(per_ckpt,
                                           slack=float(ft["selection"]["guardrail_slack"]))
    df_sel.to_csv(_p(f"{PI.RUN_ID}_checkpoint_selection.csv"), index=False)
    sel_out.update(stop)
    sel_out["source_checkpoint"] = sel["selected_abs_path"]
    sel_out["source_epoch"] = int(sel["selected_epoch"])
    sel_out["max_epochs"] = int(ft["max_epochs"])
    sel_out["patience"] = int(ft["patience"])
    sel_out["optimizer"] = ft["optim"]
    sel_out["initial_lr"] = float(ft["lr"])
    sel_out["final_lr"] = float(hist[-1]["lr"]) if hist else float(ft["lr"])
    sel_out["scheduler"] = ft["schedule"]
    sel_out["batch_size"] = int(ft["batch_size"])
    sel_out["patch_hw"] = list(ft["patch_hw"])
    sel_out["augmentation"] = ft["augmentation"]
    sel_out["preprocessing_pipeline"] = PI.active_pipeline()
    sel_out["validation_metric"] = "macro foreground PSNR on missing slices"
    sel_out["steps_per_epoch"] = int(plan["steps_per_epoch"])
    sel_out["trainable_parameters"] = int(sum(p.numel() for p in model.parameters()
                                              if p.requires_grad))
    json.dump(sel_out, open(_p(f"{PI.RUN_ID}_selected_checkpoint.json"), "w"), indent=2,
              default=str)
    print(f"[ft] selected: {json.dumps(sel_out, indent=2, default=str)}", flush=True)

    shutil.copy2(_p(sel_out["selected_path"]), _p(f"{PI.RUN_ID}_best_checkpoint.pt"))
    del model, train_preps, val_preps
    gc.collect()
    torch.cuda.empty_cache()


# =========================================================================== #
#  test
# =========================================================================== #
def _load_finetuned():
    sel = json.load(open(_p(f"{PI.RUN_ID}_selected_checkpoint.json")))
    import image_residual as IR
    ck = torch.load(_p(f"{PI.RUN_ID}_best_checkpoint.pt"), map_location="cpu",
                    weights_only=False)
    m = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, sel


_W = dict(cells=None, D=None)


def _worker_init(cells, depth, pipeline):
    _W["cells"] = cells
    _W["D"] = depth
    PI.set_pipeline(pipeline)


def _baseline_subject(path):
    """One test subject, all four classical baselines, both regions. CPU only.

    Runs in a worker process. Parallelism affects wall-clock only: every method still
    receives the identical preprocessed target and the identical frozen mask, and every
    metric is the same `ir1_audit_common.volume_metrics` call.
    """
    prep = PI.prepare_one(path, _W["D"])
    gt = prep["vol01"]
    rows = []
    for (R, fam, ret) in _W["cells"]:
        for meth in PI.BASELINES:
            x = PI.interpolate_baseline(gt, ret, meth, _W["D"])
            base = dict(subject=prep["subject"], knee_side=prep["knee_side"],
                        method=meth, nominal_R=int(R), mask_family=fam,
                        K_retained=len(ret), depth=_W["D"],
                        slice_gap_mm=round(int(R) * PI.THROUGH_PLANE_SPACING_MM, 3))
            for region in ("missing", "whole"):
                rows.append({**base,
                             **PI.evaluate_volume(x, gt, ret, _W["D"], region=region)})
    return rows


# Metric evaluation for the two GPU methods is THREADED, not pooled across processes.
# A process pool would have to pickle a 94 MB prediction plus the 94 MB target for every
# job -- ~10 GB of inter-process copying per subject per model -- which is both slower
# than running serially and a memory hazard. `evaluate_volume` is a pure function whose
# work happens in NumPy/scikit-image, which release the GIL (measured 4.1x speedup on 8
# threads), so threads give the parallelism with zero copying. Identical calls, identical
# results; only elapsed time differs.
N_METRIC_THREADS = 8


def stage_test():
    import multiprocessing as mp
    PI.seed_everything(int(CFG.seed))
    sp = PI.load_splits(RD)
    test_files = sp["test"]
    if ARGS.limit_test_subjects:
        test_files = test_files[: int(ARGS.limit_test_subjects)]
        print(f"[test] SMOKE: first {len(test_files)} test subjects only — these results "
              "are for pipeline validation and are never reported", flush=True)
    masks = PI.load_frozen_masks(RD, "test")
    cells = [(int(R), fam, masks[f"R{R}_{fam}"])
             for R in list(CFG.test_strides) for fam in list(CFG.families)]
    methods = list(CFG.evaluation.methods)
    nw = int(CFG.evaluation.n_workers)
    print(f"[test] {len(test_files)} subjects x {len(cells)} cells x {len(methods)} "
          f"methods; pipeline {PI.active_pipeline()} {PI.in_plane()} x {D}; "
          f"{nw} CPU workers", flush=True)

    rows = {m: [] for m in methods}

    # ---- phase 1: the four classical baselines, CPU pool over subjects ----
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(nw, initializer=_worker_init,
                  initargs=(cells, D, PI.active_pipeline())) as pool:
        for i, res in enumerate(pool.imap(_baseline_subject, test_files, chunksize=1)):
            for r in res:
                rows[r["method"]].append(r)
            if (i + 1) % 10 == 0 or i == 0:
                el = time.time() - t0
                print(f"[test] baselines {i + 1}/{len(test_files)} subjects  {el:.0f}s  "
                      f"ETA {el / (i + 1) * (len(test_files) - i - 1) / 60:.1f} min",
                      flush=True)
    print(f"[test] baselines done in {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---- phase 2: the two IR3C models, GPU recon + pooled metrics ---------
    zs_model, zs_sel, _ = PI.load_ir3c_source_model(DEV)
    ft_model, ft_sel = _load_finetuned()
    gpu = {"IR3C_zeroshot": zs_model, "IR3C_OAIZIB": ft_model}
    gpu = {k: v for k, v in gpu.items() if k in methods}
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(N_METRIC_THREADS) as ex:
        for i, f in enumerate(test_files):
            prep = PI.prepare_one(f, D)
            gt = prep["vol01"]
            for meth, model in gpu.items():
                # GPU reconstructions: serial, in frozen-mask order.
                preds = [PI.reconstruct(model, gt, ret, D, DEV) for (_, _, ret) in cells]
                jobs = [(j, region) for j in range(len(cells))
                        for region in ("missing", "whole")]
                out = list(ex.map(
                    lambda a: PI.evaluate_volume(preds[a[0]], gt, cells[a[0]][2], D,
                                                 region=a[1]), jobs))
                for j, (R, fam, ret) in enumerate(cells):
                    base = dict(subject=prep["subject"], knee_side=prep["knee_side"],
                                method=meth, nominal_R=int(R), mask_family=fam,
                                K_retained=len(ret), depth=D,
                                slice_gap_mm=round(int(R) * PI.THROUGH_PLANE_SPACING_MM, 3))
                    rows[meth].append({**base, **out[2 * j]})
                    rows[meth].append({**base, **out[2 * j + 1]})
                del preds
            if (i + 1) % 10 == 0 or i == 0:
                el = time.time() - t0
                print(f"[test] models {i + 1}/{len(test_files)} subjects  {el:.0f}s  "
                      f"ETA {el / (i + 1) * (len(test_files) - i - 1) / 60:.1f} min",
                      flush=True)
    print(f"[test] models done in {(time.time() - t0) / 60:.1f} min", flush=True)

    for meth in methods:
        df = pd.DataFrame(rows[meth])
        df["preprocessing_pipeline"] = PI.active_pipeline()
        if meth == "IR3C_OAIZIB":
            df["selected_step"] = int(ft_sel["selected_step"])
        if meth == "IR3C_zeroshot":
            df["selected_step"] = int(zs_sel["selected_step"])
        df.to_csv(_p("metrics", f"results_{meth}.csv"), index=False)
        print(f"[test] wrote metrics/results_{meth}.csv ({len(df)} rows)", flush=True)
    del zs_model, ft_model
    gc.collect()
    torch.cuda.empty_cache()


# =========================================================================== #
#  report / qualitative
# =========================================================================== #
def stage_report():
    from ir3c_oaizib import reporting_oaizib as RP
    RP.build_all(RD, CFG)


def stage_qualitative():
    from ir3c_oaizib import qualitative_oaizib as Q
    Q.make_all(RD, CFG, D, DEV)


# =========================================================================== #
STAGE_FN = dict(audit=stage_audit, setup=stage_setup, prepprobe=stage_prepprobe,
                preflight=stage_preflight, lrprobe=stage_lrprobe,
                finetune=stage_finetune, test=stage_test, report=stage_report,
                qualitative=stage_qualitative)

if __name__ == "__main__":
    for s in STAGES:
        if s not in STAGE_FN:
            raise SystemExit(f"unknown stage {s!r}; choose from {sorted(STAGE_FN)}")
    for s in STAGES:
        print(f"\n{'=' * 70}\n[{PI.RUN_ID}] stage: {s}\n{'=' * 70}", flush=True)
        t = time.time()
        STAGE_FN[s]()
        print(f"[{PI.RUN_ID}] stage {s} done in {time.time() - t:.0f}s", flush=True)
    print(f"[{PI.RUN_ID}] all requested stages complete.", flush=True)
