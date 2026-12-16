"""
ir3c_oaizib/trainer_oaizib.py
=============================
OAIZIB fine-tuning loop for `IR3C_OAIZIB_09Sept`.

This is a NEW module. It is a copy of `ir3c_ixi/trainer_ixi.py` whose ONLY substantive
change is the protocol import (`protocol_ixi` -> `protocol_oaizib`) and the run identifier
carried in the file names; the optimisation loop, the schedule, the early-stopping rule and
the checkpoint bookkeeping are byte-for-byte the ones the OAI and IXI cross-domain runs
used, so the three transfer experiments are directly comparable. `ir3c_oai/trainer_oai.py` itself is NOT
modified, and neither is `ir2_trainer.py` (which backs the frozen IR3 run and must stay
reproducible). Relative to `ir2_trainer.train_ir2` it differs in exactly three ways, all
required by the IR3C_OAIZIB_09Sept specification:

  1. it starts from a pretrained IR3C checkpoint instead of a zero-init model;
  2. it applies early stopping with patience (IR3C's shared `protocol.EarlyStopper`),
     which IR3's fixed 25-epoch budget did not have;
  3. it writes `IR3C_OAIZIB_09Sept`-stamped artefacts.

Everything that determines the *function being optimised* is imported from
`ir2_components` unchanged: the six input channels, the log-scaled positional profiles,
the full-depth patch builder, the padded forward, the bounded-tanh-residual composition,
the hard anchor and the IR3 loss with all of its weights.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import torch
from concurrent.futures import ThreadPoolExecutor

import image_residual as IR
import ir2_components as C2

from . import protocol_oaizib as PO


# --------------------------------------------------------------------------- #
#  validation over the frozen OAIZIB validation matrix
# --------------------------------------------------------------------------- #
N_METRIC_THREADS = 8


@torch.no_grad()
def validate(model, val_preps, val_matrix, D, device, linear_cache=None):
    """Macro foreground-masked PSNR / SSIM / bbox-SSIM over the frozen validation matrix, plus
    the linear-interpolation reference used by the IR3C checkpoint guardrail.

    Structurally identical to `ir2_trainer.validate`; the only substantive change is that
    metrics come through `protocol_oaizib.evaluate_volume` (same
    `ir1_audit_common.volume_metrics` call, same arguments, same SSIM variants).

    ONE further change, WALL-CLOCK ONLY (a documented deviation from the OAI and IXI
    trainers): the per-cell metric evaluation and the linear baseline are dispatched to a
    `ThreadPoolExecutor` instead of running in the calling thread. An OAIZIB volume is
    384 x 384 x 160, so one `evaluate_volume` call costs ~1.6 s and a 630-cell validation
    matrix would spend ~17 minutes per epoch in NumPy/scikit-image alone; measured speedup
    from threading is 4.1x, because those libraries release the GIL. Nothing about the
    computation changes:

      * the GPU reconstructions still run one at a time, in matrix order, in this thread;
      * `evaluate_volume` is a pure function of (prediction, gt, ret, D, region) with no
        shared state, so thread order cannot affect a value;
      * results are reassembled by index into matrix order before the frame is built, so
        `df` is row-for-row what the serial loop produced;
      * `linear_cache` is still written from this thread only, after the futures resolve.

    The numbers are therefore identical to the serial implementation; only the elapsed
    time differs.
    """
    model.eval()
    rows = []
    for prep in val_preps:
        gt = prep["vol01"]
        s = prep["subject"]
        # GPU reconstructions: serial, in matrix order.
        preds = [PO.reconstruct(model, gt, ret, D, device) for (_, _, ret) in val_matrix]
        # Metrics + any uncached linear baseline: threaded, results kept index-aligned.
        need_lin = [j for j, (R, fam, _) in enumerate(val_matrix)
                    if linear_cache is not None and (s, R, fam) not in linear_cache]

        def _model_metric(j):
            return PO.evaluate_volume(preds[j], gt, val_matrix[j][2], D, region="missing")

        def _linear_metric(j):
            ret = val_matrix[j][2]
            x_lin = PO.interpolate_baseline(gt, ret, "linear", D)
            return PO.evaluate_volume(x_lin, gt, ret, D, region="missing")

        with ThreadPoolExecutor(N_METRIC_THREADS) as ex:
            ms = list(ex.map(_model_metric, range(len(val_matrix))))
            lms = dict(zip(need_lin, ex.map(_linear_metric, need_lin)))
        del preds

        for j, (R, fam, ret) in enumerate(val_matrix):
            m = ms[j]
            key = (s, R, fam)
            if j in lms:
                lm = lms[j]
                linear_cache[key] = (lm["psnr_masked"], lm["ssim"],
                                     lm.get("ssim_B_brain_bbox", np.nan), lm["bg_haze"])
            lp, ls, lsb, lhz = (linear_cache or {}).get(key, (np.nan,) * 4)
            rows.append(dict(subject=s, R=int(R), mask_family=fam,
                             psnr_masked=m["psnr_masked"], ssim=m["ssim"],
                             ssim_bbox=m.get("ssim_B_brain_bbox", np.nan),
                             bg_haze=m["bg_haze"], bg_haze_linear=lhz,
                             linear_psnr=lp, linear_ssim=ls, linear_ssim_bbox=lsb))
    df = pd.DataFrame(rows)
    ok = df[np.isfinite(df.psnr_masked)]
    return (float(ok.psnr_masked.mean()), float(ok.ssim.mean()),
            float(np.nanmean(ok.ssim_bbox)), float(ok.linear_psnr.mean()),
            float(ok.linear_ssim.mean()), float(np.nanmean(ok.bg_haze)), df)


def plan_schedule(n_train, spv, batch_size, epochs, warmup_frac):
    samples_per_epoch = int(n_train) * int(spv)
    steps_per_epoch = samples_per_epoch // int(batch_size)
    if steps_per_epoch < 1:
        raise ValueError(f"batch_size {batch_size} exceeds one epoch")
    total = steps_per_epoch * int(epochs)
    return dict(n_train=int(n_train), samples_per_volume=int(spv),
                batch_size=int(batch_size), max_epochs=int(epochs),
                samples_per_epoch=samples_per_epoch, steps_per_epoch=steps_per_epoch,
                max_total_steps=total, warmup_steps=int(round(float(warmup_frac) * total)))


def epoch_order(n_train, spv, rng):
    o = np.repeat(np.arange(int(n_train)), int(spv))
    rng.shuffle(o)
    return o


# --------------------------------------------------------------------------- #
#  fine-tuning
# --------------------------------------------------------------------------- #
def finetune(model, train_preps, val_preps, val_matrix, ft, run_dir, device,
             source_sel, D=PO.DEPTH, seed=42, log_every=100):
    """Fine-tune the IR3C model on the OAIZIB TRAIN split.

    `ft` is the `finetune:` block of IR3C_OAIZIB_09Sept_experiment_config.yaml.
    Returns (history, per_checkpoint, mask_meta, plan, stop_info).
    """
    ckdir = os.path.join(run_dir, "checkpoints")
    logdir = os.path.join(run_dir, "logs")
    os.makedirs(ckdir, exist_ok=True)
    os.makedirs(logdir, exist_ok=True)

    spv = int(ft["samples_per_volume"])
    bs = int(ft["batch_size"])
    max_epochs = int(ft["max_epochs"])
    vevery = int(ft["val_every_epochs"])
    lam = float(ft["lambda_structure"])
    w_bg = float(ft["w_background"])
    base_lr = float(ft["lr"])
    hp, wp = int(ft["patch_hw"][0]), int(ft["patch_hw"][1])
    ip = PO.in_plane()
    if (hp, wp) != ip:
        raise ValueError(f"patch_hw {(hp, wp)} is not the full in-plane extent {ip} of "
                         f"pipeline {PO.active_pipeline()!r}. Training at a smaller extent "
                         f"than inference is the exact defect IR3 exists to fix "
                         f"(norm='instance' makes the extent part of the function).")
    strides = list(ft["_strides"])
    sweights = list(ft["_stride_weights"])
    uniform_prob = float(ft["_uniform_prob"])
    cache_cap = int(ft.get("prof_cache_entries", 64))
    slack = float(ft["selection"]["guardrail_slack"])

    plan = plan_schedule(len(train_preps), spv, bs, max_epochs, float(ft["warmup_frac"]))
    total_steps = plan["max_total_steps"]
    spe = plan["steps_per_epoch"]
    warm = plan["warmup_steps"]
    plan["source_checkpoint"] = source_sel["selected_abs_path"]
    plan["source_epoch"] = source_sel["selected_epoch"]
    plan["source_step"] = source_sel["selected_step"]
    json.dump(plan, open(os.path.join(run_dir, "provenance",
                                      f"schedule_plan_{PO.RUN_ID}.json"), "w"), indent=2)
    print(f"[ft] max {max_epochs} epochs x {spe} steps = {total_steps} steps; batch {bs}; "
          f"full-depth patches {D}x{hp}x{wp}; warmup {warm}; lr {base_lr}", flush=True)

    rng = np.random.RandomState(int(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr,
                            weight_decay=float(ft["weight_decay"]))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(ft["amp"]))
    stopper = PO.EarlyStopper(patience=int(ft["patience"]))
    cache, metas = {}, []

    def draw(sidx):
        prep = train_preps[int(sidx)]
        vol = prep["vol01"]
        H, W, _ = vol.shape
        ret, meta = C2.sample_mask_weighted(D, rng, strides, sweights, uniform_prob)
        key = (int(sidx), tuple(ret))
        if key not in cache:
            cache[key] = (IR.inputs.linear_interp_volume(vol, ret, D),
                          C2.profiles_log(ret, D))
            if len(cache) > cache_cap:
                cache.pop(next(iter(cache)))
        x_lin, pr = cache[key]
        y0 = int(rng.randint(0, max(1, H - hp + 1)))
        x0 = int(rng.randint(0, max(1, W - wp + 1)))
        metas.append(meta)
        return C2.build_patch_ir2(vol, x_lin, pr, D, y0, x0, hp, wp)

    def get_batch(sidxs):
        acc = [[] for _ in range(5)]
        for si in sidxs:
            for i, a in enumerate(draw(si)):
                acc[i].append(a)
        return tuple(torch.from_numpy(np.stack(a)).to(device) for a in acc)

    def save_ckpt(path, step, epoch, p, s, sb, haze):
        torch.save(dict(state_dict=model.state_dict(), optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(), step=step, epoch=epoch,
                        macro_psnr=p, macro_ssim=s, macro_ssim_bbox=sb, bg_haze=haze,
                        residual_scale=float(model.residual_scale.item()),
                        arch=model.arch, experiment_id=PO.RUN_ID,
                        source_experiment="IR3C",
                        source_checkpoint=source_sel["selected_abs_path"],
                        source_epoch=source_sel["selected_epoch"],
                        cfg=dict(ft), schedule=plan), path)

    hist, per_ckpt, lincache = [], [], {}
    n_bad = 0

    # ---- epoch 0 == the IR3C source model, zero-shot on OAIZIB validation -----
    t0 = time.time()
    p0, s0, sb0, lp0, ls0, hz0, df0 = validate(model, val_preps, val_matrix, D, device,
                                               lincache)
    nm0 = f"{PO.RUN_ID}_epoch000.pt"
    save_ckpt(os.path.join(ckdir, nm0), 0, 0, p0, s0, sb0, hz0)
    per_ckpt.append(dict(step=0, epoch=0, path=f"checkpoints/{nm0}", macro_psnr=p0,
                         macro_ssim=s0, macro_ssim_bbox=sb0, bg_haze=hz0,
                         linear_macro_psnr=lp0, linear_macro_ssim=ls0))
    df0.assign(epoch=0).to_csv(os.path.join(logdir, f"validation_detail_epoch000.csv"),
                               index=False)
    print(f"[ft] epoch 0 (IR3C zero-shot on OAIZIB val): PSNR {p0:.3f} dB (linear {lp0:.3f}) "
          f"SSIM {s0:.4f} (linear {ls0:.4f}) bbox {sb0:.4f} haze {hz0:.5f} "
          f"[{time.time() - t0:.0f}s]", flush=True)

    model.train()
    t_start = time.time()
    step = 0
    stop_info = dict(stopped_early=False, stop_epoch=None, reason="max_epochs reached")

    for epoch in range(1, max_epochs + 1):
        order = epoch_order(len(train_preps), spv, rng)
        et = time.time()
        eloss, n = 0.0, 0
        lr = base_lr
        for b in range(spe):
            step += 1
            lr = (base_lr * step / max(1, warm) if step < warm else
                  0.5 * base_lr * (1 + np.cos(np.pi * min(1.0, (step - warm) /
                                                          max(1, total_steps - warm)))))
            for pg in opt.param_groups:
                pg["lr"] = float(lr)
            opt.zero_grad(set_to_none=True)
            x6, gt_c, lin_c, m_c, b_c = get_batch(order[b * bs:(b + 1) * bs])
            with torch.cuda.amp.autocast(enabled=bool(ft["amp"])):
                x_pred, delta = C2.forward_padded(model, x6, lin_c, m_c, clip=True)
                loss, terms = C2.ir2_loss(x_pred.float(), delta.float(), gt_c, m_c, b_c,
                                          lam, w_bg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(ft["grad_clip"]))
            if not torch.isfinite(gn):
                n_bad += 1
            scaler.step(opt)
            scaler.update()
            eloss += terms["total"]
            n += 1
            if log_every and b % log_every == 0:
                print(f"[ft]   e{epoch} step {b}/{spe} lr={lr:.2e} "
                      f"loss={terms['total']:.5f}", flush=True)
        haze_tr = C2.background_energy(x_pred.float(), gt_c, m_c)
        train_loss = eloss / max(1, n)
        print(f"[ft] epoch {epoch}/{max_epochs} (step {step}) lr={lr:.2e} "
              f"loss={train_loss:.5f} ch={terms['charbonnier']:.5f} "
              f"ch_bg={terms['charbonnier_bg']:.5f} struct={terms['structure']:.5f} "
              f"({time.time() - et:.0f}s)", flush=True)

        if epoch % vevery == 0 or epoch == max_epochs:
            p, s, sb, lp, ls, hz, df = validate(model, val_preps, val_matrix, D, device,
                                                lincache)
            model.train()
            nm = f"{PO.RUN_ID}_epoch{epoch:03d}.pt"
            save_ckpt(os.path.join(ckdir, nm), step, epoch, p, s, sb, hz)
            per_ckpt.append(dict(step=step, epoch=epoch, path=f"checkpoints/{nm}",
                                 macro_psnr=p, macro_ssim=s, macro_ssim_bbox=sb,
                                 bg_haze=hz, linear_macro_psnr=lp, linear_macro_ssim=ls))
            df.assign(epoch=epoch).to_csv(
                os.path.join(logdir, f"validation_detail_epoch{epoch:03d}.csv"), index=False)
            hist.append(dict(step=step, epoch=epoch, lr=float(lr),
                             train_loss=train_loss, **terms, train_bg_haze=haze_tr,
                             grad_norm=float(gn),
                             gpu_mem_gb=(torch.cuda.max_memory_allocated() / 1e9
                                         if device == "cuda" else np.nan),
                             val_macro_psnr=p, val_macro_ssim=s, val_macro_ssim_bbox=sb,
                             val_bg_haze=hz, linear_macro_psnr=lp, linear_macro_ssim=ls,
                             elapsed_h=(time.time() - t_start) / 3600.0))
            pd.DataFrame(hist).to_csv(
                os.path.join(run_dir, f"{PO.RUN_ID}_training_log.csv"), index=False)
            print(f"[ft] epoch {epoch}: val PSNR {p:.3f} (lin {lp:.3f}) SSIM {s:.4f} "
                  f"bbox {sb:.4f} haze {hz:.5f} best {stopper.best:.3f}@"
                  f"{stopper.best_step}", flush=True)

            if stopper.update(p, step):
                stop_info = dict(stopped_early=True, stop_epoch=int(epoch),
                                 reason=f"no val improvement for {stopper.patience} "
                                        f"validations (best step {stopper.best_step})")
                print(f"[ft] EARLY STOP at epoch {epoch}: {stop_info['reason']}",
                      flush=True)
                break

    if not stop_info["stopped_early"]:
        stop_info["stop_epoch"] = int(epoch)
    stop_info["total_steps"] = int(step)
    stop_info["wallclock_h"] = (time.time() - t_start) / 3600.0
    stop_info["amp_skipped_steps"] = int(n_bad)
    print(f"[ft] done in {stop_info['wallclock_h']:.2f} h; "
          f"AMP-skipped {n_bad}/{step} steps", flush=True)
    return hist, per_ckpt, metas, plan, stop_info
