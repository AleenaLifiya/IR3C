"""
ir3cx/train.py -- the audited IR3C training loop, backbone-agnostic.

This is `ir3c_ablation1.trainer_ablation1.train_variant` (itself the IR3 loop plus a
parameterised x0, RNG-state checkpointing and the shared patience rule), copied line for line
with exactly three changes, none of which touches the optimisation:

  1. forward/validation pad to `model.pad_multiple` (core.py) instead of the constant 8;
     for the original architecture this is the identical computation (equivalence-checked);
  2. training volumes come from a lazy, prefetched VolumeStore (identical arrays from the
     identical `protocol.prepare_one`), because eager loading of 1251 volumes stalls the
     unified-memory GB10 (measured 24 s/step) and would compete with backbone activations.
     The store never touches the training RandomState, so masks/crops/order are unchanged;
  3. everything is written under the given suite run directory; the experiment id, variant,
     seed and initial-weights sha are recorded in every checkpoint.

Budget, cosine horizon, AMP, grad clip, loss (`ir2_components.ir2_loss`), batch assembly order,
epoch definition, validation matrix, guardrail and checkpoint selection are the audited ones.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import torch

from ir3cx.orig import image_residual as IR
from ir3cx.orig import ir1_audit_common as AC
from ir3cx.orig import ir2_components as C
from ir3cx.orig.ir2_trainer import plan_schedule, epoch_order
from ir3cx.orig import interpolants as ITP
from ir3cx import core

AUTH_SSIM = "A_fullslice_current"
SSIM_VARIANTS = (AUTH_SSIM, "B_brain_bbox")


def state_sha(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(np.ascontiguousarray(sd[k].detach().cpu().numpy()).tobytes())
    return h.hexdigest()


@torch.no_grad()
def validate(model, val_preps, val_matrix, D, device, kind="linear", linear_cache=None, x0_cache=None):
    model.eval()
    rows = []
    for prep in val_preps:
        gt = prep["vol01"]; s = prep["subject"]
        for (R, fam, ret) in val_matrix:
            x, x0, delta, _ = core.reconstruct(model, gt, ret, D, device, kind)
            miss = IR.masks.missing_of(ret, D)
            m = AC.volume_metrics(x, gt, miss, with_ssim=True, variants=SSIM_VARIANTS)
            key = (s, R, fam)
            if x0_cache is not None and key not in x0_cache:
                xm = AC.volume_metrics(x0, gt, miss, with_ssim=True, variants=SSIM_VARIANTS)
                x0_cache[key] = (xm["psnr_masked"], xm["ssim"], xm.get("ssim_B_brain_bbox", np.nan))
            if linear_cache is not None and key not in linear_cache:
                x_lin = ITP.build_x0(gt, ret, "linear", D)
                lm = AC.volume_metrics(x_lin, gt, miss, with_ssim=True, variants=SSIM_VARIANTS)
                linear_cache[key] = (lm["psnr_masked"], lm["ssim"], lm.get("ssim_B_brain_bbox", np.nan))
            xp, xs_, xsb = (x0_cache or {}).get(key, (np.nan, np.nan, np.nan))
            lp, ls, lsb = (linear_cache or {}).get(key, (np.nan, np.nan, np.nan))
            md = np.asarray(sorted(int(i) for i in miss), dtype=int)
            gsl = gt[:, :, md]; bg = gsl <= 0.0
            haze = float(x[:, :, md][bg].mean()) if bg.sum() else float("nan")
            haze_x0 = float(x0[:, :, md][bg].mean()) if bg.sum() else float("nan")
            rows.append(dict(subject=s, R=R, mask_family=fam,
                             psnr_masked=m["psnr_masked"], ssim=m["ssim"],
                             ssim_bbox=m.get("ssim_B_brain_bbox", np.nan),
                             bg_haze=haze, bg_haze_x0=haze_x0,
                             x0_psnr=xp, x0_ssim=xs_, x0_ssim_bbox=xsb,
                             linear_psnr=lp, linear_ssim=ls, linear_ssim_bbox=lsb,
                             mean_abs_residual=float(np.abs(delta[:, :, md]).mean())))
    import pandas as pd
    df = pd.DataFrame(rows)
    ok = df[np.isfinite(df.psnr_masked)]
    return dict(macro_psnr=float(ok.psnr_masked.mean()), macro_ssim=float(ok.ssim.mean()),
                macro_ssim_bbox=float(ok.ssim_bbox.mean()), x0_macro_psnr=float(ok.x0_psnr.mean()),
                x0_macro_ssim=float(ok.x0_ssim.mean()),
                linear_macro_psnr=float(ok.linear_psnr.mean()),
                linear_macro_ssim=float(ok.linear_ssim.mean()), bg_haze=float(ok.bg_haze.mean()),
                mean_abs_residual=float(ok.mean_abs_residual.mean())), df


def stale_counter(per_ckpt, min_delta, patience_start):
    """Replay the validation history: (best PSNR, consecutive stale validations).

    Reproduces the ablation's EFFECTIVE rule exactly: patience was disabled for stage 1
    (epochs 1..10) and the run was resumed at epoch 10 with the stale counter at 0 and `best`
    = max over epochs 1..10. Replaying from history makes any crash-resume identical to an
    uninterrupted run."""
    b, since = -np.inf, 0
    for r in sorted([r for r in per_ckpt if r["epoch"] > 0], key=lambda r: r["epoch"]):
        if r["macro_psnr"] - b > min_delta:
            b = r["macro_psnr"]; since = 0
        else:
            since += 1
        if r["epoch"] <= patience_start:
            since = 0
        if r["epoch"] == patience_start:             # stage-2 resume: best = plain max of 1..10
            b = max(q["macro_psnr"] for q in per_ckpt if 0 < q["epoch"] <= patience_start)
    return b, since


def train_run(model, store, val_preps, val_matrix, cfg, run_dir, device, tag, kind="linear",
              init_sha=None, stop_epoch=None, enforce_patience=True, resume=True, log=print,
              max_steps_this_call=None, timing=None):
    """Train ONE (variant, seed) run. `store[i]` returns the prepared training volume i.
    `max_steps_this_call` is for pilots only (no checkpoint is written for a partial epoch)."""
    ckdir = os.path.join(run_dir, "checkpoints")
    logd = os.path.join(run_dir, "logs")
    os.makedirs(ckdir, exist_ok=True); os.makedirs(logd, exist_ok=True)
    D = int(cfg["depth"])
    spv = int(cfg["samples_per_volume"]); bs = int(cfg["batch_size"])
    epochs = int(cfg["epochs"]); vevery = int(cfg["val_every_epochs"])
    lam = float(cfg["lambda_structure"]); w_bg = float(cfg["w_background"])
    base_lr = float(cfg["lr"]); seed = int(cfg["seed"])
    hp, wp = int(cfg["patch_hw"][0]), int(cfg["patch_hw"][1])
    strides = list(cfg["strides"]); sweights = list(cfg["stride_weights"])
    cache_cap = int(cfg.get("prof_cache_entries", 48))
    patience = int(cfg["early_stopping"]["patience"])
    min_delta = float(cfg["early_stopping"]["min_delta_db"])
    stop_epoch = int(stop_epoch or epochs)

    plan = plan_schedule(len(store), spv, bs, epochs, float(cfg["warmup_frac"]))
    total_steps = plan["total_steps"]; spe = plan["steps_per_epoch"]; warm = plan["warmup_steps"]
    plan.update(tag=tag, initial_interpolation=kind, stop_epoch_this_invocation=stop_epoch,
                enforce_patience=bool(enforce_patience))
    json.dump(plan, open(os.path.join(logd, "schedule_plan.json"), "w"), indent=2)

    if init_sha is not None and not any(f.startswith("epoch") for f in os.listdir(ckdir)):
        got = state_sha(model.state_dict())
        assert got == init_sha, f"{tag}: initial weights {got[:12]} != declared {init_sha[:12]}"

    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=float(cfg["weight_decay"]))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["amp"]))
    hist, per_ckpt, lincache, x0cache = [], [], {}, {}
    metas = []
    start_epoch, step, n_bad = 0, 0, [0]
    hist_csv = os.path.join(logd, "training_log.csv")
    ck_csv = os.path.join(logd, "checkpoint_selection.csv")

    if resume:
        done = sorted(int(f[5:8]) for f in os.listdir(ckdir)
                      if f.startswith("epoch") and f.endswith(".pt") and f[5:8].isdigit())
        if done:
            last = max(done)
            ck = torch.load(os.path.join(ckdir, f"epoch{last:03d}.pt"), map_location=device,
                            weights_only=False)
            model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["optimizer"])
            scaler.load_state_dict(ck["scaler"])
            st = ck["rng_state"]
            try:
                rng.set_state(st)
            except (TypeError, ValueError):
                rng.set_state((st[0], np.asarray(st[1], dtype=np.uint32), int(st[2]), int(st[3]),
                               float(st[4])))
            start_epoch, step, n_bad[0] = int(ck["epoch"]), int(ck["step"]), int(ck.get("amp_skipped", 0))
            import pandas as pd
            if os.path.exists(hist_csv):
                hist = pd.read_csv(hist_csv).to_dict("records")
            if os.path.exists(ck_csv):
                per_ckpt = pd.read_csv(ck_csv).to_dict("records")
            log(f"[{tag}] resumed from epoch {start_epoch} (step {step})")

    def save_ckpt(path, ep, st_, vm):
        tmp = path + ".tmp"
        torch.save(dict(state_dict=model.state_dict(), optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(), step=st_, epoch=ep, rng_state=rng.get_state(),
                        amp_skipped=n_bad[0], residual_scale=float(model.residual_scale.item()),
                        arch=model.arch, variant=getattr(model, "variant", "original"),
                        cfg=dict(cfg), experiment_id="IR3C_Brats_Architecture_XAI_MI_V2",
                        tag=tag, init_sha=init_sha, initial_interpolation=kind, schedule=plan,
                        **vm), tmp)
        os.replace(tmp, path)                               # atomic: a crash never leaves a half file

    def record(ep, st_, vm, df, extra):
        nm = f"epoch{ep:03d}.pt"
        t0 = time.time()
        save_ckpt(os.path.join(ckdir, nm), ep, st_, vm)
        if timing is not None:
            timing.setdefault("ckpt_write_s", []).append(time.time() - t0)
        per_ckpt.append(dict(step=st_, epoch=ep, path=f"checkpoints/{nm}", tag=tag,
                             macro_psnr=vm["macro_psnr"], macro_ssim=vm["macro_ssim"],
                             macro_ssim_bbox=vm["macro_ssim_bbox"], bg_haze=vm["bg_haze"],
                             x0_macro_psnr=vm["x0_macro_psnr"], x0_macro_ssim=vm["x0_macro_ssim"],
                             linear_macro_psnr=vm["linear_macro_psnr"],
                             linear_macro_ssim=vm["linear_macro_ssim"],
                             mean_abs_residual=vm["mean_abs_residual"]))
        hist.append(dict(epoch=ep, step=st_, tag=tag, **extra, **vm))
        df.assign(epoch=ep, tag=tag).to_csv(os.path.join(logd, f"validation_detail_epoch{ep:03d}.csv"),
                                            index=False)
        import pandas as pd
        pd.DataFrame(hist).to_csv(hist_csv, index=False)
        pd.DataFrame(per_ckpt).to_csv(ck_csv, index=False)

    cache = {}

    def draw(sidx):
        prep = store[int(sidx)]
        vol = prep["vol01"]; H, W, _ = vol.shape
        ret, meta = C.sample_mask_weighted(D, rng, strides, sweights)
        key = (int(sidx), tuple(ret))
        if key not in cache:
            cache[key] = (ITP.build_x0(vol, ret, kind, D), C.profiles_log(ret, D))
            if len(cache) > cache_cap:
                cache.pop(next(iter(cache)))
        x_0, pr = cache[key]
        y0 = int(rng.randint(0, max(1, H - hp + 1)))
        x0_ = int(rng.randint(0, max(1, W - wp + 1)))
        metas.append(meta)
        return C.build_patch_ir2(vol, x_0, pr, D, y0, x0_, hp, wp)

    def get_batch(sidxs):
        acc = [[] for _ in range(5)]
        for si in sidxs:
            for i, a in enumerate(draw(si)):
                acc[i].append(a)
        t = lambda a: torch.from_numpy(np.stack(a)).to(device)
        return tuple(t(a) for a in acc)

    if start_epoch == 0 and max_steps_this_call is None:
        tv = time.time()
        vm, df = validate(model, val_preps, val_matrix, D, device, kind, lincache, x0cache)
        if timing is not None:
            timing.setdefault("val_s", []).append(time.time() - tv)
        record(0, 0, vm, df, dict(lr=0.0, epoch_mean_loss=float("nan"), grad_norm=float("nan"),
                                  train_bg_haze=float("nan"), epoch_seconds=0.0))
        log(f"[{tag}] epoch 0 (x0 identity): PSNR {vm['macro_psnr']:.3f} dB (x0 {vm['x0_macro_psnr']:.3f})")
        assert abs(vm["macro_psnr"] - vm["x0_macro_psnr"]) < 1e-6, "zero-init head must reproduce x0"

    pstart = int(cfg["early_stopping"].get("patience_starts_after_epoch", 10))
    best, since = stale_counter(per_ckpt, min_delta, pstart)
    model.train()
    t0 = time.time()
    stopped_by = "budget"
    steps_this_call = 0
    for epoch in range(start_epoch + 1, stop_epoch + 1):
        order = epoch_order(len(store), spv, rng)
        if hasattr(store, "prefetch"):
            store.prefetch(order[:2 * bs])
        et = time.time(); eloss = 0.0; n = 0
        for b in range(spe):
            if hasattr(store, "prefetch"):
                store.prefetch(order[(b + 1) * bs:(b + 3) * bs])
            step += 1
            lr = (base_lr * step / max(1, warm) if step < warm else
                  0.5 * base_lr * (1 + np.cos(np.pi * min(1.0, (step - warm) / max(1, total_steps - warm)))))
            for pg in opt.param_groups:
                pg["lr"] = float(lr)
            opt.zero_grad(set_to_none=True)
            ts = time.time()
            x6, gt_c, lin_c, m_c, b_c = get_batch(order[b * bs:(b + 1) * bs])
            tb = time.time()
            with torch.cuda.amp.autocast(enabled=bool(cfg["amp"])):
                x_pred, delta = core.forward_padded(model, x6, lin_c, m_c, clip=True)
                loss, terms = C.ir2_loss(x_pred.float(), delta.float(), gt_c, m_c, b_c, lam, w_bg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            if not torch.isfinite(gn):
                n_bad[0] += 1
            scaler.step(opt); scaler.update()
            eloss += terms["total"]; n += 1
            if timing is not None:
                torch.cuda.synchronize()
                timing.setdefault("batch_s", []).append(tb - ts)
                timing.setdefault("step_s", []).append(time.time() - ts)
            steps_this_call += 1
            if max_steps_this_call is not None and steps_this_call >= max_steps_this_call:
                return dict(pilot=True, steps=steps_this_call, loss=eloss / max(1, n),
                            peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        haze_tr = C.background_energy(x_pred.float(), gt_c, m_c)
        esec = time.time() - et
        log(f"[{tag}] epoch {epoch}/{epochs} (step {step}/{total_steps}) lr={lr:.2e} "
            f"loss={eloss/max(1,n):.4f} ({esec:.1f}s)")
        if epoch % vevery == 0 or epoch == stop_epoch:
            tv = time.time()
            vm, df = validate(model, val_preps, val_matrix, D, device, kind, lincache, x0cache)
            vsec = time.time() - tv
            model.train()
            record(epoch, step, vm, df,
                   dict(lr=float(lr), epoch_mean_loss=eloss / max(1, n), grad_norm=float(gn),
                        train_bg_haze=haze_tr, epoch_seconds=esec, val_seconds=vsec,
                        gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9, **terms))
            best, since = stale_counter(per_ckpt, min_delta, pstart)
            eta = (time.time() - t0) / max(1, epoch - start_epoch) * (stop_epoch - epoch)
            log(f"[{tag}] epoch {epoch}: val PSNR {vm['macro_psnr']:.3f} (x0 {vm['x0_macro_psnr']:.3f}) "
                f"SSIM {vm['macro_ssim']:.4f} best {best:.3f} stale {since}/{patience} "
                f"val {vsec:.0f}s ETA {eta/3600:.2f} h")
            if enforce_patience and since >= patience:
                stopped_by = "patience"
                log(f"[{tag}] EARLY STOP at epoch {epoch}")
                break
    frac = n_bad[0] / max(1, step)
    log(f"[{tag}] done; AMP-skipped {n_bad[0]}/{step} ({100*frac:.1f}%); stopped_by={stopped_by}")
    assert frac < 0.2, f"{100*frac:.1f}% of steps skipped for non-finite grads"
    if metas:
        IR.masks.realized_distribution(metas).to_csv(os.path.join(logd, "training_mask_distribution.csv"),
                                                     index=False)
    json.dump(dict(stopped_by=stopped_by, last_epoch=max(r["epoch"] for r in per_ckpt),
                   total_steps_done=step, amp_skipped=n_bad[0]),
              open(os.path.join(logd, "train_done.json"), "w"), indent=1)
    return dict(stopped_by=stopped_by, per_ckpt=per_ckpt)


def select_checkpoint(per_ckpt, slack=0.01):
    """The audited IR3 / ablation selection rule, unchanged."""
    import pandas as pd
    df = pd.DataFrame(per_ckpt).copy()
    df["ssim_threshold"] = df["linear_macro_ssim"] - float(slack)
    df["eligible"] = df["macro_ssim"] >= df["ssim_threshold"]
    df.loc[df.step == 0, "eligible"] = True
    elig = df[df.eligible]
    sel = elig.sort_values(["macro_psnr", "step"], ascending=[False, True]).iloc[0]
    return df, dict(selected_epoch=int(sel.epoch), selected_step=int(sel.step),
                    selected_path=str(sel.path), selected_macro_psnr=float(sel.macro_psnr),
                    selected_macro_ssim=float(sel.macro_ssim), n_candidates=int(len(df)),
                    n_eligible=int(len(elig)))
