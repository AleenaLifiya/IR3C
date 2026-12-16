"""
ir3c_ablation1/trainer_ablation1.py
===================================
The IR3 training loop (`ir2_trainer.train_ir2`) with the initial interpolation
parameterised, and nothing else changed.

Line-for-line differences from the base trainer, all of them necessary and all of them
identical across the five variants:

  1. `draw()` builds x0 with `interpolants.build_x0(..., kind)` instead of
     `image_residual.inputs.linear_interp_volume(...)`.        <-- THE VARIABLE
  2. `validate()` reconstructs with `components_ablation1.reconstruct_x0(..., kind)` and
     records BOTH the variant's own x0 metrics (needed for the paired
     improvement-over-initialisation analysis) AND the TRUE LINEAR interpolant's metrics.
     The checkpoint SSIM guardrail keeps using the LINEAR reference for every variant, so
     the selection rule is literally the same rule for all five rather than a
     variant-relative one.
  3. The numpy RNG state is stored in every checkpoint, so a paused run resumes on exactly
     the stream it would have had. Needed because the epoch budget is executed in two
     stages (10 epochs, inspect curves, then a joint continuation decision).
  4. An explicit patience rule (`no improvement > min_delta for `patience` consecutive
     validation epochs`), disabled during stage 1 and identical for all five variants.
  5. The shared initial state dict is asserted, by sha256, before the first optimiser step.

Everything else -- optimiser, LR schedule over the FULL `max_epochs` horizon, AMP, grad
clip, batch assembly order, epoch definition, loss (the original `ir2_components.ir2_loss`
object), `forward_padded`, full-depth patches, checkpoint cadence -- is the base code.
"""
from __future__ import annotations
import hashlib
import json
import os
import time

import numpy as np
import torch

import image_residual as IR
import ir1_audit_common as AC
import ir2_components as C
from ir2_trainer import plan_schedule, epoch_order       # base helpers, imported not copied

from . import interpolants as ITP
from . import components_ablation1 as CA

AUTH_SSIM = "A_fullslice_current"
SSIM_VARIANTS = (AUTH_SSIM, "B_brain_bbox")


def state_sha(sd):
    """sha256 over the sorted state-dict bytes -- the identity check used for SS12/SSF."""
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(np.ascontiguousarray(sd[k].detach().cpu().numpy()).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- #
#  validation  (base `ir2_trainer.validate`, with x0 parameterised)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def validate(model, val_preps, val_matrix, D, device, kind,
             linear_cache=None, x0_cache=None):
    """Macro brain-masked PSNR / SSIM over the frozen matrix, plus the variant's own x0
    reference, the TRUE linear reference (guardrail) and the measured background haze."""
    model.eval()
    rows = []
    for prep in val_preps:
        gt = prep["vol01"]; s = prep["subject"]
        for (R, fam, ret) in val_matrix:
            x, x0, delta, _ = CA.reconstruct_x0(model, gt, ret, D, device, kind)
            miss = IR.masks.missing_of(ret, D)
            m = AC.volume_metrics(x, gt, miss, with_ssim=True, variants=SSIM_VARIANTS)
            key = (s, R, fam)
            if x0_cache is not None and key not in x0_cache:
                xm = AC.volume_metrics(x0, gt, miss, with_ssim=True, variants=SSIM_VARIANTS)
                x0_cache[key] = (xm["psnr_masked"], xm["ssim"],
                                 xm.get("ssim_B_brain_bbox", np.nan))
            if linear_cache is not None and key not in linear_cache:
                x_lin = ITP.build_x0(gt, ret, "linear", D)
                lm = AC.volume_metrics(x_lin, gt, miss, with_ssim=True, variants=SSIM_VARIANTS)
                linear_cache[key] = (lm["psnr_masked"], lm["ssim"],
                                     lm.get("ssim_B_brain_bbox", np.nan))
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
    return dict(macro_psnr=float(ok.psnr_masked.mean()),
                macro_ssim=float(ok.ssim.mean()),
                macro_ssim_bbox=float(ok.ssim_bbox.mean()),
                x0_macro_psnr=float(ok.x0_psnr.mean()),
                x0_macro_ssim=float(ok.x0_ssim.mean()),
                linear_macro_psnr=float(ok.linear_psnr.mean()),
                linear_macro_ssim=float(ok.linear_ssim.mean()),
                bg_haze=float(ok.bg_haze.mean()),
                mean_abs_residual=float(ok.mean_abs_residual.mean())), df


# --------------------------------------------------------------------------- #
#  training
# --------------------------------------------------------------------------- #
def train_variant(model, train_preps, val_preps, val_matrix, cfg, run_dir, device,
                  kind, init_sha=None, stop_epoch=None, enforce_patience=False,
                  resume=True, log=print):
    """Train ONE ablation variant.

    `cfg["epochs"]` is the MAXIMUM epoch budget and fixes the cosine horizon (so a staged
    run has the same LR trajectory as an uninterrupted one). `stop_epoch` is how far to go
    in THIS invocation. Set `enforce_patience=True` to let the shared patience rule stop the
    run early.
    """
    ckdir = os.path.join(run_dir, "checkpoints", kind)
    os.makedirs(ckdir, exist_ok=True)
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

    plan = plan_schedule(len(train_preps), spv, bs, epochs, float(cfg["warmup_frac"]))
    total_steps = plan["total_steps"]; spe = plan["steps_per_epoch"]; warm = plan["warmup_steps"]
    plan.update(initial_interpolation=kind, stop_epoch_this_invocation=stop_epoch,
                enforce_patience=bool(enforce_patience))
    json.dump(plan, open(os.path.join(run_dir, "logs", f"schedule_plan_{kind}.json"), "w"), indent=2)

    if init_sha is not None:
        got = state_sha(model.state_dict())
        assert got == init_sha, (f"variant {kind}: initial weights {got[:12]} != shared "
                                 f"{init_sha[:12]} -- SS12 (same initialisation) violated")

    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr,
                            weight_decay=float(cfg["weight_decay"]))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["amp"]))
    hist, per_ckpt, lincache, x0cache = [], [], {}, {}
    metas = []
    start_epoch, step, n_bad = 0, 0, [0]

    hist_csv = os.path.join(run_dir, "logs", f"IR3C_brats_ablation1_training_log_{kind}.csv")
    ck_csv = os.path.join(run_dir, "logs", f"checkpoint_selection_{kind}.csv")

    # ---------------- resume (stage 2 continuation) ----------------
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
                rng.set_state((st[0], np.asarray(st[1], dtype=np.uint32),
                               int(st[2]), int(st[3]), float(st[4])))
            start_epoch, step, n_bad[0] = int(ck["epoch"]), int(ck["step"]), int(ck.get("amp_skipped", 0))
            import pandas as pd
            if os.path.exists(hist_csv):
                hist = pd.read_csv(hist_csv).to_dict("records")
            if os.path.exists(ck_csv):
                per_ckpt = pd.read_csv(ck_csv).to_dict("records")
            log(f"[{kind}] resumed from epoch {start_epoch} (step {step})")

    def save_ckpt(path, ep, st_, vm):
        torch.save(dict(state_dict=model.state_dict(), optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(), step=st_, epoch=ep,
                        rng_state=rng.get_state(), amp_skipped=n_bad[0],
                        residual_scale=float(model.residual_scale.item()),
                        arch=model.arch, cfg=dict(cfg),
                        experiment_id="IR3C_brats_ablation1",
                        initial_interpolation=kind, schedule=plan, **vm), path)

    def record(ep, st_, vm, df, extra):
        nm = f"epoch{ep:03d}.pt"
        save_ckpt(os.path.join(ckdir, nm), ep, st_, vm)
        per_ckpt.append(dict(step=st_, epoch=ep, path=f"checkpoints/{kind}/{nm}",
                             initial_interpolation=kind,
                             macro_psnr=vm["macro_psnr"], macro_ssim=vm["macro_ssim"],
                             macro_ssim_bbox=vm["macro_ssim_bbox"], bg_haze=vm["bg_haze"],
                             x0_macro_psnr=vm["x0_macro_psnr"], x0_macro_ssim=vm["x0_macro_ssim"],
                             linear_macro_psnr=vm["linear_macro_psnr"],
                             linear_macro_ssim=vm["linear_macro_ssim"],
                             mean_abs_residual=vm["mean_abs_residual"]))
        hist.append(dict(epoch=ep, step=st_, initial_interpolation=kind, **extra, **vm))
        df.assign(epoch=ep, initial_interpolation=kind).to_csv(
            os.path.join(run_dir, "logs", f"validation_detail_{kind}_epoch{ep:03d}.csv"),
            index=False)
        import pandas as pd
        pd.DataFrame(hist).to_csv(hist_csv, index=False)
        pd.DataFrame(per_ckpt).to_csv(ck_csv, index=False)

    def draw(sidx):
        prep = train_preps[int(sidx)]
        vol = prep["vol01"]; H, W, _ = vol.shape
        ret, meta = C.sample_mask_weighted(D, rng, strides, sweights)
        key = (int(sidx), tuple(ret))
        if key not in cache:
            cache[key] = (ITP.build_x0(vol, ret, kind, D), C.profiles_log(ret, D))  # <-- THE VARIABLE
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

    cache = {}

    # ---------------- epoch 0: the x0-identity checkpoint ----------------
    if start_epoch == 0:
        vm, df = validate(model, val_preps, val_matrix, D, device, kind, lincache, x0cache)
        record(0, 0, vm, df, dict(lr=0.0, epoch_mean_loss=float("nan"), grad_norm=float("nan"),
                                  train_bg_haze=float("nan"), epoch_seconds=0.0))
        log(f"[{kind}] epoch 0 (x0 identity): PSNR {vm['macro_psnr']:.3f} dB "
            f"(x0 {vm['x0_macro_psnr']:.3f}, linear {vm['linear_macro_psnr']:.3f})  "
            f"SSIM {vm['macro_ssim']:.4f}  haze {vm['bg_haze']:.5f}")
        assert abs(vm["macro_psnr"] - vm["x0_macro_psnr"]) < 1e-6, \
            "zero-init head must reproduce x0 exactly"

    best = max([r["macro_psnr"] for r in per_ckpt if r["epoch"] > 0], default=-np.inf)
    since = 0
    model.train()
    t0 = time.time()
    stopped_by = "budget"
    for epoch in range(start_epoch + 1, stop_epoch + 1):
        order = epoch_order(len(train_preps), spv, rng)
        et = time.time(); eloss = 0.0; n = 0
        for b in range(spe):
            step += 1
            lr = (base_lr * step / max(1, warm) if step < warm else
                  0.5 * base_lr * (1 + np.cos(np.pi * min(1.0, (step - warm) /
                                                          max(1, total_steps - warm)))))
            for pg in opt.param_groups:
                pg["lr"] = float(lr)
            opt.zero_grad(set_to_none=True)
            x6, gt_c, lin_c, m_c, b_c = get_batch(order[b * bs:(b + 1) * bs])
            with torch.cuda.amp.autocast(enabled=bool(cfg["amp"])):
                x_pred, delta = C.forward_padded(model, x6, lin_c, m_c, clip=True)
                loss, terms = C.ir2_loss(x_pred.float(), delta.float(), gt_c, m_c, b_c, lam, w_bg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            if not torch.isfinite(gn):
                n_bad[0] += 1
            scaler.step(opt); scaler.update()
            eloss += terms["total"]; n += 1
        haze_tr = C.background_energy(x_pred.float(), gt_c, m_c)
        esec = time.time() - et
        log(f"[{kind}] epoch {epoch}/{epochs} (step {step}/{total_steps}) lr={lr:.2e} "
            f"loss={eloss/max(1,n):.4f} ch={terms['charbonnier']:.4f} "
            f"ch_bg={terms['charbonnier_bg']:.4f} struct={terms['structure']:.4f} "
            f"train_haze={haze_tr:.5f} ({esec:.1f}s)")

        if epoch % vevery == 0 or epoch == stop_epoch:
            vm, df = validate(model, val_preps, val_matrix, D, device, kind, lincache, x0cache)
            model.train()
            record(epoch, step, vm, df,
                   dict(lr=float(lr), epoch_mean_loss=eloss / max(1, n), grad_norm=float(gn),
                        train_bg_haze=haze_tr, epoch_seconds=esec,
                        gpu_mem_gb=(torch.cuda.max_memory_allocated() / 1e9)
                        if device == "cuda" else np.nan, **terms))
            imp = vm["macro_psnr"] - best
            if imp > min_delta:
                best = vm["macro_psnr"]; since = 0
            else:
                since += 1
            eta = (time.time() - t0) / max(1, epoch - start_epoch) * (stop_epoch - epoch)
            log(f"[{kind}] epoch {epoch}: PSNR {vm['macro_psnr']:.3f} "
                f"(x0 {vm['x0_macro_psnr']:.3f}, lin {vm['linear_macro_psnr']:.3f})  "
                f"SSIM {vm['macro_ssim']:.4f}  bbox {vm['macro_ssim_bbox']:.4f}  "
                f"HAZE {vm['bg_haze']:.5f}  |d| {vm['mean_abs_residual']:.5f}  "
                f"best {best:.3f} (+{imp:+.3f}, stale {since}/{patience})  ETA {eta/3600:.2f} h")
            if enforce_patience and since >= patience:
                stopped_by = "patience"
                log(f"[{kind}] EARLY STOP at epoch {epoch}: no improvement > {min_delta} dB "
                    f"for {patience} consecutive validation epochs")
                break

    frac = n_bad[0] / max(1, step)
    log(f"[{kind}] done in {(time.time()-t0)/3600:.2f} h; AMP-skipped {n_bad[0]}/{step} "
        f"({100*frac:.1f}%); stopped_by={stopped_by}")
    assert frac < 0.2, f"{100*frac:.1f}% of steps skipped for non-finite grads"
    if metas:
        IR.masks.realized_distribution(metas).to_csv(
            os.path.join(run_dir, "logs", f"training_mask_distribution_{kind}.csv"), index=False)
    return dict(hist=hist, per_ckpt=per_ckpt, plan=plan, stopped_by=stopped_by,
                last_epoch=max([r["epoch"] for r in per_ckpt]), total_steps_done=step,
                amp_skipped=n_bad[0])


def select_checkpoint(per_ckpt, slack=0.01):
    """The BASE IR3 selection rule, unchanged: best macro brain-masked PSNR on the frozen
    validation matrix subject to `macro_ssim >= linear_macro_ssim - slack`. The guardrail
    reference is the TRUE LINEAR interpolant for every variant, so the rule is literally
    identical across the five (SS14) rather than relative to each variant's own x0.
    """
    import pandas as pd
    df = pd.DataFrame(per_ckpt).copy()
    df["ssim_threshold"] = df["linear_macro_ssim"] - float(slack)
    df["eligible"] = df["macro_ssim"] >= df["ssim_threshold"]
    df.loc[df.step == 0, "eligible"] = True
    elig = df[df.eligible]
    sel = elig.sort_values(["macro_psnr", "step"], ascending=[False, True]).iloc[0]
    unc = df.sort_values(["macro_psnr", "step"], ascending=[False, True]).iloc[0]
    df["selected_constrained"] = df.step == sel.step
    df["selected_unconstrained_psnr"] = df.step == unc.step
    return df, dict(selected_step=int(sel.step), selected_epoch=int(sel.epoch),
                    selected_path=str(sel.path),
                    selected_macro_psnr=float(sel.macro_psnr),
                    selected_macro_ssim=float(sel.macro_ssim),
                    selected_macro_ssim_bbox=float(sel.macro_ssim_bbox),
                    selected_bg_haze=float(sel.bg_haze),
                    x0_macro_psnr=float(sel.x0_macro_psnr),
                    linear_macro_psnr=float(sel.linear_macro_psnr),
                    linear_macro_ssim=float(sel.linear_macro_ssim),
                    n_candidates=int(len(df)), n_eligible=int(len(elig)),
                    unconstrained_best_path=str(unc.path),
                    unconstrained_best_epoch=int(unc.epoch))
