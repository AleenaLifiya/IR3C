"""
ir2_trainer.py
==============
Epoch-based training loop for IR2. Same epoch semantics as IR1B1_E100 (one epoch = every
training subject drawn exactly `samples_per_volume` times, shuffled), but every patch spans
the FULL through-plane extent, so an unconditioned patch cannot occur.
"""
from __future__ import annotations
import os, json, time
import numpy as np
import torch

import image_residual as IR
import ir1_audit_common as AC
import ir2_components as C

AUTH_SSIM = "A_fullslice_current"


# --------------------------------------------------------------------------- #
#  validation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def validate(model, val_preps, val_matrix, D, device, linear_cache=None):
    """Macro brain-masked PSNR and macro SSIM over the fixed matrix, plus the linear
    reference and the measured background haze."""
    model.eval()
    rows = []
    for prep in val_preps:
        gt = prep["vol01"]; s = prep["subject"]
        for (R, fam, ret) in val_matrix:
            x, x_lin, delta, _ = C.reconstruct_ir2(model, gt, ret, D, device)
            miss = IR.masks.missing_of(ret, D)
            m = AC.volume_metrics(x, gt, miss, with_ssim=True, variants=(AUTH_SSIM, "B_brain_bbox"))
            key = (s, R, fam)
            if linear_cache is not None and key not in linear_cache:
                lm = AC.volume_metrics(x_lin, gt, miss, with_ssim=True,
                                       variants=(AUTH_SSIM, "B_brain_bbox"))
                linear_cache[key] = (lm["psnr_masked"], lm["ssim"],
                                     lm.get("ssim_B_brain_bbox", np.nan))
            lp, ls, lsb = (linear_cache or {}).get(key, (np.nan, np.nan, np.nan))
            # the haze, measured directly: mean predicted intensity on missing background
            md = np.asarray(sorted(int(i) for i in miss), dtype=int)
            gsl = gt[:, :, md]; xsl = x[:, :, md]
            bg = gsl <= 0.0
            haze = float(xsl[bg].mean()) if bg.sum() else float("nan")
            haze_lin = float(x_lin[:, :, md][bg].mean()) if bg.sum() else float("nan")
            rows.append(dict(subject=s, R=R, mask_family=fam,
                             psnr_masked=m["psnr_masked"], ssim=m["ssim"],
                             ssim_bbox=m.get("ssim_B_brain_bbox", np.nan),
                             bg_haze=haze, bg_haze_linear=haze_lin,
                             linear_psnr=lp, linear_ssim=ls, linear_ssim_bbox=lsb))
    import pandas as pd
    df = pd.DataFrame(rows)
    ok = df[np.isfinite(df.psnr_masked)]
    return (float(ok.psnr_masked.mean()), float(ok.ssim.mean()), float(ok.ssim_bbox.mean()),
            float(ok.linear_psnr.mean()), float(ok.linear_ssim.mean()),
            float(ok.bg_haze.mean()), df)


def plan_schedule(n_train, spv, batch_size, epochs, warmup_frac):
    samples_per_epoch = int(n_train) * int(spv)
    steps_per_epoch = samples_per_epoch // int(batch_size)
    if steps_per_epoch < 1:
        raise ValueError(f"batch_size {batch_size} exceeds one epoch")
    total = steps_per_epoch * int(epochs)
    return dict(n_train=int(n_train), samples_per_volume=int(spv),
                batch_size=int(batch_size), epochs=int(epochs),
                samples_per_epoch=samples_per_epoch, steps_per_epoch=steps_per_epoch,
                total_steps=total, total_samples=samples_per_epoch * int(epochs),
                warmup_steps=int(round(float(warmup_frac) * total)))


def epoch_order(n_train, spv, rng):
    o = np.repeat(np.arange(int(n_train)), int(spv))
    rng.shuffle(o)
    return o


# --------------------------------------------------------------------------- #
#  training
# --------------------------------------------------------------------------- #
def train_ir2(model, train_preps, val_preps, val_matrix, cfg, run_dir, device):
    ckdir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckdir, exist_ok=True)
    D = int(cfg["depth"])
    spv = int(cfg["samples_per_volume"]); bs = int(cfg["batch_size"])
    epochs = int(cfg["epochs"]); vevery = int(cfg["val_every_epochs"])
    lam = float(cfg["lambda_structure"]); w_bg = float(cfg["w_background"])
    base_lr = float(cfg["lr"]); seed = int(cfg["seed"])
    hp, wp = int(cfg["patch_hw"][0]), int(cfg["patch_hw"][1])
    strides = list(cfg["strides"]); sweights = list(cfg["stride_weights"])
    cache_cap = int(cfg.get("prof_cache_entries", 96))

    plan = plan_schedule(len(train_preps), spv, bs, epochs, float(cfg["warmup_frac"]))
    total_steps = plan["total_steps"]; spe = plan["steps_per_epoch"]; warm = plan["warmup_steps"]
    json.dump(plan, open(os.path.join(run_dir, "schedule_plan.json"), "w"), indent=2)
    print(f"[ir2] {epochs} epochs x {spe} steps/epoch = {total_steps} steps; batch {bs}; "
          f"FULL-DEPTH patches {D}x{hp}x{wp}; warmup {warm}", flush=True)

    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr,
                            weight_decay=float(cfg["weight_decay"]))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["amp"]))
    cache = {}
    metas = []

    def draw(sidx):
        prep = train_preps[int(sidx)]
        vol = prep["vol01"]; H, W, _ = vol.shape
        ret, meta = C.sample_mask_weighted(D, rng, strides, sweights)
        key = (int(sidx), tuple(ret))
        if key not in cache:
            cache[key] = (IR.inputs.linear_interp_volume(vol, ret, D), C.profiles_log(ret, D))
            if len(cache) > cache_cap:
                cache.pop(next(iter(cache)))
        x_lin, pr = cache[key]
        y0 = int(rng.randint(0, max(1, H - hp + 1)))
        x0 = int(rng.randint(0, max(1, W - wp + 1)))
        metas.append(meta)
        return C.build_patch_ir2(vol, x_lin, pr, D, y0, x0, hp, wp)

    def get_batch(sidxs):
        acc = [[] for _ in range(5)]
        for si in sidxs:
            for i, a in enumerate(draw(si)):
                acc[i].append(a)
        t = lambda a: torch.from_numpy(np.stack(a)).to(device)
        return tuple(t(a) for a in acc)

    def save_ckpt(path, step, epoch, p, s, sb, haze):
        torch.save(dict(state_dict=model.state_dict(), optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(), step=step, epoch=epoch,
                        macro_psnr=p, macro_ssim=s, macro_ssim_bbox=sb, bg_haze=haze,
                        residual_scale=float(model.residual_scale.item()),
                        arch=model.arch, cfg=dict(cfg), experiment_id="IR2",
                        schedule=plan), path)

    hist, per_ckpt, lincache = [], [], {}
    n_bad = [0]

    p0, s0, sb0, lp0, ls0, hz0, df0 = validate(model, val_preps, val_matrix, D, device, lincache)
    save_ckpt(os.path.join(ckdir, "ir2_epoch000.pt"), 0, 0, p0, s0, sb0, hz0)
    per_ckpt.append(dict(step=0, epoch=0, path="checkpoints/ir2_epoch000.pt",
                         macro_psnr=p0, macro_ssim=s0, macro_ssim_bbox=sb0, bg_haze=hz0,
                         linear_macro_psnr=lp0, linear_macro_ssim=ls0))
    df0.assign(epoch=0).to_csv(os.path.join(run_dir, "validation_detail_epoch000.csv"), index=False)
    print(f"[ir2] epoch 0 (linear identity): PSNR {p0:.3f} dB  SSIM {s0:.4f}  "
          f"bbox-SSIM {sb0:.4f}  haze {hz0:.5f} (linear haze {float(df0.bg_haze_linear.mean()):.5f})",
          flush=True)

    model.train()
    t0 = time.time()
    step = 0
    for epoch in range(1, epochs + 1):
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
                loss, terms = C.ir2_loss(x_pred.float(), delta.float(), gt_c, m_c, b_c,
                                         lam, w_bg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            if not torch.isfinite(gn):
                n_bad[0] += 1
            scaler.step(opt); scaler.update()
            eloss += terms["total"]; n += 1
        haze_tr = C.background_energy(x_pred.float(), gt_c, m_c)
        print(f"[ir2] epoch {epoch}/{epochs} (step {step}/{total_steps}) lr={lr:.2e} "
              f"loss={eloss/max(1,n):.4f} ch={terms['charbonnier']:.4f} "
              f"ch_bg={terms['charbonnier_bg']:.4f} struct={terms['structure']:.4f} "
              f"train_haze={haze_tr:.5f} ({time.time()-et:.1f}s)", flush=True)

        if epoch % vevery == 0 or epoch == epochs:
            p, s, sb, lp, ls, hz, df = validate(model, val_preps, val_matrix, D, device, lincache)
            model.train()
            nm = f"ir2_epoch{epoch:03d}.pt"
            save_ckpt(os.path.join(ckdir, nm), step, epoch, p, s, sb, hz)
            per_ckpt.append(dict(step=step, epoch=epoch, path=f"checkpoints/{nm}",
                                 macro_psnr=p, macro_ssim=s, macro_ssim_bbox=sb, bg_haze=hz,
                                 linear_macro_psnr=lp, linear_macro_ssim=ls))
            df.assign(epoch=epoch).to_csv(
                os.path.join(run_dir, f"validation_detail_epoch{epoch:03d}.csv"), index=False)
            hist.append(dict(step=step, epoch=epoch, lr=float(lr),
                             epoch_mean_loss=eloss / max(1, n), **terms,
                             train_bg_haze=haze_tr, grad_norm=float(gn),
                             gpu_mem_gb=(torch.cuda.max_memory_allocated() / 1e9)
                             if device == "cuda" else np.nan,
                             val_macro_psnr=p, val_macro_ssim=s, val_macro_ssim_bbox=sb,
                             val_bg_haze=hz, linear_macro_psnr=lp, linear_macro_ssim=ls))
            eta = (time.time() - t0) / epoch * (epochs - epoch)
            print(f"[ir2] epoch {epoch}: PSNR {p:.3f} (lin {lp:.3f})  SSIM {s:.4f} "
                  f"(lin {ls:.4f})  bbox-SSIM {sb:.4f}  HAZE {hz:.5f}  ETA {eta/3600:.2f} h",
                  flush=True)

    save_ckpt(os.path.join(ckdir, "last_ir2.pt"), step, epochs,
              hist[-1]["val_macro_psnr"], hist[-1]["val_macro_ssim"],
              hist[-1]["val_macro_ssim_bbox"], hist[-1]["val_bg_haze"])
    frac = n_bad[0] / max(1, total_steps)
    print(f"[ir2] training done in {(time.time()-t0)/3600:.2f} h; AMP-skipped "
          f"{n_bad[0]}/{total_steps} ({100*frac:.1f}%)")
    assert frac < 0.2, f"{100*frac:.1f}% of steps skipped for non-finite grads"
    for h in hist:
        h["amp_skipped_steps_total"] = n_bad[0]
    return hist, per_ckpt, metas, plan


def select_checkpoint(per_ckpt, slack=0.01):
    """Same SSIM guardrail as IR1B1, but the objective is evaluated on the BRAIN-BBOX SSIM
    as well, because full-slice SSIM has a ~0.77 floor from matched background and is a
    poor discriminator (measured on this dataset)."""
    import pandas as pd
    df = pd.DataFrame(per_ckpt).copy()
    df["ssim_threshold"] = df["linear_macro_ssim"] - slack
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
                    linear_macro_psnr=float(sel.linear_macro_psnr),
                    linear_macro_ssim=float(sel.linear_macro_ssim),
                    n_candidates=int(len(df)), n_eligible=int(len(elig)),
                    unconstrained_best_path=str(unc.path),
                    unconstrained_best_epoch=int(unc.epoch))
