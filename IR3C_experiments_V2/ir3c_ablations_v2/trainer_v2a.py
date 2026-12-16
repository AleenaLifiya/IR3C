"""
ir3c_ablations_v2/trainer_v2a.py
================================
`ir3c_ablation1/trainer_ablation1.py`, COPIED into V2 with exactly one thing generalised:
the COMPOSITION (anchor / bound / head init) is taken from the arm registry instead of being
hard-coded to IR3C's.

Everything else is the ablation-1 trainer, unchanged, because that is what makes the reused
`A0_ir3c` control legitimate:

  * `x0` is always `linear` (ablation-1's control arm) -- the interpolation is NOT the
    variable here;
  * the objective is the ORIGINAL `ir2_components.ir2_loss` code object with ablation-1's
    weights (w_background 0.30, lambda_structure 0.10, grad 0.05, residual 0.001);
  * the same `C.sample_mask_weighted` training-mask distribution, the same
    `C.build_patch_ir2` patch builder, the same full-extent 240x240 patches;
  * AdamW, lr 2e-4 cosine over the FULL 25-epoch horizon with 2 % warm-up, wd 1e-4,
    grad_clip 1.0, AMP on;
  * one `np.random.RandomState(42)` driving mask sampling, epoch order and batch assembly,
    with its state stored in every checkpoint so a staged pause/resume is bit-exact;
  * the declared patience rule, disabled in stage 1 and armed in stage 2;
  * the shared initial state dict asserted by sha256 before the first optimiser step --
    for `A2`/`A3` the UNet BODY sha is asserted and the head is allowed to differ.
"""
from __future__ import annotations
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import image_residual as IR
import ir1_audit_common as AC
import ir2_components as C
from ir2_trainer import plan_schedule, epoch_order              # base helpers, imported

from . import composition as CM
from .arms import ARMS

AUTH_SSIM = "A_fullslice_current"
SSIM_VARIANTS = (AUTH_SSIM, "B_brain_bbox")


def state_sha(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(np.ascontiguousarray(sd[k].detach().cpu().numpy()).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- validate
@torch.no_grad()
def validate(arm, model, val_preps, val_matrix, D, device, linear_cache=None,
             x0_cache=None):
    """Macro brain-masked PSNR / SSIM over the frozen matrix, the arm's own x0 reference,
    the linear reference (the guardrail, identical for every arm) and the background haze."""
    model.eval()
    rows = []
    for prep in val_preps:
        gt = prep["vol01"]
        s = prep["subject"]
        for (R, fam, ret) in val_matrix:
            x, x0, delta, _ = CM.reconstruct_arm(arm, model, gt, ret, D, device)
            miss = IR.masks.missing_of(ret, D)
            m = AC.volume_metrics(x, gt, miss, with_ssim=True, variants=SSIM_VARIANTS)
            key = (s, R, fam)
            if x0_cache is not None and key not in x0_cache:
                xm = AC.volume_metrics(x0, gt, miss, with_ssim=True, variants=SSIM_VARIANTS)
                x0_cache[key] = (xm["psnr_masked"], xm["ssim"],
                                 xm.get("ssim_B_brain_bbox", np.nan))
            if linear_cache is not None and key not in linear_cache:
                # x0 IS linear for every Ablation-A arm, so this is the same object; kept
                # as a separate cache so the guardrail column is explicit in the log.
                linear_cache[key] = x0_cache[key] if x0_cache is not None else \
                    tuple(AC.volume_metrics(x0, gt, miss, with_ssim=True,
                                            variants=SSIM_VARIANTS)[k]
                          for k in ("psnr_masked", "ssim", "ssim_B_brain_bbox"))
            xp, xs_, xsb = (x0_cache or {}).get(key, (np.nan, np.nan, np.nan))
            lp, ls, lsb = (linear_cache or {}).get(key, (np.nan, np.nan, np.nan))
            md = np.asarray(sorted(int(i) for i in miss), dtype=int)
            gsl = gt[:, :, md]
            bg = gsl <= 0.0
            haze = float(x[:, :, md][bg].mean()) if bg.sum() else float("nan")
            haze_x0 = float(x0[:, :, md][bg].mean()) if bg.sum() else float("nan")
            rows.append(dict(subject=s, R=R, mask_family=fam,
                             psnr_masked=m["psnr_masked"], ssim=m["ssim"],
                             ssim_bbox=m.get("ssim_B_brain_bbox", np.nan),
                             nmse=m.get("nmse", np.nan), mae=m.get("mae", np.nan),
                             bg_haze=haze, bg_haze_x0=haze_x0,
                             x0_psnr=xp, x0_ssim=xs_, x0_ssim_bbox=xsb,
                             linear_psnr=lp, linear_ssim=ls, linear_ssim_bbox=lsb,
                             mean_abs_residual=float(np.abs(delta[:, :, md]).mean()),
                             max_abs_pred_minus_x0=float(
                                 np.abs(x[:, :, md] - x0[:, :, md]).max())))
    df = pd.DataFrame(rows)
    ok = df[np.isfinite(df.psnr_masked)]
    return dict(macro_psnr=float(ok.psnr_masked.mean()),
                macro_ssim=float(ok.ssim.mean()),
                macro_ssim_bbox=float(ok.ssim_bbox.mean()),
                macro_nmse=float(ok.nmse.mean()), macro_mae=float(ok.mae.mean()),
                x0_macro_psnr=float(ok.x0_psnr.mean()),
                x0_macro_ssim=float(ok.x0_ssim.mean()),
                linear_macro_psnr=float(ok.linear_psnr.mean()),
                linear_macro_ssim=float(ok.linear_ssim.mean()),
                bg_haze=float(ok.bg_haze.mean()),
                mean_abs_residual=float(ok.mean_abs_residual.mean())), df


# --------------------------------------------------------------------------- train
def _read_csv_safe(path, what=""):
    """Read a CSV that a killed process may have left truncated.

    A training job interrupted mid-write can leave a 0- or 1-byte CSV. The resume path then
    raises EmptyDataError and the job dies before it starts -- and with an auto-restarting
    supervisor that becomes an infinite crash loop. This happened: SAINT's
    train_history_*.csv was left at 1 byte by a SIGKILL. A truncated history costs nothing
    (it is a log, not state -- the real state is in the checkpoint), so it is treated as
    absent and rebuilt.
    """
    import os
    import pandas as _pd
    # Only size 0 counts as "definitely empty". A valid CSV can be tiny ("a\n1\n" is four
    # bytes), so anything larger is handed to the parser and judged by whether it parses.
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    try:
        return _pd.read_csv(path).to_dict("records")
    except Exception as e:                                    # truncated / corrupt
        bad = path + ".corrupt"
        try:
            os.replace(path, bad)
        except OSError:
            pass
        print(f"[resume] {what or path} unreadable ({type(e).__name__}); "
              f"treated as empty and moved to {os.path.basename(bad)}", flush=True)
        return []


def train_arm(arm, model, train_preps, val_preps, val_matrix, cfg, run_dir, device,
              init_sha=None, body_sha=None, stop_epoch=None, enforce_patience=False,
              resume=True, log=print):
    """Train ONE Ablation-A arm.

    `cfg['epochs']` is the MAXIMUM budget and fixes the cosine horizon, so a staged run has
    the same LR trajectory as an uninterrupted one. `stop_epoch` is how far this invocation
    goes.
    """
    spec = ARMS[arm]
    ckdir = os.path.join(run_dir, "checkpoints", arm)
    os.makedirs(ckdir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    D = int(cfg["depth"])
    spv = int(cfg["samples_per_volume"])
    bs = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    vevery = int(cfg["val_every_epochs"])
    lam = float(cfg["lambda_structure"])
    w_bg = float(cfg["w_background"])
    base_lr = float(cfg["lr"])
    seed = int(cfg["seed"])
    hp, wp = int(cfg["patch_hw"][0]), int(cfg["patch_hw"][1])
    strides = list(cfg["strides"])
    sweights = list(cfg["stride_weights"])
    cache_cap = int(cfg.get("prof_cache_entries", 48))
    patience = int(cfg["early_stopping"]["patience"])
    min_delta = float(cfg["early_stopping"]["min_delta_db"])
    stop_epoch = int(stop_epoch or epochs)

    plan = plan_schedule(len(train_preps), spv, bs, epochs, float(cfg["warmup_frac"]))
    total_steps = plan["total_steps"]
    spe = plan["steps_per_epoch"]
    warm = plan["warmup_steps"]
    plan.update(arm=arm, anchor=bool(spec["anchor"]), bound=str(spec["bound"]),
                head_init=str(spec["head_init"]),
                stop_epoch_this_invocation=stop_epoch,
                enforce_patience=bool(enforce_patience))
    json.dump(plan, open(os.path.join(run_dir, "logs", f"schedule_plan_{arm}.json"), "w"),
              indent=2)

    # shared-initialisation gate: full sha for zero-init arms, BODY sha for A2/A3
    got_full = state_sha(model.state_dict())
    got_body = state_sha(CM.body_state(model.state_dict()))
    if spec["head_init"] == "zero":
        assert init_sha is None or got_full == init_sha, \
            (f"arm {arm}: initial weights {got_full[:12]} != shared {str(init_sha)[:12]}")
    else:
        assert body_sha is None or got_body == body_sha, \
            (f"arm {arm}: UNet BODY {got_body[:12]} != shared body {str(body_sha)[:12]} -- "
             f"only the head may differ")

    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr,
                            weight_decay=float(cfg["weight_decay"]))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["amp"]))
    hist, per_ckpt, lincache, x0cache = [], [], {}, {}
    metas = []
    start_epoch, step, n_bad = 0, 0, [0]

    hist_csv = os.path.join(run_dir, "logs", f"training_log_{arm}.csv")
    ck_csv = os.path.join(run_dir, "logs", f"checkpoint_selection_{arm}.csv")

    if resume:
        done = sorted(int(f[5:8]) for f in os.listdir(ckdir)
                      if f.startswith("epoch") and f.endswith(".pt") and f[5:8].isdigit())
        if done:
            last = max(done)
            ck = torch.load(os.path.join(ckdir, f"epoch{last:03d}.pt"), map_location=device,
                            weights_only=False)
            model.load_state_dict(ck["state_dict"])
            opt.load_state_dict(ck["optimizer"])
            scaler.load_state_dict(ck["scaler"])
            st = ck["rng_state"]
            try:
                rng.set_state(st)
            except (TypeError, ValueError):
                rng.set_state((st[0], np.asarray(st[1], dtype=np.uint32),
                               int(st[2]), int(st[3]), float(st[4])))
            start_epoch, step = int(ck["epoch"]), int(ck["step"])
            n_bad[0] = int(ck.get("amp_skipped", 0))
            hist = _read_csv_safe(hist_csv, "hist_csv")
            per_ckpt = _read_csv_safe(ck_csv, "ck_csv")
            log(f"[{arm}] resumed from epoch {start_epoch} (step {step})")

    def save_ckpt(path, ep, st_, vm):
        torch.save(dict(state_dict=model.state_dict(), optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(), step=st_, epoch=ep,
                        rng_state=rng.get_state(), amp_skipped=n_bad[0],
                        residual_scale=float(model.residual_scale.item()),
                        arch=model.arch, cfg=dict(cfg),
                        experiment_id=str(cfg.get("experiment_id", "")),
                        arm=arm, anchor=bool(spec["anchor"]), bound=str(spec["bound"]),
                        head_init=str(spec["head_init"]),
                        initial_interpolation="linear", schedule=plan, **vm), path)

    def record(ep, st_, vm, df, extra):
        nm = f"epoch{ep:03d}.pt"
        save_ckpt(os.path.join(ckdir, nm), ep, st_, vm)
        per_ckpt.append(dict(step=st_, epoch=ep, path=f"checkpoints/{arm}/{nm}", arm=arm,
                             macro_psnr=vm["macro_psnr"], macro_ssim=vm["macro_ssim"],
                             macro_ssim_bbox=vm["macro_ssim_bbox"],
                             macro_nmse=vm["macro_nmse"], macro_mae=vm["macro_mae"],
                             bg_haze=vm["bg_haze"], x0_macro_psnr=vm["x0_macro_psnr"],
                             x0_macro_ssim=vm["x0_macro_ssim"],
                             linear_macro_psnr=vm["linear_macro_psnr"],
                             linear_macro_ssim=vm["linear_macro_ssim"],
                             mean_abs_residual=vm["mean_abs_residual"]))
        hist.append(dict(epoch=ep, step=st_, arm=arm, **extra, **vm))
        df.assign(epoch=ep, arm=arm).to_csv(
            os.path.join(run_dir, "logs", f"validation_detail_{arm}_epoch{ep:03d}.csv"),
            index=False)
        pd.DataFrame(hist).to_csv(hist_csv, index=False)
        pd.DataFrame(per_ckpt).to_csv(ck_csv, index=False)

    cache = {}

    def draw(sidx):
        prep = train_preps[int(sidx)]
        vol = prep["vol01"]
        H, W, _ = vol.shape
        ret, meta = C.sample_mask_weighted(D, rng, strides, sweights)
        key = (int(sidx), tuple(ret))
        if key not in cache:
            cache[key] = (IR.inputs.linear_interp_volume(vol, ret, D),
                          C.profiles_log(ret, D))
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
            for i, arr in enumerate(draw(si)):
                acc[i].append(arr)
        t = lambda a: torch.from_numpy(np.stack(a)).to(device)            # noqa: E731
        return tuple(t(a) for a in acc)

    # ---------------- epoch 0 ----------------
    if start_epoch == 0:
        vm, df = validate(arm, model, val_preps, val_matrix, D, device, lincache, x0cache)
        record(0, 0, vm, df, dict(lr=0.0, epoch_mean_loss=float("nan"),
                                  grad_norm=float("nan"), train_bg_haze=float("nan"),
                                  epoch_seconds=0.0))
        gap = abs(vm["macro_psnr"] - vm["x0_macro_psnr"])
        if spec["head_init"] == "zero" and spec["anchor"]:
            log(f"[{arm}] epoch 0 x0-identity gap {gap:.3e} dB (must be ~0)")
            assert gap < 1e-6, "a zero-init anchored arm must reproduce x0 exactly at step 0"
        else:
            log(f"[{arm}] epoch 0: output is NOT x0 by design -- measured PSNR "
                f"{vm['macro_psnr']:.4f} vs x0 {vm['x0_macro_psnr']:.4f} "
                f"(gap {gap:.4f} dB), max|x_pred-x0| recorded in the validation detail")
        log(f"[{arm}] epoch 0: PSNR {vm['macro_psnr']:.3f} dB  SSIM {vm['macro_ssim']:.4f}  "
            f"haze {vm['bg_haze']:.5f}")

    best = max([r["macro_psnr"] for r in per_ckpt if r["epoch"] > 0], default=-np.inf)
    since = 0
    model.train()
    t0 = time.time()
    stopped_by = "budget"
    terms, gn, haze_tr, lr = {}, float("nan"), float("nan"), 0.0

    for epoch in range(start_epoch + 1, stop_epoch + 1):
        order = epoch_order(len(train_preps), spv, rng)
        et = time.time()
        eloss, n = 0.0, 0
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
                x_pred, delta = CM.forward_padded_arm(arm, model, x6, lin_c, m_c, clip=True)
                loss, terms = C.ir2_loss(x_pred.float(), delta.float(), gt_c, m_c, b_c,
                                         lam, w_bg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            if not torch.isfinite(gn):
                n_bad[0] += 1
            scaler.step(opt)
            scaler.update()
            eloss += terms["total"]
            n += 1
        haze_tr = C.background_energy(x_pred.float(), gt_c, m_c)
        esec = time.time() - et
        log(f"[{arm}] epoch {epoch}/{epochs} (step {step}/{total_steps}) lr={lr:.2e} "
            f"loss={eloss/max(1,n):.4f} ch={terms['charbonnier']:.4f} "
            f"ch_bg={terms['charbonnier_bg']:.4f} struct={terms['structure']:.4f} "
            f"train_haze={haze_tr:.5f} ({esec:.1f}s)")

        if epoch % vevery == 0 or epoch == stop_epoch:
            vm, df = validate(arm, model, val_preps, val_matrix, D, device, lincache, x0cache)
            model.train()
            record(epoch, step, vm, df,
                   dict(lr=float(lr), epoch_mean_loss=eloss / max(1, n),
                        grad_norm=float(gn), train_bg_haze=haze_tr, epoch_seconds=esec,
                        gpu_mem_gb=(torch.cuda.max_memory_allocated() / 1e9)
                        if device == "cuda" else np.nan, **terms))
            imp = vm["macro_psnr"] - best
            if imp > min_delta:
                best = vm["macro_psnr"]
                since = 0
            else:
                since += 1
            eta = (time.time() - t0) / max(1, epoch - start_epoch) * (stop_epoch - epoch)
            log(f"[{arm}] epoch {epoch}: PSNR {vm['macro_psnr']:.3f} "
                f"(x0 {vm['x0_macro_psnr']:.3f})  SSIM {vm['macro_ssim']:.4f}  "
                f"HAZE {vm['bg_haze']:.5f}  |d| {vm['mean_abs_residual']:.5f}  "
                f"best {best:.3f} (+{imp:+.3f}, stale {since}/{patience})  "
                f"ETA {eta/3600:.2f} h")
            if enforce_patience and since >= patience:
                stopped_by = "patience"
                log(f"[{arm}] EARLY STOP at epoch {epoch}")
                break

    frac = n_bad[0] / max(1, step)
    log(f"[{arm}] done in {(time.time()-t0)/3600:.2f} h; AMP-skipped {n_bad[0]}/{step} "
        f"({100*frac:.1f}%); stopped_by={stopped_by}")
    if metas:
        IR.masks.realized_distribution(metas).to_csv(
            os.path.join(run_dir, "logs", f"training_mask_distribution_{arm}.csv"),
            index=False)
    diverged = bool(frac >= 0.2)
    if diverged:
        log(f"[{arm}] *** {100*frac:.1f}% of steps were skipped for non-finite gradients. "
            f"Per the ablation protocol this IS the result and is reported, not rescued: "
            f"the learning rate is NOT lowered and grad_clip stays at 1.0. ***")
    return dict(hist=hist, per_ckpt=per_ckpt, plan=plan, stopped_by=stopped_by,
                last_epoch=max([r["epoch"] for r in per_ckpt]), total_steps_done=step,
                amp_skipped=n_bad[0], amp_skipped_fraction=frac, diverged=diverged)


def select_checkpoint(per_ckpt, control_macro_ssim, slack=0.01):
    """The ablation-1 selection rule, unchanged: best macro brain-masked PSNR on the frozen
    validation matrix subject to `macro_ssim >= control_macro_ssim - slack`, with the
    CONTROL ARM as the guardrail reference for every arm, and step 0 always a candidate."""
    df = pd.DataFrame(per_ckpt).copy()
    df["ssim_threshold"] = float(control_macro_ssim) - float(slack)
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
                    control_macro_ssim=float(control_macro_ssim),
                    guardrail=f"macro_ssim >= {float(control_macro_ssim):.6f} - {slack}",
                    n_candidates=int(len(df)), n_eligible=int(len(elig)),
                    unconstrained_best_path=str(unc.path),
                    unconstrained_best_epoch=int(unc.epoch))
