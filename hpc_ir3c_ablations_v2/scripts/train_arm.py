#!/usr/bin/env python
"""
Train ONE ablation arm. This is the unit a Slurm array task runs.

    python scripts/train_arm.py --arm B1_no_background
    python scripts/train_arm.py --task-id 3            # index into the arm list
    python scripts/train_arm.py --list

Every arm is resumable: it restarts from its own latest checkpoint with the model, the
optimiser, the AMP scaler and the numpy RNG stream restored, so a job that hits a wall-clock
limit loses at most the epoch in progress. That matters on a cluster with short queues.

WHAT IS HELD IDENTICAL ACROSS EVERY ARM (this is the whole point of the ablation):
  the shared seed-42 initialisation, the 1251/6/88 split, the frozen masks, full-extent
  240x240 patches, samples_per_volume 4, batch 4, AdamW at lr 2e-4 cosine to zero over the
  FULL 25-epoch horizon with 2 % warm-up, weight decay 1e-4, grad clip 1.0, AMP on, and one
  numpy RandomState(42) driving mask sampling, epoch order and batch assembly.

WHAT EACH ARM CHANGES -- exactly one thing, declared in the registry:
  A  the residual anchoring mechanism (anchor / bound / head initialisation)
  B  one loss term removed
  C  the training mask distribution, or the mask-derived input channels
"""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import *                                       # noqa: E402,F403

from ir2_trainer import plan_schedule, epoch_order              # noqa: E402
import ir2_components as C                                      # noqa: E402
import image_residual as IR                                     # noqa: E402
import ir1_audit_common as AC                                   # noqa: E402

SSIM_VARIANTS = ("A_fullslice_current", "B_brain_bbox")

BASE_CFG = dict(
    epochs=25, samples_per_volume=4, batch_size=4, warmup_frac=0.02,
    val_every_epochs=1, prof_cache_entries=48, lr=2.0e-4, weight_decay=1.0e-4,
    grad_clip=1.0, amp=True, seed=42, depth=153, patch_hw=[240, 240],
    strides=[2, 4, 8], stride_weights=[0.30, 0.35, 0.35], uniform_prob=0.5,
    lambda_structure=0.10, w_background=0.30, grad_weight=0.05, residual_weight=0.001,
    min_delta_db=0.01, patience=3,
)


def cfg_for(arm):
    """BASE_CFG plus the ONE thing this arm changes."""
    key, spec, _ = arm_spec(arm)
    c = dict(BASE_CFG)
    c["arm"], c["ablation"] = arm, key
    if key == "B":
        c["w_background"] = float(spec["w_background"])
        c["lambda_structure"] = float(spec["lambda_structure"])
        c["grad_weight"] = float(spec["grad_weight"])
    elif key == "C":
        c["uniform_prob"] = float(spec["uniform_prob"])
        c["strides"] = list(spec["strides"])
        c["stride_weights"] = list(spec["stride_weights"])
        c["zero_positional"] = bool(spec["zero_positional"])
    return c


@torch.no_grad()
def validate(arm, model, val_preps, val_matrix, cfg, device):
    model.eval()
    zero_pos = bool(cfg.get("zero_positional"))
    rows = []
    for prep in val_preps:
        gt, s = prep["vol01"], prep["subject"]
        for (R, fam, ret) in val_matrix:
            if zero_pos:
                x6, x0, miss_hw = HB.build_channels_c2(gt, ret, cfg["depth"])
                x, x0f, delta, _ = CM.reconstruct_arm(arm, model, gt, ret, cfg["depth"],
                                                      device)
            else:
                x, x0f, delta, _ = CM.reconstruct_arm(arm, model, gt, ret, cfg["depth"],
                                                      device)
            miss = IR.masks.missing_of(ret, cfg["depth"])
            m = AC.volume_metrics(x, gt, miss, with_ssim=True, variants=SSIM_VARIANTS)
            md = np.asarray(sorted(int(i) for i in miss), dtype=int)
            bg = gt[:, :, md] <= 0.0
            lin = IR.inputs.linear_interp_volume(gt, ret, cfg["depth"])
            lm = AC.volume_metrics(lin, gt, miss, with_ssim=True, variants=SSIM_VARIANTS)
            rows.append(dict(subject=s, R=R, mask_family=fam,
                             psnr_masked=m["psnr_masked"], ssim=m["ssim"],
                             ssim_bbox=m.get("ssim_B_brain_bbox", np.nan),
                             nmse=m.get("nmse", np.nan), mae=m.get("mae", np.nan),
                             bg_haze=float(x[:, :, md][bg].mean()) if bg.sum() else np.nan,
                             linear_psnr=lm["psnr_masked"], linear_ssim=lm["ssim"],
                             mean_abs_residual=float(np.abs(delta[:, :, md]).mean())))
    df = pd.DataFrame(rows)
    ok = df[np.isfinite(df.psnr_masked)]
    return dict(macro_psnr=float(ok.psnr_masked.mean()),
                macro_ssim=float(ok.ssim.mean()),
                macro_ssim_bbox=float(ok.ssim_bbox.mean()),
                macro_nmse=float(ok.nmse.mean()), macro_mae=float(ok.mae.mean()),
                bg_haze=float(ok.bg_haze.mean()),
                linear_macro_psnr=float(ok.linear_psnr.mean()),
                linear_macro_ssim=float(ok.linear_ssim.mean()),
                mean_abs_residual=float(ok.mean_abs_residual.mean())), df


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


def train(arm, stop_epoch=None, enforce_patience=False, limit_train=0):
    key, spec, ab = arm_spec(arm)
    if spec.get("reused"):
        log(f"{arm} is the REUSED control -- it is NOT retrained. "
            f"Its checkpoint is checkpoints/control_epoch025.pt.")
        return 0
    cfg = cfg_for(arm)
    rd = out_dir(ab["experiment_id"])
    ckdir = out_dir(ab["experiment_id"], "checkpoints", arm)
    logdir = out_dir(ab["experiment_id"], "logs")

    ck0 = load_shared_init()
    model = CM.build_arm_model(arm, ck0["residual_scale"], ck0["arch"], DEVICE,
                               shared_state=ck0["state_dict"], head_seed=42)
    sp = PR.load_splits()
    tr_files = sp["train"][:limit_train] if limit_train else sp["train"]
    log(f"{arm}: preparing {len(tr_files)} train / {len(sp['val'])} val volumes ...")
    train_preps = PR.prepare(tr_files)
    val_preps = PR.prepare(sp["val"])
    val_matrix, _ = PR.eval_grid(cfg["strides"], PR.FAMILIES, cfg["depth"])

    D_ = cfg["depth"]
    spv, bs = cfg["samples_per_volume"], cfg["batch_size"]
    epochs = cfg["epochs"]
    stop_epoch = int(stop_epoch or epochs)
    plan = plan_schedule(len(train_preps), spv, bs, epochs, cfg["warmup_frac"])
    total_steps, spe, warm = plan["total_steps"], plan["steps_per_epoch"], plan["warmup_steps"]
    save_json(dict(plan, arm=arm, ablation=key, cfg=cfg), logdir, f"schedule_{arm}.json")

    rng = np.random.RandomState(cfg["seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["amp"]))
    hist, per_ckpt = [], []
    start_epoch, step, n_bad = 0, 0, 0
    hist_csv = os.path.join(logdir, f"training_log_{arm}.csv")
    ck_csv = os.path.join(logdir, f"checkpoint_selection_{arm}.csv")

    done = sorted(int(f[5:8]) for f in os.listdir(ckdir)
                  if f.startswith("epoch") and f.endswith(".pt") and f[5:8].isdigit())
    if done:
        last = max(done)
        ck = torch.load(os.path.join(ckdir, f"epoch{last:03d}.pt"), map_location=DEVICE,
                        weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        st = ck["rng_state"]
        try:
            rng.set_state(st)
        except (TypeError, ValueError):
            rng.set_state((st[0], np.asarray(st[1], dtype=np.uint32), int(st[2]),
                           int(st[3]), float(st[4])))
        start_epoch, step, n_bad = int(ck["epoch"]), int(ck["step"]), int(ck.get("amp_skipped", 0))
        hist = _read_csv_safe(hist_csv, "hist_csv")
        per_ckpt = _read_csv_safe(ck_csv, "ck_csv")
        log(f"{arm}: RESUMED from epoch {start_epoch} (step {step})")

    zero_pos = bool(cfg.get("zero_positional"))
    build_patch = HB.build_patch_c2 if zero_pos else C.build_patch_ir2
    cache, metas = {}, []

    def draw(sidx):
        prep = train_preps[int(sidx)]
        vol = prep["vol01"]
        H, W, _ = vol.shape
        ret, meta = HB.sample_mask_for_arm(D_, rng, cfg["strides"], cfg["stride_weights"],
                                           cfg["uniform_prob"])
        k = (int(sidx), tuple(ret))
        if k not in cache:
            cache[k] = (IR.inputs.linear_interp_volume(vol, ret, D_), C.profiles_log(ret, D_))
            if len(cache) > cfg["prof_cache_entries"]:
                cache.pop(next(iter(cache)))
        x0v, pr = cache[k]
        y0 = int(rng.randint(0, max(1, H - cfg["patch_hw"][0] + 1)))
        x0o = int(rng.randint(0, max(1, W - cfg["patch_hw"][1] + 1)))
        metas.append(meta)
        return build_patch(vol, x0v, pr, D_, y0, x0o, cfg["patch_hw"][0], cfg["patch_hw"][1])

    def record(ep, st_, vm, df, extra):
        nm = f"epoch{ep:03d}.pt"
        torch.save(dict(state_dict=model.state_dict(), optimizer=opt.state_dict(),
                        scaler=scaler.state_dict(), step=st_, epoch=ep,
                        rng_state=rng.get_state(), amp_skipped=n_bad,
                        residual_scale=float(model.residual_scale.item()),
                        arch=model.arch, cfg=cfg, arm=arm, ablation=key, **vm),
                   os.path.join(ckdir, nm))
        per_ckpt.append(dict(step=st_, epoch=ep, path=f"checkpoints/{arm}/{nm}", arm=arm,
                             **{k2: vm[k2] for k2 in
                                ("macro_psnr", "macro_ssim", "macro_ssim_bbox",
                                 "macro_nmse", "macro_mae", "bg_haze",
                                 "linear_macro_psnr", "linear_macro_ssim",
                                 "mean_abs_residual")}))
        hist.append(dict(epoch=ep, step=st_, arm=arm, **extra, **vm))
        df.assign(epoch=ep, arm=arm).to_csv(
            os.path.join(logdir, f"val_detail_{arm}_epoch{ep:03d}.csv"), index=False)
        pd.DataFrame(hist).to_csv(hist_csv, index=False)
        pd.DataFrame(per_ckpt).to_csv(ck_csv, index=False)

    if start_epoch == 0:
        vm, df = validate(arm, model, val_preps, val_matrix, cfg, DEVICE)
        record(0, 0, vm, df, dict(lr=0.0, epoch_mean_loss=float("nan"), epoch_seconds=0.0))
        log(f"{arm}: epoch 0  PSNR {vm['macro_psnr']:.3f} (linear "
            f"{vm['linear_macro_psnr']:.3f})  SSIM {vm['macro_ssim']:.4f}")

    best = max([r["macro_psnr"] for r in per_ckpt if r["epoch"] > 0], default=-np.inf)
    since = 0
    model.train()
    t0 = time.time()
    for epoch in range(start_epoch + 1, stop_epoch + 1):
        order = epoch_order(len(train_preps), spv, rng)
        et, eloss, n = time.time(), 0.0, 0
        for b in range(spe):
            step += 1
            lr = (cfg["lr"] * step / max(1, warm) if step < warm else
                  0.5 * cfg["lr"] * (1 + np.cos(np.pi * min(1.0, (step - warm) /
                                                            max(1, total_steps - warm)))))
            for pg in opt.param_groups:
                pg["lr"] = float(lr)
            opt.zero_grad(set_to_none=True)
            acc = [[] for _ in range(5)]
            for si in order[b * bs:(b + 1) * bs]:
                for i, arr in enumerate(draw(si)):
                    acc[i].append(arr)
            x6, gt_c, lin_c, m_c, b_c = [torch.from_numpy(np.stack(x)).to(DEVICE)
                                         for x in acc]
            with torch.cuda.amp.autocast(enabled=bool(cfg["amp"])):
                x_pred, delta = CM.forward_padded_arm(arm, model, x6, lin_c, m_c, clip=True)
                loss, terms = HB.ir2_loss_weighted(
                    x_pred.float(), delta.float(), gt_c, m_c, b_c,
                    cfg["lambda_structure"], cfg["w_background"],
                    grad_weight=cfg["grad_weight"], residual_weight=cfg["residual_weight"])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            if not torch.isfinite(gn):
                n_bad += 1
            scaler.step(opt)
            scaler.update()
            eloss += terms["total"]
            n += 1
        esec = time.time() - et
        log(f"{arm}: epoch {epoch}/{epochs} step {step}/{total_steps} lr {lr:.2e} "
            f"loss {eloss/max(1,n):.4f} ({esec:.0f}s)")
        if epoch % cfg["val_every_epochs"] == 0 or epoch == stop_epoch:
            vm, df = validate(arm, model, val_preps, val_matrix, cfg, DEVICE)
            model.train()
            record(epoch, step, vm, df,
                   dict(lr=float(lr), epoch_mean_loss=eloss / max(1, n),
                        epoch_seconds=esec, **terms))
            imp = vm["macro_psnr"] - best
            if imp > cfg["min_delta_db"]:
                best, since = vm["macro_psnr"], 0
            else:
                since += 1
            eta = (time.time() - t0) / max(1, epoch - start_epoch) * (stop_epoch - epoch)
            log(f"{arm}: epoch {epoch}  PSNR {vm['macro_psnr']:.3f}  "
                f"SSIM {vm['macro_ssim']:.4f}  haze {vm['bg_haze']:.5f}  "
                f"best {best:.3f} ({imp:+.3f}, stale {since}/{cfg['patience']})  "
                f"ETA {eta/3600:.2f} h")
            if enforce_patience and since >= cfg["patience"]:
                log(f"{arm}: EARLY STOP at epoch {epoch}")
                break

    frac = n_bad / max(1, step)
    if metas:
        IR.masks.realized_distribution(metas).to_csv(
            os.path.join(logdir, f"training_mask_distribution_{arm}.csv"), index=False)
    save_json(dict(arm=arm, ablation=key, last_epoch=max(r["epoch"] for r in per_ckpt),
                   total_steps_done=step, amp_skipped=n_bad, amp_skipped_fraction=frac,
                   diverged=bool(frac >= 0.2), hours=(time.time() - t0) / 3600.0,
                   declared_change=spec["declared_keys"], description=spec["description"]),
              logdir, f"train_summary_{arm}.json")
    if frac >= 0.2:
        log(f"{arm}: *** {100*frac:.1f}% of steps skipped for non-finite gradients. Per the "
            f"protocol this IS the result and is reported, not rescued. ***")
    log(f"{arm}: done in {(time.time()-t0)/3600:.2f} h")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=None)
    ap.add_argument("--task-id", type=int, default=None)
    ap.add_argument("--stop-epoch", type=int, default=None)
    ap.add_argument("--enforce-patience", action="store_true")
    ap.add_argument("--limit-train", type=int, default=0,
                    help="DEBUG ONLY -- never used for a reported run")
    ap.add_argument("--include-optional", action="store_true",
                    help="include the optional stretch arm C3_single_R")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    todo = all_train_arms(a.include_optional)
    if a.list:
        for i, (k, arm) in enumerate(todo):
            print(f"{i}\t{k}\t{arm}")
        return 0
    if a.task_id is not None:
        if a.task_id >= len(todo):
            log(f"task id {a.task_id} >= {len(todo)} arms -- nothing to do")
            return 0
        arm = todo[a.task_id][1]
    elif a.arm:
        arm = a.arm
    else:
        ap.error("give --arm or --task-id")
    PR.seed_everything(42)
    return train(arm, a.stop_epoch, a.enforce_patience, a.limit_train)


if __name__ == "__main__":
    raise SystemExit(main())
