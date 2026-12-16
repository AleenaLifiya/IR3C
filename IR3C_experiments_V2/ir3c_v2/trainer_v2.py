"""
ir3c_v2/trainer_v2.py
=====================
`comparisons/training.py::train_method`, COPIED into V2 and extended with the two things
IR3C_experiments_V2 requires and the original does not provide:

  1. **resumability** -- a run interrupted at any point restarts from its latest V2
     checkpoint with the model, the optimiser, the AMP scaler, the sampler RNG stream, the
     step counter, the early-stopping state and the validation history intact;
  2. **dataset injection** -- the validation evaluator, the linear reference and the depth
     come from a `datasets_v2.DatasetSpec` instead of the BraTS-only `comparisons.protocol`.

Everything scientific is unchanged and is the shared protocol's, not a per-method choice:
the budget in optimiser steps, the validation cadence, the validation metric (macro
foreground PSNR on MISSING slices over the frozen validation matrix), the SSIM guardrail
against linear interpolation, the patience rule, the step-0 candidate and the
checkpoint-selection rule.
"""
from __future__ import annotations
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from comparisons import protocol as P                        # noqa: E402


class Budget:
    def __init__(self, total_steps, val_every, patience, warmup_frac=0.05):
        self.total_steps = int(total_steps)
        self.val_every = int(val_every)
        self.patience = int(patience)
        self.warmup_steps = int(round(float(warmup_frac) * self.total_steps))

    def as_dict(self):
        return dict(total_steps=self.total_steps, val_every=self.val_every,
                    patience=self.patience, warmup_steps=self.warmup_steps,
                    n_validations=max(1, self.total_steps // max(1, self.val_every)))


def lr_cosine_warmup(step, base_lr, budget):
    w = max(1, budget.warmup_steps)
    if step < w:
        return base_lr * step / w
    t = min(1.0, (step - w) / max(1, budget.total_steps - w))
    return 0.5 * base_lr * (1.0 + np.cos(np.pi * t))


def lr_step_halving(step, base_lr, budget, n_halvings=12):
    period = max(1, budget.total_steps // int(n_halvings))
    return base_lr * (0.5 ** (step // period))


def lr_constant(step, base_lr, budget):
    return base_lr


LR_FNS = dict(cosine_with_warmup=lr_cosine_warmup, step_halving=lr_step_halving,
              constant=lr_constant)


# --------------------------------------------------------------------------- validation
def validate(recon_fn, val_preps, val_matrix, linear_cache, ds):
    """Score `recon_fn` on the frozen validation matrix of the target dataset."""
    rows = []
    for prep in val_preps:
        gt = prep["vol01"]
        s = prep["subject"]
        for (R, fam, ret) in val_matrix:
            x = recon_fn(gt, ret, R, fam)
            m = ds.evaluate_volume(x, gt, ret, region="missing")
            key = (s, int(R), fam)
            if key not in linear_cache:
                lm = ds.evaluate_volume(ds.interpolate_baseline(gt, ret, "linear"), gt, ret,
                                        region="missing")
                linear_cache[key] = (lm["psnr_masked"], lm["ssim"],
                                     lm.get("ssim_B_brain_bbox", np.nan))
            lp, ls, lsb = linear_cache[key]
            rows.append(dict(subject=s, R=int(R), mask_family=fam,
                             psnr_masked=m["psnr_masked"], ssim=m["ssim"],
                             ssim_bbox=m.get("ssim_B_brain_bbox", np.nan),
                             bg_haze=m.get("bg_haze", np.nan), nmse=m.get("nmse", np.nan),
                             mae=m.get("mae", np.nan),
                             linear_psnr=lp, linear_ssim=ls, linear_ssim_bbox=lsb))
    df = pd.DataFrame(rows)
    ok = df[np.isfinite(df.psnr_masked)]
    return (float(ok.psnr_masked.mean()), float(ok.ssim.mean()),
            float(ok.ssim_bbox.mean()), float(ok.linear_psnr.mean()),
            float(ok.linear_ssim.mean()), df)


# --------------------------------------------------------------------------- the loop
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


def train_method(*, name, model, optimizer, budget, lr_fn, step_fn, recon_fn,
                 val_preps, val_matrix, run_dir, device, ds, rng=None, scaler=None,
                 extra_ckpt=None, wallclock_limit_h=None, log_every=50, resume=True,
                 log=print):
    """Train/fine-tune ONE method. Returns the selection dict.

    `step_fn(step) -> {'loss': float, ...}` owns the method-specific forward/backward.
    `recon_fn(gt, ret, R, family) -> reconstruction` is used ONLY for validation.
    """
    ckdir = os.path.join(run_dir, "checkpoints", name)
    logdir = os.path.join(run_dir, "logs")
    os.makedirs(ckdir, exist_ok=True)
    os.makedirs(logdir, exist_ok=True)
    hist_csv = os.path.join(logdir, f"train_history_{name}.csv")
    ck_csv = os.path.join(logdir, f"val_per_checkpoint_{name}.csv")

    hist, per_ckpt, lincache = [], [], {}
    start_step = 0
    best, best_step, stale = -np.inf, 0, 0
    t0 = time.time()
    prior_hours = 0.0
    stop_reason = "budget_exhausted"

    # ------------------------------------------------------------- resume
    if resume:
        done = sorted(glob.glob(os.path.join(ckdir, f"{name}_step*.pt")))
        if done:
            last = done[-1]
            ck = torch.load(last, map_location=device, weights_only=False)
            model.load_state_dict(ck["state_dict"])
            if ck.get("optimizer") is not None:
                try:
                    optimizer.load_state_dict(ck["optimizer"])
                except Exception as e:                       # pragma: no cover
                    log(f"[{name}] optimiser state not restorable ({e}); continuing")
            if scaler is not None and ck.get("scaler") is not None:
                scaler.load_state_dict(ck["scaler"])
            if rng is not None and ck.get("rng_state") is not None:
                st = ck["rng_state"]
                try:
                    rng.set_state(st)
                except (TypeError, ValueError):
                    rng.set_state((st[0], np.asarray(st[1], dtype=np.uint32),
                                   int(st[2]), int(st[3]), float(st[4])))
            start_step = int(ck["step"])
            best = float(ck.get("best", -np.inf))
            best_step = int(ck.get("best_step", 0))
            stale = int(ck.get("stale", 0))
            prior_hours = float(ck.get("elapsed_h", 0.0))
            hist = _read_csv_safe(hist_csv, "hist_csv")
            per_ckpt = _read_csv_safe(ck_csv, "ck_csv")
            log(f"[{name}] RESUMED from step {start_step} ({os.path.basename(last)}); "
                f"best {best:.4f} @ {best_step}, stale {stale}/{budget.patience}")

    def elapsed_h():
        return prior_hours + (time.time() - t0) / 3600.0

    def save(step, p, s, sb, lp, ls):
        path = os.path.join(ckdir, f"{name}_step{step:06d}.pt")
        torch.save(dict(state_dict=model.state_dict(),
                        optimizer=optimizer.state_dict() if optimizer else None,
                        scaler=scaler.state_dict() if scaler is not None else None,
                        rng_state=rng.get_state() if rng is not None else None,
                        step=int(step), best=float(best), best_step=int(best_step),
                        stale=int(stale), elapsed_h=elapsed_h(),
                        macro_psnr=p, macro_ssim=s, macro_ssim_bbox=sb,
                        linear_macro_psnr=lp, linear_macro_ssim=ls,
                        budget=budget.as_dict(), method=name, **(extra_ckpt or {})), path)
        return os.path.relpath(path, run_dir)

    def do_val(step):
        model.eval()
        p, s, sb, lp, ls, df = validate(recon_fn, val_preps, val_matrix, lincache, ds)
        model.train()
        rel = save(step, p, s, sb, lp, ls)
        per_ckpt.append(dict(step=int(step), epoch=int(step), path=rel, macro_psnr=p,
                             macro_ssim=s, macro_ssim_bbox=sb, linear_macro_psnr=lp,
                             linear_macro_ssim=ls,
                             gpu_peak_gb=(torch.cuda.max_memory_allocated() / 1e9
                                          if device == "cuda" else np.nan),
                             elapsed_h=elapsed_h()))
        df.assign(step=step).to_csv(
            os.path.join(logdir, f"val_detail_{name}_step{step:06d}.csv"), index=False)
        pd.DataFrame(per_ckpt).to_csv(ck_csv, index=False)
        pd.DataFrame(hist).to_csv(hist_csv, index=False)
        log(f"[{name}] step {step}/{budget.total_steps}  val PSNR {p:.4f} (lin {lp:.4f})  "
            f"SSIM {s:.4f} (lin {ls:.4f})  {elapsed_h():.2f} h")
        return p

    log(f"[{name}] budget {json.dumps(budget.as_dict())}  resume_from={start_step}")
    if start_step == 0 and not per_ckpt:
        do_val(0)                                 # the untrained reference point
    model.train()
    run_loss, n_acc = 0.0, 0
    last_validated_step = 0 if (start_step == 0 and not per_ckpt) else None

    for step in range(start_step + 1, budget.total_steps + 1):
        lr = float(lr_fn(step))
        for g in optimizer.param_groups:
            g["lr"] = lr
        terms = step_fn(step)
        run_loss += float(terms["loss"])
        n_acc += 1
        if step % log_every == 0:
            el = time.time() - t0
            done = step - start_step
            eta = el / max(1, done) * (budget.total_steps - step)
            log(f"[{name}] step {step}/{budget.total_steps} lr={lr:.2e} "
                f"loss={run_loss/max(1,n_acc):.5f} ({elapsed_h():.2f} h, "
                f"ETA {eta/3600:.2f} h)")
            hist.append(dict(step=step, lr=lr, train_loss=run_loss / max(1, n_acc),
                             elapsed_h=elapsed_h(),
                             **{k: v for k, v in terms.items() if k != "loss"}))
            run_loss, n_acc = 0.0, 0
        if step % budget.val_every == 0 or step == budget.total_steps:
            p = do_val(step)
            last_validated_step = step
            hist.append(dict(step=step, lr=lr, val_macro_psnr=p, elapsed_h=elapsed_h()))
            if p > best:
                best, best_step, stale = p, step, 0
            else:
                stale += 1
            if stale >= budget.patience:
                stop_reason = f"early_stop_patience_{budget.patience}"
                log(f"[{name}] EARLY STOP at step {step} (best {best:.4f} @ {best_step})")
                break
        if wallclock_limit_h and elapsed_h() > float(wallclock_limit_h):
            stop_reason = "wallclock_limit"
            log(f"[{name}] WALL-CLOCK LIMIT at step {step}")
            # Only validate if this step has NOT just been validated. The wall-clock check
            # sits directly after the scheduled validation, so when the limit trips on a
            # validation boundary -- which is exactly when it is most likely to trip, since
            # validation is what consumes the budget -- the unconditional call re-measured
            # the same checkpoint. ArSSR on OAIZIB paid 5.2 h for a duplicate of a number it
            # already had, and wrote a duplicate candidate row for that step.
            if last_validated_step != step:
                do_val(step)
                last_validated_step = step
            else:
                log(f"[{name}] step {step} was just validated; not re-measuring it")
            break

    pd.DataFrame(hist).to_csv(hist_csv, index=False)
    pd.DataFrame(per_ckpt).to_csv(ck_csv, index=False)
    seldf, sel = P.select_checkpoint(per_ckpt)
    seldf.to_csv(os.path.join(run_dir, "metrics", f"checkpoint_selection_{name}.csv"),
                 index=False)
    last_step = int(per_ckpt[-1]["step"])
    sel.update(method=name, stop_reason=stop_reason, stopped_at_step=last_step,
               total_steps_planned=budget.total_steps, training_hours=elapsed_h(),
               peak_gpu_gb=(torch.cuda.max_memory_allocated() / 1e9
                            if device == "cuda" else None),
               # "still improving" means the BEST validation score is the LAST one, i.e.
               # the curve had not turned over when training stopped. The extra clause
               # `last_step == budget.total_steps` that used to be here inverted the intent:
               # a run cut off by the wall-clock cap never reaches total_steps, so the flag
               # read False for exactly the truncated runs whose scores are a lower bound.
               # ArSSR on OAIZIB was the case that exposed it (best = last = step 7480 of a
               # planned 14960, PSNR rising 19.1075 -> 19.1758 into that checkpoint).
               still_improving_at_stop=bool(sel["selected_step"] == last_step),
               reached_full_step_budget=bool(last_step == budget.total_steps),
               budget=budget.as_dict(), **(extra_ckpt or {}))
    json.dump(sel, open(os.path.join(run_dir, "metrics", f"selected_{name}.json"), "w"),
              indent=2, default=str)
    log(f"[{name}] SELECTED step {sel['selected_step']} "
        f"val PSNR {sel['selected_macro_psnr']:.4f}  ({stop_reason})")
    return sel
