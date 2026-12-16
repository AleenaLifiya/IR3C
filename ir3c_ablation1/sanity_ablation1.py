"""
ir3c_ablation1/sanity_ablation1.py
=================================
The SS17 pre-training gate, run for EVERY interpolation before any full training starts:

  1 sparse input   2 x0   3 shape   4 orientation   5 intensity range
  6 known-slice preservation   7 forward pass through the SHARED random init
  8 output shape   9 loss   10 gradients   11 hard anchoring   12 tiny-subset overfit

Plus the zero-residual identity check (zero-init head => prediction == x0 exactly) and the
cross-variant x0 distinctness matrix, which is how the bilinear==linear identity gets on the
record instead of being a surprise in the results table.
"""
from __future__ import annotations
import numpy as np
import torch

import image_residual as IR
import ir2_components as C
from comparisons import protocol as P

from . import interpolants as ITP
from . import components_ablation1 as CA


def _rows(name, ok, detail, blocking=True, variant="-"):
    return dict(test=name, initial_interpolation=variant, pass_=bool(ok),
                blocking=bool(blocking), detail=str(detail)[:400])


def x0_distinctness(prep, cells, D):
    """max |x0_a - x0_b| on missing slices, for every pair of interpolations."""
    gt = prep["vol01"]
    out = []
    for (R, fam, ret) in cells:
        miss = np.asarray(sorted(P.missing_of(ret, D)), dtype=int)
        xs = {k: ITP.build_x0(gt, ret, k, D) for k in ITP.KINDS}
        for i, a in enumerate(ITP.KINDS):
            for b in ITP.KINDS[i + 1:]:
                out.append(dict(subject=prep["subject"], R=int(R), mask_family=fam,
                                a=a, b=b,
                                max_abs_diff=float(np.abs(xs[a][:, :, miss] - xs[b][:, :, miss]).max()),
                                mean_abs_diff=float(np.abs(xs[a][:, :, miss] - xs[b][:, :, miss]).mean())))
    return out


def per_variant_checks(model_factory, prep, cells, cfg, device, D):
    """Checks 1-11 plus the x0-identity check, for every interpolation."""
    rows = []
    gt = prep["vol01"]
    lam = float(cfg["lambda_structure"]); w_bg = float(cfg["w_background"])
    for kind in ITP.KINDS:
        model = model_factory()
        for (R, fam, ret) in cells:
            tag = f"R{R}/{fam}"
            known = np.asarray(sorted(int(r) for r in ret), dtype=int)
            miss = np.asarray(sorted(P.missing_of(ret, D)), dtype=int)

            # 1 sparse input
            xs = IR.inputs.sparse_volume(gt, ret, D)
            rows.append(_rows(f"sparse_input_zero_on_missing[{tag}]",
                              float(np.abs(xs[:, :, miss]).max()) == 0.0,
                              f"max|sparse[missing]| = {float(np.abs(xs[:, :, miss]).max()):.3e}",
                              variant=kind))
            # 2/3 x0 + shape
            x0 = ITP.build_x0(gt, ret, kind, D)
            rows.append(_rows(f"x0_shape[{tag}]", x0.shape == (P.IN_PLANE, P.IN_PLANE, D),
                              f"{x0.shape}", variant=kind))
            # 4 orientation: acquired slices are bit-equal to GT at the same z
            rows.append(_rows(f"x0_orientation_through_plane_axis2[{tag}]",
                              float(np.abs(x0[:, :, known] - gt[:, :, known]).max()) == 0.0,
                              "acquired slices bit-equal to GT at identical z indices",
                              variant=kind))
            # 5 intensity range
            rows.append(_rows(f"x0_range_in_0_1[{tag}]",
                              x0.min() >= 0.0 and x0.max() <= 1.0,
                              f"[{x0.min():.4f}, {x0.max():.4f}]", variant=kind))
            # 6 known-slice preservation
            e = float(np.abs(x0[:, :, known] - gt[:, :, known]).max())
            rows.append(_rows(f"x0_known_slice_preservation[{tag}]", e == 0.0,
                              f"max|x0[known]-gt[known]| = {e:.3e}", variant=kind))

            # 7/8 forward pass through the shared random init + output shape
            x, x0b, delta, _ = CA.reconstruct_x0(model, gt, ret, D, device, kind)
            rows.append(_rows(f"forward_output_shape[{tag}]",
                              x.shape == (P.IN_PLANE, P.IN_PLANE, D), f"{x.shape}", variant=kind))
            # zero-init head => prediction is x0 EXACTLY
            rows.append(_rows(f"zero_init_head_reproduces_x0[{tag}]",
                              float(np.abs(x - x0).max()) == 0.0,
                              f"max|x - x0| = {float(np.abs(x - x0).max()):.3e}", variant=kind))
            # 11 hard anchoring
            rows.append(_rows(f"hard_anchor_exact[{tag}]",
                              float(np.abs(x[:, :, known] - gt[:, :, known]).max()) == 0.0
                              and float(np.abs(delta[:, :, known]).max()) == 0.0,
                              "x[known]==gt[known] and delta[known]==0", variant=kind))

            # 9/10 loss + gradients (one training-shaped step, no optimiser step)
            pr = C.profiles_log(ret, D)
            x6, gt_c, lin_c, m_c, b_c = C.build_patch_ir2(gt, x0, pr, D, 0, 0,
                                                          int(cfg["patch_hw"][0]),
                                                          int(cfg["patch_hw"][1]))
            t = lambda a: torch.from_numpy(np.stack([a])).to(device)
            x6_t, gt_t, lin_t, m_t, b_t = t(x6), t(gt_c), t(lin_c), t(m_c), t(b_c)
            model.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(cfg["amp"])):
                xp, dl = C.forward_padded(model, x6_t, lin_t, m_t, clip=True)
                loss, terms = C.ir2_loss(xp.float(), dl.float(), gt_t, m_t, b_t, lam, w_bg)
            rows.append(_rows(f"loss_finite[{tag}]", bool(np.isfinite(terms["total"])),
                              f"total = {terms['total']:.6f}", variant=kind))
            loss.backward()
            gs = [p.grad for p in model.parameters() if p.grad is not None]
            gnorm = float(torch.sqrt(sum((g.float() ** 2).sum() for g in gs)))
            rows.append(_rows(f"gradients_finite_and_nonzero[{tag}]",
                              np.isfinite(gnorm) and gnorm > 0,
                              f"|grad| = {gnorm:.4e} over {len(gs)} tensors", variant=kind))
            del x6_t, gt_t, lin_t, m_t, b_t, xp, dl, loss
            if device == "cuda":
                torch.cuda.empty_cache()
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    return rows


def overfit_test(model_factory, preps, ret, cfg, device, D, steps=120, lr=1e-3,
                 min_trailing_drop=0.35):
    """Check 12: can each variant drive the loss down on a 2-volume subset?

    Identical step count, LR and mask for every interpolation, so the numbers are
    comparable; this is a plumbing test, not a result.
    """
    rows = []
    lam = float(cfg["lambda_structure"]); w_bg = float(cfg["w_background"])
    hp, wp = int(cfg["patch_hw"][0]), int(cfg["patch_hw"][1])
    for kind in ITP.KINDS:
        model = model_factory()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["amp"]))
        batches = []
        for prep in preps:
            gt = prep["vol01"]
            x0 = ITP.build_x0(gt, ret, kind, D)
            pr = C.profiles_log(ret, D)
            batches.append(C.build_patch_ir2(gt, x0, pr, D, 0, 0, hp, wp))
        first, last, series = None, None, []
        model.train()
        for s in range(steps):
            b = batches[s % len(batches)]
            t = lambda a: torch.from_numpy(np.stack([a])).to(device)
            x6_t, gt_t, lin_t, m_t, b_t = (t(b[0]), t(b[1]), t(b[2]), t(b[3]), t(b[4]))
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(cfg["amp"])):
                xp, dl = C.forward_padded(model, x6_t, lin_t, m_t, clip=True)
                loss, terms = C.ir2_loss(xp.float(), dl.float(), gt_t, m_t, b_t, lam, w_bg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            scaler.step(opt); scaler.update()
            series.append(terms["total"])
            if s == 0:
                first = terms["total"]
            last = terms["total"]
            del x6_t, gt_t, lin_t, m_t, b_t, xp, dl, loss
        # judged on 5-step trailing means, not single noisy steps, and the minimum must
        # land in the final third -- i.e. the loss is still going the right way at the end.
        k = max(5, steps // 10)
        a = float(np.mean(series[:k])); b = float(np.mean(series[-k:]))
        drop = (a - b) / max(1e-12, a)
        argmin_frac = float(np.argmin(series)) / max(1, len(series) - 1)
        ok = drop > min_trailing_drop and argmin_frac > 2.0 / 3.0
        rows.append(_rows("tiny_subset_overfit_loss_drop", ok,
                          f"loss {a:.5f} -> {b:.5f} ({100*drop:.1f}% drop on {k}-step "
                          f"trailing means; first step {first:.5f}, last {last:.5f}; argmin at "
                          f"{100*argmin_frac:.0f}% of the run) over {steps} steps on "
                          f"{len(preps)} volumes", variant=kind))
        rows.append(dict(test="_overfit_series", initial_interpolation=kind, pass_=True,
                         blocking=False, detail=",".join(f"{v:.5f}" for v in series)))
        del model, opt, scaler
        if device == "cuda":
            torch.cuda.empty_cache()
    return rows
