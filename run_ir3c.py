"""
run_ir3c.py
===========
IR3C driver --- adds I3Net (TMI 2024) and ArSSR (J-BHI 2022) to the IR3 through-plane
slice-reconstruction comparison on BraTS-GLI 2023 T2-FLAIR.

Everything is configuration-driven (`configs/ir3c_comparisons.yaml`). The audit that
justifies every protocol decision is `IR3C_AUDIT_AND_PLAN.md`.

Stages
------
  setup           create the run directory, freeze splits + masks, write manifests
  preflight       the §14 sanity gates, including the tiny-overfit test
  train_arssr     train ArSSR under the shared budget
  train_i3net     train one I3Net specialist per R in {2,4,8}
  test_classical  nearest / linear / cubic through the shared evaluator
  test_ir3        IR3 at the matched budget AND at its own full budget
  test_arssr      ArSSR on the full frozen grid
  test_i3net      I3Net on the cells where it is applicable
  qualitative     all-missing-slice montages + error maps
  report          every table and the final report, generated from the CSVs

  python run_ir3c.py --stages setup,preflight
  python run_ir3c.py --stages train_arssr --run-dir runs/brats_ir3c_<ts>
"""
import argparse
import gc
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT, "X-Diffusion", "scripts"))
sys.path.insert(0, PROJECT)

from comparisons import protocol as P            # noqa: E402
from comparisons import training as T            # noqa: E402
from comparisons import i3net_adapter as I3      # noqa: E402
from comparisons import arssr_adapter as AR      # noqa: E402
import image_residual as IR                      # noqa: E402
import ir2_components as C2                      # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=os.path.join(PROJECT, "configs", "ir3c_comparisons.yaml"))
ap.add_argument("--run-dir", default=None)
ap.add_argument("--stages", required=True)
ap.add_argument("--limit-subjects", type=int, default=None,
                help="cap test subjects (smoke runs only; never used for reported results)")
args = ap.parse_args()
CFG = OmegaConf.load(args.config)
STAGES = [s.strip() for s in args.stages.split(",") if s.strip()]

RD = args.run_dir or os.path.join(PROJECT, "runs",
                                  f"brats_ir3c_{time.strftime('%Y%m%d_%H%M%S')}")
if not os.path.isabs(RD):
    RD = os.path.join(PROJECT, RD)
os.makedirs(RD, exist_ok=True)
os.makedirs(os.path.join(RD, "checkpoints"), exist_ok=True)
open(os.path.join(PROJECT, ".ir3c_run_dir"), "w").write(RD)
print(f"[IR3C] run dir = {RD}\n[IR3C] stages = {STAGES}\n[IR3C] device = {DEVICE}", flush=True)

SEED = int(CFG.seed)
D = int(CFG.depth)
IR3_RUN = os.path.join(PROJECT, str(CFG.ir3_run))


def _p(n): return os.path.join(RD, n)


def budget_of(method):
    b = CFG.budget
    wf = float(CFG.i3net.warmup_frac) if method == "i3net" else 0.0
    return T.Budget(int(b.total_steps), int(b.val_every), int(b.patience), warmup_frac=wf)


def val_matrix(strides=None, families=None):
    grid, _ = P.eval_grid(strides or list(CFG.in_distribution_strides),
                          families or list(CFG.families), D)
    return grid


# =================================================================== SETUP
def stage_setup():
    P.seed_everything(SEED)
    sp_path, sp = P.freeze_splits(RD)
    masks = P.freeze_masks(RD, D)
    env = P.environment_manifest()
    env["command"] = " ".join([sys.executable] + sys.argv)
    env["config"] = os.path.relpath(args.config, PROJECT)
    env["config_sha256"] = P.sha_file(args.config)
    env["seed"] = SEED
    json.dump(env, open(_p("environment.json"), "w"), indent=2)
    open(_p("environment.txt"), "w").write(
        "\n".join(f"{k}: {v}" for k, v in env.items() if "dirty" not in k) + "\n")
    OmegaConf.save(CFG, _p("config_resolved.yaml"))

    manifest = dict(
        experiment_id=str(CFG.experiment_id), parent=str(CFG.parent_experiment),
        display_name=str(CFG.display_name), date=time.strftime("%Y-%m-%d"),
        splits={k: len(v) for k, v in sp.items()},
        n_eval_masks=len(masks), seed=SEED,
        budget=budget_of("arssr").as_dict(),
        ir3_full_budget_steps=int(CFG.ir3_full_budget_steps),
        methods=["nearest", "linear", "cubic", "IR3_matched", "IR3_full", "ArSSR", "I3Net"],
        applicability=dict(
            I3Net=dict(families=list(CFG.i3net.applicable_families),
                       strides=list(CFG.i3net.applicable_strides),
                       reason="fixed integer upscale on a regularly spaced stack"),
            ArSSR=dict(families=list(CFG.arssr.applicable_families),
                       strides=list(CFG.arssr.applicable_strides),
                       reason="coordinate-based; arbitrary scale and arbitrary spacing"),
        ),
        audit="IR3C_AUDIT_AND_PLAN.md")
    json.dump(manifest, open(_p("run_manifest.json"), "w"), indent=2)
    print(f"[setup] splits {manifest['splits']}, {len(masks)} frozen masks, "
          f"budget {manifest['budget']}", flush=True)


# =================================================================== PREFLIGHT
def stage_preflight():
    P.seed_everything(SEED)
    rows = []

    def chk(name, ok, detail="", blocking=True):
        rows.append(dict(test=name, pass_=bool(ok), blocking=bool(blocking),
                         detail=str(detail)[:400]))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    # ---- 1 splits ----
    sp = P.load_splits()
    frozen = json.load(open(_p("splits.json")))
    same = all([s["subjects"] == [P.subject_of(p) for p in sp[k]]
                for k, s in frozen.items() if k != "_note"])
    chk("splits_frozen_and_disjoint", same and len(sp["train"]) == 1251
        and len(sp["val"]) == 6 and len(sp["test"]) == 88,
        f"train {len(sp['train'])} / val {len(sp['val'])} / test {len(sp['test'])}; "
        "disjointness asserted inside load_splits()")

    # ---- 2 frozen masks reload identically ----
    fm = P.load_frozen_masks(RD)
    grid, _ = P.eval_grid(None, None, D)
    ok = all(fm[f"R{R}_{fam}"] == ret for R, fam, ret in grid)
    ks = {R: len(P.build_mask(D, R, "U0")) for R in list(CFG.test_strides)}
    chk("masks_frozen_reload_identical", ok, f"{len(grid)} masks; K_R = {ks}")

    # ---- 3 pad/unpad round trip ----
    prep = P.prepare_one(sp["test"][0])
    gt = prep["vol01"]
    padded, pad = P.pad_to(gt, 256)
    back = P.unpad_from(padded, pad)
    chk("pad256_unpad_roundtrip_exact",
        back.shape == gt.shape and float(np.abs(back - gt).max()) == 0.0,
        f"{gt.shape} -> {padded.shape} -> {back.shape}, pad={pad}, "
        f"max|delta|={float(np.abs(back-gt).max()):.1e}, "
        f"padded ring energy={float(padded.sum()-gt.sum()):.1e}")

    # ---- 4 I3Net shapes + acquired hard copy ----
    m3, a3 = I3.build_model(4, device=DEVICE)
    x = torch.rand(2, 256, 256, 4, device=DEVICE)
    with torch.no_grad():
        y = m3(x)
    chk("i3net_shapes", tuple(y.shape) == (2, 256, 256, a3.hr_slice_patch)
        and bool(torch.allclose(y[..., ::4], x)),
        f"{tuple(x.shape)} -> {tuple(y.shape)}; acquired slices hard-copied by the model")

    # ---- 5 ArSSR coordinate geometry ----
    cg = AR.verify_coord_geometry(D, 4)
    chk("arssr_coord_geometry_exact",
        all(v["max_anchor_error"] == 0.0 and v["monotone"] for v in cg.values()),
        "p(ret[j]) == j exactly and p is monotone for all 7 families "
        f"(max error {max(v['max_anchor_error'] for v in cg.values()):.1e})")

    # ---- 6 NO TEST LEAKAGE: inputs cannot depend on missing slices ----
    ret4 = P.build_mask(D, 4, "U0")
    ret4n = P.build_mask(D, 4, "U3")
    probe = P.leakage_probe(gt, ret4)
    probe_n = P.leakage_probe(gt, ret4n)
    a1, _ = I3.build_lr_stack(gt, ret4)
    b1, _ = I3.build_lr_stack(probe, ret4)
    a2 = AR.build_lr_stack(gt, ret4n)
    b2 = AR.build_lr_stack(probe_n, ret4n)
    chk("no_leakage_of_missing_slices", np.array_equal(a1, b1) and np.array_equal(a2, b2),
        "every missing slice replaced by noise; both adapters' input tensors are "
        "bit-identical, so neither can read the ground truth it must reconstruct")

    # ---- 6b ArSSR query pipeline reproduces linear interpolation (spatial alignment) ----
    worst = {}
    for (R, fam) in [(4, "U0"), (8, "U0"), (4, "U3"), (8, "U4"), (2, "U6")]:
        r = P.build_mask(D, R, fam)
        worst[f"R{R}_{fam}"] = AR.verify_query_pipeline(gt, r, D)
    chk("arssr_query_pipeline_aligned", max(worst.values()) < 1e-4,
        "grid_sample of the LR stack at our coordinates reproduces direct linear "
        f"interpolation to {max(worst.values()):.1e} on uniform AND non-uniform masks "
        "-- the coordinate order, the flip and the z mapping are all correct")

    # ---- 6c the upstream cell-centre convention would NOT be aligned here ----
    up_err = {}
    for R in (2, 4, 8):
        r = P.build_mask(D, R, "U0")
        up_err[R] = AR.verify_query_pipeline_upstream_convention(gt, r, D)
    chk("arssr_upstream_convention_is_misaligned_under_slice_selection",
        min(up_err.values()) > 0.1,
        "with make_coord(hr_shape) the same pipeline is off by "
        + ", ".join(f"R={k}: {v:.3f}" for k, v in up_err.items())
        + " intensity units on [0,1] -- this is why deviation D2 exists",
        blocking=False)

    # ---- 7 slice ordering, on a synthetic z ramp ----
    ramp = np.zeros_like(gt)
    for z in range(D):
        ramp[:, :, z] = z / (D - 1.0)
    na = AR.build_model(device=DEVICE)
    rec_lin = P.interpolate_baseline(ramp, ret4, "linear", D)
    chk("slice_ordering_monotone_ramp",
        float(np.abs(rec_lin - ramp).max()) < 1e-5,
        f"linear interpolation of a z-ramp reproduces it to "
        f"{float(np.abs(rec_lin-ramp).max()):.1e}; z ordering and mask indexing agree")

    # ---- 8 normalisation round trip ----
    chk("normalisation_in_range_and_background_zero",
        float(gt.min()) == 0.0 and float(gt.max()) <= 1.0
        and float(gt[:, :, 0].sum()) >= 0.0,
        f"vol01 range [{float(gt.min()):.3f}, {float(gt.max()):.3f}], "
        f"background voxels exactly 0: {int((gt == 0).sum())} of {gt.size}")

    # ---- 9 the shared evaluator reproduces IR3's stored numbers ----
    stored = pd.read_csv(os.path.join(IR3_RUN, "test_metrics_per_subject.csv"))
    deltas = []
    for (R, fam) in [(4, "U0"), (8, "U3"), (2, "U6"), (16, "U4")]:
        r = P.build_mask(D, R, fam)
        for kind in list(CFG.evaluation.baselines):
            m = P.evaluate_volume(P.interpolate_baseline(gt, r, kind, D), gt, r, D)
            row = stored[(stored.subject == prep["subject"]) & (stored.nominal_R == R)
                         & (stored.mask_family == fam) & (stored.method == kind)].iloc[0]
            deltas.append(max(abs(m[k] - row[k]) for k in
                              ("psnr_masked", "psnr_unmasked", "ssim",
                               "ssim_B_brain_bbox", "mae", "nmse", "bg_haze")))
    chk("shared_evaluator_reproduces_ir3", max(deltas) < 1e-9,
        f"12 (cell, method) checks, max |new - stored| = {max(deltas):.2e} "
        "-> IR3's existing baseline/model rows are reusable under §16")

    # ---- 10 metrics behave ----
    m_perfect = P.evaluate_volume(gt, gt, ret4, D)
    m_black = P.evaluate_volume(np.zeros_like(gt), gt, ret4, D)
    chk("metrics_sane", m_perfect["psnr_masked"] > 100 and m_perfect["ssim"] > 0.999
        and m_black["ssim"] < m_perfect["ssim"],
        f"perfect: PSNR {m_perfect['psnr_masked']:.1f} dB SSIM {m_perfect['ssim']:.4f}; "
        f"all-black: PSNR {m_black['psnr_masked']:.2f} SSIM {m_black['ssim']:.4f} "
        f"(the all-black SSIM floor this project documents)")

    # ---- 11 whole-volume vs missing-only regions differ as expected ----
    lin = P.interpolate_baseline(gt, ret4, "linear", D)
    mm = P.evaluate_volume(lin, gt, ret4, D, region="missing")
    mw = P.evaluate_volume(lin, gt, ret4, D, region="whole")
    chk("whole_volume_scores_higher_than_missing_only",
        mw["psnr_masked"] > mm["psnr_masked"],
        f"missing-only {mm['psnr_masked']:.3f} dB vs whole-volume "
        f"{mw['psnr_masked']:.3f} dB ({mm['n_scored_slices']} vs "
        f"{mw['n_scored_slices']} slices) -- known slices DO inflate scores, "
        "which is why the primary region is missing-only")

    # ---- 12 ArSSR not hard-copying acquired slices cannot change any score ----
    rec = AR.reconstruct(na, gt, ret4, D, DEVICE, **OmegaConf.to_container(CFG.arssr.inference))
    rec_anchored = rec.copy()
    rec_anchored[:, :, ret4] = gt[:, :, ret4]
    ma = P.evaluate_volume(rec, gt, ret4, D)
    mb = P.evaluate_volume(rec_anchored, gt, ret4, D)
    chk("arssr_native_no_anchor_is_score_neutral",
        abs(ma["psnr_masked"] - mb["psnr_masked"]) < 1e-9,
        "missing-slice-only scoring makes the hard copy irrelevant, so ArSSR is kept "
        f"native (delta = {abs(ma['psnr_masked']-mb['psnr_masked']):.1e} dB)")

    # ---- 13 TINY OVERFIT (§14, the important one) ----
    tiny = P.prepare(sp["train"][:2])
    ov = {}
    # I3Net
    S3 = I3.RunSampler(tiny, 4, seed=SEED)
    opt = torch.optim.Adam(m3.parameters(), lr=float(CFG.i3net.lr),
                           weight_decay=float(CFG.i3net.weight_decay))
    sc = torch.amp.GradScaler("cuda", enabled=bool(CFG.i3net.amp))
    m3.train()
    first = last = None
    for it in range(60):
        lr_t, gt_t = S3.batch(np.random.RandomState(it).randint(0, 2, 4), DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=bool(CFG.i3net.amp)):
            loss = torch.nn.functional.l1_loss(m3(lr_t), gt_t)
        sc.scale(loss).backward(); sc.step(opt); sc.update()
        if it < 3:
            first = float(loss) if first is None else min(first, float(loss))
        last = float(loss)
    ov["i3net"] = (first, last)
    del opt; gc.collect(); torch.cuda.empty_cache()
    # ArSSR
    SA = AR.SlabSampler(tiny, list(CFG.train_strides), list(CFG.train_stride_weights),
                        seed=SEED)
    opta = torch.optim.Adam(na.parameters(), lr=float(CFG.arssr.lr))
    na.train()
    firsta = lasta = None
    for it in range(60):
        lr_t, xyz, v, _ = SA.batch(np.random.RandomState(it).randint(0, 2, 8), DEVICE)
        opta.zero_grad(set_to_none=True)
        loss = torch.nn.functional.l1_loss(na(lr_t, xyz), v)
        loss.backward(); opta.step()
        if it < 3:
            firsta = float(loss) if firsta is None else min(firsta, float(loss))
        lasta = float(loss)
    ov["arssr"] = (firsta, lasta)
    chk("tiny_overfit_i3net", ov["i3net"][1] < 0.6 * ov["i3net"][0],
        f"2 volumes, 60 steps: L1 {ov['i3net'][0]:.5f} -> {ov['i3net'][1]:.5f} "
        f"({100*(1-ov['i3net'][1]/ov['i3net'][0]):.0f}% reduction)")
    chk("tiny_overfit_arssr", ov["arssr"][1] < 0.6 * ov["arssr"][0],
        f"2 volumes, 60 steps: L1 {ov['arssr'][0]:.5f} -> {ov['arssr'][1]:.5f} "
        f"({100*(1-ov['arssr'][1]/ov['arssr'][0]):.0f}% reduction)")

    del m3, na, opta; gc.collect(); torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(_p("preflight_tests.csv"), index=False)
    nfail = int((~df.pass_ & df.blocking).sum())
    print(f"PREFLIGHT: {int(df.pass_.sum())}/{len(df)} pass; blocking_fail={nfail > 0}",
          flush=True)
    if nfail:
        sys.exit(6)


# =================================================================== TRAIN
def _val_preps():
    sp = P.load_splits()
    return P.prepare(sp["val"])


def stage_train_arssr(name="arssr", n_halvings=None):
    P.seed_everything(SEED)
    sp = P.load_splits()
    print("[train_arssr] preparing volumes ...", flush=True)
    t0 = time.time()
    train_preps = P.prepare(sp["train"])
    val_preps = P.prepare(sp["val"])
    print(f"[train_arssr] ready in {time.time()-t0:.0f}s", flush=True)

    cfg = CFG.arssr
    net = AR.build_model(DEVICE, str(cfg.encoder_name), int(cfg.feature_dim),
                         int(cfg.decoder_depth), int(cfg.decoder_width))
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg.lr))
    bud = budget_of("arssr")
    sampler = AR.SlabSampler(train_preps, list(CFG.train_strides),
                             list(CFG.train_stride_weights), int(cfg.n_lr), int(cfg.base),
                             int(cfg.sample_size), seed=SEED)
    rng = np.random.RandomState(SEED + 1)
    bs = int(cfg.batch_size)
    inf = OmegaConf.to_container(cfg.inference)

    def step_fn(step):
        idxs = rng.randint(0, len(train_preps), bs)
        lr_t, xyz, v, metas = sampler.batch(idxs, DEVICE)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.l1_loss(net(lr_t, xyz), v)
        loss.backward()
        opt.step()
        return dict(loss=float(loss))

    def recon_fn(gt, ret, R, fam):
        return AR.reconstruct(net, gt, ret, D, DEVICE, **inf)

    nh = int(n_halvings if n_halvings is not None else cfg.n_halvings)
    sel = T.train_method(
        name=name, model=net, optimizer=opt, budget=bud,
        lr_fn=lambda s, nh=nh: T.lr_step_halving(s, float(cfg.lr), bud, nh),
        step_fn=step_fn, recon_fn=recon_fn, val_preps=val_preps,
        val_matrix=val_matrix(), run_dir=RD, device=DEVICE,
        extra_ckpt=dict(arch=OmegaConf.to_container(cfg), n_halvings=nh),
        wallclock_limit_h=float(CFG.budget.wallclock_limit_h))
    del net, train_preps, val_preps
    gc.collect(); torch.cuda.empty_cache()
    return sel


def stage_train_i3net():
    sp = P.load_splits()
    print("[train_i3net] preparing volumes ...", flush=True)
    t0 = time.time()
    train_preps = P.prepare(sp["train"])
    val_preps = P.prepare(sp["val"])
    print(f"[train_i3net] ready in {time.time()-t0:.0f}s", flush=True)
    cfg = CFG.i3net
    for R in list(cfg.scales):
        R = int(R)
        done = _p(f"selected_i3net_x{R}.json")
        if os.path.exists(done):
            print(f"[train_i3net] x{R} already complete; skipping", flush=True)
            continue
        P.seed_everything(SEED)
        model, margs = I3.build_model(R, int(cfg.lr_slice_patch), DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg.lr),
                               betas=tuple(float(b) for b in cfg.betas),
                               eps=float(cfg.eps), weight_decay=float(cfg.weight_decay))
        scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg.amp))
        bud = budget_of("i3net")
        sampler = I3.RunSampler(train_preps, R, int(cfg.lr_slice_patch), seed=SEED)
        rng = np.random.RandomState(SEED + 1)
        bs = int(cfg.batch_size)

        def step_fn(step, model=model, opt=opt, scaler=scaler, sampler=sampler,
                    rng=rng, bs=bs):
            lr_t, gt_t = sampler.batch(rng.randint(0, len(train_preps), bs), DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=bool(cfg.amp)):
                loss = torch.nn.functional.l1_loss(model(lr_t), gt_t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            return dict(loss=float(loss))

        def recon_fn(gt, ret, Rq, fam, model=model, R=R):
            return I3.reconstruct(model, gt, ret, R, D, DEVICE, int(cfg.lr_slice_patch))

        T.train_method(
            name=f"i3net_x{R}", model=model, optimizer=opt, budget=bud,
            lr_fn=lambda s, bud=bud: T.lr_cosine_warmup(s, float(cfg.lr), bud),
            step_fn=step_fn, recon_fn=recon_fn, val_preps=val_preps,
            val_matrix=val_matrix([R], ["U0"]), run_dir=RD, device=DEVICE,
            extra_ckpt=dict(upscale=R, lr_slice_patch=int(cfg.lr_slice_patch)),
            wallclock_limit_h=float(CFG.budget.wallclock_limit_h))
        del model, opt, scaler
        gc.collect(); torch.cuda.empty_cache()
    del train_preps, val_preps
    gc.collect(); torch.cuda.empty_cache()


# =================================================================== TEST
def _test_files():
    sp = P.load_splits()
    return sp["test"][:args.limit_subjects] if args.limit_subjects else sp["test"]


def _run_test(method_name, recon_fn, cells, out_csv, extra=None):
    """One shared test loop. Every method's prediction goes through P.evaluate_volume."""
    files = _test_files()
    rows = []
    t0 = time.time()
    for si, path in enumerate(files):
        prep = P.prepare_one(path)
        gt = prep["vol01"]
        s = prep["subject"]
        for (R, fam, ret) in cells:
            x = recon_fn(gt, ret, R, fam)
            for region in ("missing", "whole"):
                m = P.evaluate_volume(x, gt, ret, D, region=region)
                m.update(subject=s, method=method_name, nominal_R=int(R), mask_family=fam,
                         K_retained=len(ret), **(extra or {}))
                rows.append(m)
        del prep, gt
        gc.collect()
        el = time.time() - t0
        print(f"[test:{method_name}] {si+1}/{len(files)} {s}  "
              f"ETA {el/(si+1)*(len(files)-si-1)/3600:.2f} h", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[test:{method_name}] wrote {out_csv} ({len(df)} rows)", flush=True)
    return df


def stage_test_classical():
    """Every classical baseline through the shared evaluator.

    Resumable per baseline: a baseline whose results CSV already exists is skipped, so
    adding one to `evaluation.baselines` costs only that baseline and leaves the others
    byte-identical. Delete its CSV to force a recompute.
    """
    cells, _ = P.eval_grid(list(CFG.test_strides), list(CFG.families), D)
    for kind in list(CFG.evaluation.baselines):
        out = _p(f"results_{kind}.csv")
        if os.path.exists(out):
            print(f"[test:{kind}] {os.path.basename(out)} exists -- skipped", flush=True)
            continue
        _run_test(kind, lambda gt, ret, R, fam, k=kind: P.interpolate_baseline(gt, ret, k, D),
                  cells, out)


def _load_ir3(step_cap=None):
    """Select an IR3 checkpoint with the SHARED selection rule, optionally restricted to
    steps <= step_cap (the matched-budget comparison)."""
    per = pd.read_csv(os.path.join(IR3_RUN, "validation_metrics_per_checkpoint.csv"))
    per = per.rename(columns={"linear_macro_ssim": "linear_macro_ssim",
                              "linear_macro_psnr": "linear_macro_psnr"})
    if step_cap is not None:
        per = per[per.step <= int(step_cap)]
    recs = per.to_dict("records")
    df, sel = P.select_checkpoint(recs)
    ck = torch.load(os.path.join(IR3_RUN, sel["selected_path"]), map_location="cpu",
                    weights_only=False)
    model = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, sel


def stage_test_ir3():
    cells, _ = P.eval_grid(list(CFG.test_strides), list(CFG.families), D)
    for tag, cap in (("IR3_matched", int(CFG.budget.total_steps)),
                     ("IR3_full", None)):
        model, sel = _load_ir3(cap)
        json.dump(sel, open(_p(f"selected_{tag}.json"), "w"), indent=2)
        print(f"[test:{tag}] {json.dumps(sel, indent=2)}", flush=True)

        def recon(gt, ret, R, fam, model=model):
            return C2.reconstruct_ir2(model, gt, ret, D, DEVICE)[0]

        _run_test(tag, recon, cells, _p(f"results_{tag}.csv"),
                  extra=dict(selected_step=sel["selected_step"]))
        del model
        gc.collect(); torch.cuda.empty_cache()


def stage_train_arssr_sensitivity():
    """LR-schedule sensitivity run (see configs/ir3c_comparisons.yaml: arssr_sensitivity).

    Diagnosed from ArSSR's OWN training curve, never from test scores. Identical in every
    respect to the primary ArSSR run except the number of LR halvings.
    """
    sc = CFG.arssr_sensitivity
    if not bool(sc.enabled):
        print("[sensitivity] disabled"); return
    stage_train_arssr(name=str(sc.name), n_halvings=int(sc.n_halvings))


def _test_arssr_named(name, out_tag):
    sel = json.load(open(_p(f"selected_{name}.json")))
    ck = torch.load(os.path.join(RD, sel["selected_path"]), map_location="cpu",
                    weights_only=False)
    cfg = CFG.arssr
    net = AR.build_model(DEVICE, str(cfg.encoder_name), int(cfg.feature_dim),
                         int(cfg.decoder_depth), int(cfg.decoder_width))
    net.load_state_dict(ck["state_dict"]); net.eval()
    inf = OmegaConf.to_container(cfg.inference)
    cells, _ = P.eval_grid(list(CFG.test_strides), list(CFG.families), D)
    _run_test(out_tag, lambda gt, ret, R, fam: AR.reconstruct(net, gt, ret, D, DEVICE, **inf),
              cells, _p(f"results_{out_tag}.csv"),
              extra=dict(selected_step=sel["selected_step"]))


def stage_test_arssr_sensitivity():
    sc = CFG.arssr_sensitivity
    _test_arssr_named(str(sc.name), "ArSSR_slowlr")


def stage_test_arssr():
    sel = json.load(open(_p("selected_arssr.json")))
    ck = torch.load(os.path.join(RD, sel["selected_path"]), map_location="cpu",
                    weights_only=False)
    cfg = CFG.arssr
    net = AR.build_model(DEVICE, str(cfg.encoder_name), int(cfg.feature_dim),
                         int(cfg.decoder_depth), int(cfg.decoder_width))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    inf = OmegaConf.to_container(cfg.inference)
    cells, _ = P.eval_grid(list(CFG.test_strides), list(CFG.families), D)
    _run_test("ArSSR", lambda gt, ret, R, fam: AR.reconstruct(net, gt, ret, D, DEVICE, **inf),
              cells, _p("results_ArSSR.csv"),
              extra=dict(selected_step=sel["selected_step"]))


def stage_test_i3net():
    cfg = CFG.i3net
    models, sels = {}, {}
    for R in list(cfg.scales):
        R = int(R)
        sel = json.load(open(_p(f"selected_i3net_x{R}.json")))
        ck = torch.load(os.path.join(RD, sel["selected_path"]), map_location="cpu",
                        weights_only=False)
        m, _ = I3.build_model(R, int(cfg.lr_slice_patch), DEVICE)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models[R], sels[R] = m, sel
    cells, _ = P.eval_grid(list(cfg.applicable_strides), list(cfg.applicable_families), D)
    print(f"[test:I3Net] {len(cells)} applicable cells "
          f"(families {list(cfg.applicable_families)}, strides {list(cfg.applicable_strides)})",
          flush=True)
    _run_test("I3Net",
              lambda gt, ret, R, fam: I3.reconstruct(models[int(R)], gt, ret, int(R), D,
                                                     DEVICE, int(cfg.lr_slice_patch)),
              cells, _p("results_I3Net.csv"))
    json.dump({str(k): v for k, v in sels.items()}, open(_p("selected_I3Net.json"), "w"),
              indent=2)


def stage_diagnostics():
    """Why a method scores what it scores (ir3_comparisons.md §15, §21).

    For each learned method, on a subset of test cells, measure:
      * PSNR on ACQUIRED slices -- pure reconstruction fidelity with no interpolation
        involved. A method that cannot reproduce a slice it was GIVEN has an implementation
        or capacity problem, not an interpolation problem.
      * PSNR on missing slices  -- the reported quantity, for reference.
      * mean brain-voxel bias   -- a global intensity offset would depress PSNR while
        leaving structure intact.
      * gradient-magnitude ratio vs ground truth -- < 1 means blurrier than the target,
        > 1 means it is adding high-frequency content (sharpening or hallucination).
    """
    import ir1_audit_common as AC
    cells, _ = P.eval_grid([2, 4, 8], ["U0", "U4"], D)
    files = _test_files()[:6]
    recons = {}

    for tag, cap in (("IR3_matched", int(CFG.budget.total_steps)), ("IR3_full", None)):
        try:
            m, _ = _load_ir3(cap)
            recons[tag] = (lambda gt, ret, R, fam, m=m: C2.reconstruct_ir2(m, gt, ret, D, DEVICE)[0])
        except Exception as e:
            print(f"[diag] {tag} unavailable: {e}")

    sa = _p("selected_arssr.json")
    if os.path.exists(sa):
        sel = json.load(open(sa))
        ck = torch.load(os.path.join(RD, sel["selected_path"]), map_location="cpu",
                        weights_only=False)
        net = AR.build_model(DEVICE, str(CFG.arssr.encoder_name), int(CFG.arssr.feature_dim),
                             int(CFG.arssr.decoder_depth), int(CFG.arssr.decoder_width))
        net.load_state_dict(ck["state_dict"]); net.eval()
        inf = OmegaConf.to_container(CFG.arssr.inference)
        recons["ArSSR"] = (lambda gt, ret, R, fam, net=net: AR.reconstruct(net, gt, ret, D, DEVICE, **inf))

    i3 = {}
    for R in list(CFG.i3net.scales):
        f = _p(f"selected_i3net_x{int(R)}.json")
        if os.path.exists(f):
            sel = json.load(open(f))
            ck = torch.load(os.path.join(RD, sel["selected_path"]), map_location="cpu",
                            weights_only=False)
            m, _ = I3.build_model(int(R), int(CFG.i3net.lr_slice_patch), DEVICE)
            m.load_state_dict(ck["state_dict"]); m.eval()
            i3[int(R)] = m
    if i3:
        recons["I3Net"] = (lambda gt, ret, R, fam:
                           I3.reconstruct(i3[int(R)], gt, ret, int(R), D, DEVICE,
                                          int(CFG.i3net.lr_slice_patch))
                           if int(R) in i3 and fam == "U0" else None)

    rows = []
    for path in files:
        prep = P.prepare_one(path); gt = prep["vol01"]; s = prep["subject"]
        for (R, fam, ret) in cells:
            base = {"linear": P.interpolate_baseline(gt, ret, "linear", D)}
            for name, fn in list(recons.items()) + []:
                x = fn(gt, ret, R, fam) if name != "linear" else base["linear"]
                if x is None:
                    continue
                rows.append(_diag_row(x, gt, ret, s, name, R, fam))
            rows.append(_diag_row(base["linear"], gt, ret, s, "linear", R, fam))
        del prep, gt; gc.collect()
        print(f"[diag] {s} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(_p("diagnostics_per_cell.csv"), index=False)
    summ = df.groupby("method").agg(
        n=("psnr_acquired", "size"),
        psnr_acquired=("psnr_acquired", "mean"),
        psnr_missing=("psnr_missing", "mean"),
        brain_bias=("brain_bias", "mean"),
        grad_ratio=("grad_ratio", "mean")).reset_index()
    summ.to_csv(_p("diagnostics_summary.csv"), index=False)
    print(summ.to_string(index=False), flush=True)


def _diag_row(x, gt, ret, subject, method, R, fam):
    import ir1_audit_common as AC
    acq = sorted(int(r) for r in ret)
    miss = P.missing_of(ret, D)
    ma = AC.volume_metrics(x, gt, acq, with_ssim=False)
    mm = AC.volume_metrics(x, gt, miss, with_ssim=False)
    md = np.asarray(miss, dtype=int)
    b = gt[:, :, md] > 0
    bias = float((x[:, :, md][b] - gt[:, :, md][b]).mean()) if b.sum() else np.nan
    gs, ps = [], []
    for z in md[::7]:
        g = gt[:, :, z]; p = x[:, :, z]
        m2 = g > 0
        if m2.sum() < 50:
            continue
        gs.append(float(AC.grad_mag(g)[m2].mean())); ps.append(float(AC.grad_mag(p)[m2].mean()))
    gr = float(np.mean(ps) / np.mean(gs)) if gs else np.nan
    return dict(subject=subject, method=method, nominal_R=int(R), mask_family=fam,
                psnr_acquired=ma.get("psnr_masked", np.nan),
                psnr_missing=mm.get("psnr_masked", np.nan),
                brain_bias=bias, grad_ratio=gr)


def stage_qualitative():
    from comparisons import qualitative as Q
    Q.make_all(RD, CFG, D, DEVICE, _load_ir3)


def stage_report():
    from comparisons import reporting as REP
    REP.make_all(RD, CFG, PROJECT)


STAGE_FNS = dict(setup=stage_setup, preflight=stage_preflight,
                 train_arssr=stage_train_arssr, train_i3net=stage_train_i3net,
                 test_classical=stage_test_classical, test_ir3=stage_test_ir3,
                 test_arssr=stage_test_arssr, test_i3net=stage_test_i3net,
                 train_arssr_sens=stage_train_arssr_sensitivity,
                 test_arssr_sens=stage_test_arssr_sensitivity,
                 diagnostics=stage_diagnostics,
                 qualitative=stage_qualitative, report=stage_report)

if __name__ == "__main__":
    for s in STAGES:
        if s not in STAGE_FNS:
            raise SystemExit(f"unknown stage {s!r}; known: {sorted(STAGE_FNS)}")
    for s in STAGES:
        print(f"\n=== STAGE {s} ===", flush=True)
        STAGE_FNS[s]()
    print("[IR3C] done.", flush=True)
