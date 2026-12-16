#!/usr/bin/env python
"""
IR3C_experiments_V2 / Stage 2 -- fine-tune I3Net, ArSSR (slow decay), DCSRN and SAINT on
OAIZIB and IXI-tiny, under the protocol the corresponding IR3C transfer run used.

    python run_stage2.py --dataset IXI    --stages setup,preflight,smoke
    python run_stage2.py --dataset IXI    --model DCSRN --scale 4 --stages train
    python run_stage2.py --dataset OAIZIB --stages test,aggregate

Stages
------
  setup       directories, resolved config, provenance, initialisation manifest
  preflight   blocking gates: checkpoints load, splits/masks are the frozen ones, the
              model input provably cannot see a missing slice, geometry is handled
  smoke       per-model end-to-end rehearsal: data loading, tensor shapes, checkpoint
              loading, forward, loss, reconstruction, plus a measured cost estimate
  train       ONE model (resumable from its latest V2 checkpoint)
  test        the selected checkpoints on the untouched target test set
  aggregate   per-volume CSV, aggregate tables (with NMSE), paired statistics
  qualitative representative NIfTI reconstructions + error-map data

Every training decision is frozen before `test` reads the test split for the first time.
"""
from __future__ import annotations
import argparse
import gc
import glob
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
sys.path.insert(0, V2)

from ir3c_v2 import masterlog as ML                                    # noqa: E402
from ir3c_v2 import datasets_v2 as DSV                                 # noqa: E402
from ir3c_v2 import baselines_v2 as BV                                 # noqa: E402
from ir3c_v2 import trainer_v2 as TV                                   # noqa: E402
from ir3c_v2 import model_specs as MS                                  # noqa: E402
from ir3c_v2.v2paths import PROJECT, STAGE2, CONFIGS, ensure           # noqa: E402

from comparisons import protocol as P                                  # noqa: E402
from comparisons import i3net_adapter as I3                            # noqa: E402
from comparisons import arssr_adapter as AR                            # noqa: E402
from comparisons_more import saint_adapter as SA                       # noqa: E402
from comparisons_more import dcsrn_adapter as DC                       # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CFG_PATH = os.path.join(CONFIGS, "IR3C_experiments_V2_stage2.yaml")
CFG = OmegaConf.load(CFG_PATH)
SEED = int(CFG.seed)


def log(*a):
    print(*a, flush=True)


def rd(dataset):
    return ensure(os.path.join(STAGE2, dataset))


def _p(dataset, *a):
    return os.path.join(rd(dataset), *a)


def mkdirs(dataset):
    for s in ("checkpoints", "logs", "metrics", "tables", "figures", "provenance",
              "predictions", "smoke"):
        ensure(_p(dataset, s))


def dcfg(dataset):
    return CFG.datasets[dataset]


def budget_of(dataset):
    c = dcfg(dataset)
    return TV.Budget(int(c.total_steps), int(c.val_every), int(c.patience),
                     warmup_frac=0.05)


def model_names(dataset, model):
    """The per-run names a method produces on one dataset."""
    m = CFG.methods[model]
    if model == "I3Net":
        return [f"I3Net_x{R}" for R in list(m.scales)]
    if model in ("DCSRN", "DCSRNmix"):
        return [f"{model}_x{R}" for R in list(m.scales)]
    if model == "SAINT":
        return ["SAINT_msr", "SAINT_rfn"]
    return ["ArSSR_slowlr"]


# DCSRN appears TWICE on purpose: the U0-only variant and the mixed-mask one. Both are
# reported on BraTS and both must exist on every target dataset -- DCSRN is fully
# convolutional and does not require uniform sampling the way I3Net and SAINT do.
ALL_MODELS = ["I3Net", "ArSSR", "DCSRN", "DCSRNmix", "SAINT"]


# ======================================================================= builders
def _abs(p):
    return p if os.path.isabs(p) else os.path.join(PROJECT, p)


def build_i3net(dataset, R, load_brats=True):
    m = CFG.methods.I3Net
    net, _ = I3.build_model(int(R), int(m.lr_slice_patch), DEVICE)
    src = None
    if load_brats:
        src = _abs(str(m.brats_checkpoints[str(R)] if str(R) in m.brats_checkpoints
                       else m.brats_checkpoints[R]))
        ck = torch.load(src, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"])
    opt = torch.optim.Adam(net.parameters(), lr=float(m.lr),
                           betas=tuple(float(b) for b in m.betas), eps=float(m.eps),
                           weight_decay=float(m.weight_decay))
    return net, opt, src


def build_arssr(dataset, load_brats=True):
    m = CFG.methods.ArSSR
    net = AR.build_model(DEVICE, str(m.encoder_name), int(m.feature_dim),
                         int(m.decoder_depth), int(m.decoder_width))
    src = None
    if load_brats:
        src = _abs(str(m.brats_checkpoint))
        ck = torch.load(src, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"])
    opt = torch.optim.Adam(net.parameters(), lr=float(m.lr))
    return net, opt, src


def build_dcsrn(dataset, R, load_brats=True, mixed=False):
    m = CFG.methods.DCSRNmix if mixed else CFG.methods.DCSRN
    net = DC.build_model(DEVICE, seed=SEED)
    src = None
    if load_brats:
        src = _abs(str(m.brats_checkpoints[str(R)] if str(R) in m.brats_checkpoints
                       else m.brats_checkpoints[R]))
        ck = torch.load(src, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"])
    opt = torch.optim.Adam(net.parameters(), lr=float(m.lr),
                           betas=tuple(float(b) for b in m.betas), eps=float(m.eps))
    return net, opt, src


def build_saint(dataset, stage=1, load_brats=True):
    m = CFG.methods.SAINT
    net, _ = SA.build_model(DEVICE, stage=int(stage))
    src = None
    if load_brats:
        src = _abs(str(m.brats_checkpoints["msr" if stage == 1 else "rfn"]))
        ck = torch.load(src, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"])
    net.stage = int(stage)
    params = [p for n, p in net.named_parameters()
              if (not n.startswith("RFN.")) if stage == 1] if stage == 1 else \
             [p for n, p in net.named_parameters() if n.startswith("RFN.")]
    for n, p in net.named_parameters():
        p.requires_grad = (n.startswith("RFN.") if stage == 2 else not n.startswith("RFN."))
    opt = torch.optim.Adam(params, lr=float(m.lr if stage == 1 else m.stage2.lr),
                           betas=tuple(float(b) for b in m.betas), eps=float(m.eps),
                           weight_decay=float(m.weight_decay))
    return net, opt, src


# ======================================================================= SETUP
def stage_setup(a):
    ds = DSV.get(a.dataset)
    mkdirs(a.dataset)
    c = dcfg(a.dataset)
    OmegaConf.save(CFG, _p(a.dataset, "config", ) if False else
                   _p(a.dataset, "provenance", "stage2_config_resolved.yaml"))
    sp = ds.splits()
    prot = ds.finetune_protocol()
    man = dict(
        experiment_id=str(CFG.experiment_id), dataset=a.dataset,
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        reference_ir3c_run=str(c.reference_ir3c_run),
        reference_ir3c_config=str(c.config),
        ir3c_finetune_protocol=prot,
        split_file=os.path.relpath(
            os.path.join(ds.run_dir, f"{ds.mask_prefix}_splits_{ds.run_id}.json"), PROJECT),
        n_train=len(sp["train"]), n_val=len(sp["val"]), n_test=len(sp["test"]),
        train_subjects=[ds.subject_of(f) for f in sp["train"]],
        val_subjects=[ds.subject_of(f) for f in sp["val"]],
        test_subjects=[ds.subject_of(f) for f in sp["test"]],
        depth=ds.D, in_plane=list(ds.in_plane), preprocessing=ds.pipeline,
        budget=budget_of(a.dataset).as_dict(),
        initialization=OmegaConf.to_container(CFG.initialization, resolve=True),
        methods={m: OmegaConf.to_container(CFG.methods[m], resolve=True)
                 for m in ALL_MODELS},
        seed=SEED, device=DEVICE,
        test_set_read=False,
    )
    json.dump(man, open(_p(a.dataset, "provenance", "run_manifest.json"), "w"),
              indent=2, default=str)
    # frozen masks, copied read-only into V2 provenance for traceability
    for split in ("val", "test"):
        try:
            fr = ds.frozen_masks(split)
            json.dump({k: list(map(int, v)) for k, v in fr.items()},
                      open(_p(a.dataset, "provenance", f"frozen_masks_{split}.json"), "w"),
                      indent=2)
        except Exception as e:
            log(f"[setup] frozen {split} masks not loadable ({e}); the identical "
                f"generator will rebuild them from the frozen family seeds")
    log(f"[setup:{a.dataset}] {len(sp['train'])}/{len(sp['val'])}/{len(sp['test'])} "
        f"subjects, D={ds.D}, in-plane {ds.in_plane}, budget "
        f"{budget_of(a.dataset).as_dict()}")


# ======================================================================= PREFLIGHT
def stage_preflight(a):
    ds = DSV.get(a.dataset)
    mkdirs(a.dataset)
    rows = []

    def chk(name, ok, detail="", blocking=True):
        rows.append(dict(test=name, passed=bool(ok), blocking=bool(blocking),
                         detail=str(detail)[:500]))
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    sp = ds.splits()
    c = dcfg(a.dataset)
    chk("split_sizes_match_reference",
        len(sp["train"]) == int(c.n_train) and len(sp["val"]) == int(c.n_val)
        and len(sp["test"]) == int(c.n_test),
        f"{len(sp['train'])}/{len(sp['val'])}/{len(sp['test'])} vs "
        f"{int(c.n_train)}/{int(c.n_val)}/{int(c.n_test)}")

    tr = set(ds.subject_of(f) for f in sp["train"])
    va = set(ds.subject_of(f) for f in sp["val"])
    te = set(ds.subject_of(f) for f in sp["test"])
    chk("splits_disjoint", not (tr & va) and not (tr & te) and not (va & te),
        f"train^val={len(tr & va)} train^test={len(tr & te)} val^test={len(va & te)}")

    # masks: the frozen objects, identical for every method
    grid = ds.grid([2, 4, 8, 16], list(ds.P.FAMILIES), "test")
    ks = {f"R{R}_{f}": len(r) for R, f, r in grid}
    chk("frozen_test_masks_loaded", len(grid) == 28, f"{len(grid)} cells, K={ks}")
    u0 = {R: r for R, f, r in grid if f == "U0"}
    pref = {}
    for R, r in u0.items():
        if R not in (2, 4, 8):
            continue
        keep, zmax, tail = BV.uniform_prefix(r, R, ds.D)
        g = set(np.diff(np.asarray(keep)).tolist())
        pref[R] = dict(K_uniform=len(keep), z_max=zmax, tail_missing=len(tail),
                       gaps=sorted(g), starts_at_zero=bool(keep[0] == 0))
    ok = all(v["gaps"] == [R] and v["starts_at_zero"] for R, v in pref.items())
    chk("U0_uniform_prefix_is_exactly_uniform_from_zero", ok, json.dumps(pref))
    n_miss = {R: ds.D - len(u0[R]) for R in (2, 4, 8)}
    chk("short_final_gap_is_small_and_disclosed",
        all(pref[R]["tail_missing"] <= 0.10 * n_miss[R] for R in pref), blocking=False,
        detail=("the frozen U0 masks end with one short gap because D-1 is not divisible "
                "by R; the uniform-only methods reconstruct the uniform prefix and the "
                "tail is filled by linear interpolation between the two ACQUIRED slices "
                "that bracket it. tail/missing = "
                + json.dumps({R: f"{pref[R]['tail_missing']}/{n_miss[R]}" for R in pref})))

    # data + geometry
    prep = ds.prepare_one(sp["val"][0])
    v = prep["vol01"]
    chk("volume_shape", v.shape == tuple(ds.in_plane) + (ds.D,),
        f"{v.shape} expected {tuple(ds.in_plane) + (ds.D,)}")
    chk("intensity_range_unit", float(v.min()) >= 0.0 and float(v.max()) <= 1.0,
        f"[{float(v.min()):.4f}, {float(v.max()):.4f}]")

    # checkpoints exist and load
    for model in ALL_MODELS:
        try:
            if model == "I3Net":
                for R in (2, 4, 8):
                    net, _, src = build_i3net(a.dataset, R)
                    del net
                chk("I3Net_brats_checkpoints_load", True, "x2, x4, x8")
            elif model == "ArSSR":
                net, _, src = build_arssr(a.dataset)
                chk("ArSSR_slowlr_brats_checkpoint_loads", True,
                    os.path.relpath(src, PROJECT))
                del net
            elif model in ("DCSRN", "DCSRNmix"):
                mixed = (model == "DCSRNmix")
                for R in (2, 4, 8):
                    net, _, src = build_dcsrn(a.dataset, R, mixed=mixed)
                    del net
                chk(f"{model}_brats_checkpoints_load", True, "x2, x4, x8")
            elif model == "SAINT":
                for st in (1, 2):
                    net, _, src = build_saint(a.dataset, st)
                    del net
                chk("SAINT_brats_checkpoints_load", True, "MSR + RFN")
        except Exception as e:
            chk(f"{model}_brats_checkpoints_load", False, f"{type(e).__name__}: {e}")
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # leakage: the model input must be a function of the acquired slices alone
    ret = u0[4]
    probe = v.copy()
    miss = ds.missing_of(ret)
    rngp = np.random.RandomState(0)
    probe[:, :, np.asarray(sorted(int(z) for z in miss))] = \
        rngp.rand(v.shape[0], v.shape[1], len(list(miss))).astype(np.float32)
    for model, fn in (("I3Net", lambda g: BV.i3net_lr_stack_v2(g, ret)),
                      ("ArSSR", lambda g: AR.build_lr_stack(g, ret)),
                      ("DCSRN", lambda g: DC.build_lr_volume(g, ret, ds.D)),
                      ("SAINT", lambda g: np.concatenate(
                          [x.ravel() for x in BV.saint_view_stacks(g, ret)]))):
        try:
            same = np.array_equal(fn(v), fn(probe))
        except Exception as e:
            same = False
            log(f"    ({model} leakage probe raised {type(e).__name__}: {e})")
        chk(f"{model}_input_cannot_see_missing_slices", same,
            "input tensor bit-identical when every missing slice is replaced by noise")

    df = pd.DataFrame(rows)
    df.to_csv(_p(a.dataset, "provenance", "preflight_tests.csv"), index=False)
    bad = df[(~df.passed) & df.blocking]
    log(f"[preflight:{a.dataset}] {int(df.passed.sum())}/{len(df)} passed, "
        f"{len(bad)} blocking failures")
    assert bad.empty, f"blocking preflight failures:\n{bad.to_string(index=False)}"


# ======================================================================= SMOKE
def stage_smoke(a):
    """End-to-end rehearsal for every model on this dataset, plus a measured cost
    estimate used to set (and, where necessary, justify reducing) the validation load."""
    ds = DSV.get(a.dataset)
    mkdirs(a.dataset)
    sp = ds.splits()
    preps = ds.prepare(sp["val"][:2])
    rows = []
    grid = {R: r for R, f, r in ds.grid([2, 4, 8], ["U0"], "val")}
    spacing = BV.SPACING[a.dataset]

    def measure(name, net, step_fn, recon_fn, R):
        t0 = time.time()
        terms = step_fn(1)
        torch.cuda.synchronize() if DEVICE == "cuda" else None
        t_step = time.time() - t0
        t0 = time.time()
        out = recon_fn(preps[0]["vol01"], grid[R], R, "U0")
        torch.cuda.synchronize() if DEVICE == "cuda" else None
        t_rec = time.time() - t0
        m = ds.evaluate_volume(out, preps[0]["vol01"], grid[R], region="missing")
        peak = (torch.cuda.max_memory_allocated() / 1e9) if DEVICE == "cuda" else float("nan")
        rows.append(dict(dataset=a.dataset, model=name, R=R,
                         run_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                         train_step_seconds=t_step, recon_seconds=t_rec,
                         loss=float(terms["loss"]),
                         out_shape=str(out.shape), out_min=float(out.min()),
                         out_max=float(out.max()),
                         psnr_masked=float(m["psnr_masked"]), ssim=float(m["ssim"]),
                         nmse=float(m["nmse"]), peak_gpu_gb=peak,
                         shape_ok=bool(out.shape == preps[0]["vol01"].shape),
                         finite=bool(np.isfinite(out).all())))
        log(f"  [smoke] {name} R={R}: step {t_step:.2f}s  recon {t_rec:.2f}s  "
            f"loss {float(terms['loss']):.5f}  PSNR {m['psnr_masked']:.2f}  "
            f"peak {peak:.2f} GB  shape {out.shape}")

    models = [a.model] if a.model else ALL_MODELS
    for model in models:
        if DEVICE == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            if model == "I3Net":
                m = CFG.methods.I3Net
                for R in (4,):
                    net, opt, _ = build_i3net(a.dataset, R)
                    sampler = BV.I3NetRunSamplerV2(preps, R, int(m.lr_slice_patch),
                                                   seed=SEED)
                    rng = np.random.RandomState(SEED + 1)
                    scaler = torch.amp.GradScaler("cuda", enabled=bool(m.amp))

                    def step_fn(step, net=net, opt=opt, sampler=sampler, rng=rng,
                                scaler=scaler, m=m):
                        lr_t, gt_t = sampler.batch(
                            rng.randint(0, len(preps), int(m.batch_size)), DEVICE)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", enabled=bool(m.amp)):
                            loss = torch.nn.functional.l1_loss(net(lr_t), gt_t)
                        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                        return dict(loss=float(loss))

                    def recon(gt, ret, Rq, fam, net=net, R=R, m=m):
                        return BV.i3net_reconstruct_v2(net, gt, ret, R, ds.D, DEVICE,
                                                       int(m.lr_slice_patch))
                    measure(f"I3Net_x{R}", net, step_fn, recon, R)
                    del net, opt, sampler
            elif model == "ArSSR":
                m = CFG.methods.ArSSR
                net, opt, _ = build_arssr(a.dataset)
                sampler = BV.ArSSRSlabSamplerV2(
                    preps, ds.D, strides=[2, 4, 8], stride_weights=[0.30, 0.35, 0.35],
                    n_lr=int(m.n_lr), base=int(m.base), sample_size=int(m.sample_size),
                    seed=SEED)
                rng = np.random.RandomState(SEED + 1)

                def step_fn(step, net=net, opt=opt, sampler=sampler, rng=rng, m=m):
                    idxs = rng.randint(0, len(preps), int(m.batch_size))
                    lr_t, xyz, v, _ = sampler.batch(idxs, DEVICE)
                    opt.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.l1_loss(net(lr_t, xyz), v)
                    loss.backward(); opt.step()
                    return dict(loss=float(loss))

                def recon(gt, ret, Rq, fam, net=net):
                    return BV.arssr_reconstruct_v2(net, gt, ret, ds.D, DEVICE, a.dataset)
                measure("ArSSR_slowlr", net, step_fn, recon, 4)
                del net, opt, sampler
            elif model in ("DCSRN", "DCSRNmix"):
                mixed = (model == "DCSRNmix")
                m = CFG.methods[model]
                for R in (4,):
                    net, opt, _ = build_dcsrn(a.dataset, R, mixed=mixed)
                    sampler = BV.dcsrn_patch_sampler(
                        preps, R, ds.D, a.dataset, seed=SEED, mixed=mixed,
                        uniform_prob=float(m.get("uniform_prob", 0.5)))
                    rng = np.random.RandomState(SEED + 1)

                    def step_fn(step, net=net, opt=opt, sampler=sampler, rng=rng, m=m):
                        lr_t, hr_t = sampler.batch(
                            rng.randint(0, len(preps), int(m.batch_size)), DEVICE)
                        opt.zero_grad(set_to_none=True)
                        loss = DC.loss_fn(net(lr_t), hr_t)
                        loss.backward(); opt.step()
                        return dict(loss=float(loss))

                    modes = ["tiled64"]
                    ok_wv, est_wv = BV.dcsrn_whole_volume_is_affordable(
                        preps[0]["vol01"].shape)
                    if ok_wv:
                        modes.append("whole_volume")
                    else:
                        log(f"  [smoke] {model} whole_volume SKIPPED on {a.dataset}: needs "
                            f"~{est_wv:.1f} GB, over the "
                            f"{BV.DCSRN_WHOLE_VOLUME_BUDGET_GB:.0f} GB budget")
                        rows.append(dict(dataset=a.dataset,
                                         model=f"{model}_x{R}[whole_volume]", R=R,
                                         run_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                                         error=f"not attempted: estimated {est_wv:.1f} GB "
                                               f"exceeds the memory budget; tiled64 is "
                                               f"upstream's own granularity"))
                    for mode in modes:
                        def recon(gt, ret, Rq, fam, net=net, R=R, mode=mode):
                            return BV.dcsrn_reconstruct_v2(net, gt, ret, R, ds.D, DEVICE,
                                                           mode, a.dataset)
                        try:
                            measure(f"{model}_x{R}[{mode}]", net, step_fn, recon, R)
                        except (RuntimeError, MemoryError) as e:
                            log(f"  [smoke] {model}_x{R}[{mode}] FAILED: {e}")
                            rows.append(dict(dataset=a.dataset, model=f"{model}_x{R}[{mode}]",
                                             R=R, run_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                                             error=str(e)[:300]))
                            if DEVICE == "cuda":
                                torch.cuda.empty_cache()
                    del net, opt, sampler
            elif model == "SAINT":
                m = CFG.methods.SAINT
                net, opt, _ = build_saint(a.dataset, 1)
                sampler = BV.SAINTSlabSamplerV2(preps, [2, 4, 8], [0.30, 0.35, 0.35],
                                                spacing, int(m.patch_size), seed=SEED)
                rng = np.random.RandomState(SEED + 1)

                def step_fn(step, net=net, opt=opt, sampler=sampler, rng=rng, m=m):
                    lr_t, hr_t, dist_t, R = sampler.batch(
                        rng.randint(0, len(preps), int(m.batch_size)), DEVICE)
                    opt.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.l1_loss(net(lr_t, dist_t), hr_t)
                    loss.backward(); opt.step()
                    return dict(loss=float(loss))

                def recon(gt, ret, Rq, fam, net=net):
                    return BV.saint_reconstruct_v2(net, gt, ret, Rq, ds.D, DEVICE,
                                                   stage=1,
                                                   chunk=int(m.inference.chunk),
                                                   dataset=a.dataset)
                measure("SAINT_msr", net, step_fn, recon, 4)
                del net, opt, sampler
        except Exception as e:
            traceback.print_exc()
            rows.append(dict(dataset=a.dataset, model=model,
                             run_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                             error=str(e)[:500]))
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    out = _p(a.dataset, "smoke", "smoke_results.csv")
    if os.path.exists(out) and not a.overwrite:
        prev = pd.read_csv(out)
        df = pd.concat([prev, df], ignore_index=True, sort=False)
    df.to_csv(out, index=False)
    log(f"[smoke:{a.dataset}] wrote {out} ({len(df)} rows)")
    bad = df[df.get("error").notna()] if "error" in df.columns else df.iloc[:0]
    if len(bad):
        log(f"[smoke:{a.dataset}] {len(bad)} failures:\n{bad.to_string(index=False)}")


# ======================================================================= helpers
PREP_CAP = {"OAIZIB": 48, "IXI": None}
# OAIZIB volumes are 94 MB each, so a sampler drawing more distinct subjects per step than
# PREP_CAP re-decodes NIfTIs continuously. A memory-mapped disk cache removes that: the
# first pass writes each prepared volume once (~35 GB for 374 train volumes), every later
# access is a page fault. IXI volumes are 0.8 MB and fit entirely in RAM, so it is not used
# there. The cache is pure derived data and can be deleted at any time.
PREP_DISK_CACHE = {"OAIZIB": True, "IXI": False}


def _preps(ds, files, cap_key):
    dc = None
    if PREP_DISK_CACHE.get(cap_key):
        dc = os.path.join(STAGE2, cap_key, ".prep_cache")
    return DSV.LazyPreps(ds, files, PREP_CAP.get(cap_key), disk_cache=dc)


def _val_matrix(ds, model, R, n_val_cells_cap=None):
    """The frozen validation cells this method is applicable on."""
    if model == "ArSSR":
        cells = ds.val_matrix(strides=(2, 4, 8), families=list(ds.P.FAMILIES))
    elif model == "SAINT":
        cells = ds.val_matrix(strides=(2, 4, 8), families=["U0"])
    elif model == "DCSRNmix":
        # trained on mixed acquisition masks at a FIXED stride, so it is selected on every
        # family at that stride -- the same protocol as on BraTS.
        cells = ds.val_matrix(strides=(int(R),), families=list(ds.P.FAMILIES))
    else:
        cells = ds.val_matrix(strides=(int(R),), families=["U0"])
    return cells


def _recon_fn(ds, model, net, R, dataset, extra=None):
    m = CFG.methods[model]
    if model == "I3Net":
        return lambda gt, ret, Rq, fam: BV.i3net_reconstruct_v2(
            net, gt, ret, int(R), ds.D, DEVICE, int(m.lr_slice_patch))
    if model == "ArSSR":
        return lambda gt, ret, Rq, fam: BV.arssr_reconstruct_v2(
            net, gt, ret, ds.D, DEVICE, dataset)
    if model in ("DCSRN", "DCSRNmix"):
        mode = (extra or {}).get("mode", "tiled64")
        return lambda gt, ret, Rq, fam: BV.dcsrn_reconstruct_v2(
            net, gt, ret, int(R), ds.D, DEVICE, mode, dataset)
    stage = (extra or {}).get("stage", 1)
    return lambda gt, ret, Rq, fam: BV.saint_reconstruct_v2(
        net, gt, ret, int(Rq), ds.D, DEVICE, stage=int(stage),
        chunk=int(m.inference.chunk), dataset=dataset)


def _dcsrn_mode_path(dataset):
    return _p(dataset, "metrics", "dcsrn_inference_mode.json")


def _dcsrn_mode(dataset, R, default="tiled64"):
    f = _dcsrn_mode_path(dataset)
    if os.path.exists(f):
        d = json.load(open(f))
        k = f"DCSRN_x{R}"
        if k in d:
            return d[k]["chosen_mode"]
    return default


# ======================================================================= TRAIN
def stage_train(a):
    assert a.model, "--model is required for the train stage"
    ds = DSV.get(a.dataset)
    mkdirs(a.dataset)
    m = CFG.methods[a.model]
    c = dcfg(a.dataset)
    sp = ds.splits()
    bud = budget_of(a.dataset)
    if a.stop_step:
        bud = TV.Budget(min(bud.total_steps, int(a.stop_step)), bud.val_every,
                        bud.patience, warmup_frac=0.05)
        bud.warmup_steps = budget_of(a.dataset).warmup_steps      # keep the full horizon
    nval = int(a.val_subjects or c.val_subjects)
    train_preps = _preps(ds, sp["train"], a.dataset)
    val_preps = _preps(ds, sp["val"][:nval], a.dataset)
    log(f"[train:{a.dataset}:{a.model}] {len(train_preps)} train / {len(val_preps)} val "
        f"volumes; budget {bud.as_dict()}")

    scales = [a.scale] if a.scale else (list(m.scales) if bool(m.get("per_scale")) else [None])
    for R in scales:
        if a.model == "SAINT":
            _train_saint(a, ds, train_preps, val_preps, bud)
            continue
        name = (f"{a.model}_x{R}" if R is not None else "ArSSR_slowlr")
        sel_path = _p(a.dataset, "metrics", f"selected_{name}.json")
        if os.path.exists(sel_path) and not a.overwrite:
            log(f"[train] {name} already complete -> {sel_path}")
            continue
        P.seed_everything(SEED)
        rng = np.random.RandomState(SEED + 1)
        scaler = None
        if a.model == "I3Net":
            net, opt, src = build_i3net(a.dataset, R)
            sampler = BV.I3NetRunSamplerV2(train_preps, R, int(m.lr_slice_patch), seed=SEED)
            scaler = torch.amp.GradScaler("cuda", enabled=bool(m.amp))

            def step_fn(step, net=net, opt=opt, sampler=sampler, scaler=scaler, m=m):
                lr_t, gt_t = sampler.batch(
                    rng.randint(0, len(train_preps), int(m.batch_size)), DEVICE)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=bool(m.amp)):
                    loss = torch.nn.functional.l1_loss(net(lr_t), gt_t)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                return dict(loss=float(loss))
            lr_fn = lambda s: TV.lr_cosine_warmup(s, float(m.lr), bud)      # noqa: E731
            extra = dict(mode=None)
        elif a.model == "ArSSR":
            net, opt, src = build_arssr(a.dataset)
            sampler = BV.ArSSRSlabSamplerV2(
                train_preps, ds.D, strides=[2, 4, 8], stride_weights=[0.30, 0.35, 0.35],
                n_lr=int(m.n_lr), base=int(m.base), sample_size=int(m.sample_size),
                seed=SEED)

            def step_fn(step, net=net, opt=opt, sampler=sampler, m=m):
                lr_t, xyz, v, _ = sampler.batch(
                    rng.randint(0, len(train_preps), int(m.batch_size)), DEVICE)
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.l1_loss(net(lr_t, xyz), v)
                loss.backward(); opt.step()
                return dict(loss=float(loss))
            lr_fn = lambda s: TV.lr_step_halving(s, float(m.lr), bud,          # noqa: E731
                                                 int(m.n_halvings))
            extra = dict(mode=None)
        else:                                                      # DCSRN / DCSRNmix
            mixed = (a.model == "DCSRNmix")
            net, opt, src = build_dcsrn(a.dataset, R, mixed=mixed)
            sampler = BV.dcsrn_patch_sampler(
                train_preps, R, ds.D, a.dataset, seed=SEED, mixed=mixed,
                uniform_prob=float(m.get("uniform_prob", 0.5)))

            def step_fn(step, net=net, opt=opt, sampler=sampler, m=m):
                lr_t, hr_t = sampler.batch(
                    rng.randint(0, len(train_preps), int(m.batch_size)), DEVICE)
                opt.zero_grad(set_to_none=True)
                loss = DC.loss_fn(net(lr_t), hr_t)
                loss.backward(); opt.step()
                return dict(loss=float(loss))
            lr_fn = lambda s: TV.lr_constant(s, float(m.lr), bud)             # noqa: E731
            extra = dict(mode=_dcsrn_mode(a.dataset, R))

        recon = _recon_fn(ds, a.model, net, R, a.dataset, extra)
        TV.train_method(
            name=name, model=net, optimizer=opt, budget=bud, lr_fn=lr_fn,
            step_fn=step_fn, recon_fn=recon, val_preps=val_preps,
            val_matrix=_val_matrix(ds, a.model, R), run_dir=rd(a.dataset), device=DEVICE,
            ds=ds, rng=rng, scaler=scaler,
            extra_ckpt=dict(dataset=a.dataset, method_family=a.model, scale=R,
                            source_checkpoint=os.path.relpath(src, PROJECT) if src else None,
                            init_mode=str(CFG.initialization.mode),
                            trainable=str(CFG.initialization.trainable),
                            lr=float(m.lr), schedule=str(m.schedule),
                            batch_size=int(m.batch_size),
                            weight_decay=float(m.get("weight_decay", 0.0)),
                            amp=bool(m.get("amp", False)),
                            n_val_subjects=len(val_preps)),
            wallclock_limit_h=float(c.wallclock_limit_h), log=log)
        # Audit artefact for the mixed-mask variant: the family mix the sampler ACTUALLY
        # realised, not the one requested. BraTS writes the same file.
        if hasattr(sampler, "distribution"):
            dist = sampler.distribution()
            pd.DataFrame(dist).to_csv(
                _p(a.dataset, "metrics", f"training_mask_distribution_{name}.csv"),
                index=False)
            log(f"  [{name}] realised family mix: "
                f"{ {d['mask_family']: round(d['fraction'], 3) for d in dist} }")
        del net, opt, sampler
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


def _train_saint(a, ds, train_preps, val_preps, bud):
    """SAINT is two-stage: the MSR marginal network, then the RFN fusion network trained on
    the SELECTED MSR model's cached marginals -- the same order the BraTS run used."""
    m = CFG.methods.SAINT
    c = dcfg(a.dataset)
    spacing = BV.SPACING[a.dataset]
    rng = np.random.RandomState(SEED + 1)

    # ---- stage 1: MSR ----------------------------------------------------
    if not os.path.exists(_p(a.dataset, "metrics", "selected_SAINT_msr.json")) or a.overwrite:
        P.seed_everything(SEED)
        net, opt, src = build_saint(a.dataset, 1)
        sampler = BV.SAINTSlabSamplerV2(train_preps, [2, 4, 8], [0.30, 0.35, 0.35],
                                        spacing, int(m.patch_size), seed=SEED)

        def step_fn(step, net=net, opt=opt, sampler=sampler, m=m):
            lr_t, hr_t, dist_t, R = sampler.batch(
                rng.randint(0, len(train_preps), int(m.batch_size)), DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.l1_loss(net(lr_t, dist_t), hr_t)
            loss.backward(); opt.step()
            return dict(loss=float(loss))

        recon = _recon_fn(ds, "SAINT", net, None, a.dataset, dict(stage=1))
        TV.train_method(
            name="SAINT_msr", model=net, optimizer=opt, budget=bud,
            lr_fn=lambda s: TV.lr_step_halving(s, float(m.lr), bud, int(m.n_halvings)),
            step_fn=step_fn, recon_fn=recon, val_preps=val_preps,
            val_matrix=_val_matrix(ds, "SAINT", None), run_dir=rd(a.dataset),
            device=DEVICE, ds=ds, rng=rng,
            extra_ckpt=dict(dataset=a.dataset, method_family="SAINT", stage=1,
                            source_checkpoint=os.path.relpath(src, PROJECT),
                            init_mode=str(CFG.initialization.mode),
                            lr=float(m.lr), schedule=str(m.schedule),
                            batch_size=int(m.batch_size), amp=False,
                            n_val_subjects=len(val_preps)),
            wallclock_limit_h=float(c.wallclock_limit_h), log=log)
        # Audit artefact for the mixed-mask variant: the family mix the sampler ACTUALLY
        # realised, not the one requested. BraTS writes the same file.
        if hasattr(sampler, "distribution"):
            dist = sampler.distribution()
            pd.DataFrame(dist).to_csv(
                _p(a.dataset, "metrics", f"training_mask_distribution_{name}.csv"),
                index=False)
            log(f"  [{name}] realised family mix: "
                f"{ {d['mask_family']: round(d['fraction'], 3) for d in dist} }")
        del net, opt, sampler
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # ---- stage 2: RFN on the selected MSR model's cached marginals --------
    if os.path.exists(_p(a.dataset, "metrics", "selected_SAINT_rfn.json")) and not a.overwrite:
        log("[train:SAINT] RFN already complete")
        return
    sel1 = json.load(open(_p(a.dataset, "metrics", "selected_SAINT_msr.json")))
    P.seed_everything(SEED)
    net, opt, src = build_saint(a.dataset, 2)
    ck = torch.load(os.path.join(rd(a.dataset), sel1["selected_path"]),
                    map_location="cpu", weights_only=False)
    msr_state = ck["state_dict"]
    net.load_state_dict({k: v for k, v in msr_state.items() if not k.startswith("RFN.")},
                        strict=False)
    net.stage = 2

    cache_dir = ensure(_p(a.dataset, "predictions", "saint_marginals"))
    sp = ds.splits()
    n_cache = min(int(m.stage2.n_cache_subjects), len(sp["train"]))
    cache_files = sp["train"][:n_cache]
    strides = [2, 4, 8]
    grid = {R: r for R, f, r in ds.grid(strides, ["U0"], "val")}
    cache = []
    for i, f in enumerate(cache_files):
        R = strides[i % len(strides)]
        npz = os.path.join(cache_dir, f"{ds.subject_of(f)}_R{R}.npz")
        if not os.path.exists(npz):
            prep = ds.prepare_one(f)
            with torch.no_grad():
                net.stage = 1
                sag_np, cor_np = BV.saint_view_stacks(prep["vol01"],
                                                      BV.uniform_prefix(grid[R], R, ds.D)[0])
                dist = torch.from_numpy(SA.get_dist(R, spacing=spacing)).unsqueeze(0).to(DEVICE)
                w = None
                for j in range(R):
                    wj = net.GW(dist[:, [j], :, :]).view(1, 1, 64, 3, 3)
                    w = wj if w is None else torch.cat((w, wj), 1)
                cs = net.marginal_inference(torch.from_numpy(sag_np).to(DEVICE), w,
                                            chunk=int(m.inference.chunk))
                cc = net.marginal_inference(torch.from_numpy(cor_np).to(DEVICE), w,
                                            chunk=int(m.inference.chunk)).permute(1, 0, 2)
                np.savez_compressed(npz, sag=cs.float().cpu().numpy(),
                                    cor=cc.float().cpu().numpy(),
                                    gt=prep["vol01"].astype(np.float32), R=R)
            net.stage = 2
            del prep
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        cache.append(npz)
        if (i + 1) % 10 == 0:
            log(f"[train:SAINT] cached marginals {i+1}/{n_cache}")

    bs2 = int(m.stage2.batch_size)

    def step_fn2(step, net=net, opt=opt):
        z = np.load(cache[int(rng.randint(0, len(cache)))])
        sag, cor, gt = z["sag"], z["cor"], z["gt"]
        Dz = min(sag.shape[2], gt.shape[2])
        idx = rng.randint(0, Dz, bs2)
        s = torch.from_numpy(np.ascontiguousarray(sag[:, :, idx].transpose(2, 0, 1))).to(DEVICE)
        cc = torch.from_numpy(np.ascontiguousarray(cor[:, :, idx].transpose(2, 0, 1))).to(DEVICE)
        y = torch.from_numpy(np.ascontiguousarray(gt[:, :, idx].transpose(2, 0, 1))).to(DEVICE)
        x = torch.stack([s, cc], 1)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.l1_loss(net.RFN(x)[:, 0], y)
        loss.backward(); opt.step()
        return dict(loss=float(loss))

    recon2 = _recon_fn(ds, "SAINT", net, None, a.dataset, dict(stage=2))
    TV.train_method(
        name="SAINT_rfn", model=net, optimizer=opt, budget=bud,
        lr_fn=lambda s: TV.lr_step_halving(s, float(m.stage2.lr), bud, int(m.n_halvings)),
        step_fn=step_fn2, recon_fn=recon2, val_preps=val_preps,
        val_matrix=_val_matrix(ds, "SAINT", None), run_dir=rd(a.dataset), device=DEVICE,
        ds=ds, rng=rng,
        extra_ckpt=dict(dataset=a.dataset, method_family="SAINT", stage=2,
                        source_checkpoint=os.path.relpath(src, PROJECT),
                        msr_checkpoint=sel1["selected_path"],
                        init_mode=str(CFG.initialization.mode),
                        lr=float(m.stage2.lr), schedule=str(m.schedule),
                        batch_size=bs2, amp=False, n_val_subjects=len(val_preps)),
        wallclock_limit_h=float(c.wallclock_limit_h), log=log)
    del net, opt
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# ======================================================================= DCSRN MODE
def stage_dcsrn_mode(a):
    """Re-select DCSRN's inference granularity on the target dataset's VALIDATION split,
    exactly as the BraTS run did. Test data is not read.

    SKIPS ITSELF if the verdict already exists. This stage costs ~2 h on OAIZIB (3 scales x
    10 checkpoints x 30 validation volumes) and it is NOT resumable internally, so without
    this guard every chain restart recomputes it from scratch. That happened: a later stage
    crashed on a truncated CSV, the supervisor restarted the chain, and three successive
    attempts each burned ~2 h re-deriving a verdict that was already on disk and identical
    every time. Deterministic stage, fixed inputs, same answer -- so do it once.
    """
    ds = DSV.get(a.dataset)
    mkdirs(a.dataset)
    mp = _dcsrn_mode_path(a.dataset)
    if os.path.exists(mp) and not a.overwrite:
        prev = json.load(open(mp))
        log(f"[dcsrn_mode:{a.dataset}] verdict already exists -- skipped "
            f"({ {k: v.get('chosen_mode') for k, v in prev.items()} }). "
            f"Use --overwrite to recompute.")
        return
    sp = ds.splits()
    val = _preps(ds, sp["val"][:int(dcfg(a.dataset).val_subjects)], a.dataset)
    out = {}
    for R in (2, 4, 8):
        rows = []
        ckdir = _p(a.dataset, "checkpoints", f"DCSRN_x{R}")
        cks = sorted(glob.glob(os.path.join(ckdir, "*.pt")))
        if not cks:
            log(f"[dcsrn_mode] no DCSRN_x{R} checkpoints yet"); continue
        cells = ds.val_matrix(strides=(R,), families=["U0"])
        modes = ["tiled64"]
        _ok, _est = BV.dcsrn_whole_volume_is_affordable(val[0]["vol01"].shape)
        if _ok:
            modes.append("whole_volume")
        else:
            log(f"[dcsrn_mode] whole_volume not attempted on {a.dataset}: ~{_est:.1f} GB "
                f"exceeds the budget; tiled64 only")
        for mode in modes:
            for ckp in cks:
                ck = torch.load(ckp, map_location="cpu", weights_only=False)
                if int(ck["step"]) == 0:
                    continue
                net = DC.build_model(DEVICE, seed=SEED)
                net.load_state_dict(ck["state_dict"]); net.eval()
                ps, ss = [], []
                try:
                    for prep in val:
                        for (Rq, fam, ret) in cells:
                            x = BV.dcsrn_reconstruct_v2(net, prep["vol01"], ret, R, ds.D,
                                                        DEVICE, mode, a.dataset)
                            mm = ds.evaluate_volume(x, prep["vol01"], ret, "missing")
                            ps.append(mm["psnr_masked"]); ss.append(mm["ssim"])
                except (RuntimeError, MemoryError) as e:
                    log(f"[dcsrn_mode] R={R} {mode} step {ck['step']} failed: {e}")
                    del net; gc.collect(); torch.cuda.empty_cache()
                    break
                rows.append(dict(R=R, mode=mode, step=int(ck["step"]),
                                 macro_psnr=float(np.mean(ps)), macro_ssim=float(np.mean(ss))))
                log(f"[dcsrn_mode] R={R} {mode} step {ck['step']}: "
                    f"PSNR {np.mean(ps):.4f} SSIM {np.mean(ss):.4f}")
                del net; gc.collect()
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df.to_csv(_p(a.dataset, "metrics", f"dcsrn_mode_probe_x{R}.csv"), index=False)
        best = df.sort_values("macro_psnr", ascending=False).iloc[0]
        out[f"DCSRN_x{R}"] = dict(chosen_mode=str(best["mode"]),
                                  best_step=int(best["step"]),
                                  best_macro_psnr=float(best["macro_psnr"]),
                                  criterion="max validation macro foreground PSNR over "
                                            "missing slices among TRAINED checkpoints; "
                                            "test data never read",
                                  per_mode=df.groupby("mode").macro_psnr.max().to_dict())
    if out:
        json.dump(out, open(_dcsrn_mode_path(a.dataset), "w"), indent=2)
        log(f"[dcsrn_mode] wrote {_dcsrn_mode_path(a.dataset)}: "
            f"{ {k: v['chosen_mode'] for k, v in out.items()} }")




# ======================================================================= SELECTION AUDIT
def _selection_audit_one(dataset, name):
    """Enrich selected_<name>.json with the step-0 / best-trained / guardrail facts.

    Why this exists. The shared selection rule is
        max validation macro foreground PSNR on missing slices
        subject to  macro_ssim >= linear_macro_ssim - 0.01,  with step 0 always eligible.
    On some (method, dataset) pairs EVERY fine-tuned checkpoint fails that SSIM guardrail,
    so the rule legitimately returns the step-0 checkpoint -- which here is the
    BraTS-pretrained model BEFORE any target-dataset fine-tuning. That is exactly what
    happened to DCSRN on BraTS (`IR3C_more_comparisons/metrics/dcsrn_inference_mode.json`
    records `guardrail_rejected_all_trained: true` and a separate `best_trained_*`), and it
    happens again here.

    Reporting only the selected checkpoint in that case would present a ZERO-SHOT result as
    a fine-tuned one and would understate what fine-tuning actually bought. So both are
    recorded, and the test stage evaluates the best-trained checkpoint as its own clearly
    labelled row whenever the guardrail rejected every trained candidate.
    """
    f = _p(dataset, "metrics", f"checkpoint_selection_{name}.csv")
    selp = _p(dataset, "metrics", f"selected_{name}.json")
    if not (os.path.exists(f) and os.path.exists(selp)):
        return None
    d = pd.read_csv(f)
    sel = json.load(open(selp))
    tr = d[d.step > 0]
    s0 = d[d.step == 0]
    out = dict(sel)
    out["n_trained_candidates"] = int(len(tr))
    if len(s0):
        r0 = s0.iloc[0]
        out["step0_macro_psnr"] = float(r0.macro_psnr)
        out["step0_macro_ssim"] = float(r0.macro_ssim)
        out["step0_is_brats_pretrained_before_finetuning"] = True
        out["linear_macro_psnr"] = float(r0.linear_macro_psnr)
        out["linear_macro_ssim"] = float(r0.linear_macro_ssim)
    if len(tr):
        bt = tr.sort_values(["macro_psnr", "step"], ascending=[False, True]).iloc[0]
        out["best_trained_step"] = int(bt.step)
        out["best_trained_path"] = str(bt.path)
        out["best_trained_macro_psnr"] = float(bt.macro_psnr)
        out["best_trained_macro_ssim"] = float(bt.macro_ssim)
        out["guardrail_rejected_all_trained"] = bool(not tr.eligible.any())
        if "step0_macro_psnr" in out:
            out["finetuning_gain_db_validation"] = float(bt.macro_psnr
                                                         - out["step0_macro_psnr"])
        out["selected_is_the_untrained_step0"] = bool(int(sel["selected_step"]) == 0)
    json.dump(out, open(selp, "w"), indent=2, default=str)
    return out


def stage_selection_audit(a):
    mkdirs(a.dataset)
    rows = []
    for model in ALL_MODELS:
        for name in model_names(a.dataset, model):
            o = _selection_audit_one(a.dataset, name)
            if o is None:
                continue
            rows.append(dict(
                dataset=a.dataset, method=name,
                selected_step=o["selected_step"],
                selected_val_psnr=o["selected_macro_psnr"],
                step0_val_psnr=o.get("step0_macro_psnr"),
                best_trained_step=o.get("best_trained_step"),
                best_trained_val_psnr=o.get("best_trained_macro_psnr"),
                best_trained_val_ssim=o.get("best_trained_macro_ssim"),
                step0_val_ssim=o.get("step0_macro_ssim"),
                linear_val_psnr=o.get("linear_macro_psnr"),
                linear_val_ssim=o.get("linear_macro_ssim"),
                guardrail_rejected_all_trained=o.get("guardrail_rejected_all_trained"),
                selected_is_the_untrained_step0=o.get("selected_is_the_untrained_step0"),
                finetuning_gain_db_validation=o.get("finetuning_gain_db_validation"),
                stop_reason=o.get("stop_reason"),
                # Derived here, not trusted from the JSON: runs finished before the
                # trainer's definition was corrected carry a stale False. Both inputs are
                # already in the stored JSON, so this needs no re-training.
                still_improving_at_stop=(
                    None if o.get("selected_step") is None
                            or o.get("stopped_at_step") is None
                    else bool(int(o["selected_step"]) == int(o["stopped_at_step"]))),
                reached_full_step_budget=(
                    None if o.get("stopped_at_step") is None
                            or o.get("total_steps_planned") is None
                    else bool(int(o["stopped_at_step"]) == int(o["total_steps_planned"]))),
                stopped_at_step=o.get("stopped_at_step"),
                total_steps_planned=o.get("total_steps_planned"),
                training_hours=o.get("training_hours"),
                source_checkpoint=o.get("source_checkpoint")))
            log(f"  {name:14s} sel_step={o['selected_step']:6d}  "
                f"step0={o.get('step0_macro_psnr', float('nan')):.3f}  "
                f"best_trained={o.get('best_trained_macro_psnr', float('nan')):.3f}"
                f"@{o.get('best_trained_step', -1)}  "
                f"guardrail_rejected_all_trained="
                f"{o.get('guardrail_rejected_all_trained')}")
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(_p(a.dataset, "metrics", "selection_audit.csv"), index=False)
        log(f"[selection_audit:{a.dataset}] wrote selection_audit.csv ({len(df)} models); "
            f"{int(df.guardrail_rejected_all_trained.fillna(False).sum())} model(s) had every "
            f"fine-tuned checkpoint rejected by the SSIM guardrail")


# ======================================================================= TEST
def stage_test(a):
    """The FIRST stage that reads the target test split. Every training decision is frozen
    by now: each model's checkpoint was selected on validation alone."""
    ds = DSV.get(a.dataset)
    mkdirs(a.dataset)
    sp = ds.splits()
    files = sp["test"][:a.limit_subjects] if a.limit_subjects else sp["test"]
    ev = CFG.evaluation
    strides = [int(s) for s in ev.test_strides]
    fams = [str(f) for f in ev.families]
    grid_all = ds.grid(strides, fams, "test")

    todo = []
    models = [a.model] if a.model else ALL_MODELS
    for model in models:
        if model in ("I3Net", "DCSRN", "DCSRNmix"):
            for R in ([a.scale] if a.scale else list(CFG.methods[model].scales)):
                todo.append((model, int(R), f"{model}_x{R}"))
        elif model == "ArSSR":
            todo.append((model, None, "ArSSR_slowlr"))
        elif model == "SAINT":
            todo.append((model, None, "SAINT_rfn"))
            todo.append((model, None, "SAINT_msr"))
        else:
            raise AssertionError(f"stage_test has no test plan for model {model!r}")

    # Expand the list: whenever the SSIM guardrail rejected EVERY fine-tuned checkpoint the
    # shared rule returns the step-0 (BraTS-pretrained, un-fine-tuned) model. Evaluating only
    # that would present a zero-shot result as a fine-tuned one, so the best-trained
    # checkpoint is evaluated as well, under its own clearly labelled method name.
    expanded = []
    for (model, R, name) in todo:
        expanded.append((model, R, name, "selected"))
        selp = _p(a.dataset, "metrics", f"selected_{name}.json")
        if os.path.exists(selp):
            sj = json.load(open(selp))
            if sj.get("guardrail_rejected_all_trained") and sj.get("best_trained_path"):
                expanded.append((model, R, f"{name}_besttrained", "best_trained"))
    todo = expanded

    for (model, R, name, which) in todo:
        base = name[:-len("_besttrained")] if which == "best_trained" else name
        out_csv = _p(a.dataset, "metrics", f"results_{name}.csv")
        if os.path.exists(out_csv) and not a.overwrite:
            log(f"[test] {name} exists -- skipped"); continue
        selp = _p(a.dataset, "metrics", f"selected_{base}.json")
        if not os.path.exists(selp):
            log(f"[test] {name}: NO SELECTED CHECKPOINT -- skipped (training incomplete)")
            continue
        sel = json.load(open(selp))
        rel = sel["selected_path"] if which == "selected" else sel["best_trained_path"]
        step = int(sel["selected_step"] if which == "selected" else sel["best_trained_step"])
        ckp = os.path.join(rd(a.dataset), rel)
        ck = torch.load(ckp, map_location="cpu", weights_only=False)
        extra = {}
        if model == "I3Net":
            net, _, _ = build_i3net(a.dataset, R, load_brats=False)
        elif model == "ArSSR":
            net, _, _ = build_arssr(a.dataset, load_brats=False)
        elif model in ("DCSRN", "DCSRNmix"):
            net, _, _ = build_dcsrn(a.dataset, R, load_brats=False,
                                    mixed=(model == "DCSRNmix"))
            extra = dict(mode=_dcsrn_mode(a.dataset, R))
        elif model == "SAINT":
            stage = 2 if base.endswith("rfn") else 1
            net, _, _ = build_saint(a.dataset, stage, load_brats=False)
            extra = dict(stage=stage)
        else:
            raise AssertionError(f"stage_test has no builder for model {model!r}")
        net.load_state_dict(ck["state_dict"])
        net.eval()
        recon = _recon_fn(ds, model, net, R, a.dataset, extra)

        appl_f = list(CFG.methods[model].applicable_families)
        appl_R = [int(x) for x in CFG.methods[model].applicable_strides]
        cells = [(Rq, f, ret) for (Rq, f, ret) in grid_all
                 if f in appl_f and Rq in appl_R and (R is None or Rq == R)]
        log(f"[test:{name}] {len(files)} volumes x {len(cells)} cells "
            f"(applicable: families {appl_f}, strides {appl_R})")
        rows = []
        t0 = time.time()
        for si, f in enumerate(files):
            prep = ds.prepare_one(f)
            gt = prep["vol01"]
            s = ds.subject_of(f)
            for (Rq, fam, ret) in cells:
                x = recon(gt, ret, Rq, fam)
                for region in ("missing", "whole"):
                    mm = ds.evaluate_volume(x, gt, ret, region=region)
                    mm.update(subject=s, method=name, method_base=base,
                              checkpoint_role=which, R=int(Rq), mask_family=fam,
                              K_retained=len(ret), dataset=a.dataset,
                              selected_step=step, selected_path=rel,
                              guardrail_rejected_all_trained=bool(
                                  sel.get("guardrail_rejected_all_trained", False)),
                              inference_mode=extra.get("mode", ""),
                              saint_stage=extra.get("stage", ""))
                    if model in ("I3Net", "SAINT"):
                        _, _, tail = BV.uniform_prefix(ret, Rq, ds.D)
                        mm["tail_missing_slices"] = len(tail)
                    rows.append(mm)
            del prep, gt
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            el = time.time() - t0
            log(f"[test:{name}] {si+1}/{len(files)} {s}  "
                f"ETA {el/(si+1)*(len(files)-si-1)/3600:.2f} h")
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        log(f"[test:{name}] wrote {out_csv} ({len(rows)} rows)")
        del net
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


# ======================================================================= AGGREGATE
IR3C_METHOD = {"OAIZIB": "IR3C_OAIZIB", "IXI": "IR3C_IXI"}


def stage_aggregate(a):
    from ir3c_v2 import v2tables as VT
    ds = DSV.get(a.dataset)
    mkdirs(a.dataset)
    frames = []
    ref = pd.read_csv(ds.results_csv, low_memory=False)
    ref["dataset"] = a.dataset
    ref["source"] = os.path.relpath(ds.results_csv, PROJECT)
    frames.append(ref)
    # EXCLUDE this stage's own output. `results_combined_v2.csv` lives in the same
    # directory and matches `results_*.csv`, so a re-run of `aggregate` would fold the
    # previous combined file back in and duplicate every row (it inflated n_cells 3x to 5x
    # before this guard). Means were unaffected because the duplicates are exact, but the
    # cell counts were wrong and a partial re-run could have biased them.
    for f in sorted(glob.glob(_p(a.dataset, "metrics", "results_*.csv"))):
        if os.path.basename(f) == "results_combined_v2.csv":
            continue
        d = pd.read_csv(f, low_memory=False)
        d["source"] = os.path.relpath(f, PROJECT)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True, sort=False)

    # ---- combine the per-scale specialists into ONE method ---------------------
    # I3Net and DCSRN ship one model per scale, so `I3Net_x2` exists ONLY at R=2. Pooling
    # those rows against IR3C, which covers R in {2,4,8}, would average different cells and
    # flatter the specialist. The BraTS comparison solves this by reporting a single
    # `I3Net` / `DCSRN` method whose R=2 rows come from the x2 model, R=4 from x4 and R=8
    # from x8; the same is done here. The per-scale rows are kept for the per-R tables.
    combos = []
    for fam in ("I3Net", "DCSRN", "DCSRNmix"):
        parts = []
        for R in (2, 4, 8):
            for suffix in ("", "_besttrained"):
                sub = df[(df.method == f"{fam}_x{R}{suffix}") & (df.R == R)]
                if len(sub):
                    c = sub.copy()
                    c["method"] = f"{fam}{suffix}"
                    c["method_base"] = fam
                    parts.append(c)
        if parts:
            combos.append(pd.concat(parts, ignore_index=True, sort=False))
    if combos:
        df = pd.concat([df] + combos, ignore_index=True, sort=False)
    # the pooled cross-method table must use the COMBINED methods, not the specialists
    per_scale_only = {f"{f}_x{R}{sfx}" for f in ("I3Net", "DCSRN", "DCSRNmix")
                      for R in (2, 4, 8)
                      for sfx in ("", "_besttrained")}
    df.to_csv(_p(a.dataset, "metrics", "results_combined_v2.csv"), index=False)

    metrics = ["psnr_masked", "ssim", "mae", "nmse"]
    fams_all = sorted(df.mask_family.dropna().unique())
    # common support across the methods present
    pooled = df[~df.method.isin(per_scale_only)]
    d0 = pooled[(pooled.region == "missing") & (pooled.R.isin([2, 4, 8]))]
    per = d0.groupby("method").mask_family.agg(lambda s: set(s.unique()))
    common = sorted(set.intersection(*per.values)) if len(per) else fams_all
    full = sorted([m for m, s in per.items() if set(fams_all) <= s])

    outs = {}
    for region in ("missing", "whole"):
        for tag, strides in (("R2-8", [2, 4, 8]), ("R2", [2]), ("R4", [4]), ("R8", [8]),
                             ("R16_OOD", [16])):
            src = pooled if tag in ("R2-8",) else df
            t = VT.subject_means(src, region=region, strides=strides, families=common,
                                 metrics=metrics, method_col="method")
            if t.empty:
                continue
            t.insert(0, "dataset", a.dataset)
            t.insert(1, "region", region)
            t.insert(2, "strides", ",".join(map(str, strides)))
            t.insert(3, "families", ",".join(common))
            p = _p(a.dataset, "tables", f"stage2_{a.dataset}_{region}_{tag}.csv")
            t.to_csv(p, index=False)
            outs[f"{region}_{tag}"] = p
            rows = [[VT.esc(r["method"]), int(r["n_subjects"])] +
                    [VT.mean_sd(r, mm) for mm in metrics] for _, r in t.iterrows()]
            ood = tag == "R16_OOD"
            VT.latex_table(
                _p(a.dataset, "tables", f"tab_v2_stage2_{a.dataset}_{region}_{tag}.tex"),
                ["Method", "$n$"] + VT.metric_header(metrics), rows,
                f"{a.dataset} --- through-plane sparse-slice reconstruction after "
                f"fine-tuning every deep-learning baseline on {a.dataset}"
                + (r", $1{\times}1{\times}16$ \textbf{out of distribution}" if ood
                   else ", "
                        + " and ".join(
                            ", ".join(rf"$1{{\times}}1{{\times}}{x}$" for x in strides[:-1])
                            .strip(", ") or rf"$1{{\times}}1{{\times}}{strides[0]}$"
                            for _ in [0])
                        + (rf" and $1{{\times}}1{{\times}}{strides[-1]}$"
                           if len(strides) > 1 else ""))
                + f", region \\code{{{region}}}, mask families "
                  f"\\code{{{','.join(common)}}} (the common support). "
                  f"Mean $\\pm$ sd across test volumes.",
                f"tab:v2s2{a.dataset.lower()}{region}{tag.lower()}",
                "l r " + "c" * len(metrics),
                note="$\\uparrow$ higher is better, $\\downarrow$ lower is better. "
                     "Baselines are FINE-TUNED on this dataset from their BraTS "
                     "checkpoints; this is not a zero-shot evaluation.")
    # ---- family-agnostic table -------------------------------------------------
    # Only the methods that cover ALL seven families appear here: ArSSR and IR3C, which are
    # arbitrary-scale, and DCSRN (mixed-mask), the fixed-scale specialist given the same
    # family exposure during training. I3Net, SAINT and the uniform-trained DCSRN are absent
    # by construction, not by omission -- they are only applicable on U0.
    if set(common) != set(fams_all) and full:
        t = VT.subject_means(pooled[pooled.method.isin(full)], region="missing",
                             strides=[2, 4, 8], families=fams_all, metrics=metrics,
                             method_col="method")
        t.insert(0, "dataset", a.dataset)
        t.to_csv(_p(a.dataset, "tables",
                    f"stage2_{a.dataset}_missing_allfamilies_R2-8.csv"), index=False)
        rows = [[VT.esc(r["method"]), int(r["n_subjects"])] +
                [VT.mean_sd(r, mm) for mm in metrics] for _, r in t.iterrows()]
        VT.latex_table(
            _p(a.dataset, "tables",
               f"tab_v2_stage2_{a.dataset}_missing_allfamilies_R2-8.tex"),
            ["Method", "$n$"] + VT.metric_header(metrics), rows,
            f"{a.dataset} --- the family-agnostic comparison: all seven mask families "
            f"\\code{{{','.join(fams_all)}}} pooled over "
            r"$1{\times}1{\times}2$, $1{\times}1{\times}4$ and "
            r"$1{\times}1{\times}8$"
            f", region \\code{{missing}}. Only the methods applicable on every family are "
            f"listed. Mean $\\pm$ sd across test volumes.",
            f"tab:v2s2{a.dataset.lower()}allfam",
            "l r " + "c" * len(metrics),
            note="$\\uparrow$ higher is better, $\\downarrow$ lower is better. "
                 # Only claim DCSRNmix is here if it ACTUALLY is: this table is written
                 # whenever the family-agnostic support is non-empty, which happens before
                 # DCSRNmix has trained, and a note describing an absent row misleads.
                 + (("\\emph{DCSRNmix} is the DCSRN architecture retrained with the "
                     "acquisition mask redrawn per sample from the protocol's own "
                     "distribution (stride still fixed per specialist), so it earns a place "
                     "in this table on the same terms as the arbitrary-scale methods. ")
                    if any(str(x).startswith("DCSRNmix") for x in t["method"]) else "")
                 + "I3Net, SAINT and the uniform-trained DCSRN require an exactly uniform "
                   "acquisition and are therefore not applicable here.")
    # ---- the fine-tuning protocol table the brief requires, per model ----------
    aud = _p(a.dataset, "metrics", "selection_audit.csv")
    if os.path.exists(aud):
        au = pd.read_csv(aud)
        init = OmegaConf.to_container(CFG.initialization, resolve=True)
        rows = []
        for _, r in au.iterrows():
            fam = str(r["method"]).split("_")[0]
            mm = CFG.methods[fam if fam in CFG.methods else "SAINT"]
            rows.append([
                VT.esc(r["method"]),
                r"\code{" + VT.esc(os.path.basename(str(r["source_checkpoint"]))) + "}",
                "pretrained (BraTS)", "all",
                f"{float(mm.lr if 'rfn' not in str(r['method']) else mm.stage2.lr):.1e}",
                VT.esc(str(mm.schedule)),
                f"{float(mm.get('weight_decay', 0.0)):.0e}",
                str(int(mm.batch_size if 'rfn' not in str(r['method'])
                        else mm.stage2.batch_size)),
                str(int(r["total_steps_planned"])),
                str(int(dcfg(a.dataset).patience)),
                str(int(r["selected_step"])),
                str(int(r["stopped_at_step"])),
                VT.esc(str(r["stop_reason"])),
                f"{float(r['training_hours']):.2f}"])
        _t_truncated = []
        for _, r in au.iterrows():
            if str(r.get("stop_reason")) == "wallclock_limit":
                frac = 100.0 * float(r["stopped_at_step"]) / float(r["total_steps_planned"])
                still = bool(r.get("still_improving_at_stop"))
                _t_truncated.append(
                    f"\\code{{{VT.esc(str(r['method']))}}} stopped at step "
                    f"{int(r['stopped_at_step'])} of {int(r['total_steps_planned'])} "
                    f"({frac:.0f}\\% of the step budget) after "
                    f"{float(r['training_hours']):.1f} h"
                    + (", and its validation PSNR was still improving at that point"
                       if still else ""))
        VT.latex_table(
            _p(a.dataset, "tables", f"tab_v2_stage2_{a.dataset}_training.tex"),
            ["Model", "Source checkpoint", "Init.", "Trainable", "LR", "Scheduler",
             "WD", "Batch", "Max steps", "Pat.", "Selected", "Stopped", "Reason", "h"],
            rows,
            f"{a.dataset} --- the fine-tuning protocol actually executed for every "
            f"deep-learning baseline. Every model starts from ITS OWN BraTS checkpoint (the "
            f"one the main comparative evaluation reports) and fine-tunes ALL layers, which "
            f"is the protocol IR3C used on this dataset. The maximum step budget, the "
            f"validation frequency, the patience and the checkpoint-selection rule are "
            f"shared; the optimiser, learning rate, schedule shape, batch size and sampling "
            f"strategy stay native to each method.",
            f"tab:v2s2train{a.dataset.lower()}",
            "l l l l r l r r r r r r l r",
            note="Selected checkpoints are chosen on VALIDATION only. `Stopped' is where "
                 "training actually ended under the shared patience rule."
                 # A method cut off by the shared wall-clock cap did NOT receive the same
                 # number of optimiser steps as the others, and its reported score is a
                 # LOWER BOUND if it was still improving. That has to be in the table the
                 # protocol is read from, not only in a stop_reason cell a reader may skim.
                 + (" \\textbf{Unequal step budgets:} " + "; ".join(_t_truncated)
                    + f". The wall-clock cap of {float(dcfg(a.dataset).wallclock_limit_h):.0f}"
                      " h is part of the shared budget and was applied identically to every "
                      "method, but only these reached it, so they trained for fewer "
                      "optimiser steps than the rest of the table. Where the selected "
                      "checkpoint is also the last one, validation PSNR ($\\uparrow$ "
                      "higher is better) was still rising "
                      "when training stopped and the reported result is a LOWER BOUND on "
                      "what the method reaches under the full step budget."
                    if _t_truncated else ""))

        # the guardrail / fine-tuning-gain table -- the honest record of what FT bought
        rows = []
        for _, r in au.iterrows():
            rej = bool(r.get("guardrail_rejected_all_trained"))
            rows.append([
                VT.esc(r["method"]),
                f"{float(r['linear_val_psnr']):.3f}" if pd.notna(r["linear_val_psnr"]) else "---",
                f"{float(r['step0_val_psnr']):.3f}" if pd.notna(r["step0_val_psnr"]) else "---",
                f"{float(r['best_trained_val_psnr']):.3f}"
                if pd.notna(r["best_trained_val_psnr"]) else "---",
                f"{float(r['finetuning_gain_db_validation']):+.3f}"
                if pd.notna(r["finetuning_gain_db_validation"]) else "---",
                f"{float(r['best_trained_val_ssim']):.4f}"
                if pd.notna(r["best_trained_val_ssim"]) else "---",
                f"{float(r['step0_val_ssim']):.4f}"
                if pd.notna(r.get("step0_val_ssim")) else "---",
                f"{float(r['linear_val_ssim']) - 0.01:.4f}"
                if pd.notna(r["linear_val_ssim"]) else "---",
                r"\textbf{yes}" if rej else "no",
                str(int(r["selected_step"]))])
        _g_perverse = []
        for _, r in au.iterrows():
            if (bool(r.get("guardrail_rejected_all_trained"))
                    and pd.notna(r.get("step0_val_ssim"))
                    and pd.notna(r.get("best_trained_val_ssim"))
                    and float(r["step0_val_ssim"]) < float(r["best_trained_val_ssim"])):
                _g_perverse.append(
                    f"\\code{{{VT.esc(str(r['method']))}}} selects step 0 at "
                    f"SSIM {float(r['step0_val_ssim']):.4f} over a rejected checkpoint at "
                    f"SSIM {float(r['best_trained_val_ssim']):.4f} "
                    f"({float(r['best_trained_val_psnr']):.2f} dB vs "
                    f"{float(r['step0_val_psnr']):.2f} dB)")
        VT.latex_table(
            _p(a.dataset, "tables", f"tab_v2_stage2_{a.dataset}_guardrail.tex"),
            # Direction indicators on every column that IS a metric. `SSIM thresh.' gets
            # none on purpose: it is an eligibility bar, not a score to maximise.
            ["Model", r"linear $\uparrow$", r"step 0 (BraTS) $\uparrow$",
             r"best trained $\uparrow$", r"FT gain $\uparrow$",
             r"SSIM$_{\mathrm{best}}$ $\uparrow$", r"SSIM$_{0}$ $\uparrow$",
             "SSIM thresh.", "Guardrail rejected all?", "Selected step"],
            rows,
            f"{a.dataset} --- what fine-tuning actually bought, on VALIDATION. `step 0' is "
            f"the BraTS-pretrained model BEFORE any {a.dataset} fine-tuning; `best trained' "
            f"is the best fine-tuned checkpoint. The shared selection rule maximises "
            f"validation PSNR subject to $\mathrm{{SSIM}} \ge "
            f"\mathrm{{SSIM}}_{{\mathrm{{linear}}}} - 0.01$, with step 0 always eligible. "
            f"Where the guardrail rejects EVERY fine-tuned checkpoint the rule returns step "
            f"0, i.e.\ an un-fine-tuned model; those rows are additionally evaluated at "
            f"their best-trained checkpoint and reported as \code{{<model>\_besttrained}} "
            f"so a zero-shot result is never presented as a fine-tuned one."
            # The step-0 exemption can be perverse, and where it is, the table must say so:
            # a reader who sees only the selected PSNR would conclude the method fails at
            # that factor, when in fact it trained to a much better model that the rule
            # discarded in favour of one that is worse on BOTH metrics.
            + (" \\textbf{Note the step-0 exemption:} "
               + "; ".join(_g_perverse)
               + ". In each of those rows the selected model is worse than every rejected "
                 "checkpoint on SSIM as well as PSNR, so the low selected PSNR is an "
                 "artefact of the exemption and not evidence that the method cannot fit "
                 "this dataset -- read the \\code{<model>\\_besttrained} row for what "
                 "fine-tuning achieved." if _g_perverse else ""),
            f"tab:v2s2guard{a.dataset.lower()}", "l r r r r r r r c r",
            note="PSNR in dB, brain/foreground-masked, on missing slices, over the frozen "
                 "validation matrix. Higher is better.")

    json.dump(dict(dataset=a.dataset, common_support_families=common,
                   family_agnostic_methods=full, tables=outs,
                   n_rows=len(df), methods=sorted(df.method.unique())),
              open(_p(a.dataset, "tables", "aggregate_manifest.json"), "w"), indent=2)
    log(f"[aggregate:{a.dataset}] {len(outs)} tables; methods "
        f"{sorted(df.method.unique())}; common support {common}")




# ======================================================================= QUALITATIVE
def stage_qualitative(a):
    """Representative reconstructions as NIfTI, with the spatial metadata preserved.

    Case-selection rule, fixed in the config BEFORE any test metric is read: the
    MEDIAN-performing test volume by the IR3C fine-tuned model's PSNR at 1x1x4/U0, the
    WORST-performing volume (the challenging case), and the first test subject by ID. The
    same cases are used for every method.
    """
    import nibabel as nib
    ds = DSV.get(a.dataset)
    mkdirs(a.dataset)
    qdir = ensure(_p(a.dataset, "predictions", "qualitative"))
    ref = pd.read_csv(ds.results_csv, low_memory=False)
    ir3c = IR3C_METHOD[a.dataset]
    d = ref[(ref.region == "missing") & (ref.R == 4) & (ref.mask_family == "U0") &
            (ref.method == ir3c)].sort_values("psnr_masked").reset_index(drop=True)
    sp = ds.splits()
    first = ds.subject_of(sorted(sp["test"])[0])
    chosen = []
    for role, s in (("median", str(d.iloc[len(d) // 2].subject)),
                    ("challenging_worst", str(d.iloc[0].subject)),
                    ("first_by_id", first)):
        if s not in [c[1] for c in chosen]:
            chosen.append((role, s))
    json.dump(dict(dataset=a.dataset, rule=str(CFG.evaluation.qualitative.rule),
                   reference_method=ir3c,
                   cases=[dict(role=r, subject=s) for r, s in chosen]),
              open(_p(a.dataset, "metrics", "qualitative_case_selection.json"), "w"),
              indent=2)
    log(f"[qualitative:{a.dataset}] cases {chosen}")

    path_of = {ds.subject_of(f): f for f in sp["test"]}
    cells = [(int(r[0]), str(r[1])) for r in CFG.evaluation.qualitative.cells]
    index = []
    # load every trained model once
    loaded = []
    for model in ALL_MODELS:
        names = ([f"{model}_x{R}" for R in list(CFG.methods[model].scales)]
                 if bool(CFG.methods[model].get("per_scale"))
                 else (["SAINT_rfn"] if model == "SAINT" else ["ArSSR_slowlr"]))
        for name in names:
            selp = _p(a.dataset, "metrics", f"selected_{name}.json")
            if not os.path.exists(selp):
                continue
            sel = json.load(open(selp))
            ck = torch.load(os.path.join(rd(a.dataset), sel["selected_path"]),
                            map_location="cpu", weights_only=False)
            R = int(name.split("_x")[1]) if "_x" in name else None
            extra = {}
            if model == "I3Net":
                net, _, _ = build_i3net(a.dataset, R, load_brats=False)
            elif model == "ArSSR":
                net, _, _ = build_arssr(a.dataset, load_brats=False)
            elif model in ("DCSRN", "DCSRNmix"):
                net, _, _ = build_dcsrn(a.dataset, R, load_brats=False,
                                        mixed=(model == "DCSRNmix"))
                extra = dict(mode=_dcsrn_mode(a.dataset, R))
            elif model == "SAINT":
                net, _, _ = build_saint(a.dataset, 2, load_brats=False)
                extra = dict(stage=2)
            else:
                # Never silently build the wrong architecture. This branch used to be a
                # bare `else` meaning SAINT, so adding DCSRNmix to ALL_MODELS made the
                # qualitative stage construct an MSR_RDN and load a DCSRN checkpoint into
                # it -- a RuntimeError that failed the stage eight times and stopped the
                # whole chain. The same bare-else trap existed in preflight, smoke and
                # test; this one was missed when those were fixed.
                raise AssertionError(
                    f"stage_qualitative has no builder for model {model!r} "
                    f"(name {name!r}). Add one rather than letting it fall through.")
            net.load_state_dict(ck["state_dict"])
            net.eval()
            loaded.append((model, name, R, net, sel, extra))

    for role, subj in chosen:
        f = path_of[subj]
        prep = ds.prepare_one(f)
        gt = prep["vol01"]
        # preserve the source affine / header so orientation and spacing survive
        try:
            src = nib.load(f)
            aff = src.affine
            hdr = src.header.copy()
        except Exception:
            aff, hdr = np.eye(4), None

        def save(vol, fn):
            img = nib.Nifti1Image(np.asarray(vol, np.float32), aff)
            nib.save(img, os.path.join(qdir, fn))

        save(gt, f"{a.dataset}_{subj}_groundtruth.nii.gz")
        index.append(dict(dataset=a.dataset, role=role, subject=subj, R="", mask_family="",
                          kind="groundtruth", method="", checkpoint="",
                          file=f"{a.dataset}_{subj}_groundtruth.nii.gz"))
        for (R, fam) in cells:
            ret = [z for Rq, fq, z in ds.grid([R], [fam], "test") if Rq == R and fq == fam][0]
            sparse = np.zeros_like(gt)
            for r in ret:
                sparse[:, :, int(r)] = gt[:, :, int(r)]
            x0 = ds.interpolate_baseline(gt, ret, "linear")
            for tag, vol in (("sparseinput", sparse), ("initinterp_linear", x0)):
                fn = f"{a.dataset}_{subj}_R{R}_{fam}_{tag}.nii.gz"
                save(vol, fn)
                index.append(dict(dataset=a.dataset, role=role, subject=subj, R=R,
                                  mask_family=fam, kind=tag, method="", checkpoint="",
                                  file=fn))
            for (model, name, Rm, net, sel, extra) in loaded:
                if Rm is not None and Rm != R:
                    continue
                if not BV.applicable(model, R, fam):
                    continue
                recon = _recon_fn(ds, model, net, Rm if Rm is not None else R, a.dataset,
                                  extra)
                x = recon(gt, ret, R, fam)
                ckid = f"step{int(sel['selected_step']):06d}"
                fn = f"{a.dataset}_{subj}_R{R}_{fam}_{name}_{ckid}.nii.gz"
                save(x, fn)
                fne = f"{a.dataset}_{subj}_R{R}_{fam}_{name}_{ckid}_abserror.nii.gz"
                save(np.abs(x - gt), fne)
                index += [dict(dataset=a.dataset, role=role, subject=subj, R=R,
                               mask_family=fam, kind="reconstruction", method=name,
                               checkpoint=ckid, file=fn),
                          dict(dataset=a.dataset, role=role, subject=subj, R=R,
                               mask_family=fam, kind="abs_error_map", method=name,
                               checkpoint=ckid, file=fne)]
        del prep, gt
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame(index).to_csv(_p(a.dataset, "metrics", "qualitative_index.csv"),
                               index=False)
    log(f"[qualitative:{a.dataset}] wrote {len(index)} NIfTI files")


STAGE_FNS = dict(setup=stage_setup, preflight=stage_preflight, smoke=stage_smoke,
                 train=stage_train, dcsrn_mode=stage_dcsrn_mode, test=stage_test,
                 aggregate=stage_aggregate, qualitative=stage_qualitative,
                 selection_audit=stage_selection_audit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["OAIZIB", "IXI"])
    ap.add_argument("--model", default=None, choices=ALL_MODELS)
    ap.add_argument("--scale", type=int, default=None)
    ap.add_argument("--stages", default="setup")
    ap.add_argument("--stop-step", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--val-subjects", type=int, default=None)
    ap.add_argument("--limit-subjects", type=int, default=0)
    a = ap.parse_args()
    P.seed_everything(SEED)
    for s in [x.strip() for x in a.stages.split(",") if x.strip()]:
        assert s in STAGE_FNS, f"unknown stage {s}; expected {sorted(STAGE_FNS)}"
        rec = ML.start(f"stage2_finetune:{a.dataset}:{s}" +
                       (f":{a.model}" if a.model else ""),
                       config=os.path.relpath(CFG_PATH, PROJECT),
                       dataset=a.dataset, seed=SEED, precision="see per-method config",
                       split=str(dcfg(a.dataset).reference_ir3c_run))
        t0 = time.time()
        try:
            log(f"\n=================== stage {s} ({a.dataset}) ===================")
            STAGE_FNS[s](a)
            ML.finish(rec, status="success", outputs=[rd(a.dataset)],
                      result=dict(stage=s, seconds=round(time.time() - t0, 1)))
        except Exception:
            traceback.print_exc()
            ML.finish(rec, status="failed", error=traceback.format_exc())
            raise
        log(f"[stage2] {s} done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
