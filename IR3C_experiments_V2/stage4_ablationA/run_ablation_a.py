#!/usr/bin/env python
"""
IR3C_experiments_V2 / Stage 4 -- Ablation A (anchor decomposition) ONLY.

    python run_ablation_a.py --stages setup,preflight,sanity
    python run_ablation_a.py --stages train --arm A1_unbounded --stop-epoch 10
    python run_ablation_a.py --stages curves
    python run_ablation_a.py --stages select,test_models,aggregate,qualitative,report

Ablations B and C of `IR3C_ablations_V2.md` are deliberately NOT implemented in this
driver: `--ablation` does not exist and no B/C arm can be constructed.

Stages
------
  setup        directories, per-arm configs + config-diff audit, shared init, frozen
               splits and masks, environment, pre-registration
  preflight    the blocking gates of IR3C_ablations_V2.md 6.3 (those that apply to A)
  sanity       per-arm gate: composition identity, tiny-subset overfit
  train        one arm  (--arm, --stop-epoch, --enforce-patience); resumable
  curves       training/validation curves + plateau analysis  (NO test data read)
  select       checkpoint selection, validation only, control arm as SSIM guardrail
  test_models  the frozen 88 x 7 x 4 test grid, all four arms
  aggregate    per-volume CSV, per-slice tables, paired statistics
  qualitative  montages / error maps / representative NIfTI
  report       LaTeX fragment + inline macros
"""
from __future__ import annotations
import argparse
import gc
import glob
import hashlib
import json
import os
import platform
import subprocess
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

from ir3c_v2 import masterlog as ML                                     # noqa: E402
from ir3c_v2.v2paths import PROJECT, STAGE4, CONFIGS, ABL1_RUN, ensure  # noqa: E402

import image_residual as IR                                            # noqa: E402
import ir1_audit_common as AC                                          # noqa: E402
import ir2_components as C                                             # noqa: E402
from comparisons import protocol as P                                   # noqa: E402

from ir3c_ablations_v2 import arms as A                                 # noqa: E402
from ir3c_ablations_v2 import composition as CM                        # noqa: E402
from ir3c_ablations_v2 import trainer_v2a as T                         # noqa: E402

EXP = A.EXPERIMENT_ID
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SHARED_CFG = os.path.join(CONFIGS, f"{EXP}_experiment_config.yaml")

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=SHARED_CFG)
ap.add_argument("--stages", default="setup")
ap.add_argument("--arm", default=None, choices=A.ALL_ARMS)
ap.add_argument("--stop-epoch", type=int, default=None)
ap.add_argument("--enforce-patience", action="store_true")
ap.add_argument("--limit-subjects", type=int, default=0)
ap.add_argument("--limit-train", type=int, default=0,
                help="DEBUG ONLY: truncate the training set. Never used for a reported run.")
ap.add_argument("--overwrite", action="store_true")
args = ap.parse_args()

# ---------------------------------------------------------------------------------------
# Stage 4 can be DROPPED from the local queue. Aleena decided on 2026-09-28 to delegate the
# ablations to the collaborator's HPC cluster (hpc_ir3c_ablations_v2.tar.gz +
# HANDOVER_IR3C_ABLATIONS.md), because this machine has one GPU and ArSSR plus DCSRNmix
# already own ~108 h of it.
#
# The guard lives HERE, in the driver, rather than in run_v2_chain.sh, because the chain
# process already running had parsed its own function bodies at load time and can never see
# an edit to that script -- but every `$PY run_ablation_a.py` is a fresh process, so this
# takes effect immediately for the live chain too.
#
# It exits 0 so the chain proceeds to stages 5 and 6, and it does NOT create any artefact:
# nothing downstream may mistake a dropped stage for a completed one. Stage 5 reports the
# Ablation A deliverables as delegated, and Stage 6's Ablation A inputs are
# existence-checked, so both stay truthful. Delete the sentinel to re-enable.
# ---------------------------------------------------------------------------------------
_DROP = os.path.join(V2ROOT if "V2ROOT" in dir() else os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))), ".stage4_dropped")
if os.path.exists(_DROP) and args.stages != "setup_force":
    print("=" * 88, flush=True)
    print("[stage4] DROPPED FROM THE LOCAL QUEUE -- not run, not failed.", flush=True)
    print(f"[stage4] sentinel: {_DROP}", flush=True)
    print(open(_DROP).read().rstrip(), flush=True)
    print(f"[stage4] requested stages were: {args.stages}"
          + (f" (arm {args.arm})" if args.arm else ""), flush=True)
    print("[stage4] exiting 0 so the chain continues to stages 5 and 6. No artefact was "
          "written, so nothing downstream can mistake this for a completed stage.",
          flush=True)
    print("=" * 88, flush=True)
    raise SystemExit(0)

CFG = OmegaConf.load(args.config)
STAGES = [s.strip() for s in args.stages.split(",") if s.strip()]
ARMS = list(CFG.arms)
TRAIN_ARMS = list(CFG.train_arms)
CONTROL = str(CFG.control_arm)
D = int(CFG.depth)
SEED = int(CFG.seed)
RD = os.path.join(PROJECT, str(CFG.output_dir))
IR1_RUN = os.path.join(PROJECT, str(CFG.ir1_run))


def log(*a):
    print(*a, flush=True)


def _p(*a):
    return os.path.join(RD, *a)


def mkdirs():
    for s in ["config", "logs", "metrics", "tables", "figures", "provenance", "reports",
              "predictions", "checkpoints"] + \
             [f"checkpoints/{a}" for a in ARMS] + [f"predictions/{a}" for a in ARMS]:
        ensure(_p(s))


def arm_cfg_path(arm):
    return os.path.join(CONFIGS, f"{EXP}_{arm}.yaml")


def load_arm_cfg(arm):
    return OmegaConf.load(arm_cfg_path(arm))


def shared_init():
    """The ablation-1 shared seed-42 initialisation, read-only."""
    ck = torch.load(os.path.join(PROJECT, str(CFG.shared_init)), map_location="cpu",
                    weights_only=False)
    return ck


def build_arm(arm, device=DEVICE):
    ck = shared_init()
    model = CM.build_arm_model(arm, ck["residual_scale"], ck["arch"], device,
                               shared_state=ck["state_dict"],
                               head_seed=int(CFG.arm_head_init_seed))
    return model, ck


def val_matrix():
    grid, _ = P.eval_grid(list(CFG.strides), list(CFG.val_matrix_families), D)
    return grid


def test_cells():
    grid, _ = P.eval_grid(list(CFG.test_strides), list(CFG.test_families), D)
    return grid


def _test_files():
    sp = P.load_splits()
    return sp["test"][:args.limit_subjects] if args.limit_subjects else sp["test"]


# =================================================================== SETUP
def stage_setup():
    mkdirs()
    shared = OmegaConf.to_container(CFG, resolve=True)
    allowed = {"arm", "run_name", "output_dir", "arm_anchor", "arm_bound",
               "arm_head_init", "arm_note"}
    written = {}
    for arm in ARMS:
        spec = A.ARMS[arm]
        c = dict(shared)
        c["arm"] = arm
        c["arm_anchor"] = bool(spec["anchor"])
        c["arm_bound"] = spec["bound"]
        c["arm_head_init"] = spec["head_init"]
        c["run_name"] = f"{EXP}_{arm}"
        c["arm_note"] = ("Generated from "
                         f"configs/{EXP}_experiment_config.yaml by run_ablation_a.py "
                         "setup. Edit the shared config, never this file. Declared keys "
                         f"for this arm: {spec['declared_keys']}")
        OmegaConf.save(OmegaConf.create(c), arm_cfg_path(arm))
        written[arm] = c

    def flat(d, pre=""):
        out = {}
        for k, v in d.items():
            key = f"{pre}{k}"
            if isinstance(v, dict):
                out.update(flat(v, key + "."))
            else:
                out[key] = v
        return out

    diffs, offenders = {}, set()
    keys = sorted(set().union(*[set(flat(c)) for c in written.values()]))
    for k in keys:
        vals = {a_: flat(written[a_]).get(k, "<absent>") for a_ in ARMS}
        if len(set(map(repr, vals.values()))) > 1:
            diffs[k] = vals
            if k.split(".")[0] not in allowed:
                offenders.add(k)
    # each arm's declared keys must be exactly the composition keys it changes
    declared_ok = {}
    for arm in ARMS:
        spec = A.ARMS[arm]
        base = A.ARMS[CONTROL]
        actual = sorted([k for k, attr in (("arm_anchor", "anchor"), ("arm_bound", "bound"),
                                           ("arm_head_init", "head_init"))
                         if spec[attr] != base[attr]])
        declared_ok[arm] = dict(declared=sorted(spec["declared_keys"]), actual=actual,
                                match=sorted(spec["declared_keys"]) == actual)
    json.dump(dict(allowed_to_differ=sorted(allowed), differing_keys=sorted(diffs),
                   unexpected_differences=sorted(offenders), detail=diffs,
                   declared_vs_actual=declared_ok,
                   verdict="PASS" if (not offenders and
                                      all(v["match"] for v in declared_ok.values()))
                   else "FAIL"),
              open(_p("provenance", "config_diff_audit.json"), "w"), indent=2, default=str)
    assert not offenders, f"arm configs differ in unexpected keys: {sorted(offenders)}"
    assert all(v["match"] for v in declared_ok.values()), \
        f"declared keys do not match the actual composition change: {declared_ok}"
    log(f"[setup] {len(ARMS)} arm configs differ only in {sorted(diffs)}")

    # --- the shared initialisation, and each arm's realised init shas ---
    ck = shared_init()
    shared_sha = ck.get("state_dict_sha256") or T.state_sha(ck["state_dict"])
    man1 = json.load(open(os.path.join(
        ABL1_RUN, "provenance", "IR3C_brats_ablation1_initialization_manifest.json")))
    recorded = man1["shared_initial_state_dict_sha256"]
    body_sha_shared = T.state_sha(CM.body_state(ck["state_dict"]))
    per_arm = {}
    for arm in ARMS:
        model, _ = build_arm(arm)
        sd = model.state_dict()
        per_arm[arm] = dict(full_sha256=T.state_sha(sd),
                            body_sha256=T.state_sha(CM.body_state(sd)),
                            head_init=A.ARMS[arm]["head_init"],
                            head_weight_absmax=float(model.head.weight.abs().max()),
                            head_bias_absmax=float(model.head.bias.abs().max()),
                            n_parameters=int(sum(p.numel() for p in model.parameters())))
        del model
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    json.dump(dict(
        experiment_id=EXP, ablation="A_anchor",
        shared_init_file=str(CFG.shared_init),
        shared_initial_state_dict_sha256=shared_sha,
        ablation1_recorded_sha256=recorded,
        sha_matches_ablation1_manifest=bool(shared_sha == recorded),
        shared_unet_body_sha256=body_sha_shared,
        residual_scale=float(ck["residual_scale"]),
        model_initialization_seed=int(CFG.model_initialization_seed),
        arm_head_init_seed=int(CFG.arm_head_init_seed),
        per_arm=per_arm,
        control_arm=CONTROL,
        control_checkpoint=str(CFG.control_checkpoint),
        control_reused_not_retrained=True,
        arms_trained_here=TRAIN_ARMS,
        trained_from_scratch=True,
        fine_tuned_from_checkpoint=None),
        open(_p("provenance", f"{EXP}_initialization_manifest.json"), "w"), indent=2,
        default=str)
    log(f"[setup] shared init sha {shared_sha[:16]} (ablation1 manifest: "
        f"{recorded[:16]}, match={shared_sha == recorded}); body sha "
        f"{body_sha_shared[:16]}")
    for arm in ARMS:
        log(f"  {arm}: body {per_arm[arm]['body_sha256'][:12]}  "
            f"head |w|max {per_arm[arm]['head_weight_absmax']:.6f}  "
            f"({per_arm[arm]['head_init']})")

    # --- frozen splits + masks, reused read-only ---
    sp = P.load_splits()
    payload = {k: dict(n=len(v), subjects=[P.subject_of(x) for x in v],
                       source_file=os.path.relpath(P.SPLIT_FILES[k], PROJECT),
                       source_sha256=AC.sha_file(P.SPLIT_FILES[k]))
               for k, v in sp.items()}
    payload["_note"] = ("Inherited VERBATIM from ablation 1 via "
                        "comparisons.protocol.load_splits(). Not regenerated.")
    json.dump(payload, open(_p("config", "splits.json"), "w"), indent=2)
    rows = P.freeze_masks(_p("config"))
    hist = {m["key"]: m["sha256"] for m in
            json.load(open(os.path.join(PROJECT, str(CFG.ir3c_run),
                                        "masks_manifest.json")))["masks"]}
    mism = [r["key"] for r in rows if hist.get(r["key"]) != r["sha256"]]
    json.dump(dict(n_masks=len(rows), mismatched_vs_historical_IR3C=mism,
                   verdict="PASS" if not mism else "FAIL",
                   note="One mask per (R, family), shared by every subject and every arm."),
              open(_p("provenance", "mask_identity_audit.json"), "w"), indent=2)
    assert not mism, f"frozen masks differ from the historical IR3C masks: {mism}"
    log(f"[setup] splits frozen (1251/6/88); {len(rows)} masks match the historical shas")

    # --- environment ---
    env = dict(experiment_id=EXP, date=time.strftime("%Y-%m-%d %H:%M:%S"),
               python=platform.python_version(), torch=torch.__version__,
               cuda=torch.version.cuda, numpy=np.__version__, pandas=pd.__version__,
               gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
               platform=platform.platform(), hostname=platform.node(),
               conda_env=os.environ.get("CONDA_DEFAULT_ENV", sys.prefix),
               executable=sys.executable)
    for m in ("scipy", "skimage", "monai"):
        try:
            env[m] = getattr(__import__(m), "__version__", "?")
        except Exception:
            pass
    try:
        env["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT,
                                                    stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        env["git_commit"] = "not a git repository"
    json.dump(env, open(_p("provenance", f"{EXP}_environment.json"), "w"), indent=2)

    # --- run manifest incl. the PRE-REGISTRATION (before any training) ---
    json.dump(dict(experiment_id=EXP, experiment_series="IR3C_experiments_V2",
                   ablation="A_anchor",
                   ablation_variable="residual_anchoring_mechanism",
                   arms={a_: A.ARMS[a_] for a_ in ARMS},
                   contrasts=A.CONTRASTS,
                   pre_registration=A.PRE_REGISTRATION,
                   noise_floor=A.NOISE_FLOOR,
                   ablations_B_and_C="NOT run, not configured, not reported",
                   control_reused_from=str(CFG.control_checkpoint),
                   staged_training=OmegaConf.to_container(CFG.staged_training, resolve=True),
                   early_stopping=OmegaConf.to_container(CFG.early_stopping, resolve=True),
                   statistics=OmegaConf.to_container(CFG.statistics, resolve=True),
                   downstream_task=False, lpips="not_in_protocol",
                   date=time.strftime("%Y-%m-%d")),
              open(_p("run_manifest.json"), "w"), indent=2, default=str)
    log("[setup] done; pre-registration recorded in run_manifest.json")


# =================================================================== PREFLIGHT
def stage_preflight():
    mkdirs()
    rows = []

    def chk(name, ok, detail="", blocking=True):
        rows.append(dict(test=name, passed=bool(ok), blocking=bool(blocking),
                         detail=str(detail)[:600]))
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # 1. shared init identity
    ck = shared_init()
    sha = ck.get("state_dict_sha256") or T.state_sha(ck["state_dict"])
    man1 = json.load(open(os.path.join(
        ABL1_RUN, "provenance", "IR3C_brats_ablation1_initialization_manifest.json")))
    chk("gate1_shared_init_sha_matches_ablation1",
        sha == man1["shared_initial_state_dict_sha256"],
        f"{sha[:16]} vs {man1['shared_initial_state_dict_sha256'][:16]}")
    body = T.state_sha(CM.body_state(ck["state_dict"]))
    bodies = {}
    for arm in ARMS:
        model, _ = build_arm(arm)
        bodies[arm] = T.state_sha(CM.body_state(model.state_dict()))
        del model
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    chk("gate1b_unet_body_identical_across_arms",
        len(set(bodies.values())) == 1 and body in set(bodies.values()),
        f"all arms share body sha {body[:16]} (A2/A3 differ only in the head)")

    # 2. config-diff audit already written by setup
    aud = json.load(open(_p("provenance", "config_diff_audit.json")))
    chk("gate2_config_diff_audit", aud["verdict"] == "PASS",
        f"differing keys {aud['differing_keys']}")

    # 3. control reuse is valid: reload it and reproduce its recorded epoch-25 validation
    ctrl = os.path.join(PROJECT, str(CFG.control_checkpoint))
    cck = torch.load(ctrl, map_location="cpu", weights_only=False)
    rec_psnr = float(cck.get("macro_psnr", float("nan")))
    rec_ssim = float(cck.get("macro_ssim", float("nan")))
    hist_csv = os.path.join(ABL1_RUN, "logs",
                            "IR3C_brats_ablation1_training_log_linear.csv")
    hist_ok, hist_detail = False, "training log not found"
    if os.path.exists(hist_csv):
        h = pd.read_csv(hist_csv)
        r = h[h.epoch == 25]
        if len(r):
            hp, hs = float(r.macro_psnr.iloc[0]), float(r.macro_ssim.iloc[0])
            hist_ok = (abs(hp - rec_psnr) < 1e-12 and abs(hs - rec_ssim) < 1e-12)
            hist_detail = (f"checkpoint PSNR {rec_psnr:.10f} / SSIM {rec_ssim:.10f} vs "
                           f"training log {hp:.10f} / {hs:.10f}")
    chk("gate3_control_checkpoint_metrics_bit_exact", hist_ok, hist_detail)
    chk("gate3b_control_is_epoch25_of_the_linear_arm",
        int(cck.get("epoch", -1)) == 25 and
        str(cck.get("initial_interpolation", "")) == "linear",
        f"epoch={cck.get('epoch')} interpolation={cck.get('initial_interpolation')}")

    # 4. baseline reproduction: the interpolants are the shared protocol's, not new code
    sp = P.load_splits()
    prep = P.prepare_one(sp["val"][0])
    gt = prep["vol01"]
    ret = P.build_mask(D, 4, "U0")
    a_ = P.interpolate_baseline(gt, ret, "linear", D)
    b_ = IR.inputs.linear_interp_volume(gt, ret, D).astype(np.float32)
    chk("gate4_linear_interpolant_is_the_shared_object",
        float(np.abs(a_ - b_).max()) == 0.0,
        f"max|protocol - image_residual| = {float(np.abs(a_ - b_).max()):.3e}")

    # 5. composition identity per arm
    cells = [(4, "U0", ret)]
    comp = {}
    for arm in ARMS:
        model, _ = build_arm(arm)
        x, x0, delta, meta = CM.reconstruct_arm(arm, model, gt, ret, D, DEVICE)
        miss = np.asarray(sorted(int(z) for z in IR.masks.missing_of(ret, D)))
        gap = float(np.abs(x[:, :, miss] - x0[:, :, miss]).max())
        comp[arm] = dict(max_abs_pred_minus_x0_missing=gap,
                         anchor=meta["anchor"], bound=meta["bound"],
                         head_init=meta["head_init"], hardcopy=meta["hardcopy"])
        acq_exact = float(np.abs(x[:, :, np.asarray(sorted(int(r) for r in ret))] -
                                 gt[:, :, np.asarray(sorted(int(r) for r in ret))]).max())
        comp[arm]["max_abs_acquired_minus_gt"] = acq_exact
        del model
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    zero_arms = [a_ for a_ in ARMS
                 if A.ARMS[a_]["head_init"] == "zero" and A.ARMS[a_]["anchor"]]
    chk("gate5_zero_init_anchored_arms_reproduce_x0",
        all(comp[a_]["max_abs_pred_minus_x0_missing"] < 1e-6 for a_ in zero_arms),
        {a_: f"{comp[a_]['max_abs_pred_minus_x0_missing']:.3e}" for a_ in zero_arms})
    other = [a_ for a_ in ARMS if a_ not in zero_arms]
    chk("gate5b_nonzero_init_arms_measured_not_asserted", True, blocking=False,
        detail={a_: f"max|x_pred-x0| = {comp[a_]['max_abs_pred_minus_x0_missing']:.6f}"
                for a_ in other})
    chk("gate5c_hardcopy_exact_for_every_arm",
        all(comp[a_]["max_abs_acquired_minus_gt"] == 0.0 for a_ in ARMS),
        {a_: comp[a_]["max_abs_acquired_minus_gt"] for a_ in ARMS})
    json.dump(comp, open(_p("provenance", "composition_identity.json"), "w"), indent=2,
              default=str)

    # 5d. the A0 path here is bit-identical to the PROTECTED original
    from ir3c_ablation1 import components_ablation1 as CA
    model, _ = build_arm(CONTROL)
    xa, x0a, da, _ = CM.reconstruct_arm(CONTROL, model, gt, ret, D, DEVICE)
    xb, x0b, db, _ = CA.reconstruct_x0(model, gt, ret, D, DEVICE, "linear")
    chk("gate5d_A0_path_bit_identical_to_protected_original",
        float(np.abs(xa - xb).max()) == 0.0 and float(np.abs(x0a - x0b).max()) == 0.0,
        f"max|dx| = {float(np.abs(xa - xb).max()):.3e}  "
        f"max|dx0| = {float(np.abs(x0a - x0b).max()):.3e}")
    # and the training-path composition too
    x6, x_lin, missing_hw_d = C.build_channels_ir2(gt, ret, D)
    t6 = torch.from_numpy(x6)[None, :, :24, :64, :64].to(DEVICE)
    tl = torch.from_numpy(np.moveaxis(x_lin, 2, 0))[None, None, :24, :64, :64].to(DEVICE)
    tm = torch.from_numpy(np.moveaxis(missing_hw_d, 2, 0))[None, None, :24, :64, :64].to(DEVICE)
    with torch.no_grad():
        pa, dva = CM.forward_padded_arm(CONTROL, model, t6, tl, tm, clip=True)
        pb, dvb = C.forward_padded(model, t6, tl, tm, clip=True)
    chk("gate5e_A0_training_composition_bit_identical",
        float((pa - pb).abs().max()) == 0.0 and float((dva - dvb).abs().max()) == 0.0,
        f"max|dx| = {float((pa - pb).abs().max()):.3e}  "
        f"max|ddelta| = {float((dva - dvb).abs().max()):.3e}")
    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # 7. splits and masks are the frozen ablation-1 objects
    splits = json.load(open(_p("config", "splits.json")))
    chk("gate7_splits_are_the_frozen_objects",
        splits["train"]["n"] == 1251 and splits["val"]["n"] == 6 and splits["test"]["n"] == 88,
        f"{splits['train']['n']}/{splits['val']['n']}/{splits['test']['n']}")
    ma = json.load(open(_p("provenance", "mask_identity_audit.json")))
    chk("gate7b_masks_match_historical_shas", ma["verdict"] == "PASS",
        f"{ma['n_masks']} masks, mismatches {ma['mismatched_vs_historical_IR3C']}")

    # 8. Ablations B and C are absent
    chk("gate8_only_ablation_A_is_configured",
        set(ARMS) == set(A.ALL_ARMS) and all(a_.startswith("A") for a_ in ARMS),
        f"arms = {ARMS}; no B or C arm exists in this driver")

    df = pd.DataFrame(rows)
    df.to_csv(_p("provenance", "preflight_tests.csv"), index=False)
    bad = df[(~df.passed) & df.blocking]
    log(f"[preflight] {int(df.passed.sum())}/{len(df)} passed, {len(bad)} blocking failures")
    assert bad.empty, f"blocking preflight failures:\n{bad.to_string(index=False)}"


# =================================================================== SANITY
def stage_sanity():
    mkdirs()
    cfg = OmegaConf.to_container(CFG, resolve=True)
    sp = P.load_splits()
    preps = [P.prepare_one(sp["val"][0]), P.prepare_one(sp["val"][1])]
    ret = P.build_mask(D, 4, "U0")
    rows = []
    steps = int(os.environ.get("ABLA_OVERFIT_STEPS", 120))
    for arm in ARMS:
        model, _ = build_arm(arm)
        opt = torch.optim.AdamW(model.parameters(), lr=float(CFG.lr),
                                weight_decay=float(CFG.weight_decay))
        scaler = torch.cuda.amp.GradScaler(enabled=bool(CFG.amp))
        rng = np.random.RandomState(SEED)
        losses = []
        model.train()
        pr = C.profiles_log(ret, D)
        x0v = IR.inputs.linear_interp_volume(preps[0]["vol01"], ret, D)
        for s in range(steps):
            batch = [C.build_patch_ir2(preps[i % 2]["vol01"], x0v if i % 2 == 0 else
                                       IR.inputs.linear_interp_volume(preps[1]["vol01"],
                                                                     ret, D),
                                       pr, D, 0, 0, 96, 96) for i in range(2)]
            acc = [[] for _ in range(5)]
            for bb in batch:
                for i, arr in enumerate(bb):
                    acc[i].append(arr)
            t = [torch.from_numpy(np.stack(x)).to(DEVICE) for x in acc]
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(CFG.amp)):
                xp, dv = CM.forward_padded_arm(arm, model, t[0], t[2], t[3], clip=True)
                loss, terms = C.ir2_loss(xp.float(), dv.float(), t[1], t[3], t[4],
                                         float(CFG.lambda_structure),
                                         float(CFG.w_background))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(CFG.grad_clip))
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss))
        first = float(np.mean(losses[:10]))
        last = float(np.mean(losses[-10:]))
        drop = (first - last) / max(1e-12, first)
        rows.append(dict(arm=arm, test="tiny_subset_overfit_loss_drop",
                         passed=bool(last < first), blocking=True,
                         detail=f"loss {first:.5f} -> {last:.5f} ({100*drop:.1f} % drop) "
                                f"over {steps} steps on 2 volumes",
                         first10=first, last10=last, drop_frac=drop,
                         finite=bool(np.isfinite(losses).all())))
        log(f"  [{'PASS' if last < first else 'FAIL'}] {arm} overfit: {first:.5f} -> "
            f"{last:.5f} ({100*drop:.1f} %)")
        del model, opt
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(_p("provenance", "sanity_tests.csv"), index=False)
    bad = df[(~df.passed) & df.blocking]
    log(f"[sanity] {int(df.passed.sum())}/{len(df)} passed, {len(bad)} blocking failures")
    assert bad.empty, f"blocking sanity failures:\n{bad.to_string(index=False)}"


# =================================================================== TRAIN
def stage_train():
    assert args.arm in TRAIN_ARMS, \
        (f"--arm must be one of {TRAIN_ARMS}; {CONTROL} is REUSED from ablation 1 and is "
         f"never retrained")
    arm = args.arm
    mkdirs()
    cfg = OmegaConf.to_container(load_arm_cfg(arm), resolve=True)
    model, ck = build_arm(arm)
    init_sha = ck.get("state_dict_sha256") or T.state_sha(ck["state_dict"])
    body_sha = T.state_sha(CM.body_state(ck["state_dict"]))
    sp = P.load_splits()
    tr_files = sp["train"][:args.limit_train] if args.limit_train else sp["train"]
    if args.limit_train:
        log(f"[train:{arm}] *** DEBUG: training set truncated to {len(tr_files)} "
            f"subjects -- this run must not be reported ***")
    log(f"[train:{arm}] preparing {len(tr_files)} train / {len(sp['val'])} val volumes ...")
    t0 = time.time()
    train_preps = P.prepare(tr_files)
    val_preps = P.prepare(sp["val"])
    log(f"[train:{arm}] ready in {time.time()-t0:.1f}s")
    stop = int(args.stop_epoch or CFG.staged_training.stage1_epochs)
    out = T.train_arm(arm, model, train_preps, val_preps, val_matrix(), cfg, RD, DEVICE,
                      init_sha=init_sha, body_sha=body_sha, stop_epoch=stop,
                      enforce_patience=bool(args.enforce_patience), log=log)
    json.dump(dict(arm=arm, stop_epoch=stop,
                   enforce_patience=bool(args.enforce_patience),
                   stopped_by=out["stopped_by"], last_epoch=out["last_epoch"],
                   total_steps_done=out["total_steps_done"],
                   amp_skipped=out["amp_skipped"],
                   amp_skipped_fraction=out["amp_skipped_fraction"],
                   diverged=out["diverged"],
                   shared_init_sha256=init_sha, unet_body_sha256=body_sha),
              open(_p("logs", f"train_summary_{arm}.json"), "w"), indent=2)
    del model, train_preps, val_preps
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# =================================================================== CURVES (no test data)
def stage_curves():
    """Training/validation curves + the plateau analysis that drives the JOINT continuation
    decision. Reads VALIDATION only -- the test set is never touched here."""
    from ir3c_ablations_v2 import reporting_v2a as RP
    mkdirs()
    md = float(CFG.early_stopping.min_delta_db)
    pat = int(CFG.early_stopping.patience)
    curves, summary = RP.training_behaviour(RD, arms=ARMS, control=CONTROL,
                                            abl1_run=ABL1_RUN)
    if curves.empty:
        log("[curves] nothing to analyse yet")
        return
    curves.to_csv(_p("logs", f"{EXP}_training_curves.csv"), index=False)
    rows = []
    for arm in ARMS:
        h = curves[curves.arm == arm].sort_values("epoch")
        tr = h[h.epoch > 0]
        if tr.empty:
            continue
        best_so_far, stale = -np.inf, 0
        for _, r in tr.iterrows():
            if r.macro_psnr - best_so_far > md:
                best_so_far = r.macro_psnr
                stale = 0
            else:
                stale += 1
        tail = tr.tail(min(3, len(tr)))
        slope = (float(np.polyfit(tail.epoch, tail.macro_psnr, 1)[0]) if len(tail) > 1
                 else float("nan"))
        rows.append(dict(arm=arm, epochs_done=int(tr.epoch.max()),
                         best_epoch=int(tr.loc[tr.macro_psnr.idxmax(), "epoch"]),
                         best_val_macro_psnr=float(tr.macro_psnr.max()),
                         last_val_macro_psnr=float(
                             tr[tr.epoch == tr.epoch.max()].macro_psnr.iloc[0]),
                         last3_epoch_slope_db=slope,
                         stale_epochs_under_rule=int(stale), patience=pat,
                         min_delta_db=md, plateaued=bool(stale >= pat),
                         mean_epoch_seconds=float(tr.epoch_seconds.mean())
                         if "epoch_seconds" in tr else float("nan"),
                         reused=bool(A.ARMS[arm]["reused"])))
    dec = pd.DataFrame(rows)
    dec.to_csv(_p("metrics", "training_curve_analysis.csv"), index=False)
    summary.to_csv(_p("metrics", "training_behaviour_summary.csv"), index=False)
    trained = dec[~dec.reused]
    cont = bool((~trained.plateaued).any()) if len(trained) else False
    verdict = dict(
        rule=f"plateau := no improvement > {md} dB for {pat} consecutive validation epochs",
        per_arm=dec.set_index("arm")[["epochs_done", "best_epoch", "best_val_macro_psnr",
                                     "last3_epoch_slope_db", "stale_epochs_under_rule",
                                     "plateaued"]].to_dict("index"),
        all_plateaued=bool(trained.plateaued.all()) if len(trained) else None,
        continue_all_arms=cont,
        decision=("CONTINUE every trained arm to the 25-epoch maximum under the shared "
                  "patience rule" if cont else
                  "STOP: every trained arm has plateaued; keep these checkpoints"),
        joint_decision_note=("The decision applies to ALL trained arms or to none, so no "
                            "arm receives a different epoch budget. The control arm is "
                            "already at 25 epochs (reused from ablation 1)."),
        control_arm_epochs=25, test_set_touched=False)
    json.dump(verdict, open(_p("metrics", "continuation_decision.json"), "w"), indent=2,
              default=str)
    log(json.dumps(verdict, indent=2, default=str))
    RP.plot_curves(curves, _p("figures", f"{EXP}_training_curves.png"), control=CONTROL)
    log(f"[curves] wrote figures/{EXP}_training_curves.png")


# =================================================================== SELECT
def stage_select():
    """Checkpoint selection on VALIDATION only, with the CONTROL arm's macro SSIM as the
    guardrail reference for every arm (the ablation-1 rule, unchanged)."""
    mkdirs()
    slack = float(CFG.selection.guardrail_slack)
    # the control's validation macro SSIM at its selected (epoch-25) checkpoint
    cck = torch.load(os.path.join(PROJECT, str(CFG.control_checkpoint)),
                     map_location="cpu", weights_only=False)
    ctrl_ssim = float(cck["macro_ssim"])
    ctrl_sel = dict(arm=CONTROL, selected_epoch=int(cck["epoch"]),
                    selected_step=int(cck["step"]),
                    selected_path=os.path.relpath(
                        os.path.join(PROJECT, str(CFG.control_checkpoint)), RD),
                    selected_macro_psnr=float(cck["macro_psnr"]),
                    selected_macro_ssim=ctrl_ssim,
                    selected_macro_ssim_bbox=float(cck.get("macro_ssim_bbox", float("nan"))),
                    selected_bg_haze=float(cck.get("bg_haze", float("nan"))),
                    reused=True, control=True,
                    source="runs/IR3C_brats_ablation1/checkpoints/linear/epoch025.pt",
                    note="REUSED, not retrained; its checkpoint IS ablation 1's selected "
                         "linear arm at the shared 25-epoch budget")
    json.dump(ctrl_sel, open(_p("metrics", f"selected_{CONTROL}.json"), "w"), indent=2)
    out = {CONTROL: ctrl_sel}
    for arm in TRAIN_ARMS:
        f = _p("logs", f"checkpoint_selection_{arm}.csv")
        if not os.path.exists(f):
            log(f"[select] {arm}: no candidates yet")
            continue
        per = pd.read_csv(f).to_dict("records")
        df, sel = T.select_checkpoint(per, ctrl_ssim, slack=slack)
        df.to_csv(_p("metrics", f"checkpoint_selection_{arm}.csv"), index=False)
        sel["arm"] = arm
        sel["reused"] = False
        json.dump(sel, open(_p("metrics", f"selected_{arm}.json"), "w"), indent=2)
        out[arm] = sel
        log(f"[select:{arm}] epoch {sel['selected_epoch']} step {sel['selected_step']}  "
            f"val PSNR {sel['selected_macro_psnr']:.4f}  SSIM "
            f"{sel['selected_macro_ssim']:.4f}  (guardrail {sel['guardrail']})")
    json.dump(out, open(_p("metrics", "selected_all_arms.json"), "w"), indent=2, default=str)


def _load_arm_model(arm):
    sel = json.load(open(_p("metrics", f"selected_{arm}.json")))
    p = sel["selected_path"]
    path = p if os.path.isabs(p) else os.path.join(RD, p)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from image_residual import model as IRM
    m = IRM.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(DEVICE)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, sel


# =================================================================== TEST
def stage_test_models():
    """The FIRST stage that reads the test set. All four arms on the frozen
    88 x 7 families x 4 strides grid (2464 cells), R=16 reported separately as OOD."""
    mkdirs()
    cells = test_cells()
    files = _test_files()
    for arm in ARMS:
        out = _p("metrics", f"results_{arm}.csv")
        if os.path.exists(out) and not args.overwrite:
            log(f"[test:{arm}] exists -- skipped")
            continue
        if not os.path.exists(_p("metrics", f"selected_{arm}.json")):
            log(f"[test:{arm}] no selected checkpoint -- skipped")
            continue
        model, sel = _load_arm_model(arm)
        rows = []
        t0 = time.time()
        for si, path in enumerate(files):
            prep = P.prepare_one(path)
            gt = prep["vol01"]
            s = prep["subject"]
            for (R, fam, ret) in cells:
                x, x0, delta, meta = CM.reconstruct_arm(arm, model, gt, ret, D, DEVICE)
                rstats = CM.residual_stats(x, x0, delta, gt, ret, D,
                                           float(model.residual_scale.item()))
                for region in list(CFG.eval_regions):
                    m = P.evaluate_volume(x, gt, ret, D, region=region)
                    m.update(subject=s, arm=arm, method=f"{EXP}_{arm}",
                             nominal_R=int(R), R=int(R), mask_family=fam,
                             K_retained=len(ret), stage="ablationA_final",
                             anchor=meta["anchor"], bound=str(meta["bound"]),
                             head_init=meta["head_init"],
                             selected_epoch=sel["selected_epoch"],
                             selected_step=sel["selected_step"],
                             initial_interpolation="linear")
                    if region == "missing":
                        m.update(rstats)
                    rows.append(m)
            del prep, gt
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            el = time.time() - t0
            log(f"[test:{arm}] {si+1}/{len(files)} {s}  "
                f"ETA {el/(si+1)*(len(files)-si-1)/3600:.2f} h")
        pd.DataFrame(rows).to_csv(out, index=False)
        log(f"[test:{arm}] wrote {os.path.relpath(out, PROJECT)} ({len(rows)} rows)")
        del model
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


# =================================================================== AGGREGATE
def stage_aggregate():
    from ir3c_ablations_v2 import reporting_v2a as RP
    mkdirs()
    out = RP.build_all(RD, PROJECT, log=log)
    curves, summary = RP.training_behaviour(RD, arms=ARMS, control=CONTROL,
                                            abl1_run=ABL1_RUN)
    if not summary.empty:
        summary.to_csv(_p("metrics", "training_behaviour_summary.csv"), index=False)
        rows = [[RP.ARM_TEX.get(r["arm"], RP.esc(r["arm"])),
                 f"{r['epoch0_val_psnr']:.3f}", int(r["epochs_done"]),
                 int(r["best_epoch"]), f"{r['best_val_psnr']:.3f}",
                 ("---" if r["epochs_to_control_epoch5_psnr"] is None or
                  (isinstance(r["epochs_to_control_epoch5_psnr"], float) and
                   r["epochs_to_control_epoch5_psnr"] != r["epochs_to_control_epoch5_psnr"])
                  else int(r["epochs_to_control_epoch5_psnr"])),
                 f"{r['final_bg_haze']:.6f}", f"{r['final_mean_abs_residual']:.5f}"]
                for _, r in summary.iterrows()]
        RP.latex_table(_p("tables", "tab_ablA_training_behaviour.tex"),
                       ["Arm", r"Epoch-0 PSNR $\uparrow$", "Epochs", "Best epoch",
                        r"Best val PSNR $\uparrow$",
                        r"Epochs to $A0$'s ep.-5 PSNR $\downarrow$",
                        r"BG haze $\downarrow$", r"$\overline{|\delta|}$"],
                       rows,
                       "Ablation A --- training behaviour on the frozen validation matrix. "
                       "\\textbf{Epoch 0} is the untrained network: the two zero-init "
                       "anchored arms start exactly at the $x_0$ (linear) PSNR, while "
                       "\\texttt{A2\\_nonzero\\_init} and \\texttt{A3\\_direct} start from "
                       "noise. \\emph{Epochs to $A0$'s epoch-5 PSNR} is the scalar "
                       "``warm-start value of the anchor''.",
                       "tab:ablAtraining", "l r r r r r r r",
                       note="$\\uparrow$ higher is better, $\\downarrow$ lower is better. Validation only; the test set was not read for this table.")
        out["training_behaviour"] = _p("metrics", "training_behaviour_summary.csv")
    json.dump({k: os.path.relpath(v, PROJECT) if isinstance(v, str) else v
               for k, v in out.items()},
              open(_p("tables", "aggregate_manifest.json"), "w"), indent=2, default=str)
    log(f"[aggregate] {len(out)} artefacts")


# =================================================================== QUALITATIVE
def stage_qualitative():
    """Representative reconstructions as NIfTI plus the data needed for error maps.

    Case-selection rule, fixed in advance and applied to the CONTROL arm's scores so it is
    the same cases for every arm: the MEDIAN-performing test volume by control PSNR at
    1x1x4/U0, the WORST-performing volume (the challenging case), and the first test
    subject by ID. No case is chosen because an arm looks good on it.
    """
    import nibabel as nib
    mkdirs()
    qdir = ensure(_p("predictions", "qualitative"))
    ctrl_csv = _p("metrics", f"results_{CONTROL}.csv")
    if not os.path.exists(ctrl_csv):
        log("[qualitative] control results missing -- run test_models first")
        return
    d = pd.read_csv(ctrl_csv, low_memory=False)
    d = d[(d.region == "missing") & (d.nominal_R == 4) & (d.mask_family == "U0")]
    d = d.sort_values("psnr_masked").reset_index(drop=True)
    median_subj = str(d.iloc[len(d) // 2].subject)
    worst_subj = str(d.iloc[0].subject)
    sp = P.load_splits()
    first_subj = P.subject_of(sorted(sp["test"])[0])
    chosen = []
    for role, s in (("median", median_subj), ("challenging_worst", worst_subj),
                    ("first_by_id", first_subj)):
        if s not in [c[1] for c in chosen]:
            chosen.append((role, s))
    json.dump(dict(rule=("median-performing test volume by CONTROL-arm PSNR at "
                         "1x1x4/U0, plus the worst-performing volume, plus the first test "
                         "subject by ID; fixed before any arm was inspected"),
                   cases=[dict(role=r, subject=s) for r, s in chosen]),
              open(_p("metrics", "qualitative_case_selection.json"), "w"), indent=2)
    log(f"[qualitative] cases {chosen}")

    path_of = {P.subject_of(f): f for f in sp["test"]}
    cells = [(2, "U0"), (4, "U0"), (8, "U0")]
    index = []
    models = {}
    for arm in ARMS:
        if os.path.exists(_p("metrics", f"selected_{arm}.json")):
            models[arm] = _load_arm_model(arm)
    for role, subj in chosen:
        prep = P.prepare_one(path_of[subj])
        gt = prep["vol01"]
        aff = np.eye(4)
        nib.save(nib.Nifti1Image(gt.astype(np.float32), aff),
                 os.path.join(qdir, f"BraTS_{subj}_groundtruth.nii.gz"))
        for (R, fam) in cells:
            ret = P.build_mask(D, R, fam)
            sparse = np.zeros_like(gt)
            for r in ret:
                sparse[:, :, int(r)] = gt[:, :, int(r)]
            x0 = P.interpolate_baseline(gt, ret, "linear", D)
            for tag, vol in (("sparseinput", sparse), ("initinterp_linear", x0)):
                fn = f"BraTS_{subj}_R{R}_{fam}_{tag}.nii.gz"
                nib.save(nib.Nifti1Image(vol.astype(np.float32), aff),
                         os.path.join(qdir, fn))
                index.append(dict(role=role, subject=subj, R=R, mask_family=fam,
                                  kind=tag, arm="", checkpoint="", file=fn))
            for arm, (model, sel) in models.items():
                x, _, _, _ = CM.reconstruct_arm(arm, model, gt, ret, D, DEVICE)
                ckid = f"ep{int(sel['selected_epoch']):03d}"
                fn = f"BraTS_{subj}_R{R}_{fam}_{arm}_{ckid}.nii.gz"
                nib.save(nib.Nifti1Image(x.astype(np.float32), aff),
                         os.path.join(qdir, fn))
                err = np.abs(x - gt).astype(np.float32)
                fne = f"BraTS_{subj}_R{R}_{fam}_{arm}_{ckid}_abserror.nii.gz"
                nib.save(nib.Nifti1Image(err, aff), os.path.join(qdir, fne))
                index += [dict(role=role, subject=subj, R=R, mask_family=fam,
                               kind="reconstruction", arm=arm, checkpoint=ckid, file=fn),
                          dict(role=role, subject=subj, R=R, mask_family=fam,
                               kind="abs_error_map", arm=arm, checkpoint=ckid, file=fne)]
        del prep, gt
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame(index).to_csv(_p("metrics", "qualitative_index.csv"), index=False)
    log(f"[qualitative] wrote {len(index)} NIfTI files to {os.path.relpath(qdir, PROJECT)}")


# =================================================================== REPORT
def stage_report():
    """The LaTeX section fragment + inline macros. Numbers are read from the generated
    CSVs, never hand-typed."""
    from ir3c_ablations_v2 import reporting_v2a as RP
    mkdirs()
    rep = ensure(_p("reports"))
    main = _p("tables", "ablA_missing_R2-8.csv")
    if not os.path.exists(main):
        log("[report] aggregate has not run yet")
        return
    t = pd.read_csv(main).set_index("arm")
    pv = _p("metrics", "paired_vs_control.csv")
    st = pd.read_csv(pv) if os.path.exists(pv) else pd.DataFrame()
    tb = _p("metrics", "training_behaviour_summary.csv")
    beh = pd.read_csv(tb).set_index("arm") if os.path.exists(tb) else pd.DataFrame()

    def g(arm, col, default=float("nan")):
        try:
            return float(t.loc[arm, col])
        except Exception:
            return default

    mac = []
    for arm in ARMS:
        key = arm.replace("_", "")
        mac.append(rf"\newcommand{{\ablA{key}Psnr}}{{{g(arm,'psnr_masked_mean'):.3f}}}")
        mac.append(rf"\newcommand{{\ablA{key}PsnrSd}}{{{g(arm,'psnr_masked_sd'):.3f}}}")
        mac.append(rf"\newcommand{{\ablA{key}Ssim}}{{{g(arm,'ssim_mean'):.4f}}}")
        mac.append(rf"\newcommand{{\ablA{key}Nmse}}{{{g(arm,'nmse_mean'):.5f}}}")
        mac.append(rf"\newcommand{{\ablA{key}Mae}}{{{g(arm,'mae_mean'):.5f}}}")
        if len(beh) and arm in beh.index:
            mac.append(rf"\newcommand{{\ablA{key}Ep0}}{{"
                       rf"{float(beh.loc[arm,'epoch0_val_psnr']):.3f}}}")
    if len(st):
        for _, r in st[(st.metric == "psnr_masked") & (st.grid == "R2-8")].iterrows():
            key = str(r["arm"]).replace("_", "")
            mac.append(rf"\newcommand{{\ablA{key}Delta}}{{{r['mean_diff']:+.3f}}}")
            mac.append(rf"\newcommand{{\ablA{key}Dz}}{{{r['cohens_dz']:+.3f}}}")
            mac.append(rf"\newcommand{{\ablA{key}Win}}{{{100*r['win_rate_arm']:.1f}}}")
    mac.append(rf"\newcommand{{\ablANtest}}{{{int(t.n_subjects.max())}}}")
    mac.append(rf"\newcommand{{\ablAFloorDz}}{{{A.NOISE_FLOOR['d_z']}}}")
    open(os.path.join(rep, "inline_ablA.tex"), "w").write("\n".join(mac) + "\n")

    # the section fragment
    a0 = g(CONTROL, "psnr_masked_mean")
    # Only \input a table that was actually generated. Some tables (the paired statistics
    # and the contrasts) need at least two evaluated arms, and the ablation protocol
    # explicitly allows an arm to diverge and be REPORTED rather than rescued -- so an
    # unconditional \input would break the LaTeX build of an otherwise valid result set.
    _want = ["tab_ablA_missing_R2-8", "tab_ablA_paired_r28", "tab_ablA_contrasts",
             "tab_ablA_training_behaviour", "tab_ablA_missing_R16_OOD",
             "tab_ablA_residual_behaviour"]
    _inputs = []
    _skipped = []
    for _t in _want:
        if os.path.exists(_p("tables", f"{_t}.tex")):
            _inputs += [rf"\input{{tables/{_t}}}", ""]
        else:
            _skipped.append(_t)
    if _skipped:
        log(f"[report] tables not generated, omitted from the section: {_skipped}")
        _inputs += [r"\medskip\noindent\emph{Note: " +
                    ", ".join(r"\texttt{" + t.replace("_", r"\_") + "}"
                              for t in _skipped) +
                    r" could not be generated for this result set (they require at least "
                    r"two evaluated arms) and are omitted rather than shown empty.}", ""]

    lines = [
        r"% ---------------------------------------------------------------------------",
        r"% IR3C_experiments_V2 / Stage 4 -- Ablation A (anchor decomposition).",
        r"% GENERATED by IR3C_experiments_V2/stage4_ablationA/run_ablation_a.py --stages report",
        r"% Every number comes from the CSVs under",
        r"%   IR3C_experiments_V2/stage4_ablationA/runs/IR3C_brats_ablation_v2/A_anchor/",
        r"% ---------------------------------------------------------------------------",
        r"\subsection{Ablation A: does IR3C's residual anchor earn its place?}",
        r"\label{sec:ablationA}", "",
        r"IR3C's name bundles three design choices that are separable: the \emph{anchor} "
        r"(predicting a correction to the interpolant $x_0$ rather than predicting the "
        r"image), the \emph{bound} $s\cdot\tanh(\cdot)$ that caps that correction at "
        r"$\pm 0.585$, and the \emph{zero-initialised head}, which makes the untrained "
        r"network reproduce $x_0$ exactly. Ablation~1 showed that a $2.60$\,dB spread in "
        r"$x_0$ collapses to $0.37$\,dB in the trained model, which invites the obvious "
        r"objection: if the interpolant barely matters, why anchor to it at all? "
        r"Ablation~A answers that by removing one ingredient at a time.", "",
        r"\input{tables/tab_ablA_arms}", "",
        r"The control arm \texttt{A0\_ir3c} is not retrained: it \emph{is} the "
        r"\texttt{linear} arm of \texttt{IR3C\_brats\_ablation1}, trained under exactly "
        r"this protocol from the same shared seed-42 initialisation to the same 25-epoch "
        r"budget. Preflight gates assert that the shared initialisation sha256 matches "
        r"ablation~1's recorded value, that every arm's U-Net body is bit-identical (only "
        r"the $1\times1\times1$ head may differ), that the \texttt{A0} composition path "
        r"used here is bit-identical to the protected original in both the training and "
        r"the inference direction, and that the acquired slices are hard-copied exactly in "
        r"every arm including \texttt{A3\_direct}.", "",
    ] + _inputs + [
        r"\paragraph{Reading these numbers.} Over this $1848$-cell paired grid, "
        r"statistical significance carries no information: ablation~1 measured two arms "
        r"whose inputs agree to within one \texttt{float32} ulp and still found "
        r"$d_z = 0.065$ at $p_{\mathrm{Holm}} = 0.00088$. Ablation~A is therefore "
        r"interpreted by effect size against that floor -- $|d_z| < 0.2$ is "
        r"indistinguishable from it, $0.2$--$0.65$ is weak, and $\ge 0.66$ is a real "
        r"difference. The $R{=}16$ slice is reported separately and is out of distribution "
        r"for every arm.", "",
    ]
    open(os.path.join(rep, "sec_ablation_v2_A.tex"), "w").write("\n".join(lines) + "\n")
    log(f"[report] wrote {os.path.relpath(rep, PROJECT)}/sec_ablation_v2_A.tex and "
        f"inline_ablA.tex")


STAGE_FNS = dict(setup=stage_setup, preflight=stage_preflight, sanity=stage_sanity,
                 train=stage_train, curves=stage_curves, select=stage_select,
                 test_models=stage_test_models, aggregate=stage_aggregate,
                 qualitative=stage_qualitative, report=stage_report)

if __name__ == "__main__":
    log(f"[{EXP}] run dir = {RD}")
    log(f"[{EXP}] stages = {STAGES}  device = {DEVICE}"
        + (f"  arm = {args.arm}" if args.arm else ""))
    P.seed_everything(SEED)
    for s in STAGES:
        assert s in STAGE_FNS, f"unknown stage {s}; expected {sorted(STAGE_FNS)}"
        rec = ML.start(f"stage4_ablationA:{s}" + (f":{args.arm}" if args.arm else ""),
                       config=os.path.relpath(args.config, PROJECT),
                       dataset="BraTS-GLI 2023 T2-FLAIR (1251/6/88)",
                       split=os.path.relpath(P.SPLIT_FILES["train"], PROJECT),
                       init_checkpoint=str(CFG.shared_init), seed=SEED,
                       precision="AMP (fp16 autocast, fp32 master weights); the SSIM term "
                                 "is computed outside autocast in fp32")
        t0 = time.time()
        try:
            log(f"\n=================== {s} ===================")
            STAGE_FNS[s]()
            ML.finish(rec, status="success", outputs=[RD],
                      result=dict(stage=s, arm=args.arm,
                                  minutes=round((time.time() - t0) / 60, 2)))
        except Exception:
            traceback.print_exc()
            ML.finish(rec, status="failed", error=traceback.format_exc())
            raise
        log(f"[{EXP}] stage {s} done in {(time.time()-t0)/60:.1f} min")
