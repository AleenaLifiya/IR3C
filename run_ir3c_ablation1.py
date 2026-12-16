"""
run_ir3c_ablation1.py
=====================
Driver for **IR3C_brats_ablation1** --- how much does the interpolation used to build IR3C's
initial reconstruction `x0` change the final trained reconstruction?

    experiment_id   : IR3C_brats_ablation1
    parent          : IR3C   (base model: IR3, runs/brats_ir3_standalone_20260830_182349)
    ablation variable: initial_interpolation in {linear, nearest, cubic, bilinear, bicubic}
    downstream task : NONE (SS38)

Audit: IR3C_BRATS_ABLATION1_AUDIT.md. Everything outside `runs/IR3C_brats_ablation1/`,
`ir3c_ablation1/`, `configs/IR3C_brats_ablation1*` and (after a verified backup) the report
directory is read-only; `python -m ir3c_ablation1.verify_isolation` proves it.

Stages
------
    setup          dirs, variant configs + config-diff audit, shared random init, frozen
                   splits/masks, environment
    preflight      blocking gates (splits, masks, arch, init equality, x0 identities,
                   historical-baseline reproduction)
    sanity         the SS17 gate for all five interpolations (incl. tiny-subset overfit)
    train          one variant (--variant, --stop-epoch, --enforce-patience)
    curves         training/validation curves + plateau analysis  (NO test data read)
    select         checkpoint selection per variant (validation only)
    test_interp    the five RAW interpolations on the frozen test grid
    test_models    the five trained models on the frozen test grid
    aggregate      per-volume CSV, aggregates, paired stats, tables
    qualitative    missing-slice montages, through-plane views, error maps
    report         report section text + numbers

Usage
-----
    python run_ir3c_ablation1.py --stages setup,preflight,sanity
    python run_ir3c_ablation1.py --stages train --variant linear --stop-epoch 10
    python run_ir3c_ablation1.py --stages curves
    python run_ir3c_ablation1.py --stages select,test_interp,test_models,aggregate
"""
import argparse
import gc
import glob
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT, "X-Diffusion", "scripts"))
sys.path.insert(0, PROJECT)

import image_residual as IR                                  # noqa: E402
import ir1_audit_common as AC                                # noqa: E402
import ir1b1_structure_loss as SL                            # noqa: E402
import ir2_components as C                                   # noqa: E402
from comparisons import protocol as P                        # noqa: E402
from ir3c_ablation1 import interpolants as ITP               # noqa: E402
from ir3c_ablation1 import components_ablation1 as CA        # noqa: E402
from ir3c_ablation1 import trainer_ablation1 as T            # noqa: E402
from ir3c_ablation1 import sanity_ablation1 as S             # noqa: E402

EXP = "IR3C_brats_ablation1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SHARED_CFG = os.path.join(PROJECT, "configs", f"{EXP}_experiment_config.yaml")

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=SHARED_CFG)
ap.add_argument("--stages", default="setup")
ap.add_argument("--variant", default=None, help="one of linear/nearest/cubic/bilinear/bicubic")
ap.add_argument("--stop-epoch", type=int, default=None)
ap.add_argument("--enforce-patience", action="store_true")
ap.add_argument("--limit-subjects", type=int, default=0)
ap.add_argument("--limit-train", type=int, default=0,
                help="DEBUG ONLY: truncate the training set to N subjects. Never used for a "
                     "reported run; the five ablation runs all use all 1251 subjects.")
ap.add_argument("--run-dir", default=None)
args = ap.parse_args()

CFG = OmegaConf.load(args.config)
STAGES = [s.strip() for s in args.stages.split(",") if s.strip()]
VARIANTS = list(CFG.variants)
D = int(CFG.depth)
SEED = int(CFG.seed)
RD = os.path.join(PROJECT, args.run_dir or str(CFG.output_dir))
SUBDIRS = ["config", "logs", "metrics", "tables", "figures", "provenance", "reports",
           "predictions", "checkpoints"] + \
          [f"checkpoints/{v}" for v in VARIANTS] + [f"predictions/{v}" for v in VARIANTS]

IR3_RUN = os.path.join(PROJECT, str(CFG.ir3_run))
IR3C_RUN = os.path.join(PROJECT, str(CFG.ir3c_run))
IR1_RUN = os.path.join(PROJECT, str(CFG.ir1_run))


def _p(*a):
    return os.path.join(RD, *a)


def log(*a):
    print(*a, flush=True)


def _mkdirs():
    for s in SUBDIRS:
        os.makedirs(_p(s), exist_ok=True)


def variant_cfg_path(v):
    return os.path.join(PROJECT, "configs", f"{EXP}_{v}.yaml")


def load_variant_cfg(v):
    return OmegaConf.load(variant_cfg_path(v))


def build_model(seed=None):
    """Fresh model. `residual_scale` comes from the same IR1 step-0 file every run in this
    family uses; the 1x1x1 head is zero-initialised, so the model reproduces its x0 exactly
    before the first optimiser step."""
    if seed is not None:
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    rs = float(torch.load(os.path.join(IR1_RUN, "checkpoints/step0_ir1_linear_identity.pt"),
                          map_location="cpu", weights_only=False)["residual_scale"])
    arch = OmegaConf.to_container(CFG.arch, resolve=True)
    return IR.model.build_ir1(rs, arch=arch).to(DEVICE), rs


def shared_init_path():
    return _p("provenance", "initial_model.pt")


def load_shared_init():
    ck = torch.load(shared_init_path(), map_location="cpu", weights_only=False)
    model = IR.model.build_ir1(ck["residual_scale"], arch=ck["arch"]).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    return model, ck["state_dict_sha256"]


def val_matrix():
    grid, _ = P.eval_grid(list(CFG.strides), list(CFG.val_matrix_families), D)
    return grid


def test_cells():
    grid, _ = P.eval_grid(list(CFG.test_strides), list(CFG.test_families), D)
    return grid


# =================================================================== SETUP
def stage_setup():
    _mkdirs()
    shared = OmegaConf.to_container(CFG, resolve=True)

    # --- five variant configs, differing in EXACTLY three keys (SS36) ---
    allowed = {"initial_interpolation", "run_name", "output_dir"}
    written = {}
    for v in VARIANTS:
        c = dict(shared)
        c["initial_interpolation"] = v
        c["run_name"] = f"{EXP}_{v}"
        c["output_dir"] = f"{str(CFG.output_dir)}"          # one shared tree, per-variant subdirs
        c["variant_note"] = ("Generated from "
                             f"configs/{EXP}_experiment_config.yaml by run_ir3c_ablation1.py "
                             "setup. Edit the shared config, never this file.")
        OmegaConf.save(OmegaConf.create(c), variant_cfg_path(v))
        written[v] = c

    def flat(d, pre=""):
        out = {}
        for k, val in d.items():
            key = f"{pre}{k}"
            if isinstance(val, dict):
                out.update(flat(val, key + "."))
            else:
                out[key] = val
        return out

    diffs, offenders = {}, set()
    keys = sorted(set().union(*[set(flat(c)) for c in written.values()]))
    for k in keys:
        vals = {v: flat(written[v]).get(k, "<absent>") for v in VARIANTS}
        if len(set(map(repr, vals.values()))) > 1:
            diffs[k] = vals
            if k.split(".")[0] not in allowed and k != "variant_note":
                offenders.add(k)
    json.dump(dict(allowed_to_differ=sorted(allowed), differing_keys=sorted(diffs),
                   unexpected_differences=sorted(offenders), detail=diffs,
                   verdict="PASS" if not offenders else "FAIL"),
              open(_p("provenance", "config_diff_audit.json"), "w"), indent=2)
    assert not offenders, f"variant configs differ in unexpected keys: {sorted(offenders)}"
    log(f"[setup] 5 variant configs differ only in {sorted(diffs)}")

    # --- ONE shared random initialisation for all five (SS12) ---
    model, rs = build_model(seed=int(CFG.model_initialization_seed))
    sha = T.state_sha(model.state_dict())
    n_par = sum(p.numel() for p in model.parameters())
    torch.save(dict(state_dict=model.state_dict(), arch=OmegaConf.to_container(CFG.arch, resolve=True),
                    residual_scale=rs, state_dict_sha256=sha,
                    model_initialization_seed=int(CFG.model_initialization_seed),
                    n_parameters=int(n_par), experiment_id=EXP), shared_init_path())
    hist_ep0 = os.path.join(IR3_RUN, "checkpoints", "ir2_epoch000.pt")
    hist_sha = None
    if os.path.exists(hist_ep0):
        hist_sha = T.state_sha(torch.load(hist_ep0, map_location="cpu",
                                          weights_only=False)["state_dict"])
    json.dump(dict(
        experiment_id=EXP,
        model_initialization_seed=int(CFG.model_initialization_seed),
        training_seed=int(CFG.training_seed), data_loader_seed=int(CFG.data_loader_seed),
        data_loader_note=("no torch DataLoader in this path: one numpy RandomState(seed) "
                          "drives mask sampling, epoch order and batch assembly"),
        shared_initial_state_dict_sha256=sha, n_parameters=int(n_par), residual_scale=rs,
        variants={v: dict(loads=os.path.relpath(shared_init_path(), PROJECT),
                          expected_sha256=sha) for v in VARIANTS},
        historical_ir3_epoch000_sha256=hist_sha,
        historical_init_reused=False,
        historical_init_note=("The five ablation runs share a FRESH seed-42 draw. The "
                              "historical IR3 epoch-0 weights differ because that process "
                              "consumed torch RNG in setup/preflight before building the "
                              "training model; SS2 forbids initialising from any historical "
                              "checkpoint, so they are not reused. See audit SS F / SS K-5."),
        fine_tuned_from_checkpoint=None,
        trained_from_scratch=True),
        open(_p("provenance", f"{EXP}_initialization_manifest.json"), "w"), indent=2)
    log(f"[setup] shared init sha256 {sha[:16]}  ({n_par:,} params)  "
        f"historical epoch000 sha {str(hist_sha)[:16]} (NOT reused)")
    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # --- frozen splits + masks, reused read-only from the base protocol ---
    sp = P.load_splits()
    payload = {k: dict(n=len(v), subjects=[P.subject_of(x) for x in v],
                       source_file=os.path.relpath(P.SPLIT_FILES[k], PROJECT),
                       source_sha256=AC.sha_file(P.SPLIT_FILES[k]))
               for k, v in sp.items()}
    payload["_note"] = ("Split inherited VERBATIM from base IR3/IR3C via "
                        "comparisons.protocol.load_splits(). Not regenerated.")
    json.dump(payload, open(_p("config", "splits.json"), "w"), indent=2)
    rows = P.freeze_masks(_p("config"))
    hist_man = json.load(open(os.path.join(IR3C_RUN, "masks_manifest.json")))
    hist = {m["key"]: m["sha256"] for m in hist_man["masks"]}
    mism = [r["key"] for r in rows if hist.get(r["key"]) != r["sha256"]]
    json.dump(dict(n_masks=len(rows), mismatched_vs_historical_IR3C=mism,
                   verdict="PASS" if not mism else "FAIL",
                   note="One mask per (R, family), shared by every subject AND every "
                        "interpolation variant -- so linear_mask == nearest_mask == "
                        "cubic_mask == bilinear_mask == bicubic_mask by construction (SS10)."),
              open(_p("provenance", "mask_identity_audit.json"), "w"), indent=2)
    assert not mism, f"frozen masks differ from historical IR3C: {mism}"
    log(f"[setup] splits frozen (1251/6/88); {len(rows)} masks match historical IR3C sha256")

    # --- environment ---
    env = dict(experiment_id=EXP, date=time.strftime("%Y-%m-%d %H:%M:%S"),
               python=platform.python_version(), torch=torch.__version__,
               cuda=torch.version.cuda, numpy=np.__version__, pandas=pd.__version__,
               gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
               platform=platform.platform(), hostname=platform.node(),
               conda_env=os.environ.get("CONDA_DEFAULT_ENV", sys.prefix),
               executable=sys.executable)
    try:
        import scipy, skimage, monai
        env.update(scipy=scipy.__version__, skimage=skimage.__version__, monai=monai.__version__)
    except Exception:
        pass
    for name, cmd in (("git_commit", ["git", "rev-parse", "HEAD"]),):
        try:
            env[name] = subprocess.check_output(cmd, cwd=PROJECT,
                                                stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            env[name] = "not a git repository"
    json.dump(env, open(_p("provenance", f"{EXP}_environment.json"), "w"), indent=2)
    open(_p("provenance", f"{EXP}_environment.txt"), "w").write(
        "\n".join(f"{k}: {v}" for k, v in env.items()) + "\n")

    json.dump(dict(experiment_id=EXP, parent_experiment=str(CFG.parent_experiment),
                   base_experiment=str(CFG.base_experiment),
                   ablation_variable="initial_interpolation", variants=VARIANTS,
                   interpolation_docs=ITP.KIND_DOC,
                   downstream_task=False, trained_from_scratch=True,
                   shared_initialization_sha256=sha,
                   staged_training=OmegaConf.to_container(CFG.staged_training, resolve=True),
                   early_stopping=OmegaConf.to_container(CFG.early_stopping, resolve=True),
                   read_only_references=dict(historical_ir3=str(CFG.ir3_run),
                                             historical_ir3c=str(CFG.ir3c_run)),
                   date=time.strftime("%Y-%m-%d")),
              open(_p("run_manifest.json"), "w"), indent=2)
    log("[setup] done")


# =================================================================== PREFLIGHT
def stage_preflight():
    _mkdirs()
    rows = []

    def chk(name, ok, detail="", blocking=True):
        rows.append(dict(test=name, pass_=bool(ok), blocking=bool(blocking),
                         detail=str(detail)[:400]))
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # 1. structural loss still matches skimage (the base gate)
    v = SL.verify_against_skimage(tol=1e-5)
    chk("structural_loss_matches_skimage", v["max_abs_diff"] <= 1e-5,
        f"max|torch-skimage| = {v['max_abs_diff']:.2e}")

    # 2. splits identical to base IR3C, subject-level disjoint
    sp = P.load_splits()
    ours = {k: [P.subject_of(x) for x in v] for k, v in sp.items()}
    hist = json.load(open(os.path.join(IR3C_RUN, "splits.json")))
    same = all(ours[k] == hist[k]["subjects"] for k in ("train", "val", "test"))
    chk("splits_equal_base_IR3C", same,
        f"train {len(ours['train'])} / val {len(ours['val'])} / test {len(ours['test'])}; "
        f"ablation_train==base_train, ablation_val==base_val, ablation_test==base_test: {same}")
    chk("splits_disjoint",
        not (set(ours["train"]) & set(ours["val"])) and
        not (set(ours["train"]) & set(ours["test"])) and
        not (set(ours["val"]) & set(ours["test"])), "subject-level disjoint")

    # 3. masks identical across variants and to base IR3C
    aud = json.load(open(_p("provenance", "mask_identity_audit.json")))
    chk("masks_equal_base_IR3C", aud["verdict"] == "PASS",
        f"{aud['n_masks']} frozen masks, mismatches {aud['mismatched_vs_historical_IR3C']}")
    chk("R_values_unchanged", list(CFG.test_strides) == [2, 4, 8, 16] and
        list(CFG.strides) == [2, 4, 8],
        f"train R {list(CFG.strides)}, test R {list(CFG.test_strides)} (16 = OOD, reported "
        f"separately) -- same as base IR3C")

    # 4. config diff
    cd = json.load(open(_p("provenance", "config_diff_audit.json")))
    chk("config_diff_only_interpolation_and_names", cd["verdict"] == "PASS",
        f"differing keys {cd['differing_keys']}")

    # 5. shared initialisation
    man = json.load(open(_p("provenance", f"{EXP}_initialization_manifest.json")))
    model, sha = load_shared_init()
    same_init = all(man["variants"][v]["expected_sha256"] == sha for v in VARIANTS)
    chk("all_variants_share_initial_weights", same_init and sha == man["shared_initial_state_dict_sha256"],
        f"sha256 {sha[:16]} for all {len(VARIANTS)} variants")
    chk("not_finetuned_from_any_checkpoint",
        man["fine_tuned_from_checkpoint"] is None and man["trained_from_scratch"]
        and not man["historical_init_reused"],
        "trained from scratch; no IR3C/OAI/IXI/OAIZIB/variant checkpoint used")
    n_par = sum(p.numel() for p in model.parameters())
    hist_ck = torch.load(os.path.join(IR3_RUN, "checkpoints", "ir2_epoch023.pt"),
                         map_location="cpu", weights_only=False)
    ours_sd = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    hist_sd = {k: tuple(v.shape) for k, v in hist_ck["state_dict"].items()}
    chk("architecture_matches_base_IR3",
        ours_sd == hist_sd and
        OmegaConf.to_container(CFG.arch, resolve=True) == hist_ck.get("arch"),
        f"{n_par:,} params; state-dict keys+shapes and arch dict both equal to the "
        f"historical IR3 checkpoint ({len(ours_sd)} tensors)")
    chk("residual_scale_matches_base_IR3",
        abs(float(model.residual_scale.item()) - float(hist_ck["residual_scale"])) < 1e-12,
        f"s = {float(model.residual_scale.item()):.16f}")

    # 6. the x0 interpolants themselves
    prep = P.prepare_one(sp["val"][0])
    cells = [(R, f, P.build_mask(D, R, f)) for R in (2, 4, 8) for f in ("U0", "U4")]
    sc = ITP.x0_selfcheck(prep["vol01"], cells[0][2], D)
    for kind, d in sc.items():
        chk(f"x0_valid[{kind}]",
            d["known_slice_max_abs_err"] == 0.0 and d["min"] >= 0.0 and d["max"] <= 1.0,
            f"known-slice err {d['known_slice_max_abs_err']:.2e}, range "
            f"[{d['min']:.4f},{d['max']:.4f}], max dev from linear {d['max_dev_from_linear']:.3e}")
    dist = S.x0_distinctness(prep, cells, D)
    pd.DataFrame(dist).to_csv(_p("provenance", "x0_distinctness_matrix.csv"), index=False)
    dd = pd.DataFrame(dist)
    bl = dd[(dd.a == "bilinear") | (dd.b == "bilinear")]
    bl_lin = bl[((bl.a == "linear") | (bl.b == "linear"))]
    chk("bilinear_equals_linear_exactly", float(bl_lin.max_abs_diff.max()) == 0.0,
        f"max|bilinear-linear| = {float(bl_lin.max_abs_diff.max()):.3e} over {len(bl_lin)} "
        f"cells -- 1-D through-plane interpolation has no second axis (audit SS C.2/SS K-1); "
        f"this run is therefore a determinism control", blocking=False)
    others = dd[(dd.a != "bilinear") & (dd.b != "bilinear")]
    chk("other_interpolants_are_distinct", float(others.max_abs_diff.min()) > 0.0,
        "min over pairs of max|a-b| = %.4f" % float(others.max_abs_diff.min()))

    # 7. x0 == the corresponding historical IR3C baseline reconstruction (bit-exact).
    #    Uses ONE test subject because the historical baseline CSVs are test-grid rows. No
    #    model is involved and no decision depends on it: this is a code-equality check that
    #    the ablation's classical interpolants are the published ones.
    hist_prep = P.prepare_one(sp["test"][0])
    hist_rows = []
    for kind in ("linear", "nearest", "cubic", "bicubic"):
        hp = os.path.join(IR3C_RUN, f"results_{kind}.csv")
        if not os.path.exists(hp):
            continue
        h = pd.read_csv(hp)
        h = h[(h.region == "missing") & (h.subject == hist_prep["subject"])]
        for (R, fam, ret) in cells:
            x0 = ITP.build_x0(hist_prep["vol01"], ret, kind, D)
            m = P.evaluate_volume(x0, hist_prep["vol01"], ret, D, region="missing")
            hh = h[(h.nominal_R == R) & (h.mask_family == fam)]
            if len(hh) != 1:
                continue
            hist_rows.append(dict(kind=kind, R=R, mask_family=fam,
                                  ours=m["psnr_masked"], historical=float(hh.psnr_masked.iloc[0]),
                                  abs_diff=abs(m["psnr_masked"] - float(hh.psnr_masked.iloc[0]))))
    if hist_rows:
        hr = pd.DataFrame(hist_rows)
        hr.to_csv(_p("provenance", "baseline_reproduction_check.csv"), index=False)
        chk("raw_interpolations_reproduce_historical_IR3C", float(hr.abs_diff.max()) < 1e-9,
            f"max |ours - historical| PSNR = {float(hr.abs_diff.max()):.3e} dB over "
            f"{len(hr)} (kind,R,family) cells on subject {hist_prep['subject']}")
    else:
        chk("raw_interpolations_reproduce_historical_IR3C", False,
            "no comparable historical baseline rows found")

    # 8. leakage: the model input cannot depend on a missing slice
    for kind in ITP.KINDS:
        ret = cells[0][2]
        gt = prep["vol01"]
        probe = P.leakage_probe(gt, ret, D)
        a = CA.build_channels_x0(gt, ret, D, kind)[0]
        b = CA.build_channels_x0(probe, ret, D, kind)[0]
        chk(f"no_missing_slice_leakage[{kind}]", np.array_equal(a, b),
            "6-channel input is bit-identical when every missing slice is replaced by noise")

    # 9. evaluation region + metric set unchanged
    chk("evaluation_region_is_missing_slices", list(CFG.eval_regions)[0] == "missing",
        "primary region = missing slices only; `whole` also stored and reported separately")
    chk("metric_set_matches_base_IR3C",
        list(CFG.metrics) == list(P.METRIC_ORDER),
        f"{list(P.METRIC_ORDER)} (no LPIPS in this protocol -- audit SS K-2)")

    # 10. reconstruct_x0('linear') is bit-identical to the base reconstruct_ir2
    ret = cells[0][2]
    xa = CA.reconstruct_x0(model, prep["vol01"], ret, D, DEVICE, "linear")[0]
    xb = C.reconstruct_ir2(model, prep["vol01"], ret, D, DEVICE)[0]
    chk("reconstruct_x0_linear_is_base_reconstruct_ir2", np.array_equal(xa, xb),
        f"max|diff| = {float(np.abs(xa-xb).max()):.3e} -- only x0 was parameterised")

    df = pd.DataFrame(rows)
    df.to_csv(_p("provenance", "preflight_tests.csv"), index=False)
    bad = df[(~df.pass_) & df.blocking]
    log(f"[preflight] {int(df.pass_.sum())}/{len(df)} passed; {len(bad)} blocking failures")
    assert bad.empty, f"blocking preflight failures:\n{bad.to_string(index=False)}"
    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# =================================================================== SANITY (SS17)
def stage_sanity():
    _mkdirs()
    cfg = OmegaConf.to_container(CFG, resolve=True)
    sp = P.load_splits()
    prep = P.prepare_one(sp["val"][0])
    cells = [(R, f, P.build_mask(D, R, f)) for R in (2, 4, 8) for f in ("U0", "U4")]

    def factory():
        m, _ = load_shared_init()
        return m

    rows = S.per_variant_checks(factory, prep, cells, cfg, DEVICE, D)
    log(f"[sanity] {sum(r['pass_'] for r in rows)}/{len(rows)} per-variant checks passed")
    preps = [prep, P.prepare_one(sp["val"][1])]
    rows += S.overfit_test(factory, preps, cells[0][2], cfg, DEVICE, D,
                           steps=int(os.environ.get("ABL1_OVERFIT_STEPS", 150)))
    df = pd.DataFrame(rows)
    df.to_csv(_p("provenance", "sanity_tests.csv"), index=False)
    bad = df[(~df.pass_) & df.blocking]
    for r in df[df.test == "tiny_subset_overfit_loss_drop"].itertuples():
        log(f"  [overfit:{r.initial_interpolation}] {r.detail}")
    log(f"[sanity] {int(df.pass_.sum())}/{len(df)} checks passed; {len(bad)} blocking failures")
    assert bad.empty, f"blocking sanity failures:\n{bad.to_string(index=False)}"


# =================================================================== TRAIN
def stage_train():
    assert args.variant in VARIANTS, f"--variant must be one of {VARIANTS}"
    v = args.variant
    _mkdirs()
    cfg = OmegaConf.to_container(load_variant_cfg(v), resolve=True)
    assert cfg["initial_interpolation"] == v
    model, sha = load_shared_init()
    sp = P.load_splits()
    log(f"[train:{v}] preparing "
        f"{args.limit_train or len(sp['train'])} train / {len(sp['val'])} val volumes ...")
    t0 = time.time()
    tr_files = sp["train"][:args.limit_train] if args.limit_train else sp["train"]
    if args.limit_train:
        log(f"[train:{v}] *** DEBUG: training set truncated to {len(tr_files)} subjects -- "
            f"this run is a smoke test and must not be reported ***")
    train_preps = P.prepare(tr_files)
    val_preps = P.prepare(sp["val"])
    log(f"[train:{v}] ready in {time.time()-t0:.1f}s")
    stop = int(args.stop_epoch or CFG.staged_training.stage1_epochs)
    out = T.train_variant(model, train_preps, val_preps, val_matrix(), cfg, RD, DEVICE,
                          kind=v, init_sha=sha, stop_epoch=stop,
                          enforce_patience=bool(args.enforce_patience), log=log)
    json.dump(dict(initial_interpolation=v, stop_epoch=stop,
                   enforce_patience=bool(args.enforce_patience),
                   stopped_by=out["stopped_by"], last_epoch=out["last_epoch"],
                   total_steps_done=out["total_steps_done"], amp_skipped=out["amp_skipped"],
                   shared_init_sha256=sha),
              open(_p("logs", f"train_summary_{v}.json"), "w"), indent=2)
    del model, train_preps, val_preps
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# =================================================================== CURVES (no test data)
def stage_curves():
    """Training/validation curves + the plateau analysis that drives the joint
    continuation decision. Reads VALIDATION only -- the test set is never touched here."""
    _mkdirs()
    md = float(CFG.early_stopping.min_delta_db)
    pat = int(CFG.early_stopping.patience)
    frames, rows = [], []
    for v in VARIANTS:
        f = _p("logs", f"{EXP}_training_log_{v}.csv")
        if not os.path.exists(f):
            log(f"[curves] {v}: no training log yet"); continue
        h = pd.read_csv(f).sort_values("epoch")
        frames.append(h.assign(initial_interpolation=v))
        tr = h[h.epoch > 0]
        if tr.empty:
            continue
        best_i = tr.macro_psnr.idxmax()
        best_e = int(tr.loc[best_i, "epoch"]); best_p = float(tr.loc[best_i, "macro_psnr"])
        last_e = int(tr.epoch.max()); last_p = float(tr[tr.epoch == last_e].macro_psnr.iloc[0])
        # stale streak under the declared rule
        best_so_far, stale = -np.inf, 0
        for _, r in tr.iterrows():
            if r.macro_psnr - best_so_far > md:
                best_so_far = r.macro_psnr; stale = 0
            else:
                stale += 1
        tail = tr.tail(min(3, len(tr)))
        slope = (float(np.polyfit(tail.epoch, tail.macro_psnr, 1)[0]) if len(tail) > 1
                 else float("nan"))
        rows.append(dict(initial_interpolation=v, epochs_done=last_e,
                         best_epoch=best_e, best_val_macro_psnr=best_p,
                         last_val_macro_psnr=last_p,
                         x0_macro_psnr=float(tr.x0_macro_psnr.iloc[-1]),
                         linear_macro_psnr=float(tr.linear_macro_psnr.iloc[-1]),
                         val_macro_ssim=float(tr[tr.epoch == last_e].macro_ssim.iloc[0]),
                         mean_abs_residual=float(tr[tr.epoch == last_e].mean_abs_residual.iloc[0]),
                         total_steps=int(tr[tr.epoch == last_e].step.iloc[0]),
                         last3_epoch_slope_db=slope,
                         stale_epochs_under_rule=int(stale), patience=pat, min_delta_db=md,
                         plateaued=bool(stale >= pat),
                         mean_epoch_seconds=float(tr.epoch_seconds.mean())))
    if not rows:
        log("[curves] nothing to analyse"); return
    dec = pd.DataFrame(rows)
    dec.to_csv(_p("metrics", "training_curve_analysis.csv"), index=False)
    all_h = pd.concat(frames, ignore_index=True)
    all_h.to_csv(_p("logs", f"{EXP}_training_curves.csv"), index=False)
    cont = bool((~dec.plateaued).any())
    verdict = dict(
        rule=f"plateau := no improvement > {md} dB for {pat} consecutive validation epochs",
        per_variant=dec.set_index("initial_interpolation")[
            ["epochs_done", "best_epoch", "best_val_macro_psnr", "last3_epoch_slope_db",
             "stale_epochs_under_rule", "plateaued"]].to_dict("index"),
        all_plateaued=bool(dec.plateaued.all()),
        continue_all_five=cont,
        decision=("CONTINUE all five to the 25-epoch maximum under the shared patience rule"
                  if cont else "STOP: every variant has plateaued; keep these checkpoints"),
        joint_decision_note=("The decision is applied to ALL five variants or to none, so "
                             "no variant receives a different epoch budget (SS14/SS16)."),
        test_set_touched=False)
    json.dump(verdict, open(_p("metrics", "continuation_decision.json"), "w"), indent=2)
    log(json.dumps(verdict, indent=2))
    _plot_curves(all_h)


def _plot_curves(all_h):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = dict(zip(VARIANTS, ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for v in VARIANTS:
        h = all_h[(all_h.initial_interpolation == v)].sort_values("epoch")
        if h.empty:
            continue
        tr = h[h.epoch > 0]
        ax[0].plot(tr.epoch, tr.epoch_mean_loss, "-o", ms=3, color=cols[v], label=v)
        ax[1].plot(h.epoch, h.macro_psnr, "-o", ms=3, color=cols[v], label=v)
        ax[1].axhline(float(h.x0_macro_psnr.iloc[-1]), ls=":", lw=0.8, color=cols[v])
        ax[2].plot(tr.epoch, tr.macro_ssim, "-o", ms=3, color=cols[v], label=v)
    ax[0].set(xlabel="epoch", ylabel="training loss", title="Training loss")
    ax[1].set(xlabel="epoch", ylabel="val macro PSNR-brain (dB)",
              title="Validation PSNR (dotted = own $x_0$)")
    ax[2].set(xlabel="epoch", ylabel="val macro SSIM", title="Validation SSIM")
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle(f"{EXP} --- training behaviour by initial interpolation", y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(_p("figures", f"{EXP}_training_curves.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"[curves] wrote figures/{EXP}_training_curves.png")


# =================================================================== SELECT
def stage_select():
    _mkdirs()
    slack = float(CFG.selection.guardrail_slack)
    out = {}
    for v in VARIANTS:
        f = _p("logs", f"checkpoint_selection_{v}.csv")
        if not os.path.exists(f):
            log(f"[select] {v}: no candidates yet"); continue
        per = pd.read_csv(f).to_dict("records")
        df, sel = T.select_checkpoint(per, slack=slack)
        df.to_csv(_p("metrics", f"checkpoint_selection_{v}.csv"), index=False)
        sel["initial_interpolation"] = v
        json.dump(sel, open(_p("metrics", f"selected_{v}.json"), "w"), indent=2)
        src = _p(sel["selected_path"])
        dst = _p("checkpoints", f"{EXP}_best_{v}.pt")
        if os.path.exists(src):
            import shutil
            shutil.copyfile(src, dst)
        out[v] = sel
        log(f"[select:{v}] epoch {sel['selected_epoch']} step {sel['selected_step']}  "
            f"val PSNR {sel['selected_macro_psnr']:.4f}  SSIM {sel['selected_macro_ssim']:.4f}  "
            f"(guardrail vs linear SSIM {sel['linear_macro_ssim']:.4f} - {slack})")
    json.dump(out, open(_p("metrics", "selected_all_variants.json"), "w"), indent=2)


def _load_variant_model(v):
    sel = json.load(open(_p("metrics", f"selected_{v}.json")))
    ck = torch.load(_p(sel["selected_path"]), map_location="cpu", weights_only=False)
    m = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(DEVICE)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, sel


# =================================================================== TEST
def _test_files():
    sp = P.load_splits()
    return sp["test"][:args.limit_subjects] if args.limit_subjects else sp["test"]


def _run_test(tag, recon_fn, cells, out_csv, extra=None, want_residual=False):
    """One shared test loop; every prediction goes through P.evaluate_volume, the SAME
    evaluator base IR3C used."""
    files = _test_files()
    rows = []
    t0 = time.time()
    for si, path in enumerate(files):
        prep = P.prepare_one(path)
        gt = prep["vol01"]; s = prep["subject"]
        for (R, fam, ret) in cells:
            res = recon_fn(gt, ret, R, fam)
            x, rstats = (res if isinstance(res, tuple) else (res, {}))
            for region in list(CFG.eval_regions):
                m = P.evaluate_volume(x, gt, ret, D, region=region)
                m.update(subject=s, method=tag, nominal_R=int(R), mask_family=fam,
                         K_retained=len(ret), **(extra or {}))
                if region == "missing":
                    m.update(rstats)
                rows.append(m)
        del prep, gt
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        el = time.time() - t0
        log(f"[test:{tag}] {si+1}/{len(files)} {s}  ETA {el/(si+1)*(len(files)-si-1)/3600:.2f} h")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    log(f"[test:{tag}] wrote {os.path.relpath(out_csv, PROJECT)} ({len(df)} rows)")
    return df


def stage_test_interp():
    """SS18 first half: the RAW initialisations, scored with the identical protocol."""
    _mkdirs()
    cells = test_cells()
    for kind in VARIANTS:
        out = _p("metrics", f"results_interpolation_only_{kind}.csv")
        if os.path.exists(out):
            log(f"[test:{kind}/x0] exists -- skipped"); continue
        _run_test(f"interpolation_only_{kind}",
                  lambda gt, ret, R, fam, k=kind: ITP.build_x0(gt, ret, k, D),
                  cells, out, extra=dict(stage="interpolation_only",
                                         initialization_method=kind))


def stage_test_models():
    """SS18 second half: the five TRAINED models."""
    _mkdirs()
    cells = test_cells()
    for v in VARIANTS:
        out = _p("metrics", f"results_IR3C_final_{v}.csv")
        if os.path.exists(out):
            log(f"[test:{v}/final] exists -- skipped"); continue
        model, sel = _load_variant_model(v)

        def recon(gt, ret, R, fam, model=model, v=v):
            x, x0, delta, _ = CA.reconstruct_x0(model, gt, ret, D, DEVICE, v)
            return x, CA.residual_stats(x, x0, delta, gt, ret, D)

        _run_test(f"IR3C_final_{v}", recon, cells, out,
                  extra=dict(stage="IR3C_final", initialization_method=v,
                             selected_epoch=sel["selected_epoch"],
                             selected_step=sel["selected_step"]),
                  want_residual=True)
        del model
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


def stage_aggregate():
    from ir3c_ablation1 import reporting_ablation1 as RP
    RP.build_all(RD, CFG, PROJECT, log=log)


def stage_qualitative():
    from ir3c_ablation1 import qualitative_ablation1 as Q
    Q.build_all(RD, CFG, PROJECT, log=log)


def stage_report():
    from ir3c_ablation1 import report_text_ablation1 as RT
    RT.build(RD, CFG, PROJECT, log=log)


STAGE_FNS = dict(setup=stage_setup, preflight=stage_preflight, sanity=stage_sanity,
                 train=stage_train, curves=stage_curves, select=stage_select,
                 test_interp=stage_test_interp, test_models=stage_test_models,
                 aggregate=stage_aggregate, qualitative=stage_qualitative,
                 report=stage_report)

if __name__ == "__main__":
    log(f"[{EXP}] run dir = {RD}")
    log(f"[{EXP}] stages  = {STAGES}  device = {DEVICE}"
        + (f"  variant = {args.variant}" if args.variant else ""))
    P.seed_everything(SEED)
    for s in STAGES:
        assert s in STAGE_FNS, f"unknown stage {s}; expected {sorted(STAGE_FNS)}"
        t0 = time.time()
        log(f"\n=================== {s} ===================")
        STAGE_FNS[s]()
        log(f"[{EXP}] stage {s} done in {(time.time()-t0)/60:.1f} min")
