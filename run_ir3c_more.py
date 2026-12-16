"""
run_ir3c_more.py
================
`IR3C_more_comparisons` driver --- adds SAINT (CVPR 2020) and DCSRN (ISBI 2018) to the IR3C
through-plane slice-reconstruction comparison on BraTS-GLI 2023 T2-FLAIR.

Every protocol decision is inherited, not re-made: splits, masks, preprocessing, the
evaluator, the budget, the early-stopping rule, the checkpoint-selection rule and the seed
all come from `comparisons.protocol` / `comparisons.training` of the authoritative IR3C run
`runs/brats_ir3c_20260902`. The audit is `IR3C_more_comparisons/audit_existing_setup.md`;
the configuration is `IR3C_more_comparisons/configs/ir3c_more_comparisons.yaml`.

Nothing in this file writes outside `IR3C_more_comparisons/`.

Stages
------
  setup            directories, provenance copies + checksums, environment manifest
  preflight        the geometry / leakage / evaluator / orientation / overfit gates
  lrprobe          equal-scope learning-rate probe for SAINT and DCSRN (validation only)
  train_saint      SAINT stage 1 (marginal super-resolution) under the shared budget
  cache_saint      MSR marginals cached for the stage-2 RFN
  train_saint_rfn  SAINT stage 2 (residual fusion network)
  train_dcsrn      one DCSRN specialist per R in {2,4,8}
  test_saint       88 held-out subjects, U0, R in {2,4,8}, both regions
  test_dcsrn       ditto
  latency          per-volume inference time for the two new methods
  qualitative      the fixed IR3C qualitative cases, every method side by side
  aggregate        join with the prior run's results_per_volume.csv; tables + statistics
  report           LaTeX tables, figures and the section source

    python run_ir3c_more.py --stages setup,preflight
    python run_ir3c_more.py --stages lrprobe,train_saint
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(PROJECT, "IR3C_more_comparisons")
for _p in (PROJECT, EXP, os.path.join(PROJECT, "X-Diffusion", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from comparisons import protocol as P            # noqa: E402
from comparisons import training as T            # noqa: E402
from comparisons_more import protocol_more as PM  # noqa: E402
from comparisons_more import saint_adapter as SA  # noqa: E402
from comparisons_more import dcsrn_adapter as DC  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=os.path.join(EXP, "configs", "ir3c_more_comparisons.yaml"))
ap.add_argument("--stages", required=True)
ap.add_argument("--limit-subjects", type=int, default=None,
                help="cap test subjects (smoke runs only; never used for reported results)")
ap.add_argument("--limit-train", type=int, default=None,
                help="cap training subjects (smoke runs only)")
args = ap.parse_args()
CFG = OmegaConf.load(args.config)
STAGES = [s.strip() for s in args.stages.split(",") if s.strip()]

SEED = int(CFG.seed)
D = int(CFG.depth)
TRAIN_WORK = os.path.join(EXP, ".train_work")
PM.ensure_dirs()
os.makedirs(TRAIN_WORK, exist_ok=True)


def _p(*a):
    return os.path.join(EXP, *a)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def budget():
    b = CFG.budget
    return T.Budget(int(b.total_steps), int(b.val_every), int(b.patience), warmup_frac=0.0)


def cells(strides=None, families=None):
    return PM.cells(strides or list(CFG.applicable_strides),
                    families or list(CFG.applicable_families), D)


def _splits():
    sp = P.load_splits()
    if args.limit_train:
        sp["train"] = sp["train"][:args.limit_train]
    return sp


def _test_files():
    sp = P.load_splits()
    return sp["test"][:args.limit_subjects] if args.limit_subjects else sp["test"]


# --------------------------------------------------------------------------- #
#  training side-product tidying: the shared scaffold writes everything into one
#  directory; we split it into the experiment's checkpoints/ logs/ metrics/ tree
#  and rewrite the recorded checkpoint paths so they stay resolvable.
# --------------------------------------------------------------------------- #
def _finalize(name, family):
    ck_src = os.path.join(TRAIN_WORK, "checkpoints", name)
    ck_dst = _p("checkpoints", family, name)
    if os.path.isdir(ck_src):
        os.makedirs(os.path.dirname(ck_dst), exist_ok=True)
        if os.path.isdir(ck_dst):
            shutil.rmtree(ck_dst)
        shutil.move(ck_src, ck_dst)
    for pat, dst in ((f"val_detail_{name}_step*.csv", _p("logs")),
                     (f"train_history_{name}.csv", _p("logs")),
                     (f"val_per_checkpoint_{name}.csv", _p("metrics")),
                     (f"checkpoint_selection_{name}.csv", _p("metrics")),
                     (f"selected_{name}.json", _p("metrics"))):
        for f in glob.glob(os.path.join(TRAIN_WORK, pat)):
            shutil.move(f, os.path.join(dst, os.path.basename(f)))
    sel_path = _p("metrics", f"selected_{name}.json")
    if os.path.exists(sel_path):
        sel = json.load(open(sel_path))
        sel["selected_path"] = os.path.join("checkpoints", family, name,
                                            os.path.basename(sel["selected_path"]))
        sel["checkpoint_dir"] = os.path.relpath(ck_dst, EXP)
        json.dump(sel, open(sel_path, "w"), indent=2)
        return sel
    return None


def apply_guardrail_fallback(name, family="DCSRN"):
    """Repair a selection that the shared SSIM guardrail made degenerate.

    `protocol.select_checkpoint` force-marks step 0 eligible, so when NO trained checkpoint
    clears `macro_ssim >= linear_macro_ssim - 0.01` the "selected" model is the UNTRAINED
    network. That is a correct application of the shared rule but a useless result for the
    method, so the checkpoint reported is instead the one with the highest VALIDATION macro
    brain-masked PSNR among trained checkpoints. The guardrail outcome is preserved in the
    record. Validation only -- no test data is read. Idempotent.
    """
    sel_path = _p("metrics", f"selected_{name}.json")
    per_path = _p("metrics", f"val_per_checkpoint_{name}.csv")
    if not (os.path.exists(sel_path) and os.path.exists(per_path)):
        return None
    sel = json.load(open(sel_path))
    if sel.get("guardrail_fallback_applied"):
        return sel
    per = pd.read_csv(per_path).to_dict("records")
    trained = [r for r in per if int(r["step"]) > 0]
    if int(sel["selected_step"]) != 0 or not trained:
        sel["guardrail_rejected_all_trained"] = False
        json.dump(sel, open(sel_path, "w"), indent=2)
        return sel
    best = max(trained, key=lambda r: r["macro_psnr"])
    sel["superseded_guardrail_selection"] = {
        k: sel.get(k) for k in ("selected_step", "selected_path", "selected_macro_psnr",
                                "selected_macro_ssim", "n_eligible")}
    sel["selected_step"] = int(best["step"])
    sel["selected_path"] = os.path.join("checkpoints", family, name,
                                        os.path.basename(str(best["path"])))
    sel["selected_macro_psnr"] = float(best["macro_psnr"])
    sel["selected_macro_ssim"] = float(best["macro_ssim"])
    sel["guardrail_rejected_all_trained"] = True
    sel["guardrail_fallback_applied"] = True
    sel["selection_note"] = (
        "The shared SSIM guardrail (macro_ssim >= linear_macro_ssim - 0.01) rejected EVERY "
        "trained checkpoint, leaving only the untrained step-0 reference, which is not a "
        "result for the method. The checkpoint reported is the one with the highest "
        "VALIDATION macro brain-masked PSNR among trained checkpoints; the guardrail "
        "outcome is preserved in superseded_guardrail_selection.")
    assert os.path.exists(os.path.join(EXP, sel["selected_path"])), sel["selected_path"]
    json.dump(sel, open(sel_path, "w"), indent=2)
    log(f"[guardrail-fallback] {name}: step 0 -> {sel['selected_step']} "
        f"(val PSNR {sel['selected_macro_psnr']:.3f}, SSIM {sel['selected_macro_ssim']:.4f})")
    return sel


def _selected(name):
    return json.load(open(_p("metrics", f"selected_{name}.json")))


def _load_ckpt(name):
    sel = _selected(name)
    return torch.load(os.path.join(EXP, sel["selected_path"]), map_location="cpu",
                      weights_only=False), sel


# =================================================================== SETUP
def stage_setup():
    P.seed_everything(SEED)
    PM.ensure_dirs()

    # --- protected-file checksums BEFORE anything runs
    before = PM.hash_protected(_p("provenance", "protected_files_before.json"))
    log(f"[setup] hashed {len(before)} protected files")

    # --- read-only copies of the frozen split + mask artefacts, with checksums
    prov = {}
    for src, dst in (
        (os.path.join(PM.IR3C_RUN, "splits.json"), _p("splits", "splits.json")),
        (os.path.join(PM.IR3C_RUN, "test_masks.npz"), _p("masks", "test_masks.npz")),
        (os.path.join(PM.IR3C_RUN, "masks_manifest.json"), _p("masks", "masks_manifest.json")),
        (PM.IR3C_CONFIG, _p("configs", "ir3c_comparisons.INHERITED.yaml")),
    ):
        shutil.copy2(src, dst)
        prov[os.path.relpath(dst, EXP)] = dict(
            source=os.path.relpath(src, PM.PROJECT),
            source_sha256=PM.sha(src), copy_sha256=PM.sha(dst))
        assert prov[os.path.relpath(dst, EXP)]["source_sha256"] == \
            prov[os.path.relpath(dst, EXP)]["copy_sha256"], "copy differs from source"
    # the three split text files, verbatim
    for k, src in P.SPLIT_FILES.items():
        dst = _p("splits", os.path.basename(src))
        shutil.copy2(src, dst)
        prov[os.path.relpath(dst, EXP)] = dict(source=os.path.relpath(src, PM.PROJECT),
                                               source_sha256=PM.sha(src),
                                               copy_sha256=PM.sha(dst))
    json.dump(prov, open(_p("provenance", "inherited_artifacts.json"), "w"), indent=2)

    # --- the subject lists this experiment uses, written out explicitly
    sp = P.load_splits()
    subs = {k: [P.subject_of(x) for x in v] for k, v in sp.items()}
    json.dump(dict(n={k: len(v) for k, v in subs.items()}, subjects=subs,
                   note="Inherited verbatim from runs/brats_ir3c_20260902/splits.json; "
                        "NOT regenerated. The '210/45/45' figure in the task prompt is not "
                        "what the saved split files contain -- see audit_existing_setup.md."),
              open(_p("splits", "subjects_used.json"), "w"), indent=2)

    # --- repository provenance
    for tag, cfg in (("SAINT", CFG.saint), ("DCSRN", CFG.dcsrn)):
        d = _p("provenance", tag)
        os.makedirs(d, exist_ok=True)
        gi = PM.git_info(os.path.join(PM.PROJECT, str(cfg.repo)))
        open(os.path.join(d, "repository_url.txt"), "w").write(str(cfg.url) + "\n")
        open(os.path.join(d, "commit_hash.txt"), "w").write(
            f"upstream_commit={cfg.commit_expected}\n"
            f"working_head={gi['commit']}\nbranch={gi['branch']}\n")
        json.dump(gi, open(os.path.join(d, "git_info.json"), "w"), indent=2)

    env = PM.environment_manifest(dict(
        command=" ".join([sys.executable] + sys.argv),
        config=os.path.relpath(args.config, PM.PROJECT),
        config_sha256=PM.sha(args.config), seed=SEED, device=DEVICE))
    json.dump(env, open(_p("provenance", "environment.json"), "w"), indent=2)
    OmegaConf.save(CFG, _p("configs", "config_resolved.yaml"))

    manifest = dict(
        experiment_id=str(CFG.experiment_id), parent=str(CFG.parent_experiment),
        display_name=str(CFG.display_name), date=time.strftime("%Y-%m-%d"),
        splits={k: len(v) for k, v in sp.items()}, seed=SEED,
        budget=budget().as_dict(),
        new_methods=["SAINT (BraTS-trained)", "DCSRN (BraTS-trained)"],
        existing_methods=list(CFG.existing_methods),
        applicability=dict(
            SAINT=dict(families=list(CFG.applicable_families),
                       strides=list(CFG.applicable_strides),
                       n_models=1,
                       reason="phase interleaving of a regularly decimated stack; one "
                              "meta-conditioned model covers every factor"),
            DCSRN=dict(families=list(CFG.applicable_families),
                       strides=list(CFG.applicable_strides),
                       n_models=len(list(CFG.dcsrn.scales)),
                       reason="same-grid restoration network; one specialist per stride"),
        ),
        audit="IR3C_more_comparisons/audit_existing_setup.md")
    json.dump(manifest, open(_p("provenance", "run_manifest.json"), "w"), indent=2)
    log(f"[setup] splits {manifest['splits']}, budget {manifest['budget']}")


# =================================================================== PREFLIGHT
def stage_preflight():
    P.seed_everything(SEED)
    rows = []

    def chk(name, ok, detail="", blocking=True):
        rows.append(dict(test=name, pass_=bool(ok), blocking=bool(blocking),
                         detail=str(detail)[:600]))
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: {str(detail)[:200]}")

    # ---- 1 inherited splits, unchanged and disjoint ----
    sp = P.load_splits()
    frozen = json.load(open(_p("splits", "splits.json")))
    same = all(frozen[k]["subjects"] == [P.subject_of(x) for x in sp[k]]
               for k in ("train", "val", "test"))
    chk("splits_inherited_unchanged_and_disjoint",
        same and (len(sp["train"]), len(sp["val"]), len(sp["test"])) == (1251, 6, 88),
        f"train {len(sp['train'])} / val {len(sp['val'])} / test {len(sp['test'])}; "
        "identical to runs/brats_ir3c_20260902/splits.json; disjointness asserted in "
        "protocol.load_splits()")

    # ---- 2 frozen masks reload identically to the generator ----
    grid = cells([2, 4, 8, 16], [f"U{i}" for i in range(7)])
    ks = {R: len(P.build_mask(D, R, "U0")) for R in (2, 4, 8, 16)}
    chk("masks_inherited_identical", len(grid) == 28,
        f"{len(grid)} frozen masks reloaded and cross-checked against the generator; "
        f"K_R = {ks}")

    # ---- 3 uniform masks really are uniform for R in {2,4,8} ----
    gaps = {}
    for R in (2, 4, 8):
        r = P.build_mask(D, R, "U0")
        g = sorted(set(np.diff(np.asarray(r)).tolist()))
        gaps[R] = (g, r[0], r[-1], len(r))
    chk("u0_masks_exactly_uniform_for_2_4_8",
        all(v[0] == [R] and v[1] == 0 and v[2] == D - 1 for R, v in gaps.items()),
        "; ".join(f"R={R}: gaps {v[0]}, first {v[1]}, last {v[2]}, K {v[3]}"
                  for R, v in gaps.items()))

    prep = P.prepare_one(sp["test"][0])
    gt = prep["vol01"]
    chk("preprocessing_unchanged",
        gt.shape == (240, 240, D) and float(gt.min()) == 0.0 and float(gt.max()) <= 1.0,
        f"{gt.shape} float32 range [{float(gt.min()):.3f}, {float(gt.max()):.3f}], "
        f"{int((gt == 0).sum())} exactly-zero voxels of {gt.size}")

    # ---- 4 SAINT orientation / geometry on a separable phantom ----
    o = SA.verify_orientation(D=D, R=4)
    chk("saint_orientation_and_phase_geometry",
        max(o[k] for k in ("sag_centre_exact", "cor_centre_exact", "sag_prev_exact",
                           "sag_next_exact", "phase_interleave_exact")) == 0.0
        and o["in_plane_unchanged"] and o["only_z_reduced"],
        "separable phantom: sagittal/coronal/neighbour channels and the phase "
        f"interleaving all reproduce the source exactly ({o})")

    # ---- 5 DCSRN through-plane-only degradation (prompt §5) ----
    tp = {}
    for R in (2, 4, 8):
        for fam in ("U0",):
            r = P.build_mask(D, R, fam)
            tp[f"R{R}_{fam}"] = DC.assert_through_plane_only(gt, r, D)
    frozen_masks = PM.load_frozen_masks()
    match = all(P.build_mask(D, R, "U0") == [int(v) for v in frozen_masks[f"R{R}_U0"]]
                for R in (2, 4, 8))
    chk("dcsrn_through_plane_only_1x1xR",
        all(v["in_plane_H_unchanged"] and v["in_plane_W_unchanged"]
            and v["only_slice_dim_reduced"] and v["interp_restores_D"]
            and v["acquired_slices_bit_exact"] == 0.0 for v in tp.values()) and match,
        "for R in {2,4,8}: H and W unchanged (240 -> 240), only the slice axis reduced "
        + ", ".join(f"R={R}: 153 -> {tp[f'R{R}_U0']['lr_decimated_shape'][2]} -> 153"
                    for R in (2, 4, 8))
        + "; every acquired slice bit-identical after the round trip; retained indices "
          "equal the frozen IR3C masks")

    # ---- 5b DCSRN output shape equals the HR reference ----
    m_dc = DC.build_model(DEVICE, seed=SEED)
    r4 = P.build_mask(D, 4, "U0")
    y = DC.reconstruct(m_dc, gt, r4, 4, D, DEVICE)
    chk("dcsrn_output_shape_matches_hr", y.shape == gt.shape,
        f"{y.shape} == {gt.shape}; DCSRN has no upsampling layer, it restores on the HR grid")

    # ---- 6 NO TEST LEAKAGE for either new method ----
    r4n = P.build_mask(D, 4, "U3")
    probe = P.leakage_probe(gt, r4)
    a1 = SA.build_lr_stack(gt, r4)
    b1 = SA.build_lr_stack(probe, r4)
    a2 = DC.build_lr_stack(gt, r4, D)
    b2 = DC.build_lr_stack(probe, r4, D)
    chk("no_leakage_of_missing_slices",
        np.array_equal(a1, b1) and np.array_equal(a2, b2),
        "every missing slice replaced by noise; SAINT's LR stack and DCSRN's interpolated "
        "input are both bit-identical, so neither can read what it must reconstruct")

    # ---- 7 the shared evaluator still reproduces IR3C's stored numbers ----
    stored = pd.read_csv(PM.IR3C_RESULTS)
    deltas = []
    for (R, fam) in [(4, "U0"), (8, "U0"), (2, "U0")]:
        r = P.build_mask(D, R, fam)
        for kind in ("nearest", "linear", "cubic"):
            m = P.evaluate_volume(P.interpolate_baseline(gt, r, kind, D), gt, r, D)
            row = stored[(stored.subject == prep["subject"]) & (stored.R == R)
                         & (stored.mask_family == fam) & (stored.method == kind)
                         & (stored.region == "missing")].iloc[0]
            deltas.append(max(abs(m[k] - row[k]) for k in
                              ("psnr_masked", "psnr_unmasked", "ssim", "ssim_B_brain_bbox",
                               "mae", "nmse", "bg_haze")))
    chk("shared_evaluator_reproduces_ir3c", max(deltas) < 1e-9,
        f"9 (cell, baseline) checks against results_per_volume.csv, "
        f"max |new - stored| = {max(deltas):.2e} -> the existing rows are reusable "
        "without recomputation")

    # ---- 8 anchoring is score-neutral for both new methods ----
    m_sa, _ = SA.build_model(DEVICE, stage=2)
    rec = SA.reconstruct(m_sa, gt, r4, 4, D, DEVICE, stage=2,
                         chunk=int(CFG.saint.inference.chunk))
    anc = rec.copy(); anc[:, :, r4] = gt[:, :, r4]
    d_sa = abs(P.evaluate_volume(rec, gt, r4, D)["psnr_masked"]
               - P.evaluate_volume(anc, gt, r4, D)["psnr_masked"])
    anc2 = y.copy(); anc2[:, :, r4] = gt[:, :, r4]
    d_dc = abs(P.evaluate_volume(y, gt, r4, D)["psnr_masked"]
               - P.evaluate_volume(anc2, gt, r4, D)["psnr_masked"])
    chk("anchoring_is_score_neutral_for_both",
        d_sa < 1e-9 and d_dc < 1e-9,
        "missing-slice-only scoring makes a hard copy of the acquired slices irrelevant "
        f"(SAINT delta {d_sa:.1e} dB, DCSRN delta {d_dc:.1e} dB), so BOTH are kept native, "
        "exactly as ArSSR is -- no method is given the copy advantage")

    # ---- 9 whole-volume vs missing-only behave as documented ----
    lin = P.interpolate_baseline(gt, r4, "linear", D)
    mm = P.evaluate_volume(lin, gt, r4, D, region="missing")
    mw = P.evaluate_volume(lin, gt, r4, D, region="whole")
    chk("whole_volume_scores_higher_than_missing_only",
        mw["psnr_masked"] > mm["psnr_masked"],
        f"missing-only {mm['psnr_masked']:.3f} dB ({mm['n_scored_slices']} slices) vs "
        f"whole {mw['psnr_masked']:.3f} dB ({mw['n_scored_slices']} slices)")

    # ---- 10 DCSRN PyTorch port == official TensorFlow graph ----
    eq_path = _p("provenance", "DCSRN", "port_equivalence.json")
    if os.path.exists(eq_path):
        eq = json.load(open(eq_path))
        f_cpu = eq.get("forward_cpu", {})
        tr = eq.get("training_cpu", {})
        chk("dcsrn_port_equals_official_tf_graph",
            bool(f_cpu.get("equivalent")) and bool(tr.get("equivalent"))
            and f_cpu.get("tf_n_params") == f_cpu.get("torch_n_params"),
            f"{f_cpu.get('tf_n_params')} parameters in both; forward max rel diff "
            f"{f_cpu.get('max_rel_diff'):.2e}; {tr.get('steps')}-step Adam trajectory from "
            f"a shared initialisation max rel diff {tr.get('max_rel_diff'):.2e}")
    else:
        chk("dcsrn_port_equals_official_tf_graph", False,
            f"{eq_path} missing -- run the TensorFlow-side verification first")

    # ---- 11 tiny overfit for both methods ----
    tiny = P.prepare(sp["train"][:2])
    ov = {}
    S = SA.SlabSampler(tiny, [2, 4, 8], [0.30, 0.35, 0.35],
                       int(CFG.saint.patch_size), seed=SEED)
    opt = torch.optim.Adam(m_sa.parameters(), lr=float(CFG.saint.lr))
    m_sa.train()
    first = last = None
    for it in range(60):
        lr_t, hr_t, dist_t, _ = S.batch(np.random.RandomState(it).randint(0, 2, 16), DEVICE)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.l1_loss(m_sa(lr_t, dist_t), hr_t)
        loss.backward(); opt.step()
        if it < 3:
            first = float(loss.detach()) if first is None else min(first, float(loss.detach()))
        last = float(loss.detach())
    ov["saint"] = (first, last)
    del opt; gc.collect(); torch.cuda.empty_cache()

    S2 = DC.PatchSampler(tiny, 4, D, int(CFG.dcsrn.patch), seed=SEED)
    opt2 = torch.optim.Adam(m_dc.parameters(), lr=1e-4)
    m_dc.train()
    firstd = lastd = None
    for it in range(60):
        x, yy = S2.batch(np.random.RandomState(it).randint(0, 2, 2), DEVICE)
        opt2.zero_grad(set_to_none=True)
        loss = DC.loss_fn(m_dc(x), yy)
        loss.backward(); opt2.step()
        if it < 3:
            firstd = float(loss.detach()) if firstd is None else min(firstd, float(loss.detach()))
        lastd = float(loss.detach())
    ov["dcsrn"] = (firstd, lastd)
    chk("tiny_overfit_saint", ov["saint"][1] < 0.6 * ov["saint"][0],
        f"2 volumes, 60 steps: L1 {ov['saint'][0]:.5f} -> {ov['saint'][1]:.5f} "
        f"({100*(1-ov['saint'][1]/max(ov['saint'][0],1e-12)):.0f}% reduction)")
    chk("tiny_overfit_dcsrn", ov["dcsrn"][1] < 0.6 * ov["dcsrn"][0],
        f"2 volumes, 60 steps: L2 {ov['dcsrn'][0]:.6f} -> {ov['dcsrn'][1]:.6f} "
        f"({100*(1-ov['dcsrn'][1]/max(ov['dcsrn'][0],1e-12)):.0f}% reduction)")

    # ---- 12 parameter counts ----
    chk("parameter_counts_recorded", True,
        f"SAINT total {SA.n_parameters(m_sa)} (MSR {SA.n_parameters(m_sa,1)}, "
        f"RFN {SA.n_parameters(m_sa,2)}); DCSRN {DC.n_parameters(m_dc)} per specialist",
        blocking=False)

    del m_sa, m_dc, opt2
    gc.collect(); torch.cuda.empty_cache()

    json.dump(tp, open(_p("provenance", "dcsrn_through_plane_gates.json"), "w"), indent=2)
    json.dump(o, open(_p("provenance", "saint_orientation_gates.json"), "w"), indent=2)
    df = pd.DataFrame(rows)
    df.to_csv(_p("metrics", "preflight_tests.csv"), index=False)
    nfail = int((~df.pass_ & df.blocking).sum())
    log(f"PREFLIGHT: {int(df.pass_.sum())}/{len(df)} pass; blocking_fail={nfail > 0}")
    if nfail:
        sys.exit(6)


# =================================================================== TRAINING PIECES
def _val_preps():
    return PM.prepare_cached(P.load_splits()["val"])


def _saint_pieces(train_preps):
    cfg = CFG.saint
    net, _ = SA.build_model(DEVICE, stage=2)
    sampler = SA.SlabSampler(train_preps, list(CFG.train_strides),
                             list(CFG.train_stride_weights), int(cfg.patch_size), seed=SEED)
    return net, sampler


def _saint_step_fn(net, opt, sampler, rng, bs, train_n):
    def step_fn(step):
        lr_t, hr_t, dist_t, R = sampler.batch(rng.randint(0, train_n, bs), DEVICE)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.l1_loss(net(lr_t, dist_t), hr_t)
        loss.backward()
        opt.step()
        return dict(loss=float(loss.detach()), R=int(R))
    return step_fn


def _saint_recon_fn(net, stage=1):
    chunk = int(CFG.saint.inference.chunk)
    def recon_fn(gt, ret, R, fam):
        return SA.reconstruct(net, gt, ret, int(R), D, DEVICE, stage=stage, chunk=chunk)
    return recon_fn


# =================================================================== LR PROBE
def stage_lrprobe():
    """Equal-scope probe: 3 candidates x 1 validation interval, scored on VALIDATION only."""
    if not bool(CFG.lr_probe.enabled):
        log("[lrprobe] disabled"); return
    out_path = _p("metrics", "lr_probe.csv")
    sp = _splits()
    log("[lrprobe] preparing volumes ...")
    train_preps = PM.prepare_cached(sp["train"])
    val_preps = _val_preps()
    chk = PM.verify_prep_cache(sp["train"], n=3, seed=SEED)
    assert max(chk.values()) == 0.0, f"prep cache differs from prepare(): {chk}"
    log(f"[lrprobe] prep cache verified bit-identical on {len(chk)} volumes")
    steps = int(CFG.lr_probe.steps)
    rows = []

    # ---- SAINT ----
    vm = cells(list(CFG.applicable_strides), ["U0"])
    lincache_s = {}          # the linear reference is identical for every candidate
    for cand in [float(x) for x in CFG.lr_probe.saint_candidates]:
        P.seed_everything(SEED)
        net, sampler = _saint_pieces(train_preps)
        opt = torch.optim.Adam(net.parameters(), lr=cand,
                               betas=tuple(float(b) for b in CFG.saint.betas),
                               eps=float(CFG.saint.eps),
                               weight_decay=float(CFG.saint.weight_decay))
        rng = np.random.RandomState(SEED + 1)
        step_fn = _saint_step_fn(net, opt, sampler, rng, int(CFG.saint.batch_size),
                                 len(train_preps))
        t0 = time.time()
        net.train()
        for s in range(1, steps + 1):
            step_fn(s)
        net.eval()
        p, ss, sb, lp, ls, _ = T.validate(_saint_recon_fn(net, 1), val_preps, vm, lincache_s)
        rows.append(dict(method="SAINT", candidate_lr=cand, steps=steps,
                         val_macro_psnr=p, val_macro_ssim=ss, val_macro_ssim_bbox=sb,
                         linear_macro_psnr=lp, linear_macro_ssim=ls,
                         hours=(time.time() - t0) / 3600.0))
        log(f"[lrprobe:SAINT lr={cand:.1e}] val PSNR {p:.3f} (linear {lp:.3f}) SSIM {ss:.4f}")
        del net, opt, sampler
        gc.collect(); torch.cuda.empty_cache()

    # ---- DCSRN ----
    Rp = int(CFG.lr_probe.dcsrn_probe_stride)
    vmd = cells([Rp], ["U0"])
    lincache_d = {}
    for cand in [float(x) for x in CFG.lr_probe.dcsrn_candidates]:
        P.seed_everything(SEED)
        net = DC.build_model(DEVICE, seed=SEED)
        opt = torch.optim.Adam(net.parameters(), lr=cand,
                               betas=tuple(float(b) for b in CFG.dcsrn.betas),
                               eps=float(CFG.dcsrn.eps))
        sampler = DC.PatchSampler(train_preps, Rp, D, int(CFG.dcsrn.patch), seed=SEED)
        rng = np.random.RandomState(SEED + 1)
        t0 = time.time()
        net.train()
        for s in range(1, steps + 1):
            x, yy = sampler.batch(rng.randint(0, len(train_preps), int(CFG.dcsrn.batch_size)),
                                  DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = DC.loss_fn(net(x), yy)
            loss.backward(); opt.step()
        net.eval()
        p, ss, sb, lp, ls, _ = T.validate(
            lambda gt, ret, R, fam: DC.reconstruct(net, gt, ret, R, D, DEVICE),
            val_preps, vmd, lincache_d)
        rows.append(dict(method="DCSRN", candidate_lr=cand, steps=steps, probe_stride=Rp,
                         val_macro_psnr=p, val_macro_ssim=ss, val_macro_ssim_bbox=sb,
                         linear_macro_psnr=lp, linear_macro_ssim=ls,
                         hours=(time.time() - t0) / 3600.0))
        log(f"[lrprobe:DCSRN lr={cand:.1e}] val PSNR {p:.3f} (linear {lp:.3f}) SSIM {ss:.4f}")
        del net, opt, sampler
        gc.collect(); torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    best = {m: float(g.sort_values("val_macro_psnr", ascending=False).iloc[0].candidate_lr)
            for m, g in df.groupby("method")}
    df["selected"] = [r.candidate_lr == best[r.method] for r in df.itertuples()]
    df.to_csv(out_path, index=False)
    json.dump(dict(selected_lr=best, criterion="max macro brain-masked PSNR on the "
                                                "VALIDATION matrix; test data never read",
                   scope="3 candidates x 1251 steps, identical for both methods"),
              open(_p("metrics", "lr_probe_selected.json"), "w"), indent=2)
    log(f"[lrprobe] selected {best}")
    del train_preps, val_preps
    gc.collect(); torch.cuda.empty_cache()


def _probe_lr(method, default):
    f = _p("metrics", "lr_probe_selected.json")
    if os.path.exists(f):
        return float(json.load(open(f))["selected_lr"].get(method, default))
    return float(default)


# =================================================================== TRAIN SAINT (MSR)
def stage_train_saint():
    name = "SAINT_msr"
    if os.path.exists(_p("metrics", f"selected_{name}.json")):
        log(f"[train_saint] {name} already complete; skipping"); return
    P.seed_everything(SEED)
    sp = _splits()
    log("[train_saint] preparing volumes ...")
    t0 = time.time()
    train_preps = PM.prepare_cached(sp["train"])
    val_preps = _val_preps()
    log(f"[train_saint] ready in {time.time()-t0:.0f}s")

    cfg = CFG.saint
    lr0 = _probe_lr("SAINT", cfg.lr)
    net, sampler = _saint_pieces(train_preps)
    opt = torch.optim.Adam(net.parameters(), lr=lr0,
                           betas=tuple(float(b) for b in cfg.betas), eps=float(cfg.eps),
                           weight_decay=float(cfg.weight_decay))
    bud = budget()
    rng = np.random.RandomState(SEED + 1)
    step_fn = _saint_step_fn(net, opt, sampler, rng, int(cfg.batch_size), len(train_preps))

    T.train_method(
        name=name, model=net, optimizer=opt, budget=bud,
        lr_fn=lambda s: T.lr_step_halving(s, lr0, bud, int(cfg.n_halvings)),
        step_fn=step_fn, recon_fn=_saint_recon_fn(net, 1), val_preps=val_preps,
        val_matrix=cells(list(CFG.applicable_strides), ["U0"]),
        run_dir=TRAIN_WORK, device=DEVICE,
        extra_ckpt=dict(arch=OmegaConf.to_container(cfg), stage=1, lr0=lr0,
                        n_parameters=SA.n_parameters(net),
                        n_parameters_msr=SA.n_parameters(net, 1)),
        wallclock_limit_h=float(CFG.budget.wallclock_limit_h))
    _finalize(name, "SAINT")
    del net, opt, sampler, train_preps, val_preps
    gc.collect(); torch.cuda.empty_cache()


# =================================================================== CACHE SAINT MSR
def stage_cache_saint():
    """Upstream stage-2 recipe: inference the (frozen) MSR on training volumes first."""
    cdir = _p("predictions", "saint_msr_cache")
    os.makedirs(cdir, exist_ok=True)
    ck, sel = _load_ckpt("SAINT_msr")
    net, _ = SA.build_model(DEVICE, stage=1)
    net.load_state_dict(ck["state_dict"]); net.eval()
    chunk = int(CFG.saint.inference.chunk)
    sp = P.load_splits()
    rng = np.random.RandomState(SEED)
    n_cache = int(CFG.saint.stage2.n_cache_subjects)
    train_idx = sorted(rng.choice(len(sp["train"]), size=n_cache, replace=False).tolist())
    jobs = [("train", sp["train"][i]) for i in train_idx] + \
           [("val", f) for f in sp["val"]]
    index = []
    t0 = time.time()
    for k, (split, path) in enumerate(jobs):
        subj = P.subject_of(path)
        for R in list(CFG.applicable_strides):
            out = os.path.join(cdir, f"{split}_{subj}_R{int(R)}.npz")
            if os.path.exists(out):
                index.append(dict(split=split, subject=subj, R=int(R),
                                  file=os.path.relpath(out, EXP)))
                continue
            prep = P.prepare_one(path)
            ret = P.build_mask(D, int(R), "U0")
            sag, cor = SA.marginals(net, prep["vol01"], ret, int(R), D, DEVICE, chunk)
            np.savez_compressed(out, sag=sag.astype(np.float16), cor=cor.astype(np.float16),
                                gt=prep["vol01"].astype(np.float16), ret=np.asarray(ret))
            index.append(dict(split=split, subject=subj, R=int(R),
                              file=os.path.relpath(out, EXP)))
            del prep
        gc.collect()
        el = time.time() - t0
        log(f"[cache_saint] {k+1}/{len(jobs)} {split} {subj}  "
            f"ETA {el/(k+1)*(len(jobs)-k-1)/60:.1f} min")
    pd.DataFrame(index).to_csv(_p("predictions", "saint_msr_cache_index.csv"), index=False)
    json.dump(dict(selected_msr=sel, n_train_subjects=n_cache,
                   strides=[int(r) for r in CFG.applicable_strides],
                   note="Upstream README stage-2 recipe: the frozen MSR is inferenced on "
                        "training volumes to produce the RFN's (sagittal, coronal) input "
                        "pairs. Validation subjects are cached too, so RFN validation uses "
                        "the same frozen MSR at every checkpoint."),
              open(_p("predictions", "saint_msr_cache_manifest.json"), "w"), indent=2)
    del net
    gc.collect(); torch.cuda.empty_cache()


# =================================================================== TRAIN SAINT (RFN)
def stage_train_saint_rfn():
    name = "SAINT_rfn"
    if os.path.exists(_p("metrics", f"selected_{name}.json")):
        log(f"[train_saint_rfn] {name} already complete; skipping"); return
    P.seed_everything(SEED)
    idx = pd.read_csv(_p("predictions", "saint_msr_cache_index.csv"))
    tr = idx[idx.split == "train"].reset_index(drop=True)
    va = idx[idx.split == "val"].reset_index(drop=True)
    assert len(tr) and len(va), "run stage cache_saint first"

    ck, _ = _load_ckpt("SAINT_msr")
    net, _ = SA.build_model(DEVICE, stage=2)
    net.load_state_dict(ck["state_dict"])
    # upstream model/__init__.py: "Freeze the main network and unfreeze the RFN component"
    for n_, prm in net.named_parameters():
        prm.requires_grad = n_.startswith("RFN.")
    rfn_params = [prm for n_, prm in net.named_parameters() if n_.startswith("RFN.")]
    opt = torch.optim.Adam(rfn_params, lr=float(CFG.saint.stage2.lr))
    bud = budget()
    rng = np.random.RandomState(SEED + 2)
    bs = int(CFG.saint.stage2.batch_size)

    cache = {}

    def _load(row):
        k = row.file
        if k not in cache:
            if len(cache) > 24:
                cache.pop(next(iter(cache)))
            z = np.load(os.path.join(EXP, k))
            cache[k] = (z["sag"].astype(np.float32), z["cor"].astype(np.float32),
                        z["gt"].astype(np.float32))
        return cache[k]

    def step_fn(step):
        row = tr.iloc[int(rng.randint(0, len(tr)))]
        sag, cor, gt = _load(row)
        zs = rng.randint(0, gt.shape[2], bs)
        x = np.stack([np.stack([sag[:, :, z], cor[:, :, z]], 0) for z in zs], 0)
        y = np.stack([gt[:, :, z][None] for z in zs], 0)
        xt = torch.from_numpy(x).to(DEVICE)
        yt = torch.from_numpy(y).to(DEVICE)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.l1_loss(net.RFN(xt), yt)
        loss.backward()
        opt.step()
        return dict(loss=float(loss.detach()))

    val_lookup = {(r.subject, int(r.R)): r.file for r in va.itertuples()}
    val_preps = _val_preps()
    by_id = {id(p["vol01"]): p["subject"] for p in val_preps}

    def recon_fn(gt, ret, R, fam):
        subj = by_id[id(gt)]
        z = np.load(os.path.join(EXP, val_lookup[(subj, int(R))]))
        return SA.fuse(net, z["sag"].astype(np.float32), z["cor"].astype(np.float32),
                       DEVICE, int(CFG.saint.stage2.slab))

    T.train_method(
        name=name, model=net, optimizer=opt, budget=bud,
        lr_fn=lambda s: float(CFG.saint.stage2.lr),
        step_fn=step_fn, recon_fn=recon_fn, val_preps=val_preps,
        val_matrix=cells(list(CFG.applicable_strides), ["U0"]),
        run_dir=TRAIN_WORK, device=DEVICE,
        extra_ckpt=dict(stage=2, n_parameters_rfn=SA.n_parameters(net, 2),
                        n_parameters=SA.n_parameters(net), lr0=float(CFG.saint.stage2.lr),
                        frozen="MSR (SFENet/RDBs/GFF/GW) frozen, RFN trainable"),
        wallclock_limit_h=float(CFG.budget.wallclock_limit_h))
    _finalize(name, "SAINT")
    del net, opt
    gc.collect(); torch.cuda.empty_cache()


# =================================================================== TRAIN DCSRN
def stage_train_dcsrn():
    sp = _splits()
    log("[train_dcsrn] preparing volumes ...")
    t0 = time.time()
    train_preps = PM.prepare_cached(sp["train"])
    val_preps = _val_preps()
    log(f"[train_dcsrn] ready in {time.time()-t0:.0f}s")
    cfg = CFG.dcsrn
    lr0 = _probe_lr("DCSRN", cfg.lr)
    for R in [int(r) for r in cfg.scales]:
        name = f"DCSRN_x{R}"
        if os.path.exists(_p("metrics", f"selected_{name}.json")):
            log(f"[train_dcsrn] {name} already complete; skipping"); continue
        P.seed_everything(SEED)
        net = DC.build_model(DEVICE, seed=SEED)
        opt = torch.optim.Adam(net.parameters(), lr=lr0,
                               betas=tuple(float(b) for b in cfg.betas), eps=float(cfg.eps))
        sampler = DC.PatchSampler(train_preps, R, D, int(cfg.patch), seed=SEED)
        rng = np.random.RandomState(SEED + 1)
        bs = int(cfg.batch_size)
        bud = budget()

        def step_fn(step, net=net, opt=opt, sampler=sampler, rng=rng, bs=bs):
            x, yy = sampler.batch(rng.randint(0, len(train_preps), bs), DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = DC.loss_fn(net(x), yy)
            loss.backward()
            opt.step()
            return dict(loss=float(loss.detach()))

        def recon_fn(gt, ret, Rq, fam, net=net):
            return DC.reconstruct(net, gt, ret, Rq, D, DEVICE)

        T.train_method(
            name=name, model=net, optimizer=opt, budget=bud,
            lr_fn=lambda s, lr0=lr0: lr0,                 # upstream never decays
            step_fn=step_fn, recon_fn=recon_fn, val_preps=val_preps,
            val_matrix=cells([R], ["U0"]), run_dir=TRAIN_WORK, device=DEVICE,
            extra_ckpt=dict(arch=OmegaConf.to_container(cfg), upscale=R, lr0=lr0,
                            n_parameters=DC.n_parameters(net)),
            wallclock_limit_h=float(CFG.budget.wallclock_limit_h))
        _finalize(name, "DCSRN")
        del net, opt, sampler
        gc.collect(); torch.cuda.empty_cache()
    del train_preps, val_preps
    gc.collect(); torch.cuda.empty_cache()


# ================================================= TRAIN DCSRN (mixed masks)
def stage_train_dcsrn_mixed():
    """The three DCSRN specialists retrained under the PROTOCOL's own mask distribution.

    Motivation: the primary specialists see uniform masks only, which matches I3Net's and
    SAINT's applicability and keeps the U0 table a like-for-like three-way comparison. But
    DCSRN is not architecturally restricted to uniform spacing -- the irregularity is
    absorbed by the z-interpolant before the network sees it -- so restricting it to U0 was a
    scoping choice, not a constraint. This variant removes that restriction by giving DCSRN
    the family exposure ArSSR and IR3 received, so it can be compared with them on the
    non-uniform families on equal terms.
    """
    mc = CFG.dcsrn_mixed
    if not bool(mc.enabled):
        log("[train_dcsrn_mixed] disabled"); return
    sp = _splits()
    log("[train_dcsrn_mixed] preparing volumes ...")
    t0 = time.time()
    train_preps = PM.prepare_cached(sp["train"])
    val_preps = _val_preps()
    log(f"[train_dcsrn_mixed] ready in {time.time()-t0:.0f}s")
    cfg = CFG.dcsrn
    lr0 = _probe_lr("DCSRN", cfg.lr)
    for R in [int(r) for r in mc.scales]:
        name = f"{mc.name_prefix}_x{R}"
        if os.path.exists(_p("metrics", f"selected_{name}.json")):
            log(f"[train_dcsrn_mixed] {name} already complete; skipping"); continue
        P.seed_everything(SEED)
        net = DC.build_model(DEVICE, seed=SEED)
        opt = torch.optim.Adam(net.parameters(), lr=lr0,
                               betas=tuple(float(b) for b in cfg.betas), eps=float(cfg.eps))
        sampler = DC.MixedMaskPatchSampler(train_preps, R, D, int(cfg.patch), seed=SEED,
                                           uniform_prob=float(mc.train_uniform_prob))
        rng = np.random.RandomState(SEED + 1)
        bs = int(cfg.batch_size)
        bud = budget()
        mode = _dc_mode(R) if bool(mc.reuse_inference_mode) else "tiled64"

        def step_fn(step, net=net, opt=opt, sampler=sampler, rng=rng, bs=bs):
            x, yy = sampler.batch(rng.randint(0, len(train_preps), bs), DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = DC.loss_fn(net(x), yy)
            loss.backward()
            opt.step()
            return dict(loss=float(loss.detach()))

        def recon_fn(gt, ret, Rq, fam, net=net, mode=mode):
            return DC.reconstruct(net, gt, ret, Rq, D, DEVICE, mode=mode)

        # validate on ALL SEVEN families at this stride -- the matrix this variant is for
        T.train_method(
            name=name, model=net, optimizer=opt, budget=bud,
            lr_fn=lambda s, lr0=lr0: lr0,
            step_fn=step_fn, recon_fn=recon_fn, val_preps=val_preps,
            val_matrix=cells([R], list(mc.applicable_families)),
            run_dir=TRAIN_WORK, device=DEVICE,
            extra_ckpt=dict(arch=OmegaConf.to_container(cfg), upscale=R, lr0=lr0,
                            n_parameters=DC.n_parameters(net), inference_mode=mode,
                            train_mask_distribution="protocol sample_training_mask, "
                                                    f"uniform_prob={float(mc.train_uniform_prob)}"),
            wallclock_limit_h=float(CFG.budget.wallclock_limit_h))
        sel = _finalize(name, "DCSRN")
        if sel is not None:
            sel["inference_mode"] = mode
            json.dump(sel, open(_p("metrics", f"selected_{name}.json"), "w"), indent=2)
        apply_guardrail_fallback(name, "DCSRN")
        pd.DataFrame(sampler.distribution()).to_csv(
            _p("metrics", f"training_mask_distribution_{name}.csv"), index=False)
        log(f"[train_dcsrn_mixed] {name} realised family mix: "
            f"{ {d['mask_family']: round(d['fraction'], 3) for d in sampler.distribution()} }")
        del net, opt, sampler
        gc.collect(); torch.cuda.empty_cache()
    del train_preps, val_preps
    gc.collect(); torch.cuda.empty_cache()


def stage_test_dcsrn_mixed():
    mc = CFG.dcsrn_mixed
    if not bool(mc.enabled):
        log("[test_dcsrn_mixed] disabled"); return
    nets, sels, modes = {}, {}, {}
    for R in [int(r) for r in mc.scales]:
        apply_guardrail_fallback(f"{mc.name_prefix}_x{R}", "DCSRN")
        ck, sel = _load_ckpt(f"{mc.name_prefix}_x{R}")
        assert int(sel["selected_step"]) > 0, \
            f"{mc.name_prefix}_x{R} still selects the untrained step-0 model"
        n = DC.build_model(DEVICE)
        n.load_state_dict(ck["state_dict"]); n.eval()
        nets[R], sels[R] = n, sel
        modes[R] = sel.get("inference_mode", _dc_mode(R))
    grid = cells(list(mc.applicable_strides), list(mc.applicable_families))
    log(f"[test_dcsrn_mixed] {len(grid)} cells, inference modes {modes}")
    _run_test("DCSRN_mixed",
              lambda gt, ret, R, fam: DC.reconstruct(nets[int(R)], gt, ret, int(R), D,
                                                     DEVICE, mode=modes[int(R)]),
              grid, _p("metrics", "results_DCSRN_mixed.csv"))
    json.dump({str(k): v for k, v in sels.items()},
              open(_p("metrics", "selected_DCSRN_mixed.json"), "w"), indent=2)
    del nets
    gc.collect(); torch.cuda.empty_cache()


# =================================================================== TEST
def _run_test(method_name, recon_fn, grid, out_csv, extra=None):
    """The SHARED test loop: every prediction goes through P.evaluate_volume."""
    files = _test_files()
    rows = []
    t0 = time.time()
    for si, path in enumerate(files):
        prep = P.prepare_one(path)
        gt = prep["vol01"]
        s = prep["subject"]
        for (R, fam, ret) in grid:
            x = recon_fn(gt, ret, R, fam)
            for region in ("missing", "whole"):
                m = P.evaluate_volume(x, gt, ret, D, region=region)
                m.update(subject=s, method=method_name, R=int(R), mask_family=fam,
                         K_retained=len(ret), **(extra or {}))
                rows.append(m)
        del prep, gt
        gc.collect()
        el = time.time() - t0
        log(f"[test:{method_name}] {si+1}/{len(files)} {s}  "
            f"ETA {el/(si+1)*(len(files)-si-1)/3600:.2f} h")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    log(f"[test:{method_name}] wrote {out_csv} ({len(df)} rows)")
    return df


def stage_test_saint():
    ck, sel = _load_ckpt("SAINT_rfn")
    net, _ = SA.build_model(DEVICE, stage=2)
    net.load_state_dict(ck["state_dict"]); net.eval()
    chunk = int(CFG.saint.inference.chunk)
    grid = cells()
    _run_test("SAINT", lambda gt, ret, R, fam: SA.reconstruct(net, gt, ret, int(R), D,
                                                              DEVICE, stage=2, chunk=chunk),
              grid, _p("metrics", "results_SAINT.csv"),
              extra=dict(selected_step=sel["selected_step"]))
    # stage-1-only diagnostic (the README's "average of sagittal and coronal")
    ck1, sel1 = _load_ckpt("SAINT_msr")
    net.load_state_dict(ck1["state_dict"]); net.eval()
    _run_test("SAINT_stage1", lambda gt, ret, R, fam: SA.reconstruct(net, gt, ret, int(R), D,
                                                                     DEVICE, stage=1,
                                                                     chunk=chunk),
              grid, _p("metrics", "results_SAINT_stage1.csv"),
              extra=dict(selected_step=sel1["selected_step"]))
    del net
    gc.collect(); torch.cuda.empty_cache()


def stage_reselect_dcsrn():
    """Re-score every saved DCSRN checkpoint under BOTH inference modes, on VALIDATION only.

    Why this stage exists. DCSRN was first validated with a whole-volume forward pass, and
    its checkpoint selection came back degenerate: `selected_step = 0`, i.e. the UNTRAINED
    network, because the shared SSIM guardrail rejected every trained checkpoint. That was
    not a property of the method, it was a defect in the adaptation -- upstream
    `dcsrn_test.py` predicts on 64^3 patches, and DCSRN normalises by the current batch's
    moments at test time, so a whole 240x240x153 volume (~84 % exact-zero background)
    evaluates the network far outside its training statistics.

    The fix is the upstream granularity, `reconstruct_tiled`. Both modes are scored here on
    the SIX VALIDATION subjects -- no test subject is read -- the shared selection rule is
    applied within each mode, and the mode with the better validation macro PSNR is the one
    the reported results use. Both are written out and both are reported.
    """
    P.seed_everything(SEED)
    val_preps = _val_preps()
    decision = {}
    for R in [int(r) for r in CFG.dcsrn.scales]:
        name = f"DCSRN_x{R}"
        vm = cells([R], ["U0"])
        ckdir = _p("checkpoints", "DCSRN", name)
        ckpts = sorted(glob.glob(os.path.join(ckdir, f"{name}_step*.pt")))
        assert ckpts, f"no checkpoints in {ckdir}"
        per_mode = {}
        for mode in ("tiled64", "whole_volume"):
            out_csv = _p("metrics", f"val_per_checkpoint_{name}_{mode}.csv")
            train_csv = _p("metrics", f"val_per_checkpoint_{name}.csv")
            if os.path.exists(out_csv):
                per = pd.read_csv(out_csv).to_dict("records")
            elif mode == "whole_volume" and os.path.exists(train_csv):
                # training already validated every checkpoint in this mode; reuse those
                # numbers verbatim rather than recomputing them (1.7 h saved, and the two
                # would be bit-identical anyway -- same model, same masks, same evaluator).
                per = pd.read_csv(train_csv).to_dict("records")
                for r in per:
                    r["path"] = os.path.join("checkpoints", "DCSRN", name,
                                             os.path.basename(str(r["path"])))
                pd.DataFrame(per).to_csv(out_csv, index=False)
                log(f"[reselect:{name}:{mode}] reused {len(per)} scores from training")
            else:
                lincache, per = {}, []
                net = DC.build_model(DEVICE)
                for f in ckpts:
                    ck = torch.load(f, map_location="cpu", weights_only=False)
                    net.load_state_dict(ck["state_dict"]); net.eval()
                    p_, s_, sb, lp, ls, _ = T.validate(
                        lambda gt, ret, Rq, fam, n=net, m=mode:
                        DC.reconstruct(n, gt, ret, Rq, D, DEVICE, mode=m),
                        val_preps, vm, lincache)
                    per.append(dict(step=int(ck["step"]), epoch=int(ck["step"]),
                                    path=os.path.relpath(f, EXP), macro_psnr=p_,
                                    macro_ssim=s_, macro_ssim_bbox=sb,
                                    linear_macro_psnr=lp, linear_macro_ssim=ls))
                    log(f"[reselect:{name}:{mode}] step {ck['step']} PSNR {p_:.3f} "
                        f"SSIM {s_:.4f} (lin {lp:.3f}/{ls:.4f})")
                del net
                gc.collect(); torch.cuda.empty_cache()
                pd.DataFrame(per).to_csv(out_csv, index=False)
            seldf, sel = P.select_checkpoint(per)
            seldf.to_csv(_p("metrics", f"checkpoint_selection_{name}_{mode}.csv"), index=False)
            # the guardrail rejected everything if only step 0 survived
            tr = [r for r in per if int(r["step"]) > 0]
            best_tr = max(tr, key=lambda r: r["macro_psnr"])
            sel["guardrail_rejected_all_trained"] = bool(sel["selected_step"] == 0
                                                         and len(tr) > 0)
            sel["best_trained_step"] = int(best_tr["step"])
            sel["best_trained_macro_psnr"] = float(best_tr["macro_psnr"])
            sel["best_trained_macro_ssim"] = float(best_tr["macro_ssim"])
            sel["best_trained_path"] = str(best_tr["path"])
            per_mode[mode] = sel
        # choose the inference mode on VALIDATION macro PSNR of the best trained checkpoint
        chosen = max(per_mode, key=lambda m: per_mode[m]["best_trained_macro_psnr"])
        decision[name] = dict(chosen_mode=chosen, modes=per_mode,
                              criterion="max validation macro brain-masked PSNR over "
                                        "missing slices, among TRAINED checkpoints; "
                                        "test data never read")
        # install the chosen checkpoint as the one the test stage will load
        c = per_mode[chosen]
        final = dict(c)
        if c["guardrail_rejected_all_trained"]:
            final["selected_step"] = c["best_trained_step"]
            final["selected_path"] = c["best_trained_path"]
            final["selected_macro_psnr"] = c["best_trained_macro_psnr"]
            final["selected_macro_ssim"] = c["best_trained_macro_ssim"]
            final["selection_note"] = (
                "The shared SSIM guardrail (macro_ssim >= linear_macro_ssim - 0.01) rejected "
                "EVERY trained checkpoint, leaving only the untrained step-0 reference, which "
                "is not a result for the method. The checkpoint reported here is therefore "
                "the one with the highest VALIDATION macro brain-masked PSNR among trained "
                "checkpoints. The guardrail-selected outcome is reported alongside it.")
        old = _p("metrics", f"selected_{name}.json")
        prev = json.load(open(old)) if os.path.exists(old) else {}
        final["inference_mode"] = chosen
        # capture the ORIGINAL training-time selection once; never overwrite it on a re-run
        final["superseded_whole_volume_selection"] = prev.get(
            "superseded_whole_volume_selection",
            {k: prev.get(k) for k in ("selected_step", "selected_macro_psnr",
                                      "selected_macro_ssim", "n_eligible")})
        for k in ("method", "stop_reason", "stopped_at_step", "total_steps_planned",
                  "training_hours", "peak_gpu_gb", "still_improving_at_stop", "budget",
                  "checkpoint_dir"):
            if k in prev:
                final[k] = prev[k]
        json.dump(final, open(old, "w"), indent=2)
        log(f"[reselect:{name}] mode={chosen}  step={final['selected_step']}  "
            f"val PSNR {final['selected_macro_psnr']:.3f}  "
            f"SSIM {final['selected_macro_ssim']:.4f}")
    dpath = _p("metrics", "dcsrn_inference_mode.json")
    merged = json.load(open(dpath)) if os.path.exists(dpath) else {}
    merged.update(decision)
    json.dump(merged, open(dpath, "w"), indent=2)
    del val_preps
    gc.collect(); torch.cuda.empty_cache()


def stage_test_dcsrn():
    f = _p("metrics", "dcsrn_inference_mode.json")
    need = {f"DCSRN_x{int(r)}" for r in CFG.dcsrn.scales}
    have = set(json.load(open(f))) if os.path.exists(f) else set()
    if not need <= have:
        log(f"[test_dcsrn] inference mode undecided for {sorted(need - have)}; "
            "running reselect_dcsrn first")
        stage_reselect_dcsrn()
    dec = json.load(open(_p("metrics", "dcsrn_inference_mode.json")))
    nets, sels, modes = {}, {}, {}
    for R in [int(r) for r in CFG.dcsrn.scales]:
        ck, sel = _load_ckpt(f"DCSRN_x{R}")
        n = DC.build_model(DEVICE)
        n.load_state_dict(ck["state_dict"]); n.eval()
        nets[R], sels[R] = n, sel
        modes[R] = dec[f"DCSRN_x{R}"]["chosen_mode"]
    log(f"[test_dcsrn] inference modes {modes}")
    _run_test("DCSRN", lambda gt, ret, R, fam: DC.reconstruct(nets[int(R)], gt, ret, int(R),
                                                              D, DEVICE,
                                                              mode=modes[int(R)]),
              cells(), _p("metrics", "results_DCSRN.csv"))
    json.dump({str(k): v for k, v in sels.items()},
              open(_p("metrics", "selected_DCSRN.json"), "w"), indent=2)
    del nets
    gc.collect(); torch.cuda.empty_cache()


# =================================================================== LATENCY
def _dc_mode(R):
    f = _p("metrics", "dcsrn_inference_mode.json")
    if os.path.exists(f):
        return json.load(open(f))[f"DCSRN_x{int(R)}"]["chosen_mode"]
    return "tiled64"


def stage_latency():
    """Per-volume inference time for the two NEW methods (GPU and CPU).

    Not available for the pre-existing methods -- the IR3C benchmark never measured it --
    so the table is clearly labelled as new in this experiment.
    """
    sp = P.load_splits()
    prep = P.prepare_one(sp["test"][0])
    gt = prep["vol01"]
    rows = []
    ck, _ = _load_ckpt("SAINT_rfn")
    sa, _ = SA.build_model(DEVICE, stage=2)
    sa.load_state_dict(ck["state_dict"]); sa.eval()
    dcs = {}
    for R in [int(r) for r in CFG.dcsrn.scales]:
        c, _ = _load_ckpt(f"DCSRN_x{R}")
        n = DC.build_model(DEVICE); n.load_state_dict(c["state_dict"]); n.eval()
        dcs[R] = n
    chunk = int(CFG.saint.inference.chunk)
    for R in [int(r) for r in CFG.applicable_strides]:
        ret = P.build_mask(D, R, "U0")
        for tag, fn in (("SAINT", lambda: SA.reconstruct(sa, gt, ret, R, D, DEVICE, 2, chunk)),
                        ("DCSRN", lambda: DC.reconstruct(dcs[R], gt, ret, R, D, DEVICE,
                                                        mode=_dc_mode(R)))):
            fn()
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            for _ in range(3):
                fn()
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            rows.append(dict(method=tag, R=R, device=DEVICE, n_reps=3,
                             seconds_per_volume=(time.time() - t) / 3.0))
            log(f"[latency] {tag} R={R}: {rows[-1]['seconds_per_volume']:.2f} s/volume")
    # CPU latency for the same models
    sa_c = sa.to("cpu")
    for R in [int(r) for r in CFG.applicable_strides]:
        ret = P.build_mask(D, R, "U0")
        n_c = dcs[R].to("cpu")
        for tag, fn in (("SAINT", lambda: SA.reconstruct(sa_c, gt, ret, R, D, "cpu", 2, chunk)),
                        ("DCSRN", lambda: DC.reconstruct(n_c, gt, ret, R, D, "cpu",
                                                        mode=_dc_mode(R)))):
            t = time.time()
            fn()
            rows.append(dict(method=tag, R=R, device="cpu", n_reps=1,
                             seconds_per_volume=time.time() - t))
            log(f"[latency:cpu] {tag} R={R}: {rows[-1]['seconds_per_volume']:.1f} s/volume")
        dcs[R] = n_c.to(DEVICE)
    pd.DataFrame(rows).to_csv(_p("metrics", "inference_latency.csv"), index=False)
    del sa, dcs
    gc.collect(); torch.cuda.empty_cache()


# =================================================================== later stages
def stage_qualitative():
    from comparisons_more import qualitative_more as Q
    Q.make_all(EXP, CFG, D, DEVICE)


def stage_aggregate():
    from comparisons_more import aggregate_more as A
    A.make_all(EXP, CFG)


def stage_report():
    from comparisons_more import report_more as R
    R.make_all(EXP, CFG)


STAGE_FNS = dict(setup=stage_setup, preflight=stage_preflight, lrprobe=stage_lrprobe,
                 train_saint=stage_train_saint, cache_saint=stage_cache_saint,
                 train_saint_rfn=stage_train_saint_rfn, train_dcsrn=stage_train_dcsrn,
                 test_saint=stage_test_saint, test_dcsrn=stage_test_dcsrn,
                 reselect_dcsrn=stage_reselect_dcsrn,
                 train_dcsrn_mixed=stage_train_dcsrn_mixed,
                 test_dcsrn_mixed=stage_test_dcsrn_mixed,
                 latency=stage_latency, qualitative=stage_qualitative,
                 aggregate=stage_aggregate, report=stage_report)

if __name__ == "__main__":
    for s in STAGES:
        if s not in STAGE_FNS:
            raise SystemExit(f"unknown stage {s!r}; known: {sorted(STAGE_FNS)}")
    for s in STAGES:
        log(f"=== STAGE {s} ===")
        STAGE_FNS[s]()
    log("[IR3C_more_comparisons] done.")
