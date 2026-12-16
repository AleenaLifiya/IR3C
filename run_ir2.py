"""
run_ir2.py
==========
IR2 driver --- background-constrained, full-depth image residual U-Net.

experiment_id: IR2 ; parent_experiment: IR1B1_E100

This is a NEW experiment, not an ablation: the objective gained a background fidelity term,
so IR2 numbers are not comparable to IR1 / IR1B1 / IR1B1_E100. Those runs are read-only and
remain the baseline this is measured against.

Stages: setup, preflight, train, select, test, qualitative, report
"""
import os, sys, json, time, argparse, platform, gc
import numpy as np, pandas as pd, torch
from omegaconf import OmegaConf

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT, "X-Diffusion", "scripts")); sys.path.insert(0, PROJECT)

from ldm.models.diffusion import fidelity_runtime as FR
import image_residual as IR
import nonuniform_method_adapter as A
import ir1_audit_common as AC
import ir1b1_structure_loss as SL
import ir2_components as C
import ir2_trainer as T2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AUTH = "A_fullslice_current"

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=os.path.join(PROJECT, "configs", "ir2_standalone.yaml"))
ap.add_argument("--run-dir", default=None)
ap.add_argument("--stages", default="setup,preflight,train,select,test,qualitative,report")
args = ap.parse_args()
CFG = OmegaConf.load(args.config)
STAGES = set(s.strip() for s in args.stages.split(",") if s.strip())

SEED = int(CFG.seed); np.random.seed(SEED); torch.manual_seed(SEED)
D = int(CFG.depth)
IR1_RUN = os.path.join(PROJECT, str(CFG.ir1_run))
E100_RUN = os.path.join(PROJECT, str(CFG.e100_run))
L3_RUN = os.path.join(PROJECT, str(CFG.l3_run))
TRAIN_SPLIT = os.path.join(L3_RUN, "splits", "brats2023_train.txt")
VAL_SPLIT = os.path.join(L3_RUN, "splits", "brats2023_val60.txt")
TEST_SPLIT = os.path.join(L3_RUN, "splits", "brats2023_test40.txt")
SLACK = float(CFG.selection.guardrail_slack)
EXP = str(CFG.experiment_id)
HP, WP = int(CFG.patch_hw[0]), int(CFG.patch_hw[1])

TS = time.strftime("%Y%m%d_%H%M%S")
RD = args.run_dir or os.path.join(PROJECT, "runs", f"brats_{str(CFG.experiment_id).lower()}_standalone_{TS}")
if not os.path.isabs(RD):
    RD = os.path.join(PROJECT, RD)
for s in ("checkpoints", "qualitative"):
    os.makedirs(os.path.join(RD, s), exist_ok=True)
open(os.path.join(PROJECT, ".ir2_last_run_dir"), "w").write(RD)
print(f"[IR2] run dir = {RD}\n[IR2] stages = {sorted(STAGES)}\n[IR2] device = {DEVICE}")


def _p(n): return os.path.join(RD, n)
def subject_of(p): return os.path.basename(os.path.dirname(p))
def _split(path, n):
    L = [l.strip() for l in open(path) if l.strip()]
    return [os.path.join(PROJECT, l) for l in L[:int(n)]]


def train_files(): return _split(TRAIN_SPLIT, CFG.n_train_subjects)
def val_files():   return _split(VAL_SPLIT, CFG.n_val_subjects)
def test_files():  return _split(TEST_SPLIT, CFG.n_test_subjects)


def _grid(strides, families):
    fs = json.load(open(os.path.join(IR1_RUN, "validation_matrix.json")))["family_seed"]
    g = []
    for R in list(strides):
        for fam in list(families):
            ret = (IR.masks.uniform_mask(D, R) if fam == "U0"
                   else IR.masks.nonuniform_mask(D, R, fam, int(fs[fam])))
            g.append((int(R), fam, [int(x) for x in ret]))
    return g, fs


def build_model():
    """Fresh IR2 model. The 1x1x1 head is zero-initialised, so epoch 0 reproduces linear
    interpolation exactly regardless of the (new, wider) architecture."""
    rs = float(torch.load(os.path.join(IR1_RUN, str("checkpoints/step0_ir1_linear_identity.pt")),
                          map_location="cpu", weights_only=False)["residual_scale"])
    arch = OmegaConf.to_container(CFG.arch, resolve=True)
    return IR.model.build_ir1(rs, arch=arch).to(DEVICE), rs


def _load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(DEVICE)
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck


# =================================================================== SETUP
def stage_setup():
    model, rs = build_model()
    plan = T2.plan_schedule(int(CFG.n_train_subjects), int(CFG.samples_per_volume),
                            int(CFG.batch_size), int(CFG.epochs), float(CFG.warmup_frac))
    n_par = sum(p.numel() for p in model.parameters())
    json.dump(dict(
        experiment_id=EXP, parent_experiment=str(CFG.parent_experiment),
        method_name=str(CFG.method_name), display_name=str(CFG.display_name),
        experiment_type=str(CFG.experiment_type), training_scope=str(CFG.training_scope),
        scope="STANDALONE (new objective; not comparable to IR1/IR1B1/E100)",
        changes=[
            "background fidelity term w_background=%.2f (haze)" % float(CFG.w_background),
            "FULL-DEPTH patches %d (unconditional generation + R=16)" % D,
            "log-scaled positional channels (R=16 conditioning)",
            "channels %s, %s params (capacity)" % (list(CFG.arch.channels), f"{n_par:,}"),
            "stride weights %s (oversample R=16)" % list(CFG.stride_weights)],
        gap_gating=bool(CFG.gap_gating),
        budget=dict(plan), n_parameters=int(n_par), residual_scale=rs,
        splits=dict(train=int(CFG.n_train_subjects), val=int(CFG.n_val_subjects),
                    test=int(CFG.n_test_subjects)),
        baselines=list(CFG.baselines), seed=SEED, date=time.strftime("%Y-%m-%d")),
        open(_p("run_manifest.json"), "w"), indent=2)
    open(_p("environment.txt"), "w").write(
        f"IR2\npython {platform.python_version()}\ntorch {torch.__version__}\n"
        f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}\n")
    print(f"[setup] {n_par:,} params, {plan['epochs']} epochs x {plan['steps_per_epoch']} "
          f"steps = {plan['total_steps']} steps, FULL-DEPTH {D}x{HP}x{WP}")
    del model; gc.collect(); torch.cuda.empty_cache()


# =================================================================== PREFLIGHT
def stage_preflight():
    rows = []

    def chk(name, ok, detail="", blocking=True):
        rows.append(dict(test=name, pass_=bool(ok), blocking=blocking, detail=str(detail)[:300]))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    tol = 1e-5
    v = SL.verify_against_skimage(tol=tol)
    chk("structural_loss_matches_skimage", v["max_abs_diff"] <= tol,
        f"max|torch-skimage| = {v['max_abs_diff']:.2e}")

    tr = set(subject_of(p) for p in train_files())
    va = set(subject_of(p) for p in val_files())
    te = set(subject_of(p) for p in test_files())
    chk("splits_disjoint", not (tr & va) and not (tr & te) and not (va & te),
        f"train {len(tr)} / val {len(va)} / test {len(te)}")

    plan = T2.plan_schedule(len(tr), int(CFG.samples_per_volume), int(CFG.batch_size),
                            int(CFG.epochs), float(CFG.warmup_frac))
    chk("epoch_schedule_resolves", plan["steps_per_epoch"] * plan["epochs"] == plan["total_steps"],
        f"{plan['epochs']}x{plan['steps_per_epoch']} = {plan['total_steps']} steps")

    # ---- FIX 2: a full-depth patch always contains every acquired slice ----
    fs = json.load(open(os.path.join(IR1_RUN, "validation_matrix.json")))["family_seed"]
    worst = IR.masks.nonuniform_mask(D, 16, "U4", int(fs["U4"]))
    pr = C.profiles_log(worst, D)
    n_acq_in_patch = int(pr["known"].sum())
    chk("fulldepth_patch_is_always_conditioned", n_acq_in_patch == len(list(worst)),
        f"U4/R=16 worst mask: patch sees all {n_acq_in_patch} acquired slices "
        f"(E100's 64-deep crops saw 0 in 34.6% of draws)")

    # ---- FIX 3: log-scaled channels stay in range on the worst mask ----
    gaps = IR.masks.positional_profiles(worst, D)["local_gap"]
    old = float(gaps.max() / 16.0)
    new = float(pr["gap_n"].max())
    chk("log_gap_channel_in_range", new <= 1.0,
        f"max gap {int(gaps.max())} slices -> old channel {old:.3f} (out of range), "
        f"IR2 log channel {new:.3f}")

    # ---- FIX 1: the background term actually penalises haze ----
    g = torch.zeros(1, 1, 16, 48, 48, device=DEVICE)
    g[:, :, :, 12:36, 12:36] = 0.6                     # a "brain"
    miss = torch.ones_like(g)
    brain = (g > 0).float()
    clean = g.clone()
    hazy = g.clone() + 0.15 * (1 - brain)              # grey haze outside the brain only
    lc, _ = C.ir2_loss(clean, torch.zeros_like(g), g, miss, brain,
                       float(CFG.lambda_structure), float(CFG.w_background))
    lh, th = C.ir2_loss(hazy, torch.zeros_like(g), g, miss, brain,
                        float(CFG.lambda_structure), float(CFG.w_background))
    l0c, _ = C.ir2_loss(clean, torch.zeros_like(g), g, miss, brain,
                        float(CFG.lambda_structure), 0.0)
    l0h, _ = C.ir2_loss(hazy, torch.zeros_like(g), g, miss, brain,
                        float(CFG.lambda_structure), 0.0)
    chk("background_term_penalises_haze", float(lh) > float(lc),
        f"loss(hazy) {float(lh):.5f} > loss(clean) {float(lc):.5f}; "
        f"penalty {float(lh)-float(lc):.5f} vs {float(l0h)-float(l0c):.5f} with w_bg=0")
    chk("background_haze_measured", C.background_energy(hazy, g, miss) > 0.1,
        f"background_energy(hazy) = {C.background_energy(hazy, g, miss):.4f}, "
        f"clean = {C.background_energy(clean, g, miss):.4f}")

    # ---- epoch 0 == linear, with the NEW architecture and channels ----
    model, rs = build_model()
    prep = FR.prepare_volumes(test_files()[:1], CFG.p_lo, CFG.p_hi, D)[0]
    vol = prep["vol01"]
    ret = IR.masks.uniform_mask(D, 4)
    x0, xl, dl, _ = C.reconstruct_ir2(model, vol, ret, D, DEVICE)
    chk("epoch0_equals_linear", float(np.abs(x0 - xl).max()) < 1e-5,
        f"max|IR2(epoch0) - linear| = {float(np.abs(x0-xl).max()):.2e} (zero-init head)")
    chk("acquired_slices_hard_copied",
        float(np.abs(x0[:, :, [int(r) for r in ret]] - vol[:, :, [int(r) for r in ret]]).max()) == 0.0,
        "retained slices reproduced bit-exactly")

    # ---- full-depth batch fits ----
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    bs = int(CFG.batch_size)
    x6 = torch.rand(bs, 6, D, HP, WP, device=DEVICE)
    lin = torch.rand(bs, 1, D, HP, WP, device=DEVICE)
    mm = torch.ones(bs, 1, D, HP, WP, device=DEVICE)
    gt = torch.rand(bs, 1, D, HP, WP, device=DEVICE)
    br = (gt > 0.5).float()
    with torch.cuda.amp.autocast(enabled=bool(CFG.amp)):
        xp, dd = C.forward_padded(model, x6, lin, mm)
        loss, _ = C.ir2_loss(xp.float(), dd.float(), gt, mm, br,
                             float(CFG.lambda_structure), float(CFG.w_background))
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    peak = (torch.cuda.max_memory_allocated() / 1e9) if DEVICE == "cuda" else float("nan")
    chk("fulldepth_batch_fits", bool(torch.isfinite(gn)),
        f"grad-norm {float(gn):.4f}, batch {bs} x {D}x{HP}x{WP}, peak {peak:.2f} GB")
    model.zero_grad(set_to_none=True)

    # ---- stride reweighting is realised ----
    rng = np.random.RandomState(0)
    cnt = {}
    for _ in range(4000):
        _, meta = C.sample_mask_weighted(D, rng, list(CFG.strides), list(CFG.stride_weights))
        cnt[meta["R"]] = cnt.get(meta["R"], 0) + 1
    Rmax = int(list(CFG.strides)[-1])
    fmax = cnt.get(Rmax, 0) / 4000
    chk("sparsest_stride_weighted", abs(fmax - float(CFG.stride_weights[-1])) < 0.03,
        f"R={Rmax} (sparsest TRAINED stride) drawn {100*fmax:.1f}% of the time, target "
        f"{100*float(CFG.stride_weights[-1]):.0f}%")

    # ---- training range matches the declared in-distribution range ----
    ind = [int(r) for r in list(CFG.get("in_distribution_strides", CFG.strides))]
    trained = sorted(int(r) for r in CFG.strides)
    untrained = [int(r) for r in CFG.test_strides if int(r) not in trained]
    chk("training_range_matches_declared_in_distribution", sorted(ind) == trained,
        f"trained on R={trained}; declared in-distribution {sorted(ind)}; "
        f"scored-but-untrained (OOD) {untrained if untrained else 'none'}")

    del model; gc.collect(); torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(_p("preflight_tests.csv"), index=False)
    nf = int((~df.pass_ & df.blocking).sum())
    print(f"PREFLIGHT: {int(df.pass_.sum())}/{len(df)} pass; blocking_fail={nf > 0}")
    if nf:
        print("[IR2] BLOCKED."); sys.exit(6)


# =================================================================== TRAIN
def stage_train():
    model, _ = build_model()
    tf, vf = train_files(), val_files()
    print(f"[train] preparing {len(tf)} train / {len(vf)} val volumes ...")
    t0 = time.time()
    train_preps = FR.prepare_volumes(tf, CFG.p_lo, CFG.p_hi, D)
    val_preps = FR.prepare_volumes(vf, CFG.p_lo, CFG.p_hi, D)
    for i, p in enumerate(val_preps):
        p["subject"] = subject_of(vf[i])
    print(f"[train] ready in {time.time()-t0:.1f}s")
    matrix, fs = _grid(CFG.strides, CFG.val_matrix_families)
    json.dump(dict(family_seed=fs, subjects=[p["subject"] for p in val_preps]),
              open(_p("validation_matrix.json"), "w"), indent=2)
    cfg = OmegaConf.to_container(CFG, resolve=True)
    hist, per, metas, plan = T2.train_ir2(model, train_preps, val_preps, matrix, cfg, RD, DEVICE)
    pd.DataFrame(hist).to_csv(_p("train_history.csv"), index=False)
    pd.DataFrame(per).to_csv(_p("validation_metrics_per_checkpoint.csv"), index=False)
    if metas:
        IR.masks.realized_distribution(metas).to_csv(_p("training_mask_distribution.csv"), index=False)
    del model, train_preps, val_preps; gc.collect(); torch.cuda.empty_cache()


def stage_select():
    per = pd.read_csv(_p("validation_metrics_per_checkpoint.csv")).to_dict("records")
    df, sel = T2.select_checkpoint(per, SLACK)
    df.to_csv(_p("checkpoint_selection.csv"), index=False)
    json.dump(sel, open(_p("selected_checkpoint.json"), "w"), indent=2)
    import shutil
    shutil.copyfile(os.path.join(RD, sel["selected_path"]), _p("checkpoints/best_ir2.pt"))
    print("[select] " + json.dumps(sel, indent=2))


# =================================================================== TEST
def stage_test():
    grid, _ = _grid(CFG.test_strides, CFG.test_families)
    tf = test_files()
    print(f"[test] {len(tf)} subjects x {len(grid)} masks = {len(tf)*len(grid)} cells")
    model, ck = _load(_p("checkpoints/best_ir2.pt"))
    rows, region_rows = [], []
    t0 = time.time()
    for si, path in enumerate(tf):
        prep = FR.prepare_volumes([path], CFG.p_lo, CFG.p_hi, D)[0]
        gt = prep["vol01"].astype(np.float32); s = subject_of(path)
        for (R, fam, ret) in grid:
            miss = IR.masks.missing_of(ret, D)
            x, x_lin, delta, _ = C.reconstruct_ir2(model, gt, ret, D, DEVICE)
            recon = {EXP: x, "linear": x_lin}
            for bn in list(CFG.baselines):
                if bn != "linear":
                    recon[bn] = A.interpolate_nu(prep, ret, bn)[0]
            md = np.asarray(sorted(int(i) for i in miss), dtype=int)
            bgm = gt[:, :, md] <= 0.0
            for meth, rec in recon.items():
                m2 = AC.volume_metrics(rec, gt, miss, with_ssim=True,
                                       variants=(AUTH, "B_brain_bbox", "C_valid_window_centres"))
                m2.update(subject=s, method=meth, nominal_R=R, mask_family=fam,
                          n_scored=len(miss),
                          bg_haze=float(rec[:, :, md][bgm].mean()) if bgm.sum() else np.nan)
                rows.append(m2)
                for rn, rv in IR.evaluation.evaluate_regions(rec, gt, ret, D).items():
                    region_rows.append(dict(subject=s, method=meth, nominal_R=R,
                                            mask_family=fam, region=rn, **rv))
        eta = (time.time() - t0) / (si + 1) * (len(tf) - si - 1)
        print(f"[test] {si+1}/{len(tf)} {s}  ETA {eta/3600:.2f} h", flush=True)
        del prep; gc.collect()
    del model; gc.collect(); torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(_p("test_metrics_per_subject.csv"), index=False)
    pd.DataFrame(region_rows).to_csv(_p("test_region_decomposition.csv"), index=False)
    agg = df.groupby("method").agg(
        n=("psnr_masked", "size"), psnr_masked=("psnr_masked", "mean"),
        psnr_unmasked=("psnr_unmasked", "mean"), ssim=("ssim", "mean"),
        ssim_bbox=("ssim_B_brain_bbox", "mean"), mse_masked=("mse_masked", "mean"),
        mse_unmasked=("mse_unmasked", "mean"), mae=("mae", "mean"),
        grad_mae=("grad_mae", "mean"), laplacian_mae=("laplacian_mae", "mean"),
        bg_haze=("bg_haze", "mean")).reset_index()
    agg.to_csv(_p("test_metrics_summary.csv"), index=False)
    df.groupby(["method", "nominal_R"]).agg(
        n=("psnr_masked", "size"), psnr_masked=("psnr_masked", "mean"),
        ssim=("ssim", "mean"), ssim_bbox=("ssim_B_brain_bbox", "mean"),
        bg_haze=("bg_haze", "mean")).reset_index().to_csv(_p("test_by_stride.csv"), index=False)
    df.groupby(["method", "mask_family"]).agg(
        n=("psnr_masked", "size"), psnr_masked=("psnr_masked", "mean"),
        ssim=("ssim", "mean"), ssim_bbox=("ssim_B_brain_bbox", "mean"),
        bg_haze=("bg_haze", "mean")).reset_index().to_csv(_p("test_by_mask_family.csv"), index=False)

    from scipy import stats
    key = ["subject", "nominal_R", "mask_family"]
    prs = []
    for base in list(CFG.baselines):
        Aa = df[df.method == EXP].set_index(key); Bb = df[df.method == base].set_index(key)
        com = Aa.index.intersection(Bb.index)
        dp = (Aa.loc[com, "psnr_masked"] - Bb.loc[com, "psnr_masked"]).values
        ds = (Aa.loc[com, "ssim"] - Bb.loc[com, "ssim"]).values
        db = (Aa.loc[com, "ssim_B_brain_bbox"] - Bb.loc[com, "ssim_B_brain_bbox"]).values
        prs.append(dict(comparison=f"{EXP} - {base}", n_pairs=len(com),
                        mean_delta_psnr=float(np.mean(dp)), win_rate_psnr=float((dp > 0).mean()),
                        mean_delta_ssim=float(np.mean(ds)), win_rate_ssim=float((ds > 0).mean()),
                        mean_delta_ssim_bbox=float(np.mean(db)),
                        win_rate_ssim_bbox=float((db > 0).mean()),
                        wilcoxon_p_psnr=float(stats.wilcoxon(dp).pvalue) if len(dp) > 10 else np.nan))
        pd.DataFrame(dict(subject=[c[0] for c in com], nominal_R=[c[1] for c in com],
                          mask_family=[c[2] for c in com], delta_psnr=dp,
                          delta_ssim=ds)).to_csv(_p(f"paired_{EXP.lower()}_vs_{base}.csv"), index=False)
    pd.DataFrame(prs).to_csv(_p("paired_tests_vs_baselines.csv"), index=False)
    print(agg.to_string(index=False)); print(pd.DataFrame(prs).to_string(index=False))


def stage_qualitative():
    import ir2_qualitative as Q
    Q.qualitative_ir2(RD, CFG, D, DEVICE, PROJECT, IR1_RUN, TEST_SPLIT)


def stage_report():
    import ir2_reporting as REP
    REP.write_report(RD, CFG, PROJECT, E100_RUN)


def main():
    if "setup" in STAGES: stage_setup()
    if "preflight" in STAGES: stage_preflight()
    if "train" in STAGES: stage_train()
    if "select" in STAGES: stage_select()
    if "test" in STAGES: stage_test()
    if "qualitative" in STAGES: stage_qualitative()
    if "report" in STAGES: stage_report()
    print("[IR2] done.")


if __name__ == "__main__":
    main()
