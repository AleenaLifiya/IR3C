#!/usr/bin/env python3
"""
P3 (IR3C_paper_TODO.md): fine-tune the DIRECT-output ablation A3_direct on IXI-tiny and
OAIZIB, for the "3D U-Net, direct output" rows of Table 2.

Same mechanism as IR3C_matched_init/launch_matched_init.py: the unchanged drivers
run_ir3c_ixi.py / run_ir3c_oaizib.py are executed with runpy after in-memory patches, and
no existing file is modified. The reference is the MATCHED-INIT IR3C run of each dataset
(runs/IR3C_IXItiny_08Sept_matchedinit, runs/IR3C_OAIZIB_09Sept_fulltrain_matchedinit):
same split, masks, preprocessing, LR (2e-4, inherited, not re-probed), epochs, patience,
selection rule and metrics. The only intended differences are the model's composition and
its BraTS source checkpoint.

Patches
  1. protocol RUN_ID / RUN_DIR -> the new run directory.
  2. `load_ir3c_source_model` -> A3_direct seed 42, the checkpoint P3 scored on BraTS
     (p3_evaluate.selection: best trained val PSNR, epoch 9, step 11,259; same weights
     class as IR3C, so build_ir1 loads it with all keys matched).
  3. `ir2_components.forward_padded` (training) -> direct output x = raw, UNCLAMPED, as in
     the BraTS A3 training (p3_train_arm.install_unclamped_direct); delta = x - x_linear.
  4. `ir2_components.reconstruct_ir2` (validation, test) -> x = clip(raw, 0, 1), acquired
     slices hard-copied, i.e. composition.reconstruct_arm for A3_direct.

    python IR3C_MedIA_experiments/p3_a3_finetune.py --dataset ixi \
        --stages init,setup,verify_frozen,preflight,finetune,test,compare
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import runpy
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)

A3_RUN = os.path.join(PROJECT, "runs", "IR3C_MedIA_P3_ablations",
                      "IR3C_brats_ablation_v2_A_anchor")
A3_CKPT = "checkpoints/A3_direct/epoch009.pt"
A3_STEP = 11259
STAGE2 = os.path.join(PROJECT, "IR3C_experiments_V2", "stage2_finetune")

DATASETS = {
    "ixi": dict(
        pkg="ir3c_ixi", driver="run_ir3c_ixi.py",
        ref_id="IR3C_IXItiny_08Sept_matchedinit", new_id="IR3C_MedIA_P3_A3direct_IXI",
        split_prefix="ixi", ft_method="IR3C_IXI", stage2="IXI",
        inherit=["{id}_lr_probe_selection.json", "{id}_lr_probe.csv",
                 "provenance/{id}_dataset_audit.json",
                 "provenance/{id}_compatibility_table.csv",
                 "provenance/{id}_dataset_audit_per_subject.csv",
                 "provenance/{id}_dataset_audit_intensity.csv"],
        forbidden_stages={"audit", "lrprobe", "qualitative", "report"}),
    "oaizib": dict(
        pkg="ir3c_oaizib", driver="run_ir3c_oaizib.py",
        ref_id="IR3C_OAIZIB_09Sept_fulltrain_matchedinit", new_id="IR3C_MedIA_P3_A3direct_OAIZIB",
        split_prefix="oaizib", ft_method="IR3C_OAIZIB", stage2="OAIZIB",
        inherit=["{id}_preprocessing_selection.json", "{id}_preprocessing_probe.csv",
                 "{id}_lr_probe_selection.json", "{id}_lr_probe.csv"],
        forbidden_stages={"prepprobe", "lrprobe", "qualitative", "report"}),
}

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
ap.add_argument("--stages", required=True)
ap.add_argument("--run-id", default=None, help="override (smoke runs only)")
ap.add_argument("--limit-test-subjects", type=int, default=0)
ARGS = ap.parse_args()

DS = DATASETS[ARGS.dataset]
REF_ID = DS["ref_id"]
NEW_ID = ARGS.run_id or DS["new_id"]
RD = os.path.join(PROJECT, "runs", NEW_ID)
REF_RD = os.path.join(PROJECT, "runs", REF_ID)
REF_CONFIG = os.path.join(PROJECT, "configs", f"{REF_ID}_experiment_config.yaml")
CONFIG = os.path.join(RD, "provenance", f"{NEW_ID}_experiment_config.yaml")
STAGES = [s.strip() for s in ARGS.stages.split(",") if s.strip()]
bad = set(STAGES) & DS["forbidden_stages"]
if bad:
    raise SystemExit(f"stages {sorted(bad)} are not run by the A3 fine-tune")


def _log(msg):
    print(f"[p3-a3:{ARGS.dataset}] {msg}", flush=True)


def _p(*a):
    return os.path.join(RD, *a)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---- patch 1: run id / dir, before any package module computes paths ----------------
if ARGS.dataset == "oaizib":
    os.environ["IR3C_OAIZIB_RUN_ID"] = NEW_ID
PO = importlib.import_module(f"{DS['pkg']}.protocol_{ARGS.dataset}")
PO.RUN_ID = NEW_ID
PO.RUN_DIR = RD
assert os.path.abspath(RD) != os.path.abspath(REF_RD)

import numpy as np                                             # noqa: E402
import torch                                                   # noqa: E402
import torch.nn.functional as F                                # noqa: E402
import ir2_components as C2                                    # noqa: E402
import image_residual as IR                                    # noqa: E402


# ---- patch 2: the A3_direct source checkpoint ----------------------------------------
def load_a3_source_model(device="cuda", step_cap=None):
    path = os.path.join(A3_RUN, A3_CKPT)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert int(ck["step"]) == A3_STEP and ck["arm"] == "A3_direct", (ck["step"], ck["arm"])
    model = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    sel = dict(selected_step=int(ck["step"]), selected_epoch=int(ck["epoch"]),
               selected_path=A3_CKPT, selected_macro_psnr=float(ck["macro_psnr"]),
               selected_macro_ssim=float(ck["macro_ssim"]), selected_abs_path=path,
               selected_sha256=_sha(path), source_run=os.path.relpath(A3_RUN, PROJECT),
               criterion="P3 A3_direct: max BraTS val PSNR over trained epochs <= 10 (the "
                         "SSIM guardrail rejects every trained checkpoint)",
               n_candidates=11, n_eligible=10,
               source_budget="P3 A3_direct seed 42, matched budget (epoch <= 10); "
                             "best trained BraTS val PSNR (guardrail rejects all trained)")
    return model, sel, ck


PO.load_ir3c_source_model = load_a3_source_model


# ---- patches 3 + 4: direct composition ------------------------------------------------
def forward_padded_direct(model, x6, x_linear, missing, clip=True):
    pads = []
    for n in (x6.shape[-1], x6.shape[-2], x6.shape[-3]):
        pads += [0, (-n) % C2.MULT]
    padded = F.pad(x6, pads, mode="replicate") if any(pads) else x6
    raw = model.raw(padded)
    x = raw[..., :x6.shape[-3], :x6.shape[-2], :x6.shape[-1]].contiguous()
    return x, x - x_linear                      # unclamped in training (clip ignored)


@torch.inference_mode()
def reconstruct_direct(model, vol_hw_d, ret, D, device):
    model.eval()
    x6, x_lin, missing_hw_d = C2.build_channels_ir2(vol_hw_d, ret, D)
    x6_t = torch.from_numpy(x6)[None].to(device)
    pads = []
    for n in (x6_t.shape[-1], x6_t.shape[-2], x6_t.shape[-3]):
        pads += [0, (-n) % C2.MULT]
    padded = F.pad(x6_t, pads, mode="replicate") if any(pads) else x6_t
    raw = model.raw(padded)[..., :D, :vol_hw_d.shape[0], :vol_hw_d.shape[1]]
    raw_hw_d = np.moveaxis(raw[0, 0].float().cpu().numpy(), 0, 2).astype(np.float32)
    del raw, x6_t, padded
    if device == "cuda":
        torch.cuda.empty_cache()
    known = np.zeros(D, bool)
    for r in ret:
        known[int(r)] = True
    x = np.clip(raw_hw_d, 0.0, 1.0).astype(np.float32)
    x[:, :, known] = vol_hw_d[:, :, known]          # exact hard copy, as for every arm
    delta = ((x - x_lin) * missing_hw_d).astype(np.float32)
    return x, x_lin.astype(np.float32), delta, dict(inference="a3_direct_full_volume")


C2.forward_padded = forward_padded_direct
C2.reconstruct_ir2 = reconstruct_direct


# =================================================================================== #
def stage_init():
    from omegaconf import OmegaConf
    if os.path.exists(RD) and os.listdir(RD):
        raise SystemExit(f"{RD} already exists and is not empty; refusing to overwrite")
    os.makedirs(_p("provenance"), exist_ok=True)
    rows = []
    for t in DS["inherit"]:
        src, dst = os.path.join(REF_RD, t.format(id=REF_ID)), _p(t.format(id=NEW_ID))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        rows.append(dict(file=os.path.relpath(dst, RD), copied_from=os.path.relpath(src, PROJECT),
                         sha256=_sha(src)))
    cfg = OmegaConf.load(REF_CONFIG)
    cfg.experiment_id = NEW_ID
    cfg.display_name = f"{NEW_ID} --- A3_direct (no anchor) fine-tuned like {REF_ID}"
    cfg.short_name = f"A3-direct-{ARGS.dataset.upper()}"
    cfg.figure_label = "3D U-Net, direct output (fine-tuned)"
    cfg.p3_a3 = dict(reference_run=f"runs/{REF_ID}", source_checkpoint=os.path.relpath(
        os.path.join(A3_RUN, A3_CKPT), PROJECT), source_step=A3_STEP,
        composition="direct: x = raw (unclamped in training; clip [0,1] + hard copy at "
                    "inference)", launcher="IR3C_MedIA_experiments/p3_a3_finetune.py")
    with open(CONFIG, "w") as f:
        f.write(f"# AUTO-GENERATED by p3_a3_finetune.py from {os.path.relpath(REF_CONFIG, PROJECT)}"
                "\n# changed: experiment_id, display_name, short_name, figure_label, p3_a3\n")
        f.write(OmegaConf.to_yaml(cfg))
    json.dump(rows, open(_p("provenance", "INHERITED_ARTEFACTS.json"), "w"), indent=2)
    _log(f"initialised {RD}: {len(rows)} inherited artefacts, config {CONFIG}")


def _run_driver(stages):
    argv = [os.path.join(PROJECT, DS["driver"]), "--config", CONFIG, "--run-dir", RD,
            "--stages", ",".join(stages)]
    if ARGS.limit_test_subjects:
        argv += ["--limit-test-subjects", str(ARGS.limit_test_subjects)]
    _log("driver: " + " ".join(os.path.relpath(a, PROJECT) if a.startswith(PROJECT) else a
                               for a in argv))
    old, sys.argv = sys.argv, argv
    try:
        runpy.run_path(argv[0], run_name="__main__")
    finally:
        sys.argv = old


def stage_verify_frozen():
    pre, out = DS["split_prefix"], {}
    a = json.load(open(os.path.join(REF_RD, f"{pre}_splits_{REF_ID}.json")))
    b = json.load(open(_p(f"{pre}_splits_{NEW_ID}.json")))
    for k in ("train", "val", "test"):
        out[f"split_{k}_identical"] = a[k] == b[k]
    for split in ("val", "test"):
        za = np.load(os.path.join(REF_RD, f"{pre}_{split}_masks_{REF_ID}.npz"))
        zb = np.load(_p(f"{pre}_{split}_masks_{NEW_ID}.npz"))
        out[f"masks_{split}_identical"] = bool(sorted(za.files) == sorted(zb.files) and all(
            np.array_equal(za[k], zb[k]) for k in za.files))
    out["all_identical"] = all(out.values())
    json.dump(out, open(_p("provenance", "frozen_artefacts_vs_reference.json"), "w"), indent=2)
    _log(f"frozen artefacts vs reference: {out}")
    if not out["all_identical"]:
        raise SystemExit("split/masks differ from the reference run; not proceeding")


# Checks of the original suite that test the ANCHORED composition or the IR3C source file,
# and therefore fail by construction for a direct-output model loaded from A3_direct.
# Observed on the first IXI preflight (2026-11-18): 13 compares the loaded file with IR3C's
# ir2_epoch023.pt, 14 checks the checkpoint's cfg is IR3C's; every composition, leakage
# and overfit check passes with the direct patches.
EXPECTED_FAIL = {"13_source_checkpoint_loads_unmodified", "14_is_IR3C_not_earlier_IR3"}


def stage_preflight():
    import pandas as pd
    sanity = importlib.import_module(f"{DS['pkg']}.sanity")
    assert os.path.abspath(sanity.OUT).startswith(os.path.abspath(RD)), sanity.OUT
    try:
        sanity.main()
    except SystemExit as e:                     # the suite exits non-zero on any failure
        _log(f"original sanity suite exited with {e.code}")
    df = pd.read_csv(_p("provenance", f"preflight_tests_{NEW_ID}.csv"))
    failed = sorted(df.loc[~df.passed.astype(bool), "check"])
    # A3-specific replacements: the source is the A3 file, unmodified, and the direct
    # composition hard-copies acquired slices and stays in [0, 1]
    m, sel, _ = PO.load_ir3c_source_model("cpu")
    vol = np.random.RandomState(0).rand(48, 40, 33).astype(np.float32)
    ret = list(range(0, 33, 4))
    x = C2.reconstruct_ir2(m, vol, ret, 33, "cpu")[0]
    res = dict(original_suite_failed=failed, expected_failures=sorted(EXPECTED_FAIL),
               a3_source_sha256=sel["selected_sha256"], a3_source_step=sel["selected_step"],
               a3_hardcopy_exact=bool(np.array_equal(x[:, :, ret], vol[:, :, ret])),
               a3_output_in_unit_range=bool(x.min() >= 0 and x.max() <= 1))
    json.dump(res, open(_p("provenance", f"preflight_p3a3_{NEW_ID}.json"), "w"), indent=2)
    _log(f"preflight: {json.dumps(res)}")
    if set(failed) != EXPECTED_FAIL or not (res["a3_hardcopy_exact"]
                                            and res["a3_output_in_unit_range"]):
        raise SystemExit("[preflight] unexpected result; not proceeding")


def stage_compare():
    import pandas as pd
    from scipy.stats import wilcoxon
    meth = DS["ft_method"]
    key = ["subject", "R", "mask_family", "region"]

    def load(rd, rid):
        t = pd.read_csv(os.path.join(rd, "metrics", f"results_{meth}.csv"))
        return t.rename(columns={"nominal_R": "R"}).assign(method=rid)
    new = load(RD, "A3_direct_ft")
    ref = load(REF_RD, "IR3C_matchedinit")
    comb = pd.read_csv(os.path.join(STAGE2, DS["stage2"], "metrics", "results_combined_v2.csv"))
    cols = comb.columns.intersection(new.columns)
    allm = pd.concat([comb, ref[cols], new[cols]], ignore_index=True)
    allm["R"] = allm["R"].astype(int)
    sub = allm[allm.R.isin([2, 4, 8]) & (allm.region == "missing")]
    summ = sub.groupby("method")[["psnr_masked", "ssim"]].agg(["mean", "std", "count"])
    summ.columns = ["_".join(c) for c in summ.columns]
    a = sub[sub.method == "A3_direct_ft"].set_index(key)
    rows = []
    for other in sorted(set(sub.method) - {"A3_direct_ft"}):
        j = a.join(sub[sub.method == other].set_index(key), how="inner", rsuffix="_b")
        d = (j.psnr_masked - j.psnr_masked_b).dropna()
        if len(d):
            rows.append(dict(comparison=f"A3_direct_ft - {other}", n_pairs=len(d),
                             mean_delta=d.mean(), win_rate=(d > 0).mean(),
                             wilcoxon_p=wilcoxon(d).pvalue if np.any(d != 0) else np.nan))
    os.makedirs(_p("tables"), exist_ok=True)
    summ.to_csv(_p("tables", f"{NEW_ID}_vs_all_R2-8_summary.csv"))
    pd.DataFrame(rows).to_csv(_p("tables", f"{NEW_ID}_vs_all_R2-8_paired.csv"), index=False)
    _log("R2-8 missing-slice PSNR:\n" + summ.round(3).to_string() + "\n" +
         pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


OWN = dict(init=stage_init, verify_frozen=stage_verify_frozen, preflight=stage_preflight,
           compare=stage_compare)

if __name__ == "__main__":
    _log(f"run dir {RD} | reference {REF_RD} | stages {STAGES}")
    batch = []
    for s in STAGES + [None]:
        if s is None or s in OWN:
            if batch:
                _run_driver(batch)
                batch = []
            if s is not None:
                OWN[s]()
        else:
            batch.append(s)
    _log("done")
