#!/usr/bin/env python3
"""
launch_matched_init.py --- IR3C fine-tuned from the MATCHED-BUDGET BraTS checkpoint
===================================================================================

Why
---
IR3C's OAIZIB and IXI-tiny fine-tunes (runs/IR3C_OAIZIB_09Sept_fulltrain,
runs/IR3C_IXItiny_08Sept) start from IR3_full = ir2_epoch023.pt (step 28,773). Every
deep-learning baseline in IR3C_experiments_V2/stage2 starts from its own BraTS checkpoint
trained under the 12,510-step cap. This re-runs both IR3C fine-tunes from IR3_matched =
ir2_epoch010.pt (step 12,510, runs/brats_ir3c_20260902/selected_IR3_matched.json), so the
BraTS pre-training budget is equal too. The ONLY intended difference from the reference
run is the initial checkpoint; split, masks, preprocessing, LR (2e-4, the reference run's
selected value), epochs, patience, selection rule and metrics are identical.

How (no existing file is modified)
---------------------------------
The unchanged drivers run_ir3c_ixi.py / run_ir3c_oaizib.py are executed with runpy after
two in-memory patches:
  1. the protocol module's RUN_ID / RUN_DIR point at a NEW run directory;
  2. `load_ir3c_source_model` defaults to step_cap=12510 (the function already supports
     this argument -- it is how run_ir3c.py builds IR3_matched) and asserts the resolved
     checkpoint is ir2_epoch010.pt @ step 12510.
Stages this launcher owns: init (new run dir + inherited validation-only artefacts),
preflight (original sanity suite + matched-checkpoint replacement for its check 13),
verify_frozen (split + masks identical to the reference run), compare.

    python IR3C_matched_init/launch_matched_init.py --dataset ixi \
        --stages init,setup,verify_frozen,preflight,finetune,test,report,compare
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import runpy
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)

MATCHED_CAP = 12510
MATCHED_CKPT = "checkpoints/ir2_epoch010.pt"
IR3C_RUN = os.path.join(PROJECT, "runs", "brats_ir3c_20260902")
STAGE2 = os.path.join(PROJECT, "IR3C_experiments_V2", "stage2_finetune")

DATASETS = {
    "ixi": dict(
        pkg="ir3c_ixi", driver="run_ir3c_ixi.py",
        ref_id="IR3C_IXItiny_08Sept", new_id="IR3C_IXItiny_08Sept_matchedinit",
        ref_config="configs/IR3C_IXItiny_08Sept_experiment_config.yaml",
        split_prefix="ixi", ft_method="IR3C_IXI", stage2="IXI",
        # validation-only artefacts of the reference run, reused verbatim (see README)
        inherit={"{ref}_lr_probe_selection.json": "{new}_lr_probe_selection.json",
                 "{ref}_lr_probe.csv": "{new}_lr_probe.csv",
                 # the IXI audit module hard-codes the OLD run dir, so it is never run
                 # here; its read-only description of the dataset is copied instead
                 "provenance/{ref}_dataset_audit.json": "provenance/{new}_dataset_audit.json",
                 "provenance/{ref}_compatibility_table.csv":
                     "provenance/{new}_compatibility_table.csv",
                 "provenance/{ref}_dataset_audit_per_subject.csv":
                     "provenance/{new}_dataset_audit_per_subject.csv",
                 "provenance/{ref}_dataset_audit_intensity.csv":
                     "provenance/{new}_dataset_audit_intensity.csv"},
        forbidden_stages={"audit", "lrprobe", "qualitative"}),
    "oaizib": dict(
        pkg="ir3c_oaizib", driver="run_ir3c_oaizib.py",
        ref_id="IR3C_OAIZIB_09Sept_fulltrain",
        new_id="IR3C_OAIZIB_09Sept_fulltrain_matchedinit",
        ref_config="configs/IR3C_OAIZIB_09Sept_fulltrain_experiment_config.yaml",
        split_prefix="oaizib", ft_method="IR3C_OAIZIB", stage2="OAIZIB",
        inherit={"{ref}_preprocessing_selection.json": "{new}_preprocessing_selection.json",
                 "{ref}_preprocessing_probe.csv": "{new}_preprocessing_probe.csv",
                 "{ref}_lr_probe_selection.json": "{new}_lr_probe_selection.json",
                 "{ref}_lr_probe.csv": "{new}_lr_probe.csv"},
        forbidden_stages={"prepprobe", "lrprobe", "qualitative"}),
}

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
ap.add_argument("--stages", required=True)
ap.add_argument("--run-id", default=None, help="override (smoke runs only)")
ap.add_argument("--run-root", default=os.path.join(PROJECT, "runs"))
ap.add_argument("--config", default=None, help="override (smoke runs only)")
ap.add_argument("--limit-test-subjects", type=int, default=0)
ap.add_argument("--device", default=None)
ARGS = ap.parse_args()

DS = DATASETS[ARGS.dataset]
REF_ID = DS["ref_id"]
NEW_ID = ARGS.run_id or DS["new_id"]
RD = os.path.join(ARGS.run_root, NEW_ID)
REF_RD = os.path.join(PROJECT, "runs", REF_ID)
CONFIG = ARGS.config or os.path.join(PROJECT, "configs", f"{NEW_ID}_experiment_config.yaml")
STAGES = [s.strip() for s in ARGS.stages.split(",") if s.strip()]
bad = set(STAGES) & DS["forbidden_stages"]
if bad:
    raise SystemExit(f"stages {sorted(bad)} are not run by the matched-init experiment "
                     "(see README.md)")
if os.path.abspath(RD) == os.path.abspath(REF_RD):
    raise SystemExit("refusing to run inside the reference run directory")

# ---- patch 1: redirect the run id/dir BEFORE any package module computes paths -------
if ARGS.dataset == "oaizib":
    os.environ["IR3C_OAIZIB_RUN_ID"] = NEW_ID
import importlib  # noqa: E402
PO = importlib.import_module(f"{DS['pkg']}.protocol_{ARGS.dataset}")
PO.RUN_ID = NEW_ID
PO.RUN_DIR = RD
assert PO.RUN_ID != REF_ID


# ---- patch 2: the matched-budget source checkpoint --------------------------------
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_EXPECTED = json.load(open(os.path.join(IR3C_RUN, "selected_IR3_matched.json")))
assert _EXPECTED["selected_path"] == MATCHED_CKPT and int(_EXPECTED["selected_step"]) == MATCHED_CAP
_orig_loader = PO.load_ir3c_source_model


def load_matched_source_model(device="cuda", step_cap=None):
    model, sel, ck = _orig_loader(device, step_cap=MATCHED_CAP if step_cap is None else step_cap)
    if sel["selected_path"] != MATCHED_CKPT or int(sel["selected_step"]) != MATCHED_CAP:
        raise RuntimeError(f"matched-init loader resolved {sel['selected_path']} step "
                           f"{sel['selected_step']}; expected {MATCHED_CKPT} step {MATCHED_CAP}")
    sel["source_budget"] = "IR3_matched (BraTS step cap 12,510)"
    return model, sel, ck


PO.load_ir3c_source_model = load_matched_source_model


def _p(*a):
    return os.path.join(RD, *a)


def _log(msg):
    print(f"[matched-init:{ARGS.dataset}] {msg}", flush=True)


# =================================================================================== #
def stage_init():
    if os.path.exists(RD) and os.listdir(RD):
        raise SystemExit(f"{RD} already exists and is not empty; refusing to overwrite")
    os.makedirs(_p("provenance"), exist_ok=True)
    if not os.path.exists(CONFIG):
        raise SystemExit(f"missing config {CONFIG}; run make_configs.py first")
    rows = []
    for src_t, dst_t in DS["inherit"].items():
        src = os.path.join(REF_RD, src_t.format(ref=REF_ID))
        dst = _p(dst_t.format(new=NEW_ID))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        rows.append(f"| `{os.path.relpath(dst, RD)}` | `runs/{REF_ID}/{os.path.relpath(src, REF_RD)}` "
                    f"| `{_sha(src)[:16]}` |")
    with open(_p("provenance", "INHERITED_ARTEFACTS.md"), "w") as f:
        f.write(f"# Artefacts copied verbatim from `runs/{REF_ID}`\n\n"
                "Validation-only (or dataset-description) artefacts. They are reused so that "
                "the matched-init run gets exactly the preprocessing and learning rate of the "
                "reference run and no extra tuning opportunity; the only intended difference "
                "is the BraTS source checkpoint.\n\n| file here | copied from | sha256 |\n"
                "| --- | --- | --- |\n" + "\n".join(rows) + "\n")
    _log(f"initialised {RD} with {len(rows)} inherited artefacts")


def _run_driver(stages):
    argv = [os.path.join(PROJECT, DS["driver"]), "--config", CONFIG, "--run-dir", RD,
            "--stages", ",".join(stages)]
    if ARGS.device:
        argv += ["--device", ARGS.device]
    if ARGS.limit_test_subjects:
        argv += ["--limit-test-subjects", str(ARGS.limit_test_subjects)]
    _log("driver: " + " ".join(os.path.relpath(a, PROJECT) if a.startswith(PROJECT) else a
                               for a in argv))
    old = sys.argv
    sys.argv = argv
    try:
        runpy.run_path(argv[0], run_name="__main__")
    finally:
        sys.argv = old
    if "setup" in stages:
        _fix_source_note()


def _fix_source_note():
    """The driver's provenance note says 'IR3_full'; this run's file is ours to correct."""
    p = _p("provenance", f"{NEW_ID}_source_checkpoint.json")
    src = json.load(open(p))
    assert src["source_checkpoint_path"].endswith("ir2_epoch010.pt"), src
    src["note"] = ("MATCHED-INIT run: the source checkpoint is IR3C's IR3_matched "
                   "(runs/brats_ir3c_20260902/selected_IR3_matched.json) -- the shared "
                   "selection rule restricted to BraTS steps <= 12,510, i.e. the same BraTS "
                   "training cap every stage-2 baseline had. Selected on BraTS validation "
                   "data only.")
    src["source_budget"] = "IR3_matched"
    src["reference_full_init_run"] = f"runs/{REF_ID}"
    json.dump(src, open(p, "w"), indent=2, default=str)


def stage_verify_frozen():
    """The split and the val/test masks must equal the reference run's bit for bit."""
    import numpy as np
    pre = DS["split_prefix"]
    out = {}
    a = json.load(open(os.path.join(REF_RD, f"{pre}_splits_{REF_ID}.json")))
    b = json.load(open(_p(f"{pre}_splits_{NEW_ID}.json")))
    for k in ("train", "val", "test"):
        out[f"split_{k}_identical"] = a[k] == b[k]
        out[f"split_{k}_n"] = len(b[k]["files"] if isinstance(b[k], dict) else b[k])
    for split in ("val", "test"):
        za = np.load(os.path.join(REF_RD, f"{pre}_{split}_masks_{REF_ID}.npz"))
        zb = np.load(_p(f"{pre}_{split}_masks_{NEW_ID}.npz"))
        same = sorted(za.files) == sorted(zb.files) and all(
            np.array_equal(za[k], zb[k]) for k in za.files)
        out[f"masks_{split}_identical"] = bool(same)
        out[f"masks_{split}_n"] = len(zb.files)
    ok = all(v for k, v in out.items() if k.endswith("identical"))
    out["all_identical"] = ok
    json.dump(out, open(_p("provenance", "frozen_artefacts_vs_reference.json"), "w"), indent=2)
    _log(f"frozen artefacts vs reference: {json.dumps(out)}")
    if not ok:
        raise SystemExit("split/masks differ from the reference run; not proceeding")


def stage_preflight():
    """Run the ORIGINAL sanity suite unchanged. Its check 13 hard-codes ir2_epoch023.pt
    (the full-budget file) as the expected source, so it fails BY DESIGN here; it is
    replaced by 13M, the same test against ir2_epoch010.pt. Any other failure stops."""
    import pandas as pd
    sanity = importlib.import_module(f"{DS['pkg']}.sanity")
    assert os.path.abspath(sanity.OUT).startswith(os.path.abspath(RD)), sanity.OUT
    sanity.main()
    df = pd.read_csv(_p("provenance", f"preflight_tests_{NEW_ID}.csv"))
    failed = sorted(df.loc[~df.passed.astype(bool), "check"])
    expected = ["13_source_checkpoint_loads_unmodified"]
    ckpt = os.path.join(PO.IR3_RUN, MATCHED_CKPT)
    before = _sha(ckpt)
    model, sel, _ = PO.load_ir3c_source_model("cpu")
    after = _sha(sel["selected_abs_path"])
    ok13m = (before == after and sel["selected_path"] == MATCHED_CKPT
             and int(sel["selected_step"]) == MATCHED_CAP
             and abs(float(sel["selected_macro_psnr"]) -
                     float(_EXPECTED["selected_macro_psnr"])) < 1e-9)
    res = dict(original_suite_failed=failed, expected_failures=expected,
               check_13M_matched_source_loads_unmodified=bool(ok13m),
               matched_checkpoint=MATCHED_CKPT, matched_sha256=after,
               matched_step=int(sel["selected_step"]),
               matched_val_macro_psnr=float(sel["selected_macro_psnr"]),
               note="check 13 compares the loaded file against ir2_epoch023.pt, which is "
                    "by construction NOT the source of this run; 13M is its replacement.")
    json.dump(res, open(_p("provenance", f"preflight_matchedinit_{NEW_ID}.json"), "w"),
              indent=2)
    _log(f"preflight: {json.dumps(res)}")
    if failed != expected or not ok13m:
        raise SystemExit("[preflight] unexpected failures; not proceeding")


def stage_compare():
    """Paired, cell-for-cell: matched-init vs full-init IR3C vs every stage-2 baseline."""
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon
    meth = DS["ft_method"]
    key = ["subject", "R", "mask_family", "region"]
    new = pd.read_csv(_p("metrics", f"results_{meth}.csv")).rename(columns={"nominal_R": "R"})
    if "region" not in new.columns:
        raise SystemExit("unexpected results format")
    comb = pd.read_csv(os.path.join(STAGE2, DS["stage2"], "metrics", "results_combined_v2.csv"))
    rows, tabs = [], []
    new["method"] = f"{meth}_matchedinit"
    allm = pd.concat([comb, new[comb.columns.intersection(new.columns)]], ignore_index=True)
    allm["R"] = allm["R"].astype(int)
    ind = allm[allm.R.isin([2, 4, 8])]
    for region in ("missing", "whole"):
        sub = ind[ind.region == region]
        g = (sub.groupby("method")[["psnr_masked", "ssim"]]
             .agg(["mean", "std", "count"]).round(4))
        g.columns = ["_".join(c) for c in g.columns]
        g.insert(0, "region", region)
        tabs.append(g.reset_index())
        a = sub[sub.method == f"{meth}_matchedinit"].set_index(key)
        for other in sorted(sub.method.unique()):
            if other == f"{meth}_matchedinit":
                continue
            b = sub[sub.method == other].set_index(key)
            j = a.join(b, how="inner", lsuffix="_a", rsuffix="_b")
            if len(j) == 0:
                continue
            for m in ("psnr_masked", "ssim"):
                d = (j[f"{m}_a"] - j[f"{m}_b"]).dropna()
                p = wilcoxon(d).pvalue if len(d) > 5 and np.any(d != 0) else np.nan
                rows.append(dict(region=region, comparison=f"matchedinit - {other}", metric=m,
                                 n_pairs=len(d), mean_delta=d.mean(), sd_delta=d.std(),
                                 median_delta=d.median(), win_rate=(d > 0).mean(),
                                 wilcoxon_p=p))
    os.makedirs(_p("tables"), exist_ok=True)
    pd.concat(tabs).to_csv(_p("tables", f"{NEW_ID}_vs_stage2_R2-8_summary.csv"), index=False)
    pt = pd.DataFrame(rows)
    pt.to_csv(_p("tables", f"{NEW_ID}_vs_stage2_R2-8_paired.csv"), index=False)
    _log("in-distribution R in {2,4,8}, missing slices, paired PSNR deltas:\n" +
         pt[(pt.region == "missing") & (pt.metric == "psnr_masked")]
         .to_string(index=False, float_format=lambda x: f"{x:.4g}"))


OWN = dict(init=stage_init, verify_frozen=stage_verify_frozen, preflight=stage_preflight,
           compare=stage_compare)

if __name__ == "__main__":
    _log(f"run dir {RD} | reference {REF_RD} | config {CONFIG} | stages {STAGES} | "
         f"{dt.datetime.now().isoformat(timespec='seconds')}")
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
