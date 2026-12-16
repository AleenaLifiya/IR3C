#!/usr/bin/env python
"""P19 (inference only): re-select the BraTS-GLI ablation checkpoints on the full validation
list (BSPC handwritten review P22-09, author decision 2026-12-01: "they should be picked from
the entire validation set").

Same validation set as P18: the 131 scans of brats2023_val60.txt minus the 9 patients that
also have a test scan (122 scans; runs/IR3C_BSPC_P18_fullval_reselect/validation_set.json).

Studies and their rules (unchanged, only the validation volumes differ):
  abl1  anchor ablation (runs/IR3C_brats_ablation1, variants nearest/linear/cubic/bicubic),
        epochs 1-25: comparisons.protocol.select_checkpoint (guardrail linear SSIM - 0.01)
  p3    formulation + loss arms (runs/IR3C_MedIA_P3_ablations), epochs <= 10: the P3 rule
        (SSIM >= control SSIM - 0.01, step 0 a candidate; direct arms: best trained;
        A3_direct seed 42: the documented linear-SSIM guardrail, as p3_evaluate @linguard).
        A0_ir3c seed 42 is the abl1 linear run restricted to epochs <= 10. C1_uniform_only is
        reported at its last checkpoint (no selection) and is not re-validated.
  lofo  leave-one-family-out (runs/IR3C_MedIA_P4_lofo), epochs <= 10: the P3 rule on the
        retained cells, control SSIM on the same cells
The control is the abl1 linear checkpoint the package names (control_epoch025.pt), re-scored.

Validation per checkpoint reproduces each study's own validate() metrics (psnr_masked and
ssim of ir1_audit_common.volume_metrics on missing slices, macro over volumes x cells) with the
linear reference cached once per (volume, cell). Step 0 of an anchored zero-initialised arm is
the linear interpolant exactly (asserted by the P3 gate), so its rows are the linear rows.
Gate: the currently selected checkpoint of every arm (and the control) re-validated on the
original six volumes must reproduce the stored macro PSNR (< 1e-3 dB).

Workers run one arm per process (the P3 zeroing patches are process-global):
    python p19_fullval_ablations.py --plan            # gate + every arm, sequentially
    python p19_fullval_ablations.py --worker abl1:linear
Output: runs/IR3C_BSPC_P19_fullval_ablations/{val/<study>/<arm>/<epoch>.csv, gate.json,
        selected_<study>_<arm>.json, selection_summary.csv, STATUS.txt}
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

PROJECT = "/path/to/IR3C"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(PROJECT, "runs", "IR3C_BSPC_P19_fullval_ablations")
VALSET = os.path.join(PROJECT, "runs", "IR3C_BSPC_P18_fullval_reselect", "validation_set.json")
ABL1 = os.path.join(PROJECT, "runs", "IR3C_brats_ablation1")
P3RUN = os.path.join(PROJECT, "runs", "IR3C_MedIA_P3_ablations")
P4RUN = os.path.join(PROJECT, "runs", "IR3C_MedIA_P4_lofo")
PY = sys.executable
TOL = 1e-3
MAX_EPOCH = 10

ABL1_VARIANTS = ["linear", "nearest", "cubic", "bicubic"]
P3_ARMS = ["A0_ir3c_s43", "A0_ir3c_s44", "A1_unbounded", "A2_nonzero_init", "A3_direct",
           "A3_direct_s43", "A3_direct_s44", "B1_no_background", "B2_no_structure",
           "B3_no_gradient", "C2_no_positional", "C2_no_positional_s43",
           "C2_no_positional_s44", "C3_single_R", "C4_binary_mask"]
LOFO = ["U1", "U2", "U3", "U4", "U5", "U6"]
ARCH = ["simplified_seed42", "depthwise_seed42", "nnunet_seed42"]
SUITE = os.path.join(PROJECT, "IR3C_Brats_Architecture_XAI_MI_V2")
FAMILIES = ["U0", "U1", "U2", "U3", "U4", "U5", "U6"]


def jobs():
    return ([f"abl1:{v}" for v in ABL1_VARIANTS] + [f"p3:{a}" for a in P3_ARMS]
            + [f"lofo:{f}" for f in LOFO] + [f"arch:{v}" for v in ARCH])


# =========================================================================== worker
def worker(job, gate_only=False):
    study, name = job.split(":")
    if study == "lofo":
        os.environ["IR3C_HPC_OUT"] = P4RUN
    elif study == "p3":
        os.environ["IR3C_HPC_OUT"] = P3RUN
    sys.path.insert(0, HERE)
    import numpy as np
    import pandas as pd
    import torch
    sys.path.insert(0, PROJECT)
    sys.path.insert(0, os.path.join(PROJECT, "X-Diffusion", "scripts"))
    DEV = "cuda"

    if study == "abl1":
        import ir1_audit_common as AC
        import image_residual as IR
        from comparisons import protocol as PR
        D = PR.DEPTH
        from ir3c_ablation1 import components_ablation1 as CA
        ckdir = os.path.join(ABL1, "checkpoints", name)
        sel_csv = os.path.join(ABL1, "logs", f"checkpoint_selection_{name}.csv")
        strides = [2, 4, 8]

        def build(ck):
            m = IR.model.build_ir1(ck["residual_scale"], arch=ck["arch"]).to(DEV)
            m.load_state_dict(ck["state_dict"])
            return m.eval()

        def recon(model, gt, ret):
            return CA.reconstruct_x0(model, gt, ret, D, DEV, name)[0]
        zero_step0 = name == "linear"
    else:
        import p3_train_arm as W
        from p3_train_arm import CM, P, PR
        import ir1_audit_common as AC
        import image_residual as IR
        D = PR.DEPTH
        arm = name
        if study == "lofo":
            import p4_lofo as L
            arm = L.register(name)
        base, seed = W.register(arm)
        key, spec, ab = W.arm_spec(arm)
        if base == W.BINARY_ARM:
            W.install_zeroing((3, 4, 5))
        elif spec.get("zero_positional"):
            W.install_zeroing((2, 3, 4, 5))
        root = os.path.join(P.OUT_ROOT, ab["experiment_id"])
        ckdir = os.path.join(root, "checkpoints", arm)
        sel_csv = os.path.join(root, "logs", f"checkpoint_selection_{arm}.csv")
        cfg = W.TA.cfg_for(arm)
        strides = list(cfg["strides"])

        def build(ck):
            m = CM.build_arm_model(arm, ck["residual_scale"], ck.get("arch"), DEV)
            m.load_state_dict(ck["state_dict"])
            return m.eval()

        def recon(model, gt, ret):
            return CM.reconstruct_arm(arm, model, gt, ret, D, DEV)[0]
        comp = CM.composition_of(arm)
        zero_step0 = bool(comp["anchor"]) and base != "A2_nonzero_init"

    matrix, _ = PR.eval_grid(strides, FAMILIES, D)
    stored = pd.read_csv(sel_csv)
    lin_cache = {}

    @torch.no_grad()
    def validate(model, preps):
        rows = []
        for prep in preps:
            gt, s = prep["vol01"], prep["subject"]
            for (R, fam, ret) in matrix:
                miss = IR.masks.missing_of(ret, D)
                k = (s, int(R), fam)
                if k not in lin_cache:
                    lm = AC.volume_metrics(IR.inputs.linear_interp_volume(gt, ret, D), gt, miss,
                                           with_ssim=True, variants=("A_fullslice_current",))
                    lin_cache[k] = (lm["psnr_masked"], lm["ssim"])
                if model is None:
                    p, q = lin_cache[k]
                else:
                    m = AC.volume_metrics(recon(model, gt, ret), gt, miss, with_ssim=True,
                                          variants=("A_fullslice_current",))
                    p, q = m["psnr_masked"], m["ssim"]
                rows.append(dict(subject=s, R=int(R), mask_family=fam, psnr_masked=p, ssim=q,
                                 linear_psnr=lin_cache[k][0], linear_ssim=lin_cache[k][1]))
        return pd.DataFrame(rows)

    def macro(df, drop=None):
        ok = df[np.isfinite(df.psnr_masked)]
        if drop:
            ok = ok[ok.mask_family != drop]
        return float(ok.psnr_masked.mean()), float(ok.ssim.mean())

    ckpts = sorted(glob.glob(os.path.join(ckdir, "epoch*.pt")))
    ep_of = lambda f: int(re.search(r"epoch(\d+)\.pt$", f).group(1))
    max_ep = 25 if study == "abl1" else MAX_EPOCH

    vdir = os.path.join(OUT, "val", study, name)
    os.makedirs(vdir, exist_ok=True)
    preps6 = None
    gfile = os.path.join(vdir, "gate.json")
    if not os.path.exists(gfile):
        # gate: the epoch the study's own record selected, on the original six volumes
        preps6 = PR.prepare(PR.load_splits()["val"])
        st = stored[stored.epoch <= max_ep]
        gate_rows = []
        for ep in sorted({int(st.sort_values("macro_psnr").epoch.iloc[-1]),
                          int(st.epoch.max())}):
            if ep == 0:
                continue
            f = os.path.join(ckdir, f"epoch{ep:03d}.pt")
            df = validate(build(torch.load(f, map_location="cpu", weights_only=False)), preps6)
            ref = float(st[st.epoch == ep].macro_psnr.iloc[0])
            got = macro(df, drop=name if study == "lofo" else None)[0]
            gate_rows.append(dict(epoch=ep, stored=ref, recomputed=got,
                                  ok=bool(abs(got - ref) < TOL)))
            print(f"[P19 gate] {job} epoch {ep}: {got:.6f} vs stored {ref:.6f}", flush=True)
        json.dump(gate_rows, open(gfile, "w"), indent=1)
        if not all(r["ok"] for r in gate_rows):
            raise SystemExit(f"[P19] GATE FAILED {job}")
        del preps6
        lin_cache.clear()
    if gate_only:
        return
    clean = json.load(open(VALSET))["clean"]
    full = PR._read_split(PR.SPLIT_FILES["val"], 10 ** 6)
    files = [f for f in full if os.path.basename(f) in set(clean)]
    if study == "abl1":
        sys.path.insert(0, os.path.join(PROJECT, "IR3C_more_comparisons"))
        from comparisons_more import protocol_more as PM
        preps = PM.prepare_cached(files)
    else:
        # p3/lofo resolve `comparisons` to the HPC package: comparisons_more cannot be
        # imported and the package's data copy holds only the original six validation
        # volumes. Read the shared cache that abl1 filled from the same 122 scans
        # (comparisons_more.prepare_cached), after proving that the HPC preprocessing
        # equals the cache on the volumes the package does hold.
        cdir = os.path.join(PROJECT, "IR3C_more_comparisons", ".prep_cache")
        for pp in PR.prepare(PR.load_splits()["val"][:2]):
            assert np.array_equal(np.asarray(pp["vol01"]),
                                  np.load(os.path.join(cdir, f"{pp['subject']}.npy"))), \
                "HPC prepare differs from the shared validation cache"
        preps = [dict(subject=PR.subject_of(f),
                      vol01=np.load(os.path.join(cdir, f"{PR.subject_of(f)}.npy")))
                 for f in files]
    assert len(preps) == len(clean)
    f0 = os.path.join(vdir, "000.csv")
    if zero_step0 and not os.path.exists(f0):
        validate(None, preps).to_csv(f0, index=False)
    for f in ckpts:
        ep = ep_of(f)
        if ep == 0 or ep > max_ep:
            continue
        out = os.path.join(vdir, f"{ep:03d}.csv")
        if os.path.exists(out):
            continue
        t0 = time.time()
        df = validate(build(torch.load(f, map_location="cpu", weights_only=False)), preps)
        df.to_csv(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)
        torch.cuda.empty_cache()
        print(f"[P19] {job} epoch {ep}: {time.time() - t0:.0f}s  macro "
              f"{macro(df)[0]:.3f} dB", flush=True)
    open(os.path.join(vdir, "DONE"), "w").write("DONE\n")


# =========================================================================== selection
def select_all():
    import numpy as np
    import pandas as pd

    def per_epoch(study, name, drop=None, max_ep=None):
        rows = []
        for f in sorted(glob.glob(os.path.join(OUT, "val", study, name, "[0-9]*.csv"))):
            ep = int(os.path.basename(f)[:3])
            if max_ep is not None and ep > max_ep:
                continue
            d = pd.read_csv(f)
            d = d[np.isfinite(d.psnr_masked)]
            if drop:
                d = d[d.mask_family != drop]
            rows.append(dict(epoch=ep, macro_psnr=d.psnr_masked.mean(), macro_ssim=d.ssim.mean(),
                             linear_macro_ssim=d.linear_ssim.mean()))
        return pd.DataFrame(rows)

    GUARD_FALLBACK = []

    def pick(df, thr, step0=True, best_trained=False):
        cand = df if step0 else df[df.epoch > 0]
        if best_trained:
            cand = df[df.epoch > 0]
            el = cand
        else:
            el = cand[(cand.macro_ssim >= thr) | (cand.epoch == 0)]
            if el.empty:
                # 2026-12-14: guardrail rejected every trained epoch and step 0 is excluded
                # (direct arm: step 0 = random init). Project-wide fallback
                # (run_ir3c_more.apply_guardrail_fallback): best trained on val PSNR.
                el = df[df.epoch > 0]
                GUARD_FALLBACK.append(int(el.sort_values(["macro_psnr", "epoch"],
                                                         ascending=[False, True]).epoch.iloc[0]))
        return int(el.sort_values(["macro_psnr", "epoch"], ascending=[False, True]).epoch.iloc[0])

    import torch
    sys.path.insert(0, os.path.join(PROJECT, "hpc_ir3c_ablations_v2", "src"))
    from ir3c_hpc import paths as HP
    ctrl_ep = int(torch.load(HP.CONTROL_CKPT, map_location="cpu", weights_only=False)["epoch"])
    lin = per_epoch("abl1", "linear")
    ctrl = lin[lin.epoch == ctrl_ep].iloc[0]
    summary = []

    def old_epoch(study, name):
        if study == "arch":
            return int(json.load(open(os.path.join(SUITE, "runs", name,
                                                   "selected_checkpoint.json")))["selected_epoch"])
        if study == "abl1":
            return int(json.load(open(os.path.join(ABL1, "metrics", f"selected_{name}.json")))
                       ["selected_epoch"])
        tag = {"A3_direct": "A3_direct@linguard"}.get(name, name)
        ev = os.path.join(P4RUN if study == "lofo" else P3RUN, "eval",
                          f"selected_{'LOFO_' + name if study == 'lofo' else tag}.json")
        return int(json.load(open(ev))["selected_epoch"]) if os.path.exists(ev) else -1

    def record(study, name, df, ep, rule):
        summary.append(dict(study=study, arm=name, rule=rule, new_epoch=ep,
                            old_epoch=old_epoch(study, name),
                            new_val_psnr=float(df[df.epoch == ep].macro_psnr.iloc[0]),
                            n_candidates=len(df)))

    for v in ABL1_VARIANTS:
        df = per_epoch("abl1", v)
        record("abl1", v, df, pick(df, float(df.linear_macro_ssim.iloc[0]) - 0.01,
                                   step0=False), "select_checkpoint (all epochs)")
    for v in ARCH:
        df = per_epoch("arch", v)
        record("arch", v, df, pick(df, float(df.linear_macro_ssim.iloc[0]) - 0.01,
                                   step0=False), "select_checkpoint (all epochs)")
    a0 = lin[lin.epoch <= MAX_EPOCH]
    record("p3", "A0_ir3c", a0, pick(a0, ctrl.macro_ssim - 0.01), "P3 rule")
    for a in P3_ARMS:
        df = per_epoch("p3", a, max_ep=MAX_EPOCH)
        direct = a.startswith("A3_direct")
        if a == "A3_direct":
            n0 = len(GUARD_FALLBACK)
            ep = pick(df, float(df.linear_macro_ssim.iloc[0]) - 0.01, step0=False)
            rule = "P3 rule, linear guardrail (@linguard)" + (
                "; guardrail rejected all trained -> best trained" if len(GUARD_FALLBACK) > n0 else "")
        elif direct:
            ep, rule = pick(df, 0, best_trained=True), "best trained (direct arm)"
        else:
            ep, rule = pick(df, ctrl.macro_ssim - 0.01), "P3 rule"
        record("p3", a, df, ep, rule)
    cdet = pd.read_csv(os.path.join(OUT, "val", "abl1", "linear", f"{ctrl_ep:03d}.csv"))
    cdet = cdet[np.isfinite(cdet.psnr_masked)]
    for fam in LOFO:
        df = per_epoch("lofo", fam, drop=fam, max_ep=MAX_EPOCH)
        thr = float(cdet[cdet.mask_family != fam].ssim.mean()) - 0.01
        record("lofo", fam, df, pick(df, thr), "P3 rule (retained cells)")
    s = pd.DataFrame(summary)
    s["changed"] = s.new_epoch != s.old_epoch
    s.to_csv(os.path.join(OUT, "selection_summary.csv"), index=False)
    print(s.to_string(index=False), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--worker")
    a.add_argument("--gate-only", action="store_true")
    a.add_argument("--plan", action="store_true")
    a.add_argument("--select", action="store_true")
    a = a.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.worker:
        return worker(a.worker, a.gate_only)
    if a.select:
        return select_all()
    if a.plan:
        for gate_only in (True, False):          # every gate first, then the long runs
            for j in jobs():
                d = os.path.join(OUT, "val", *j.split(":"))
                if os.path.exists(os.path.join(d, "DONE")):
                    continue
                if j.startswith("arch:"):
                    cmd = ["bash", "-c", f"source {SUITE}/env/env.sh && $PY "
                           f"{os.path.join(HERE, 'p19_arch_worker.py')} --variant "
                           f"{j.split(':')[1]}" + (" --gate-only" if gate_only else "")]
                else:
                    cmd = [PY, os.path.abspath(__file__), "--worker", j] + \
                          (["--gate-only"] if gate_only else [])
                r = subprocess.run(cmd)
                if r.returncode:
                    raise SystemExit(f"[P19] worker {j} failed ({r.returncode})")
        select_all()
        open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
