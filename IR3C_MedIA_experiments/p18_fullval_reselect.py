"""P18 (inference only): re-select the BraTS-GLI comparator checkpoints on the full
validation list.

Checkpoints of every comparator were chosen on the first six lines of brats2023_val60.txt
(CFG.n_val_subjects = 6). The author asked (BSPC handwritten review, P22-09) for the whole
validation set. The list has 131 scans of 126 patients; 9 of those patients also have a scan
in the test list, so their scans are removed (selection must not see test patients). Every
stored checkpoint of the comparators in the paper is re-validated on the remaining scans with
the shared validation function (`comparisons.training.validate`, unchanged) on each method's
own validation matrix, and the shared rule is re-applied:

    max macro PSNR on missing slices subject to macro SSIM >= linear macro SSIM - 0.01;
    if no trained checkpoint passes, the trained checkpoint with the highest macro PSNR
    (the guardrail fallback of run_ir3c_more.apply_guardrail_fallback)

Step-0 (untrained) checkpoints are not scored: the rule can only return one when every
trained checkpoint fails the guardrail, and the fallback then replaces it.

Methods (as in the paper): ArSSR (slow decay), I3Net x2/x4/x8, DCSRN mixed-mask x2/x4/x8,
SAINT refinement stage (its first stage is fixed: the refinement stage was trained on top of
the selected first stage, so re-selecting the first stage would need retraining). IR3C is not
re-selected: it is the checkpoint at the matched 12,510-step budget.

Gate: before the new validation set is used, each method's currently selected checkpoint is
re-validated on the original six volumes and must reproduce its stored macro PSNR (< 1e-3 dB).

Output: runs/IR3C_BSPC_P18_fullval_reselect/
  val/<method>/<step>.csv     per-volume x cell validation rows (resumable per checkpoint)
  selection_<method>.csv      per-checkpoint macro metrics on the new set
  selected_<method>.json      new selection, with the old one for comparison
  gate.json, STATUS.txt
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT = "/path/to/IR3C"
EXP = os.path.join(PROJECT, "IR3C_more_comparisons")
for _p in (PROJECT, EXP, os.path.join(PROJECT, "X-Diffusion", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from comparisons import protocol as P              # noqa: E402
from comparisons import training as T              # noqa: E402
from comparisons import i3net_adapter as I3        # noqa: E402
from comparisons import arssr_adapter as AR        # noqa: E402
from comparisons_more import protocol_more as PM   # noqa: E402
from comparisons_more import saint_adapter as SA   # noqa: E402
from comparisons_more import dcsrn_adapter as DC   # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = os.path.join(PROJECT, "runs", "IR3C_BSPC_P18_fullval_reselect")
RUN1 = os.path.join(PROJECT, "runs", "brats_ir3c_20260902")
CFG1 = OmegaConf.load(os.path.join(PROJECT, "configs", "ir3c_comparisons.yaml"))
CFG2 = OmegaConf.load(os.path.join(EXP, "configs", "ir3c_more_comparisons.yaml"))
D = int(CFG1.depth)
TOL = 1e-3
SLACK = 0.01
pid = lambda s: re.search(r"BraTS-GLI-(\d{5})-\d{3}", s).group(1)


# ------------------------------------------------------------------ methods
def _arssr():
    cfg = CFG1.arssr
    inf = OmegaConf.to_container(cfg.inference)

    def build():
        return AR.build_model(DEV, str(cfg.encoder_name), int(cfg.feature_dim),
                              int(cfg.decoder_depth), int(cfg.decoder_width))
    return dict(root=RUN1, ckdir="checkpoints/arssr_slowlr",
                sel=os.path.join(RUN1, "selected_arssr_slowlr.json"), build=build,
                recon=lambda net: (lambda gt, ret, R, fam: AR.reconstruct(net, gt, ret, D, DEV,
                                                                          **inf)),
                matrix=lambda: P.eval_grid(list(CFG1.in_distribution_strides),
                                           list(CFG1.families), D)[0])


def _i3net(R):
    patch = int(CFG1.i3net.lr_slice_patch)
    return dict(root=RUN1, ckdir=f"checkpoints/i3net_x{R}",
                sel=os.path.join(RUN1, f"selected_i3net_x{R}.json"),
                build=lambda: I3.build_model(R, patch, DEV)[0],
                recon=lambda net: (lambda gt, ret, Rq, fam: I3.reconstruct(net, gt, ret, R, D,
                                                                           DEV, patch)),
                matrix=lambda: P.eval_grid([R], ["U0"], D)[0])


def _dcsrnmix(R):
    mc = CFG2.dcsrn_mixed
    sel = os.path.join(EXP, "metrics", f"selected_DCSRNmix_x{R}.json")
    mode = json.load(open(sel)).get("inference_mode", "tiled64")
    return dict(root=EXP, ckdir=f"checkpoints/DCSRN/DCSRNmix_x{R}", sel=sel,
                build=lambda: DC.build_model(DEV),
                recon=lambda net: (lambda gt, ret, Rq, fam: DC.reconstruct(net, gt, ret, Rq, D,
                                                                           DEV, mode=mode)),
                matrix=lambda: PM.cells([R], list(mc.applicable_families), D), mode=mode)


def _saint_rfn():
    chunk = int(CFG2.saint.inference.chunk)
    return dict(root=EXP, ckdir="checkpoints/SAINT/SAINT_rfn",
                sel=os.path.join(EXP, "metrics", "selected_SAINT_rfn.json"),
                build=lambda: SA.build_model(DEV, stage=2)[0],
                recon=lambda net: (lambda gt, ret, R, fam: SA.reconstruct(net, gt, ret, int(R),
                                                                          D, DEV, stage=2,
                                                                          chunk=chunk)),
                matrix=lambda: PM.cells(list(CFG2.applicable_strides), ["U0"], D))


# cheapest first, ArSSR (the most expensive) last
METHODS = {"I3Net_x8": lambda: _i3net(8), "I3Net_x4": lambda: _i3net(4),
           "I3Net_x2": lambda: _i3net(2), "SAINT_rfn": _saint_rfn,
           "DCSRNmix_x8": lambda: _dcsrnmix(8), "DCSRNmix_x4": lambda: _dcsrnmix(4),
           "DCSRNmix_x2": lambda: _dcsrnmix(2), "ArSSR_slowlr": _arssr}


def steps_of(spec):
    out = []
    for f in sorted(glob.glob(os.path.join(spec["root"], spec["ckdir"], "*_step*.pt"))):
        st = int(re.search(r"_step(\d+)\.pt$", f).group(1))
        if st > 0:
            out.append((st, f))
    return out


def load_net(spec, path):
    net = spec["build"]()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
    net.eval()
    return net


def val_lists():
    full = P._read_split(P.SPLIT_FILES["val"], 10 ** 6)
    test = P.load_splits()["test"]
    tp = {pid(os.path.basename(f)) for f in test}
    clean = [f for f in full if pid(os.path.basename(f)) not in tp]
    return full[:P.N_VAL], clean, sorted(tp & {pid(os.path.basename(f)) for f in full})


def score(spec, net, preps, lincache):
    p, s, sb, lp, ls, df = T.validate(spec["recon"](net), preps, spec["matrix"](), lincache)
    return dict(macro_psnr=p, macro_ssim=s, linear_macro_psnr=lp, linear_macro_ssim=ls), df


def gate(names, old_preps):
    res = {}
    lc = {}
    for nm in names:
        spec = METHODS[nm]()
        sel = json.load(open(spec["sel"]))
        t0 = time.time()
        net = load_net(spec, os.path.join(spec["root"], sel["selected_path"]))
        m, df = score(spec, net, old_preps, lc)
        dt = (time.time() - t0) / max(len(df), 1)
        ok = abs(m["macro_psnr"] - float(sel["selected_macro_psnr"])) < TOL
        res[nm] = dict(step=int(sel["selected_step"]), stored=float(sel["selected_macro_psnr"]),
                       recomputed=m["macro_psnr"], ok=bool(ok), sec_per_cell=dt,
                       n_cells_per_volume=len(spec["matrix"]()))
        print(f"[P18 gate] {nm} step {sel['selected_step']}: {m['macro_psnr']:.6f} vs stored "
              f"{float(sel['selected_macro_psnr']):.6f}  {'OK' if ok else 'FAIL'}  "
              f"({dt:.2f} s/cell)", flush=True)
        del net
        torch.cuda.empty_cache()
    json.dump(res, open(os.path.join(OUT, "gate.json"), "w"), indent=1)
    bad = [k for k, v in res.items() if not v["ok"]]
    if bad:
        raise SystemExit(f"[P18] GATE FAILED: {bad}")
    return res


def select(per):
    df = pd.DataFrame(per)
    df["eligible"] = df.macro_ssim >= df.linear_macro_ssim - SLACK
    el = df[df.eligible]
    fallback = el.empty
    pick = (df if fallback else el).sort_values(["macro_psnr", "step"],
                                                ascending=[False, True]).iloc[0]
    return df, int(pick.step), bool(fallback)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--methods", default=",".join(METHODS))
    a.add_argument("--gate-only", action="store_true")
    a = a.parse_args()
    names = a.methods.split(",")
    os.makedirs(OUT, exist_ok=True)
    old, clean, overlap = val_lists()
    json.dump(dict(n_full=len(P._read_split(P.SPLIT_FILES["val"], 10 ** 6)),
                   n_clean=len(clean), excluded_patients=overlap,
                   clean=[os.path.basename(f) for f in clean]),
              open(os.path.join(OUT, "validation_set.json"), "w"), indent=1)
    print(f"[P18] validation: {len(clean)} scans after removing the scans of "
          f"{len(overlap)} test patients", flush=True)
    old_preps = P.prepare(old)
    if not os.path.exists(os.path.join(OUT, "gate.json")):
        gate(names, old_preps)
    if a.gate_only:
        return
    del old_preps
    preps = PM.prepare_cached(clean)
    lc = {}
    for nm in names:
        spec = METHODS[nm]()
        vdir = os.path.join(OUT, "val", nm)
        os.makedirs(vdir, exist_ok=True)
        per = []
        for st, path in steps_of(spec):
            f = os.path.join(vdir, f"{st:06d}.csv")
            if not os.path.exists(f):
                t0 = time.time()
                net = load_net(spec, path)
                _, df = score(spec, net, preps, lc)
                df.to_csv(f + ".tmp", index=False)
                os.replace(f + ".tmp", f)
                del net
                torch.cuda.empty_cache()
                print(f"[P18] {nm} step {st}: {time.time() - t0:.0f}s", flush=True)
            df = pd.read_csv(f)
            ok = df[np.isfinite(df.psnr_masked)]
            per.append(dict(step=st, path=os.path.relpath(path, spec["root"]),
                            macro_psnr=float(ok.psnr_masked.mean()),
                            macro_ssim=float(ok.ssim.mean()),
                            linear_macro_psnr=float(ok.linear_psnr.mean()),
                            linear_macro_ssim=float(ok.linear_ssim.mean())))
        df, step, fb = select(per)
        df["selected"] = df.step == step
        df.to_csv(os.path.join(OUT, f"selection_{nm}.csv"), index=False)
        old_sel = json.load(open(spec["sel"]))
        row = df[df.step == step].iloc[0]
        rec = dict(method=nm, selected_step=step, selected_path=str(row.path),
                   selected_macro_psnr=float(row.macro_psnr),
                   selected_macro_ssim=float(row.macro_ssim), guardrail_fallback=fb,
                   n_candidates=int(len(df)), n_eligible=int(df.eligible.sum()),
                   n_val_volumes=len(preps), old_selected_step=int(old_sel["selected_step"]),
                   changed=bool(step != int(old_sel["selected_step"])))
        json.dump(rec, open(os.path.join(OUT, f"selected_{nm}.json"), "w"), indent=1)
        print(f"[P18] {nm}: selected step {step} (old {old_sel['selected_step']})"
              f"{' CHANGED' if rec['changed'] else ''}", flush=True)
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
