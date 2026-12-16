#!/usr/bin/env python
"""P19, backbone study: validate every checkpoint of one backbone variant of
IR3C_Brats_Architecture_XAI_MI_V2 on the full validation list (see p19_fullval_ablations.py).

Runs inside the suite environment (source env/env.sh; $PY):
    $PY p19_arch_worker.py --variant nnunet_seed42 [--gate-only]
Metrics, model loading and reconstruction are the suite's own (`xai.load_checkpoint`,
`core.reconstruct`, ir1_audit_common.volume_metrics on missing slices). Gate: the selected
epoch and the last epoch, re-validated on the original six volumes, reproduce the stored
macro PSNR (< 1e-3 dB). Output: runs/IR3C_BSPC_P19_fullval_ablations/val/arch/<variant>/.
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

from ir3cx import core, xai
from ir3cx.orig import protocol as P, ir1_audit_common as AC

SUITE = os.environ["SUITE"]
PROJECT = "/path/to/IR3C"
OUT = os.path.join(PROJECT, "runs", "IR3C_BSPC_P19_fullval_ablations", "val", "arch")
VALSET = os.path.join(PROJECT, "runs", "IR3C_BSPC_P18_fullval_reselect", "validation_set.json")
DEV, D, TOL = "cuda", 153, 1e-3
FAM = ["U0", "U1", "U2", "U3", "U4", "U5", "U6"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--variant", required=True)
    a.add_argument("--gate-only", action="store_true")
    a = a.parse_args()
    rd = os.path.join(SUITE, "runs", a.variant)
    vdir = os.path.join(OUT, a.variant)
    os.makedirs(vdir, exist_ok=True)
    grid = P.eval_grid([2, 4, 8], FAM)[0]
    stored = pd.read_csv(os.path.join(rd, "logs", "checkpoint_selection_final.csv"))
    sel = json.load(open(os.path.join(rd, "selected_checkpoint.json")))
    lin = {}

    @torch.no_grad()
    def validate(path, preps):
        net, _ = xai.load_checkpoint(path)
        net.eval()
        rows = []
        for prep in preps:
            gt, s = prep["vol01"], prep["subject"]
            for (R, fam, ret) in grid:
                miss = P.missing_of(ret, D)
                k = (s, int(R), fam)
                x, x0, _, _ = core.reconstruct(net, gt, ret, D, DEV, "linear")
                if k not in lin:
                    lm = AC.volume_metrics(x0, gt, miss, with_ssim=True,
                                           variants=("A_fullslice_current",))
                    lin[k] = (lm["psnr_masked"], lm["ssim"])
                m = AC.volume_metrics(x, gt, miss, with_ssim=True,
                                      variants=("A_fullslice_current",))
                rows.append(dict(subject=s, R=int(R), mask_family=fam, psnr_masked=m["psnr_masked"],
                                 ssim=m["ssim"], linear_psnr=lin[k][0], linear_ssim=lin[k][1]))
        del net
        torch.cuda.empty_cache()
        return pd.DataFrame(rows)

    def macro(df):
        ok = df[np.isfinite(df.psnr_masked)]
        return float(ok.psnr_masked.mean())

    gfile = os.path.join(vdir, "gate.json")
    if not os.path.exists(gfile):
        preps6 = P.prepare(P.load_splits()["val"])
        res = []
        for ep in sorted({int(sel["selected_epoch"]), int(stored.epoch.max())}):
            got = macro(validate(os.path.join(rd, "checkpoints", f"epoch{ep:03d}.pt"), preps6))
            ref = float(stored[stored.epoch == ep].macro_psnr.iloc[0])
            res.append(dict(epoch=ep, stored=ref, recomputed=got, ok=bool(abs(got - ref) < TOL)))
            print(f"[P19 gate] arch:{a.variant} epoch {ep}: {got:.6f} vs stored {ref:.6f}",
                  flush=True)
        json.dump(res, open(gfile, "w"), indent=1)
        if not all(r["ok"] for r in res):
            raise SystemExit(f"[P19] GATE FAILED arch:{a.variant}")
        lin.clear()
    if a.gate_only:
        return
    clean = set(json.load(open(VALSET))["clean"])
    full = P._read_split(P.SPLIT_FILES["val"], 10 ** 6)
    preps = P.prepare([f for f in full if os.path.basename(f) in clean])
    assert len(preps) == len(clean)
    for f in sorted(glob.glob(os.path.join(rd, "checkpoints", "epoch*.pt"))):
        ep = int(re.search(r"epoch(\d+)\.pt$", f).group(1))
        out = os.path.join(vdir, f"{ep:03d}.csv")
        if ep == 0 or os.path.exists(out):
            continue
        t0 = time.time()
        df = validate(f, preps)
        df.to_csv(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)
        print(f"[P19] arch:{a.variant} epoch {ep}: {time.time() - t0:.0f}s  macro "
              f"{macro(df):.3f} dB", flush=True)
    open(os.path.join(vdir, "DONE"), "w").write("DONE\n")


if __name__ == "__main__":
    sys.exit(main())
