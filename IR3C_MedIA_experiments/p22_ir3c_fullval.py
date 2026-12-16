"""P22 (inference only): the IR3C model itself on the full validation list (122 clean scans).

The IR3C models of the paper were picked on the six-volume validation set: the matched model
as the best checkpoint within the comparator budget (step <= 12,510; selected step 12,510)
and the full-budget model over the whole schedule (selected step 28,773). This re-validates
every saved checkpoint of that run (runs/brats_ir3_standalone_20260830_182349) with the P18
machinery (same validation function, matrix, scans, linear reference and rule) and re-applies
both picks. Nothing is trained.

Gate: epochs 10 and 23 on the original six volumes reproduce the stored macro PSNR (< 1e-3).
Output: runs/IR3C_BSPC_P22_ir3c_fullval/{val/<step>.csv, selection.csv, selected_{matched,full}.json}
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p18_fullval_reselect as P18                               # noqa: E402
import image_residual as IR                                      # noqa: E402
import ir2_components as C2                                      # noqa: E402

P = P18.P
OUT = os.path.join(P18.PROJECT, "runs", "IR3C_BSPC_P22_ir3c_fullval")
RUN = os.path.join(P18.PROJECT, str(P18.CFG1.ir3_run))
BUDGET = int(P18.CFG1.budget.total_steps)                         # 12,510


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(P18.DEV)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


SPEC = dict(recon=lambda net: (lambda gt, ret, R, fam: C2.reconstruct_ir2(net, gt, ret, P18.D,
                                                                          P18.DEV)[0]),
            matrix=lambda: P.eval_grid(list(P18.CFG1.in_distribution_strides),
                                       list(P18.CFG1.families), P18.D)[0])


def main():
    os.makedirs(os.path.join(OUT, "val"), exist_ok=True)
    stored = pd.read_csv(os.path.join(RUN, "checkpoint_selection.csv"))
    ckpts = sorted((int(s), os.path.join(RUN, p)) for s, p in zip(stored.step, stored.path))
    old, clean, _ = P18.val_lists()
    gfile = os.path.join(OUT, "gate.json")
    if not os.path.exists(gfile):
        preps6, lc, res = P.prepare(old), {}, []
        for ep in (10, 23):
            r = stored[stored.epoch == ep].iloc[0]
            m, _ = P18.score(SPEC, load(os.path.join(RUN, r.path)), preps6, lc)
            ok = abs(m["macro_psnr"] - float(r.macro_psnr)) < P18.TOL
            res.append(dict(epoch=ep, stored=float(r.macro_psnr), recomputed=m["macro_psnr"],
                            ok=bool(ok)))
            print(f"[P22 gate] epoch {ep}: {m['macro_psnr']:.6f} vs stored "
                  f"{float(r.macro_psnr):.6f}", flush=True)
        json.dump(res, open(gfile, "w"), indent=1)
        if not all(r["ok"] for r in res):
            raise SystemExit("[P22] GATE FAILED")
        del preps6
    preps = P18.PM.prepare_cached(clean)
    lc, per = {}, []
    for st, path in ckpts:
        f = os.path.join(OUT, "val", f"{st:06d}.csv")
        if not os.path.exists(f):
            t0 = time.time()
            net = load(path)
            _, df = P18.score(SPEC, net, preps, lc)
            df.to_csv(f + ".tmp", index=False)
            os.replace(f + ".tmp", f)
            del net
            torch.cuda.empty_cache()
            print(f"[P22] step {st}: {time.time() - t0:.0f}s", flush=True)
        df = pd.read_csv(f)
        ok = df[np.isfinite(df.psnr_masked)]
        per.append(dict(step=st, epoch=int(re.search(r"epoch(\d+)", path).group(1)),
                        path=os.path.relpath(path, RUN),
                        macro_psnr=float(ok.psnr_masked.mean()), macro_ssim=float(ok.ssim.mean()),
                        linear_macro_psnr=float(ok.linear_psnr.mean()),
                        linear_macro_ssim=float(ok.linear_ssim.mean())))
    allc = pd.DataFrame(per)
    allc.to_csv(os.path.join(OUT, "selection.csv"), index=False)
    old_pick = {"matched": 12510, "full": 28773}
    for tag, sub in (("matched", allc[allc.step <= BUDGET]), ("full", allc)):
        # step 0 is a candidate, as in the original rule (comparisons.protocol.select_checkpoint)
        _, sel = P.select_checkpoint(sub.to_dict("records"))
        sel.update(n_val_volumes=len(preps), old_selected_step=old_pick[tag],
                   changed=bool(sel["selected_step"] != old_pick[tag]))
        json.dump(sel, open(os.path.join(OUT, f"selected_{tag}.json"), "w"), indent=1)
        print(f"[P22] {tag}: selected step {sel['selected_step']} (old {old_pick[tag]})"
              f"{' CHANGED' if sel['changed'] else ''}", flush=True)
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
