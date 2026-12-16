"""
IR3C_MedIA_experiments/p3_loss_downstream.py
============================================
P3 of IR3C_paper_TODO.md: downstream tumour segmentation for the loss-term arms
(Ablation B, `ALL_ABLATIONS["B"]["downstream"] = True`) and their control.

Methods (BraTS-GLI test, U0, R in {2,4,8}, n=88):
  P3_A0_ir3c          B0 control = A0 seed 42 (ablation1 linear, epoch 10)
  P3_B1_no_background
  P3_B2_no_structure
  P3_B3_no_gradient
Checkpoints are the ones p3_evaluate.py selected (`selection()`, same rule, epoch <= 10),
reconstructed with `composition.reconstruct_arm` exactly as in the P3 test evaluation.

Same pattern as p2_matched_downstream.py: new run dir `runs/IR3C_MedIA_P3_loss_downstream/`
seeded from `runs/IR3C_LPIPS/downstream/` (records + frozen `original_complete` reference
predictions copied, source read-only), methods registered at runtime, `downstream_ir3c/`
untouched.

  python IR3C_MedIA_experiments/p3_loss_downstream.py --stages run
  python IR3C_MedIA_experiments/p3_loss_downstream.py --stages collect
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p2_matched_downstream as P2                            # noqa: E402

PROJECT = P2.PROJECT
RD = os.path.join(PROJECT, "runs", "IR3C_MedIA_P3_loss_downstream")
ARMS = {"P3_A0_ir3c": ("A0_ir3c", "IR3C (A0, B0 control)"),
        "P3_B1_no_background": ("B1_no_background", "IR3C w/o background term (B1)"),
        "P3_B2_no_structure": ("B2_no_structure", "IR3C w/o structure term (B2)"),
        "P3_B3_no_gradient": ("B3_no_gradient", "IR3C w/o gradient term (B3)")}


def patch():
    import ds_common as C
    for key, (_, label) in ARMS.items():
        if key not in {m[0] for m in C.METHODS}:
            C.METHODS.append((key, label, "learned"))
    C.METHOD_KEYS[:] = [m[0] for m in C.METHODS]
    C.METHOD_LABEL.update({m[0]: m[1] for m in C.METHODS})
    C.METHOD_KIND.update({m[0]: m[2] for m in C.METHODS})
    C.RECON_METHODS[:] = [k for k, _, kind in C.METHODS if kind in ("interp", "learned")]

    _prev = C.Reconstructors.reconstruct
    cache = {}

    def reconstruct(self, method, gt01, ret, R):
        if method not in ARMS:
            return _prev(self, method, gt01, ret, R)
        if method not in cache:
            # imported lazily so the downstream pipeline's own modules are loaded first
            import p3_evaluate as E
            rec, ckpath, arm = E.selection(ARMS[method][0])
            ck = E.torch.load(ckpath, map_location="cpu", weights_only=False)
            m = E.CM.build_arm_model(arm, ck["residual_scale"], ck.get("arch"), E.DEVICE)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            self.selection[method] = rec
            json.dump(rec, open(os.path.join(RD, f"selected_{method}.json"), "w"), indent=2)
            cache[method] = (E, arm, m)
        E, arm, m = cache[method]
        with E.torch.no_grad():
            return E.CM.reconstruct_arm(arm, m, gt01, ret, E.D, E.DEVICE)[0]

    C.Reconstructors.reconstruct = reconstruct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="run")
    ap.add_argument("--limit-subjects", type=int, default=None)
    a = ap.parse_args()
    P2.RD = RD
    P2.METHOD = ",".join(ARMS)
    P2.seed_run_dir()
    patch()
    argv = ["run_downstream.py", "--stages", a.stages, "--run-dir", RD,
            "--only-methods", ",".join(ARMS)]
    if a.limit_subjects:
        argv += ["--limit-subjects", str(a.limit_subjects)]
    sys.argv = argv
    runpy.run_path(os.path.join(P2.DS_DIR, "run_downstream.py"), run_name="__main__")


if __name__ == "__main__":
    main()
