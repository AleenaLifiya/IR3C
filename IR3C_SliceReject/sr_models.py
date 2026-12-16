"""
IR3C_SliceReject/sr_models.py — the frozen models and the ONE recon() used by every stage
(moved verbatim out of stage1_recon.py so the qualitative figure rebuilds volumes with
exactly the code that produced the metrics).
"""
from __future__ import annotations

import json
import os

import numpy as np

import sr_common as C
V = C.V
import run_stage2 as S2                                      # noqa: E402
import torch                                                 # noqa: E402
from ir3c_ixi import protocol_ixi as PI                      # noqa: E402

DEV = "cuda"
DS = "IXI"
D = PI.DEPTH
S2DIR = os.path.join(C.V2, "stage2_finetune", DS)
os.makedirs(os.path.join(C.OUT, "seg"), exist_ok=True)

# ----------------------------------------------------------------- models (frozen)
import image_residual as IR                                  # noqa: E402
ck = torch.load(os.path.join(V.SRC_RUN, f"{PI.RUN_ID}_best_checkpoint.pt"),
                map_location="cpu", weights_only=False)
ir3c = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(DEV)
ir3c.load_state_dict(ck["state_dict"])
ir3c.eval()


def _load(name, role, builder):
    sel = json.load(open(os.path.join(S2DIR, "metrics", f"selected_{name}.json")))
    rel = sel["selected_path"] if role == "selected" else sel["best_trained_path"]
    net = builder()
    net.load_state_dict(torch.load(os.path.join(S2DIR, rel), map_location="cpu",
                                   weights_only=False)["state_dict"])
    net.eval()
    return net


ds = S2.DSV.get(DS)
arssr = _load("ArSSR_slowlr", "selected", lambda: S2.build_arssr(DS, load_brats=False)[0])
saint = _load("SAINT_rfn", "selected", lambda: S2.build_saint(DS, 2, load_brats=False)[0])
dcm = {R: _load(f"DCSRNmix_x{R}", "best_trained",
                lambda R=R: S2.build_dcsrn(DS, R, load_brats=False, mixed=True)[0])
       for R in C.BASES}
f_arssr = S2._recon_fn(ds, "ArSSR", arssr, None, DS)
f_dcm = {R: S2._recon_fn(ds, "DCSRNmix", dcm[R], R, DS, dict(mode=S2._dcsrn_mode(DS, R)))
         for R in C.BASES}
SCHUNK = int(S2.CFG.methods.SAINT.inference.chunk)


def saint_fn(vol, ret, R, Dz=None):
    return S2.BV.saint_reconstruct_v2(saint, np.ascontiguousarray(vol, np.float32), ret,
                                      int(R), int(Dz or D), DEV, stage=2, chunk=SCHUNK,
                                      dataset=DS)


def recon(method, gt, base_ret, keep, R):
    """Every method returns (volume, info); acquired slices are hard-copied."""
    info = {}
    if method in ("linear", "bicubic"):
        x = PI.interpolate_baseline(gt, keep, method, D)
    elif method == "ArSSR":
        x = f_arssr(gt, keep, R, "nu")
    elif method == "DCSRNmix":
        x = f_dcm[R](gt, keep, R, "nu")
    elif method == "IR3C":
        x = PI.reconstruct(ir3c, gt, keep, D, DEV)
    elif method == "SAINT_impute":
        x = C.saint_impute(saint_fn, gt, base_ret, keep, R, D, PI)
    elif method == "SAINT_subset":
        x, info = C.saint_subset(saint_fn, gt, base_ret, keep, R, D, PI)
    else:
        raise KeyError(method)
    x = np.array(x, np.float32, copy=True)
    x[:, :, keep] = gt[:, :, keep]
    return np.clip(x, 0, 1), info


