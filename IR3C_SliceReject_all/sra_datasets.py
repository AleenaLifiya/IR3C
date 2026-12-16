"""
IR3C_SliceReject_all/sra_datasets.py — one uniform view per dataset.

    ds = load_dataset("BraTS" | "IXI" | "OAIZIB")
    ds.items                       [(file, subject)] in frozen test-split order
    ds.load(i) -> (gt01 (H,W,D), meta)
    ds.base(R)                     the frozen U0 test mask of that dataset
    ds.recon(method, gt, base, keep, R) -> (volume, info)
    ds.evaluate(x, gt, keep)       the dataset's OWN evaluator (missing slices)
    ds.stored_psnr(method, subject, R)   reference value for the p=0 gate (nan if none)
    ds.to_nifti(x, meta)           NIfTI in the ORIGINAL scanner geometry
    ds.provenance                  every checkpoint used, its training steps and budget

No model is re-selected here. BraTS models come from the call paths that the
IR3C_LPIPS preflight proved bit-faithful (`IR3C_LPIPS/brats_methods.py`); IXI/OAIZIB
baselines come from the V2 Stage-2 builders and geometry-general wrappers. Checkpoint
role rule for every baseline: the SELECTED checkpoint, unless the SSIM guardrail rejected
every fine-tuned checkpoint, in which case the best-trained one (as V2 Stage 2 reports).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

import sra_common as C

PROJECT = C.PROJECT
DEV = "cuda"
for _p in (PROJECT, os.path.join(PROJECT, "X-Diffusion", "scripts"),
           os.path.join(PROJECT, "IR3C_experiments_V2", "stage2_finetune")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nibabel as nib                                        # noqa: E402
import torch                                                 # noqa: E402

BRATS_PRETRAIN_CAP = 12510       # configs/ir3c_comparisons.yaml budget.total_steps
# DCSRNmix factors to load on OAIZIB/IXI. Rejection only needs x2/x4; the irregular-mask
# qualitative figure (MedIA P10) also needs x8, which exists in stage2_finetune.
DCSRN_RS = (2, 4)


def _shift_affine(aff, axis, start):
    T = np.eye(4)
    T[axis, 3] = float(start)
    return np.asarray(aff, float) @ T


def _ir1(path):
    import image_residual as IR
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, dict(checkpoint=os.path.relpath(path, PROJECT), step=int(ck.get("step", -1)),
                   epoch=int(ck.get("epoch", -1)))


class _Base:
    name = None
    D = None
    axis = None          # through-plane axis in the raw NIfTI

    def recon(self, method, gt, base, keep, R):
        info = {}
        if method in ("linear", "bicubic", "ArSSR", "DCSRNmix", "IR3C", "IR3C_full"):
            x = self.native[method](gt, keep, R)
        elif method.endswith("_impute") or method.endswith("_subset"):
            model, how = method.split("_")
            lin = self.interp(gt, keep, "linear")
            ufn = self.uniform[model]
            if how == "impute":
                x = C.impute_A(ufn, lin, base, R, self.D)
            else:
                x, info = C.subset_B(ufn, lin, base, keep, R, self.D)
        else:
            raise KeyError(method)
        x = np.array(x, np.float32, copy=True)
        x[:, :, keep] = gt[:, :, keep]
        return np.clip(x, 0, 1), info

    def to_nifti(self, x, meta):
        raw = np.moveaxis(np.asarray(x, np.float32), 2, self.axis)
        aff = _shift_affine(meta["affine"], self.axis, meta.get("depth_start", 0))
        img = nib.Nifti1Image(raw, aff)
        img.header.set_xyzt_units("mm")
        return img

    def stored_psnr(self, method, subject, R):
        return self._stored.get((method, subject, int(R)), np.nan)


# =========================================================================== BraTS
class BraTS(_Base):
    name = "BraTS"

    def __init__(self):
        from IR3C_LPIPS import brats_methods as BM
        from comparisons import protocol as P
        from ldm.data import brats_preprocessing_fidelity as F
        self.BM, self.P = BM, P
        self.D = BM.D
        self.axis = int(F.THROUGH_PLANE_AXIS)
        self.items = [(f, P.subject_of(f)) for f in BM.test_files()]
        self.masks = {f"R{R}_U0": P.build_mask(self.D, R, "U0") for R in (2, 4)}
        prov = {}

        def interp(gt, keep, kind):
            return P.interpolate_baseline(gt, keep, kind, self.D)
        self.interp = interp

        fr = {}
        for m, key in (("ArSSR", "ArSSR_slowlr"), ("DCSRNmix", "DCSRN_mixed"),
                       ("IR3C", "IR3_matched"), ("IR3C_full", "IR3_full")):
            fn, ident, _ = BM.build(key)
            fr[m] = (lambda fn: (lambda gt, keep, R: fn(gt, keep, R, "NU")))(fn)
            prov[m] = dict(source=key, **ident)
        fr["linear"] = lambda gt, keep, R: interp(gt, keep, "linear")
        fr["bicubic"] = lambda gt, keep, R: interp(gt, keep, "bicubic")
        self.native = fr

        from comparisons import i3net_adapter as I3
        from comparisons_more import saint_adapter as SA
        i3, i3sel = BM._load_i3net()
        patch = int(BM.CFG.i3net.lr_slice_patch)
        saint, chunk, ssel = BM._load_saint(2)
        self.uniform = {
            "I3Net": lambda v, ret, R, Dz: I3.reconstruct(i3[int(R)], v, ret, int(R), int(Dz),
                                                          DEV, patch),
            "SAINT": lambda v, ret, R, Dz: SA.reconstruct(saint, v, ret, int(R), int(Dz), DEV,
                                                          stage=2, chunk=chunk),
        }
        prov["I3Net"] = {f"x{R}": dict(selected_step=int(s["selected_step"]),
                                       selected_path=s["selected_path"]) for R, s in i3sel.items()}
        prov["SAINT"] = dict(source="SAINT_rfn", selected_step=int(ssel["selected_step"]),
                             selected_path=ssel["selected_path"], chunk=chunk)
        self.provenance = dict(dataset="BraTS", pretrain_cap_steps=BRATS_PRETRAIN_CAP,
                               models=prov,
                               note="All BraTS baselines trained under the 12,510-step cap; "
                                    "IR3C = IR3_matched (step 12,510). IR3C_full is reference "
                                    "only (step 28,773).")

        st = {}
        for m, key in (("linear", "linear"), ("bicubic", "bicubic"), ("ArSSR", "ArSSR_slowlr"),
                       ("DCSRNmix", "DCSRN_mixed"), ("I3Net_impute", "I3Net"),
                       ("SAINT_impute", "SAINT"), ("IR3C", "IR3_matched"),
                       ("IR3C_full", "IR3_full")):
            t = pd.read_csv(BM.STORED[key], low_memory=False)
            t = t[(t.region == "missing") & (t.mask_family == "U0")]
            rcol = "nominal_R" if "nominal_R" in t.columns else "R"
            for s, R, v in zip(t.subject, t[rcol], t.psnr_masked):
                st[(m, s, int(R))] = float(v)
        self._stored = st

    def base(self, R):
        return list(self.masks[f"R{R}_U0"])

    def load(self, i):
        prep = self.P.prepare_one(self.items[i][0])
        return prep["vol01"], dict(affine=prep["affine"], depth_start=prep["depth_start"])

    def evaluate(self, x, gt, keep):
        return self.P.evaluate_volume(x, gt, keep, self.D, region="missing")


# =========================================================================== IXI / OAIZIB
class _V2(_Base):
    """IXI-tiny and OAIZIB: the V2 Stage-2 baselines + the matched-init IR3C fine-tunes."""
    MATCHED = None
    FULL = None
    IR3C_NAME = None

    def __init__(self):
        import run_stage2 as S2
        self.S2 = S2
        DS = self.name
        self.ds = ds = S2.DSV.get(DS)
        self.D = int(ds.D)
        self.axis = int(ds.P.THROUGH_PLANE_AXIS)
        self.items = [(f, ds.subject_of(f)) for f in ds.splits()["test"]]
        self.masks = ds.frozen_masks("test")
        s2dir = os.path.join(PROJECT, "IR3C_experiments_V2", "stage2_finetune", DS)
        prov = {}

        # the matched-init runs froze bit-identical splits/masks (provenance in those runs);
        # assert it here too so nothing is silently mismatched
        mrun = os.path.dirname(self.MATCHED)
        mz = np.load([os.path.join(mrun, f) for f in os.listdir(mrun)
                      if f.endswith("test_masks_" + os.path.basename(mrun) + ".npz")][0])
        for R in (2, 4):
            assert [int(v) for v in mz[f"R{R}_U0"]] == list(self.masks[f"R{R}_U0"]), \
                f"{DS}: matched-init test mask R{R}_U0 differs from the V2 reference"

        def load(name, builder):
            sel = json.load(open(os.path.join(s2dir, "metrics", f"selected_{name}.json")))
            role = "best_trained" if sel.get("guardrail_rejected_all_trained") else "selected"
            rel = sel["selected_path"] if role == "selected" else sel["best_trained_path"]
            step = sel["selected_step"] if role == "selected" else sel["best_trained_step"]
            net = builder()
            net.load_state_dict(torch.load(os.path.join(s2dir, rel), map_location="cpu",
                                           weights_only=False)["state_dict"])
            net.eval()
            prov[name] = dict(role=role, path=rel, finetune_step=int(step),
                              v2_name=name + ("_besttrained" if role == "best_trained" else ""))
            return net

        def interp(gt, keep, kind):
            return ds.interpolate_baseline(gt, keep, kind)
        self.interp = interp

        arssr = load("ArSSR_slowlr", lambda: S2.build_arssr(DS, load_brats=False)[0])
        f_arssr = S2._recon_fn(ds, "ArSSR", arssr, None, DS)
        dcm = {R: load(f"DCSRNmix_x{R}", lambda R=R: S2.build_dcsrn(DS, R, load_brats=False,
                                                                     mixed=True)[0])
               for R in DCSRN_RS}
        f_dcm = {R: S2._recon_fn(ds, "DCSRNmix", dcm[R], R, DS,
                                 dict(mode=S2._dcsrn_mode(DS, R))) for R in DCSRN_RS}
        for R in DCSRN_RS:
            prov[f"DCSRNmix_x{R}"]["inference_mode"] = S2._dcsrn_mode(DS, R)
        i3 = {R: load(f"I3Net_x{R}", lambda R=R: S2.build_i3net(DS, R, load_brats=False)[0])
              for R in (2, 4, 8)}
        saint = load("SAINT_rfn", lambda: S2.build_saint(DS, 2, load_brats=False)[0])
        schunk = int(S2.CFG.methods.SAINT.inference.chunk)
        patch = int(S2.CFG.methods.I3Net.lr_slice_patch)
        ir3c, pm = _ir1(self.MATCHED)
        ir3f, pf = _ir1(self.FULL)
        prov["IR3C"] = dict(pm, init="IR3_matched (BraTS step 12,510)")
        prov["IR3C_full"] = dict(pf, init="IR3_full (BraTS step 28,773) -- reference only")
        P = ds.P
        D = self.D
        self.native = {
            "linear": lambda gt, keep, R: interp(gt, keep, "linear"),
            "bicubic": lambda gt, keep, R: interp(gt, keep, "bicubic"),
            "ArSSR": lambda gt, keep, R: f_arssr(gt, keep, R, "nu"),
            "DCSRNmix": lambda gt, keep, R: f_dcm[int(R)](gt, keep, R, "nu"),
            "IR3C": lambda gt, keep, R: P.reconstruct(ir3c, gt, keep, D, DEV),
            "IR3C_full": lambda gt, keep, R: P.reconstruct(ir3f, gt, keep, D, DEV),
        }
        BV = S2.BV
        self.uniform = {
            "I3Net": lambda v, ret, R, Dz: BV.i3net_reconstruct_v2(
                i3[int(R)], np.ascontiguousarray(v, np.float32), ret, int(R), int(Dz), DEV,
                patch),
            "SAINT": lambda v, ret, R, Dz: BV.saint_reconstruct_v2(
                saint, np.ascontiguousarray(v, np.float32), ret, int(R), int(Dz), DEV,
                stage=2, chunk=schunk, dataset=DS),
        }
        self.provenance = dict(
            dataset=DS, models=prov,
            brats_init_steps=dict(I3Net="5004/6255/3753 (x2/x4/x8)", ArSSR_slowlr=12510,
                                  DCSRNmix="8757/10008/8757", SAINT=11259, IR3C=12510),
            finetune_budget=S2.budget_of(DS).as_dict(),
            ir3c_finetune_total_steps=int(json.load(open(self.MATCHED.replace(
                "_best_checkpoint.pt", "_selected_checkpoint.json")))["total_steps"]),
            note="Every baseline: BraTS init <= 12,510 steps, fine-tuned under IR3C's own "
                 "target budget. IR3C: fine-tuned from IR3_matched (12,510).")

        # stored references for the p = 0 gate
        st = {}
        v2 = pd.read_csv(os.path.join(s2dir, "metrics", "results_combined_v2.csv"),
                         low_memory=False)
        v2 = v2[(v2.region == "missing") & (v2.mask_family == "U0")]
        mres = pd.read_csv(self.MATCHED.replace("_best_checkpoint.pt", "_results_per_volume.csv"))
        fres = pd.read_csv(self.FULL.replace("_best_checkpoint.pt", "_results_per_volume.csv"))
        mres = mres[(mres.region == "missing") & (mres.mask_family == "U0")]
        fres = fres[(fres.region == "missing") & (fres.mask_family == "U0")]

        def put(t, mname, key, R=None):
            z = t[t.method == mname]
            if R is not None:
                z = z[z.R == R]
            for s, RR, v in zip(z.subject, z.R, z.psnr_masked):
                st[(key, s, int(RR))] = float(v)
        put(mres, "linear", "linear")
        put(mres, "bicubic", "bicubic")
        put(mres, self.IR3C_NAME, "IR3C")
        put(fres, self.IR3C_NAME, "IR3C_full")
        put(v2, prov["ArSSR_slowlr"]["v2_name"], "ArSSR")
        put(v2, prov["SAINT_rfn"]["v2_name"], "SAINT_impute")
        for R in (2, 4):
            put(v2, prov[f"DCSRNmix_x{R}"]["v2_name"], "DCSRNmix", R)
            put(v2, prov[f"I3Net_x{R}"]["v2_name"], "I3Net_impute", R)
        self._stored = st

    def base(self, R):
        return [int(z) for z in self.masks[f"R{R}_U0"]]

    def load(self, i):
        prep = self.ds.prepare_one(self.items[i][0])
        return np.asarray(prep["vol01"], np.float32), dict(
            affine=prep["affine"], depth_start=prep.get("depth_start", 0))

    def evaluate(self, x, gt, keep):
        return self.ds.evaluate_volume(x, gt, keep, region="missing")


class IXI(_V2):
    name = "IXI"
    MATCHED = os.path.join(PROJECT, "runs", "IR3C_IXItiny_08Sept_matchedinit",
                           "IR3C_IXItiny_08Sept_matchedinit_best_checkpoint.pt")
    FULL = os.path.join(PROJECT, "runs", "IR3C_IXItiny_08Sept",
                        "IR3C_IXItiny_08Sept_best_checkpoint.pt")
    IR3C_NAME = "IR3C_IXI"


class OAIZIB(_V2):
    name = "OAIZIB"
    MATCHED = os.path.join(PROJECT, "runs", "IR3C_OAIZIB_09Sept_fulltrain_matchedinit",
                           "IR3C_OAIZIB_09Sept_fulltrain_matchedinit_best_checkpoint.pt")
    FULL = os.path.join(PROJECT, "runs", "IR3C_OAIZIB_09Sept_fulltrain",
                        "IR3C_OAIZIB_09Sept_fulltrain_best_checkpoint.pt")
    IR3C_NAME = "IR3C_OAIZIB"


def load_dataset(name):
    return dict(BraTS=BraTS, IXI=IXI, OAIZIB=OAIZIB)[name]()
