"""
downstream_ir3c/ds_common.py
============================
Single source of truth for the IR3C DOWNSTREAM tumour-segmentation evaluation
(`ir3c_downstream.md`).

Nothing here trains anything.  Nothing here is method-specific except the
`RECONSTRUCTORS` registry, and every method leaves that registry through the SAME
restoration adapter (`restore_to_original_nifti`) and the SAME frozen segmenter.

Provenance contract
-------------------
* Reconstructions are regenerated from the FROZEN checkpoints selected by the IR3C
  reconstruction experiment, through the IR3C `comparisons.protocol` call path.
  `verify_provenance()` asserts the regenerated volumes reproduce the stored
  `runs/brats_ir3c_20260902/results_*.csv` metrics bit-for-bit.
* The segmenter is the pinned MONAI `brats_mri_segmentation` SegResNet bundle,
  frozen (`requires_grad_(False)`, `torch.inference_mode`), reused verbatim from
  `hpc_brats_ssa_downstream/src/brats_ssa_downstream/monai_segmenter.py`.
* Metrics come from `brats_ssa_downstream.segmentation_metrics`, unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

PROJECT = "/path/to/IR3C"
RECON_RUN = os.path.join(PROJECT, "runs", "brats_ir3c_20260902")
CONFIG = os.path.join(PROJECT, "configs", "ir3c_comparisons.yaml")
BUNDLE = os.path.join(PROJECT, "pretrained", "monai_brats_mri_segmentation")
MODEL_PT = os.path.join(BUNDLE, "models", "model.pt")
PKG_SRC = os.path.join(PROJECT, "hpc_brats_ssa_downstream", "src")

for _p in (os.path.join(PROJECT, "X-Diffusion", "scripts"), PROJECT, PKG_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------- protocol --- #
DEPTH = 153
IN_PLANE = 240
SEED = 42
#: The downstream evaluation grid.  Uniform family only: I3Net is a fixed-integer-scale
#: model and is NOT applicable to U1--U6 (IR3C report §3.2), so U0 is the only family on
#: which every method in the comparison can legitimately be scored.
FAMILY = "U0"
STRIDES = (2, 4, 8)

#: Modality order fed to the segmenter.  This is the BUNDLE order, taken from
#: configs/metadata.json -> network_data_format.inputs.image.channel_def
#: {0: T1c, 1: T1, 2: T2, 3: FLAIR}.  It is NOT (t1n, t1c, t2w, t2f).
SEG_CHANNEL_ORDER = ("t1c", "t1n", "t2w", "t2f")

#: Method registry: key -> (display label, kind).  Order is the table order and is
#: identical in every table and every figure (ir3c_downstream.md §17).
METHODS = [
    ("original_complete", "Original complete", "reference"),
    ("gt_roundtrip",      "GT round-trip control", "control"),
    ("nearest",           "Nearest", "interp"),
    ("linear",            "Linear interpolation", "interp"),
    ("cubic",             "Cubic", "interp"),
    ("bicubic",           "Bicubic", "interp"),
    ("I3Net",             "I3Net", "learned"),
    ("ArSSR",             "ArSSR", "learned"),
    ("IR3",               "IR3 (ours)", "learned"),
]
METHOD_KEYS = [m[0] for m in METHODS]
METHOD_LABEL = {m[0]: m[1] for m in METHODS}
METHOD_KIND = {m[0]: m[2] for m in METHODS}
#: methods that are reconstructed per stride (everything except the two R-free rows)
RECON_METHODS = [k for k, _, kind in METHODS if kind in ("interp", "learned")]
REGIONS = ("WT", "TC", "ET")

BRATS_VAL = os.path.join(PROJECT, "brats",
                         "ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData")


def sha256_file(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def modality_paths(subject):
    d = os.path.join(BRATS_VAL, subject)
    return {m: os.path.join(d, f"{subject}-{m}.nii.gz") for m in
            ("t1c", "t1n", "t2w", "t2f")}


# ------------------------------------------------------------------ splits --- #
def load_test_subjects():
    """The 88 held-out reconstruction TEST subjects, read from the frozen splits.json."""
    sp = json.load(open(os.path.join(RECON_RUN, "splits.json")))
    return list(sp["test"]["subjects"]), sp


def load_masks():
    """The frozen acquisition masks, read from the reconstruction run's test_masks.npz."""
    z = np.load(os.path.join(RECON_RUN, "test_masks.npz"))
    return {k: [int(v) for v in z[k]] for k in z.files}


# ------------------------------------------------- ONE restoration adapter --- #
def acquired_slice_agreement01(recon01, gt01, ret):
    """§12 diagnostic, in the NORMALISED [0,1] space the methods actually work in.

    max |pred - gt| over the ACQUIRED slices.  0 means the method self-anchors (writes
    the measured slices straight through); > 0 means it re-synthesises them.  Measured
    BEFORE the common hard-copy so the hard-copy cannot hide it.
    """
    idx = np.asarray(sorted(int(i) for i in ret), dtype=int)
    if idx.size == 0:
        return float("nan")
    return float(np.abs(np.asarray(recon01, np.float32)[:, :, idx]
                        - np.asarray(gt01, np.float32)[:, :, idx]).max())


def restore_to_original_nifti(recon01, prep, t2f_path, ret, out_path, hardcopy=True,
                              mode="exact_inverse"):
    """The single common adapter (ir3c_downstream.md §11).

    Inverts the IR3C preprocessing so a reconstruction re-enters the segmentation
    pipeline in EXACTLY the representation of an original BraTS FLAIR NIfTI:

      (A) undo the volume-level robust window
      (B) undo the central depth crop 153 -> 155 (slices outside the crop are the
          untouched original acquisition)
      (C) hard-copy the ACQUIRED slices from the original volume (§12), identically
          for every method
      (D) preserve affine / header / qform / sform exactly

    There is no in-plane padding to invert: IR3C keeps 240x240 natively.

    ``mode`` selects the intensity map in (A).  BOTH modes are applied identically to
    every method; the choice is a property of the pipeline, never of the method.

    ``"exact_inverse"`` (primary; the convention of the previous validated downstream
        experiment) -- the algebraic inverse of the forward window on the foreground,
        with the zero background restored explicitly::

            v = x*(hi-lo) + lo   where x > 0,   0 where x == 0

        It is exact, but discontinuous at x -> 0+: a reconstruction that emits 1e-6 in
        air is restored to the 1st intensity percentile of brain tissue (~lo), the same
        value as a reconstruction that emits 0.2 there.

    ``"zero_anchored"`` (sensitivity) -- the same map with the offset removed, so that
        it is continuous at 0 and near-zero output stays near zero::

            v = x*(hi-lo)                      (whole volume, reconstructed AND copied)

        The ORIGINAL content copied into the volume (out-of-crop slices and the
        hard-copied acquired slices) is put on the same shifted scale,
        ``clip(raw, lo, hi) - lo``, so there is no intensity step between acquired and
        reconstructed slices.  Because the segmenter z-scores each channel over its own
        nonzero voxels, this map is equivalent to ``exact_inverse`` inside the brain and
        differs only in how a near-zero background is represented.

    Returns an audit dict.
    """
    import nibabel as nib
    recon = np.asarray(recon01, dtype=np.float32)
    img = nib.load(t2f_path)
    raw = np.asarray(img.dataobj, dtype=np.float32)
    lo, hi = float(prep["lo"]), float(prep["hi"])
    ds, Dc = int(prep["depth_start"]), int(prep["depth"])
    assert recon.shape == (IN_PLANE, IN_PLANE, Dc), f"bad recon shape {recon.shape}"
    assert raw.shape == tuple(prep["shape_raw"]), "raw shape drift"

    if mode == "exact_inverse":
        inv = np.where(recon > 0.0, recon * (hi - lo) + lo, 0.0).astype(np.float32)
        base = raw
    elif mode == "zero_anchored":
        inv = (recon * (hi - lo)).astype(np.float32)
        base = (np.clip(raw, lo, hi) - lo).astype(np.float32)
    else:
        raise ValueError(f"unknown restoration mode {mode!r}")
    out = base.copy()
    out[:, :, ds:ds + Dc] = inv
    obs_orig = [int(z) + ds for z in ret] if hardcopy else []
    # intensity-space round-trip cost on the acquired slices (clip + zero-background);
    # identical for every method, hence NOT a method diagnostic -- see
    # acquired_slice_agreement01() for the method diagnostic.
    roundtrip_maxdiff = (float(np.abs(out[:, :, obs_orig] - base[:, :, obs_orig]).max())
                         if obs_orig else float("nan"))
    for oz in obs_orig:
        out[:, :, oz] = base[:, :, oz]
    bg = base <= 0.0
    n_bg = int(bg.sum())

    hdr = img.header.copy()
    hdr.set_data_dtype(np.float32)
    new = nib.Nifti1Image(out, img.affine, hdr)
    new.set_qform(img.affine, code=int(img.header["qform_code"]))
    new.set_sform(img.affine, code=int(img.header["sform_code"]))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = str(out_path) + ".tmp.nii.gz"
    nib.save(new, tmp)
    os.replace(tmp, out_path)
    return dict(output_path=str(out_path), mode=mode, lo=lo, hi=hi, depth_start=ds,
                depth=Dc, hardcopy=bool(hardcopy), n_observed=len(obs_orig),
                # background-haze diagnostic: how much of the air surrounding the head
                # the restored volume fills with nonzero signal, and at what level.
                # The segmenter z-scores each channel over its NONZERO voxels, so this
                # directly changes the FLAIR channel's normalisation.
                bg_nonzero_frac=(float((out[bg] > 0).sum()) / n_bg) if n_bg else float("nan"),
                bg_mean_intensity=(float(out[bg].mean()) if n_bg else float("nan")),
                brain_mean_intensity=float(out[~bg].mean()) if n_bg < out.size else float("nan"),
                observed_original=obs_orig,
                roundtrip_maxdiff_acquired=roundtrip_maxdiff,
                contains="original acquired slices + reconstructed missing slices"
                         if hardcopy else "round-trip of every in-crop slice")


def check_hardcopy(restored_path, t2f_path, prep, ret, mode="exact_inverse"):
    """Assert the acquired slices in the restored NIfTI are bit-equal to the acquisition
    (on that mode's intensity scale)."""
    import nibabel as nib
    raw = np.asarray(nib.load(t2f_path).dataobj, dtype=np.float32)
    if mode == "zero_anchored":
        raw = (np.clip(raw, float(prep["lo"]), float(prep["hi"])) - float(prep["lo"])).astype(np.float32)
    rr = np.asarray(nib.load(restored_path).dataobj, dtype=np.float32)
    ds = int(prep["depth_start"])
    obs = [int(z) + ds for z in ret]
    d = float(np.abs(rr[:, :, obs] - raw[:, :, obs]).max()) if obs else 0.0
    return dict(max_abs_diff=d, passed=bool(d == 0.0), n_observed=len(obs))


# ------------------------------------------------------- reconstructors ------ #
class Reconstructors:
    """Lazily-built, frozen reconstruction models.  One instance per process.

    Every model is loaded from the checkpoint SELECTED BY THE RECONSTRUCTION
    EXPERIMENT (`selected_*.json`), never re-selected here.
    """

    def __init__(self, device="cuda"):
        import torch
        from omegaconf import OmegaConf
        from comparisons import protocol as P
        self.torch = torch
        self.P = P
        self.device = device
        self.cfg = OmegaConf.load(CONFIG)
        self._cache = {}
        self.selection = {}

    # -- IR3 (the IR3C reconstruction model, full budget) --------------------- #
    def _ir3(self):
        if "IR3" not in self._cache:
            import pandas as pd
            import image_residual as IR
            torch = self.torch
            ir3_run = os.path.join(PROJECT, str(self.cfg.ir3_run))
            per = pd.read_csv(os.path.join(ir3_run, "validation_metrics_per_checkpoint.csv"))
            _, sel = self.P.select_checkpoint(per.to_dict("records"))
            ckp = os.path.join(ir3_run, sel["selected_path"])
            ck = torch.load(ckp, map_location="cpu", weights_only=False)
            m = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(self.device)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._cache["IR3"] = m
            self.selection["IR3"] = dict(sel, checkpoint=ckp, sha256=sha256_file(ckp),
                                         source_run=os.path.relpath(ir3_run, PROJECT))
        return self._cache["IR3"]

    def _arssr(self):
        if "ArSSR" not in self._cache:
            from comparisons import arssr_adapter as AR
            torch = self.torch
            sel = json.load(open(os.path.join(RECON_RUN, "selected_arssr.json")))
            ckp = os.path.join(RECON_RUN, sel["selected_path"])
            ck = torch.load(ckp, map_location="cpu", weights_only=False)
            c = self.cfg.arssr
            net = AR.build_model(self.device, str(c.encoder_name), int(c.feature_dim),
                                 int(c.decoder_depth), int(c.decoder_width))
            net.load_state_dict(ck["state_dict"])
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            from omegaconf import OmegaConf
            self._cache["ArSSR"] = (net, OmegaConf.to_container(c.inference))
            self.selection["ArSSR"] = dict(sel, checkpoint=ckp, sha256=sha256_file(ckp),
                                           source_run=os.path.relpath(RECON_RUN, PROJECT))
        return self._cache["ArSSR"]

    def _i3net(self, R):
        key = f"I3Net_x{R}"
        if key not in self._cache:
            from comparisons import i3net_adapter as I3
            torch = self.torch
            sel = json.load(open(os.path.join(RECON_RUN, f"selected_i3net_x{R}.json")))
            ckp = os.path.join(RECON_RUN, sel["selected_path"])
            ck = torch.load(ckp, map_location="cpu", weights_only=False)
            m, _ = I3.build_model(int(R), int(self.cfg.i3net.lr_slice_patch), self.device)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._cache[key] = m
            self.selection[key] = dict(sel, checkpoint=ckp, sha256=sha256_file(ckp),
                                       source_run=os.path.relpath(RECON_RUN, PROJECT))
        return self._cache[key]

    # -- the one call every method goes through ------------------------------- #
    def reconstruct(self, method, gt01, ret, R):
        """(240,240,153) float32 in [0,1] -> reconstruction, identical call path to
        `run_ir3c.py`'s test stages."""
        P = self.P
        if method in ("nearest", "linear", "cubic", "bicubic"):
            return P.interpolate_baseline(gt01, ret, method, DEPTH)
        if method == "IR3":
            import ir2_components as C2
            return C2.reconstruct_ir2(self._ir3(), gt01, ret, DEPTH, self.device)[0]
        if method == "ArSSR":
            from comparisons import arssr_adapter as AR
            net, inf = self._arssr()
            return AR.reconstruct(net, gt01, ret, DEPTH, self.device, **inf)
        if method == "I3Net":
            from comparisons import i3net_adapter as I3
            return I3.reconstruct(self._i3net(int(R)), gt01, ret, int(R), DEPTH,
                                  self.device, int(self.cfg.i3net.lr_slice_patch))
        raise KeyError(method)


# ------------------------------------------------------------- segmenter ----- #
def build_segmenter(device="cuda:0"):
    from brats_ssa_downstream.monai_segmenter import (MonaiBratsFixedSegmenter,
                                                      load_inference_cfg)
    cfg = load_inference_cfg(BUNDLE)
    seg = MonaiBratsFixedSegmenter(BUNDLE, MODEL_PT, cfg, device=device,
                                   amp=bool(cfg.get("amp", True)))
    return seg, cfg


def segment(seg, subject, t2f_path):
    """Frozen four-modal inference.  ONLY the FLAIR channel varies across methods."""
    f = modality_paths(subject)
    from brats_ssa_downstream import segmentation_postprocessing as SP
    prob, meta = seg.predict_probabilities(f["t1c"], f["t1n"], f["t2w"], t2f_path)
    raw = SP.probabilities_to_raw_masks(prob, threshold=0.5)
    final = SP.apply_nesting_closure(raw)
    audit = SP.audit_closure(raw, final)
    return final, raw, audit, meta
