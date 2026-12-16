"""
ir3c_oaizib/protocol_oaizib.py
==============================
THE SINGLE SOURCE OF TRUTH FOR `IR3C_OAIZIB_09Sept`.

It is a thin OAIZIB-geometry adapter around the IR3C protocol. Everything that defines a
*result* -- normalisation recipe, mask generator, mask family seeds, metric
implementations, interpolation baselines (including bicubic), checkpoint-selection rule,
seeding -- is IMPORTED from the IR3C modules and used unchanged. The only things defined
here are the OAIZIB-specific *interface* facts that the IR3C modules take as parameters
anyway, plus the one genuinely new OAIZIB decision: the in-plane sampling pipeline.

    depth 153 -> 160            (OAIZIB volumes have 160 through-plane slices)
    in-plane 240 -> 384 or 192  (native, or the exact 2x in-plane decimation; see below)
    through-plane axis 2 -> 0   (the R-L / slice-select axis is array axis 0)
    BraTS subject list -> the OAIZIB official imagesTr / imagesTs lists

Nothing under `comparisons/`, `image_residual/`, `ir2_*`, `ir1_audit_common.py`,
`nonuniform_method_adapter.py`, `ir3c_oai/`, `ir3c_ixi/`, `OAIZIB_dataset/` or any
`runs/brats_*` / `runs/IR3C_OAI_08Sept` / `runs/IR3C_IXItiny_08Sept` directory is written
to or modified.

WHY array axis 0 is the reconstruction axis
-------------------------------------------
OAIZIB is OAI 3D-DESS knee MRI. The affine is real (axcodes RAS, one geometry for the
whole cohort) and gives spacing 0.700 x 0.3646 x 0.3646 mm on a 160 x 384 x 384 grid, so
array axis 0 is R-L. For a knee scanned in the OAI DESS protocol that axis is the
SAGITTAL slice-select direction: it is the physically acquired slice axis, it is the
coarsest-sampled axis (0.700 mm against 0.3646 mm in plane) and it carries the largest
mean adjacent-slice difference of the three (measured in the audit). Decimating it is
therefore literally "drop acquired sagittal slices and reconstruct them", which is the
same PHYSICAL problem IR3C solves on BraTS. The anatomical direction differs from BraTS's
(there the decimated axis is superior-inferior); the physical role -- slice-select axis --
is the same, and that is what the task is defined by. The choice is made from cohort
geometry and the acquisition protocol alone and never looks at a model score.

THE IN-PLANE PIPELINE (the one new decision; see §7/§10/§11 of the specification)
--------------------------------------------------------------------------------
IR3C was trained on BraTS at 1 x 1 x 1 mm ISOTROPIC and simulates anisotropy by
decimating one axis. OAIZIB's native grid is 0.3646 mm in plane against 0.700 mm
through-plane -- in-plane sampling is 1.92x finer than through-plane BEFORE any
decimation. That is a real geometric domain shift, and it is exactly the kind of
mismatch this experiment was set up to test.

Two pipelines are therefore defined, and the choice between them is made on the
VALIDATION split only, before any test metric is computed (`prep_probe.py`):

  A_native : the raw grid. 384 x 384 x 160 at 0.3646 x 0.3646 x 0.700 mm.
             No resampling of any kind.
  B_iso192 : an EXACT 2 x 2 in-plane block mean (a decimation by an integer factor, not
             an interpolation onto a new grid), giving 192 x 192 x 160 at
             0.7292 x 0.7292 x 0.700 mm -- near-isotropic (through/in-plane ratio 0.96), i.e. the
             regime IR3C was trained in.

CRITICAL, and stated here because it is the single most important preprocessing fact of
this experiment: NEITHER pipeline touches the through-plane axis. No interpolation, no
resampling and no reslicing is ever applied along array axis 0. The 160 acquired slice
positions are the 160 slice positions of the scanner, the dense reconstruction target is
the acquired data itself, and the sparse input is a strict subset of it. Pipeline B
changes only how finely each of those 160 slices is sampled WITHIN its own plane.

The ONE function that is re-stated rather than imported is `evaluate_volume`: the IR3C
version (`comparisons.protocol.evaluate_volume`) begins with

    assert pred.shape == gt.shape == (240, 240, D)

which is a BraTS in-plane assertion, not a metric definition. The body below is the IR3C
body verbatim with that single assertion relaxed to "pred and gt agree and are 3-D"; the
metrics themselves still come from `ir1_audit_common.volume_metrics` with the identical
arguments and the identical SSIM variants, so IR3C, IR3C_OAI_08Sept, IR3C_IXItiny_08Sept
and IR3C_OAIZIB_09Sept numbers are produced by bit-identical metric code. This is the same
single relaxation the OAI and IXI adapters make.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

from comparisons import protocol as P              # noqa: E402  IR3C source of truth
import ir1_audit_common as AC                      # noqa: E402  metric implementations
import image_residual as IR                        # noqa: E402
import nonuniform_method_adapter as A              # noqa: E402  bicubic lives here

# The run identity. Overridable ONLY through the environment so that a second,
# fully isolated budget of the same experiment (IR3C_OAIZIB_09Sept_fulltrain) can be
# executed by the identical code path without touching the first run's artefacts.
# Unset -> the original run id, so every existing command behaves exactly as before.
RUN_ID = os.environ.get("IR3C_OAIZIB_RUN_ID", "IR3C_OAIZIB_09Sept")
BASE_RUN_ID = "IR3C_OAIZIB_09Sept"
DAY = "09Sept"

# --------------------------------------------------------------------------- #
#  OAIZIB geometry (verified over all 507 volumes in the dataset audit)
# --------------------------------------------------------------------------- #
OAIZIB_ROOT = "/path/to/IR3C/OAIZIB_dataset"    # READ-ONLY source data
TRAIN_GLOB = os.path.join(OAIZIB_ROOT, "imagesTr", "*.nii.gz")
TEST_GLOB = os.path.join(OAIZIB_ROOT, "imagesTs", "*.nii.gz")
KNEE_SIDE_CSV = os.path.join(OAIZIB_ROOT, "info", "kneeSideInfo.csv")

RAW_SHAPE = (160, 384, 384)          # every one of the 507 volumes; no variation
SPACING_MM = (0.7, 0.3646, 0.3646)   # every one of the 507 volumes; anisotropic
AXCODES = "RAS"                      # one identical affine family across the cohort
THROUGH_PLANE_AXIS = 0               # = R-L = the DESS sagittal slice-select axis
DEPTH = 160                          # slices along the through-plane axis; no depth crop
THROUGH_PLANE_SPACING_MM = 0.7
NATIVE_IN_PLANE_MM = 0.3646

# The two candidate in-plane pipelines (§12). `ds` is an exact integer block-mean factor.
PIPELINES = {
    "A_native": dict(ds=1, in_plane=(384, 384),
                     in_plane_mm=round(NATIVE_IN_PLANE_MM, 4),
                     anisotropy=round(THROUGH_PLANE_SPACING_MM / NATIVE_IN_PLANE_MM, 3),
                     description=("the raw acquisition grid, 384 x 384 x 160 at "
                                  "0.3646 x 0.3646 x 0.700 mm. No resampling at all.")),
    "B_iso192": dict(ds=2, in_plane=(192, 192),
                     in_plane_mm=round(NATIVE_IN_PLANE_MM * 2, 4),
                     anisotropy=round(THROUGH_PLANE_SPACING_MM / (NATIVE_IN_PLANE_MM * 2),
                                      3),
                     description=("exact 2 x 2 in-plane block mean, 192 x 192 x 160 at "
                                  "0.7292 x 0.7292 x 0.700 mm -- near-isotropic (0.96), "
                                  "the sampling regime IR3C was trained in. The "
                                  "through-plane axis is untouched.")),
}
DEFAULT_PIPELINE = "A_native"     # the conservative default; overridden by the frozen
                                  # validation-only selection once it exists
_ACTIVE = {"pipeline": DEFAULT_PIPELINE}

# inherited from IR3C unchanged
P_LO, P_HI = P.P_LO, P.P_HI                       # 1.0, 99.5
PEAK = P.PEAK                                     # 1.0
AUTH_SSIM = P.AUTH_SSIM                           # "A_fullslice_current"
SSIM_VARIANTS = P.SSIM_VARIANTS
METRIC_ORDER = P.METRIC_ORDER
METRIC_LABELS = P.METRIC_LABELS
METRIC_HIGHER_IS_BETTER = P.METRIC_HIGHER_IS_BETTER
FAMILIES = P.FAMILIES                             # U0..U6
STRIDES_IN_DIST = P.STRIDES_IN_DIST               # [2, 4, 8]
STRIDES_TEST = P.STRIDES_TEST                     # [2, 4, 8, 16]  (16 = OOD)

# the IR3C source model
IR3_RUN = P.IR3_RUN
RUN_DIR = os.path.join(PROJECT, "runs", RUN_ID)

seed_everything = P.seed_everything
worker_init_fn = P.worker_init_fn
select_checkpoint = P.select_checkpoint
EarlyStopper = P.EarlyStopper
environment_manifest = P.environment_manifest
sha_file = P.sha_file


# --------------------------------------------------------------------------- #
#  the active preprocessing pipeline
# --------------------------------------------------------------------------- #
def set_pipeline(name):
    """Set the in-plane pipeline for this process. Every stage calls this exactly once,
    from the frozen selection file, so training, validation, test, zero-shot, fine-tuned
    and all four classical baselines see byte-identical preprocessing (§8, §31)."""
    if name not in PIPELINES:
        raise ValueError(f"unknown pipeline {name!r}; choose from {sorted(PIPELINES)}")
    _ACTIVE["pipeline"] = name
    return name


def active_pipeline():
    return _ACTIVE["pipeline"]


def pipeline_spec(name=None):
    return dict(PIPELINES[name or _ACTIVE["pipeline"]], name=(name or _ACTIVE["pipeline"]))


def in_plane(name=None):
    return tuple(PIPELINES[name or _ACTIVE["pipeline"]]["in_plane"])


def selection_path(run_dir):
    return os.path.join(run_dir, f"{RUN_ID}_preprocessing_selection.json")


def load_selected_pipeline(run_dir, required=False):
    """Read the frozen validation-only preprocessing choice and activate it."""
    p = selection_path(run_dir)
    if not os.path.exists(p):
        if required:
            raise SystemExit(f"[protocol] {os.path.basename(p)} missing: run "
                             "--stages prepprobe first (the preprocessing pipeline must "
                             "be frozen on VALIDATION before any test metric, §12)")
        return set_pipeline(DEFAULT_PIPELINE)
    return set_pipeline(json.load(open(p))["selected_pipeline"])


# --------------------------------------------------------------------------- #
#  subjects, knee side, and the official OAIZIB split
# --------------------------------------------------------------------------- #
def subject_of(path):
    """`oaizib_001_0000.nii.gz` -> `oaizib_001`."""
    b = os.path.basename(path)
    return b[: -len("_0000.nii.gz")] if b.endswith("_0000.nii.gz") else b.split(".")[0]


def official_split_of(path):
    """`imagesTr` or `imagesTs`, from the directory the file actually lives in."""
    return os.path.basename(os.path.dirname(path))


def knee_sides():
    """{subject_id: 'left'|'right'} from `info/kneeSideInfo.csv`.

    This is acquisition metadata, not a segmentation label: §9 forbids deriving knee side
    from the tissue masks, and this file is the dataset's own record.
    """
    out = {}
    with open(KNEE_SIDE_CSV, encoding="utf-8-sig") as fh:
        for row in csv.reader(fh):
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip().replace(".nii.gz", "")] = row[1].strip().lower()
    return out


def train_pool():
    """Every official OAIZIB training image, sorted. One volume per subject."""
    files = sorted(glob.glob(TRAIN_GLOB))
    if not files:
        raise FileNotFoundError(f"no OAIZIB images under {OAIZIB_ROOT}/imagesTr")
    return files


def test_pool():
    """Every official OAIZIB test image, sorted. Held out in full."""
    files = sorted(glob.glob(TEST_GLOB))
    if not files:
        raise FileNotFoundError(f"no OAIZIB images under {OAIZIB_ROOT}/imagesTs")
    return files


def all_subjects():
    return train_pool() + test_pool()


def make_splits(n_val, n_train=None, seed=42):
    """Deterministic SUBJECT-LEVEL split that PRESERVES the official OAIZIB test set (§4).

    TEST  = the whole of `imagesTs` (103 volumes), untouched.
    VAL   = `n_val` volumes drawn from `imagesTr` by a fixed-seed permutation.
    TRAIN = the remaining `imagesTr` volumes (all of them unless `n_train` trims the list).

    One subject == one image file == one volume, so a subject-level split is also a
    volume-level split and no slice of a subject can appear in two splits. The official
    train/test lists are already disjoint at the OAI SubjectID level (verified in the
    audit), so no subject can leak between fine-tuning and testing.
    """
    tr, ts = train_pool(), test_pool()
    rng = np.random.RandomState(int(seed))
    order = rng.permutation(len(tr))
    take = [tr[i] for i in order]
    val = sorted(take[: int(n_val)])
    train = sorted(take[int(n_val):])
    if n_train is not None:
        train = train[: int(n_train)]
    out = dict(train=train, val=val, test=sorted(ts))
    sets = {k: set(subject_of(p) for p in v) for k, v in out.items()}
    assert not (sets["train"] & sets["val"]), "train/val overlap"
    assert not (sets["train"] & sets["test"]), "train/test overlap"
    assert not (sets["val"] & sets["test"]), "val/test overlap"
    return out


def freeze_splits(run_dir, n_val, n_train=None, seed=42):
    """Write `oaizib_splits_IR3C_OAIZIB_09Sept.json` with the exact IDs (§18)."""
    sp = make_splits(n_val, n_train, seed)
    sides = knee_sides()
    payload = {}
    for k, v in sp.items():
        subs = [subject_of(p) for p in v]
        side_counts = {}
        for s in subs:
            side_counts[sides.get(s, "UNKNOWN")] = side_counts.get(sides.get(s,
                                                                             "UNKNOWN"), 0) + 1
        payload[k] = dict(n=len(v),
                          official_source=sorted({official_split_of(p) for p in v}),
                          knee_sides=dict(sorted(side_counts.items())),
                          subjects=subs,
                          files=[os.path.relpath(p, PROJECT) for p in v])
    payload["_meta"] = dict(
        run_id=RUN_ID, dataset_root=OAIZIB_ROOT,
        n_available=len(train_pool()) + len(test_pool()),
        n_official_train=len(train_pool()), n_official_test=len(test_pool()),
        seed=int(seed), unit="subject (== one image file == one volume)",
        official_test_preserved=True,
        strategy=("TEST = the whole official imagesTs, never reshuffled. VAL = a "
                  "fixed-seed RandomState(seed).permutation of the sorted imagesTr list, "
                  "first n_val entries. TRAIN = the remaining imagesTr volumes."),
        disjointness_verified=True,
        frozen_before_any_test_metric=True,
        segmentation_labels_used=False)
    path = os.path.join(run_dir, f"oaizib_splits_{RUN_ID}.json")
    json.dump(payload, open(path, "w"), indent=2)
    return path, sp


def load_splits(run_dir):
    p = json.load(open(os.path.join(run_dir, f"oaizib_splits_{RUN_ID}.json")))
    return {k: [os.path.join(PROJECT, f) for f in p[k]["files"]]
            for k in ("train", "val", "test")}


# --------------------------------------------------------------------------- #
#  masks -- IR3C generator, IR3C family seeds, OAIZIB depth
# --------------------------------------------------------------------------- #
def family_seeds():
    """The frozen IR3C/IR3 per-family mask seeds, read-only. Reused verbatim so the
    OAIZIB mask families are the same deterministic construction as the BraTS ones."""
    return P.family_seeds()


def build_mask(R, family, fs=None, D=DEPTH):
    """`comparisons.protocol.build_mask` at OAIZIB depth. No new mask code."""
    return P.build_mask(int(D), int(R), family, fs)


def eval_grid(strides=None, families=None, D=DEPTH):
    """The frozen (R, family, retained) grid, identical for every method."""
    fs = family_seeds()
    return ([(int(R), fam, build_mask(R, fam, fs, D))
             for R in (strides or STRIDES_TEST) for fam in (families or FAMILIES)], fs)


def freeze_masks(run_dir, split_name, strides, families=None, D=DEPTH):
    """Persist the evaluation masks for one split to
    `oaizib_{split}_masks_IR3C_OAIZIB_09Sept.npz` plus a human-readable manifest (§21)."""
    grid, fs = eval_grid(strides, families, D)
    arrays, rows = {}, []
    for R, fam, ret in grid:
        key = f"R{R}_{fam}"
        arrays[key] = np.asarray(ret, dtype=np.int32)
        gaps = np.diff(np.asarray(ret))
        rows.append(dict(key=key, R=int(R), family=fam, D=int(D), K=len(ret),
                         seed=(0 if fam == "U0" else int(fs[fam])),
                         max_gap=int(gaps.max()), min_gap=int(gaps.min()),
                         max_gap_mm=round(float(gaps.max()) * THROUGH_PLANE_SPACING_MM, 2),
                         exactly_uniform=bool(len(set(gaps.tolist())) == 1),
                         sha256=AC.sha_idx(ret)))
    npz = os.path.join(run_dir, f"oaizib_{split_name}_masks_{RUN_ID}.npz")
    np.savez_compressed(npz, **arrays)
    json.dump(dict(run_id=RUN_ID, split=split_name, depth=int(D), family_seed=fs,
                   n_masks=len(rows), masks=rows,
                   through_plane_spacing_mm=THROUGH_PLANE_SPACING_MM,
                   note=("One mask per (R, family); shared by EVERY subject and EVERY "
                         "method (IR3C-OAIZIB, IR3C zero-shot, nearest, linear, cubic, "
                         "bicubic). Pure function of (D, family, R, seed); never sees "
                         "image intensity and never sees a segmentation label. Frozen "
                         "before any test metric is computed. Indices address the NATIVE "
                         "acquired slice positions of the scanner: no interpolation is "
                         "ever applied along this axis.")),
              open(os.path.join(run_dir,
                                f"oaizib_{split_name}_masks_manifest_{RUN_ID}.json"),
                   "w"), indent=2)
    return npz, rows


def load_frozen_masks(run_dir, split_name):
    z = np.load(os.path.join(run_dir, f"oaizib_{split_name}_masks_{RUN_ID}.npz"))
    return {k: [int(v) for v in z[k]] for k in z.files}


def missing_of(ret, D=DEPTH):
    return IR.masks.missing_of(ret, D)


# --------------------------------------------------------------------------- #
#  preprocessing -- the IR3C recipe, OAIZIB axis/depth, one in-plane decision
# --------------------------------------------------------------------------- #
def block_mean_in_plane(vol_hw_d, ds):
    """Exact `ds x ds` in-plane block mean. `ds == 1` returns the array unchanged.

    This is an integer-factor DECIMATION of the two IN-PLANE axes and nothing else. It
    never touches array axis 2 of the (H, W, D) layout -- the reconstruction axis -- so it
    cannot create, move or blend a through-plane slice. Every output slice k is a function
    of input slice k alone.
    """
    ds = int(ds)
    if ds == 1:
        return np.asarray(vol_hw_d, np.float32)
    H, W, D = vol_hw_d.shape
    if H % ds or W % ds:
        raise ValueError(f"in-plane extent {(H, W)} not divisible by {ds}")
    v = np.asarray(vol_hw_d, np.float32).reshape(H // ds, ds, W // ds, ds, D)
    return v.mean(axis=(1, 3), dtype=np.float32).astype(np.float32)


def prepare(files, D=DEPTH, pipeline=None):
    """IR3C preprocessing (`brats_preprocessing_fidelity.prepare_volume`) called with the
    OAIZIB through-plane axis and depth, followed by the selected in-plane pipeline.

    The intensity FUNCTION is IR3C's, unchanged and identical for both pipelines: a robust
    1.0/99.5 percentile window over the non-zero foreground of the RAW volume, clipped once
    and mapped once to [0,1]; then a central depth crop (a no-op at depth == 160); then the
    through-plane axis is moved to position 2. `target=384` makes the (unused) per-slice
    pad field a no-op instead of raising -- `pad_hw_to` refuses to resize and would
    otherwise reject a 384-wide slice against its BraTS default of 256.

    The in-plane pipeline is applied LAST, on the already-normalised [0,1] array, so the
    intensity window and the resulting scale are bit-identical between pipelines A and B
    and the only difference between them is in-plane sampling density.

    No reorientation is applied (the cohort has one consistent RAS geometry), no
    through-plane resampling is applied, and no crop is applied.
    """
    from ldm.data.brats_preprocessing_fidelity import prepare_volume
    spec = pipeline_spec(pipeline)
    sides = knee_sides()
    preps = []
    for f in files:
        p = prepare_volume(f, p_lo=P_LO, p_hi=P_HI, axis=THROUGH_PLANE_AXIS, depth=int(D),
                           target=384)
        p["vol01"] = block_mean_in_plane(p["vol01"], spec["ds"])
        p["subject"] = subject_of(f)
        p["knee_side"] = sides.get(subject_of(f), "UNKNOWN")
        p["official_split"] = official_split_of(f)
        p["pipeline"] = spec["name"]
        p["in_plane_mm"] = spec["in_plane_mm"]
        p["path"] = f
        preps.append(p)
    return preps


def prepare_one(path, D=DEPTH, pipeline=None):
    return prepare([path], D, pipeline)[0]


# --------------------------------------------------------------------------- #
#  the ONE evaluator (§32) -- IR3C body, in-plane assertion relaxed
# --------------------------------------------------------------------------- #
def evaluate_volume(pred_hw_d, gt_hw_d, ret, D=DEPTH, region="missing"):
    """Score one reconstruction. Identical to `comparisons.protocol.evaluate_volume`
    except that the (240, 240, D) shape assertion is replaced by a shape-agreement check.

    region : "missing" -> score ONLY the reconstructed slices (primary, §34)
             "whole"   -> score every slice of the volume (secondary, own table)
    """
    pred_hw_d = np.asarray(pred_hw_d, np.float32)
    gt_hw_d = np.asarray(gt_hw_d, np.float32)
    assert pred_hw_d.shape == gt_hw_d.shape and pred_hw_d.ndim == 3, \
        f"shape mismatch {pred_hw_d.shape} vs {gt_hw_d.shape}"
    assert pred_hw_d.shape[2] == int(D), f"depth {pred_hw_d.shape[2]} != {D}"
    miss = missing_of(ret, D)
    idx = miss if region == "missing" else list(range(int(D)))
    m = AC.volume_metrics(pred_hw_d, gt_hw_d, idx, with_ssim=True, variants=SSIM_VARIANTS)
    md = np.asarray(sorted(int(i) for i in idx), dtype=int)
    bg = gt_hw_d[:, :, md] <= 0.0
    m["bg_haze"] = float(pred_hw_d[:, :, md][bg].mean()) if bg.sum() else float("nan")
    m["region"] = region
    m["n_scored_slices"] = int(md.size)
    return m


# --------------------------------------------------------------------------- #
#  classical baselines -- REUSED, not reimplemented (§29, §30)
# --------------------------------------------------------------------------- #
def interpolate_baseline(gt_hw_d, ret, kind, D=DEPTH):
    """Delegates straight to `comparisons.protocol.interpolate_baseline`, which is the
    IR3C implementation:

        linear   -> image_residual.inputs.linear_interp_volume
        nearest  -> nonuniform_method_adapter.interpolate_nu(..., "nearest")
        cubic    -> nonuniform_method_adapter.interpolate_nu(..., "cubic")   (global spline)
        bicubic  -> nonuniform_method_adapter.interpolate_nu(..., "bicubic")
                    -> nonuniform_method_adapter.bicubic_z(vol, ret, miss, a=-0.5)

    Every one of these is depth- and in-plane-agnostic, so the OAIZIB call needs no new
    code and no changed parameter: only `D` differs, and `D` was already an argument.
    """
    return P.interpolate_baseline(np.asarray(gt_hw_d, np.float32), ret, kind, int(D))


BASELINES = ["nearest", "linear", "cubic", "bicubic"]


def leakage_probe(gt_hw_d, ret, D=DEPTH, seed=0):
    return P.leakage_probe(gt_hw_d, ret, int(D), seed)


# --------------------------------------------------------------------------- #
#  the IR3C source model  (READ-ONLY; never written, never overwritten)
# --------------------------------------------------------------------------- #
def load_ir3c_source_model(device="cuda", step_cap=None):
    """Load the IR3C reconstruction model exactly as `run_ir3c.py:_load_ir3`,
    `ir3c_oai.protocol_oai.load_ir3c_source_model` and
    `ir3c_ixi.protocol_ixi.load_ir3c_source_model` do.

    `step_cap=None` reproduces IR3C's `IR3_full` selection: the checkpoint chosen by the
    SHARED IR3C rule (max macro brain-masked validation PSNR on the BraTS validation
    matrix, subject to the SSIM guardrail) over ALL of IR3's checkpoints. That is the
    checkpoint IR3C reports as its reconstruction model, and it is selected on BraTS
    validation data only -- no OAIZIB data of any kind is involved (§17).
    """
    import pandas as pd
    import torch
    per = pd.read_csv(os.path.join(IR3_RUN, "validation_metrics_per_checkpoint.csv"))
    if step_cap is not None:
        per = per[per.step <= int(step_cap)]
    _, sel = P.select_checkpoint(per.to_dict("records"))
    ckpt_path = os.path.join(IR3_RUN, sel["selected_path"])
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = IR.model.build_ir1(ck["residual_scale"], arch=ck.get("arch")).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    sel["selected_abs_path"] = ckpt_path
    sel["selected_sha256"] = AC.sha_file(ckpt_path)
    sel["source_run"] = os.path.relpath(IR3_RUN, PROJECT)
    return model, sel, ck


def reconstruct(model, gt_hw_d, ret, D=DEPTH, device="cuda"):
    """IR3C inference, unchanged: `ir2_components.reconstruct_ir2`.

    Bounded tanh residual on the linear interpolant, masked to missing slices, clipped to
    [0,1], acquired slices hard-copied bit-exactly. The forward pass replicate-pads the
    volume to a multiple of 8 and crops back; at 384 x 384 x 160 and 192 x 192 x 160 every
    extent is already a multiple of 8, so the padding is a no-op for OAIZIB.
    """
    import ir2_components as C2
    return C2.reconstruct_ir2(model, np.asarray(gt_hw_d, np.float32), ret, int(D), device)[0]
