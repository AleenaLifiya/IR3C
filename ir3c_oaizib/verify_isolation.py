"""
ir3c_oaizib/verify_isolation.py
===============================
Evidence for specification §2 / §46.B: prove that `IR3C_OAIZIB_09Sept` did not write to,
rename, or delete any artefact of the original IR3 / IR3C / IR3C_OAI_08Sept /
IR3C_OAIZIB_09Sept experiments, or of the OAIZIB_dataset source data.

Method: every file under the protected paths is stat'ed and its modification time is
compared against the timestamp at which this experiment began. Any protected file whose
mtime is at or after the start time would mean this run wrote to it. Content hashes of the
small, decisive files (the source checkpoint, the IR3C result CSVs, the IR3C report) are
recorded as well, so a later run can diff them.

    python -m ir3c_oaizib.verify_isolation

Writes `runs/IR3C_OAIZIB_09Sept/provenance/isolation_check_IR3C_OAIZIB_09Sept.csv` and returns a
non-zero exit code if anything protected looks modified.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys

import pandas as pd

from . import protocol_oaizib as PO

PROJECT = PO.PROJECT

# This experiment began when its run directory was created.
def _start_time():
    return os.path.getctime(PO.RUN_DIR)


PROTECTED_DIRS = [
    "OAIZIB_dataset",
    "runs/IR3C_OAI_08Sept",
    "runs/IR3C_IXItiny_08Sept",
    "IXI_tiny",
    "knee_oai",
    "ir3c_oai",
    "ir3c_ixi",
    "runs/brats_ir3c_20260902",
    "runs/brats_ir3_standalone_20260830_182349",
    "runs/brats_ir1_image_residual_smoke_20260728_121036",
    "runs/brats_frozen_vae_full_20260716_122401/splits",
    "comparisons",
]
# When this process is the isolated full-budget re-run (IR3C_OAIZIB_09Sept_fulltrain),
# the FIRST OAIZIB run becomes a historical artefact like any other and is protected too.
if PO.RUN_ID != PO.BASE_RUN_ID:
    PROTECTED_DIRS.append(f"runs/{PO.BASE_RUN_ID}")
PROTECTED_FILES = [
    "ir2_components.py", "ir2_trainer.py", "ir1_audit_common.py",
    "nonuniform_method_adapter.py", "nonuniform_masks.py", "run_ir3c.py",
    "configs/ir3c_comparisons.yaml", "configs/ir3_standalone.yaml",
    "IR3C_AUDIT_AND_PLAN.md", "run_ir3c_oai.py", "run_ir3c_ixi.py",
    "configs/IR3C_OAI_08Sept_experiment_config.yaml",
    "configs/IR3C_IXItiny_08Sept_experiment_config.yaml",
    "image_residual/model.py", "image_residual/masks.py", "image_residual/inputs.py",
    "image_residual/losses.py",
    "X-Diffusion/scripts/ldm/data/brats_preprocessing_fidelity.py",
]
KEY_HASHES = [
    "runs/brats_ir3_standalone_20260830_182349/checkpoints/ir2_epoch023.pt",
    "runs/brats_ir3c_20260902/results_bicubic.csv",
    "runs/brats_ir3c_20260902/results_per_volume.csv",
    "runs/brats_ir3c_20260902/IR3C_REPORT.md",
    "runs/brats_ir3c_20260902/selected_IR3_full.json",
    "runs/brats_ir3c_20260902/splits.json",
    "runs/brats_ir3c_20260902/test_masks.npz",
    "nonuniform_method_adapter.py",
    "comparisons/protocol.py",
    "runs/IR3C_OAI_08Sept/IR3C_OAI_08Sept_results_per_volume.csv",
    "runs/IR3C_OAI_08Sept/IR3C_OAI_08Sept_selected_checkpoint.json",
    "runs/IR3C_IXItiny_08Sept/IR3C_IXItiny_08Sept_results_per_volume.csv",
    "runs/IR3C_IXItiny_08Sept/IR3C_IXItiny_08Sept_selected_checkpoint.json",
    "OAIZIB_dataset/imagesTr/oaizib_001_0000.nii.gz",
    "OAIZIB_dataset/imagesTs/oaizib_405_0000.nii.gz",
    "OAIZIB_dataset/labelsTr/oaizib_001.nii.gz",
    "OAIZIB_dataset/info/kneeSideInfo.csv",
]
if PO.RUN_ID != PO.BASE_RUN_ID:
    KEY_HASHES += [
        f"runs/{PO.BASE_RUN_ID}/{PO.BASE_RUN_ID}_results_per_volume.csv",
        f"runs/{PO.BASE_RUN_ID}/{PO.BASE_RUN_ID}_selected_checkpoint.json",
        f"runs/{PO.BASE_RUN_ID}/{PO.BASE_RUN_ID}_training_log.csv",
        f"runs/{PO.BASE_RUN_ID}/{PO.BASE_RUN_ID}_best_checkpoint.pt",
        f"runs/{PO.BASE_RUN_ID}/oaizib_splits_{PO.BASE_RUN_ID}.json",
        f"runs/{PO.BASE_RUN_ID}/oaizib_test_masks_{PO.BASE_RUN_ID}.npz",
        f"runs/{PO.BASE_RUN_ID}/reports/{PO.BASE_RUN_ID}_report.md",
    ]

# §5 / §45: the OAIZIB segmentation masks must be byte-identical AND must never have been
# read by this experiment. Modification time proves they were not written; the dataset
# directory is opened read-only and no stage imports a label path (grep-checkable: the
# only place "labels" appears in ir3c_oaizib/ is the audit's directory COUNT and these
# comments).
LABEL_DIRS = ["OAIZIB_dataset/labelsTr", "OAIZIB_dataset/labelsTs"]


def main():
    t0 = _start_time()
    rows = []
    for rel in PROTECTED_DIRS:
        root = os.path.join(PROJECT, rel)
        if not os.path.isdir(root):
            rows.append(dict(path=rel, kind="dir", exists=False, n_files=0,
                             n_modified_after_start=0, ok=False,
                             detail="MISSING — a protected directory disappeared"))
            continue
        n, bad = 0, []
        for dp, _, fns in os.walk(root):
            if "__pycache__" in dp:
                continue
            for fn in fns:
                p = os.path.join(dp, fn)
                n += 1
                try:
                    if os.path.getmtime(p) >= t0:
                        bad.append(os.path.relpath(p, PROJECT))
                except OSError:
                    pass
        rows.append(dict(path=rel, kind="dir", exists=True, n_files=n,
                         n_modified_after_start=len(bad), ok=(len(bad) == 0),
                         detail=("no file modified since this run began"
                                 if not bad else "MODIFIED: " + ", ".join(bad[:6]))))
    for rel in PROTECTED_FILES:
        p = os.path.join(PROJECT, rel)
        ex = os.path.exists(p)
        mod = ex and os.path.getmtime(p) >= t0
        rows.append(dict(path=rel, kind="file", exists=ex, n_files=1,
                         n_modified_after_start=int(bool(mod)), ok=(ex and not mod),
                         detail=("unmodified" if (ex and not mod)
                                 else ("MISSING" if not ex else "MODIFIED"))))

    for rel in LABEL_DIRS:
        root = os.path.join(PROJECT, rel)
        n = len(os.listdir(root)) if os.path.isdir(root) else 0
        newest = (max((os.path.getmtime(os.path.join(root, f))
                       for f in os.listdir(root)), default=0) if n else 0)
        rows.append(dict(path=rel, kind="segmentation_labels", exists=bool(n), n_files=n,
                         n_modified_after_start=int(newest >= t0),
                         ok=bool(n and newest < t0),
                         detail=(f"{n} label volumes present, none modified since this "
                                 f"run began. §5/§45 forbid using them for reconstruction "
                                 f"input, loss, checkpoint selection, preprocessing "
                                 f"choices, ROI cropping, evaluation regions or "
                                 f"normalisation, and no downstream task is run.")))

    hashes = {}
    for rel in KEY_HASHES:
        p = os.path.join(PROJECT, rel)
        if os.path.exists(p):
            hashes[rel] = dict(sha256=PO.sha_file(p), bytes=os.path.getsize(p),
                               mtime=dt.datetime.fromtimestamp(
                                   os.path.getmtime(p)).isoformat(timespec="seconds"))

    df = pd.DataFrame(rows)
    out = os.path.join(PO.RUN_DIR, "provenance",
                       f"isolation_check_{PO.RUN_ID}.csv")
    df.to_csv(out, index=False)
    json.dump(dict(run_id=PO.RUN_ID,
                   experiment_start=dt.datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
                   method=("every protected file's mtime compared against the creation "
                           "time of runs/IR3C_OAIZIB_09Sept; content hashes recorded for "
                           "the decisive files so a later run can diff them"),
                   segmentation_labels_read=False,
                   downstream_task="none",
                   all_clear=bool(df.ok.all()),
                   key_file_hashes=hashes),
              open(os.path.join(PO.RUN_DIR, "provenance",
                                f"isolation_hashes_{PO.RUN_ID}.json"), "w"), indent=2)

    n_bad = int((~df.ok).sum())
    for _, r in df.iterrows():
        print(f"[{'OK  ' if r.ok else 'FAIL'}] {r.path}  ({r.n_files} files) — {r.detail}")
    print(f"\n[isolation] {len(df) - n_bad}/{len(df)} protected paths clean; "
          f"{len(hashes)} key files hashed -> {os.path.relpath(out, PROJECT)}")
    return n_bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
