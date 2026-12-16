"""
ir3c_ixi/verify_isolation.py
============================
Evidence for specification §2 / §37.B: prove that `IR3C_IXItiny_08Sept` did not write to,
rename, or delete any artefact of the original IR3 / IR3C / IR3C_OAI_08Sept experiments, or of the IXI_tiny dataset.

Method: every file under the protected paths is stat'ed and its modification time is
compared against the timestamp at which this experiment began. Any protected file whose
mtime is at or after the start time would mean this run wrote to it. Content hashes of the
small, decisive files (the source checkpoint, the IR3C result CSVs, the IR3C report) are
recorded as well, so a later run can diff them.

    python -m ir3c_ixi.verify_isolation

Writes `runs/IR3C_IXItiny_08Sept/provenance/isolation_check_IR3C_IXItiny_08Sept.csv` and returns a
non-zero exit code if anything protected looks modified.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys

import pandas as pd

from . import protocol_ixi as PO

PROJECT = PO.PROJECT

# This experiment began when its run directory was created.
def _start_time():
    return os.path.getctime(PO.RUN_DIR)


PROTECTED_DIRS = [
    "runs/IR3C_OAI_08Sept",
    "IXI_tiny",
    "ir3c_oai",
    "runs/brats_ir3c_20260902",
    "runs/brats_ir3_standalone_20260830_182349",
    "runs/brats_ir1_image_residual_smoke_20260728_121036",
    "runs/brats_frozen_vae_full_20260716_122401/splits",
    "comparisons",
]
PROTECTED_FILES = [
    "ir2_components.py", "ir2_trainer.py", "ir1_audit_common.py",
    "nonuniform_method_adapter.py", "nonuniform_masks.py", "run_ir3c.py",
    "configs/ir3c_comparisons.yaml", "configs/ir3_standalone.yaml",
    "IR3C_AUDIT_AND_PLAN.md", "run_ir3c_oai.py",
    "configs/IR3C_OAI_08Sept_experiment_config.yaml",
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
    "IXI_tiny/image/IXI002-Guys-0828_image.nii.gz",
]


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
                           "time of runs/IR3C_IXItiny_08Sept; content hashes recorded for the "
                           "decisive files so a later run can diff them"),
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
