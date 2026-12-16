"""
IR3C_MedIA_experiments/p2_matched_downstream.py
===============================================
P2 of IR3C_paper_TODO.md: downstream tumour segmentation with the BUDGET-MATCHED IR3C
(`IR3_matched`, step 12,510), so Table 6 uses the same checkpoint as every other table.

Same pattern as `IR3C_LPIPS/run_downstream_ext.py`:
  * new run dir `runs/IR3C_MedIA_P2_matched_downstream/`, seeded from
    `runs/IR3C_LPIPS/downstream/` (per-subject records + frozen reference predictions are
    COPIED; the source is read-only), so the new rows sit beside every existing method and
    are scored against the byte-identical `original_complete` reference;
  * `downstream_ir3c/` is not modified -- the method is registered at runtime.

  python IR3C_MedIA_experiments/p2_matched_downstream.py --stages run
  python IR3C_MedIA_experiments/p2_matched_downstream.py --stages collect
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import sys
import time

PROJECT = "/path/to/IR3C"
DS_DIR = os.path.join(PROJECT, "downstream_ir3c")
SRC_RUN = os.path.join(PROJECT, "runs", "IR3C_LPIPS", "downstream")
RD = os.path.join(PROJECT, "runs", "IR3C_MedIA_P2_matched_downstream")
METHOD = "IR3_matched"
MATCHED_STEP = 12510

for _d in (PROJECT, DS_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)


def seed_run_dir():
    for sub in ("per_subject", "pred_seg", "recon_nifti", "figures", "tables", "logs"):
        os.makedirs(os.path.join(RD, sub), exist_ok=True)
    n_rec = n_ref = 0
    for f in sorted(os.listdir(os.path.join(SRC_RUN, "per_subject"))):
        if not f.endswith(".json") or "__" in f:          # exact_inverse variant only
            continue
        dst = os.path.join(RD, "per_subject", f)
        if not os.path.exists(dst):
            shutil.copy2(os.path.join(SRC_RUN, "per_subject", f), dst)
        n_rec += 1
    for s in sorted(os.listdir(os.path.join(SRC_RUN, "pred_seg"))):
        ref = f"{s}_original_complete_R0-pred-seg.nii.gz"
        src = os.path.join(SRC_RUN, "pred_seg", s, ref)
        if not os.path.exists(src):
            continue
        os.makedirs(os.path.join(RD, "pred_seg", s), exist_ok=True)
        dst = os.path.join(RD, "pred_seg", s, ref)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        n_ref += 1
    print(f"[seed] {n_rec} per-subject records, {n_ref} reference predictions -> {RD}",
          flush=True)
    man = os.path.join(RD, "seed_manifest.json")
    if not os.path.exists(man):
        json.dump(dict(seeded_from=os.path.relpath(SRC_RUN, PROJECT),
                       seeded_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                       n_per_subject=n_rec, n_reference_predictions=n_ref,
                       new_methods=[METHOD]), open(man, "w"), indent=2)


def patch():
    import ds_common as C
    from IR3C_LPIPS import downstream_ext as EXT
    from IR3C_LPIPS import brats_methods as BM

    EXT.patch(lpips_methods=["__none__"])     # registers DCSRN/DCSRN_mixed/SAINT rows only
    if METHOD not in {m[0] for m in C.METHODS}:
        C.METHODS.append((METHOD, "IR3C (matched budget)", "learned"))
    C.METHOD_KEYS[:] = [m[0] for m in C.METHODS]
    C.METHOD_LABEL.update({m[0]: m[1] for m in C.METHODS})
    C.METHOD_KIND.update({m[0]: m[2] for m in C.METHODS})
    C.RECON_METHODS[:] = [k for k, _, kind in C.METHODS if kind in ("interp", "learned")]

    _prev = C.Reconstructors.reconstruct
    cache = {}

    def reconstruct(self, method, gt01, ret, R):
        if method == METHOD:
            if "fn" not in cache:
                fn, ident, _ = BM.build(METHOD)
                assert ident["selected_step"] == MATCHED_STEP, ident
                self.selection[METHOD] = ident
                json.dump(ident, open(os.path.join(RD, "selected_IR3_matched.json"), "w"),
                          indent=2)
                cache["fn"] = fn
            return cache["fn"](gt01, ret, int(R), C.FAMILY)
        return _prev(self, method, gt01, ret, R)

    C.Reconstructors.reconstruct = reconstruct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="run")
    ap.add_argument("--limit-subjects", type=int, default=None)
    a = ap.parse_args()
    seed_run_dir()
    patch()
    argv = ["run_downstream.py", "--stages", a.stages, "--run-dir", RD,
            "--only-methods", METHOD]
    if a.limit_subjects:
        argv += ["--limit-subjects", str(a.limit_subjects)]
    sys.argv = argv
    runpy.run_path(os.path.join(DS_DIR, "run_downstream.py"), run_name="__main__")


if __name__ == "__main__":
    main()
