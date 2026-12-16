"""
ir3c_ablation1/verify_isolation.py
==================================
SS4 / SS18 enforcement: prove that IR3C_brats_ablation1 changed nothing that belongs to a
past experiment.

    python -m ir3c_ablation1.verify_isolation --snapshot   # before any work
    python -m ir3c_ablation1.verify_isolation              # verify against the snapshot

Files are fingerprinted by (size, mtime_ns, sha256 for files < 64 MB; size+mtime only for
larger ones, since a 40 GB PDF/checkpoint scan is not worth the I/O). The snapshot lives in
the NEW run directory, never in a protected one.
"""
from __future__ import annotations
import argparse
import glob
import hashlib
import json
import os
import sys

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAP = os.path.join(PROJECT, "runs", "IR3C_brats_ablation1", "provenance",
                    "isolation_manifest.json")
BIG = 64 * 1024 * 1024

PROTECTED_DIRS = [
    "runs/brats_ir3_standalone_20260830_182349",
    "runs/brats_ir3c_20260902",
    "runs/brats_ir1_image_residual_smoke_20260728_121036",
    "runs/brats_frozen_vae_full_20260716_122401",
    "runs/brats_ir3c_downstream_20260907_122522",
    "runs/IR3C_OAI_08Sept",
    "runs/IR3C_IXItiny_08Sept",
    "runs/IR3C_OAIZIB_09Sept",
    "runs/IR3C_OAIZIB_09Sept_fulltrain",
    "comparisons",
    "image_residual",
    "ir3c_oai",
    "ir3c_ixi",
    "ir3c_oaizib",
    "reports/ir3_complete_report_fulltrain",
]
PROTECTED_FILES = [
    "ir2_components.py", "ir2_trainer.py", "run_ir2.py", "run_ir3c.py",
    "nonuniform_method_adapter.py", "nonuniform_masks.py", "ir1_audit_common.py",
    "ir1b1_structure_loss.py",
    "configs/ir3_standalone.yaml",
    "reports/generate_ir3_tables.py", "reports/make_ir3_figures.py",
    "reports/ir3c_artifact.html", "reports/ir3c_artifact_fulltrain.html",
]
# The report files this experiment is allowed to modify, but only AFTER a verified backup.
REPORT_TARGETS = [
    "reports/ir3_complete_report/main.tex",
    "reports/ir3_complete_report/compile.sh",
    "reports/ir3_complete_report/IR3_COMPLETE_REPORT.pdf",
]


def _fp(path):
    st = os.stat(path)
    d = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
    if st.st_size < BIG:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        d["sha256"] = h.hexdigest()
    return d


def collect(extra_dirs=()):
    out = {}
    for d in list(PROTECTED_DIRS) + list(extra_dirs):
        base = os.path.join(PROJECT, d)
        if not os.path.isdir(base):
            continue
        for root, _, files in os.walk(base):
            if "__pycache__" in root:
                continue
            for f in files:
                p = os.path.join(root, f)
                if os.path.islink(p):
                    continue
                out[os.path.relpath(p, PROJECT)] = _fp(p)
    for f in PROTECTED_FILES:
        p = os.path.join(PROJECT, f)
        if os.path.exists(p):
            out[f] = _fp(p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--include-report-targets", action="store_true",
                    help="also fingerprint the report files this experiment will edit "
                         "(use for the pre-backup snapshot)")
    a = ap.parse_args(argv)
    extra = ()
    man = collect(extra)
    if a.include_report_targets:
        for f in REPORT_TARGETS:
            p = os.path.join(PROJECT, f)
            if os.path.exists(p):
                man[f] = _fp(p)
    if a.snapshot:
        os.makedirs(os.path.dirname(SNAP), exist_ok=True)
        json.dump(dict(n_files=len(man), files=man), open(SNAP, "w"), indent=1)
        print(f"[isolation] snapshot of {len(man)} protected files -> "
              f"{os.path.relpath(SNAP, PROJECT)}")
        return 0
    if not os.path.exists(SNAP):
        print(f"[isolation] no snapshot at {SNAP}; run --snapshot first", file=sys.stderr)
        return 2
    old = json.load(open(SNAP))["files"]
    changed, missing, added = [], [], []
    for k, v in old.items():
        p = os.path.join(PROJECT, k)
        if not os.path.exists(p):
            missing.append(k); continue
        now = _fp(p)
        same = (now.get("sha256") == v.get("sha256") if "sha256" in v
                else now["size"] == v["size"] and now["mtime_ns"] == v["mtime_ns"])
        if not same:
            changed.append(k)
    for k in man:
        if k not in old:
            added.append(k)
    ok = not changed and not missing
    print(f"[isolation] {len(old)} protected files checked: "
          f"{len(changed)} changed, {len(missing)} missing, {len(added)} new")
    for k in changed[:20]:
        print(f"  CHANGED {k}")
    for k in missing[:20]:
        print(f"  MISSING {k}")
    for k in added[:20]:
        print(f"  new     {k}")
    print("[isolation] PASS" if ok else "[isolation] FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
