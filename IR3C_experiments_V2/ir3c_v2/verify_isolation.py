"""
ir3c_v2/verify_isolation.py
===========================
Modelled on `ir3c_ablation1/verify_isolation.py`, with the protected list extended as
`IR3C_ablations_V2.md` §1.1 requires.

    python -m ir3c_v2.verify_isolation --snapshot     # before any work
    python -m ir3c_v2.verify_isolation                # after every stage

A snapshot records sha256 (files) / (mtime, size, count) roll-ups (directories) for
everything this experiment series must not touch. Verification re-computes them and fails
loudly on any change. The two report source trees are protected until Stage 6 takes its own
timestamped backup, after which they move to the `EXPECTED_TO_CHANGE_IN_STAGE6` list.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ir3c_v2.v2paths import PROJECT, V2_DIR, ensure  # noqa: E402

SNAPSHOT = os.path.join(V2_DIR, "stage0_audit", "isolation_snapshot.json")

PROTECTED_DIRS = [
    # the ablation-1 experiment is now a read-only INPUT
    "runs/IR3C_brats_ablation1",
    "ir3c_ablation1",
    "downstream_ir3c",
    # every source experiment this series reads
    "runs/brats_ir3c_20260902",
    "runs/brats_ir3_standalone_20260830_182349",
    "runs/brats_ir1_image_residual_smoke_20260728_121036",
    "runs/brats_frozen_vae_full_20260716_122401",
    "runs/brats_ir3c_downstream_20260907_122522",
    "runs/IR3C_OAIZIB_09Sept",
    "runs/IR3C_OAIZIB_09Sept_fulltrain",
    "runs/IR3C_OAIZIB_09Sept_version2",
    "runs/IR3C_OAIZIB_18Sept_version3",
    "runs/IR3C_IXItiny_08Sept",
    "runs/IR3C_OAI_08Sept",
    "runs/IR3C_LPIPS",
    # method code and adapters
    "image_residual",
    "comparisons",
    "IR3C_more_comparisons",
    "IR3C_LPIPS",
    "IR3C_Brats_UQ",
    "ir3c_oaizib",
    "ir3c_oaizib_version2",
    "ir3c_oaizib_version3",
    "ir3c_ixi",
    "ir3c_oai",
    # data
    "OAIZIB_dataset",
    "IXI_tiny",
    # configs
    "configs",
]

PROTECTED_FILES = [
    "ir2_components.py",
    "ir2_trainer.py",
    "ir1_audit_common.py",
    "ir1b1_structure_loss.py",
    "nonuniform_method_adapter.py",
    "run_ir3c_ablation1.py",
    "run_ir3c.py",
    "run_ir3c_more.py",
    "run_ir3c_oaizib.py",
    "run_ir3c_ixi.py",
    "run_abl1_stage1.sh",
    "run_abl1_eval.sh",
    "IR3C_ablations_V2.md",
    "IR3C_experiments_V2.md",
]

# Stage 6 rebuilds these AFTER taking a timestamped backup; they are snapshotted so the
# backup can be proved complete, and their change is expected and recorded, not silent.
EXPECTED_TO_CHANGE_IN_STAGE6 = [
    "reports/ir3_complete_report/main.tex",
    "reports/ir3_complete_report/IR3_COMPLETE_REPORT.pdf",
    "reports/ir3_complete_report/main.pdf",
    "reports/ir3_complete_report/compile.sh",
    "IR3C_journal/main.tex",
    "IR3C_journal/IR3C_JOURNAL_REPORT.pdf",
    "IR3C_journal/main.pdf",
    "IR3C_journal/compile.sh",
]


def sha_file(path, cap=None):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
            n += len(b)
            if cap and n >= cap:
                break
    return h.hexdigest()


def dir_fingerprint(root):
    """(n_files, total_bytes, sha256 over sorted 'relpath size mtime_ns') -- cheap but
    catches any create/delete/modify/rename inside a protected tree."""
    h = hashlib.sha256()
    n = 0
    tot = 0
    for dp, dns, fns in os.walk(root):
        dns.sort()
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            rel = os.path.relpath(p, root)
            h.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\0".encode())
            n += 1
            tot += st.st_size
    return dict(n_files=n, total_bytes=tot, fingerprint=h.hexdigest())


def collect():
    out = dict(taken=time.strftime("%Y-%m-%d %H:%M:%S"), dirs={}, files={},
               stage6_targets={})
    for d in PROTECTED_DIRS:
        p = os.path.join(PROJECT, d)
        out["dirs"][d] = dir_fingerprint(p) if os.path.isdir(p) else dict(missing=True)
    for f in PROTECTED_FILES:
        p = os.path.join(PROJECT, f)
        out["files"][f] = (dict(sha256=sha_file(p), size=os.path.getsize(p))
                           if os.path.isfile(p) else dict(missing=True))
    for f in EXPECTED_TO_CHANGE_IN_STAGE6:
        p = os.path.join(PROJECT, f)
        out["stage6_targets"][f] = (dict(sha256=sha_file(p), size=os.path.getsize(p))
                                    if os.path.isfile(p) else dict(missing=True))
    return out


def verify(snap=None, allow_stage6=False):
    snap = snap or json.load(open(SNAPSHOT))
    now = collect()
    viol = []
    for d, old in snap["dirs"].items():
        new = now["dirs"].get(d, dict(missing=True))
        if old != new:
            viol.append(dict(kind="dir", path=d, before=old, after=new))
    for f, old in snap["files"].items():
        new = now["files"].get(f, dict(missing=True))
        if old != new:
            viol.append(dict(kind="file", path=f, before=old, after=new))
    changed6 = []
    for f, old in snap["stage6_targets"].items():
        new = now["stage6_targets"].get(f, dict(missing=True))
        if old != new:
            (changed6 if allow_stage6 else viol).append(
                dict(kind="stage6", path=f, before=old, after=new))
    return dict(verdict="PASS" if not viol else "FAIL", n_violations=len(viol),
                violations=viol, stage6_changed=changed6,
                snapshot_taken=snap["taken"], verified=now["taken"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--allow-stage6", action="store_true",
                    help="permit changes to the two report trees (Stage 6, after backup)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ensure(os.path.dirname(SNAPSHOT))
    if a.snapshot:
        if os.path.exists(SNAPSHOT):
            print(f"[isolation] snapshot already exists at {SNAPSHOT} -- not overwritten")
            return 0
        json.dump(collect(), open(SNAPSHOT, "w"), indent=2)
        print(f"[isolation] snapshot written: {SNAPSHOT}")
        return 0
    res = verify(allow_stage6=a.allow_stage6)
    out = a.out or os.path.join(V2_DIR, "stage0_audit",
                                f"isolation_verify_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump(res, open(out, "w"), indent=2)
    print(f"[isolation] {res['verdict']}  violations={res['n_violations']}  -> {out}")
    for v in res["violations"][:20]:
        print(f"    CHANGED {v['kind']}: {v['path']}")
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
