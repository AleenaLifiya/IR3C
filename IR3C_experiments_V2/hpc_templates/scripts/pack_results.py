#!/usr/bin/env python
"""
Bundle everything worth sending back into ONE tarball.

    python scripts/pack_results.py

Includes: the SELECTED checkpoint per arm, every per-volume metric CSV, training and
validation logs, tables, paired statistics and provenance.

Excludes: the per-epoch checkpoints (~12 GB, and not needed to reproduce any reported
number) and the prepared-volume caches. If you need a specific intermediate checkpoint, say
which and it can be sent separately.
"""
from __future__ import annotations
import os
import shutil
import subprocess
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import *                                       # noqa: E402,F403


def main():
    stamp = time.strftime("%Y%m%d_%H%M%S")
    staging = os.path.join(PKG_ROOT, "results", f"bundle_{stamp}")
    os.makedirs(staging, exist_ok=True)
    n_ck = n_csv = 0

    for ab_key, ab in ARMS.ALL_ABLATIONS.items():
        exp = ab["experiment_id"]
        src = os.path.join(P.OUT_ROOT, exp)
        if not os.path.isdir(src):
            continue
        dst = os.path.join(staging, exp)
        for sub in ("metrics", "tables", "logs"):
            s = os.path.join(src, sub)
            if os.path.isdir(s):
                shutil.copytree(s, os.path.join(dst, sub), dirs_exist_ok=True)
                n_csv += len(glob_csv(s))
        # only the SELECTED checkpoint per arm
        for arm in ab["arms"]:
            selp = os.path.join(src, "metrics", f"selected_{arm}.json")
            if not os.path.exists(selp):
                continue
            sel = json.load(open(selp))
            if sel.get("reused"):
                continue
            p = os.path.join(src, sel["selected_path"])
            if os.path.exists(p):
                d = os.path.join(dst, "selected_checkpoints")
                os.makedirs(d, exist_ok=True)
                shutil.copy2(p, os.path.join(d, f"{arm}_epoch{sel['selected_epoch']:03d}.pt"))
                n_ck += 1

    for extra in ("manifests", "package_inventory.csv", "VERSION", "SHA256SUMS.txt"):
        s = os.path.join(PKG_ROOT, extra)
        if os.path.isdir(s):
            shutil.copytree(s, os.path.join(staging, extra), dirs_exist_ok=True)
        elif os.path.exists(s):
            shutil.copy2(s, staging)
    lg = os.path.join(PKG_ROOT, "logs")
    if os.path.isdir(lg):
        shutil.copytree(lg, os.path.join(staging, "cluster_logs"), dirs_exist_ok=True)

    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                              "--format=csv,noheader"], capture_output=True,
                             text=True).stdout.strip()
    except Exception:
        gpu = "unavailable"
    save_json(dict(packed=stamp, gpu=gpu, torch=torch.__version__,
                   cuda=torch.version.cuda, python=sys.version.split()[0],
                   n_selected_checkpoints=n_ck,
                   note="Training is not bit-exact across GPU architectures (AMP reductions "
                        "and cuDNN kernel choice). Conclusions come from PAIRED differences "
                        "between arms trained under identical conditions on this cluster."),
              staging, "run_environment.json")

    tarp = os.path.join(PKG_ROOT, "results", f"ir3c_ablation_results_{stamp}.tar.gz")
    with tarfile.open(tarp, "w:gz") as tf:
        tf.add(staging, arcname=os.path.basename(staging))
    shutil.rmtree(staging)
    log(f"wrote {tarp}  ({os.path.getsize(tarp)/1e6:.0f} MB; "
        f"{n_ck} selected checkpoints)")
    log("send this ONE file back.")
    return 0


def glob_csv(d):
    import glob as g
    return g.glob(os.path.join(d, "*.csv"))


if __name__ == "__main__":
    raise SystemExit(main())
