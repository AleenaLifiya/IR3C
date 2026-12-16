"""
Put the package's `src/` on sys.path and expose the shared objects.

Every script in `scripts/` starts with `from _bootstrap import *`. Nothing here reaches
outside the package: the root is resolved from this file's location, or from IR3C_HPC_ROOT.
"""
from __future__ import annotations
import json
import os
import sys
import time

PKG_ROOT = os.environ.get("IR3C_HPC_ROOT") or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PKG_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
os.environ.setdefault("IR3C_HPC_ROOT", PKG_ROOT)

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402
import torch                                                  # noqa: E402

from ir3c_hpc import paths as P                               # noqa: E402
from comparisons import protocol as PR                         # noqa: E402
from ir3c_ablations_v2 import arms as ARMS                     # noqa: E402
from ir3c_ablations_v2 import composition as CM                # noqa: E402
from ir3c_ablations_v2 import hooks_bc as HB                   # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
D = PR.DEPTH


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def out_dir(*a):
    p = os.path.join(P.OUT_ROOT, *a)
    os.makedirs(p, exist_ok=True)
    return p


def arm_spec(arm):
    """(ablation_key, spec) for any arm name across A, B and C."""
    for k, ab in ARMS.ALL_ABLATIONS.items():
        if arm in ab["arms"]:
            return k, ab["arms"][arm], ab
    raise KeyError(f"unknown arm {arm!r}; known: "
                   f"{sorted(a for ab in ARMS.ALL_ABLATIONS.values() for a in ab['arms'])}")


def all_train_arms(include_optional=False):
    """Every arm that must actually be trained, in the recommended order B, A, C.

    `IR3C_ablations_V2.md` section 10 recommends that order: B has the highest expected
    payoff, A is the one a reviewer is most likely to demand, C is the most likely to be
    cut for space. On a cluster they run in parallel anyway, but the array index order
    matters if there are fewer GPUs than arms.
    """
    out = []
    for k in ("B", "A", "C"):
        for a in ARMS.ALL_ABLATIONS[k]["train_arms"]:
            spec = ARMS.ALL_ABLATIONS[k]["arms"][a]
            if spec.get("optional") and not include_optional:
                continue
            out.append((k, a))
    return out


def load_shared_init():
    ck = torch.load(P.SHARED_INIT, map_location="cpu", weights_only=False)
    return ck


def save_json(obj, *path):
    p = os.path.join(*path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w"), indent=2, default=str)
    return p
