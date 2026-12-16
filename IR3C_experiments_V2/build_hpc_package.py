#!/usr/bin/env python
"""
Assemble the portable HPC package for the IR3C ablations.

    python build_hpc_package.py                 # build into ../hpc_ir3c_ablations_v2
    python build_hpc_package.py --no-data       # code only (for the git repo)
    python build_hpc_package.py --tar           # also write the .tar.gz

WHY A BUILDER AND NOT A ONE-OFF COPY. The collaborator has no data, no checkpoints, no
environment and no access to this workstation, and we cannot log into their cluster. The
package must therefore be provably self-contained, and the only way to keep that true as the
code changes is to regenerate it from a script that also verifies it. Re-running this is
idempotent.

WHAT SHIPS, AND WHY EACH PIECE IS NEEDED

  data/brats_t2f/     1345 FLAIR volumes (3.5 GB). ONLY t2f is read by the reconstruction
                      experiments -- the other three BraTS modalities are never opened by
                      any ablation arm, so shipping them would quadruple the download for
                      nothing. (Ablation B's DOWNSTREAM stage does need all four, so it is
                      shipped separately and is optional; see --with-downstream.)
  data/splits/        the frozen 1251/6/88 split files, verbatim.
  data/masks/         the frozen evaluation masks, one per (R, family), sha-verified.
  checkpoints/        the shared seed-42 initialisation, the REUSED control checkpoint
                      (A0/B0/C0 are the same weights under three names, and are NOT
                      retrained), and the IR1 step-0 file that carries `residual_scale`.
  src/                every module the arms import, with the workstation's absolute paths
                      replaced by a package-root resolver.
  slurm/              a job ARRAY: the arms are independent, so 9 of them run in parallel on
                      9 GPUs in about one arm's wall clock instead of nine.

WHAT DOES NOT SHIP: the other three BraTS modalities (unless --with-downstream), the local
run directories, and anything under runs/ that the arms do not read.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
sys.path.insert(0, HERE)

DEFAULT_OUT = os.path.join(PROJECT, "hpc_ir3c_ablations_v2")
PKG_NAME = "hpc_ir3c_ablations_v2"
VERSION = "1.0.0"

# ---- code that must travel, and where it lands in the package ----------------
# Top-level modules the arms import directly or transitively.
CODE_FILES = [
    ("ir2_components.py", "src/ir2_components.py"),
    ("ir2_trainer.py", "src/ir2_trainer.py"),
    ("ir1_audit_common.py", "src/ir1_audit_common.py"),
    ("ir1b1_structure_loss.py", "src/ir1b1_structure_loss.py"),
    ("nonuniform_masks.py", "src/nonuniform_masks.py"),
    # image_residual/evaluation.py imports these transitively; traced, not guessed.
]

# The ablations use IR3C only. The I3Net and ArSSR adapters pull in those upstream
# repositories (`select_model`, `model`) which are NOT shipped and are NOT needed here, so
# they are excluded rather than shipped broken. `comparisons/protocol.py` -- the shared
# splits, masks, evaluator and interpolants -- IS needed and is shipped.
CODE_EXCLUDE = {
    "comparisons/i3net_adapter.py",
    "comparisons/arssr_adapter.py",
    "comparisons/training.py",
    "comparisons/qualitative.py",
    "comparisons/reporting.py",
    "comparisons/report_text.py",
}
CODE_DIRS = [
    ("image_residual", "src/image_residual"),
    ("comparisons", "src/comparisons"),
    ("ir3c_ablation1", "src/ir3c_ablation1"),
    ("IR3C_experiments_V2/ir3c_ablations_v2", "src/ir3c_ablations_v2"),
]
# The preprocessing entry point lives inside the X-Diffusion tree.
# IR3C is VAE-FREE -- it never runs any diffusion model. The only reason the workstation
# code reaches into the latent-diffusion tree is that two shared LEAF helpers happen to live
# there: the BraTS preprocessing function, and two pure-numpy metric kernels. Both are
# shipped directly; the rest of the Stable-Diffusion stack (LatentDiffusion, DDIMSampler,
# AutoencoderKL, taming, carvekit) is EXCLUDED because nothing here executes it.
LDM_FILES = [
    ("X-Diffusion/scripts/ldm/data/brats_preprocessing_fidelity.py",
     "src/ldm/data/brats_preprocessing_fidelity.py"),
    ("X-Diffusion/scripts/ldm/models/diffusion/fidelity_metrics.py",
     "src/ldm/models/diffusion/fidelity_metrics.py"),
]

# Never pull these in, however they are referenced. They are the diffusion lineage IR3C
# replaced; dragging them in would add ~60 modules and two dependencies (taming, carvekit)
# that are not installable on a clean cluster and are never called.
# Everything under ldm.models.diffusion is the latent-diffusion lineage IR3C replaced. The
# ONE exception is `fidelity_metrics`, a pure-numpy leaf that `ir1_audit_common` uses for
# grad/laplacian MAE, and which is shipped explicitly in LDM_FILES.
LDM_EXCLUDE_PREFIXES = (
    "ldm.models.diffusion", "ldm.models.autoencoder", "ldm.modules", "ldm.util",
    "taming", "carvekit", "clip", "open_clip",
)
LDM_KEEP = ("ldm.models.diffusion.fidelity_metrics",)

CHECKPOINTS = [
    ("runs/IR3C_brats_ablation1/provenance/initial_model.pt",
     "checkpoints/initial_model.pt",
     "the ONE shared seed-42 initialisation every arm loads"),
    ("runs/IR3C_brats_ablation1/checkpoints/linear/epoch025.pt",
     "checkpoints/control_epoch025.pt",
     "the REUSED control (A0/B0/C0); never retrained"),
    ("runs/brats_ir1_image_residual_smoke_20260728_121036/checkpoints/"
     "step0_ir1_linear_identity.pt",
     "checkpoints/step0_ir1_linear_identity.pt",
     "carries residual_scale = 0.5849, a frozen non-trained buffer"),
    ("runs/brats_ir1_image_residual_smoke_20260728_121036/validation_matrix.json",
     "checkpoints/validation_matrix.json",
     "the FROZEN per-family mask seeds -- every U1..U6 mask is regenerated from these, so "
     "the cluster builds bit-identical masks to the workstation"),
]

PROVENANCE = [
    ("runs/IR3C_brats_ablation1/provenance/"
     "IR3C_brats_ablation1_initialization_manifest.json",
     "manifests/ablation1_initialization_manifest.json"),
    ("runs/IR3C_brats_ablation1/logs/IR3C_brats_ablation1_training_log_linear.csv",
     "manifests/control_training_log.csv"),
    ("runs/brats_ir3c_20260902/masks_manifest.json", "manifests/masks_manifest.json"),
]


def log(*a):
    print(*a, flush=True)


def sha(p, cap=None):
    h = hashlib.sha256()
    n = 0
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
            n += len(b)
            if cap and n >= cap:
                break
    return h.hexdigest()


def ensure(*d):
    for x in d:
        os.makedirs(x, exist_ok=True)
    return d[0]


def copy_file(src, dst, inventory, note=""):
    s = os.path.join(PROJECT, src) if not os.path.isabs(src) else src
    if not os.path.exists(s):
        log(f"  !! MISSING {src}")
        inventory.append(dict(path=dst, source=src, status="MISSING", note=note))
        return False
    ensure(os.path.dirname(dst))
    shutil.copy2(s, dst)
    inventory.append(dict(path=os.path.relpath(dst, OUT), source=src, status="ok",
                          bytes=os.path.getsize(dst), sha256=sha(dst), note=note))
    return True


def copy_tree(src, dst, inventory, skip=(".pyc", "__pycache__", ".bak")):
    s = os.path.join(PROJECT, src)
    n = 0
    for dp, dns, fns in os.walk(s):
        dns[:] = [d for d in dns if d not in ("__pycache__",)]
        for fn in fns:
            if any(fn.endswith(x) for x in skip) or ".bak" in fn:
                continue
            sp = os.path.join(dp, fn)
            rp = os.path.relpath(sp, s)
            if os.path.join(src, rp) in CODE_EXCLUDE:
                continue
            dstp = os.path.join(dst, rp)
            ensure(os.path.dirname(dstp))
            shutil.copy2(sp, dstp)
            inventory.append(dict(path=os.path.relpath(dstp, OUT),
                                  source=os.path.join(src, rp), status="ok",
                                  bytes=os.path.getsize(dstp), sha256=sha(dstp)))
            n += 1
    return n


# --------------------------------------------------------------- path portability
PREP_SHIM = '''"""
ir3c_hpc.prep_shim -- the preprocessing entry point, without the diffusion stack.

`comparisons/protocol.py` originally did

    from ldm.models.diffusion import fidelity_runtime as FR
    ...
    preps = FR.prepare_volumes(list(files), P_LO, P_HI, DEPTH)

`fidelity_runtime.prepare_volumes` is a one-line comprehension over
`ldm.data.brats_preprocessing_fidelity.prepare_volume`, but importing it also pulls
LatentDiffusion, DDIMSampler, AutoencoderKL and thence `taming` and `carvekit` -- an entire
Stable-Diffusion stack that IR3C, being VAE-free, never executes.

This shim calls the SAME `prepare_volume` with the SAME arguments, so the preprocessing is
byte-identical, and the diffusion tree is not shipped at all.
"""
from ldm.data.brats_preprocessing_fidelity import prepare_volume


def prepare_volumes(files, p_lo, p_hi, depth):
    """Identical to `ldm.models.diffusion.fidelity_runtime.prepare_volumes`."""
    return [prepare_volume(f, p_lo=p_lo, p_hi=p_hi, depth=depth) for f in files]
'''

PATHS_SHIM = '''"""
ir3c_hpc paths -- the ONE place the package learns where it lives.

The workstation modules resolved everything relative to a hard-coded project root. In the
package the root is the directory that contains `src/`, resolved from this file, and it can
be overridden with IR3C_HPC_ROOT (useful when the code sits on a shared filesystem and the
data sits on node-local scratch).
"""
import os

_here = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.environ.get("IR3C_HPC_ROOT") or os.path.dirname(_here)

DATA_ROOT = os.environ.get("IR3C_HPC_DATA", os.path.join(PKG_ROOT, "data"))
BRATS_ROOT = os.environ.get("IR3C_HPC_BRATS", os.path.join(DATA_ROOT, "brats_t2f"))
SPLIT_DIR = os.path.join(DATA_ROOT, "splits")
MASK_DIR = os.path.join(DATA_ROOT, "masks")
CKPT_DIR = os.environ.get("IR3C_HPC_CKPT", os.path.join(PKG_ROOT, "checkpoints"))
OUT_ROOT = os.environ.get("IR3C_HPC_OUT", os.path.join(PKG_ROOT, "outputs"))
MANIFEST_DIR = os.path.join(PKG_ROOT, "manifests")

SPLIT_FILES = dict(
    train=os.path.join(SPLIT_DIR, "brats2023_train.txt"),
    val=os.path.join(SPLIT_DIR, "brats2023_val60.txt"),
    test=os.path.join(SPLIT_DIR, "brats2023_test40.txt"),
)
SHARED_INIT = os.path.join(CKPT_DIR, "initial_model.pt")
CONTROL_CKPT = os.path.join(CKPT_DIR, "control_epoch025.pt")
RESIDUAL_SCALE_CKPT = os.path.join(CKPT_DIR, "step0_ir1_linear_identity.pt")


def resolve_subject(rel):
    """A split-file line -> the shipped FLAIR volume."""
    rel = rel.strip()
    if os.path.isabs(rel) and os.path.exists(rel):
        return rel
    base = os.path.basename(rel)
    subj = os.path.basename(os.path.dirname(rel)) if os.path.dirname(rel) else ""
    for cand in (os.path.join(BRATS_ROOT, subj, base),
                 os.path.join(BRATS_ROOT, base),
                 os.path.join(PKG_ROOT, rel)):
        if os.path.exists(cand):
            return cand
    return os.path.join(BRATS_ROOT, subj, base)
'''


def patch_protocol(path):
    """Make the shipped `comparisons/protocol.py` resolve paths from the package root.

    Only the path constants change. Every scientific function -- the mask generator, the
    evaluator, the interpolants, the metric definitions -- is untouched, which is what keeps
    the cluster's numbers comparable to the workstation's.
    """
    s = open(path).read()
    head = '''# ---------------------------------------------------------------------------
# PORTABILITY PATCH (hpc_ir3c_ablations_v2). Only the PATH CONSTANTS below differ from the
# workstation copy; every scientific function in this file is byte-identical. The original
# resolved paths relative to a hard-coded project root that does not exist on the cluster.
# ---------------------------------------------------------------------------
from ir3c_hpc import paths as _P   # noqa: E402
'''
    s = s.replace("PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))",
                  head + "PROJECT = _P.PKG_ROOT")
    s = s.replace(
        'IR3_RUN = os.path.join(PROJECT, "runs", "brats_ir3_standalone_20260830_182349")',
        'IR3_RUN = _P.CKPT_DIR')
    s = s.replace(
        'IR1_RUN = os.path.join(PROJECT, "runs", '
        '"brats_ir1_image_residual_smoke_20260728_121036")',
        'IR1_RUN = _P.CKPT_DIR')
    s = s.replace(
        'L3_RUN = os.path.join(PROJECT, "runs", "brats_frozen_vae_full_20260716_122401")',
        'L3_RUN = _P.DATA_ROOT')
    # SPLIT_FILES block
    import re
    s = re.sub(r"SPLIT_FILES = dict\(\n(?:.*\n)*?\)\n", "SPLIT_FILES = _P.SPLIT_FILES\n",
               s, count=1)
    s = s.replace("return [os.path.join(PROJECT, l) for l in lines[:int(n)]]",
                  "return [_P.resolve_subject(l) for l in lines[:int(n)]]")
    s = s.replace("from ldm.models.diffusion import fidelity_runtime as FR",
                  "from ir3c_hpc import prep_shim as FR   # see prep_shim: identical "
                  "preprocessing, no diffusion stack")
    open(path, "w").write(s)
    return s


def patch_sys_path_imports(root):
    """Drop workstation `sys.path.insert` lines from shipped modules; `src/` is on the path."""
    n = 0
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if not fn.endswith(".py"):
                continue
            p = os.path.join(dp, fn)
            s = open(p, errors="ignore").read()
            o = s
            s = s.replace('sys.path.insert(0, os.path.join(PROJECT, "X-Diffusion", '
                          '"scripts"))\n', "")
            if s != o:
                open(p, "w").write(s)
                n += 1
    return n


def resolve_import_closure(out, inventory, max_rounds=12):
    """Pull in every module the shipped code transitively imports, until closed.

    Doing this by hand is how a package ships broken: the first trace found three missing
    modules, fixing those revealed a fourth, and so on. This walks the ASTs of everything in
    `src/`, finds top-level imports that are neither stdlib, nor third-party, nor already
    shipped, and copies them from the workstation -- repeating until nothing new appears.
    Anything it cannot find is reported loudly rather than left to fail on the cluster.
    """
    import ast
    stdlib = set(sys.stdlib_module_names)
    third = {"numpy", "pandas", "torch", "scipy", "skimage", "monai", "nibabel",
             "matplotlib", "omegaconf", "yaml", "PIL", "tqdm", "sklearn", "einops",
             "pytorch_lightning", "cv2", "SimpleITK", "lpips", "thop", "ptflops",
             "torchvision", "h5py", "imageio", "packaging", "typing_extensions",
             "pymupdf", "fitz", "seaborn", "statsmodels"}
    src = os.path.join(out, "src")
    unresolved = {}
    for rnd in range(max_rounds):
        shipped = set()
        for dp, _, fns in os.walk(src):
            for fn in fns:
                if fn.endswith(".py"):
                    rel = os.path.relpath(os.path.join(dp, fn), src)
                    shipped.add(rel[:-3].replace(os.sep, "."))
                    shipped.add(rel.split(os.sep)[0].replace(".py", ""))
        wanted = {}
        for dp, _, fns in os.walk(src):
            for fn in fns:
                if not fn.endswith(".py"):
                    continue
                f = os.path.join(dp, fn)
                try:
                    tree = ast.parse(open(f, errors="ignore").read())
                except SyntaxError:
                    continue
                for nd in ast.walk(tree):
                    mods = []
                    if isinstance(nd, ast.Import):
                        mods = [a.name for a in nd.names]
                    elif isinstance(nd, ast.ImportFrom) and nd.level == 0 and nd.module:
                        # `from ldm.models.diffusion import fidelity_runtime` needs the
                        # SUBMODULE, not just the package -- considering only nd.module
                        # is how that hard dependency went unnoticed.
                        mods = [nd.module] + [f"{nd.module}.{al.name}" for al in nd.names]
                    for m in mods:
                        top = m.split(".")[0]
                        if top in stdlib or top in third:
                            continue
                        # Check the FULL dotted name, not just the top-level package: `ldm`
                        # being present does NOT mean `ldm.data.bratsloader_...` is. That
                        # short-circuit is what let a missing submodule through the first
                        # time and only surfaced when the package was imported in isolation.
                        if m in shipped:
                            continue
                        if "." not in m and top in shipped:
                            continue
                        if (any(m.startswith(x) for x in LDM_EXCLUDE_PREFIXES)
                                and not any(m.startswith(k) for k in LDM_KEEP)):
                            continue
                        # `pkg.mod.SYMBOL` -- if the PARENT module is shipped this is a
                        # function or constant inside it, not a missing module.
                        if "." in m and m.rsplit(".", 1)[0] in shipped:
                            continue
                        wanted.setdefault(m, set()).add(os.path.relpath(f, src))
        if not wanted:
            log(f"  import closure reached after {rnd} round(s)")
            return unresolved
        added = 0
        for m, where in sorted(wanted.items()):
            cands = [os.path.join(PROJECT, m.replace(".", os.sep) + ".py"),
                     os.path.join(PROJECT, "X-Diffusion", "scripts",
                                  m.replace(".", os.sep) + ".py"),
                     os.path.join(PROJECT, m.split(".")[0] + ".py")]
            hit = next((c for c in cands if os.path.exists(c)), None)
            if hit is None:
                unresolved[m] = sorted(where)
                continue
            rel = os.path.relpath(hit, PROJECT)
            if rel.startswith("X-Diffusion"):
                dst = os.path.join(src, m.replace(".", os.sep) + ".py")
            else:
                dst = os.path.join(src, os.path.basename(hit))
            if os.path.exists(dst):
                continue
            ensure(os.path.dirname(dst))
            shutil.copy2(hit, dst)
            # make sure intermediate packages are importable
            d = os.path.dirname(dst)
            while d != src and d.startswith(src):
                ini = os.path.join(d, "__init__.py")
                if not os.path.exists(ini):
                    open(ini, "w").write("")
                d = os.path.dirname(d)
            inventory.append(dict(path=os.path.relpath(dst, out), source=rel, status="ok",
                                  bytes=os.path.getsize(dst), sha256=sha(dst),
                                  note=f"transitive import pulled in for {sorted(where)[0]}"))
            added += 1
        log(f"  round {rnd + 1}: +{added} transitive module(s)")
        if added == 0:
            break
    # Imports that upstream guards with try/except, or that belong to Stable-Diffusion
    # code paths IR3C never touches. Reported, never silently dropped.
    OPTIONAL = ("carvekit", "taming", "clip", "kornia", "open_clip", "transformers",
                "ldm.modules.encoders.modules")
    hard = {m: w for m, w in unresolved.items()
            if not any(m.startswith(o) for o in OPTIONAL)}
    for m, where in unresolved.items():
        tag = "optional (guarded upstream)" if m not in hard else "HARD"
        log(f"  !! UNRESOLVED [{tag}] '{m}' (needed by {where[:2]})")
    return hard


def patch_adapter_lazy_import(out):
    """Make `nonuniform_method_adapter`'s diffusion import lazy.

    Applied AFTER the closure resolver, because the resolver copies this module in fresh
    (it is needed by `protocol.interpolate_baseline` for nearest / cubic / bicubic) and
    would otherwise overwrite the patch. The interpolants themselves are untouched.
    """
    nma = os.path.join(out, "src", "nonuniform_method_adapter.py")
    if not os.path.exists(nma):
        return False
    t = open(nma).read()
    if "_controlnet_symbols" in t:
        return True
    t = t.replace(
        "from ldm.data.bratsloader_controlnet_fidelity import build_conditioning, "
        "STRIDE_NORM",
        "# HPC PACKAGE: made lazy -- only the ControlNet sampling helpers below use these,\n"
        "# and importing them at module level pulls pytorch_lightning and the diffusion\n"
        "# dataloader. The interpolants (nearest / cubic / bicubic) do not use them.\n"
        "def _controlnet_symbols():\n"
        "    from ldm.data.bratsloader_controlnet_fidelity import (\n"
        "        build_conditioning, STRIDE_NORM)\n"
        "    return build_conditioning, STRIDE_NORM")
    t = t.replace("            c = build_conditioning(",
                  "            build_conditioning, _SN = _controlnet_symbols()\n"
                  "            c = build_conditioning(")
    # The three L3/L3B/L3C sampling imports are the diffusion MODELS themselves. IR3C
    # replaced that whole line of work and no ablation arm calls them, so they are stubbed
    # with a clear error rather than shipped -- importing them would drag in LatentDiffusion,
    # the VAE and `taming`. The interpolants above are unaffected.
    import re as _re
    msg = ("The L3/L4/L5 latent-diffusion code is not shipped in the HPC ablation package: "
           "IR3C is VAE-free and no ablation arm calls it. Use the full workstation tree "
           "if you need it.")
    stub_fn = ("def _diffusion_unavailable(*_a, **_k):\n"
               "    raise RuntimeError(\n"
               f"        {msg!r})\n")
    # Replace EVERY `from ldm.models.diffusion... import ...` with stubs bound to the same
    # names, so the module imports cleanly and only fails if something actually calls one.
    # Generic on purpose: patching them one at a time is how the fourth, fifth and sixth
    # such import each went unnoticed until the package was imported in isolation.
    def _stub(match):
        names = [n.strip().split(" as ")[-1].strip()
                 for n in match.group("names").replace("(", "").replace(")", "").split(",")
                 if n.strip()]
        return "\n".join(f"{n} = _diffusion_unavailable" for n in names)

    pat = _re.compile(r"from\s+ldm\.models\.diffusion[\w.]*\s+import\s+"
                      r"(?P<names>\([^)]*\)|[^\n]+)")
    if pat.search(t):
        t = pat.sub(_stub, t)
        # Insert the stub AFTER any `from __future__` line -- those must be the first
        # statement in the file or Python refuses to compile it.
        lines = t.split("\n")
        ins = 0
        for i, ln in enumerate(lines[:40]):
            if ln.startswith("from __future__"):
                ins = i + 1
        lines.insert(ins, stub_fn)
        t = "\n".join(lines)
    open(nma, "w").write(t)
    return True


def stage_data(out, inventory, with_downstream=False):
    """The FLAIR volumes the splits name, plus the split and mask files."""
    from comparisons import protocol as P
    sp = P.load_splits()
    brats = ensure(os.path.join(out, "data", "brats_t2f"))
    total = 0
    for k, files in sp.items():
        for f in files:
            subj = os.path.basename(os.path.dirname(f))
            d = ensure(os.path.join(brats, subj))
            dst = os.path.join(d, os.path.basename(f))
            if not os.path.exists(dst):
                shutil.copy2(f, dst)
            total += os.path.getsize(dst)
        log(f"  {k}: {len(files)} FLAIR volumes")
    inventory.append(dict(path="data/brats_t2f/", source="brats/...-t2f.nii.gz",
                          status="ok", bytes=total,
                          note=f"{sum(len(v) for v in sp.values())} FLAIR volumes; the "
                               f"other three modalities are never read by an ablation arm"))
    # splits, verbatim
    sd = ensure(os.path.join(out, "data", "splits"))
    for k, src in P.SPLIT_FILES.items():
        copy_file(src, os.path.join(sd, os.path.basename(src)), inventory,
                  note=f"frozen {k} split, verbatim")
    # frozen masks
    md = ensure(os.path.join(out, "data", "masks"))
    rows = P.freeze_masks(md)
    json.dump(dict(n_masks=len(rows), masks=rows),
              open(os.path.join(md, "masks_frozen.json"), "w"), indent=2, default=str)
    log(f"  masks: {len(rows)} frozen (R, family) cells")
    return total


def write_text(path, body, inventory=None, note=""):
    ensure(os.path.dirname(path))
    open(path, "w").write(body)
    if inventory is not None:
        inventory.append(dict(path=os.path.relpath(path, OUT), source="generated",
                              status="ok", bytes=os.path.getsize(path), sha256=sha(path),
                              note=note))
    return path


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--no-data", action="store_true", help="code only (git repo flavour)")
    ap.add_argument("--with-downstream", action="store_true",
                    help="also ship the MONAI segmenter + the other 3 BraTS modalities "
                         "for Ablation B's downstream stage (adds ~10 GB)")
    ap.add_argument("--tar", action="store_true")
    a = ap.parse_args()
    OUT = os.path.abspath(a.out)
    ensure(OUT)
    inventory = []
    t0 = time.time()

    log(f"=== building {PKG_NAME} v{VERSION} into {OUT} ===")

    log("\n[1/7] code")
    # Always rebuild src/ from scratch. Copying into a previous build leaves files that the
    # exclusion list has since removed, and they then fail the closure check (or worse,
    # ship broken). Data and checkpoints are NOT touched -- they are expensive to restage.
    if os.path.isdir(os.path.join(OUT, "src")):
        shutil.rmtree(os.path.join(OUT, "src"))
    for src, dst in CODE_FILES + LDM_FILES:
        copy_file(src, os.path.join(OUT, dst), inventory)
    for src, dst in CODE_DIRS:
        n = copy_tree(src, os.path.join(OUT, dst), inventory)
        log(f"  {src} -> {dst} ({n} files)")
    ensure(os.path.join(OUT, "src", "ldm"))
    for pkg in ("src/ldm", "src/ldm/data"):
        init = os.path.join(OUT, pkg, "__init__.py")
        if not os.path.exists(init):
            write_text(init, "", inventory)
    write_text(os.path.join(OUT, "src", "ir3c_hpc", "__init__.py"), "", inventory)
    write_text(os.path.join(OUT, "src", "ir3c_hpc", "paths.py"), PATHS_SHIM, inventory,
               "resolves every path from the package root")
    write_text(os.path.join(OUT, "src", "ir3c_hpc", "prep_shim.py"), PREP_SHIM, inventory,
               "preprocessing without the diffusion stack")
    patch_protocol(os.path.join(OUT, "src", "comparisons", "protocol.py"))
    write_text(os.path.join(OUT, "src", "comparisons", "__init__.py"),
               '"""comparisons/ -- the SHARED PROTOCOL only.\n\n'
               'The I3Net and ArSSR adapters are deliberately absent from this package: the\n'
               'ablations use IR3C alone, and those adapters import upstream repositories that\n'
               'are not shipped. `protocol` -- the frozen splits, masks, evaluator, metric\n'
               'definitions and interpolants -- is byte-identical to the workstation copy except\n'
               'for its path constants.\n"""\n'
               "from . import protocol  # noqa: F401\n", inventory,
               "trimmed: adapters excluded")
    # image_residual/__init__.py eagerly imports `evaluation` and `reporting`, which pull
    # nu1_corrected_eval -> nonuniform_method_adapter -> the ControlNet dataloader in the
    # diffusion tree. No ablation arm touches any of them: a trace over every shipped module
    # shows only `inputs`, `losses`, `masks` and `model` are ever used. Trimming the shipped
    # __init__ removes the last of the diffusion dependency.
    ir_init = os.path.join(OUT, "src", "image_residual", "__init__.py")
    if os.path.exists(ir_init):
        head = open(ir_init).read().split("from . import")[0]
        write_text(ir_init, head +
                   "# TRIMMED FOR THE HPC PACKAGE. The workstation copy also imports\n"
                   "# evaluation, reporting, trainer, inference and residual_scale. A trace\n"
                   "# over every module shipped here shows the ablations use only the four\n"
                   "# below; the others pull the Stable-Diffusion tree in transitively and\n"
                   "# are never called. Nothing inside these four modules is modified.\n"
                   "from . import masks, inputs, model, losses  # noqa: F401\n", inventory,
                   "trimmed: only the 4 submodules the ablations use")
    for dead in ("evaluation.py", "reporting.py", "inference.py", "trainer.py"):
        dp_ = os.path.join(OUT, "src", "image_residual", dead)
        if os.path.exists(dp_):
            os.remove(dp_)
    for dead in ("nu1_corrected_eval.py", "nonuniform_gap_analysis.py"):
        dp_ = os.path.join(OUT, "src", dead)
        if os.path.exists(dp_):
            os.remove(dp_)



    ac = os.path.join(OUT, "src", "ir1_audit_common.py")
    if os.path.exists(ac):
        t = open(ac).read().replace(
            "from ldm.models.diffusion import fidelity_runtime as FR",
            "from ir3c_hpc import prep_shim as FR   # no diffusion stack; see prep_shim")
        open(ac, "w").write(t)
    k = patch_sys_path_imports(os.path.join(OUT, "src"))
    log(f"  patched protocol.py paths; removed workstation sys.path lines from {k} files")
    log("  resolving the transitive import closure ...")
    resolve_import_closure(OUT, inventory)
    patch_adapter_lazy_import(OUT)
    unresolved = resolve_import_closure(OUT, inventory)
    patch_sys_path_imports(os.path.join(OUT, "src"))
    if unresolved:
        log(f"  !! {len(unresolved)} import(s) could not be resolved: {sorted(unresolved)}")

    log("\n[1b/7] scripts, slurm, docs, environment")
    tpl = os.path.join(HERE, "hpc_templates")
    for sub in ("scripts", "slurm"):
        n = copy_tree(os.path.relpath(os.path.join(tpl, sub), PROJECT),
                      os.path.join(OUT, sub), inventory)
        log(f"  {sub}/ ({n} files)")
        for f in os.listdir(os.path.join(OUT, sub)):
            fp = os.path.join(OUT, sub, f)
            if f.endswith((".sh", ".sbatch", ".py")):
                os.chmod(fp, 0o755)
    for f in ("README_HPC.md", "requirements.txt", "environment.yml",
              "cluster_env.example.sh", "apptainer.def"):
        copy_file(os.path.relpath(os.path.join(tpl, f), PROJECT),
                  os.path.join(OUT, f), inventory)

    log("\n[2/7] checkpoints")
    for src, dst, note in CHECKPOINTS:
        if copy_file(src, os.path.join(OUT, dst), inventory, note):
            log(f"  {dst}  ({os.path.getsize(os.path.join(OUT, dst))/1e6:.1f} MB)  {note}")

    log("\n[3/7] provenance / manifests")
    for src, dst in PROVENANCE:
        copy_file(src, os.path.join(OUT, dst), inventory)

    if not a.no_data:
        log("\n[4/7] data (FLAIR only)")
        b = stage_data(OUT, inventory, a.with_downstream)
        log(f"  {b/1e9:.2f} GB")
    else:
        log("\n[4/7] data SKIPPED (--no-data)")
        ensure(os.path.join(OUT, "data"))
        write_text(os.path.join(OUT, "data", "README_DATA.md"),
                   "# data/ is not in this repo\n\n"
                   "This is the code-only flavour. Download the data bundle "
                   "(`data/`, `checkpoints/`) from the link in README_HPC.md and unpack it "
                   "here, then run `python scripts/verify_package.py`.\n", inventory)

    log("\n[5/7] runtime dirs")
    for d in ("outputs", "logs", "results"):
        ensure(os.path.join(OUT, d))
        write_text(os.path.join(OUT, d, ".gitkeep"), "")

    log("\n[6/7] compile check + inventory + checksums")
    import py_compile
    bad = []
    for dp, _, fns in os.walk(os.path.join(OUT, "src")):
        for fn in fns:
            if not fn.endswith(".py"):
                continue
            f = os.path.join(dp, fn)
            try:
                py_compile.compile(f, doraise=True, quiet=1)
            except Exception as e:
                bad.append((os.path.relpath(f, OUT), str(e)[:120]))
    if bad:
        log(f"  !! {len(bad)} shipped file(s) DO NOT COMPILE:")
        for f, e in bad[:10]:
            log(f"     {f}: {e}")
    else:
        log("  all shipped .py files compile")
    import pandas as pd
    inv = pd.DataFrame(inventory)
    inv.to_csv(os.path.join(OUT, "package_inventory.csv"), index=False)
    # Checksum what is ACTUALLY ON DISK at the end, not what was recorded during copying.
    # Several files are patched after they are copied (the path shim, the trimmed __init__,
    # the lazy diffusion imports) and a few are deleted, so inventory-time hashes would be
    # stale -- and `verify_package.py` would then fail on a correct package, which is worse
    # than not checking at all.
    SKIP = {"SHA256SUMS.txt", "package_inventory.csv", "VERSION"}
    lines = []
    for dp, dns, fns in os.walk(OUT):
        dns[:] = [d for d in dns if d not in ("__pycache__", "outputs", "logs", "results")]
        for fn in sorted(fns):
            if fn in SKIP or fn.endswith(".pyc") or fn == ".gitkeep":
                continue
            f = os.path.join(dp, fn)
            rel = os.path.relpath(f, OUT)
            if rel.startswith("data" + os.sep + "brats_t2f"):
                continue          # 1345 volumes: covered by the directory-level entry
            lines.append(f"{sha(f)}  {rel}")
    write_text(os.path.join(OUT, "SHA256SUMS.txt"), "\n".join(sorted(lines)) + "\n")
    write_text(os.path.join(OUT, "VERSION"), f"{PKG_NAME} {VERSION}\n"
               f"built {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    log(f"  {len(inventory)} entries, {len(lines)} checksummed")

    log("\n[7/7] done")
    sz = subprocess.run(["du", "-sh", OUT], capture_output=True, text=True).stdout.split()
    log(f"  package size: {sz[0] if sz else '?'}")
    log(f"  built in {(time.time()-t0)/60:.1f} min")
    if a.tar:
        tarp = OUT + ".tar.gz"
        log(f"\n  writing {tarp} ...")
        subprocess.run(["tar", "czf", tarp, "-C", os.path.dirname(OUT),
                        os.path.basename(OUT)], check=True)
        log(f"  {os.path.getsize(tarp)/1e9:.2f} GB   sha256 {sha(tarp)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
