"""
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
