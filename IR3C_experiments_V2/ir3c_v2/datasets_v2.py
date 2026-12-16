"""
ir3c_v2/datasets_v2.py
======================
Read-only access to the OAIZIB and IXI-tiny experiment protocols, so every Stage-2 model
gets EXACTLY the data the corresponding IR3C fine-tuning run used:

  * the same split files (subject identities, not a fresh draw);
  * the same preprocessing, orientation handling, resampling and intensity normalisation;
  * the same frozen evaluation masks (one per (R, family), shared by every method);
  * the same foreground evaluation mask, metric definitions and aggregation unit;
  * the same through-plane degradation (slice selection along the acquired axis).

Nothing here re-implements any of that. `ir3c_oaizib.protocol_oaizib` and
`ir3c_ixi.protocol_ixi` are imported unchanged; this module only selects the correct run
directory and presents one uniform interface.

Reference IR3C runs (decided and documented in stage0_audit/STAGE0_AUDIT_AND_PLAN.md §2.2):

    OAIZIB : runs/IR3C_OAIZIB_09Sept_fulltrain   (A_native 384x384x160, 374/30/103)
    IXI    : runs/IR3C_IXItiny_08Sept            (44x55x83, 436/30/100)
"""
from __future__ import annotations
import json
import os

import numpy as np

from .v2paths import PROJECT, OAIZIB_RUN, IXI_RUN, CKPT

# The OAIZIB protocol reads its run id from the environment at import time.
os.environ.setdefault("IR3C_OAIZIB_RUN_ID", "IR3C_OAIZIB_09Sept_fulltrain")


class DatasetSpec:
    """One uniform view of a target dataset's frozen protocol."""

    def __init__(self, key):
        self.key = key
        if key == "OAIZIB":
            from ir3c_oaizib import protocol_oaizib as PO
            self.P = PO
            self.run_dir = OAIZIB_RUN
            self.run_id = PO.RUN_ID
            self.config = os.path.join(
                PROJECT, "configs",
                "IR3C_OAIZIB_09Sept_fulltrain_experiment_config.yaml")
            self.ir3c_checkpoint = CKPT["IR3C_OAIZIB"]
            self.pipeline = self._selected_pipeline()
            self.D = int(PO.DEPTH)                          # 160
            self.in_plane = tuple(PO.in_plane(self.pipeline))
            self.mask_prefix = "oaizib"
            self.results_csv = os.path.join(
                self.run_dir, f"{self.run_id}_results_per_volume.csv")
            self.subject_key = "subject"
        elif key == "IXI":
            from ir3c_ixi import protocol_ixi as PI
            self.P = PI
            self.run_dir = IXI_RUN
            self.run_id = PI.RUN_ID
            self.config = os.path.join(
                PROJECT, "configs", "IR3C_IXItiny_08Sept_experiment_config.yaml")
            self.ir3c_checkpoint = CKPT["IR3C_IXI"]
            self.pipeline = None
            self.D = int(PI.DEPTH)                          # 83
            self.in_plane = (int(PI.IN_PLANE_H), int(PI.IN_PLANE_W))
            self.mask_prefix = "ixi"
            self.results_csv = os.path.join(
                self.run_dir, f"{self.run_id}_results_per_volume.csv")
            self.subject_key = "subject"
        else:
            raise KeyError(key)

    # ---------------------------------------------------------------- pipeline
    def _selected_pipeline(self):
        f = os.path.join(self.run_dir, f"{self.run_id}_preprocessing_selection.json")
        if os.path.exists(f):
            sel = json.load(open(f))
            for k in ("selected", "selected_pipeline", "pipeline", "chosen"):
                if k in sel:
                    self.P.set_pipeline(str(sel[k]))
                    return str(sel[k])
        self.P.set_pipeline("A_native")
        return "A_native"

    # ---------------------------------------------------------------- splits
    def splits(self):
        return self.P.load_splits(self.run_dir)

    def subject_of(self, path):
        return self.P.subject_of(path)

    # ---------------------------------------------------------------- masks
    def frozen_masks(self, split_name):
        """{'R4_U0': [retained indices], ...} exactly as the IR3C run froze them."""
        return self.P.load_frozen_masks(self.run_dir, split_name)

    def grid(self, strides, families, split_name="test"):
        """[(R, family, ret)] from the FROZEN mask file where available, else rebuilt by
        the identical generator (same frozen family seeds, same depth)."""
        try:
            fr = self.frozen_masks(split_name)
        except Exception:
            fr = {}
        fs = self.P.family_seeds()
        out = []
        for R in strides:
            for fam in families:
                key = f"R{R}_{fam}"
                ret = (list(fr[key]) if key in fr
                       else list(self.P.build_mask(int(R), fam, fs, self.D)))
                out.append((int(R), str(fam), [int(z) for z in ret]))
        return out

    def val_matrix(self, strides=(2, 4, 8), families=None):
        fams = list(families or self.P.FAMILIES)
        return self.grid(list(strides), fams, "val")

    # ---------------------------------------------------------------- data
    def prepare(self, files):
        return (self.P.prepare(files, self.D, self.pipeline) if self.key == "OAIZIB"
                else self.P.prepare(files, self.D))

    def prepare_one(self, path):
        return (self.P.prepare_one(path, self.D, self.pipeline) if self.key == "OAIZIB"
                else self.P.prepare_one(path, self.D))

    # ---------------------------------------------------------------- scoring
    def evaluate_volume(self, pred, gt, ret, region="missing"):
        return self.P.evaluate_volume(pred, gt, ret, self.D, region)

    def interpolate_baseline(self, gt, ret, kind):
        return self.P.interpolate_baseline(gt, ret, kind, self.D)

    def missing_of(self, ret):
        return self.P.missing_of(ret, self.D)

    # ---------------------------------------------------------------- fine-tune protocol
    def finetune_protocol(self):
        """The IR3C fine-tuning settings this dataset's baselines must match on the
        SHARED axes: data exposure, split, degradation, validation cadence, patience,
        checkpoint-selection rule and maximum budget. Optimiser, learning rate and
        architecture-specific sampling stay native to each baseline."""
        sel = json.load(open(os.path.join(
            self.run_dir, f"{self.run_id}_selected_checkpoint.json")))
        return dict(
            dataset=self.key,
            reference_run=os.path.relpath(self.run_dir, PROJECT),
            source_checkpoint=sel["source_checkpoint"],
            init_from="BraTS-pretrained checkpoint, then fine-tuned on the target dataset",
            trainable="all layers",
            max_epochs=int(sel["max_epochs"]),
            patience=int(sel["patience"]),
            val_every_epochs=1,
            steps_per_epoch_ir3c=int(sel["steps_per_epoch"]),
            ir3c_total_steps=int(sel["total_steps"]),
            ir3c_batch_size=int(sel.get("batch_size", 0)) or None,
            ir3c_lr=float(sel["initial_lr"]),
            ir3c_scheduler=sel["scheduler"],
            selection_objective="max macro foreground PSNR on missing slices",
            selection_guardrail="macro_ssim >= linear_macro_ssim - 0.01",
            step0_is_candidate=True,
            precision="AMP where the method's own recipe uses it; fp32 otherwise",
            seed=42,
        )


class LazyPreps:
    """A list-like view over prepared volumes with a BOUNDED LRU cache.

    Every Stage-2 sampler indexes `preps[i]["vol01"]`, so this is a drop-in replacement for
    the eager `list(prepare(files))`. It exists because an OAIZIB training volume is 94 MB
    and eagerly preparing all 374 costs ~35 GB of host RAM on a unified-memory machine
    where that RAM is also the GPU's. The project has already been bitten by exactly this:
    eager loading in the UQ work stalled training at 24 s/step with the GPU idle.

    `cap=None` keeps everything (correct for IXI, where a volume is 0.8 MB).
    """

    def __init__(self, ds, files, cap=None, disk_cache=None):
        self.ds = ds
        self.files = list(files)
        self.cap = cap
        self._c = {}
        # A DISK cache on top of the in-RAM one. Without it, a sampler that draws more
        # distinct subjects per step than `cap` thrashes: every miss re-decodes and
        # re-normalises a NIfTI. That is not hypothetical -- SAINT draws 120 random
        # subjects per step against a 48-volume cache and ran at 81 s/step on OAIZIB
        # (~45x slower than IXI), projecting to 13 days for one model. Prepared volumes
        # are written once as .npy and memory-mapped thereafter, so repeat access costs a
        # page fault instead of a decode. `verify_disk_cache` proves the cached array is
        # bit-identical to `prepare_one` before any of it is used.
        self.disk_cache = disk_cache
        if disk_cache:
            os.makedirs(disk_cache, exist_ok=True)

    def _cache_path(self, i):
        return os.path.join(self.disk_cache,
                            f"{self.ds.subject_of(self.files[i])}.npy")

    def _prepare_cached(self, i):
        """prepare_one(i), via the memory-mapped disk cache when one is configured."""
        if not self.disk_cache:
            return self.ds.prepare_one(self.files[i])
        cp = self._cache_path(i)
        if os.path.exists(cp):
            p = dict(vol01=np.load(cp, mmap_mode="r"),
                     subject=self.ds.subject_of(self.files[i]), path=self.files[i])
            return p
        p = self.ds.prepare_one(self.files[i])
        # The temp name must end in .npy: np.save silently APPENDS the suffix otherwise,
        # and the atomic rename then looks for a file that does not exist.
        tmp = cp + f".tmp{os.getpid()}.npy"
        np.save(tmp, np.ascontiguousarray(p["vol01"], dtype=np.float32))
        os.replace(tmp, cp)          # atomic: a killed job cannot leave a partial file
        p["vol01"] = np.load(cp, mmap_mode="r")
        return p

    def verify_disk_cache(self, n=2):
        """The cached arrays are bit-identical to `prepare_one`. Run before trusting it."""
        if not self.disk_cache:
            return dict(enabled=False)
        out = []
        for i in range(min(n, len(self.files))):
            ref = self.ds.prepare_one(self.files[i])["vol01"]
            got = np.asarray(self._prepare_cached(i)["vol01"])
            out.append(dict(subject=self.ds.subject_of(self.files[i]),
                            identical=bool(np.array_equal(ref, got)),
                            max_abs_diff=float(np.abs(ref - got).max()),
                            shape=list(got.shape)))
        return dict(enabled=True, checked=out,
                    all_identical=all(o["identical"] for o in out))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        i = int(i)
        if i in self._c:
            if self.cap is not None:
                v = self._c.pop(i)
                self._c[i] = v
            return self._c[i]
        p = self._prepare_cached(i)
        if self.cap is not None and len(self._c) >= int(self.cap):
            self._c.pop(next(iter(self._c)))
        self._c[i] = p
        return p

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def subjects(self):
        return [self.ds.subject_of(f) for f in self.files]


_CACHE = {}


def get(key):
    if key not in _CACHE:
        _CACHE[key] = DatasetSpec(key)
    return _CACHE[key]
