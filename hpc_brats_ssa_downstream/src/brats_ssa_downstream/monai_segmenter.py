"""Frozen native MONAI ``brats_mri_segmentation`` SegResNet wrapper.

Faithful to ``configs/inference.json``: channel-wise nonzero intensity
normalisation, sliding-window inference, per-channel sigmoid.  Returns the raw
three-channel probabilities and the raw (independently thresholded) TC/WT/ET
masks.  Nesting closure and label-map construction live in
:mod:`segmentation_postprocessing` so that raw and final are never conflated.

Input modality order is the bundle order: T1c, T1(n), T2(w), FLAIR(T2F).
"""
from __future__ import annotations

import json
from typing import Dict, Tuple

import numpy as np
import nibabel as nib
import torch


def load_inference_cfg(bundle_root: str) -> dict:
    import os
    with open(os.path.join(bundle_root, "configs", "inference.json")) as f:
        return json.load(f)


class MonaiBratsFixedSegmenter:
    """Fixed pretrained MONAI SegResNet, native PyTorch/CUDA, frozen (no grad)."""

    OUT = {0: "TC", 1: "WT", 2: "ET"}

    def __init__(self, bundle_root: str, checkpoint_path: str, infer_cfg: dict,
                 device: str = "cuda:0", amp: bool = True):
        from monai.networks.nets import SegResNet
        from monai.transforms import NormalizeIntensity
        nd = dict(infer_cfg["network_def"]); nd.pop("_target_", None)
        self.device = device
        self.amp = bool(amp)
        self.roi = tuple(infer_cfg["inferer"]["roi_size"])
        self.overlap = float(infer_cfg["inferer"]["overlap"])
        self.net = SegResNet(**nd)
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = ck["model"] if (isinstance(ck, dict) and "model" in ck) else ck
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        self.load_report = dict(missing=list(missing), unexpected=list(unexpected))
        self.net = self.net.to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.norm = NormalizeIntensity(nonzero=True, channel_wise=True)

    def _stack(self, t1c, t1n, t2w, t2f) -> torch.Tensor:
        arrs = []
        for p in [t1c, t1n, t2w, t2f]:                       # bundle order T1c,T1,T2,FLAIR
            arrs.append(np.asarray(nib.load(p).dataobj, dtype=np.float32))
        x = np.stack(arrs, 0)                                # (4,H,W,D)
        x = np.asarray(self.norm(x), dtype=np.float32)       # channel-wise nonzero normalise
        return torch.as_tensor(np.ascontiguousarray(x))[None]

    @torch.inference_mode()
    def predict_probabilities(self, t1c, t1n, t2w, t2f) -> Tuple[np.ndarray, dict]:
        """Return raw 3-channel probabilities ``(3,H,W,D)`` and geometry meta."""
        from monai.inferers import sliding_window_inference
        x = self._stack(t1c, t1n, t2w, t2f).to(self.device)
        with torch.autocast("cuda", enabled=self.amp and str(self.device).startswith("cuda")):
            logits = sliding_window_inference(x, roi_size=self.roi, sw_batch_size=1,
                                              overlap=self.overlap, predictor=self.net)
        prob = torch.sigmoid(logits.float())[0].cpu().numpy().astype(np.float32)  # (3,H,W,D)
        ref = nib.load(t2f)
        meta = dict(affine=ref.affine, shape=tuple(int(s) for s in prob.shape[1:]))
        return prob, meta

    def predict_raw_masks(self, t1c, t1n, t2w, t2f, threshold: float = 0.5
                          ) -> Tuple[Dict[str, np.ndarray], np.ndarray, dict]:
        """Return raw boolean TC/WT/ET masks, the probabilities, and geometry meta."""
        from .segmentation_postprocessing import probabilities_to_raw_masks
        prob, meta = self.predict_probabilities(t1c, t1n, t2w, t2f)
        raw = probabilities_to_raw_masks(prob, threshold=threshold)
        return raw, prob, meta
