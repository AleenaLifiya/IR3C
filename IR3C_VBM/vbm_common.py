"""
IR3C_VBM/vbm_common.py
======================
Shared pieces of the IR3C voxel-based-morphometry (VBM) analysis, modelled on Fig. 5a of
Kang et al., "Deep learning-based 3D inpainting of brain MR images", Sci. Rep. 11:1673
(2021) (`aspirational_figures/p_406.pdf`).

What the paper did (SPM12 + FreeSurfer, 1 mm T1, x86 MATLAB)          What we do here
---------------------------------------------------------------      -----------------------------
SPM12 unified segmentation (TPM priors + GMM + bias field)           TPM-prior GMM EM (no bias field)
DARTEL non-linear normalisation + Jacobian modulation                none: IXI-tiny is already affine
                                                                     in MNI space -> GM *density*
10 mm FWHM Gaussian smoothing                                        8 mm FWHM (voxels are 2.2-4.1 mm)
voxel-wise t-test, TIV covariate                                     paired t-test (TIV is identical
                                                                     within a pair, so it cancels)
p < 0.005 FWE, k >= 100 voxels (1.5 mm iso = 338 mm^3)               p < 0.005 FWE by sign-flip max-T
                                                                     permutation, k >= 338 mm^3
BrainNet-style cortical surface render                               nilearn vol_to_surf on fsaverage

Nothing outside `IR3C_VBM/` and `runs/IR3C_VBM/` is written. The IR3C source run
`runs/IR3C_IXItiny_08Sept/` is read only.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
PYLIB = os.path.join(HERE, "_pylib")            # nilearn + sklearn, isolated (--no-deps)
for p in (PYLIB, PROJECT):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(PROJECT, "runs", "IR3C_VBM")
SRC_RUN = os.path.join(PROJECT, "runs", "IR3C_IXItiny_08Sept")
IXI_LABEL = os.path.join(PROJECT, "IXI_tiny", "label")

# compared against "reference". Classical + IR3C come from stage 1; the deep-learning
# baselines (IXI-fine-tuned in IR3C_experiments_V2 Stage 2) from stage 1b.
CLASSICAL = ["linear", "bicubic", "IR3C_IXI"]
DL_BASELINES = ["I3Net", "ArSSR", "DCSRN", "DCSRNmix", "SAINT"]
METHODS = ["linear", "bicubic"] + DL_BASELINES + ["IR3C_IXI"]
METHOD_LABEL = {"linear": "Linear interpolation", "bicubic": "Bicubic interpolation",
                "I3Net": "I3Net", "ArSSR": "ArSSR", "DCSRN": "DCSRN",
                "DCSRNmix": "DCSRN (mixed)", "SAINT": "SAINT",
                "IR3C_IXI": "IR3C (proposed)", "reference": "Reference"}
STRIDES = [2, 4, 8]
FAMILY = "U0"                                   # uniform decimation, as in the paper
TISSUES = ["CSF", "GM", "WM"]

FWHM_MM = 8.0
P_FWE = 0.005
K_MM3 = 100 * 1.5 ** 3                          # paper's cluster extent, in mm^3
N_PERM = 5000


def label_path(subject):
    return os.path.join(IXI_LABEL, f"{subject}_label.nii.gz")


# --------------------------------------------------------------------------- #
#  tissue priors: MNI152 GM/WM templates resampled onto the IXI-tiny grid
# --------------------------------------------------------------------------- #
def tissue_priors(ref_img):
    """CSF/GM/WM prior probabilities on `ref_img`'s grid (affine-aware resampling).
    CSF = MNI brain-mask probability minus GM minus WM, floored at a small epsilon so no
    class is ever impossible."""
    from nilearn import datasets, image
    gm = datasets.load_mni152_gm_template(resolution=1)
    wm = datasets.load_mni152_wm_template(resolution=1)
    br = datasets.load_mni152_brain_mask(resolution=1)
    r = lambda im, interp: image.resample_to_img(im, ref_img, interpolation=interp,
                                                 force_resample=True, copy_header=True
                                                 ).get_fdata().astype(np.float32)
    g, w, b = r(gm, "continuous"), r(wm, "continuous"), r(image.smooth_img(br, 3), "continuous")
    g, w = np.clip(g, 0, 1), np.clip(w, 0, 1)
    c = np.clip(b - g - w, 0, 1)
    pri = np.stack([c, g, w], 0) + 0.02
    return pri / pri.sum(0, keepdims=True)


# --------------------------------------------------------------------------- #
#  segmentation: SPM-style "unified" GMM with spatial priors, minus bias/warp
# --------------------------------------------------------------------------- #
def segment(vol, brain, priors, n_iter=40):
    """Posterior CSF/GM/WM probabilities for intensities `vol` inside `brain`.

    p(k | x_i) ∝ prior_k(i) * N(x_i; mu_k, sigma_k), EM on (mu, sigma) only — the same
    generative model as SPM's unified segmentation with the bias field and the
    deformation held fixed. Applied with identical settings to the reference and to every
    reconstruction, so any difference in the output is caused by the image, not the tool.
    Returns float32 (3, *vol.shape), zero outside the brain mask.
    """
    x = vol[brain].astype(np.float64)
    P = priors[:, brain].astype(np.float64)
    q = P.copy()
    # init: prior-weighted moments, ordered CSF < GM < WM (T1 contrast)
    for _ in range(n_iter):
        w = q.sum(1) + 1e-12
        mu = (q * x).sum(1) / w
        var = (q * (x - mu[:, None]) ** 2).sum(1) / w + 1e-6
        ll = -0.5 * (x - mu[:, None]) ** 2 / var[:, None] - 0.5 * np.log(var[:, None])
        ll += np.log(P)
        ll -= ll.max(0, keepdims=True)
        q = np.exp(ll)
        q /= q.sum(0, keepdims=True)
    out = np.zeros((3,) + vol.shape, np.float32)
    out[:, brain] = q.astype(np.float32)
    return out, dict(mu=mu.tolist(), sd=np.sqrt(var).tolist())


def fwhm_to_sigma_vox(fwhm_mm, zooms):
    return [fwhm_mm / (2.0 * np.sqrt(2.0 * np.log(2.0))) / z for z in zooms]


# --------------------------------------------------------------------------- #
#  reusable paired VBM test (same maths as stage2_stats.py), for follow-up studies
# --------------------------------------------------------------------------- #
def smooth_stack(stack, zooms, fwhm_mm=FWHM_MM):
    from scipy import ndimage
    sig = fwhm_to_sigma_vox(fwhm_mm, zooms)
    return np.stack([ndimage.gaussian_filter(s, sig, mode="constant") for s in stack])


def vbm_paired_test(ref_s, x_s, amask, key, zooms, n_perm=N_PERM, p_fwe=P_FWE,
                    k_mm3=K_MM3, device="cuda"):
    """ref_s, x_s: smoothed (n, *grid) stacks. Paired t on d = x - ref inside amask,
    sign-flip max-|t| FWE (seeded per `key`), cluster extent k_mm3, separately +/-.
    Returns (tmap, thresholded tmap, summary dict)."""
    import zlib
    import torch
    from scipy import ndimage
    vox = float(np.prod(zooms))
    k_vox = int(np.ceil(k_mm3 / vox))
    d = x_s - ref_s
    dv = torch.from_numpy(d[:, amask]).to(device)
    n = dv.shape[0]
    tv = dv.mean(0) / (dv.std(0, unbiased=True).clamp_min(1e-12) / np.sqrt(n))
    gen = torch.Generator(device=device).manual_seed(20261014 + zlib.crc32(key.encode()))
    Q = (dv ** 2).sum(0)
    null = []
    for b in range(0, n_perm, 250):
        nb = min(250, n_perm - b)
        sg = torch.randint(0, 2, (nb, n), generator=gen, device=device).float() * 2 - 1
        S = sg @ dv
        var = ((Q - S ** 2 / n) / (n - 1)).clamp_min(1e-20)
        null.append(((S / n) / torch.sqrt(var / n)).abs().max(1).values)
    tcrit = float(np.quantile(torch.cat(null).cpu().numpy(), 1 - p_fwe))
    tmap = np.zeros(amask.shape, np.float32)
    tmap[amask] = tv.cpu().numpy()

    def keep(m):
        lab, nl = ndimage.label(m, structure=np.ones((3, 3, 3)))
        if nl == 0:
            return m
        sz = ndimage.sum(m, lab, index=np.arange(1, nl + 1))
        return np.isin(lab, np.where(sz >= k_vox)[0] + 1)
    pos, neg = keep(tmap > tcrit), keep(tmap < -tcrit)
    thr = np.where(pos | neg, tmap, 0).astype(np.float32)
    return tmap, thr, dict(t_crit_fwe=tcrit, t_min=float(tmap[amask].min()),
                           t_max=float(tmap[amask].max()),
                           sig_frac_of_mask=float((pos | neg).sum() / amask.sum()),
                           sig_pos_ml=pos.sum() * vox / 1000, sig_neg_ml=neg.sum() * vox / 1000,
                           mean_abs_dprob=float(np.abs(d[:, amask]).mean()))
