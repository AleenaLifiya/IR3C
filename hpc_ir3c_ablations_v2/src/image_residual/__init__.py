"""
image_residual — IR1 Hard-Anchored Image-Space Residual 3D U-Net.

experiment_id : IR1
method_name   : hard_anchored_image_residual_unet
display_name  : IR1 — Hard-Anchored Image-Space Residual 3D U-Net
model_family  : direct_image_space_reconstruction

A NEW model family (not L3D / L6 / ControlNet). Treats DIRECT image-space linear
interpolation as a hard anchor and predicts only a bounded, mask-conditioned
correction, avoiding the frozen Stable-Diffusion VAE entirely.
"""
# TRIMMED FOR THE HPC PACKAGE. The workstation copy also imports
# evaluation, reporting, trainer, inference and residual_scale. A trace
# over every module shipped here shows the ablations use only the four
# below; the others pull the Stable-Diffusion tree in transitively and
# are never called. Nothing inside these four modules is modified.
from . import masks, inputs, model, losses  # noqa: F401
