"""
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
