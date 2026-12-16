"""
ir3c_ablation1
==============
IR3C_brats_ablation1 --- how much does the interpolation used to build IR3C's initial
reconstruction x0 change the final trained reconstruction?

NOTHING in this package modifies a historical experiment. The base IR3 implementation
(`ir2_components.py`, `ir2_trainer.py`, `run_ir2.py`), the shared IR3C protocol
(`comparisons/`), `image_residual/`, `nonuniform_method_adapter.py` and every existing run
directory are imported READ-ONLY. The two functions whose bodies hard-code linear
interpolation are re-implemented here as faithful copies with that single line parameterised;
everything else (loss, channel builders, bounded-tanh residual, clip, hard anchor,
architecture, optimiser, schedule, metrics, masks, splits) is the historical code object.

Audit: ../IR3C_BRATS_ABLATION1_AUDIT.md
"""
EXPERIMENT_ID = "IR3C_brats_ablation1"
PARENT_EXPERIMENT = "IR3C"
VARIANTS = ("linear", "nearest", "cubic", "bilinear", "bicubic")
