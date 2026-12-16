"""
ir3c_oaizib --- the `IR3C_OAIZIB_09Sept` experiment package.

    frozen IR3C checkpoint --+--> zero-shot on the OAIZIB official TEST split
                             |
                             +--> fine-tune on OAIZIB imagesTr
                                  -> selected on an OAIZIB VALIDATION subset of imagesTr
                                  -> evaluated on the SAME official TEST split and masks

Everything that defines a *result* -- preprocessing recipe, mask generator, mask family
seeds, metric implementations, interpolation baselines (including bicubic), checkpoint
selection rule, seeding -- is imported from the IR3C modules and used unchanged. This
package only adds the OAIZIB-specific interface facts and the OAIZIB-specific
preprocessing decision.

Nothing under `comparisons/`, `image_residual/`, `ir2_*`, `ir1_audit_common.py`,
`nonuniform_method_adapter.py`, `ir3c_oai/`, `ir3c_ixi/`, `OAIZIB_dataset/` or any
`runs/brats_*`, `runs/IR3C_OAI_08Sept`, `runs/IR3C_IXItiny_08Sept` directory is written
to or modified. Verified by `python -m ir3c_oaizib.verify_isolation`.

NO downstream task (segmentation / classification) is performed; the OAIZIB
`labelsTr/` and `labelsTs/` cartilage-and-bone masks are never read.
"""
import os as _os
RUN_ID = _os.environ.get("IR3C_OAIZIB_RUN_ID", "IR3C_OAIZIB_09Sept")
