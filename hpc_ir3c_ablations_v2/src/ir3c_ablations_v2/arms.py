"""
ir3c_ablations_v2/arms.py
=========================
The Ablation A arm registry (`IR3C_ablations_V2.md` §3.2).

Ablation A -- "does the anchor earn its place?" -- separates three things IR3C's design
bundles together:

  1. the ANCHOR      -- predicting a correction TO x0 instead of predicting the image
  2. the BOUND       -- residual_scale * tanh(.), which caps the correction at +/-0.5849
  3. the ZERO-INIT   -- at step 0 the model output is EXACTLY x0

| arm              | anchor | bound   | head init | composition                       |
|------------------|--------|---------|-----------|-----------------------------------|
| A0_ir3c (reused) | yes    | s*tanh  | zero      | clamp(x0 + m*s*tanh(raw))         |
| A1_unbounded     | yes    | none    | zero      | clamp(x0 + m*raw)                 |
| A2_nonzero_init  | yes    | s*tanh  | default   | clamp(x0 + m*s*tanh(raw))         |
| A3_direct        | no     | none    | default   | clamp(raw)                        |

Clean contrasts (state these, do not overclaim):
    A0 - A1  isolates the BOUND                    (clean)
    A0 - A2  isolates the ZERO-INIT identity       (clean)
    A2 - A3  the ANCHOR, but A3 also drops the bound   (PARTLY confounded)
    A0 - A3  IR3C vs direct prediction -- the headline, confounded by construction

Ablations B and C from the same document are NOT implemented here and are NOT run.
"""
from __future__ import annotations

ABLATION = "A_anchor"
EXPERIMENT_ID = "IR3C_brats_ablation_v2_A_anchor"

# Ablations B and C are DEFINED here but are NOT part of IR3C_experiments_V2 Stage 4, which
# scopes the local run to Ablation A only. They exist so the portable HPC package can run
# the full set from `IR3C_ablations_V2.md` on a cluster, where the arms are independent and
# map onto a Slurm job array. `run_ablation_a.py` cannot construct them: it reads only ARMS.

CONTROL = "A0_ir3c"

ARMS = {
    "A0_ir3c": dict(
        anchor=True, bound="tanh", head_init="zero", reused=True,
        control=True,
        description="IR3C exactly as published. REUSED from "
                    "runs/IR3C_brats_ablation1/checkpoints/linear/epoch025.pt, not "
                    "retrained -- it is the same protocol, the same shared seed-42 "
                    "initialisation and the same 25-epoch budget.",
        declared_keys=[]),
    "A1_unbounded": dict(
        anchor=True, bound=None, head_init="zero", reused=False, control=False,
        description="Delete residual_scale*tanh(.): delta = raw. The zero-init head is "
                    "kept, so the step-0 identity x_pred == x0 still holds exactly. "
                    "grad_clip stays at 1.0; if this destabilises, the divergence IS the "
                    "result and the learning rate is not lowered.",
        declared_keys=["arm_bound"]),
    "A2_nonzero_init": dict(
        anchor=True, bound="tanh", head_init="default", reused=False, control=False,
        description="Identical to A0 except the 1x1x1 head uses PyTorch's default Conv3d "
                    "initialisation (Kaiming uniform) drawn from a dedicated "
                    "torch.Generator(42). The UNet body loads the shared init unchanged "
                    "and its sha256 is asserted identical to A0's body sha; only the head "
                    "differs. At step 0 the output is NOT x0 -- the measured "
                    "max|x_pred - x0| is recorded rather than asserted to be zero.",
        declared_keys=["arm_head_init"]),
    "A3_direct": dict(
        anchor=False, bound=None, head_init="default", reused=False, control=False,
        description="The head output IS the reconstruction: no x0 addition and no "
                    "missing-mask gating. The six input channels are UNCHANGED, so x0 is "
                    "still available to the network on channel 1; it simply is not "
                    "hard-wired into the output. delta := x_pred - x0 (the implied "
                    "residual) so the 0.001*mean|delta| term keeps the same functional "
                    "form across arms. hardcopy=True at inference, as for every arm.",
        declared_keys=["arm_anchor", "arm_bound", "arm_head_init"]),
}

TRAIN_ARMS = [k for k, v in ARMS.items() if not v["reused"]]
ALL_ARMS = list(ARMS)

CONTRASTS = [
    dict(pair=("A0_ir3c", "A1_unbounded"), isolates="the bound",
         clean=True, note="anchor and head init held"),
    dict(pair=("A0_ir3c", "A2_nonzero_init"), isolates="the zero-init identity",
         clean=True, note="anchor and bound held"),
    dict(pair=("A2_nonzero_init", "A3_direct"), isolates="the anchor",
         clean=False, note="PARTLY: A3 also drops the bound"),
    dict(pair=("A0_ir3c", "A3_direct"), isolates="IR3C vs direct prediction",
         clean=False, note="the headline; confounded by construction"),
]

# Pre-registration, recorded BEFORE training (IR3C_ablations_V2.md §3.5)
PRE_REGISTRATION = (
    "It is entirely possible that A3_direct matches A0_ir3c on final in-distribution "
    "PSNR. If it does, that is a publishable, paper-improving finding: the anchor's "
    "benefit would be optimisation speed and out-of-distribution robustness rather than "
    "final in-distribution accuracy, and the paper must say so. The ablation will not be "
    "quietly dropped if it comes out that way. The additional quantities that would "
    "carry the finding are declared in advance: validation PSNR vs epoch for all four "
    "arms including epoch 0; epochs to reach A0's epoch-5 validation PSNR; the R=16 "
    "out-of-distribution slice; and mean_abs_residual and bg_haze per arm."
)

NOISE_FLOOR = dict(
    d_z=0.065, p_holm=0.00088, n_cells=1848,
    source="runs/IR3C_brats_ablation1 bilinear-vs-linear arm pair",
    reading={"<0.2": "indistinguishable from the floor",
             "0.2-0.65": "weak; report but do not build a claim on it",
             ">=0.66": "a real difference (ablation1's smallest real gap)"},
    note="Over this 1848-cell grid statistical significance is meaningless: two arms whose "
         "inputs agree to <=1 float32 ulp still reach p_Holm = 0.00088. Interpret by "
         "effect size only.")


# =====================================================================================
#  Ablation B -- loss-term leave-one-out          (IR3C_ablations_V2.md section 4)
# =====================================================================================
#  "Removing the background term should cost almost nothing in PSNR and damage downstream
#   segmentation badly." That is the methodological finding the ablation exists to make:
#   PSNR is the wrong model-selection criterion for this task.
#
#  `residual_weight: 0.001` stays in EVERY arm -- removing it is a different question and
#  is noted as future work, not added as a fourth arm.
B_EXPERIMENT_ID = "IR3C_brats_ablation_v2_B_loss"
B_CONTROL = "B0_ir3c"

B_ARMS = {
    "B0_ir3c": dict(w_background=0.30, lambda_structure=0.10, grad_weight=0.05,
                    reused=True, control=True,
                    description="IR3C's full objective. REUSED -- the same checkpoint as "
                                "A0_ir3c; it is the identical trained model under a second "
                                "name.",
                    declared_keys=[]),
    "B1_no_background": dict(w_background=0.0, lambda_structure=0.10, grad_weight=0.05,
                             reused=False, control=False,
                             description="Drops 0.30 * charbonnier(missing AND NOT brain). "
                                         "Expected: almost no PSNR cost, large downstream "
                                         "Dice cost via background haze.",
                             declared_keys=["w_background"]),
    "B2_no_structure": dict(w_background=0.30, lambda_structure=0.0, grad_weight=0.05,
                            reused=False, control=False,
                            description="Drops 0.10 * (1 - SSIM(full slice)).",
                            declared_keys=["lambda_structure"]),
    "B3_no_gradient": dict(w_background=0.30, lambda_structure=0.10, grad_weight=0.0,
                           reused=False, control=False,
                           description="Drops 0.05 * grad_mae(missing AND brain). Needs a "
                                       "grad_weight-parameterised wrapper because "
                                       "image_residual/losses.py::GRAD_W is a module "
                                       "constant in a PROTECTED file.",
                           declared_keys=["grad_weight"]),
}
B_TRAIN_ARMS = [k for k, v in B_ARMS.items() if not v["reused"]]

# Reference points for the Ablation-B table, from the existing downstream run (n=88, U0).
B_DOWNSTREAM_REFERENCE = {
    "IR3C (= B0)": {"R=2": 0.993, "R=4": 0.985, "R=8": 0.962},
    "linear": {"R=2": 0.991, "R=4": 0.977, "R=8": 0.947},
    "pipeline floor (GT round-trip)": {"R=2": 0.990, "R=4": 0.990, "R=8": 0.990},
}
B_DOWNSTREAM_CAVEAT = (
    "The 88 held-out test subjects have NO expert segmentation labels -- they come from "
    "ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData, which ships only the four "
    "modalities. The evaluation reference is the frozen segmenter's own prediction on the "
    "original complete four-modal input, so this measures AGREEMENT, not accuracy, and every "
    "table must say so. Only the FLAIR channel changes between arms; the other three are "
    "ground truth. MONAI brats_mri_segmentation channel order is T1c, T1n, T2w, FLAIR.")

# =====================================================================================
#  Ablation C -- what makes IR3C sampling-agnostic (IR3C_ablations_V2.md section 5)
# =====================================================================================
#  The headline is NOT any single PSNR -- it is the WIDENING of the C0-C1 and C0-C2 gap
#  from (i) in-distribution uniform, to (ii) non-uniform, to (iii) R=16 out of distribution.
C_EXPERIMENT_ID = "IR3C_brats_ablation_v2_C_sampling"
C_CONTROL = "C0_ir3c"

C_ARMS = {
    "C0_ir3c": dict(uniform_prob=0.5, zero_positional=False, strides=[2, 4, 8],
                    stride_weights=[0.30, 0.35, 0.35], reused=True, control=True,
                    description="IR3C's mixed-mask training distribution. REUSED -- the "
                                "same checkpoint as A0_ir3c.",
                    declared_keys=[]),
    "C1_uniform_only": dict(uniform_prob=1.0, zero_positional=False, strides=[2, 4, 8],
                            stride_weights=[0.30, 0.35, 0.35], reused=False, control=False,
                            description="Sees only U0 masks. The R distribution, the number "
                                        "of steps, the seeds and the data order are "
                                        "unchanged -- only the family draw is. This changes "
                                        "mask DIVERSITY, not mask COUNT.",
                            declared_keys=["uniform_prob"]),
    "C2_no_positional": dict(uniform_prob=0.5, zero_positional=True, strides=[2, 4, 8],
                             stride_weights=[0.30, 0.35, 0.35], reused=False, control=False,
                             description="Input channels 2-5 (known, alpha, local_gap, "
                                         "nearest) zeroed in BOTH the training patch builder "
                                         "and the inference channel builder. Zeroing -- not "
                                         "resizing -- because the first convolution computes "
                                         "w*0 = 0, so it is mathematically identical to "
                                         "removing them while keeping in_channels=6, which "
                                         "lets the SHARED INITIALISATION load bit-identically.",
                             declared_keys=["zero_positional"]),
    "C3_single_R": dict(uniform_prob=0.5, zero_positional=False, strides=[4],
                        stride_weights=[1.0], reused=False, control=False, optional=True,
                        description="STRETCH ARM. Run only if machine time allows; it is the "
                                    "least surprising of the three.",
                        declared_keys=["strides", "stride_weights"]),
}
C_TRAIN_ARMS = [k for k, v in C_ARMS.items() if not v["reused"]]

C_REPORTING_SLICES = [
    dict(slice="(i) in-distribution uniform", cells="U0 x R in {2,4,8}",
         shows="the arms should be close here"),
    dict(slice="(ii) non-uniform", cells="U1..U6 x R in {2,4,8}",
         shows="where C1 should fall away"),
    dict(slice="(iii) R=16 OOD", cells="all families x R=16",
         shows="where C1 and C2 should fall away most"),
]

ALL_ABLATIONS = {
    "A": dict(experiment_id=EXPERIMENT_ID, arms=ARMS, control=CONTROL,
              train_arms=TRAIN_ARMS, downstream=False),
    "B": dict(experiment_id=B_EXPERIMENT_ID, arms=B_ARMS, control=B_CONTROL,
              train_arms=B_TRAIN_ARMS, downstream=True),
    "C": dict(experiment_id=C_EXPERIMENT_ID, arms=C_ARMS, control=C_CONTROL,
              train_arms=C_TRAIN_ARMS, downstream=False),
}
