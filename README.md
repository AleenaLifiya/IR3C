# IR3C: interpolation-anchored residual 3D correction for missing-slice MRI reconstruction

Code and result tables for the paper *Anchor, then correct: robust missing-slice MRI
reconstruction under irregular slice sampling* (under review).

IR3C fills missing slices of an MRI volume for **any** set of kept slices. A standard 3D
U-Net receives the sparse volume, its linear interpolant along the slice axis and four
per-slice geometry profiles, and predicts a bounded correction (`s * tanh`) that is added to
the interpolant on missing slices only. Acquired slices are copied to the output unchanged,
and the zero-initialised output layer makes the untrained model exactly linear
interpolation. One network serves every reduction factor and slice pattern.

The repository contains everything needed to retrain the models, re-run every experiment,
and rebuild every table and plot of the paper from the included per-volume results.

## Setup

The code resolves absolute paths from a single repository root. After cloning, point it at
your clone once:

```bash
cd IR3C
grep -rIl "/path/to/IR3C" . | xargs sed -i "s#/path/to/IR3C#$PWD#g"
```

Python 3.10, PyTorch 2 with CUDA, and the packages in
`hpc_ir3c_ablations_v2/requirements.txt` (numpy, scipy, pandas, nibabel, monai, scikit-image,
omegaconf, matplotlib, tqdm). The table/figure scripts additionally use `scikit-learn` and
`nilearn`; the profiling script uses `thop` and `ptflops`.

### Data (not included)

| Dataset | Source | Expected location |
|---|---|---|
| BraTS 2023 GLI (T2-FLAIR) | Synapse (BraTS 2023 challenge) | `brats/ASNR-MICCAI-BraTS2023-GLI-Challenge-{TrainingData,ValidationData}/` |
| OAIZIB-CM (knee) | Hugging Face `YongchengYAO/OAIZIB-CM` (CC BY-NC 4.0) | `OAIZIB_dataset/` |
| IXI-tiny | TorchIO `IXITiny` / brain-development.org | `IXI_tiny/` |

Model checkpoints and reconstructed volumes are not included (size and dataset licences).

### Comparator code (not included)

The comparators are used through adapters in this repository. Clone the upstream code at
the commits recorded in each adapter:

| Method | Upstream | Place in | Adapter |
|---|---|---|---|
| ArSSR | github.com/iwuqing/ArSSR | `ArSSR/` | `comparisons/arssr_adapter.py` |
| I³Net | github.com/eeeric-code/I3Net | `I3Net/` | `comparisons/i3net_adapter.py` |
| SAINT | github.com/cpeng93/SAINT | `IR3C_more_comparisons/repositories/SAINT/` | `IR3C_more_comparisons/comparisons_more/saint_adapter.py` |
| DCSRN | github.com/YunzeMan/DCSRN | see adapter | `IR3C_more_comparisons/comparisons_more/dcsrn_adapter.py` |

## Layout

| Path | Contents |
|---|---|
| `image_residual/` | IR3C core: model, geometry profiles and masks, losses, residual scale, trainer, inference, evaluation |
| `ir2_trainer.py`, `ir2_components.py`, `run_ir2.py`, `configs/ir3_standalone.yaml` | Training of the BraTS-GLI IR3C model |
| `nonuniform_masks.py`, `nonuniform_method_adapter.py` | Sampling families U0–U6 and the frozen test masks |
| `run_ir3c.py`, `comparisons/`, `configs/ir3c_comparisons.yaml` | Main BraTS-GLI comparison protocol; ArSSR and I³Net |
| `run_ir3c_more.py`, `IR3C_more_comparisons/` | SAINT and DCSRN under the same protocol |
| `run_ir3c_oaizib.py`, `ir3c_oaizib/`, `run_ir3c_ixi.py`, `ir3c_ixi/`, `IR3C_matched_init/` | Fine-tuning on OAIZIB and IXI-tiny from the budget-matched BraTS-GLI checkpoint |
| `IR3C_experiments_V2/` | Comparator fine-tuning on OAIZIB/IXI-tiny (stage 2), computational cost (stage 1), NMSE, anchor-decomposition ablation |
| `run_ir3c_ablation1.py`, `ir3c_ablation1/` | Anchor ablation (nearest, linear, cubic, bicubic) |
| `hpc_ir3c_ablations_v2/` | Formulation, sampling and loss-term ablations (Slurm-ready package) |
| `IR3C_Brats_Architecture_XAI_MI_V2/src/ir3cx/` | Backbone ablation |
| `IR3C_SliceReject_all/` | Slice rejection on all three datasets, all methods |
| `IR3C_MedIA_experiments/` | Follow-up analyses `p2`–`p25` (see below) |
| `hpc_brats_ssa_downstream/`, `downstream_ir3c/` | Downstream tumour segmentation (frozen MONAI BraTS bundle) |
| `X-Diffusion/scripts/ldm/` | Subset of the X-Diffusion `ldm` package used for BraTS preprocessing and metrics (MIT, see `X-Diffusion/LICENSE`) |
| `IR3C_BSPC/scripts/` | Builds every table and plot of the paper from `runs/` |
| `runs/` | Per-volume and per-slice result tables (CSV/JSON) of every run used in the paper |
| `data_splits/` | Subject lists of every data partition and the frozen test masks (see below) |

### Data partitions and test masks (`data_splits/`)

| File | Contents |
|---|---|
| `brats_gli_splits.json` | BraTS-GLI scan IDs: `train` (1251), `val` (6, early stopping during training), `val_checkpoint_selection` (122, checkpoint selection), `test` (88) |
| `oaizib_splits.json`, `ixi_tiny_splits.json` | OAIZIB (374/30/103) and IXI-tiny (436/30/100) subject lists, with the seeded rule that produced them |
| `*_test_masks.npz` | Kept-slice indices of every frozen test mask, key `R{2,4,8,16}_U{0..6}` |

Slice-rejection masks are generated deterministically from the subject ID, reduction factor,
pattern and fraction by `IR3C_SliceReject/sr_common.py` (`reject_mask`).

### Follow-up analyses (`IR3C_MedIA_experiments/`)

| Script | Purpose |
|---|---|
| `p2_matched_downstream.py` | Downstream segmentation with the budget-matched IR3C |
| `p3_*.py` | Formulation / loss-term ablation training, evaluation and fine-tuning |
| `p4_lofo.py` | Leave-one-family-out training |
| `p5_realisations.py` | Sensitivity to the mask realisation |
| `p6_gap_error.py`, `p25_gap_saint_families.py` | Error against local gap geometry |
| `p10*.py`, `p21`, `p24` | Reconstructions for the qualitative figures |
| `p11*.py`, `p13`, `p14`, `p15`, `p16` | Brain-masked downstream segmentation (uniform and rejection) |
| `p12_uniform_workaround_families.py` | SAINT and I³Net on irregular masks via imputation and subset |
| `p17*.py` | IXI-tiny scored inside the brain mask |
| `p18`, `p19`, `p20`, `p22`, `p23` | Checkpoint re-selection on the 122 validation volumes and re-testing |

Internal run identifiers map to the names in the paper as listed in the paper's
reproducibility appendix (e.g. `IR3_matched` = IR3C, `A3_direct` = direct output,
`C2_no_positional` = no geometry profiles, `LOFO_Uk` = trained without family Uk).

## Rebuilding the paper's tables and plots

```bash
cd IR3C_BSPC
mkdir -p tables figs
python scripts/make_tables.py
python scripts/make_figures.py      # image figures are skipped without reconstructed volumes
python scripts/make_convergence.py
```

From the included `runs/` these scripts reproduce every results table and every plot of the
paper bit for bit; the image figures (`make_qualitative.py` and the qualitative panels of
`make_figures.py`) need the reconstructed volumes and are skipped otherwise.

## Citation

The citation will be added on publication.

## Licence

Code: MIT (see `LICENSE`). The `X-Diffusion/scripts/ldm/` subset keeps its own MIT licence (`X-Diffusion/LICENSE`). The result tables in `runs/` are derived from BraTS 2023, OAIZIB-CM and IXI; their use is also subject to the terms of those datasets.
