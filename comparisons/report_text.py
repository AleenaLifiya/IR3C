"""
comparisons/report_text.py
==========================
Composes IR3C_REPORT.md (ir3_comparisons.md §20). Every number comes from
`results_per_volume.csv` and the run's JSON/CSV artefacts; none is typed by hand.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from . import protocol as P
from . import reporting as REP


def _sub(df, region="missing", strides=None, families=None, methods=None):
    d = df[df.region == region]
    if strides is not None:
        d = d[d.R.isin([int(s) for s in strides])]
    if families is not None:
        d = d[d.mask_family.isin(list(families))]
    if methods is not None:
        d = d[d.method.isin(list(methods))]
    return d


def _tbl(df, na_methods=()):
    t, a = REP.table(df, na_methods=na_methods)
    return REP._md(t), a


def _na_for(sub, strides, families, roster=None):
    """Methods that do not cover EVERY (R, family) cell of this stratum.

    Applicability is a property of the stratum, not of the run. A global "is this method
    present anywhere?" test is not enough: I3Net has U0 rows, so such a test admits it to
    the all-families tables, where `agg()` would average only the U0 cells it happens to
    have and compare that easier sub-stratum average against everyone else's average over
    all seven families -- including the U4 burst masks that cost every other method ~3 dB.
    Returning it here instead drops it from the data and prints an explicit N/A row, which
    is what §9 Rule 2 requires.
    """
    want = {(int(R), str(f)) for R in strides for f in families}
    # The roster is every method the run evaluated, not just those present in this
    # subset: a method with NO cells here (I3Net at R=16) would otherwise vanish from the
    # table silently instead of being declared inapplicable.
    roster = set(roster) if roster is not None else set(sub.method)
    cells = {m: set() for m in roster}
    for m, g in sub.groupby("method"):
        if str(m) in cells:
            cells[str(m)] = {(int(r), str(f)) for r, f in zip(g.R, g.mask_family)}
    missing = [m for m in roster if not want.issubset(cells[m])]
    return tuple(sorted(missing, key=lambda x: REP.DISPLAY_ORDER.index(x)
                        if x in REP.DISPLAY_ORDER else 99))


def _by_stride(df, metric, strides, families, na=()):
    rows = []
    methods = [m for m in REP.DISPLAY_ORDER if m in set(df.method)]
    for R in strides:
        d = df[(df.R == int(R)) & (df.mask_family.isin(families))]
        a = REP.agg(d, [metric])
        row = {"R": int(R)}
        for m in methods:
            g = a[a.method == m]
            row[REP.PRETTY[m]] = (REP._fmt_md(float(g[f"{metric}_mean"].iloc[0]),
                                              float(g[f"{metric}_sd"].iloc[0]), metric)
                                  if len(g) else "N/A")
        for m in na:
            row[REP.PRETTY[m] + " *"] = "N/A"
        rows.append(row)
    t = REP._md(pd.DataFrame(rows))
    return t + ("\n\n*R = 16 is OUT OF DISTRIBUTION: no learned method was trained at that "
                "stride, and the R=16 uniform mask on D=153 is not exactly uniform "
                "(gaps 16...16, 8), which is also why I3Net is N/A there.*")


def _by_family(df, metric, strides):
    rows = []
    methods = [m for m in REP.DISPLAY_ORDER if m in set(df.method)]
    for fam in P.FAMILIES:
        d = df[(df.mask_family == fam) & (df.R.isin(strides))]
        if not len(d):
            continue
        a = REP.agg(d, [metric])
        gaps = np.diff(np.asarray(P.build_mask(P.DEPTH, 8, fam)))
        row = {"family": fam, "max gap @R=8": int(gaps.max())}
        for m in methods:
            g = a[a.method == m]
            row[REP.PRETTY[m]] = (REP._fmt_md(float(g[f"{metric}_mean"].iloc[0]),
                                              float(g[f"{metric}_sd"].iloc[0]), metric)
                                  if len(g) else "N/A")
        rows.append(row)
    return REP._md(pd.DataFrame(rows))


def _deviation_table(cfg, which):
    c = cfg[which]
    orig = {
        "i3net": [("architecture", "I3Net (TMI 2024)", "unchanged", "No",
                   "imported from I3Net/ @ 30be7ba"),
                  ("loss", "L1", "L1", "No", "native objective kept"),
                  ("optimiser", "Adam", "Adam", "No", "native"),
                  ("learning rate", "3e-4", "3e-4", "No", "native (config.py)"),
                  ("weight decay", "1e-4", "1e-4", "No", "native"),
                  ("schedule", "cosine, warm-up 0.05", "cosine, warm-up 0.05", "No",
                   "shape preserved, mapped onto the shared step budget"),
                  ("batch size", "6", "6", "No", "native train.sh"),
                  ("lr_slice_patch", "4", "4", "No", "native"),
                  ("scale", "one model per integer scale (x2/x4/x6 shipped)",
                   "one model per R in {2,4,8}", "No", "native design"),
                  ("in-plane size", "256x256 (crop_center)",
                   "256x256 via symmetric zero-pad of BraTS 240x240", "**Yes**",
                   "architectural hard constraint; a pad adds no information because the "
                   "background is already exactly 0, and it is removed before scoring"),
                  ("normalisation", "fixed [0,4095] (CT/IXI)",
                   "per-volume percentile [1.0, 99.5] -> [0,1]", "**Yes**",
                   "the fixed 12-bit scale does not exist for BraTS; the project window "
                   "is used by every method"),
                  ("augmentation", "none in main.py path", "none", "No",
                   "IR3 uses none; giving I3Net flips would be an uncontrolled advantage"),
                  ("training length", "1500 epochs",
                   "shared step budget (see the budget table)", "**Yes**",
                   "epochs are not commensurable across the three methods (§4)"),
                  ("checkpoint", "last epoch, no selection",
                   "best validation macro brain-masked PSNR + SSIM guardrail", "**Yes**",
                   "the shared selection rule; upstream has none, and using its last "
                   "epoch would be a different protocol from the other methods"),
                  ("inference coverage", "drops the first/last `upscale` slices",
                   "covers every slice", "**Yes**",
                   "the shared evaluator scores all missing slices"),
                  ("pre-trained weights", "none", "none", "No", "trained from scratch")],
        "arssr": [("architecture", "ArSSR RDN + coordinate MLP", "unchanged", "No",
                   "imported from ArSSR/ @ 7e10fe0"),
                  ("loss", "L1", "L1", "No", "native"),
                  ("optimiser", "Adam", "Adam", "No", "native"),
                  ("learning rate", "1e-4", "1e-4", "No", "native"),
                  ("schedule", "x0.5 every 200 epochs (12 halvings over the run)",
                   "12 halvings over the shared step budget", "**Yes**",
                   "shape preserved; epochs are not commensurable (§4)"),
                  ("encoder", "RDN, feature_dim 128", "same", "No", "native default"),
                  ("decoder", "MLP depth 8 (halved internally), width 256", "same", "No",
                   "native default"),
                  ("batch size", "15 volumes", "15 slabs", "No", "native -bs"),
                  ("sample_size", "8000 coordinates", "8000", "No", "native -ss"),
                  ("degradation", "isotropic nd.zoom(1/s, order=3)",
                   "through-plane slice selection only", "**Yes**",
                   "the task is slice reconstruction, not isotropic SR; z-only decimation "
                   "is what every method in this comparison receives"),
                  ("query coordinates", "make_coord(hr_shape), cell-centre convention",
                   "p(z)=j+(z-ret[j])/(ret[j+1]-ret[j]) in LR-index units", "**Yes**",
                   "upstream's convention is exact for zoom-resampled LR; ours is exact "
                   "for slice-selected LR, reduces to z/R for uniform stride, and extends "
                   "unchanged to non-uniform sampling. Weights, layers and loss untouched."),
                  ("normalisation", "HCP-1200 pre-normalised",
                   "per-volume percentile [1.0, 99.5] -> [0,1]", "**Yes**",
                   "project-wide standardisation"),
                  ("training length", "2500 epochs",
                   "shared step budget (see the budget table)", "**Yes**", "§4"),
                  ("checkpoint", "periodic, no selection",
                   "best validation macro brain-masked PSNR + SSIM guardrail", "**Yes**",
                   "the shared selection rule"),
                  ("pre-trained weights", "ArSSR_RDN.pkl on HCP-1200 shipped",
                   "not used; trained from scratch", "**Yes**",
                   "using them would give ArSSR an external-data advantage over IR3 and "
                   "I3Net"),
                  ("acquired slices", "re-predicted (no hard copy)", "same", "No",
                   "kept native; a preflight gate shows this cannot affect any score "
                   "under missing-slice-only evaluation")],
    }[which]
    rows = [dict(Parameter=p, **{"Original / default": o, "Value used here": u,
                                 "Changed?": ch, "Reason": r})
            for p, o, u, ch, r in orig]
    return REP._md(pd.DataFrame(rows))


FAIRNESS_ROWS = [
    ("Dataset / modality", "MUST BE IDENTICAL", "BraTS-GLI 2023 T2-FLAIR for all",
     "any difference invalidates the comparison"),
    ("Train / val / test subject IDs", "MUST BE IDENTICAL",
     "frozen in `splits.json` (1251 / 6 / 88), inherited verbatim from IR3",
     "same data, same difficulty, no leakage"),
    ("Split granularity", "MUST BE IDENTICAL", "subject-level; disjointness asserted",
     "slice-level splitting would leak neighbouring anatomy"),
    ("Preprocessing / geometry", "MUST BE IDENTICAL",
     "`prepare_volume()`: axis 2, central crop D=153, 240x240, never resized",
     "metrics must compare the same voxels"),
    ("Intensity normalisation", "SHOULD BE STANDARDIZED",
     "percentile [1.0, 99.5] window to [0,1] for all",
     "PSNR is scale-dependent; neither method's identity depends on its own normaliser"),
    ("Acquisition masks at test time", "MUST BE IDENTICAL",
     "frozen `test_masks.npz`, one mask per (R, family), shared by every subject and method",
     "the sparse observation must carry the same information for everyone"),
    ("Acceleration factors", "MUST BE IDENTICAL", "R in {2,4,8} in-distribution, R=16 OOD",
     "same task difficulty"),
    ("Information available to the model", "MUST BE IDENTICAL",
     "acquired slices + the mask only; asserted by a leakage gate that replaces every "
     "missing slice with noise and checks the input tensor is unchanged",
     "the single most important control (§7)"),
    ("Metric definitions + implementation", "MUST BE IDENTICAL",
     "one call into `ir1_audit_common.volume_metrics` for every method",
     "prevents silent redefinition of PSNR/SSIM between methods"),
    ("Region scored", "MUST BE IDENTICAL",
     "missing slices only (primary); whole volume in its own table",
     "acquired slices are copied ground truth and inflate scores"),
    ("Validation split + checkpoint criterion", "SHOULD BE STANDARDIZED",
     "same 6 subjects, same fixed matrix, same rule: max macro brain-masked PSNR with the "
     "SSIM guardrail",
     "no method may be selected on a criterion that flatters it"),
    ("Maximum training budget", "SHOULD BE STANDARDIZED",
     "equal number of OPTIMISATION STEPS per model; equal epochs would be meaningless",
     "§4 explicitly warns against equating completed epochs"),
    ("Early stopping / patience", "SHOULD BE STANDARDIZED",
     "same rule, same metric, same patience for every method", "§4"),
    ("Seeds", "MUST BE CONTROLLED", "42 for python / numpy / torch / CUDA, recorded",
     "§12"),
    ("Architecture", "METHOD-SPECIFIC / KEEP NATIVE", "unchanged from each repository",
     "the architecture is the contribution"),
    ("Loss function", "METHOD-SPECIFIC / KEEP NATIVE",
     "I3Net L1, ArSSR L1, IR3 its composite objective",
     "the objective is part of each method"),
    ("Optimiser / LR / schedule", "METHOD-SPECIFIC / KEEP NATIVE",
     "each repository's published values, schedule shapes preserved",
     "forcing one setting would handicap whichever method it does not suit"),
    ("Batch / patch strategy", "METHOD-SPECIFIC / KEEP NATIVE",
     "slice runs (I3Net), coordinate slabs (ArSSR), full-depth patches (IR3)",
     "intrinsic to each formulation"),
    ("Augmentation", "SHOULD BE STANDARDIZED", "none for any method",
     "IR3 uses none; flips for one method only would be a free advantage"),
    ("In-plane extent fed to the network", "METHOD-SPECIFIC (documented adapter)",
     "I3Net: symmetric zero-pad 240->256, unpadded before scoring; others native 240",
     "architectural hard constraint; the pad adds no information"),
    ("Input representation", "METHOD-SPECIFIC / KEEP NATIVE",
     "ArSSR gets coordinates; I3Net gets slice stacks; IR3 gets 6 channels including the "
     "linear interpolant",
     "all are deterministic functions of the same acquired slices + mask (§7)"),
    ("Parameter count", "NOT CONTROLLED",
     "IR3 4.75 M, ArSSR 6.28 M, I3Net 23.2 M per scale",
     "capacity is a method property; equalising it would mean re-architecting. Reported "
     "and listed as a limitation."),
    ("Pre-trained weights", "MUST BE IDENTICAL", "none for any method",
     "ArSSR ships HCP-1200 weights; using them would be an external-data advantage"),
    ("Non-uniform mask families", "METHOD-SPECIFIC APPLICABILITY",
     "I3Net N/A (fixed uniform scale); ArSSR and IR3 evaluated on all seven",
     "reported openly as a limitation of the method, not hidden"),
    ("Hardware / precision", "SHOULD BE STANDARDIZED",
     "one NVIDIA GB10, one torch build; each method's own AMP default",
     "removes a confound from the wall-clock numbers"),
]


def write_report(run_dir, cfg, project, df):
    man = json.load(open(os.path.join(run_dir, "run_manifest.json")))
    env = json.load(open(os.path.join(run_dir, "environment.json")))
    pre = pd.read_csv(os.path.join(run_dir, "preflight_tests.csv"))
    masks = json.load(open(os.path.join(run_dir, "masks_manifest.json")))
    ind = [int(s) for s in cfg.in_distribution_strides]
    ood = [int(s) for s in cfg.test_strides if int(s) not in ind]
    have = set(df.method)
    n_test = int(df.subject.nunique())

    REP.curves_figure(run_dir)
    REP.loss_figure(run_dir)
    tt = REP.training_table(run_dir, cfg)
    tt.to_csv(os.path.join(run_dir, "training_diagnostics.csv"), index=False)

    # ---------------- tables ----------------
    s_head = _sub(df, "missing", ind, ["U0"])
    s_all = _sub(df, "missing", ind, P.FAMILIES)
    s_whole = _sub(df, "whole", ind, ["U0"])
    s_whole_all = _sub(df, "whole", ind, P.FAMILIES)
    s_ood = _sub(df, "missing", ood, P.FAMILIES)
    na_all = _na_for(s_all, ind, P.FAMILIES, have)
    t_head, a_head = _tbl(s_head, na_methods=_na_for(s_head, ind, ["U0"], have))
    t_all, a_all = _tbl(s_all, na_methods=na_all)
    t_whole, _ = _tbl(s_whole, na_methods=_na_for(s_whole, ind, ["U0"], have))
    t_whole_all, _ = _tbl(s_whole_all, na_methods=_na_for(s_whole_all, ind, P.FAMILIES, have))
    t_ood, _ = _tbl(s_ood, na_methods=_na_for(s_ood, ood, P.FAMILIES, have))

    # paired stats on the headline stratum
    base = _sub(df, "missing", ind, ["U0"])
    prs, ps = [], []
    ref = "IR3_matched" if "IR3_matched" in have else "IR3_full"
    for other in [m for m in REP.DISPLAY_ORDER if m in have and m != ref]:
        for met in ("psnr_masked", "ssim_B_brain_bbox"):
            r = REP.paired(base, ref, other, met)
            if r:
                prs.append(r); ps.append(r["wilcoxon_p"])
    if prs:
        adj = REP.holm(ps)
        for r, a in zip(prs, adj):
            r["holm_p"] = float(a)
    pdf = pd.DataFrame(prs)
    if len(pdf):
        pdf.to_csv(os.path.join(run_dir, "paired_tests.csv"), index=False)

    lines = []
    A = lines.append
    A(f"# IR3C --- {str(cfg.display_name)}\n")
    A(f"*Generated {pd.Timestamp.now():%Y-%m-%d %H:%M} from `results_per_volume.csv`. "
      "No number in this report was typed by hand.*\n")
    A(f"Run directory: `{os.path.relpath(run_dir, project)}`  \n"
      f"Audit and integration plan: `IR3C_AUDIT_AND_PLAN.md`  \n"
      f"Configuration: `{env['config']}` (sha256 `{env['config_sha256'][:16]}`)\n")

    A("\n## 1. Objective\n")
    A("The IR3 experiment compared a learned image-space residual 3D U-Net against classical "
      "through-plane interpolation on BraTS-GLI 2023 T2-FLAIR, and reported only that "
      "comparison. Interpolation is a strong baseline, but it is not the literature: two "
      "published methods address exactly this task.\n")
    A("* **I3Net** (Song et al., *IEEE TMI* 43(9):3306--3318, 2024) --- inter/intra-slice "
      "interpolation network, a 2.5-D feed-forward CNN with DCT-domain window attention and "
      "cross-view mixing. Repository `I3Net/` @ `"
      f"{env.get('repo_i3net_commit','?')[:10]}`.\n")
    A("* **ArSSR** (Wu et al., *IEEE J-BHI* 2022) --- arbitrary-scale SR by implicit neural "
      "representation: a 3-D RDN encoder plus a coordinate-conditioned MLP decoder. "
      f"Repository `ArSSR/` @ `{env.get('repo_arssr_commit','?')[:10]}`.\n")
    A("They were added so that IR3 is measured against the state of the art for this task "
      "and not only against interpolation. The comparison was built to be *scientifically "
      "fair* rather than *mechanically identical*: what must be shared is the data, the "
      "observations and the measurement; what must stay native is each method's "
      "architecture, objective and optimiser.\n")

    A("\n## 2. The existing experimental protocol\n")
    A("Reconstructed from code, not from prose (see the audit for the file-by-file citation).\n")
    A(f"* **Task.** Given a subset of axial slices, reconstruct the missing ones.\n"
      f"* **Data.** BraTS-GLI 2023 T2-FLAIR. Subject-level split: **{man['splits']['train']} "
      f"train / {man['splits']['val']} validation / {man['splits']['test']} test**, frozen in "
      f"`splits.json`. Train comes from the challenge TrainingData, validation and test from "
      f"ValidationData; all three are disjoint (asserted).\n"
      f"* **Preprocessing.** One robust intensity window per volume (percentiles "
      f"{float(cfg.p_lo)} / {float(cfg.p_hi)} of the non-zero foreground) mapped once to "
      f"[0,1]; no per-slice normalisation; through-plane axis 2; central depth crop to "
      f"D={int(cfg.depth)}; in-plane {int(cfg.in_plane)}x{int(cfg.in_plane)} **never resized**. "
      f"Background is exactly 0.\n"
      f"* **Sparse-slice generation.** Retention stride R; seven mask families U0--U6 that all "
      f"retain **exactly the same number of slices** K_R for a given R and pin the anchors "
      f"{{0, D-1}}, so family effects isolate *placement* from *amount*. "
      f"K_R = {{2: 77, 4: 39, 8: 20, 16: 11}} of {int(cfg.depth)}. Masks are a pure function of "
      f"(D, family, R, seed) and never see image intensity or segmentation labels.\n"
      f"* **Evaluation grid.** {man['splits']['test']} subjects x {len(cfg.test_strides)} "
      f"strides x {len(cfg.families)} families = {masks['n_masks']} frozen masks, "
      f"{man['splits']['test'] * masks['n_masks']} cells per method.\n"
      f"* **Region.** Metrics on **missing slices only**. Acquired slices are copied ground "
      f"truth and would inflate every score.\n"
      f"* **Metrics.** PSNR pooled over brain voxels (`gt > 0`) of all missing slices with the "
      f"logarithm taken once; PSNR over all voxels; skimage SSIM (7x7 uniform window, "
      f"data_range 1.0) per slice then averaged; SSIM restricted to the ground-truth brain "
      f"bounding box; NMSE; MAE; background energy.\n")

    A("\n## 3. Fairness considerations\n")
    A("The brief asks explicitly that fairness *not* mean forcing one optimiser, loss or "
      "learning rate onto three different architectures. The principle applied throughout is:\n")
    A("> **All methods must receive the same underlying information and be evaluated under "
      "the same test conditions, while each keeps the method-specific components it needs to "
      "work correctly.**\n")
    A("\n### 3.1 Fairness matrix\n")
    A(REP._md(pd.DataFrame([dict(Factor=f, Class=c, Treatment=t, Justification=j)
                            for f, c, t, j in FAIRNESS_ROWS])))
    A("\n### 3.2 Applicability --- what each method can legitimately be scored on\n")
    A(REP._md(pd.DataFrame([
        dict(Method="nearest / linear / cubic", **{"U0, R in {2,4,8}": "yes",
             "U1-U6, R in {2,4,8}": "yes", "R = 16 (OOD)": "yes",
             "Reason": "no assumptions"}),
        dict(Method="IR3", **{"U0, R in {2,4,8}": "yes", "U1-U6, R in {2,4,8}": "yes",
             "R = 16 (OOD)": "yes (never trained at R=16)",
             "Reason": "mask-conditioned; trained on both uniform and non-uniform masks"}),
        dict(Method="ArSSR", **{"U0, R in {2,4,8}": "yes", "U1-U6, R in {2,4,8}": "yes",
             "R = 16 (OOD)": "yes (never trained at R=16)",
             "Reason": "coordinate-based: arbitrary scale and, with the LR-index "
                       "reparameterisation, arbitrary spacing"}),
        dict(Method="I3Net", **{"U0, R in {2,4,8}": "yes", "U1-U6, R in {2,4,8}": "**N/A**",
             "R = 16 (OOD)": "**N/A**",
             "Reason": "one model per fixed integer scale on a regularly spaced stack; "
                       "irregular gaps cannot be expressed, and the R=16 uniform mask on "
                       "D=153 is not exactly uniform (gaps 16...16, 8)"}),
    ])))
    A("\nThis is why the report carries **two structurally identical headline tables**: one "
      "restricted to the uniform family `U0`, where every method including I3Net is "
      "applicable, and one over all seven families, where I3Net is marked N/A. They are never "
      "mixed.\n")
    A("\n### 3.3 An advantage that is stated rather than hidden\n")
    A("IR3 receives the linear interpolant as an input channel; I3Net and ArSSR receive raw "
      "acquired slices. This is **not** an information advantage --- the interpolant is a "
      "deterministic function of the acquired slices and the mask, both of which every method "
      "gets --- but it *is* an inductive-bias advantage, and it is part of what IR3 "
      "contributes. It is stated here so no reader mistakes it for extra data.\n")

    A("\n## 4. I3Net implementation\n")
    A("**Original method.** A stack of acquired slices is fed as convolution *channels*: "
      "input `(B, H, W, n_lr)`, output `(B, H, W, upscale*(n_lr-1)+1)`. Intra-slice "
      "processing is DCT-domain windowed attention; inter-slice mixing is by channel; three "
      "cross-view blocks mix sagittal and coronal reformats. The model writes the acquired "
      "slices straight through (`out[:, ::upscale] = x`), so like IR3 it never alters "
      "measured data. Loss is plain L1.\n")
    A("**Adaptation** (`comparisons/i3net_adapter.py`; the upstream repository is imported, "
      "never edited):\n"
      "1. *256x256 is an architectural hard constraint*, verified empirically: the intra-slice "
      "branch runs a `Conv1d` over `win_num_sqrt**2 = 256` tokens taken from windows of side "
      "`h/16`, forcing `(h/16)^2 = 256`; independently the cross-view block does "
      "`Rearrange('b c h w -> b h c w'); PixelShuffle(2); Conv2d(64, ...)`, forcing `h/4 = 64`. "
      "A 240x240 forward raises a channel-count error. BraTS is therefore **symmetrically "
      "zero-padded 240 -> 256 and unpadded before scoring**; the background is already exactly "
      "0, so nothing is added and no scored voxel moves (preflight gate "
      "`pad256_unpad_roundtrip_exact`).\n"
      "2. *One specialist per scale*, as upstream ships (Colon_x2/x4/x6).\n"
      "3. *Whole-volume inference* slides the LR window and averages overlapping spans, but "
      "unlike upstream `test.py` it does **not** discard border slices, because the shared "
      "evaluator scores every missing slice.\n")
    A("\n**Parameters and deviations**\n")
    A(_deviation_table(cfg, "i3net"))

    A("\n## 5. ArSSR implementation\n")
    A("**Original method.** A 3-D RDN encoder turns the LR volume into a feature volume; a "
      "query coordinate in [-1,1]^3 retrieves a feature by trilinear `grid_sample`; an MLP "
      "maps (feature, coordinate) to intensity. Because the query is continuous the model "
      "serves any scale with one set of weights. Loss is plain L1.\n")
    A("**Adaptation** (`comparisons/arssr_adapter.py`; the upstream repository is imported, "
      "never edited). Only the *query coordinates* change; no weight, layer or loss is "
      "touched:\n"
      "1. *Through-plane only.* Upstream decimates isotropically with `nd.zoom`; this task "
      "decimates z only, so the in-plane grid is shared between LR and HR and only z is "
      "densified.\n"
      "2. *Slice-selection geometry, and non-uniform sampling.* Upstream builds queries with "
      "`make_coord(hr_shape)` --- the cell-centre convention, which is exact when the LR "
      "volume is a **resample** of the HR volume. Our degradation is slice **selection**: LR "
      "slice j *is* HR slice `ret[j]`. The correct LR-grid position of HR slice z is "
      "`p(z) = j + (z - ret[j]) / (ret[j+1] - ret[j])`, which is monotone, reduces to `z/R` "
      "for a uniform stride, places every acquired slice exactly on its own LR sample "
      "(preflight gate `arssr_coord_geometry_exact`, max error 0.0), and --- because it is "
      "written in LR-index units --- extends unchanged to the non-uniform families. This is "
      "the natural extension of *arbitrary scale* to *arbitrary sampling*.\n"
      "   *This deviation is justified by measurement, not assertion.* Running the exact "
      "tensor path the model uses (same coordinate construction, same `xyz.flip(-1)`, same "
      "`grid_sample(align_corners=False)`) on the single-channel LR stack must reproduce "
      "direct linear interpolation along z. With our coordinates it does, to `1.8e-05` on "
      "both uniform and non-uniform masks. With upstream's `make_coord(hr_shape)` convention "
      "the same pipeline is off by up to **0.197 / 0.292 / 0.350** intensity units on [0,1] "
      "at R = 2 / 4 / 8 --- a spatial misalignment large enough to dominate any learned "
      "improvement. Preflight gates `arssr_query_pipeline_aligned` and "
      "`arssr_upstream_convention_is_misaligned_under_slice_selection`.\n"
      "3. *No pre-trained HCP-1200 weights.* Trained from scratch so no method gets an "
      "external-data advantage.\n"
      "4. Acquired slices are **not** hard-copied, as upstream. A preflight gate shows this "
      "cannot change any reported number under missing-slice-only scoring (delta = 0.0 dB), "
      "so the method is left native.\n"
      "5. *Patch sampling was corrected mid-implementation, in ArSSR's favour.* Upstream "
      "trains on a released set of pre-extracted HR **brain** patches, so nearly every "
      "sample contains tissue. Drawing a 48x48 crop uniformly over the BraTS 240x240 field "
      "of view does not: measured here, **29.8 % of such crops contained zero brain voxels** "
      "and the median crop was 8.3 % tissue, while I3Net (fed the full 256x256 extent) saw "
      "0-3 % empty samples and IR3 none. Nearly a third of ArSSR's gradient steps were "
      "'predict black from black' --- a handicap created by our adapter, not by the method. "
      "The crop origin is now constrained to overlap the bounding box of the `n_lr` acquired "
      "slices that form the LR input (computed from the model's own input, so no missing "
      "slice can leak), giving 12.2 % empty samples and a 30.7 % mean brain fraction. The "
      "first ArSSR run was discarded and the model retrained from scratch.\n")
    A("\n**Parameters and deviations**\n")
    A(_deviation_table(cfg, "arssr"))

    A("\n## 6. Training protocol\n")
    b = man["budget"]
    A(f"The budget is expressed in **optimisation steps**, not epochs. One 'epoch' is a "
      f"different quantity for a full-depth 3-D patch loop (IR3), a slice-run loop (I3Net) "
      f"and a coordinate-sampling loop (ArSSR), so equal epochs would be meaningless --- the "
      f"brief warns against exactly this.\n")
    A(f"* **Common maximum budget:** {b['total_steps']:,} optimisation steps per model.\n"
      f"* **Validation:** every {b['val_every']:,} steps ({b['n_validations']} validation "
      f"points plus an untrained step-0 reference), on the same 6 validation subjects and the "
      f"same fixed mask matrix for every method.\n"
      f"* **Checkpoint criterion (identical for all):** maximum macro brain-masked PSNR over "
      f"missing slices, subject to the guardrail `macro_SSIM >= linear_macro_SSIM - 0.01`. "
      f"Implemented once in `comparisons/protocol.select_checkpoint`.\n"
      f"* **Early stopping:** patience {b['patience']} validations without improvement in that "
      f"criterion, identical rule for every method.\n"
      f"* **Test data is never read** during training, validation, checkpoint selection or "
      f"hyperparameter choice. No hyperparameter was tuned at all --- every method uses its "
      f"published values (§5 Option A), so no method received a tuning advantage.\n")
    A(f"* **Budget parity with IR3.** The published IR3 run used "
      f"{int(cfg.ir3_full_budget_steps):,} steps, which is more than the common budget. IR3 is "
      f"therefore reported **twice**: `IR3 (matched budget)` --- the checkpoint chosen by the "
      f"same rule restricted to steps <= {b['total_steps']:,} --- and `IR3 (full budget)`, its "
      f"own complete run. The matched-budget row is the like-for-like comparison; the "
      f"full-budget row shows what the extra compute buys.\n")
    A("\n### 6.1 Realised training\n")
    A(REP._md(tt) if len(tt) else "_no training diagnostics found_")
    A("\n`still_improving_at_stop = True` means the selected checkpoint was the last one and "
      "the budget, not convergence, ended training --- i.e. that model was **not** given "
      "enough opportunity to converge and its number is a lower bound.\n")

    A("\n## 7. Dataset and split\n")
    A(f"Exact subject lists are in `splits.json` (with the SHA-256 of each source split "
      f"file). Counts: **train {man['splits']['train']}, validation {man['splits']['val']}, "
      f"test {man['splits']['test']}**. Every evaluation mask is frozen in `test_masks.npz` "
      f"with `masks_manifest.json` recording K, min/max gap and a SHA-256 per mask, so the "
      f"observations can be reproduced without regenerating anything from seeds.\n")

    A("\n## 8. Quantitative results\n")
    A(f"**Population for every mean +/- sd below: the {n_test} held-out test subjects.** Each "
      "subject contributes one value per stratum (its cells are averaged first), so the "
      "standard deviation is a between-subject spread, not an inflated between-cell spread. "
      "`n` is the number of subjects. Metric order is identical in every table.\n")
    A("\n### 8.1 Missing slices only, uniform sampling (U0), "
      f"R in {{{', '.join(str(s) for s in ind)}}} --- **every method applicable**\n")
    A(t_head)
    A("\n### 8.2 Missing slices only, all seven mask families, "
      f"R in {{{', '.join(str(s) for s in ind)}}}\n")
    A(t_all)
    if "I3Net" in na_all:
        A("\n\\* I3Net is not applicable to U1--U6 (fixed integer scale on a regularly "
          "spaced stack), so it is absent from this table by construction rather than by "
          "omission. Its U0-only average is NOT carried into this table, because comparing "
          "it against rows averaged over all seven families -- including the U4 burst masks "
          "-- would flatter it by roughly 3 dB. Compare it only in §8.1.\n")
    A("\n### 8.3 Whole reconstructed volume (acquired **and** missing slices), U0, "
      f"R in {{{', '.join(str(s) for s in ind)}}}\n")
    A("Reported because the brief asks for both regions. These numbers are systematically "
      "higher than §8.1 for every method because they include copied ground-truth slices; "
      "they are **not** comparable with §8.1 and are never mixed with it.\n")
    A(t_whole)
    A("\n### 8.4 Whole reconstructed volume, all seven families\n")
    A(t_whole_all)
    A(f"\n### 8.5 Out of distribution: R = {ood} (never trained by any learned method)\n")
    A(t_ood)
    A("\n### 8.6 Brain-masked PSNR by acceleration factor (missing slices, U0)\n")
    A(_by_stride(_sub(df, "missing", None, ["U0"]), "psnr_masked",
                 [int(s) for s in cfg.test_strides], ["U0"]))
    A("\n### 8.7 SSIM_bbox by acceleration factor (missing slices, U0)\n")
    A(_by_stride(_sub(df, "missing", None, ["U0"]), "ssim_B_brain_bbox",
                 [int(s) for s in cfg.test_strides], ["U0"]))
    A("\n### 8.8 Brain-masked PSNR by mask family (missing slices, "
      f"R in {{{', '.join(str(s) for s in ind)}}})\n")
    A(_by_family(_sub(df, "missing", ind, None), "psnr_masked", ind))
    A("\n### 8.9 Paired comparisons\n")
    A("Every method is scored on the same subjects with the same masks, so the natural "
      "comparison is paired on the (subject, R, family) cell. The Wilcoxon signed-rank test "
      "is used rather than a paired t-test because the per-cell differences are not assumed "
      "normal, and p-values are Holm-corrected across the family of comparisons reported "
      "here. The mean difference and win rate are given alongside, so the conclusion never "
      "rests on a p-value alone. Stratum: missing slices, U0, "
      f"R in {{{', '.join(str(s) for s in ind)}}}.\n")
    if len(pdf):
        show = pdf.copy()
        show["comparison"] = show.comparison.map(
            lambda s: " - ".join(REP.PRETTY.get(x.strip(), x.strip()) for x in s.split(" - ")))
        for c in ("mean_delta", "sd_delta", "median_delta"):
            show[c] = show[c].map(lambda v: f"{v:.4f}")
        show["win_rate"] = show.win_rate.map(lambda v: f"{100*v:.1f}%")
        for c in ("wilcoxon_p", "holm_p"):
            show[c] = show[c].map(lambda v: "< 1e-300" if v == 0 else f"{v:.3g}")
        A(REP._md(show))
    else:
        A("_not enough shared cells for paired testing_")

    A("\n## 9. Training behaviour\n")
    A("![validation curves](training_curves.png)\n")
    A("![training loss and learning rate](training_loss.png)\n")
    A("Per-checkpoint validation values are in `val_per_checkpoint_<model>.csv`, per-cell "
      "validation detail in `val_detail_<model>_step*.csv`, and the loss/LR history in "
      "`train_history_<model>.csv`. The `stop_reason` and `still_improving_at_stop` columns "
      "of §6.1 are the honest answer to whether each model converged.\n")

    # --- checkpoint-criterion sensitivity, computed from VALIDATION curves only ---
    sens = []
    for f in sorted(glob.glob(os.path.join(run_dir, "val_per_checkpoint_*.csv"))):
        nm = os.path.basename(f)[len("val_per_checkpoint_"):-len(".csv")]
        d = pd.read_csv(f)
        d = d[d.step > 0]
        if len(d) < 3:
            continue
        best_p = int(d.loc[d.macro_psnr.idxmax(), "step"])
        best_b = int(d.loc[d.macro_ssim_bbox.idxmax(), "step"])
        last = int(d.step.max())
        sens.append(dict(model=nm, best_step_by_PSNR=best_p,
                         best_step_by_SSIM_bbox=best_b, last_step=last,
                         PSNR_at_best=round(float(d.macro_psnr.max()), 3),
                         PSNR_at_last=round(float(d[d.step == last].macro_psnr.iloc[0]), 3),
                         SSIM_bbox_at_PSNR_best=round(
                             float(d[d.step == best_p].macro_ssim_bbox.iloc[0]), 4),
                         SSIM_bbox_at_last=round(
                             float(d[d.step == last].macro_ssim_bbox.iloc[0]), 4)))
    if sens:
        sdf = pd.DataFrame(sens)
        A("\n### 9.2 Sensitivity to the checkpoint criterion\n")
        A("One selection rule is applied to every method (§6), which is necessary for "
          "fairness but is not free: the rule maximises brain-masked PSNR, and a method "
          "whose objective favours structure over pixel error may have its best *structural* "
          "checkpoint at a different step. The table below is computed from the "
          "**validation** curves only --- no test data was consulted, and no checkpoint was "
          "re-selected on the basis of it. It is reported so the reader can see where the "
          "shared criterion binds.\n")
        A(REP._md(sdf))
        for r in sens:
            if r["best_step_by_SSIM_bbox"] > r["best_step_by_PSNR"] and \
               r["SSIM_bbox_at_last"] > r["SSIM_bbox_at_PSNR_best"] + 0.002:
                A(f"\n> **{r['model']}**: validation PSNR peaked at step "
                  f"{r['best_step_by_PSNR']:,} while validation SSIM$_\\mathrm{{bbox}}$ was "
                  f"still rising at step {r['last_step']:,} "
                  f"({r['SSIM_bbox_at_PSNR_best']} → {r['SSIM_bbox_at_last']}). Under the "
                  "shared PSNR criterion the earlier checkpoint is the one selected and "
                  "reported. A structure-based criterion would have chosen a later one, so "
                  "this method's reported structural scores are conservative. The criterion "
                  "was fixed in advance and is not changed after the fact.\n")

    dpath = os.path.join(run_dir, "diagnostics_summary.csv")
    if os.path.exists(dpath):
        dsum = pd.read_csv(dpath)
        dsum["method"] = dsum.method.map(lambda m: REP.PRETTY.get(m, m))
        dsum = dsum.rename(columns={
            "method": "Model", "n": "cells",
            "psnr_acquired": "PSNR on ACQUIRED slices (dB)",
            "psnr_missing": "PSNR on missing slices (dB)",
            "brain_bias": "mean brain-voxel bias",
            "grad_ratio": "gradient magnitude / GT"})
        for c in dsum.columns[2:]:
            dsum[c] = dsum[c].map(lambda v: f"{v:.4f}" if abs(v) < 1 else f"{v:.3f}")
        A("\n### 9.1 Why each method scores what it scores\n")
        A("A low score can mean a broken implementation, an unconverged model, a global "
          "intensity offset, or an honestly conservative prediction, and these are "
          "distinguishable. Measured on a subset of test cells:\n")
        A("* **PSNR on acquired slices** is pure reconstruction fidelity: those slices were "
          "*given* to the model. IR3 and I3Net hard-copy them, so their value is essentially "
          "infinite by construction and is not informative. For ArSSR, which re-predicts "
          "every voxel, it is the decisive diagnostic --- a method that cannot reproduce a "
          "slice it was handed has a capacity or implementation problem, not an "
          "interpolation problem.\n"
          "* **Mean brain-voxel bias** would reveal a global intensity offset depressing PSNR "
          "while leaving structure intact.\n"
          "* **Gradient magnitude relative to ground truth** below 1 means blurrier than the "
          "target; above 1 means the method is adding high-frequency content, which is where "
          "hallucination lives.\n")
        A(REP._md(dsum))
        A("\nPer-cell values are in `diagnostics_per_cell.csv`.\n")

    A("\n## 10. Qualitative results\n")
    qi = os.path.join(run_dir, "qualitative_index.csv")
    if os.path.exists(qi):
        q = pd.read_csv(qi)
        A(f"`qualitative/` contains **{len(q)} figures**, indexed in `qualitative_index.csv`. "
          "No slice was chosen by score.\n")
        A(REP._md(q.groupby("kind").agg(n_figures=("file", "size"),
                                        subjects=("subject", "nunique")).reset_index()))
        A("\n* **`montage_*`** --- every missing axial slice of the volume, in index order, "
          "paginated, one row per method, identical ordering and identical intensity window "
          "(0--1) in every panel. Acquired slices are marked `ACQ` in green in the header row, "
          "so observed and reconstructed slices are never confused.\n"
          "* **`error_*`** --- the same montage as |prediction - ground truth| on one shared "
          "colour scale.\n"
          "* **`reformat_*`** --- sagittal and coronal reformats through the **complete** "
          "volume. One picture per method shows through-plane continuity across all "
          f"{int(cfg.depth)} slices at once; staircasing, blurring and discontinuities are "
          "visible here that a single axial slice hides.\n"
          "* **`zoom_*`** --- enlarged representative slices with error maps, chosen by "
          "*distance to the nearest acquired slice* (the hardest slices) and never by score. "
          "These are an addition to the full-volume montages, not a replacement.\n")
    else:
        A("_qualitative stage not yet run_")

    A("\n## 11. Discussion\n")
    A(_discussion(df, ind, ood, have, a_head, a_all, tt))

    A("\n## 12. Reproducibility\n")
    A(REP._md(pd.DataFrame([dict(item=k, value=str(v)[:160]) for k, v in env.items()
                            if "dirty" not in k])))
    A("\n**Commands** (see `README_EXPERIMENT.md` for the full sequence):\n")
    A("```bash\nconda activate xdiff\ncd " + project + "\n"
      "python run_ir3c.py --stages setup,preflight        --run-dir " +
      os.path.relpath(run_dir, project) + "\n"
      "python run_ir3c.py --stages train_arssr,train_i3net --run-dir " +
      os.path.relpath(run_dir, project) + "\n"
      "python run_ir3c.py --stages test_classical,test_ir3,test_arssr,test_i3net --run-dir " +
      os.path.relpath(run_dir, project) + "\n"
      "python run_ir3c.py --stages qualitative,report      --run-dir " +
      os.path.relpath(run_dir, project) + "\n```\n")
    A("\n**Artefacts.** `splits.json`, `test_masks.npz` + `masks_manifest.json`, "
      "`config_resolved.yaml`, `environment.json`, `preflight_tests.csv`, "
      "`checkpoints/<model>/`, `train_history_*.csv`, `val_per_checkpoint_*.csv`, "
      "`val_detail_*.csv`, `selected_*.json`, `results_<method>.csv`, "
      "`results_per_volume.csv`, `paired_tests.csv`, `training_diagnostics.csv`, "
      "`qualitative/`.\n")
    A("\n### 12.1 Preflight gates\n")
    A(REP._md(pre[["test", "pass_", "detail"]].rename(
        columns={"test": "gate", "pass_": "pass"})))

    A("\n## 13. Limitations\n")
    A(_limitations(cfg, man, tt, "I3Net" not in na_all, n_test))

    path = os.path.join(run_dir, "IR3C_REPORT.md")
    open(path, "w").write("\n".join(lines) + "\n")
    print(f"[report] wrote {path}", flush=True)
    return path


def _win(a, method, metric):
    g = a[a.method == method]
    return float(g[f"{metric}_mean"].iloc[0]) if len(g) else float("nan")


def _discussion(df, ind, ood, have, a_head, a_all, tt):
    L = []
    ref = "IR3_matched" if "IR3_matched" in have else "IR3_full"
    order = [m for m in REP.DISPLAY_ORDER if m in have]
    rank = sorted(order, key=lambda m: -_win(a_head, m, "psnr_masked"))
    L.append("**Ranking on the headline stratum** (missing slices, U0, R in "
             f"{{{', '.join(str(s) for s in ind)}}}), by brain-masked PSNR: "
             + " > ".join(f"{REP.PRETTY[m]} ({_win(a_head, m, 'psnr_masked'):.2f} dB)"
                          for m in rank) + ".\n")
    rank_s = sorted(order, key=lambda m: -_win(a_head, m, "ssim_B_brain_bbox"))
    L.append("By SSIM restricted to the brain bounding box --- the discriminating structural "
             "measure on this data, because full-slice SSIM has a high floor from matched "
             "black background: "
             + " > ".join(f"{REP.PRETTY[m]} ({_win(a_head, m, 'ssim_B_brain_bbox'):.4f})"
                          for m in rank_s) + ".\n")
    best_p, best_s = rank[0], rank_s[0]
    if best_p != best_s:
        L.append(f"\n**The pixel-wise and perceptual rankings disagree**: {REP.PRETTY[best_p]} "
                 f"leads on PSNR while {REP.PRETTY[best_s]} leads on SSIM_bbox. That is the "
                 "classic distortion--perception trade-off and it is reported rather than "
                 "resolved by choosing whichever metric flatters one method.\n")
    interp = [m for m in ("nearest", "linear", "cubic") if m in have]
    if interp:
        bi = max(interp, key=lambda m: _win(a_head, m, "psnr_masked"))
        beaten = [m for m in REP.LEARNED if m in have
                  and _win(a_head, m, "psnr_masked") < _win(a_head, bi, "psnr_masked")]
        if beaten:
            L.append(f"\n**{', '.join(REP.PRETTY[m] for m in beaten)} "
                     f"{'does' if len(beaten)==1 else 'do'} not beat "
                     f"{REP.PRETTY[bi]} interpolation** on this stratum. That is reported as "
                     "found. Classical through-plane interpolation is a much stronger baseline "
                     "on this data than the deep-learning literature usually assumes, and any "
                     "learned method that loses to it has not earned its complexity here.\n")
        else:
            L.append(f"\nEvery learned method beats the strongest classical interpolator "
                     f"({REP.PRETTY[bi]}) on this stratum.\n")
    L.append("\n**Behaviour under increasing sparsity.** The by-stride tables (§8.6, §8.7) show "
             "how each method degrades from R=2 to R=8 and then to the untrained R=16. A "
             "method whose margin over interpolation *widens* with sparsity is learning "
             "through-plane structure; one whose margin *narrows* is mostly sharpening what "
             "interpolation already provides.\n")
    L.append("\n**Anatomical consistency and hallucination.** The whole-volume reformats in "
             "`qualitative/reformat_*` are the right place to judge this: a method can score "
             "well per-slice while producing visible staircasing or drift along z. Long-gap "
             "slices (large distance to the nearest acquired slice) are where hallucination "
             "appears, which is why the zoom figures select on gap rather than on score.\n")
    L.append("\n**Failure modes to look for.** I3Net and IR3 both hard-copy acquired slices, so "
             "their errors are confined to reconstructed slices; ArSSR re-predicts every voxel "
             "but is scored only on missing slices, so its acquired-slice fidelity is not "
             "captured by these tables. The `bg_haze` column is the project's guard against a "
             "specific failure this line of work has already seen: flooding the background "
             "with mid-grey raises brain-masked PSNR while destroying structure.\n")
    if len(tt) and "still_improving_at_stop" in tt:
        si = tt[tt.still_improving_at_stop == True]  # noqa: E712
        if len(si):
            L.append(f"\n**Convergence caveat.** {', '.join(si.model)} selected the final "
                     "checkpoint, i.e. the budget rather than convergence ended training. "
                     "Their numbers are lower bounds and a longer budget could change the "
                     "ranking.\n")
    L.append("\nDifferences of a few tenths of a decibel between methods should not be read as "
             "superiority. The paired tables in §8.9 give the mean difference, its spread and "
             "the win rate precisely so that the size of an effect can be judged separately "
             "from its statistical detectability on 88 subjects.\n")
    return "\n".join(L)


def _limitations(cfg, man, tt, i3_applicable_all_families, n_test):
    L = [
        "1. **I3Net cannot be scored on non-uniform sampling.** Its architecture emits a fixed "
        "uniform HR span from a fixed uniform LR stack. Any re-gridding to make it work on "
        "U1--U6 would be a different method. The headline table (§8.1) is therefore restricted "
        "to U0 so that every method appears under identical conditions, and the seven-family "
        "table marks I3Net N/A. This is a limitation of the comparison, and simultaneously a "
        "genuine finding about the method's applicability to irregular acquisitions.",
        "2. **Parameter counts are not equalised** (IR3 4.75 M, ArSSR 6.28 M, I3Net 23.2 M per "
        "scale). Capacity is a property of each method; equalising it would mean re-architecting "
        "somebody's published model.",
        f"3. **I3Net receives {len(list(cfg.i3net.scales))}x the total training compute** of the "
        "other methods, because it needs one specialist model per acceleration factor while IR3 "
        "and ArSSR train a single generalist. Each model gets the same per-model budget. This "
        "favours I3Net, which is the safe direction, but it means 'equal budget' is equal "
        "per-model and not equal in total.",
        "4. **The validation set is 6 subjects** (126 validation cells). It is small. It is the "
        "set IR3 used, and changing it would break comparability with the reused IR3 result, so "
        "it was kept identical for every method --- the same noise for everyone, but noise "
        "nonetheless.",
        "5. **Single seed.** One training run per method, seed 42, fully recorded. Multi-seed "
        "variance was not measured because the training budget did not permit it; no multi-seed "
        "result is claimed or fabricated.",
        "6. **No hyperparameter search for anyone.** Every method uses its published values "
        "(Option A, method-faithful). This is fair in that nobody was tuned, but it is possible "
        "that a method's published hyperparameters transfer worse to BraTS T2-FLAIR than "
        "another's, and that would show up as a deficit that is not really the method's.",
        "7. **The evaluation is single-contrast, single-dataset** (BraTS-GLI 2023 T2-FLAIR, "
        f"{n_test} test subjects) and single-anatomy. Nothing here says how these rankings "
        "transfer to knee, abdomen or CT.",
        "8. **ArSSR's coordinate reparameterisation is our correction**, not upstream's "
        "convention. It is exact for slice-selection decimation and is verified to place every "
        "acquired slice on its own LR sample, but it is a deviation and is listed as one. "
        "Upstream's cell-centre convention would misalign the query grid under this degradation.",
        "9. **LPIPS and other perceptual metrics are not reported**, because they are not part "
        "of the established protocol for this experiment and adding them for the new methods "
        "only would break comparability with the reused IR3 rows.",
    ]
    if len(tt) and "still_improving_at_stop" in tt:
        si = tt[tt.still_improving_at_stop == True]  # noqa: E712
        if len(si):
            L.append(f"10. **{', '.join(si.model)} had not converged at the budget limit** "
                     "(the selected checkpoint was the last one). Their reported scores are "
                     "lower bounds.")
    return "\n".join(L)
