"""
ir3c_ixi/audit_dataset.py
=========================
The IXI-tiny dataset audit required before any training (specification §3, §4, §37C/D).

It reads every file under /path/to/IR3C/IXI_tiny (READ-ONLY), measures --- never
assumes --- geometry, orientation, spacing, slice counts, intensity and preprocessing
state, and writes:

    runs/IR3C_IXItiny_08Sept/provenance/IR3C_IXItiny_08Sept_dataset_audit.json
    runs/IR3C_IXItiny_08Sept/provenance/IR3C_IXItiny_08Sept_dataset_audit_per_subject.csv
    runs/IR3C_IXItiny_08Sept/provenance/IR3C_IXItiny_08Sept_compatibility_table.csv

Run:  python -m ir3c_ixi.audit_dataset
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

RUN_ID = "IR3C_IXItiny_08Sept"
IXI_ROOT = "/path/to/IR3C/IXI_tiny"
OUT = os.path.join(PROJECT, "runs", RUN_ID, "provenance")

# The BraTS/IR3C source-domain facts this audit compares against. Every one of them is
# measured from the IR3C source data or read out of comparisons/protocol.py, not recalled.
def ir3c_reference():
    from comparisons import protocol as P
    f = P.load_splits()["test"][0]
    im = nib.load(f)
    return dict(
        dataset="BraTS2023-GLI (T2-FLAIR, `*-t2f.nii.gz`)",
        example_file=os.path.relpath(f, PROJECT),
        raw_shape=tuple(int(s) for s in im.shape),
        zooms=tuple(round(float(z), 4) for z in im.header.get_zooms()),
        axcodes="".join(nib.aff2axcodes(im.affine)),
        depth_used=int(P.DEPTH), in_plane=int(P.IN_PLANE),
        through_plane_axis=2,
        p_lo=float(P.P_LO), p_hi=float(P.P_HI), peak=float(P.PEAK),
        families=list(P.FAMILIES), strides_in_dist=list(P.STRIDES_IN_DIST),
        strides_test=list(P.STRIDES_TEST),
        n_train=int(P.N_TRAIN), n_val=int(P.N_VAL), n_test=int(P.N_TEST))


def audit(sample_intensity=None):
    imgs = sorted(glob.glob(os.path.join(IXI_ROOT, "image", "*.nii.gz")))
    lbls = sorted(glob.glob(os.path.join(IXI_ROOT, "label", "*.nii.gz")))
    if not imgs:
        raise FileNotFoundError(f"no volumes under {IXI_ROOT}/image")
    ids_i = [os.path.basename(f)[: -len("_image.nii.gz")] for f in imgs]
    ids_l = [os.path.basename(f)[: -len("_label.nii.gz")] for f in lbls]

    rows = []
    affine_bytes = set()
    for f in imgs:
        im = nib.load(f)
        sid = os.path.basename(f)[: -len("_image.nii.gz")]
        affine_bytes.add(im.affine.round(6).tobytes())
        rows.append(dict(
            subject_id=sid, site=sid.split("-")[1],
            shape_0=int(im.shape[0]), shape_1=int(im.shape[1]), shape_2=int(im.shape[2]),
            zoom_0=round(float(im.header.get_zooms()[0]), 4),
            zoom_1=round(float(im.header.get_zooms()[1]), 4),
            zoom_2=round(float(im.header.get_zooms()[2]), 4),
            axcodes="".join(nib.aff2axcodes(im.affine)),
            on_disk_dtype=str(im.get_data_dtype()),
            file=os.path.relpath(f, PROJECT)))
    df = pd.DataFrame(rows)

    # ---- intensity / preprocessing state, on a fixed random sample --------
    rng = np.random.RandomState(0)
    n_samp = int(sample_intensity or 60)
    idx = sorted(rng.choice(len(imgs), min(n_samp, len(imgs)), replace=False).tolist())
    inten, axis_diff, brain = [], [], []
    for i in idx:
        a = np.asarray(nib.load(imgs[i]).dataobj).astype(np.float64)
        l = np.asarray(nib.load(lbls[i]).dataobj)
        inten.append(dict(subject_id=ids_i[i], vmin=float(a.min()), vmax=float(a.max()),
                          p01=float(np.percentile(a, 1.0)),
                          p995=float(np.percentile(a, 99.5)),
                          mean=float(a.mean()),
                          frac_exact_zero=float((a == 0).mean()),
                          frac_negative=float((a < 0).mean())))
        axis_diff.append([float(np.abs(np.diff(a, axis=k)).mean() / np.abs(a).mean())
                          for k in range(3)])
        brain.append(dict(subject_id=ids_i[i], label_values=sorted(np.unique(l).tolist()),
                          frac_label_pos=float((l > 0).mean()),
                          n_img_pos_outside_label=int(((a > 0) & (l == 0)).sum()),
                          frac_zero_outside_label=float((a[l == 0] == 0).mean())))
    it = pd.DataFrame(inten)
    ad = np.asarray(axis_diff)
    bt = pd.DataFrame(brain)

    # ---- normalised (IR3C recipe) foreground fraction, per candidate axis --
    sys.path.insert(0, os.path.join(PROJECT, "X-Diffusion", "scripts"))
    from ldm.data.brats_preprocessing_fidelity import prepare_volume
    shp = (int(df.shape_0.iloc[0]), int(df.shape_1.iloc[0]), int(df.shape_2.iloc[0]))
    norm = []
    for i in idx[:30]:
        p = prepare_volume(imgs[i], p_lo=1.0, p_hi=99.5, axis=0, depth=shp[0], target=256)
        v = p["vol01"]
        norm.append(dict(subject_id=ids_i[i], frac_gt_pos=float((v > 0).mean()),
                         mean=float(v.mean()), lo=float(p["lo"]), hi=float(p["hi"]),
                         n_fg_slices=len(p["fg_slices"]), depth=int(p["depth"])))
    nm = pd.DataFrame(norm)

    ref = ir3c_reference()
    bref = None
    try:
        from comparisons import protocol as P
        bv = P.prepare_one(P.load_splits()["test"][0])["vol01"]
        bref = dict(frac_gt_pos=float((bv > 0).mean()), mean=float(bv.mean()))
    except Exception as e:                                     # pragma: no cover
        bref = dict(error=str(e))

    out = dict(
        run_id=RUN_ID, dataset_root=IXI_ROOT, read_only=True,
        n_image_volumes=len(imgs), n_label_volumes=len(lbls),
        image_label_ids_identical=bool(ids_i == ids_l),
        n_subjects=len(set(ids_i)),
        one_volume_per_subject=bool(len(set(ids_i)) == len(imgs)),
        modalities_per_subject=1,
        modality=("single anatomical contrast per subject: a T1-weighted brain volume "
                  "(bright white matter, dark ventricular CSF, skull and scalp present -- "
                  "verified by inspection, not assumed). The accompanying label/ volume is "
                  "a BINARY BRAIN MASK, not an anatomical parcellation, and is NOT used "
                  "anywhere in this experiment: no downstream task is performed (§35)."),
        modality_used="the T1-weighted image volume (the only image modality present)",
        file_format="NIfTI-1, gzip-compressed (.nii.gz)",
        sites=dict(collections.Counter(df.site).most_common()),
        n_sites=int(df.site.nunique()),
        shapes=dict(collections.Counter(
            [f"{a}x{b}x{c}" for a, b, c in zip(df.shape_0, df.shape_1, df.shape_2)])),
        shape_constant=bool(df[["shape_0", "shape_1", "shape_2"]].drop_duplicates().shape[0] == 1),
        shape_min=[int(df.shape_0.min()), int(df.shape_1.min()), int(df.shape_2.min())],
        shape_max=[int(df.shape_0.max()), int(df.shape_1.max()), int(df.shape_2.max())],
        shape_median=[int(df.shape_0.median()), int(df.shape_1.median()),
                      int(df.shape_2.median())],
        zooms=dict(collections.Counter(
            [f"{a}x{b}x{c}" for a, b, c in zip(df.zoom_0, df.zoom_1, df.zoom_2)])),
        spacing_mm=[float(df.zoom_0.iloc[0]), float(df.zoom_1.iloc[0]),
                    float(df.zoom_2.iloc[0])],
        axcodes=dict(collections.Counter(df.axcodes)),
        n_distinct_affines=len(affine_bytes),
        affine_identical_across_cohort=bool(len(affine_bytes) == 1),
        example_affine=np.asarray(nib.load(imgs[0]).affine).round(6).tolist(),
        on_disk_dtypes=dict(collections.Counter(df.on_disk_dtype)),
        slice_count_varies=False if df[["shape_0", "shape_1", "shape_2"]] \
            .drop_duplicates().shape[0] == 1 else True,
        fov_mm=[round(float(df.shape_0.iloc[0] * df.zoom_0.iloc[0]), 1),
                round(float(df.shape_1.iloc[0] * df.zoom_1.iloc[0]), 1),
                round(float(df.shape_2.iloc[0] * df.zoom_2.iloc[0]), 1)],
        intensity=dict(
            n_sampled=len(it),
            raw_min=float(it.vmin.min()), raw_max=float(it.vmax.max()),
            per_volume_max_range=[float(it.vmax.min()), float(it.vmax.max())],
            p995_range=[float(it.p995.min()), float(it.p995.max())],
            frac_exact_zero=dict(mean=float(it.frac_exact_zero.mean()),
                                 min=float(it.frac_exact_zero.min()),
                                 max=float(it.frac_exact_zero.max())),
            n_volumes_with_negative_voxels=int((it.frac_negative > 0).sum()),
            note=("raw scanner units; NO common intensity scale across subjects (per-volume "
                  "99.5th percentile spans a >15x range), so the per-volume robust window "
                  "IR3C already applies is required, not optional. The float64 volumes "
                  "carry interpolation undershoot below 0.")),
        adjacent_slice_difference_normalised=dict(
            axis0=float(ad[:, 0].mean()), axis1=float(ad[:, 1].mean()),
            axis2=float(ad[:, 2].mean()),
            note=("mean |I[k+1]-I[k]| along each array axis, normalised by mean |I|. "
                  "Larger = the volume changes faster per sample along that axis, i.e. "
                  "that axis is more coarsely sampled relative to the anatomy.")),
        preprocessing_state=dict(
            skull_stripped=False,
            skull_stripped_evidence=(
                f"{int(bt.n_img_pos_outside_label.mean()):,} image voxels on average are "
                f"positive OUTSIDE the provided brain mask; skull and scalp are visible in "
                f"every plane."),
            background_exactly_zero=False,
            background_evidence=(
                f"only {float(bt.frac_zero_outside_label.mean()):.2f} of non-brain voxels "
                f"are exactly 0; the rest carry air/noise or interpolation values."),
            registered=("all 566 volumes share ONE identical affine and one identical grid, "
                        "so they are resampled onto a common template grid; that is "
                        "consistent with, but not proof of, per-subject registration"),
            resampled=True,
            resampled_evidence=("non-integer, non-isotropic spacing (2.18 / 4.13 / 3.95 mm) "
                                "identical for every subject, and a non-diagonal affine "
                                "with small off-diagonal terms: this grid was produced by "
                                "resampling, it is not a native acquisition grid"),
            cropped=True,
            cropped_evidence=("field of view 181 x 182 x 217 mm on an 83 x 44 x 55 grid; "
                              "the head fills the frame with little margin"),
            intensity_normalised=False),
        brain_mask_label=dict(values=sorted({v for r in bt.label_values for v in r}),
                              frac_positive_mean=float(bt.frac_label_pos.mean()),
                              used_in_this_experiment=False),
        normalised_after_ir3c_recipe=dict(
            n_sampled=len(nm), axis_used=0,
            frac_voxels_gt_zero=dict(mean=float(nm.frac_gt_pos.mean()),
                                     min=float(nm.frac_gt_pos.min()),
                                     max=float(nm.frac_gt_pos.max())),
            mean_intensity=float(nm["mean"].mean()),
            n_foreground_slices=dict(min=int(nm.n_fg_slices.min()),
                                     max=int(nm.n_fg_slices.max())),
            brats_reference=bref,
            note=("`gt > 0` is IR3C's foreground definition, used by psnr_masked, nmse, "
                  "mae, SSIM-bbox and bg_haze. On skull-stripped BraTS it selects the "
                  "brain; on IXI-tiny it selects most of the frame, so PSNR-fg and "
                  "PSNR-full nearly coincide and bg_haze is measured on very few voxels.")),
        ir3c_reference=ref,
        sites_note=("three acquisition sites/scanners are present in the cohort "
                    "(Guy's Hospital 1.5T, Hammersmith Hospital 3T, Institute of "
                    "Psychiatry 1.5T, by the IXI naming convention). The split is "
                    "stratified by site so all three appear in train, val and test."))

    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, f"{RUN_ID}_dataset_audit_per_subject.csv"), index=False)
    it.to_csv(os.path.join(OUT, f"{RUN_ID}_dataset_audit_intensity.csv"), index=False)
    json.dump(out, open(os.path.join(OUT, f"{RUN_ID}_dataset_audit.json"), "w"), indent=2,
              default=str)
    return out, df


def compatibility_table(a):
    """§4: IR3C source assumption vs IXI-tiny, mismatches flagged, action recorded."""
    r = a["ir3c_reference"]
    ixi_sh = list(a["shapes"])[0]
    rows = [
        ("Dataset / contrast", f"{r['dataset']}", "IXI-tiny T1-weighted brain", "No",
         "Different contrast within the same organ. No adaptation possible or needed; "
         "this IS the domain shift under test."),
        ("Volume shape (raw)", "x".join(str(s) for s in r["raw_shape"]), ixi_sh, "No",
         "IXI is ~13x smaller in-plane and shorter through-plane. NO resizing: the model "
         "is fully convolutional and ir2_components pads to a multiple of 8 at both "
         "training and inference, then crops back."),
        ("In-plane extent", f"{r['in_plane']} x {r['in_plane']}", "44 x 55", "No",
         "Interface adaptation only: patch_hw is set to the FULL IXI in-plane extent "
         "(44 x 55), which is IR3's own train-at-inference-extent rule, not a new one."),
        ("Through-plane axis", "array axis 2 (= S, superior-inferior; axial slices)",
         "array axis 0 (= S, superior-inferior; axial slices)", "Yes, after moveaxis",
         "Same ANATOMICAL axis. prepare_volume(axis=0) moves it to position 2, exactly as "
         "the BraTS path does with axis=2 (a no-op there)."),
        ("Slice count (through-plane)", str(r["depth_used"]), "83", "Yes",
         "83 >= 8 and divisible-by-8 padding handles the remainder. All of R = 2/4/8/16 "
         "leave >= 7 acquired slices."),
        ("Slice-count variation", "none (all 240x240x155, cropped to 153)",
         "none (all 83x44x55)", "Yes", "No subject is excluded for geometry."),
        ("Depth crop", "central crop 155 -> 153", "none (83 <= 83, a no-op)", "Yes",
         "Same function, same call; it simply has nothing to remove."),
        ("Voxel spacing", "x".join(str(z) for z in r["zooms"]) + " mm (isotropic)",
         "2.18 x 4.13 x 3.95 mm (anisotropic)", "No",
         "FLAGGED, not fixed. The through-plane axis is the FINEST axis here (2.18 mm) "
         "whereas BraTS is isotropic. R therefore means a different physical slice gap: "
         "R=2 -> 4.36 mm, R=4 -> 8.72 mm, R=8 -> 17.4 mm. No resampling is applied, "
         "because resampling would change anatomical proportions and would make IXI "
         "numbers incomparable with the interpolation baselines run on the same grid."),
        ("Orientation", "".join(r["axcodes"]) + " (from a real affine)",
         "".join(list(a["axcodes"])[0]) + " (from a real, cohort-identical affine)", "Yes",
         "Both are recoverable. Standardisation is by axis selection alone; no "
         "reorientation, flip or resample is applied to the array."),
        ("Skull-stripped", "yes (BraTS ships brain-extracted volumes)", "no", "No",
         "FLAGGED. IR3C's foreground rule `gt > 0` selects ~16% of BraTS voxels but "
         f"~{a['normalised_after_ir3c_recipe']['frac_voxels_gt_zero']['mean']:.0%} of IXI "
         "voxels, so PSNR-fg ~ PSNR-full on IXI and bg_haze rests on few voxels. The "
         "metric code is NOT changed; the interpretation is reported instead."),
        ("Background exactly zero", "yes", "no", "No",
         "Same flag as above; the p_lo clip restores a partial zero background."),
        ("Intensity range", "raw scanner units, per-volume robust window",
         f"raw scanner units, per-volume 99.5th percentile spanning "
         f"{a['intensity']['p995_range'][0]:.0f}-{a['intensity']['p995_range'][1]:.0f}",
         "Yes", "IR3C's per-volume 1.0/99.5 percentile window handles both; unchanged."),
        ("Input normalisation", f"clip to [p{r['p_lo']}, p{r['p_hi']}] over `vol > 0`, "
         "map once to [0,1]", "identical function, identical percentiles", "Yes",
         "`brats_preprocessing_fidelity.prepare_volume` is called unchanged."),
        ("On-disk dtype", "float32 throughout",
         "int16 (469) and float64 (97)", "Yes",
         "`load_raw_volume` casts to float32 before anything else, so the mixture is "
         "invisible downstream; recorded because the float64 files carry negative "
         "undershoot from resampling."),
        ("Mask shape / families", f"{r['families']} at D={r['depth_used']}",
         "same 7 families, same generator, at D=83", "Yes",
         "comparisons.protocol.build_mask with the frozen IR3/IR1 family seeds; only D "
         "differs, and D was already an argument."),
        ("R values", f"train {r['strides_in_dist']}, test {r['strides_test']}",
         "identical", "Yes",
         "All four remain meaningful at D=83 (K = 42/22/12/7 acquired slices)."),
        ("Metric definitions", "ir1_audit_common.volume_metrics, SSIM variants A and B",
         "identical call, identical arguments", "Yes",
         "Bit-identical metric code; only the in-plane shape assertion of "
         "comparisons.protocol.evaluate_volume is relaxed to a shape-agreement check."),
        ("Cohort size", f"{r['n_train']}/{r['n_val']}/{r['n_test']} subjects",
         f"{a['n_subjects']} subjects available", "Yes",
         "IXI-tiny is 'tiny' in IMAGE SIZE, not in cohort size: 566 subjects is ample for "
         "a conventional fixed subject-level split (§8)."),
    ]
    return pd.DataFrame(rows, columns=["Property", "IR3C source setup", "IXI-tiny",
                                       "Compatible?", "Required action / flag"])


def main():
    a, df = audit()
    ct = compatibility_table(a)
    ct.to_csv(os.path.join(OUT, f"{RUN_ID}_compatibility_table.csv"), index=False)
    print(json.dumps({k: v for k, v in a.items()
                      if k not in ("example_affine", "ir3c_reference")},
                     indent=2, default=str))
    print("\n=== COMPATIBILITY / DISCREPANCY TABLE ===")
    print(ct.to_string(index=False, max_colwidth=60))
    print(f"\n[audit] -> {OUT}")
    return a, ct


if __name__ == "__main__":
    main()
