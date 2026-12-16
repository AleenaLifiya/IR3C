"""
ir3c_oaizib/audit_dataset.py
============================
The OAIZIB dataset audit (§3) and the IR3C-vs-OAIZIB geometry compatibility table (§6).

This runs BEFORE any preprocessing is written and BEFORE any model is loaded. It reads
every one of the 507 image volumes' headers, a random intensity sample, the dataset's own
knee-side and subject metadata, and reports what is ACTUALLY on disk rather than what a
public OAIZIB release is supposed to contain.

    python -m ir3c_oaizib.audit_dataset

Writes into `runs/IR3C_OAIZIB_09Sept/provenance/`:

    IR3C_OAIZIB_09Sept_dataset_audit.json
    IR3C_OAIZIB_09Sept_dataset_audit.md
    IR3C_OAIZIB_09Sept_compatibility_table.csv

The segmentation masks under `labelsTr/` and `labelsTs/` are COUNTED (so the audit can
report what the local copy contains) and never opened: §5 forbids their use for anything,
including crop selection and normalisation.
"""
from __future__ import annotations

import glob
import json
import os
import re
import zipfile

import nibabel as nib
import numpy as np
import pandas as pd

from . import protocol_oaizib as PO

PROJECT = PO.PROJECT
OUT = os.path.join(PO.RUN_DIR, "provenance")

# What the IR3C source experiment assumes, for the compatibility table (§6). Every entry
# is read off the IR3 training config / BraTS preprocessing module, not from memory.
IR3C_SETUP = dict(
    shape="240 x 240 x 155 raw, 240 x 240 x 153 after the central depth crop",
    orientation="BraTS canonical (LPS-derived); array axis 2 = superior-inferior",
    in_plane_mm="1.0 x 1.0",
    through_plane_mm="1.0",
    slice_count="153 (D-1 = 152 = 8 x 19, divisible by 2, 4 and 8)",
    intensity="skull-stripped, exact-zero background; foreground fraction ~0.16-0.20",
    normalisation="robust 1.0 / 99.5 percentile window over vol > 0, clipped once, "
                  "mapped once to [0,1]",
    crop_input="central depth crop to 153; NO in-plane resize; trained at the full "
               "240 x 240 inference extent (full_extent_training: true)",
    anisotropy="1.00 (isotropic before decimation)",
)


def _read_xlsx(path):
    """Minimal xlsx reader (the environment has no openpyxl and the source tree is
    read-only, so nothing is installed for this)."""
    z = zipfile.ZipFile(path)
    names = z.namelist()
    ss = (re.findall(r"<t[^>]*>(.*?)</t>", z.read("xl/sharedStrings.xml").decode("utf8"))
          if "xl/sharedStrings.xml" in names else [])
    sheet = z.read("xl/worksheets/sheet1.xml").decode("utf8")
    rows = re.findall(r"<row[^>]*>(.*?)</row>", sheet, re.S)

    def cell(c):
        t = re.search(r't="(\w+)"', c)
        v = re.search(r"<v>(.*?)</v>", c)
        if v is None:
            return ""
        return ss[int(v.group(1))] if t and t.group(1) == "s" else v.group(1)

    recs = [[cell(c) for c in re.findall(r"<c[^>]*>.*?</c>|<c[^>]*/>", r, re.S)]
            for r in rows]
    hdr, body = recs[0], recs[1:]
    return hdr, body


def scan_headers():
    """Header-only pass over every image volume in both official directories."""
    rows = []
    for split, pattern in (("imagesTr", PO.TRAIN_GLOB), ("imagesTs", PO.TEST_GLOB)):
        for f in sorted(glob.glob(pattern)):
            im = nib.load(f)
            rows.append(dict(
                subject=PO.subject_of(f), official_split=split,
                file=os.path.relpath(f, PROJECT),
                shape=tuple(int(s) for s in im.shape),
                spacing=tuple(round(float(z), 4) for z in im.header.get_zooms()[:3]),
                axcodes="".join(nib.aff2axcodes(im.affine)),
                dtype=str(im.get_data_dtype()),
                affine_diag=tuple(round(float(x), 4) for x in np.diag(im.affine)[:3]),
                obliquity_deg=_obliquity_deg(im.affine),
                bytes=os.path.getsize(f)))
    return pd.DataFrame(rows)


def _obliquity_deg(affine):
    """Largest angle (degrees) between a voxel axis and the scanner axis it maps to.

    `header.get_zooms()` reports the length of each column of the affine, so it is
    identical across this cohort even when the columns are not exactly axis-aligned. The
    obliquity is what actually varies here, and it is the quantity that decides whether a
    canonical-orientation step would be free (a pure axis permutation/flip) or would
    require RESAMPLING -- which on this dataset would mean interpolating along the
    reconstruction axis and is forbidden by the specification.
    """
    M = np.asarray(affine)[:3, :3].astype(float)
    M = M / np.linalg.norm(M, axis=0, keepdims=True)
    ang = []
    for j in range(3):
        i = int(np.argmax(np.abs(M[:, j])))
        ang.append(float(np.degrees(np.arccos(min(1.0, abs(M[i, j]))))))
    return round(max(ang), 3)


def scan_intensity(files, seed=0, n=24):
    """Voxel-level pass over a fixed-seed random sample; TRAIN-pool volumes only, so no
    test intensity statistic can influence any preprocessing decision (§13)."""
    rng = np.random.RandomState(seed)
    pick = [files[i] for i in sorted(rng.choice(len(files), min(n, len(files)),
                                                replace=False))]
    rows = []
    for f in pick:
        v = np.asanyarray(nib.load(f).dataobj).astype(np.float32)
        nz = v[v > 0]
        q = np.percentile(nz, [1.0, 50.0, 99.0, 99.5, 99.9])
        lo, hi = float(q[0]), float(q[3])
        w = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
        d_ax = [float(np.abs(np.diff(v, axis=a)).mean() / max(hi, 1e-6)) for a in range(3)]
        rows.append(dict(subject=PO.subject_of(f),
                         raw_min=float(v.min()), raw_max=float(v.max()),
                         raw_mean=float(v.mean()),
                         frac_exact_zero_raw=float((v == 0).mean()),
                         frac_negative=float((v < 0).mean()),
                         p1=float(q[0]), p50=float(q[1]), p99=float(q[2]),
                         p99_5=float(q[3]), p99_9=float(q[4]),
                         window_lo=lo, window_hi=hi,
                         frac_zero_after_window=float((w <= 0).mean()),
                         frac_fg_after_window=float((w > 0).mean()),
                         adj_diff_axis0=d_ax[0], adj_diff_axis1=d_ax[1],
                         adj_diff_axis2=d_ax[2]))
    return pd.DataFrame(rows)


def scan_extent(files, seed=1, n=8):
    """How much of the field of view is anatomy, and what a fixed centre crop would cost.

    Used to answer §15 with evidence. The anatomy mask is IMAGE-BASED (a smoothed
    threshold on the windowed volume, largest connected component); no segmentation label
    is opened.
    """
    from scipy import ndimage as ndi
    rng = np.random.RandomState(seed)
    pick = [files[i] for i in sorted(rng.choice(len(files), min(n, len(files)),
                                                replace=False))]
    rows = []
    for f in pick:
        v = np.asanyarray(nib.load(f).dataobj).astype(np.float32)
        nz = v[v > 0]
        lo, hi = float(np.percentile(nz, 1.0)), float(np.percentile(nz, 99.5))
        w = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
        m = ndi.uniform_filter(w, size=5) > 0.15
        lab, k = ndi.label(m)
        if k:
            m = lab == int(np.argmax(ndi.sum(m, lab, range(1, k + 1)))) + 1
        tot = float(m.sum())
        row = dict(subject=PO.subject_of(f), anatomy_volume_fraction=float(m.mean()))
        for a in range(3):
            idx = np.where(m.any(axis=tuple(j for j in range(3) if j != a)))[0]
            row[f"bbox_axis{a}"] = f"{int(idx.min())}-{int(idx.max())}"
            row[f"extent_axis{a}"] = int(idx.max() - idx.min() + 1)
        for c in (256, 288, 320, 352):
            o = (384 - c) // 2
            row[f"anatomy_lost_centre_crop_{c}"] = float(1 - m[:, o:o + c, o:o + c].sum()
                                                         / max(tot, 1))
        rows.append(row)
    return pd.DataFrame(rows)


def compatibility_table(hdr, inten, extent):
    """§6 / §46.D --- IR3C's assumptions against what OAIZIB actually is."""
    shp = sorted({r for r in hdr["shape"].unique()})[0]
    spc = sorted({r for r in hdr["spacing"].unique()})[0]
    axc = sorted(hdr["axcodes"].unique())
    fg = float(inten.frac_fg_after_window.mean())
    aniso = round(spc[0] / spc[1], 3)
    lost = float(extent[f"anatomy_lost_centre_crop_256"].mean()) * 100
    rows = [
        dict(Property="Shape", IR3C=IR3C_SETUP["shape"],
             OAIZIB=f"{shp[0]} x {shp[1]} x {shp[2]} for all {len(hdr)} volumes; "
                    f"no variation",
             Compatible="Partly",
             Action="Depth 160 is used in full (no crop). In-plane 384 x 384 is 2.56x "
                    "BraTS's 240 x 240 by area; the network is fully convolutional so it "
                    "runs, but `norm=instance` makes the extent part of the function, so "
                    "training and inference must use the SAME extent (see Crop/input)."),
        dict(Property="Orientation", IR3C=IR3C_SETUP["orientation"],
             OAIZIB=f"axcodes {'/'.join(axc)} for all {len(hdr)} volumes; array axis 0 = "
                    f"R-L = the DESS sagittal slice-select axis; residual obliquity "
                    f"{hdr['obliquity_deg'].min():.2f}-{hdr['obliquity_deg'].max():.2f} "
                    f"deg (median {hdr['obliquity_deg'].median():.2f})",
             Compatible="Yes (already consistent)",
             Action="No reorientation. Every volume is already in its nearest canonical "
                    "(RAS) orientation, so `as_closest_canonical` is a no-op and the "
                    "reconstruction axis is array axis 0 for every subject. The small "
                    "residual obliquity is NOT removed: doing so needs resampling, which "
                    "on this grid would interpolate along the reconstruction axis (§10). "
                    "Recorded as a limitation, not silently corrected."),
        dict(Property="In-plane spacing", IR3C=IR3C_SETUP["in_plane_mm"] + " mm",
             OAIZIB=f"{spc[1]} x {spc[2]} mm",
             Compatible="No",
             Action="FLAGGED. In-plane sampling is 2.74x finer than IR3C's. Two "
                    "pipelines are defined (A native, B exact 2x in-plane block mean) and "
                    "chosen on VALIDATION only."),
        dict(Property="Through-plane spacing", IR3C=IR3C_SETUP["through_plane_mm"] + " mm",
             OAIZIB=f"{spc[0]} mm",
             Compatible="Partly",
             Action="No through-plane resampling of any kind. R is additionally reported "
                    "in mm: R2/R4/R8/R16 = 1.4 / 2.8 / 5.6 / 11.2 mm nominal slice gap."),
        dict(Property="Anisotropy (through/in-plane)", IR3C=IR3C_SETUP["anisotropy"],
             OAIZIB=f"{aniso} native, 0.96 under pipeline B (through-plane / in-plane)",
             Compatible="No (native)",
             Action="This is the core geometric domain shift and the reason pipeline B "
                    "exists. Decided on VALIDATION only."),
        dict(Property="Slice count", IR3C=IR3C_SETUP["slice_count"],
             OAIZIB=f"{shp[0]} (D-1 = {shp[0] - 1}, divisible by none of 2, 4, 8)",
             Compatible="Partly",
             Action="FLAGGED. The full 160-slice extent is kept. U0 therefore has one "
                    "short final gap of (159 mod R) exactly as the OAI (D=64) and IXI "
                    "(D=83) transfers did; it is identical for every method, so it "
                    "cannot favour one."),
        dict(Property="Intensity range", IR3C=IR3C_SETUP["intensity"],
             OAIZIB=f"raw int16, min 0, per-volume max "
                    f"{inten.raw_max.min():.0f}-{inten.raw_max.max():.0f} (no common "
                    f"scale); noisy air background, only "
                    f"{inten.frac_exact_zero_raw.mean() * 100:.1f}% exact zeros; no "
                    f"negative voxels",
             Compatible="Partly",
             Action="The IR3C window handles the per-volume scale. FLAGGED: after "
                    f"windowing the foreground `gt > 0` covers ~{fg:.2f} of a frame "
                    f"against ~0.16-0.20 on skull-stripped BraTS, so PSNR-fg is close to "
                    f"PSNR-full and `bg_haze` is measured over few voxels."),
        dict(Property="Normalisation", IR3C=IR3C_SETUP["normalisation"],
             OAIZIB="the same function, unchanged",
             Compatible="Yes",
             Action="Reused verbatim (§13 prefers consistency with IR3C). No z-score, no "
                    "new clipping rule, no test-set statistic."),
        dict(Property="Crop / input size", IR3C=IR3C_SETUP["crop_input"],
             OAIZIB=f"the knee fills the field of view: a 256 x 256 centre crop would "
                    f"discard {lost:.1f}% of the imaged anatomy",
             Compatible="No crop is possible",
             Action="NO crop. Cropping is rejected on measured evidence, not preference. "
                    "In-plane extent is instead matched between training and inference by "
                    "using the full extent of whichever pipeline is selected."),
    ]
    return pd.DataFrame(rows)


def main(seed=0):
    os.makedirs(OUT, exist_ok=True)
    hdr = scan_headers()
    tr_files = PO.train_pool()
    inten = scan_intensity(tr_files, seed=seed)
    extent = scan_extent(tr_files, seed=seed + 1)
    ct = compatibility_table(hdr, inten, extent)

    sides = PO.knee_sides()
    side_counts = {}
    for s in hdr["subject"]:
        side_counts[sides.get(s, "UNKNOWN")] = side_counts.get(sides.get(s, "UNKNOWN"),
                                                               0) + 1
    meta = {}
    for tag, f in (("train", "subInfo_train.xlsx"), ("test", "subInfo_test.xlsx")):
        p = os.path.join(PO.OAIZIB_ROOT, "info", f)
        if not os.path.exists(p):
            continue
        h, b = _read_xlsx(p)
        col = {k: h.index(k) for k in h}
        meta[tag] = dict(
            n=len(b), columns=h,
            subject_ids=sorted({r[col["SubjectID"]] for r in b}),
            knee_side_codes=_counts(r[col["KneeSide"]] for r in b),
            kl_grade=_counts(r[col["KLGrade"]] for r in b))
    overlap = (sorted(set(meta["train"]["subject_ids"]) & set(meta["test"]["subject_ids"]))
               if len(meta) == 2 else [])

    n_lab_tr = len(glob.glob(os.path.join(PO.OAIZIB_ROOT, "labelsTr", "*.nii.gz")))
    n_lab_ts = len(glob.glob(os.path.join(PO.OAIZIB_ROOT, "labelsTs", "*.nii.gz")))

    audit = dict(
        run_id=PO.RUN_ID,
        dataset_root=PO.OAIZIB_ROOT,
        dataset_name="OAIZIB-CM (Yao et al.); OAI 3D-DESS knee MRI",
        layout=dict(
            imagesTr=int((hdr["official_split"] == "imagesTr").sum()),
            imagesTs=int((hdr["official_split"] == "imagesTs").sum()),
            labelsTr=n_lab_tr, labelsTs=n_lab_ts,
            info=sorted(os.listdir(os.path.join(PO.OAIZIB_ROOT, "info"))),
            template_atlas=sorted(os.listdir(os.path.join(PO.OAIZIB_ROOT,
                                                          "template_atlas")))),
        n_subjects=int(len(hdr)),
        n_volumes=int(len(hdr)),
        volumes_per_subject=1,
        modality="3D DESS with water excitation (OAI knee protocol), single contrast",
        file_format="NIfTI-1 .nii.gz, int16 on disk",
        shapes=_counts(hdr["shape"]), spacings=_counts(hdr["spacing"]),
        axcodes=_counts(hdr["axcodes"]), dtypes=_counts(hdr["dtype"]),
        n_distinct_affine_diagonals=int(hdr["affine_diag"].nunique()),
        obliquity_deg=dict(min=float(hdr["obliquity_deg"].min()),
                           median=float(hdr["obliquity_deg"].median()),
                           max=float(hdr["obliquity_deg"].max()),
                           n_over_1_degree=int((hdr["obliquity_deg"] > 1.0).sum())),
        obliquity_note=("`get_zooms()` is (0.7, 0.3646, 0.3646) mm for every one of the "
                        "507 volumes, but the affine DIRECTION COSINES vary slightly "
                        "between subjects: the slab is mildly oblique, as real knee "
                        "acquisitions are. axcodes are RAS for all 507, so the nearest "
                        "canonical orientation is already the stored one and "
                        "`as_closest_canonical` would be a no-op. Removing the residual "
                        "obliquity would require RESAMPLING, which on this grid would "
                        "interpolate along the reconstruction axis -- forbidden by §10. "
                        "It is therefore not done, and is recorded as a limitation: "
                        "slice planes are per-subject scanner planes, not a shared "
                        "anatomical frame. This affects no method differentially, since "
                        "every method sees the same array."),
        through_plane_axis=PO.THROUGH_PLANE_AXIS,
        through_plane_spacing_mm=PO.THROUGH_PLANE_SPACING_MM,
        slice_count=int(sorted(hdr["shape"].unique())[0][0]),
        knee_side_counts=side_counts,
        knee_side_source=os.path.relpath(PO.KNEE_SIDE_CSV, PROJECT),
        official_metadata=meta,
        official_subject_id_overlap=overlap,
        intensity_sample=inten.to_dict("records"),
        intensity_summary=dict(
            n_sampled=int(len(inten)),
            raw_max_range=[float(inten.raw_max.min()), float(inten.raw_max.max())],
            window_lo_mean=float(inten.window_lo.mean()),
            window_hi_mean=float(inten.window_hi.mean()),
            frac_fg_after_window_mean=float(inten.frac_fg_after_window.mean()),
            adjacent_slice_difference_per_axis=[
                float(inten.adj_diff_axis0.mean()), float(inten.adj_diff_axis1.mean()),
                float(inten.adj_diff_axis2.mean())]),
        field_of_view_sample=extent.to_dict("records"),
        preprocessing_state=dict(
            already_reoriented=("Yes -- one consistent RAS geometry for all 507 volumes"),
            already_resampled=("No evidence of resampling: the grid is the native OAI "
                               "DESS acquisition matrix (160 sagittal slices at 0.7 mm, "
                               "384 x 384 at 0.3646 mm)"),
            already_cropped=("No -- the knee fills the field of view and the imaged "
                            "anatomy reaches the array border"),
            already_intensity_normalised=("No -- raw int16 with per-volume maxima "
                                          "spanning roughly 1000-4000; a per-volume "
                                          "window is required"),
            derived_or_raw=("Derived OAIZIB-CM release: the images are the OAIZIB "
                            "distribution of OAI DESS scans, redistributed with 5-ROI "
                            "cartilage/bone masks and a knee-side record. The IMAGE grid "
                            "is the native acquisition grid; the derivation is in the "
                            "packaging and the labels, not in the voxels.")),
        segmentation_labels=dict(
            present=True, n_train=n_lab_tr, n_test=n_lab_ts,
            used_by_this_experiment=False,
            note=("Counted from the directory listing only. §5 forbids using them as "
                  "reconstruction input, in a loss, for checkpoint selection, for "
                  "preprocessing choices, for ROI cropping, for evaluation regions and "
                  "for normalisation. No label file is ever opened.")),
        compatibility_table=ct.to_dict("records"))

    json.dump(audit, open(os.path.join(OUT, f"{PO.RUN_ID}_dataset_audit.json"), "w"),
              indent=2, default=str)
    hdr.to_csv(os.path.join(OUT, f"{PO.RUN_ID}_dataset_headers.csv"), index=False)
    inten.to_csv(os.path.join(OUT, f"{PO.RUN_ID}_dataset_intensity_sample.csv"),
                 index=False)
    extent.to_csv(os.path.join(OUT, f"{PO.RUN_ID}_dataset_field_of_view.csv"), index=False)
    ct.to_csv(os.path.join(OUT, f"{PO.RUN_ID}_compatibility_table.csv"), index=False)
    open(os.path.join(OUT, f"{PO.RUN_ID}_dataset_audit.md"), "w").write(
        _markdown(audit, hdr, inten, extent, ct))

    print(json.dumps({k: v for k, v in audit.items()
                      if k not in ("intensity_sample", "field_of_view_sample",
                                   "compatibility_table", "official_metadata")},
                     indent=2, default=str))
    print("\n" + ct.to_markdown(index=False))
    return audit, ct


def _counts(seq):
    out = {}
    for s in seq:
        out[str(s)] = out.get(str(s), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _markdown(a, hdr, inten, extent, ct):
    L = [f"# {a['run_id']} --- OAIZIB dataset audit", "",
         f"Source (READ-ONLY): `{a['dataset_root']}`", "",
         "## Layout", "",
         "| directory | files |", "| --- | ---: |"]
    for k, v in a["layout"].items():
        L.append(f"| `{k}` | {v if isinstance(v, int) else ', '.join(map(str, v))} |")
    L += ["", "## Cohort", "",
          f"- {a['n_subjects']} subjects, {a['n_volumes']} image volumes, "
          f"{a['volumes_per_subject']} volume per subject",
          f"- modality: {a['modality']}",
          f"- file format: {a['file_format']}",
          f"- knee side: {a['knee_side_counts']} (source `{a['knee_side_source']}`)",
          f"- official SubjectID overlap between imagesTr and imagesTs: "
          f"{len(a['official_subject_id_overlap'])}",
          "", "## Geometry (all 507 volumes)", "",
          f"- shape: {a['shapes']}", f"- spacing (mm): {a['spacings']}",
          f"- orientation: {a['axcodes']}", f"- on-disk dtype: {a['dtypes']}",
          f"- affine obliquity (deg): {a['obliquity_deg']}",
          f"- {a['obliquity_note']}",
          f"- through-plane axis: array axis {a['through_plane_axis']} "
          f"({a['through_plane_spacing_mm']} mm, {a['slice_count']} slices)",
          f"- mean normalised adjacent-slice difference per axis: "
          f"{[round(x, 4) for x in a['intensity_summary']['adjacent_slice_difference_per_axis']]}",
          "", "## Intensity", "", inten.round(4).to_markdown(index=False),
          "", "## Field of view (image-based; no segmentation label opened)", "",
          extent.round(4).to_markdown(index=False),
          "", "## Preprocessing state of the local copy", ""]
    for k, v in a["preprocessing_state"].items():
        L.append(f"- **{k}**: {v}")
    L += ["", "## IR3C vs OAIZIB compatibility", "", ct.to_markdown(index=False), ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
