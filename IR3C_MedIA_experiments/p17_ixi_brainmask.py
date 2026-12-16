"""P17 (inference only): IXI-tiny re-scored inside the brain mask.

The paper scores IXI-tiny on `reference > 0`, which on this non-skull-stripped dataset is the
whole head. The author asked (BSPC handwritten review, P06-06) for the brain-mask protocol
that BraTS-GLI already uses implicitly. No run archives its IXI reconstructions, so every
method of every IXI table is re-run from its frozen checkpoint and frozen masks, and each
reconstruction is scored twice:

  scoring = "head"  : the original protocol (gate: must reproduce the stored PSNR, < 1e-3 dB)
  scoring = "brain" : reconstruction and reference multiplied by the IXI-tiny brain label
                      (`IXI_tiny/label`, binary), then scored by the same evaluator, so the
                      scored voxels are brain voxels of the missing slices

Grids (all on the frozen test masks):
  grid   : R in {2,4,8,16} x U0..U6 for linear/cubic/bicubic/nearest/ArSSR/IR3C (matched,
           full) and the direct-output fine-tune; DCSRNmix per factor (R 2/4/8, U0..U6);
           SAINT/I3Net native on U0 (R 2/4/8) and through imputation on U1..U6
  reject : every slice-rejection condition and method of IR3C_SliceReject_all

Models are built by IR3C_SliceReject_all/sra_datasets.IXI (the same loaders the paper's
rejection and P12 results use). Nothing is trained.

Output: runs/IR3C_BSPC_P17_ixi_brainmask/per_subject/<subject>.csv, STATUS.txt
"""
import json
import os
import sys
import time

import nibabel as nib
import numpy as np
import pandas as pd

PROJECT = "/path/to/IR3C"
for _p in (os.path.join(PROJECT, "IR3C_SliceReject_all"),
           os.path.join(PROJECT, "IR3C_experiments_V2", "stage2_finetune"), PROJECT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import sra_common as C                                       # noqa: E402
import sra_datasets as SD                                    # noqa: E402

SD.DCSRN_RS = (2, 4, 8)            # the grid needs DCSRNmix x8 as well

OUT = os.path.join(PROJECT, "runs", "IR3C_BSPC_P17_ixi_brainmask")
LABEL_DIR = os.path.join(PROJECT, "IXI_tiny", "label")
TOL = 1e-3
FAMS = ["U0", "U1", "U2", "U3", "U4", "U5", "U6"]
METRICS = ("psnr_masked", "ssim", "nmse", "mae")
A3 = os.path.join(PROJECT, "runs", "IR3C_MedIA_P3_A3direct_IXI",
                  "IR3C_MedIA_P3_A3direct_IXI_best_checkpoint.pt")
V2 = os.path.join(PROJECT, "IR3C_experiments_V2", "stage2_finetune", "IXI", "metrics",
                  "results_combined_v2.csv")
MATCHED_CSV = os.path.join(PROJECT, "runs", "IR3C_IXItiny_08Sept_matchedinit",
                           "IR3C_IXItiny_08Sept_matchedinit_results_per_volume.csv")
A3_CSV = os.path.join(PROJECT, "runs", "IR3C_MedIA_P3_A3direct_IXI", "metrics",
                      "results_IR3C_IXI.csv")
P12_DIR = os.path.join(PROJECT, "runs", "IR3C_MedIA_P12_uniform_workaround", "IXI", "families")
SR_CSV = os.path.join(PROJECT, "runs", "IR3C_SliceReject_all", "IXI", "metrics.csv")


def reconstruct_direct(model, vol_hw_d, ret, D, device):
    """Direct-output inference, copied from p3_a3_finetune.reconstruct_direct: x = clip(raw,
    0, 1) with the acquired slices hard-copied (no linear anchor)."""
    import torch
    import torch.nn.functional as F
    import ir2_components as C2
    with torch.inference_mode():
        x6, _, _ = C2.build_channels_ir2(vol_hw_d, ret, D)
        x6_t = torch.from_numpy(x6)[None].to(device)
        pads = []
        for n in (x6_t.shape[-1], x6_t.shape[-2], x6_t.shape[-3]):
            pads += [0, (-n) % C2.MULT]
        padded = F.pad(x6_t, pads, mode="replicate") if any(pads) else x6_t
        raw = model.raw(padded)[..., :D, :vol_hw_d.shape[0], :vol_hw_d.shape[1]]
        raw_hw_d = np.moveaxis(raw[0, 0].float().cpu().numpy(), 0, 2).astype(np.float32)
    x = np.clip(raw_hw_d, 0.0, 1.0).astype(np.float32)
    x[:, :, [int(r) for r in ret]] = vol_hw_d[:, :, [int(r) for r in ret]]
    return x


def stored_grid(ds):
    """(paper method name, subject, R, family) -> stored head-scored PSNR."""
    st = {}

    def put(t, src, dst):
        t = t[(t.method == src)]
        for s, R, f, v in zip(t.subject.astype(str), t.R, t.mask_family, t.psnr_masked):
            st[(dst, s, int(R), f)] = float(v)
    v2 = pd.read_csv(V2, low_memory=False)
    v2 = v2[v2.region == "missing"]
    for m in ("linear", "cubic", "bicubic", "nearest", "ArSSR_slowlr", "SAINT_rfn", "I3Net"):
        put(v2, m, m)
    put(v2, "IR3C_IXI", "IR3C_IXI")
    for R in (2, 4, 8):
        put(v2[v2.R == R], f"DCSRNmix_x{R}_besttrained", f"DCSRNmix_x{R}_besttrained")
    m = pd.read_csv(MATCHED_CSV, low_memory=False)
    put(m[m.region == "missing"], "IR3C_IXI", "IR3C_matched")
    a = pd.read_csv(A3_CSV, low_memory=False).rename(columns={"nominal_R": "R"})
    put(a[a.region == "missing"], "IR3C_IXI", "A3_direct")
    w = pd.concat(pd.read_csv(os.path.join(P12_DIR, f)) for f in sorted(os.listdir(P12_DIR)))
    for mm in ("SAINT_impute", "I3Net_impute"):
        put(w, mm, mm)
    return st


def stored_reject():
    d = pd.read_csv(SR_CSV)
    return {(m, str(s), c): float(v) for m, s, c, v in zip(d.method, d.subject, d.cond, d.psnr)}


def brain_of(subj, shape, axis):
    lab = nib.load(os.path.join(LABEL_DIR, f"{subj}_label.nii.gz")).get_fdata() > 0
    b = np.moveaxis(lab, axis, 2).astype(np.float32)
    assert b.shape == shape, f"{subj}: brain {b.shape} vs image {shape}"
    return b


def main():
    os.makedirs(os.path.join(OUT, "per_subject"), exist_ok=True)
    ds = SD.load_dataset("IXI")
    P, D = ds.ds.P, ds.D
    a3, a3info = SD._ir1(A3)
    ds.native["A3_direct"] = lambda gt, keep, R: reconstruct_direct(a3, gt, keep, D, SD.DEV)
    for k in ("cubic", "nearest"):
        ds.native[k] = lambda gt, keep, R, k=k: ds.interp(gt, keep, k)
    json.dump(dict(ds.provenance, A3_direct=a3info), open(os.path.join(OUT, "provenance.json"),
              "w"), indent=1, default=str)
    stg, str_ = stored_grid(ds), stored_reject()

    def recon(m, gt, base, keep, R):
        # cubic/nearest/direct output are not methods of sra_datasets; call them as the V2
        # and P3 test stages do (no extra copy-back or clipping), the rest as the paper does
        if m in ("cubic", "nearest", "A3_direct"):
            return np.asarray(ds.native[m](gt, keep, R), np.float32)
        return ds.recon(m, gt, base, keep, R)[0]

    # grid plan: (paper name, recon key, R list, family list)
    agn = [(n, k) for n, k in (("linear", "linear"), ("cubic", "cubic"), ("bicubic", "bicubic"),
                               ("nearest", "nearest"), ("ArSSR_slowlr", "ArSSR"),
                               ("IR3C_matched", "IR3C"), ("IR3C_IXI", "IR3C_full"),
                               ("A3_direct", "A3_direct"))]
    t0, n_done = time.time(), 0
    for i, (_, subj) in enumerate(ds.items):
        out = os.path.join(OUT, "per_subject", f"{subj}.csv")
        if os.path.exists(out):
            continue
        ts = time.time()
        gt, _ = ds.load(i)
        b = brain_of(subj, gt.shape, ds.axis)
        if i == 0:
            inside = float((gt[b > 0] > 0).mean())
            print(f"[P17] brain/foreground alignment {subj}: {inside:.4f} of brain voxels "
                  f"are foreground; brain = {(b > 0).sum() / max((gt > 0).sum(), 1):.3f} "
                  f"of foreground", flush=True)
            assert inside > 0.95, "brain label does not align with the prepared volume"
        gtb = gt * b
        rows = []

        def score(block, name, x, keep, ref, **kw):
            for scoring, (xx, gg) in (("head", (x, gt)), ("brain", (x * b, gtb))):
                ev = ds.evaluate(xx, gg, keep)
                r = dict(block=block, subject=subj, method=name, scoring=scoring,
                         **{q: float(ev[q]) for q in METRICS}, stored=ref, **kw)
                rows.append(r)
            h = rows[-2]["psnr_masked"]
            if np.isfinite(ref) and abs(h - ref) > TOL:
                raise SystemExit(f"[P17] GATE FAILED {subj} {block} {name} {kw}: "
                                 f"{h:.6f} vs stored {ref:.6f}")

        for R in (2, 4, 8, 16):
            for fam in FAMS:
                keep = [int(v) for v in ds.masks[f"R{R}_{fam}"]]
                base = ds.base(R) if R in (2, 4, 8) else None
                for name, key in agn:
                    x = recon(key, gt, base, keep, R)
                    score("grid", name, x, keep, stg.get((name, subj, R, fam), np.nan),
                          R=R, mask_family=fam)
                if R == 16:
                    continue
                nm = f"DCSRNmix_x{R}_besttrained"
                score("grid", nm, recon("DCSRNmix", gt, base, keep, R), keep,
                      stg.get((nm, subj, R, fam), np.nan), R=R, mask_family=fam)
                for mdl, native in (("SAINT", "SAINT_rfn"), ("I3Net", "I3Net")):
                    x = ds.recon(f"{mdl}_impute", gt, base, keep, R)[0]
                    name = native if fam == "U0" else f"{mdl}_impute"
                    score("grid", name, x, keep, stg.get((name, subj, R, fam), np.nan),
                          R=R, mask_family=fam)
        for (R, pat, p) in C.conditions():
            ck = C.cond_key(R, pat, p)
            base = ds.base(R)
            keep, _ = C.reject_mask(base, subj, R, pat, p)
            for m in C.METHODS:
                x = ds.recon(m, gt, base, keep, R)[0]
                score("reject", m, x, keep, str_.get((m, subj, ck), np.nan),
                      cond=ck, base_R=R, pattern=pat, p=p)
        g = pd.DataFrame(rows)
        assert g.stored.notna().sum() > 0
        g.to_csv(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)
        n_done += 1
        left = sum(not os.path.exists(os.path.join(OUT, "per_subject", f"{s}.csv"))
                   for _, s in ds.items)
        print(f"[P17] {i + 1}/{len(ds.items)} {subj} {time.time() - ts:.0f}s "
              f"ETA {(time.time() - t0) / n_done * left / 3600:.1f} h  gated "
              f"{int(g[g.scoring == 'head'].stored.notna().sum())}/"
              f"{int((g.scoring == 'head').sum())}", flush=True)
    parts = [pd.read_csv(os.path.join(OUT, "per_subject", f"{s}.csv")) for _, s in ds.items]
    pd.concat(parts).to_csv(os.path.join(OUT, "metrics.csv"), index=False)
    open(os.path.join(OUT, "STATUS.txt"), "w").write("DONE\n")


if __name__ == "__main__":
    main()
