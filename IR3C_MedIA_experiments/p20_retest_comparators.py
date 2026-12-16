"""P20 (inference only): re-test the BraTS-GLI comparator checkpoints whose pick changed when
selection moved to the full validation list (P18, p18_fullval_reselect.py).

Only the changed checkpoints are re-run; unchanged ones keep their stored results. The new
pick is swapped in where every BraTS pipeline reads it, `IR3C_LPIPS.brats_methods._sel_main /
_sel_more` (and the ArSSR loader, which reads its selection file directly), so models are
built, run and scored by the unchanged pipeline code (sra_datasets.BraTS, as P12/P13 do).

Stages (each over the 88 BraTS-GLI test volumes, resumable per volume):
  grid    U0 (native grid) and U1-U6 (imputation; ArSSR native) at the method's factors
  reject  every slice-rejection condition of IR3C_SliceReject_all (impute + subset)
  ds_u0   downstream Dice on U0 (brain-masked pipeline of P11, on-the-fly restoration as P13)
  ds_rej  downstream Dice after 30% rejection (P13)
  real    five extra mask realisations per irregular family at R=4 (P5/P12 realisations)
  gap     per-slice error vs gap geometry (P6, Fig. 8): native U0 and SAINT impute/subset
          under rejection; gated against the P6 cell PSNR

Gate (per stage, first test volume, OLD picks): every cell reproduces the stored value
(PSNR < 1e-3 dB, Dice < 1e-3). Only then is the stage run with the NEW picks.

    python p20_retest_comparators.py                 # all stages, gates first
Output: runs/IR3C_BSPC_P20_retest/<stage>/<subject>.csv, gate_<stage>.json, STATUS.txt
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

PROJECT = "/path/to/IR3C"
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(PROJECT, "IR3C_SliceReject_all"), os.path.join(PROJECT, "downstream_ir3c"),
           PROJECT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RUNS = os.path.join(PROJECT, "runs")
OUT = os.path.join(RUNS, "IR3C_BSPC_P20_retest")
P18 = os.path.join(RUNS, "IR3C_BSPC_P18_fullval_reselect")
STAGES = ["grid", "reject", "ds_u0", "ds_rej", "real", "gap"]
FAMS = ["U1", "U2", "U3", "U4", "U5", "U6"]
TOL_PSNR, TOL_DICE = 1e-3, 1e-3
PY = sys.executable

# P18 model -> (pipeline method, factor or None for all factors)
P18_MODELS = {"SAINT_rfn": ("SAINT", None), "I3Net_x2": ("I3Net", 2), "I3Net_x4": ("I3Net", 4),
              "I3Net_x8": ("I3Net", 8), "ArSSR_slowlr": ("ArSSR", None),
              "DCSRNmix_x2": ("DCSRNmix", 2), "DCSRNmix_x4": ("DCSRNmix", 4),
              "DCSRNmix_x8": ("DCSRNmix", 8)}
ALL_R = {"SAINT": (2, 4, 8), "I3Net": (2, 4, 8), "ArSSR": (2, 4, 8), "DCSRNmix": (2, 4, 8)}


def changed():
    """{pipeline method: factors whose pick changed} from the finished P18 selections."""
    out = {}
    for m, (pm, R) in P18_MODELS.items():
        p = os.path.join(P18, f"selected_{m}.json")
        if os.path.exists(p) and json.load(open(p))["changed"]:
            out.setdefault(pm, set()).update(ALL_R[pm] if R is None else (R,))
    return {k: tuple(sorted(v)) for k, v in out.items()}


def install_override():
    """Route the changed P18 picks into brats_methods (no file is modified)."""
    from IR3C_LPIPS import brats_methods as BM
    new = {}
    for m in P18_MODELS:
        p = os.path.join(P18, f"selected_{m}.json")
        if os.path.exists(p):
            s = json.load(open(p))
            if s["changed"]:
                new[os.path.dirname(s["selected_path"])] = s
    hits = set()

    def wrap(fn):
        def sel(name):
            s = fn(name)
            n = new.get(os.path.dirname(s["selected_path"]))
            if n is None:
                return s
            hits.add(name)
            return dict(s, selected_step=int(n["selected_step"]),
                        selected_epoch=int(n["selected_step"]),
                        selected_path=n["selected_path"],
                        selected_macro_psnr=n["selected_macro_psnr"],
                        selected_macro_ssim=n["selected_macro_ssim"],
                        criterion="P18: shared rule on 122 clean validation scans")
        return sel
    BM._sel_main, BM._sel_more = wrap(BM._sel_main), wrap(BM._sel_more)
    _sel = BM._sel_main

    def _load_arssr_slowlr():               # original reads its json directly; same body
        import torch
        from omegaconf import OmegaConf
        name = str(BM.CFG.arssr_sensitivity.name)
        sel = _sel(name)
        ck = torch.load(os.path.join(BM.RUN_MAIN, sel["selected_path"]), map_location="cpu",
                        weights_only=False)
        c = BM.CFG.arssr
        net = BM.AR.build_model(BM.DEVICE, str(c.encoder_name), int(c.feature_dim),
                                int(c.decoder_depth), int(c.decoder_width))
        net.load_state_dict(ck["state_dict"])
        net.eval()
        return net, OmegaConf.to_container(c.inference), sel
    BM._load_arssr_slowlr = _load_arssr_slowlr
    return hits


class Ctx:
    def __init__(self, seg=False):
        import sra_common as RC
        import sra_datasets as SD
        self.RC, self.SD = RC, SD
        self.ds = SD.load_dataset("BraTS")
        self.P, self.D = self.ds.P, self.ds.D
        self.fm = self.P.load_frozen_masks(self.ds.BM.RUN_MAIN)
        self.seg = None
        if seg:
            import ds_common as C
            self.C = C
            self.seg, _ = C.build_segmenter()

    def base(self, R):
        return [int(z) for z in self.P.build_mask(self.D, R, "U0")]


def recon(cx, name, gt, keep, R):
    x, _ = cx.ds.recon(name, gt, cx.base(R), keep, R)
    return x


def metr(cx, x, gt, keep):
    ev = cx.ds.evaluate(x, gt, keep)
    return {q: float(ev[q]) for q in ("psnr_masked", "ssim", "nmse", "mae") if q in ev}


def dice(cx, S, x, prep, keep, brain, ref, sp):
    import nibabel as nib
    from brats_ssa_downstream import segmentation_metrics as SM
    C = cx.C
    f = C.modality_paths(S)
    rp = os.path.join(OUT, "tmp", f"{S}_recon.nii.gz")
    C.restore_to_original_nifti(x, prep, f["t2f"], keep, rp, hardcopy=True, mode="exact_inverse")
    img = nib.load(rp)
    vol = np.asarray(img.dataobj, dtype=np.float32)
    vol[~brain] = 0.0
    tmp = os.path.join(OUT, "tmp", f"{S}_seg.nii.gz")
    nib.save(nib.Nifti1Image(vol, img.affine, img.header), tmp)
    pr, _, _, _ = C.segment(cx.seg, S, tmp)
    os.remove(tmp)
    os.remove(rp)
    met = SM.region_metrics(pr, ref, sp)
    return {f"{q}_dice": met[f"{q}_dice"] for q in C.REGIONS}


def cells(stage, ch):
    """(pipeline name, stored name, R, family / cond, extra) of one volume."""
    import sra_common as RC
    out = []
    for m, Rs in ch.items():
        uni = m in ("SAINT", "I3Net")
        if stage in ("grid", "ds_u0"):
            for R in Rs:
                out.append((f"{m}_impute" if uni else m, m, R, "U0", None))
                if stage == "grid":
                    for fam in FAMS:
                        out.append((f"{m}_impute" if uni else m,
                                    f"{m}_impute" if uni else m, R, fam, None))
        elif stage in ("reject", "ds_rej"):
            names = [f"{m}_impute", f"{m}_subset"] if uni else [m]
            for (R, pat, p) in RC.conditions():
                if R not in Rs or (stage == "ds_rej" and p != 0.3):
                    continue
                for n in names:
                    out.append((n, n, R, RC.cond_key(R, pat, p), (pat, p)))
        elif stage == "real" and 4 in Rs:
            for fam in FAMS:
                for k in range(5):
                    n = f"{m}_impute" if uni else m
                    out.append((n, n, 4, fam, k))
    return out


def stored(stage):
    if stage == "grid":
        c = pd.read_csv(os.path.join(PROJECT, "IR3C_more_comparisons/metrics/results_combined.csv"),
                        low_memory=False)
        c = c[(c.region == "missing") & (c.mask_family == "U0")]
        st = {(m, str(s), int(R), "U0"): v for m, s, R, v in
              zip(c.method, c.subject, c.R, c.psnr_masked)}
        a = pd.read_csv(os.path.join(PROJECT, "IR3C_more_comparisons/metrics/results_combined.csv"),
                        low_memory=False)
        a = a[(a.region == "missing") & (a.method == "ArSSR_slowlr")]
        st.update({("ArSSR", str(s), int(R), f): v for s, R, f, v in
                   zip(a.subject, a.R, a.mask_family, a.psnr_masked)})
        d = os.path.join(RUNS, "IR3C_MedIA_P12_uniform_workaround/BraTS/families")
        w = pd.concat(pd.read_csv(os.path.join(d, f)) for f in sorted(os.listdir(d)))
        w = w[w.mask_family != "U0"]
        st.update({(m, str(s), int(R), f): v for m, s, R, f, v in
                   zip(w.method, w.subject, w.R, w.mask_family, w.psnr_masked)})
        return st
    if stage == "reject":
        m = pd.read_csv(os.path.join(RUNS, "IR3C_SliceReject_all/BraTS/metrics.csv"))
        return {(n, str(s), int(R), c): v for n, s, R, c, v in
                zip(m.method, m.subject, m.base_R, m.cond, m.psnr)}
    if stage == "real":
        d = os.path.join(RUNS, "IR3C_MedIA_P12_uniform_workaround/BraTS/realisations")
        w = pd.concat(pd.read_csv(os.path.join(d, f)) for f in sorted(os.listdir(d)))
        st = {(m, str(s), 4, f, int(k)): v for m, s, f, k, v in
              zip(w.method, w.subject, w.mask_family, w.k, w.psnr_masked)}
        p5 = pd.read_csv(os.path.join(RUNS, "IR3C_MedIA_P5_realisations/cells_all.csv"))
        st.update({("ArSSR", str(s), 4, f, int(k)): v for s, f, k, m, v in
                   zip(p5.subject, p5.family, p5.k, p5.method, p5.psnr) if m == "ArSSR"})
        return st
    if stage == "ds_u0":
        d = pd.read_csv(os.path.join(RUNS, "IR3C_MedIA_P11_brainmask_downstream/per_volume.csv"))
        return {(m, str(s), int(R), "U0"): r for m, s, R, r in
                zip(d.method, d.subject_id, d.R,
                    d[["WT_dice", "TC_dice", "ET_dice"]].to_dict("records"))}
    d = pd.read_csv(os.path.join(RUNS, "IR3C_MedIA_P13_rejection_downstream/per_volume.csv"))
    return {(m, str(s), int(R), c): r for m, s, R, c, r in
            zip(d.method, d.subject_id, d.base_R, d.cond,
                d[["WT_dice", "TC_dice", "ET_dice"]].to_dict("records"))}


def run_stage(stage, mode, limit=None):
    """mode 'gate': old picks, first volume, compare to stored; 'new': override, all volumes."""
    hits = install_override() if mode == "new" else set()
    ch = changed()
    seg = stage.startswith("ds_")
    cx = Ctx(seg=seg)
    st = stored(stage)
    root = os.path.join(OUT, stage)
    os.makedirs(root, exist_ok=True)
    os.makedirs(os.path.join(OUT, "tmp"), exist_ok=True)
    if stage == "real":
        z = np.load(os.path.join(RUNS, "IR3C_MedIA_P5_realisations", "masks.npz"))
    items = cx.ds.items[:1] if mode == "gate" else cx.ds.items
    worst, t0, n = 0.0, time.time(), 0

    def outs(S):
        return {m: os.path.join(root, f"{S}__{m}.csv") for m in ch}
    for i, (fpath, S) in enumerate(items):
        todo = {m: Rs for m, Rs in ch.items()
                if mode == "gate" or not os.path.exists(outs(S)[m])}
        if not todo:
            continue
        plan = cells(stage, todo)
        ts = time.time()
        prep = cx.P.prepare_one(fpath)
        gt = prep["vol01"]
        if seg:
            import nibabel as nib
            from p11_brainmask_downstream import brain_mask
            f = cx.C.modality_paths(S)
            brain = brain_mask(f)
            sp = tuple(float(q) for q in nib.load(f["t2f"]).header.get_zooms()[:3])
            img = nib.load(f["t2f"])
            vol = np.asarray(img.dataobj, dtype=np.float32)
            vol[~brain] = 0.0
            tmp = os.path.join(OUT, "tmp", f"{S}_ref.nii.gz")
            nib.save(nib.Nifti1Image(vol, img.affine, img.header), tmp)
            ref, _, _, _ = cx.C.segment(cx.seg, S, tmp)
            os.remove(tmp)
        rows = []
        for (name, sname, R, key, extra) in plan:
            if stage in ("grid", "ds_u0"):
                keep = cx.base(R) if key == "U0" else [int(v) for v in cx.fm[f"R{R}_{key}"]]
            elif stage in ("reject", "ds_rej"):
                keep, _ = cx.RC.reject_mask(cx.base(R), S, R, extra[0], extra[1])
            else:
                keep = [int(v) for v in z[f"{S}|{key}|{extra}"]]
            x = recon(cx, name, gt, keep, R)
            r = dict(subject=S, method=sname, R=R, key=key,
                     k=extra if stage == "real" else -1, **metr(cx, x, gt, keep))
            if seg:
                r.update(dice(cx, S, x, prep, keep, brain, ref, sp))
            ref_v = st.get((sname, S, R, key, extra) if stage == "real" else (sname, S, R, key))
            if mode == "gate":
                if ref_v is None:
                    raise SystemExit(f"[P20 gate] {stage}: no stored value for {sname} R{R} {key}")
                if seg:
                    d = max(abs(r[q] - ref_v[q]) for q in ("WT_dice", "TC_dice", "ET_dice"))
                    ok = d <= TOL_DICE
                else:
                    d = abs(r["psnr_masked"] - ref_v)
                    ok = d <= TOL_PSNR
                worst = max(worst, d)
                print(f"[P20 gate] {stage} {sname} R{R} {key} {extra}: diff {d:.2e}", flush=True)
                if not ok:
                    raise SystemExit(f"[P20 gate] FAILED {stage} {sname} R{R} {key}")
            else:
                r["old_stored"] = (ref_v if not isinstance(ref_v, dict)
                                   else ref_v["WT_dice"]) if ref_v is not None else np.nan
            rows.append(r)
        if mode == "gate":
            json.dump(dict(stage=stage, subject=S, n_cells=len(rows), max_diff=worst,
                           changed=ch), open(os.path.join(OUT, f"gate_{stage}.json"), "w"),
                      indent=1)
            return
        g = pd.DataFrame(rows)
        for m in todo:
            o = outs(S)[m]
            base_m = g.method.str.split("_").str[0] == m
            g[base_m].to_csv(o + ".tmp", index=False)
            os.replace(o + ".tmp", o)
        n += 1
        left = sum(not all(os.path.exists(v) for v in outs(s).values()) for _, s in cx.ds.items)
        print(f"[P20] {stage} {i + 1}/{len(cx.ds.items)} {S} {time.time() - ts:.0f}s "
              f"ETA {(time.time() - t0) / n * left / 3600:.1f} h  overrides {sorted(hits)}",
              flush=True)
    open(os.path.join(root, "DONE"), "w").write(json.dumps(changed()) + "\n")


def run_gap(mode):
    """P6 per-slice rows for the changed SAINT / I3Net picks (p6_gap_error.slice_rows)."""
    import p6_gap_error as P6
    hits = install_override() if mode == "new" else set()
    ch = {m: Rs for m, Rs in changed().items() if m in ("SAINT", "I3Net")}
    cx = Ctx()
    RC, D = cx.RC, cx.D
    root = os.path.join(OUT, "gap")
    os.makedirs(root, exist_ok=True)
    rej = [c for c in RC.conditions() if c[2] > 0]
    worst, t0, n = 0.0, time.time(), 0
    items = cx.ds.items[:1] if mode == "gate" else cx.ds.items
    for i, (fpath, S) in enumerate(items):
        todo = {m: Rs for m, Rs in ch.items()
                if mode == "gate" or not os.path.exists(os.path.join(root, f"{S}__{m}.csv.gz"))}
        if not todo:
            continue
        ts = time.time()
        gt, _ = cx.ds.load(i)
        st = pd.read_csv(os.path.join(P6.RD, "cells", f"{S}.csv"))
        st = {(k, c, m): v for k, c, m, v in zip(st.kind, st.cond, st.method, st.psnr)}
        out = {m: [] for m in todo}
        for m, Rs in todo.items():
            jobs = [("grid", f"R{R}_U0", R, m, cx.base(R)) for R in Rs]
            if m == "SAINT":
                for (R, pat, p) in rej:
                    if R in Rs:
                        keep, _ = RC.reject_mask(cx.base(R), S, R, pat, p)
                        for nm in ("SAINT_impute", "SAINT_subset"):
                            jobs.append(("reject", RC.cond_key(R, pat, p), R, nm, keep))
            for kind, cond, R, nm, keep in jobs:
                x = recon(cx, f"{m}_impute" if kind == "grid" else nm, gt, keep, R)
                sr, psnr = P6.slice_rows(np.asarray(x, np.float32), gt, keep, D)
                for r in sr:
                    r.update(subject=S, kind=kind, cond=cond, R=R, method=nm)
                out[m].extend(sr)
                ref = st.get((kind, cond, nm))
                if mode == "gate":
                    d = abs(psnr - ref)
                    worst = max(worst, d)
                    print(f"[P20 gate] gap {kind} {cond} {nm}: diff {d:.2e}", flush=True)
                    if d > TOL_PSNR:
                        raise SystemExit(f"[P20 gate] FAILED gap {cond} {nm}")
        if mode == "gate":
            json.dump(dict(stage="gap", subject=S, max_diff=worst, changed=changed()),
                      open(os.path.join(OUT, "gate_gap.json"), "w"), indent=1)
            return
        for m, rows in out.items():
            o = os.path.join(root, f"{S}__{m}.csv.gz")
            pd.DataFrame(rows).to_csv(o + ".tmp", index=False, compression="gzip")
            os.replace(o + ".tmp", o)
        n += 1
        print(f"[P20] gap {i + 1}/{len(cx.ds.items)} {S} {time.time() - ts:.0f}s "
              f"overrides {sorted(hits)}", flush=True)
    open(os.path.join(root, "DONE"), "w").write(json.dumps(changed()) + "\n")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--stage")
    a.add_argument("--mode", choices=["gate", "new"])
    a = a.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "gap":
        return run_gap(a.mode)
    if a.stage:
        return run_stage(a.stage, a.mode)
    ch = changed()
    print(f"[P20] changed picks: {ch}", flush=True)
    for s in STAGES:
        done = os.path.join(OUT, s, "DONE")
        if os.path.exists(done) and json.loads(open(done).read()) == {k: list(v) for k, v in ch.items()}:
            continue
        if os.path.exists(done):                      # new changes (e.g. ArSSR) -> extend
            os.remove(done)
        for mode in ("gate", "new"):
            if mode == "gate" and os.path.exists(os.path.join(OUT, f"gate_{s}.json")) and \
                    json.load(open(os.path.join(OUT, f"gate_{s}.json")))["changed"] == \
                    {k: list(v) for k, v in ch.items()}:
                continue
            r = subprocess.run([PY, os.path.abspath(__file__), "--stage", s, "--mode", mode])
            if r.returncode:
                raise SystemExit(f"[P20] {s} {mode} failed ({r.returncode})")
    open(os.path.join(OUT, "STATUS.txt"), "w").write(json.dumps(ch) + "\n")


if __name__ == "__main__":
    main()
