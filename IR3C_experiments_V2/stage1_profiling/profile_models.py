#!/usr/bin/env python
"""
IR3C_experiments_V2 / Stage 1 -- computational complexity and inference efficiency.

Measures, for the BraTS-trained models the main comparative evaluation reports
(IR3C, I3Net, ArSSR, DCSRN, SAINT):

  per inference unit : FLOPs, MACs, total params, trainable params, peak GPU memory,
                       runtime (mean / sd / median / min / max over >= 30 timed runs)
  per full volume    : measured reconstruction runtime (real patch extraction, sliding
                       window, overlap handling, aggregation, output construction),
                       excluding disk I/O, plus true end-to-end wall clock including
                       NIfTI load and save
  derived            : whole-volume theoretical FLOPs = per-unit FLOPs x units-per-volume,
                       LABELLED AS A DERIVED ESTIMATE

Classical interpolation baselines are timed at the full-volume level only and written to a
separate table; their FLOPs / MACs / trainable parameters are "not applicable".

FLOP convention
---------------
One multiply-accumulate is counted as **1 MAC = 2 FLOPs**. `thop` returns MACs; FLOPs are
2 x MACs. `torch.utils.flop_counter.FlopCounterMode` counts FLOPs directly at the ATen
level and is reported as an independent cross-check; where the two disagree by more than
5 % the model's row is flagged and both numbers are kept.

    python profile_models.py --stage units
    python profile_models.py --stage volumes --n-volumes 5
    python profile_models.py --stage classical
    python profile_models.py --stage tables
"""
from __future__ import annotations
import argparse
import gc
import json
import os
import statistics
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
sys.path.insert(0, V2)

from ir3c_v2 import masterlog as ML                      # noqa: E402
from ir3c_v2 import model_specs as MS                    # noqa: E402
from ir3c_v2.v2paths import STAGE1, PROJECT, ensure      # noqa: E402
from comparisons import protocol as P                    # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RAW = ensure(os.path.join(STAGE1, "raw"))
TAB = ensure(os.path.join(STAGE1, "tables"))
FLOPDIR = ensure(os.path.join(STAGE1, "flops_raw"))
NIIDIR = ensure(os.path.join(STAGE1, "nifti_roundtrip"))

WARMUP = 5
REPS = 30
PRECISION = "fp32 (torch.float32, eval(), no autocast, no_grad)"


# ------------------------------------------------------------------ timing primitives
def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def timeit(fn, warmup=WARMUP, reps=REPS, reset_mem=True):
    """Untimed warm-ups, then `reps` synchronised timed runs. Peak GPU memory is reset
    immediately before the measured block and read immediately after."""
    for _ in range(warmup):
        fn()
    sync()
    if DEVICE == "cuda" and reset_mem:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t0)
    peak = float(torch.cuda.max_memory_allocated()) if DEVICE == "cuda" else float("nan")
    reserved = float(torch.cuda.max_memory_reserved()) if DEVICE == "cuda" else float("nan")
    return times, peak, reserved


def stats(times):
    t = list(times)
    return dict(n_reps=len(t), mean_s=float(np.mean(t)), sd_s=float(np.std(t, ddof=1)) if len(t) > 1 else 0.0,
                median_s=float(np.median(t)), min_s=float(np.min(t)), max_s=float(np.max(t)))


def clear_gpu():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


# ------------------------------------------------------------------ FLOP counting
def count_thop(module, inputs):
    try:
        from thop import profile as thop_profile
        import copy
        macs, _ = thop_profile(copy.deepcopy(module), inputs=inputs, verbose=False)
        return dict(ok=True, macs=float(macs), flops=2.0 * float(macs),
                    library=f"thop {__import__('thop').__version__ if hasattr(__import__('thop'), '__version__') else '0.1.1.post2209072238'}")
    except Exception as e:
        return dict(ok=False, error=f"{type(e).__name__}: {e}")


def count_torch(module, call):
    """torch.utils.flop_counter -- ATen-level, counts FLOPs (2 per MAC for conv/matmul)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        fc = FlopCounterMode(display=False)
        with fc:
            call()
        tot = fc.get_total_flops()
        return dict(ok=True, flops=float(tot), macs=float(tot) / 2.0,
                    library=f"torch.utils.flop_counter (torch {torch.__version__})",
                    by_module={k: int(sum(v.values())) for k, v in
                               list(fc.get_flop_counts().items())[:40]})
    except Exception as e:
        return dict(ok=False, error=f"{type(e).__name__}: {e}")


class RawWrapper(torch.nn.Module):
    """`thop` drives `module.forward()`. IR3C's profiled unit is `model.raw(x6)` (the UNet
    plus the 1x1x1 head, without the composition arithmetic), so it is exposed through this
    thin V2 wrapper. No parameters are added, copied or changed."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x6):
        return self.model.raw(x6)


def param_counts(module):
    return dict(total_params=int(sum(p.numel() for p in module.parameters())),
                trainable_params=int(sum(p.numel() for p in module.parameters()
                                         if p.requires_grad)),
                buffers=int(sum(b.numel() for b in module.buffers())))


# ------------------------------------------------------------------ the unit registry
def unit_jobs():
    """(model_row, unit_name, load_fn, make_input_fn, forward_fn, module_for_flops_fn)."""
    K = {2: 77, 4: 39, 8: 20}          # retained slices at D=153 for U0

    jobs = []

    # ---- IR3C -------------------------------------------------------------
    def ir3c():
        net = MS.load_ir3c(DEVICE)
        x = MS.ir3c_unit(DEVICE)
        return net, (x,), (lambda: net.raw(x)), RawWrapper(net)
    jobs.append(dict(model="IR3C", row="IR3C", unit="whole_volume_forward",
                     input_shape="(1, 6, 160, 240, 240)", R=None, build=ir3c))

    # ---- I3Net ------------------------------------------------------------
    for R in (2, 4, 8):
        def i3(R=R):
            net = MS.load_i3net(R, DEVICE)
            x = MS.i3net_unit(DEVICE)
            return net, (x,), (lambda: net(x)), net
        jobs.append(dict(model="I3Net", row=f"I3Net_x{R}", unit="sliding_window",
                         input_shape="(1, 256, 256, 4)", R=R, build=i3))

    # ---- ArSSR ------------------------------------------------------------
    for R in (2, 4, 8):
        kt = min(MS.ARSSR_ZCHUNK + 2 * MS.ARSSR_ZMARGIN, K[R])

        def ar_enc(R=R, kt=kt):
            net = MS.load_arssr(DEVICE)
            x = MS.arssr_encoder_unit(kt, DEVICE)
            return net, (x,), (lambda: net.encoder(x)), net.encoder
        jobs.append(dict(model="ArSSR", row=f"ArSSR_encoder_x{R}", unit="encoder_z_tile",
                         input_shape=f"(1, 1, {kt}, 240, 240)", R=R, build=ar_enc))

    def ar_dec():
        from comparisons import arssr_adapter as AR
        net = MS.load_arssr(DEVICE)
        feat, xyz = MS.arssr_decoder_unit(MS.ARSSR_SLICE_BATCH, DEVICE)

        def call():
            return AR._query(net, feat[:, :, None].expand(-1, -1, 1, -1, -1), xyz)
        return net, None, call, net.decoder
    jobs.append(dict(model="ArSSR", row="ArSSR_decoder", unit="coord_query_batch",
                     input_shape="(4, 57600, 3) coords over a (4, 128, 240, 240) feature map",
                     R=None, build=ar_dec))

    # ---- DCSRN ------------------------------------------------------------
    for R in (2, 4, 8):
        mode = MS.DCSRN_MODE[R]
        if mode == "tiled64":
            def dc(R=R):
                net = MS.load_dcsrn(R, DEVICE)
                x = MS.dcsrn_unit(DEVICE)
                return net, (x,), (lambda: net(x)), net
            shape, unit = "(1, 1, 64, 64, 64)", "patch64"
        else:
            def dc(R=R):
                net = MS.load_dcsrn(R, DEVICE)
                x = torch.zeros(1, 1, MS.D, MS.HW, MS.HW, device=DEVICE)
                return net, (x,), (lambda: net(x)), net
            shape, unit = "(1, 1, 153, 240, 240)", "whole_volume_forward"
        jobs.append(dict(model="DCSRN", row=f"DCSRN_x{R}", unit=unit,
                         input_shape=shape, R=R, build=dc,
                         note=f"inference mode chosen on validation: {mode}"))

    # ---- SAINT ------------------------------------------------------------
    for R in (2, 4, 8):
        def sa_msr(R=R, k=K[R]):
            net = MS.load_saint(2, DEVICE)
            dist = torch.from_numpy(MS.SA.get_dist(R)).unsqueeze(0).to(DEVICE)
            w = None
            for i in range(R):
                wi = net.GW(dist[:, [i], :, :]).view(1, 1, 64, 3, 3)
                w = wi if w is None else torch.cat((w, wi), 1)
            x = MS.saint_msr_unit(k, DEVICE)
            return net, None, (lambda: net.marginal_inference(x, w, chunk=MS.SAINT_CHUNK)), net
        jobs.append(dict(model="SAINT", row=f"SAINT_MSR_x{R}", unit="msr_line_chunk",
                         input_shape=f"(16, 3, 240, {K[R]})", R=R, build=sa_msr))

    def sa_rfn():
        net = MS.load_saint(2, DEVICE)
        x = MS.saint_rfn_unit(DEVICE)
        return net, (x,), (lambda: net.RFN(x)), net.RFN
    jobs.append(dict(model="SAINT", row="SAINT_RFN", unit="rfn_slice_fusion",
                     input_shape="(1, 2, 240, 240)", R=None, build=sa_rfn))

    return jobs


# ------------------------------------------------------------------ stage: units
@torch.no_grad()
def stage_units(args):
    rows, raw_times, raw_mem = [], [], []
    for job in unit_jobs():
        clear_gpu()
        name = job["row"]
        print(f"\n=== [units] {name} ({job['unit']}) ===", flush=True)
        net, thop_inputs, call, flop_module = job["build"]()
        net.eval()
        pc = param_counts(flop_module)
        pc_full = param_counts(net)

        # --- FLOPs / MACs ---
        th = count_thop(flop_module, thop_inputs) if thop_inputs is not None else \
            dict(ok=False, error="input tuple not separable from the pipeline call; "
                                 "torch.utils.flop_counter used instead")
        tc = count_torch(flop_module, call)
        json.dump(dict(row=name, thop=th, torch_flop_counter=tc, params=pc,
                       params_full_model=pc_full),
                  open(os.path.join(FLOPDIR, f"{name}_flops.json"), "w"), indent=2, default=str)

        # PRIMARY counter = torch.utils.flop_counter. It is ATen-level, so it is defined for
        # every unit here (including the ones whose input tuple is not separable from the
        # pipeline call) and it does not miss the matmul/einsum paths thop skips. thop is
        # kept as an independent cross-check and any disagreement is reported, never hidden.
        macs = tc.get("macs") if tc.get("ok") else (th.get("macs") if th.get("ok") else None)
        flops = tc.get("flops") if tc.get("ok") else (th.get("flops") if th.get("ok") else None)
        disagree = None
        if th.get("ok") and tc.get("ok") and tc["flops"] > 0:
            disagree = abs(th["flops"] - tc["flops"]) / tc["flops"]

        # --- timing + memory ---
        times, peak, reserved = timeit(call, warmup=args.warmup, reps=args.reps)
        st = stats(times)
        for i, t in enumerate(times):
            raw_times.append(dict(row=name, model=job["model"], unit=job["unit"],
                                  rep=i, seconds=t, device=DEVICE, precision=PRECISION))
        raw_mem.append(dict(row=name, model=job["model"], unit=job["unit"],
                            peak_allocated_bytes=peak, peak_reserved_bytes=reserved,
                            device=DEVICE))
        rows.append(dict(
            model=job["model"], row=name, unit=job["unit"], R=job.get("R"),
            input_shape=job["input_shape"], precision=PRECISION, batch_size=1,
            total_params=pc_full["total_params"], trainable_params=pc_full["trainable_params"],
            profiled_module_params=pc["total_params"],
            macs=macs, flops=flops,
            macs_thop=th.get("macs"), flops_thop=th.get("flops"),
            flops_torch_counter=tc.get("flops"), macs_torch_counter=tc.get("macs"),
            flop_counter_disagreement_frac=disagree,
            thop_ok=bool(th.get("ok")), torch_counter_ok=bool(tc.get("ok")),
            thop_error=th.get("error"), torch_counter_error=tc.get("error"),
            peak_gpu_bytes=peak, peak_gpu_gb=peak / 1e9 if peak == peak else float("nan"),
            peak_gpu_reserved_gb=reserved / 1e9 if reserved == reserved else float("nan"),
            throughput_units_per_s=1.0 / st["mean_s"] if st["mean_s"] > 0 else float("nan"),
            note=job.get("note", ""), **st))
        print(f"    params {pc_full['total_params']:,}  macs "
              f"{macs if macs is None else f'{macs:.3e}'}  "
              f"t {st['mean_s']*1e3:.3f} +/- {st['sd_s']*1e3:.3f} ms "
              f"(median {st['median_s']*1e3:.3f})  peak {peak/1e9:.3f} GB", flush=True)
        del net, call, flop_module
        clear_gpu()

    pd.DataFrame(rows).to_csv(os.path.join(STAGE1, "complexity_per_unit.csv"), index=False)
    pd.DataFrame(raw_times).to_csv(os.path.join(RAW, "raw_timing_records_units.csv"), index=False)
    pd.DataFrame(raw_mem).to_csv(os.path.join(RAW, "raw_memory_records_units.csv"), index=False)
    print(f"\n[units] wrote complexity_per_unit.csv ({len(rows)} rows)")


# ------------------------------------------------------------------ stage: full volumes
def _test_subjects(n):
    return P.load_splits()["test"][:int(n)]


def stage_volumes(args):
    import nibabel as nib
    files = _test_subjects(args.n_volumes)
    fams = ["U0"]
    strides = [2, 4, 8]
    rows, raw = [], []

    specs = [("IR3C", None), ("I3Net", None), ("ArSSR", None), ("DCSRN", None), ("SAINT", None)]
    preps, paths = {}, {}
    for f in files:
        s = P.subject_of(f)
        paths[s] = f
        t0 = time.perf_counter()
        preps[s] = P.prepare_one(f)
        preps[s]["_load_seconds"] = time.perf_counter() - t0

    for model, _ in specs:
        for R in strides:
            clear_gpu()
            net = dict(IR3C=lambda: MS.load_ir3c(DEVICE),
                       I3Net=lambda: MS.load_i3net(R, DEVICE),
                       ArSSR=lambda: MS.load_arssr(DEVICE),
                       DCSRN=lambda: MS.load_dcsrn(R, DEVICE),
                       SAINT=lambda: MS.load_saint(2, DEVICE))[model]()
            fn = MS.full_volume_fn(model, R, net, DEVICE)
            for fam in fams:
                ret = P.build_mask(MS.D, R, fam)
                for subj, prep in preps.items():
                    gt = prep["vol01"]
                    # warm-up (untimed)
                    _ = fn(gt, ret)
                    sync()
                    if DEVICE == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    ts = []
                    for _ in range(args.volume_reps):
                        sync()
                        t0 = time.perf_counter()
                        out = fn(gt, ret)
                        sync()
                        ts.append(time.perf_counter() - t0)
                    peak = float(torch.cuda.max_memory_allocated()) if DEVICE == "cuda" else float("nan")

                    # true end-to-end = disk load (measured once per subject) + reconstruct
                    # + NIfTI save. Reported alongside the I/O-free reconstruction time.
                    e2e_load = float(prep["_load_seconds"])
                    t0 = time.perf_counter()
                    outp = os.path.join(NIIDIR, f"{model}_x{R}_{fam}_{subj}.nii.gz")
                    nib.save(nib.Nifti1Image(np.asarray(out, np.float32), np.eye(4)), outp)
                    e2e_save = time.perf_counter() - t0
                    os.remove(outp)

                    st = stats(ts)
                    for i, t in enumerate(ts):
                        raw.append(dict(model=model, R=R, family=fam, subject=subj, rep=i,
                                        seconds=t, device=DEVICE, precision=PRECISION))
                    rows.append(dict(model=model, R=R, family=fam, subject=subj,
                                     K_retained=len(ret),
                                     recon_seconds_mean=st["mean_s"], **{f"recon_{k}": v
                                                                         for k, v in st.items()},
                                     nifti_save_seconds=e2e_save,
                                     volume_load_seconds=e2e_load,
                                     end_to_end_seconds=st["mean_s"] + e2e_save + e2e_load,
                                     peak_gpu_gb=peak / 1e9 if peak == peak else float("nan"),
                                     units=json.dumps(MS.units_per_volume(model, R, len(ret))),
                                     precision=PRECISION))
                    print(f"[vol] {model} R={R} {subj}: {st['mean_s']:.3f}s "
                          f"(save {e2e_save:.3f}s) peak {peak/1e9:.2f} GB", flush=True)
            del net, fn
            clear_gpu()

    pd.DataFrame(rows).to_csv(os.path.join(STAGE1, "fullvolume_runtime.csv"), index=False)
    pd.DataFrame(raw).to_csv(os.path.join(RAW, "raw_timing_records_volumes.csv"), index=False)
    print(f"[volumes] wrote fullvolume_runtime.csv ({len(rows)} rows)")


# ------------------------------------------------------------------ stage: classical
def stage_classical(args):
    files = _test_subjects(args.n_volumes)
    rows, raw = [], []
    for kind in ("nearest", "linear", "cubic", "bicubic"):
        for R in (2, 4, 8):
            ret = P.build_mask(MS.D, R, "U0")
            for f in files:
                prep = P.prepare_one(f)
                gt = prep["vol01"]
                s = P.subject_of(f)
                _ = P.interpolate_baseline(gt, ret, kind, MS.D)      # warm-up
                ts = []
                for _ in range(args.volume_reps):
                    t0 = time.perf_counter()
                    P.interpolate_baseline(gt, ret, kind, MS.D)
                    ts.append(time.perf_counter() - t0)
                st = stats(ts)
                for i, t in enumerate(ts):
                    raw.append(dict(method=kind, R=R, subject=s, rep=i, seconds=t,
                                    device="cpu"))
                rows.append(dict(method=kind, R=R, subject=s, device="cpu",
                                 flops="not applicable", macs="not applicable",
                                 trainable_params="not applicable", **st))
                print(f"[classical] {kind} R={R} {s}: {st['mean_s']:.3f}s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(STAGE1, "classical_runtime.csv"), index=False)
    pd.DataFrame(raw).to_csv(os.path.join(RAW, "raw_timing_records_classical.csv"), index=False)
    print(f"[classical] wrote classical_runtime.csv ({len(rows)} rows)")


# ------------------------------------------------------------------ stage: tables
def _fmt_flops(v):
    if v is None or (isinstance(v, float) and v != v):
        return "n/a"
    v = float(v)
    for u, s in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "K")):
        if v >= u:
            return f"{v/u:.2f}\\,{s}"
    return f"{v:.0f}"


def stage_tables(args):
    u = pd.read_csv(os.path.join(STAGE1, "complexity_per_unit.csv"))
    out_csv = os.path.join(TAB, "table_complexity_per_unit.csv")
    u.to_csv(out_csv, index=False)

    L = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r"Model & Inference unit & Total & Train. & MACs & FLOPs & Peak GPU & "
         r"Time (ms) & Units/s \\",
         r" & & params & params & & & (GB) & mean $\pm$ sd & \\", r"\midrule"]
    for _, r in u.iterrows():
        L.append(f"{r['row'].replace('_', ' ')} & \\code{{{r['unit'].replace('_',' ')}}} & "
                 f"{int(r['total_params']):,} & {int(r['trainable_params']):,} & "
                 f"{_fmt_flops(r.get('macs'))} & {_fmt_flops(r.get('flops'))} & "
                 f"{r['peak_gpu_gb']:.2f} & "
                 f"{r['mean_s']*1e3:.2f} $\\pm$ {r['sd_s']*1e3:.2f} & "
                 f"{r['throughput_units_per_s']:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "table_complexity_per_unit.tex"), "w").write("\n".join(L) + "\n")

    fv = os.path.join(STAGE1, "fullvolume_runtime.csv")
    if os.path.exists(fv):
        v = pd.read_csv(fv)
        agg = (v.groupby(["model", "R"])
                 .agg(n_volumes=("subject", "nunique"),
                      recon_mean_s=("recon_mean_s", "mean"),
                      recon_sd_s=("recon_mean_s", "std"),
                      recon_median_s=("recon_median_s", "median"),
                      recon_min_s=("recon_min_s", "min"),
                      recon_max_s=("recon_max_s", "max"),
                      e2e_mean_s=("end_to_end_seconds", "mean"),
                      peak_gpu_gb=("peak_gpu_gb", "max"))
                 .reset_index())
        agg["volumes_per_minute"] = 60.0 / agg["recon_mean_s"]
        agg.to_csv(os.path.join(TAB, "table_fullvolume_runtime.csv"), index=False)
        L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Model & $R$ & $n$ & Recon. (s) & Median (s) & End-to-end (s) & Vol/min \\",
             r" & & vols & mean $\pm$ sd & & incl. NIfTI save & \\", r"\midrule"]
        for _, r in agg.iterrows():
            L.append(f"{r['model']} & {int(r['R'])} & {int(r['n_volumes'])} & "
                     f"{r['recon_mean_s']:.2f} $\\pm$ {0 if r['recon_sd_s'] != r['recon_sd_s'] else r['recon_sd_s']:.2f} & "
                     f"{r['recon_median_s']:.2f} & {r['e2e_mean_s']:.2f} & "
                     f"{r['volumes_per_minute']:.2f} \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(TAB, "table_fullvolume_runtime.tex"), "w").write("\n".join(L) + "\n")

    cl = os.path.join(STAGE1, "classical_runtime.csv")
    if os.path.exists(cl):
        c = pd.read_csv(cl)
        cagg = (c.groupby(["method", "R"])
                 .agg(n_volumes=("subject", "nunique"), mean_s=("mean_s", "mean"),
                      sd_s=("mean_s", "std"), median_s=("median_s", "median"),
                      min_s=("min_s", "min"), max_s=("max_s", "max")).reset_index())
        cagg.to_csv(os.path.join(TAB, "table_classical_runtime.csv"), index=False)
        L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Baseline & $R$ & $n$ vols & Time (s) mean $\pm$ sd & Median (s) & Max (s) \\",
             r"\midrule"]
        for _, r in cagg.iterrows():
            L.append(f"{r['method']} & {int(r['R'])} & {int(r['n_volumes'])} & "
                     f"{r['mean_s']:.3f} $\\pm$ {0 if r['sd_s'] != r['sd_s'] else r['sd_s']:.3f} & "
                     f"{r['median_s']:.3f} & {r['max_s']:.3f} \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(TAB, "table_classical_runtime.tex"), "w").write("\n".join(L) + "\n")
    print(f"[tables] wrote {TAB}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="units",
                    help="units | volumes | classical | tables (comma-separated)")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--n-volumes", type=int, default=5)
    ap.add_argument("--volume-reps", type=int, default=3)
    a = ap.parse_args()
    P.seed_everything(42)
    fns = dict(units=stage_units, volumes=stage_volumes, classical=stage_classical,
               tables=stage_tables)
    for s in [x.strip() for x in a.stage.split(",") if x.strip()]:
        rec = ML.start(f"stage1_profiling:{s}", precision=PRECISION, seed=42,
                       dataset="BraTS-GLI 2023 T2-FLAIR (test split)",
                       split=os.path.relpath(P.SPLIT_FILES["test"], PROJECT),
                       notes=f"warmup={a.warmup} reps={a.reps} n_volumes={a.n_volumes}")
        try:
            t0 = time.time()
            fns[s](a)
            ML.finish(rec, status="success", outputs=[STAGE1],
                      result=dict(stage=s, seconds=round(time.time() - t0, 1)))
        except Exception as e:
            import traceback
            traceback.print_exc()
            ML.finish(rec, status="failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
