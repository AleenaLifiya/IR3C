"""
Stage 4 — tissue-volume bias calibration, fitted on VALIDATION, evaluated on TEST.

Every method is calibrated with the identical procedure (calibrating IR3C alone would be
unfair). Per method and tissue, on the 30 IXI validation subjects x all 14 conditions:

    C0  none
    C1  constant offset:            dV_hat = a
    C2  offset linear in the fraction of slices missing, f = 1 - n_keep / D
        (known for every scan at acquisition time):  dV_hat = a + b * f
    C3  per base R, offset linear in the REJECTED fraction q = 1 - n_keep / K_base
        (base R and the number of rejected slices are both known at scan time):
        dV_hat = a_R + b_R * q
    SEL the variant chosen PER METHOD AND TISSUE by leave-one-subject-out cross-validation
        on the validation subjects only (lowest CV mean |error|). The test set never
        influences which variant is used.

Corrected test volume = raw volume - dV_hat. The 100 test subjects are never used to fit.
Writes calib_val_volumes.csv, calib_coefficients.csv, calib_test_summary.csv,
calib_paired.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import sr_common as C
V = C.V
import nibabel as nib                                        # noqa: E402
import pandas as pd                                          # noqa: E402
from scipy import stats                                      # noqa: E402
from ir3c_ixi import protocol_ixi as PI                      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--skip-val", action="store_true", help="reuse calib_val_volumes.csv")
args = ap.parse_args()

OUT = C.OUT
D = PI.DEPTH
vman = json.load(open(os.path.join(V.OUT, "seg", "manifest.json")))
vox_ml = float(np.prod(vman["zooms"])) / 1000
TIS = ["CSF", "GM", "WM"]
VALCSV = os.path.join(OUT, "calib_val_volumes.csv")

# ------------------------------------------------------------- 1. validation volumes
if not args.skip_val:
    from sr_models import recon                              # loads the frozen models
    files = PI.load_splits(V.SRC_RUN)["val"]
    test_subj = set(json.load(open(os.path.join(OUT, "manifest.json")))["subjects"])
    masks = PI.load_frozen_masks(V.SRC_RUN, "val")
    priors = np.load(os.path.join(V.OUT, "seg", "priors.npy")).astype(np.float32)
    to_raw = lambda v: np.moveaxis(v, 2, PI.THROUGH_PLANE_AXIS)
    rows, t0 = [], time.time()
    for i, f in enumerate(files):
        s = PI.subject_of(f)
        assert s not in test_subj, f"{s} is a TEST subject"
        gt = PI.prepare_one(f, D)["vol01"]
        brain = nib.load(V.label_path(s)).get_fdata() > 0
        ref, _ = V.segment(to_raw(gt), brain, priors)
        ref_v = ref.sum((1, 2, 3)) * vox_ml
        for (R, pat, p) in C.conditions():
            base = masks[f"R{R}_U0"]
            keep, drop = C.reject_mask(base, s, R, pat, p)
            for m in C.METHODS:
                x, _ = recon(m, gt, base, keep, R)
                sg, _ = V.segment(to_raw(x), brain, priors)
                v = sg.sum((1, 2, 3)) * vox_ml
                for k, t in enumerate(TIS):
                    rows.append(dict(subject=s, cond=C.cond_key(R, pat, p), base_R=R,
                                     pattern=pat, p=p, method=m, tissue=t,
                                     frac_missing=1 - len(keep) / D,
                                     dvol_ml=float(v[k] - ref_v[k])))
        print(f"[calib] val {i + 1}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(VALCSV, index=False)
val = pd.read_csv(VALCSV)

# ------------------------------------------------------------- 2. fit on validation
KBASE = {R: len(PI.load_frozen_masks(V.SRC_RUN, "val")[f"R{R}_U0"]) for R in C.BASES}


def add_q(df):
    df["q_rej"] = 1 - (1 - df.frac_missing) * D / df.base_R.map(KBASE)
    return df


def fit(g):
    """Coefficients of C1, C2, C3 from a validation frame g (one method x tissue)."""
    out = dict(C1_a=g.dvol_ml.mean())
    out["C2_b"], out["C2_a"] = np.polyfit(g.frac_missing, g.dvol_ml, 1)
    for R in C.BASES:
        h = g[g.base_R == R]
        out[f"C3_b_R{R}"], out[f"C3_a_R{R}"] = np.polyfit(h.q_rej, h.dvol_ml, 1)
    return out


def predict(c, df, variant):
    if variant == "C0":
        return np.zeros(len(df))
    if variant == "C1":
        return np.full(len(df), c["C1_a"])
    if variant == "C2":
        return c["C2_a"] + c["C2_b"] * df.frac_missing.values
    a = df.base_R.map(lambda R: c[f"C3_a_R{R}"]).values
    b = df.base_R.map(lambda R: c[f"C3_b_R{R}"]).values
    return a + b * df.q_rej.values


VARIANTS = ["C0", "C1", "C2", "C3"]
val = add_q(val)
coef, cvrows = [], []
for (m, t), g in val.groupby(["method", "tissue"]):
    c = fit(g)
    cv = {v: [] for v in VARIANTS}
    for s_ in g.subject.unique():                  # leave-one-subject-out on validation
        tr, te = g[g.subject != s_], g[g.subject == s_]
        ct = fit(tr)
        for v in VARIANTS:
            cv[v].append(np.abs(te.dvol_ml.values - predict(ct, te, v)).mean())
    cvm = {v: float(np.mean(cv[v])) for v in VARIANTS}
    sel = min(cvm, key=cvm.get)
    coef.append(dict(method=m, tissue=t, selected=sel, n_val=len(g),
                     **{f"cv_mae_{v}": cvm[v] for v in VARIANTS}, **c))
coef = pd.DataFrame(coef)
coef.to_csv(os.path.join(OUT, "calib_coefficients.csv"), index=False)
print("[calib] validation LOSO-CV mean |error| (mL) and selected variant:")
print(coef[["method", "tissue"] + [f"cv_mae_{v}" for v in VARIANTS] + ["selected"]]
      .round(2).to_string(index=False))

# ------------------------------------------------------------- 3. apply to test
test = pd.read_csv(os.path.join(OUT, "volumes_per_subject.csv"))
met = pd.read_csv(os.path.join(OUT, "metrics.csv"))[["cond", "subject", "method", "n_keep",
                                                     "base_R", "pattern", "p"]]
test = test.merge(met, on=["cond", "subject", "method"])
test["frac_missing"] = 1 - test.n_keep / D
test = add_q(test)
parts = []
for (m, t), g in test.groupby(["method", "tissue"]):
    c = coef[(coef.method == m) & (coef.tissue == t)].iloc[0]
    g = g.copy()
    for v in VARIANTS:
        g[f"err_{v}"] = g.dvol_ml.values - predict(c, g, v)
    g["err_SEL"] = g[f"err_{c['selected']}"]
    g["selected"] = c["selected"]
    parts.append(g)
test = pd.concat(parts)
test.to_csv(os.path.join(OUT, "calib_test_per_subject.csv"), index=False)

summ = []
for (t, ck, m), g in test.groupby(["tissue", "cond", "method"]):
    r = dict(tissue=t, cond=ck, base_R=g.base_R.iloc[0], pattern=g.pattern.iloc[0],
             p=g.p.iloc[0], method=m)
    for c in VARIANTS + ["SEL"]:
        e = g[f"err_{c}"]
        r.update({f"bias_{c}": e.mean(), f"sd_{c}": e.std(ddof=1),
                  f"mae_{c}": e.abs().mean()})
    summ.append(r)
summ = pd.DataFrame(summ)
summ.to_csv(os.path.join(OUT, "calib_test_summary.csv"), index=False)

# paired |error|: IR3C vs every competitor, per tissue x condition x calibration
pair = []
for (t, ck), g in test.groupby(["tissue", "cond"]):
    for c in VARIANTS + ["SEL"]:
        w = g.pivot(index="subject", columns="method", values=f"err_{c}").abs()
        for m in C.METHODS:
            if m == "IR3C":
                continue
            d = (w[m] - w["IR3C"]).values          # > 0 means IR3C is more accurate
            pair.append(dict(tissue=t, cond=ck, calib=c, competitor=m,
                             mae_gain_ml=d.mean(), ci95=1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                             wilcoxon_p=float(stats.wilcoxon(d).pvalue) if np.any(d) else 1.0,
                             ir3c_better_frac=float((d > 0).mean())))
pd.DataFrame(pair).to_csv(os.path.join(OUT, "calib_paired.csv"), index=False)

gm = summ[summ.tissue == "GM"]
for c in ("C0", "SEL"):
    print(f"\n[calib] GM mean |volume error| (mL) on TEST, calibration {c}")
    print(gm.pivot(index="cond", columns="method", values=f"mae_{c}")[C.METHODS]
          .round(2).to_string())

