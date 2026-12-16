"""
ir3cx/stats.py -- the statistical unit is the SUBJECT (scan); ROIs, slices, masks and channels of one
subject are never treated as independent.

paired_subject_ci(a, b): a, b are per-subject values (already averaged over that subject's cells);
    returns mean difference a-b, 95 % percentile bootstrap CI over subjects (10,000 resamples, seed 0),
    fraction of subjects with a > b, and n.
seed_summary(per_seed): mean, sd and range ACROSS training seeds of a per-seed statistic -- reported
    separately from the across-subject CI, never pooled into it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_BOOT = 10000


def boot_ci(x, n_boot=N_BOOT, seed=0, stat=np.mean):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if x.size == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, x.size, size=(n_boot, x.size))
    bs = stat(x[idx], axis=1) if stat in (np.mean, np.median) else np.array([stat(x[i]) for i in idx])
    return float(stat(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_subject_ci(df, value, by, a, b, subject="subject"):
    """df has one row per (subject, `by` level); returns stats of value[a] - value[b] over subjects."""
    w = df.pivot_table(index=subject, columns=by, values=value, aggfunc="mean")
    w = w[[a, b]].dropna()
    d = (w[a] - w[b]).values
    m, lo, hi = boot_ci(d)
    return dict(contrast=f"{a} - {b}", value=value, n_subjects=int(len(d)), mean_diff=m, ci_lo=lo, ci_hi=hi,
                frac_subjects_a_gt_b=float((d > 0).mean()) if len(d) else np.nan)


def seed_summary(vals):
    v = np.asarray(list(vals), float)
    return dict(n_seeds=int(v.size), seed_mean=float(v.mean()), seed_sd=float(v.std(ddof=1)) if v.size > 1 else np.nan,
                seed_min=float(v.min()), seed_max=float(v.max()))


def subject_means(cells, value, keys=("tag", "subject")):
    return cells.groupby(list(keys))[value].mean().reset_index()
