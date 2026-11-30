"""Small, dependency-light statistics helpers (numpy/scipy only)."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def t_ci(x, alpha: float = 0.05) -> dict:
    """Mean, sd, t-interval and one-sample t-test p-value for per-seed values. df = n-1 (be honest: n is small)."""
    x = np.asarray([v for v in x if not np.isnan(v)], float)
    n = len(x)
    if n == 0:
        return dict(n=0, mean=np.nan, sd=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    m = x.mean()
    if n < 2:
        return dict(n=n, mean=m, sd=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    sd = x.std(ddof=1)
    se = sd / np.sqrt(n)
    tcrit = sps.t.ppf(1 - alpha / 2, n - 1)
    p = float(sps.ttest_1samp(x, 0.0).pvalue) if sd > 0 else (0.0 if m != 0 else 1.0)
    return dict(n=n, mean=m, sd=sd, lo=m - tcrit * se, hi=m + tcrit * se, p=p)


def bh_fdr(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.minimum(ranked, 1.0)
    out[ok] = res
    return out


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return out
    order = np.argsort(pv)
    adj = np.maximum.accumulate((n - np.arange(n)) * pv[order])
    res = np.empty(n)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def percentile_ci(draws, alpha: float = 0.05) -> tuple[float, float]:
    d = np.asarray(draws, float)
    d = d[~np.isnan(d)]
    return float(np.percentile(d, 100 * alpha / 2)), float(np.percentile(d, 100 * (1 - alpha / 2)))


def paired_cohens_d(x, y) -> float:
    d = np.asarray(x, float) - np.asarray(y, float)
    sd = d.std(ddof=1) if len(d) > 1 else np.nan
    return float(d.mean() / sd) if sd and sd > 0 else float("nan")
