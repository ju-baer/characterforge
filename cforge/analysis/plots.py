"""Figures. All functions return a matplotlib Figure (headless-safe) and optionally save it."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np

from cforge.analysis.interactions import dose_curve

COL = {"W": "#d1495b", "A": "#00798c", "C": "#edae49", "S": "#8d8d8d"}


def _save(fig, path):
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def plot_trajectories(res, model, outcomes, seeds, traits=("W", "A", "C"), path=None):
    n = len(outcomes)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3), squeeze=False)
    for ax, o in zip(axes[0], outcomes):
        for t in traits:
            curves = [dose_curve(res, model, t, s, o) for s in seeds if len(dose_curve(res, model, t, s, o)[0]) > 1]
            for fr, de in curves:
                ax.plot(fr, de, color=COL[t], alpha=0.3, lw=1)
            if curves:
                fr = curves[0][0]
                m = np.mean([np.interp(fr, c[0], c[1]) for c in curves], axis=0)
                ax.plot(fr, m, color=COL[t], lw=2, label=t)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(o, fontsize=9)
        ax.set_xlabel("fraction of training budget")
    axes[0][0].legend(title="trained", fontsize=7)
    return _save(fig, path)


def plot_interaction_heatmap(summary, conds, outcomes, path=None):
    M = np.full((len(conds), len(outcomes)), np.nan)
    Q = np.full_like(M, np.nan)
    for i, c in enumerate(conds):
        for j, o in enumerate(outcomes):
            r = summary[(summary.cond == c) & (summary.outcome == o)]
            if len(r):
                M[i, j] = r.iloc[0]["I_std"]
                Q[i, j] = r.iloc[0]["q_bh"]
    fig, ax = plt.subplots(figsize=(0.6 * len(outcomes) + 2, 0.5 * len(conds) + 1.5))
    lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(conds)):
        for j in range(len(outcomes)):
            if not np.isnan(Q[i, j]) and Q[i, j] < 0.05:
                ax.text(j, i, "*", ha="center", va="center")
    ax.set_xticks(range(len(outcomes)), outcomes, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(conds)), conds)
    fig.colorbar(im, label="interaction (SD units)")
    ax.set_title("Non-additivity vs dose-matched null (* q<0.05)")
    return _save(fig, path)


def plot_order(summary, outcomes, path=None):
    pairs = sorted(summary.pair.unique())
    fig, ax = plt.subplots(figsize=(0.7 * len(outcomes) + 2, 3))
    w = 0.8 / max(1, len(pairs))
    for i, p in enumerate(pairs):
        vals = [summary[(summary.pair == p) & (summary.outcome == o)]["O_std"].mean() for o in outcomes]
        ax.bar(np.arange(len(outcomes)) + i * w, vals, w, label=p)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(np.arange(len(outcomes)) + 0.4 - w / 2, outcomes, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("order effect (SD units)")
    ax.legend(title="pair (A>B minus B>A)", fontsize=7)
    return _save(fig, path)


def plot_prediction(df, path=None):
    fig, ax = plt.subplots(figsize=(4, 4))
    x, y = df.pred_full / df.scale, df.observed / df.scale
    xa = df.pred_additive / df.scale
    ax.scatter(xa, y, s=10, alpha=0.4, label="additive only", color="#8d8d8d")
    ax.scatter(x, y, s=10, alpha=0.7, label="additive + pairwise", color="#00798c")
    lim = np.nanmax(np.abs(np.r_[x, y, xa])) * 1.05
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.5)
    ax.set_xlabel("predicted (SD units)")
    ax.set_ylabel("observed (SD units)")
    ax.legend(fontsize=7)
    return _save(fig, path)


def plot_methods(summary, path=None):
    targets = sorted(summary.target.unique())
    fig, axes = plt.subplots(1, len(targets), figsize=(3.6 * len(targets), 3.2), squeeze=False)
    for ax, t in zip(axes[0], targets):
        s = summary[summary.target == t].sort_values("loss")
        ax.barh(s.method, s.loss, xerr=[s.loss - s.loss_lo, s.loss_hi - s.loss], color="#00798c")
        ax.set_title(f"{t}: normalised constraint violation\n(lower is better)", fontsize=8)
        ax.invert_yaxis()
    return _save(fig, path)
