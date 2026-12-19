from functools import lru_cache

import numpy as np
import pandas as pd

from analysis.selection.dataset import build
from analysis.selection.methods import MODULES, ranking
from config import RANDOM_STATE

DEFAULT = ["pearson", "lasso", "random_forest", "permutation"]
FAST = ["pearson", "spearman", "pvalue", "vif", "lasso"]
SAMPLES = 20


def column(technique, team, target, field):
    return ranking(technique, team, target).set_index("variavel")[field]


def combine(positions, k):
    summary = pd.DataFrame(
        {
            "posicao_media": positions.mean(axis=1),
            "no_top": (positions <= k).sum(axis=1),
        }
    )
    return summary.sort_values(["posicao_media", "no_top"], ascending=[True, False])


def hybrid(techniques, team, target, k):
    positions = pd.DataFrame(
        {t: column(t, team, target, "posicao") for t in techniques}
    )
    passed = pd.DataFrame({t: column(t, team, target, "passa") for t in techniques})
    summary = combine(positions, k)
    summary["passa"] = passed.sum(axis=1)
    summary["posicao"] = range(1, len(summary) + 1)
    return positions.loc[summary.index], summary


def sample_positions(techniques, X, y):
    return pd.DataFrame(
        {t: MODULES[t].rank(X, y).set_index("variavel")["posicao"] for t in techniques}
    )


@lru_cache(maxsize=32)
def _stability(techniques, team, target, k):
    X, y = build(team, target)
    rng = np.random.default_rng(RANDOM_STATE)
    counts = pd.Series(0, index=X.columns)
    for _ in range(SAMPLES):
        rows = np.sort(rng.integers(0, len(X), len(X)))
        Xb = X.iloc[rows].reset_index(drop=True)
        yb = y.iloc[rows].reset_index(drop=True)
        best = combine(sample_positions(techniques, Xb, yb), k).index[:k]
        counts[best] += 1
    return counts / SAMPLES


def stability(techniques, team, target, k):
    fast = tuple(t for t in techniques if t in FAST)
    if not fast:
        return fast, None
    return fast, _stability(fast, team, target, k).copy()
