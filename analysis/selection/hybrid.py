from functools import lru_cache

import numpy as np
import pandas as pd

from analysis.selection.methods import ALL, MODULES, TREATED, ranking, variables_for
from config import BOOTSTRAP_NPZ, RANDOM_STATE

DEFAULT = ["pearson", "lasso", "random_forest", "permutation"]
FAST = ["pearson", "spearman", "pvalue", "vif"]
BOOTSTRAP = {
    TREATED: FAST + ["mutual_info", "random_forest", "lasso"],
    ALL: FAST,
}
SAMPLES = 20


def column(technique, team, target, variables, field):
    return ranking(technique, team, target, variables).set_index("variavel")[field]


def combine(positions, k):
    summary = pd.DataFrame(
        {
            "posicao_media": positions.mean(axis=1),
            "no_top": (positions <= k).sum(axis=1),
        }
    )
    return summary.sort_values(["posicao_media", "no_top"], ascending=[True, False])


def hybrid(techniques, team, target, k, variables=TREATED):
    positions = pd.DataFrame(
        {t: column(t, team, target, variables, "posicao") for t in techniques}
    )
    passed = pd.DataFrame(
        {t: column(t, team, target, variables, "passa") for t in techniques}
    )
    summary = combine(positions, k)
    summary["passa"] = passed.sum(axis=1)
    summary["posicao"] = range(1, len(summary) + 1)
    return positions.loc[summary.index], summary


def store_key(variables, team, target):
    return f"{variables}|{team}|{target}"


def compute_samples(X, y, techniques):
    rng = np.random.default_rng(RANDOM_STATE)
    samples = np.zeros((len(techniques), SAMPLES, X.shape[1]), dtype=np.int8)
    for sample in range(SAMPLES):
        rows = np.sort(rng.integers(0, len(X), len(X)))
        Xb = X.iloc[rows].reset_index(drop=True)
        yb = y.iloc[rows].reset_index(drop=True)
        for i, technique in enumerate(techniques):
            ranked = MODULES[technique].rank(Xb, yb).set_index("variavel")["posicao"]
            samples[i, sample] = ranked.reindex(X.columns).values
    return samples


@lru_cache(maxsize=1)
def _stored():
    if not BOOTSTRAP_NPZ.exists():
        return {}
    return np.load(BOOTSTRAP_NPZ)


@lru_cache(maxsize=32)
def _samples(team, target, variables):
    X, y = variables_for(team, target, variables)
    key = store_key(variables, team, target)
    stored = _stored()
    samples = stored[key] if key in stored else compute_samples(X, y, BOOTSTRAP[variables])
    return X.columns, samples


@lru_cache(maxsize=64)
def _stability(techniques, team, target, k, variables):
    columns, samples = _samples(team, target, variables)
    chosen = [BOOTSTRAP[variables].index(t) for t in techniques]
    counts = pd.Series(0, index=columns)
    for sample in range(SAMPLES):
        positions = pd.DataFrame(
            samples[chosen, sample].T, index=columns, columns=list(techniques)
        )
        counts[combine(positions, k).index[:k]] += 1
    return counts / SAMPLES


def stability(techniques, team, target, k, variables=TREATED):
    used = tuple(t for t in techniques if t in BOOTSTRAP[variables])
    if not used:
        return used, None
    return used, _stability(used, team, target, k, variables).copy()
