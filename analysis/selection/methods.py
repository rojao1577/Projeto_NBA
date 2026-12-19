from functools import lru_cache

import pandas as pd

from analysis.selection import (
    lasso,
    mutual_info,
    pearson,
    permutation,
    pvalue,
    random_forest,
    spearman,
    vif,
)
from analysis.selection.dataset import build
from config import RANKINGS_CSV

MODULES = {
    "pearson": pearson,
    "spearman": spearman,
    "pvalue": pvalue,
    "vif": vif,
    "mutual_info": mutual_info,
    "random_forest": random_forest,
    "lasso": lasso,
    "permutation": permutation,
}


KEYS = ["tecnica", "time", "alvo"]


@lru_cache(maxsize=1)
def _stored():
    if not RANKINGS_CSV.exists():
        return {}
    table = pd.read_csv(RANKINGS_CSV)
    return {
        key: group.drop(columns=KEYS).reset_index(drop=True)
        for key, group in table.groupby(KEYS)
    }


@lru_cache(maxsize=128)
def _ranking(technique, team, target):
    stored = _stored().get((technique, team, target))
    if stored is not None:
        return stored
    X, y = build(team, target)
    return MODULES[technique].rank(X, y)


def ranking(technique, team, target):
    return _ranking(technique, team, target).copy()


def criterion(technique):
    return MODULES[technique].CRITERION


def rule(technique):
    return MODULES[technique].RULE
