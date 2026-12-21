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
from analysis.selection.problems import kept_columns, treat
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


TREATED = "tratadas"
ALL = "todas"
VARIABLE_SETS = {
    TREATED: "Tratadas (sem redundantes e inadequadas)",
    ALL: "Todas as candidatas",
}
KEYS = ["conjunto", "tecnica", "time", "alvo"]


@lru_cache(maxsize=1)
def _stored():
    if not RANKINGS_CSV.exists():
        return None
    return pd.read_csv(RANKINGS_CSV).set_index(KEYS).sort_index()


def stored_ranking(key):
    table = _stored()
    if table is None or key not in table.index:
        return None
    return table.loc[key].reset_index(drop=True)


def variables_for(team, target, variables):
    X, y = build(team, target)
    if variables == TREATED:
        X = X[kept_columns(treat(team, target)[0])]
    return X, y


@lru_cache(maxsize=256)
def _ranking(technique, team, target, variables):
    stored = stored_ranking((variables, technique, team, target))
    if stored is not None:
        return stored
    X, y = variables_for(team, target, variables)
    return MODULES[technique].rank(X, y)


def ranking(technique, team, target, variables=TREATED):
    return _ranking(technique, team, target, variables).copy()


def criterion(technique):
    return MODULES[technique].CRITERION


def rule(technique):
    return MODULES[technique].RULE
