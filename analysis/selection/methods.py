from functools import lru_cache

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


@lru_cache(maxsize=128)
def _ranking(technique, team, target):
    X, y = build(team, target)
    return MODULES[technique].rank(X, y)


def ranking(technique, team, target):
    return _ranking(technique, team, target).copy()


def criterion(technique):
    return MODULES[technique].CRITERION


def rule(technique):
    return MODULES[technique].RULE
