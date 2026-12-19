import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit

from analysis.formatting import number
from analysis.selection.random_forest import MIN_LEAF
from analysis.selection.ranking import make_ranking
from config import RANDOM_STATE

NAME = "Permutation Importance"
CRITERION = "Maior piora: a média recente que, embaralhada, mais aumenta o erro da floresta em jogos que ela não viu"
FOLDS = 5
MIN_FOLDS = 4
REPEATS = 5
TREES = 100
RULE = f"erro piora em pelo menos {MIN_FOLDS} de {FOLDS} períodos"


def importances(X, y):
    drops = []
    for train, test in TimeSeriesSplit(FOLDS).split(X):
        forest = RandomForestRegressor(
            n_estimators=TREES, min_samples_leaf=MIN_LEAF, random_state=RANDOM_STATE
        )
        forest.fit(X.iloc[train], y.iloc[train])
        result = permutation_importance(
            forest,
            X.iloc[test],
            y.iloc[test],
            scoring="neg_mean_absolute_error",
            n_repeats=REPEATS,
            random_state=RANDOM_STATE,
        )
        drops.append(result.importances_mean)
    drops = pd.DataFrame(drops, columns=X.columns)
    return drops.mean(), (drops > 0).sum()


def describe(drop, folds, target):
    worse = number(drop, 2)
    if drop > 0 and folds >= MIN_FOLDS:
        return f"Erro sobe {worse} {target} por jogo e piora em {folds} de {FOLDS} períodos: ajuda fora do treino"
    if drop > 0:
        return f"Erro sobe {worse} {target} por jogo, mas só piora em {folds} de {FOLDS} períodos: instável"
    return f"Erro muda {worse} {target} por jogo: embaralhar não piora a previsão"


def rank(X, y):
    drops, folds = importances(X, y)
    criteria = pd.Series(
        [describe(drops[c], folds[c], y.name) for c in X.columns], index=X.columns
    )
    return make_ranking(drops, criteria, (drops > 0) & (folds >= MIN_FOLDS))
