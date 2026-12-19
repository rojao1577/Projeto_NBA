import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from analysis.formatting import number
from analysis.selection.ranking import make_ranking
from config import RANDOM_STATE

NAME = "Random Forest"
RULE = "importância acima das sondas de ruído"
CRITERION = "Maior importância: a média recente que a floresta mais usa para separar jogos de alvo alto e baixo"
TREES = 300
MIN_LEAF = 0.05
PROBES = 5


def importances(X, y):
    rng = np.random.default_rng(RANDOM_STATE)
    probes = [f"sonda_{i}" for i in range(PROBES)]
    noise = pd.DataFrame(rng.normal(size=(len(X), PROBES)), index=X.index, columns=probes)
    forest = RandomForestRegressor(
        n_estimators=TREES, min_samples_leaf=MIN_LEAF, random_state=RANDOM_STATE
    )
    forest.fit(pd.concat([X, noise], axis=1), y)
    values = pd.Series(forest.feature_importances_, index=[*X.columns, *probes])
    return values[X.columns], values[probes].mean()


def describe(importance, noise):
    share = number(100 * importance, 1)
    ruler = number(100 * noise, 1)
    if importance > noise:
        return f"Importância = {share}% > ruído ({ruler}%): a floresta usa mais que uma coluna sorteada"
    return f"Importância = {share}% ≤ ruído ({ruler}%): uma coluna sorteada é tão útil quanto ela"


def rank(X, y):
    values, noise = importances(X, y)
    return make_ranking(
        values, values.map(lambda value: describe(value, noise)), values > noise
    )
