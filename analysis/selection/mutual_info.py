import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from analysis.formatting import number
from analysis.selection.ranking import make_ranking
from config import CONTEXT, RANDOM_STATE

NAME = "Mutual Information"
RULE = "MI acima do ruído (y embaralhado)"
CRITERION = "Maior MI: a média recente que mais reduz a incerteza sobre o alvo, em linha reta ou não"
SHUFFLES = 10
NOISE_QUANTILE = 0.95


def mutual_info(X, y):
    discrete = X.columns.isin(CONTEXT)
    values = mutual_info_regression(
        X, y, discrete_features=discrete, random_state=RANDOM_STATE
    )
    return pd.Series(values, index=X.columns)


def noise_level(X, y):
    rng = np.random.default_rng(RANDOM_STATE)
    shuffled = [mutual_info(X, rng.permutation(y.values)) for _ in range(SHUFFLES)]
    return np.quantile(pd.concat(shuffled), NOISE_QUANTILE)


def describe(mi, noise):
    if mi > noise:
        return f"MI = {number(mi, 3)} > ruído ({number(noise, 3)}): a variável traz informação sobre o alvo"
    return f"MI = {number(mi, 3)} ≤ ruído ({number(noise, 3)}): o acaso produz valores assim"


def rank(X, y):
    mi = mutual_info(X, y)
    noise = noise_level(X, y)
    return make_ranking(mi, mi.map(lambda value: describe(value, noise)), mi > noise)
