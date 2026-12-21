import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lasso_path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from analysis.formatting import number
from analysis.selection.ranking import make_ranking

NAME = "LASSO"
RULE = "coeficiente diferente de zero na multa escolhida"
CRITERION = (
    "Entra primeiro: a média recente que o LASSO aceita mesmo com a multa mais alta"
)
FOLDS = 5
PENALTIES = 300
SMALLEST = 1e-3
MAX_ITER = 2000


def penalties(Z, y):
    largest = np.abs(Z.T @ (y - y.mean())).max() / len(y)
    return np.logspace(np.log10(largest), np.log10(largest * SMALLEST), PENALTIES)


def path(X, y, alphas):
    scaler = StandardScaler().fit(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _, coefs, _ = lasso_path(
            scaler.transform(X), y - y.mean(), alphas=alphas, max_iter=MAX_ITER
        )
    return scaler, coefs


def validation_error(X, y, alphas):
    errors = []
    for train, test in TimeSeriesSplit(FOLDS).split(X):
        scaler, coefs = path(X.iloc[train], y.iloc[train], alphas)
        predicted = scaler.transform(X.iloc[test]) @ coefs + y.iloc[train].mean()
        errors.append(((predicted - y.iloc[test].values[:, None]) ** 2).mean(axis=0))
    return np.mean(errors, axis=0)


def fit(X, y):
    alphas = penalties(StandardScaler().fit_transform(X), y.values)
    chosen = validation_error(X, y, alphas).argmin()
    _, coefs = path(X, y, alphas)
    active = coefs != 0
    entry = np.where(active.any(axis=1), alphas[active.argmax(axis=1)], 0)
    return (
        pd.Series(entry, index=X.columns),
        pd.Series(coefs[:, chosen], index=X.columns),
        alphas[chosen],
    )


def describe(entry, coef, chosen):
    if coef != 0:
        return f"Mantida (λ = {number(chosen, 3)}): +1 desvio-padrão na média muda o alvo em {number(coef, 2)}"
    if entry == 0:
        return "Nunca entra: zerada em todas as multas testadas"
    return f"Zerada: só entraria com multa λ ≤ {number(entry, 3)}, abaixo da escolhida ({number(chosen, 3)})"


def rank(X, y):
    entry, coef, chosen = fit(X, y)
    criteria = pd.Series(
        [describe(entry[c], coef[c], chosen) for c in X.columns], index=X.columns
    )
    return make_ranking(entry, criteria, coef != 0)
