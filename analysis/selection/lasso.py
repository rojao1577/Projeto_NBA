import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV, lasso_path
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
MAX_ITER = 2000


def fit(X, y):
    Z = StandardScaler().fit_transform(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = LassoCV(
            alphas=PENALTIES, cv=TimeSeriesSplit(FOLDS), max_iter=MAX_ITER
        ).fit(Z, y)
        _, path, _ = lasso_path(
            Z, y - y.mean(), alphas=model.alphas_, max_iter=MAX_ITER
        )
        active = path != 0
        entry = np.where(active.any(axis=1), model.alphas_[active.argmax(axis=1)], 0)
        return (
            pd.Series(entry, index=X.columns),
            pd.Series(model.coef_, index=X.columns),
            model.alpha_,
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
