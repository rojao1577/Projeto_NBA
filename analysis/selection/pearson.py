from scipy import stats

from analysis.formatting import number
from analysis.selection.diagnostics import ALPHA
from analysis.selection.ranking import make_ranking

NAME = "Pearson"
CRITERION = "Maior |r|: a média recente que mais acompanha o alvo em linha reta"
RULE = "|r| acima do valor crítico, p < 0,05"


def critical_r(n):
    t = stats.t.ppf(1 - ALPHA / 2, n - 2)
    return t / (n - 2 + t**2) ** 0.5


def describe(r, limit):
    side = ">" if abs(r) > limit else "≤"
    if r > 0:
        trend = "quando a variável sobe, o alvo tende a subir"
    elif r < 0:
        trend = "quando a variável sobe, o alvo tende a cair"
    else:
        return "r = 0: nenhuma relação linear (variável constante ou sem sinal)"
    return f"r = {number(r)}, |r| {side} {number(limit)} (crítico): {trend}"


def rank(X, y):
    r = X.corrwith(y).fillna(0)
    limit = critical_r(len(y))
    criteria = r.map(lambda value: describe(value, limit))
    return make_ranking(r.abs(), criteria, r.abs() > limit)
