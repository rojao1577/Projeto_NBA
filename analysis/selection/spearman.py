from analysis.formatting import number
from analysis.selection.pearson import critical_r
from analysis.selection.ranking import make_ranking

NAME = "Spearman"
CRITERION = "Maior |ρ|: a média recente cuja ordem mais acompanha a ordem do alvo"
RULE = "|ρ| acima do valor crítico, p < 0,05"


def describe(rho, limit):
    side = ">" if abs(rho) > limit else "≤"
    if rho > 0:
        trend = "jogos com variável mais alta tendem a ter alvo mais alto"
    elif rho < 0:
        trend = "jogos com variável mais alta tendem a ter alvo mais baixo"
    else:
        return "ρ = 0: nenhuma relação de ordem (variável constante ou sem sinal)"
    return f"ρ = {number(rho)}, |ρ| {side} {number(limit)} (crítico): {trend}"


def rank(X, y):
    rho = X.corrwith(y, method="spearman").fillna(0)
    limit = critical_r(len(y))
    criteria = rho.map(lambda value: describe(value, limit))
    return make_ranking(rho.abs(), criteria, rho.abs() > limit)
