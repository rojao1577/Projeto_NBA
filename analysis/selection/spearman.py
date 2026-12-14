from analysis.formatting import number
from analysis.selection.ranking import make_ranking

NAME = "Spearman"
CRITERION = "Maior |ρ|: a média recente cuja ordem mais acompanha a ordem do alvo"


def describe(rho):
    if rho > 0:
        return f"ρ = {number(rho)}: jogos com variável mais alta tendem a ter alvo mais alto"
    if rho < 0:
        return f"ρ = {number(rho)}: jogos com variável mais alta tendem a ter alvo mais baixo"
    return "ρ = 0: nenhuma relação de ordem (variável constante ou sem sinal)"


def rank(X, y):
    rho = X.corrwith(y, method="spearman").fillna(0)
    return make_ranking(rho.abs(), rho.map(describe))
