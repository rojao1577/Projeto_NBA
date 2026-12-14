from analysis.formatting import number
from analysis.selection.ranking import make_ranking

NAME = "Pearson"
CRITERION = "Maior |r|: a média recente que mais acompanha o alvo em linha reta"


def describe(r):
    if r > 0:
        return f"r = {number(r)}: quando a variável sobe, o alvo tende a subir"
    if r < 0:
        return f"r = {number(r)}: quando a variável sobe, o alvo tende a cair"
    return "r = 0: nenhuma relação linear (variável constante ou sem sinal)"


def rank(X, y):
    r = X.corrwith(y).fillna(0)
    return make_ranking(r.abs(), r.map(describe))
