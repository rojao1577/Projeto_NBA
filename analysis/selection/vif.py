from analysis.formatting import number
from analysis.selection.diagnostics import VIF_EXACT, VIF_LIMIT, vif_values
from analysis.selection.ranking import make_ranking

NAME = "VIF"
RULE = f"VIF ≤ {VIF_LIMIT}"
CRITERION = "Menor VIF: a média recente que menos pode ser adivinhada pelas outras"


def describe(vif):
    if vif > VIF_EXACT:
        return "VIF infinito: é combinação exata de outras variáveis"
    share = number(100 * (1 - 1 / vif), 1)
    if vif > VIF_LIMIT:
        return f"VIF = {number(vif, 1)} > {VIF_LIMIT}: {share}% dela é explicada pelas outras"
    return f"VIF = {number(vif, 1)} ≤ {VIF_LIMIT}: {share}% dela é explicada pelas outras (aceitável)"


def rank(X, y):
    vif = vif_values(X)
    return make_ranking(vif, vif.map(describe), vif <= VIF_LIMIT, ascending=True)
