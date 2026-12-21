import statsmodels.api as sm

from analysis.formatting import number
from analysis.selection.diagnostics import ALPHA, VIF_EXACT, vif_values
from analysis.selection.ranking import make_ranking

NAME = "p-value"
RULE = "p < 0,05"
CRITERION = (
    "Menor p: a média recente cujo efeito, descontadas as outras, menos parece acaso"
)


def drop_exact(X):
    removed = []
    vif = vif_values(X)
    while vif.iloc[0] > VIF_EXACT:
        removed.append(vif.index[0])
        vif = vif_values(X.drop(columns=removed))
    return X.drop(columns=removed), removed


def describe(p):
    if p < ALPHA:
        return f"p = {number(p, 3)} < {number(ALPHA)}: efeito significativo"
    return f"p = {number(p, 3)} ≥ {number(ALPHA)}: pode ser só acaso"


def rank(X, y):
    kept, removed = drop_exact(X)
    model = sm.OLS(y, sm.add_constant(kept, has_constant="add")).fit()
    p = model.pvalues.drop("const").reindex(X.columns).fillna(1)
    criteria = p.map(describe)
    criteria[removed] = "Removida: é soma exata de outras variáveis (VIF infinito)"
    return make_ranking(p, criteria, p < ALPHA, ascending=True)
