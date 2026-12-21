import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools import add_constant

from analysis.cleaning import ML_EXCLUDED
from analysis.formatting import number
from analysis.outliers import iqr_outliers
from analysis.selection.dataset import build, team_games
from config import LEAGUE, WINDOW

VIF_LIMIT = 10
VIF_EXACT = 1e6
REDUNDANT_R = 0.9
LEAK_R = 0.95
ROWS_PER_VARIABLE = 10
ALPHA = 0.05
LOW_CV = 0.01
OUTLIER_SHARE = 0.05
SKEW_LIMIT = 1
UNSTABLE_GAP = 0.3
SCALE_RATIO = 10
BIAS_SHARE = 0.1

OK = "ok"
ALERT = "alerta"


def vif_values(X):
    Xc = add_constant(X, has_constant="add")
    with warnings.catch_warnings(), np.errstate(divide="ignore"):
        warnings.simplefilter("ignore")
        values = [
            variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])
        ]
    return pd.Series(values, index=X.columns).sort_values(ascending=False)


def correlated_pairs(X, limit=REDUNDANT_R):
    corr = X.corr().abs()
    pairs = []
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1 :]:
            if corr.loc[a, b] > limit:
                pairs.append((a, b, corr.loc[a, b]))
    return sorted(pairs, key=lambda p: -p[2])


def result(item, status, evidence, treatment, variables=()):
    return {
        "item": item,
        "status": status,
        "evidencia": evidence,
        "tratamento": treatment,
        "variaveis": list(variables),
    }


def check_multicollinearity(X, y):
    vif = vif_values(X)
    high = vif[vif > VIF_LIMIT]
    status = ALERT if len(high) else OK
    exact = vif[vif > VIF_EXACT]
    evidence = (
        f"{len(high)} variáveis com VIF > {VIF_LIMIT}; {len(exact)} com VIF infinito "
        "(são combinação exata de outras, como pontos e rebotes)"
    )
    return result(
        "Multicolinearidade",
        status,
        evidence,
        "O VIF entra como técnica própria; o LASSO e o ranking híbrido reduzem o efeito.",
        high.index,
    )


def check_redundancy(X, y):
    pairs = correlated_pairs(X)
    names = sorted({v for a, b, _ in pairs for v in (a, b)})
    evidence = (
        "; ".join(f"{a} × {b} (r = {number(r)})" for a, b, r in pairs[:3])
        or "nenhum par acima do limite"
    )
    return result(
        "Redundância de variáveis",
        ALERT if pairs else OK,
        f"{len(pairs)} pares com |r| > {number(REDUNDANT_R)}: {evidence}",
        "Somas e razões de outras colunas (rebotes, aproveitamentos) são apontadas na página de problemas.",
        names,
    )


def check_leakage(X, y):
    corr = X.corrwith(y).abs()
    suspects = corr[corr > LEAK_R]
    removed = ", ".join(ML_EXCLUDED)
    return result(
        "Data leakage",
        ALERT if len(suspects) else OK,
        f"Maior |r| entre X e o alvo: {number(corr.max())} ({corr.idxmax()}); colunas fora da base: {removed}",
        f"X usa só a média dos {WINDOW} jogos anteriores (shift(1)); o jogo previsto nunca entra no X.",
        suspects.index,
    )


def check_overfitting(X, y):
    ratio = len(X) / X.shape[1]
    return result(
        "Overfitting",
        ALERT if ratio < ROWS_PER_VARIABLE else OK,
        f"{len(X)} jogos para {X.shape[1]} variáveis ({number(ratio, 1)} jogos por variável; "
        f"o recomendado é pelo menos {ROWS_PER_VARIABLE})",
        "LASSO com validação cruzada, Random Forest raso e estabilidade por bootstrap.",
    )


def check_irrelevant(X, y):
    pvalues = pd.Series(
        {
            c: stats.pearsonr(X[c], y).pvalue if X[c].std() > 0 else 1.0
            for c in X.columns
        }
    )
    weak = pvalues[pvalues > ALPHA].index
    share = len(weak) / X.shape[1]
    return result(
        "Variáveis irrelevantes",
        ALERT if share > 0.5 else OK,
        f"{len(weak)} de {X.shape[1]} variáveis sem correlação significativa com o alvo (p > {number(ALPHA)})",
        "Ficam no fim dos rankings; o LASSO tende a zerar os coeficientes delas.",
        weak,
    )


def check_low_variability(X, y):
    cv = (X.std() / X.mean().abs()).replace([np.inf, -np.inf], np.nan).fillna(0)
    low = cv[cv < LOW_CV].index
    return result(
        "Baixa variabilidade",
        ALERT if len(low) else OK,
        f"{len(low)} variáveis com coeficiente de variação < {number(LOW_CV)}",
        "Quase constantes não ajudam a prever; são marcadas como inadequadas.",
        low,
    )


def check_outliers(X, y):
    in_y = int(iqr_outliers(y).sum())
    share = X.apply(lambda s: iqr_outliers(s).mean())
    many = share[share > OUTLIER_SHARE].index
    return result(
        "Outliers",
        ALERT if in_y or len(many) else OK,
        f"{in_y} jogos com o alvo fora dos limites do IQR; {len(many)} variáveis com mais de "
        f"{int(OUTLIER_SHARE * 100)}% de outliers",
        "Spearman e Random Forest são robustos a outliers; nenhum jogo é removido (são jogos reais).",
        many,
    )


def missing_note(team, lost):
    if team == LEAGUE:
        return (
            f"Saem os {WINDOW} primeiros jogos de cada time ({lost} no total), "
            f"porque ainda não têm {WINDOW} jogos anteriores."
        )
    return f"Os {lost} primeiros jogos saem porque ainda não têm {WINDOW} jogos anteriores."


def check_missing(X, y, team):
    games = team_games(team)
    raw_missing = int(games.isna().sum().sum())
    lost = len(games) - len(X)
    return result(
        "Dados ausentes",
        ALERT if raw_missing else OK,
        f"{raw_missing} valores ausentes na base do time; {lost} jogos iniciais sem histórico suficiente",
        missing_note(team, lost),
    )


def check_skewness(X, y):
    skew = X.apply(lambda s: stats.skew(s, bias=False))
    skewed = skew[skew.abs() > SKEW_LIMIT].index
    target_skew = stats.skew(y, bias=False)
    return result(
        "Distribuições assimétricas",
        ALERT if len(skewed) or abs(target_skew) > SKEW_LIMIT else OK,
        f"Assimetria do alvo: {number(target_skew)}; {len(skewed)} variáveis com |assimetria| > {SKEW_LIMIT}",
        "Spearman e Mutual Information não dependem de distribuição normal.",
        skewed,
    )


def check_instability(X, y):
    half = len(X) // 2
    first = X.iloc[:half].corrwith(y.iloc[:half])
    second = X.iloc[half:].corrwith(y.iloc[half:])
    gap = (first - second).abs()
    unstable = (
        gap[(gap > UNSTABLE_GAP) | (np.sign(first) != np.sign(second))].dropna().index
    )
    return result(
        "Instabilidade das variáveis",
        ALERT if len(unstable) else OK,
        f"{len(unstable)} variáveis mudam o sinal ou mais de {number(UNSTABLE_GAP)} na correlação "
        "entre a 1ª e a 2ª metade da temporada",
        "A estabilidade por bootstrap no ranking híbrido mede isso de novo.",
        unstable,
    )


def check_scales(X, y):
    spread = X.std()
    spread = spread[spread > 0]
    ratio = spread.max() / spread.min()
    return result(
        "Variáveis com escalas diferentes",
        ALERT if ratio > SCALE_RATIO else OK,
        f"Maior desvio padrão ({spread.idxmax()}) é {number(ratio, 0)} vezes o menor ({spread.idxmin()})",
        "O LASSO padroniza as variáveis (média 0, desvio 1) porque a multa depende da escala, e a Mutual "
        "Information padroniza por conta própria; Pearson, Spearman, p-value, VIF e as florestas não dependem da escala.",
    )


def scope_note(team):
    if team == LEAGUE:
        return (
            "Só há uma temporada regular (os 30 times juntos): as conclusões não valem para playoffs "
            "nem para outras temporadas."
        )
    return "Só há uma temporada regular de um time: as conclusões não valem para playoffs nem para outras temporadas."


def check_selection_bias(X, y, team):
    games = team_games(team)
    target = y.name
    gap = abs(y.mean() - games[target].mean()) / games[target].mean()
    home_gap = abs(X["casa"].mean() - games["casa"].mean())
    return result(
        "Viés de seleção",
        ALERT if gap > BIAS_SHARE or home_gap > BIAS_SHARE else OK,
        f"Média do alvo nos jogos usados: {number(y.mean())} contra {number(games[target].mean())} na temporada; "
        f"jogos em casa: {number(X['casa'].mean() * 100, 0)}% contra {number(games['casa'].mean() * 100, 0)}%",
        scope_note(team),
    )


CHECKS = [
    check_multicollinearity,
    check_redundancy,
    check_leakage,
    check_overfitting,
    check_irrelevant,
    check_low_variability,
    check_outliers,
    check_skewness,
    check_instability,
    check_scales,
]


def diagnose(team, target, window=WINDOW):
    X, y = build(team, target, window)
    rows = [check(X, y) for check in CHECKS]
    rows.insert(7, check_missing(X, y, team))
    rows.append(check_selection_bias(X, y, team))
    return rows
