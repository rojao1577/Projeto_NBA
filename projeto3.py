from flask import Blueprint, render_template

from analysis.dictionary import COLUMNS
from config import CANDIDATES, CONTEXT, GROUP_TEAMS, TARGETS

FAMILIES = {
    "estatistico": "Métodos estatísticos",
    "correlacao": "Métodos baseados em correlação",
    "modelo": "Seleção estatística de modelos",
    "ml": "Algoritmos de Machine Learning",
    "hibrido": "Métodos híbridos",
}

TECHNIQUES = {
    "pearson": {"name": "Correlação de Pearson", "family": "correlacao",
                "question": "Quanto X e Y sobem ou descem juntos em linha reta?"},
    "spearman": {"name": "Correlação de Spearman", "family": "correlacao",
                 "question": "Quando X aumenta, Y tende a aumentar (ou diminuir), mesmo que não em linha reta?"},
    "pvalue": {"name": "Teste de significância (p-value)", "family": "modelo",
               "question": "Considerando as outras variáveis, o efeito de X sobre Y pode ser só acaso?"},
    "vif": {"name": "VIF (Variance Inflation Factor)", "family": "estatistico",
            "question": "X repete a informação das outras variáveis independentes?"},
    "mutual_info": {"name": "Informação Mútua", "family": "estatistico",
                    "question": "Saber X reduz a incerteza sobre Y, com qualquer formato de relação?"},
    "random_forest": {"name": "Random Forest Feature Importance", "family": "ml",
                      "question": "Quanto as árvores de decisão usam X para separar os valores de Y?"},
    "lasso": {"name": "LASSO Regression", "family": "modelo",
              "question": "X sobrevive quando a regressão é obrigada a zerar os coeficientes menos úteis?"},
    "permutation": {"name": "Permutation Importance", "family": "ml",
                    "question": "Quanto o erro do modelo piora quando os valores de X são embaralhados?"},
}

CONTEXT_DESCRIPTIONS = {
    "casa": "1 se o jogo é em casa, 0 se é fora (conhecido antes do jogo)",
}


def descriptions():
    names = {new: meaning for _, new, meaning, _ in COLUMNS}
    return {**names, **CONTEXT_DESCRIPTIONS}


def create_blueprint(df):
    bp = Blueprint("projeto3", __name__, url_prefix="/projeto3")
    games = df.groupby("time").size()

    @bp.route("/")
    def inicio():
        return render_template(
            "projeto3/inicio.html",
            main=GROUP_TEAMS, targets=TARGETS, candidates=CANDIDATES, context=CONTEXT,
            descriptions=descriptions(), techniques=TECHNIQUES, families=FAMILIES,
            teams=len(games), min_games=games.min(), max_games=games.max(),
        )

    return bp
