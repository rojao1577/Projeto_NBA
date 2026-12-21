from flask import Blueprint, abort, render_template, request

from analysis.cleaning import ML_EXCLUDED
from analysis.dictionary import COLUMNS
from analysis.formatting import number
from analysis.selection.commentary import commentary
from analysis.selection.dataset import summary, window_scan
from analysis.selection.diagnostics import diagnose
from analysis.selection.hybrid import BOOTSTRAP, DEFAULT, SAMPLES, hybrid, stability
from analysis.selection.methods import MODULES, TREATED, VARIABLE_SETS, criterion, ranking, rule
from analysis.selection.pearson import critical_r
from analysis.selection.problems import KEPT, treat
from analysis.selection.report import FOCUS, K, across_targets, best, first_places, pca_summary, shared, sizes, strong_count
from analysis.selection.ranking import top
from analysis.selection_charts import position_heatmap, ranking_bars
from config import CANDIDATES, CONTEXT, GROUP_TEAMS, LEAGUE, TARGETS, WINDOW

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

TOP_K = [3, 5, 10]

PROBLEMATIC = ["Outliers", "Distribuições assimétricas", "Instabilidade das variáveis"]

CONTEXT_DESCRIPTIONS = {
    "casa": "1 se o jogo é em casa, 0 se é fora (conhecido antes do jogo)",
}


def descriptions():
    names = {new: meaning for _, new, meaning, _ in COLUMNS}
    return {**names, **CONTEXT_DESCRIPTIONS}


def pick(value, options, default):
    return value if value in options else default


def create_blueprint(df):
    bp = Blueprint("projeto3", __name__, url_prefix="/projeto3")
    games = df.groupby("time").size()
    others = sorted(set(games.index) - set(GROUP_TEAMS))
    teams = [*GROUP_TEAMS, LEAGUE, *others]

    @bp.route("/")
    def inicio():
        return render_template(
            "projeto3/inicio.html",
            main=GROUP_TEAMS, targets=TARGETS, candidates=CANDIDATES, context=CONTEXT,
            descriptions=descriptions(), techniques=TECHNIQUES, families=FAMILIES,
            teams=len(games), min_games=games.min(), max_games=games.max(),
        )

    @bp.route("/metodo/<technique>")
    def metodo(technique):
        if technique not in TECHNIQUES:
            abort(404)
        team = pick(request.args.get("time"), teams, GROUP_TEAMS[0])
        target = pick(request.args.get("alvo"), TARGETS, TARGETS[0])
        k = pick(request.args.get("k", type=int), TOP_K, TOP_K[1])
        variables = pick(request.args.get("conjunto"), VARIABLE_SETS, TREATED)
        table = ranking(technique, team, target, variables)
        data = summary(team, target)
        data["variaveis"] = len(table)
        chart = ranking_bars(table, technique, k).to_html(
            full_html=False, include_plotlyjs="cdn"
        )
        return render_template(
            "projeto3/metodo.html",
            technique=technique, spec=TECHNIQUES[technique], techniques=TECHNIQUES,
            families=FAMILIES, teams=teams, team=team, targets=TARGETS, target=target,
            top_k=TOP_K, k=k, table=table, best=top(table, k), chart=chart,
            criteria={key: criterion(key) for key in TECHNIQUES},
            data=data, descriptions=descriptions(), number=number,
            reading=commentary(technique, team, target, k, variables), rule=rule(technique),
            variables=variables, variable_sets=VARIABLE_SETS,
        )

    @bp.route("/hibrido")
    def hibrido():
        team = pick(request.args.get("time"), teams, GROUP_TEAMS[0])
        target = pick(request.args.get("alvo"), TARGETS, TARGETS[0])
        k = pick(request.args.get("k", type=int), TOP_K, TOP_K[1])
        asked = request.args.getlist("tecnica")
        chosen = [key for key in TECHNIQUES if key in asked]
        too_few = bool(asked) and len(chosen) < 2
        if len(chosen) < 2:
            chosen = DEFAULT
        variables = pick(request.args.get("conjunto"), VARIABLE_SETS, TREATED)
        positions, table = hybrid(chosen, team, target, k, variables)
        sampled, stable = stability(chosen, team, target, k, variables)
        data = summary(team, target)
        data["variaveis"] = len(table)
        chart = position_heatmap(positions, k).to_html(
            full_html=False, include_plotlyjs="cdn"
        )
        return render_template(
            "projeto3/hibrido.html",
            techniques=TECHNIQUES, chosen=chosen, too_few=too_few, sampled=sampled,
            short={key: MODULES[key].NAME for key in chosen},
            sampled_all=BOOTSTRAP[variables], teams=teams, team=team, targets=TARGETS, target=target,
            top_k=TOP_K, k=k, positions=positions, table=table, stable=stable,
            chart=chart, data=data, descriptions=descriptions(), number=number,
            variables=variables, variable_sets=VARIABLE_SETS,
        )

    @bp.route("/problemas")
    def problemas():
        team = pick(request.args.get("time"), teams, GROUP_TEAMS[0])
        target = pick(request.args.get("alvo"), TARGETS, TARGETS[0])
        checks = diagnose(team, target)
        table, before, after = treat(team, target)
        return render_template(
            "projeto3/problemas.html",
            techniques=TECHNIQUES, teams=teams, team=team, targets=TARGETS, target=target,
            checks=checks, problematic=[c for c in checks if c["item"] in PROBLEMATIC],
            table=table, before=before, after=after, kept=KEPT, excluded=ML_EXCLUDED,
            data=summary(team, target), descriptions=descriptions(), number=number,
        )

    @bp.route("/relatorio")
    def relatorio():
        target = pick(request.args.get("alvo"), TARGETS, TARGETS[0])
        data = sizes(target)
        treated = {team: treat(team, target) for team in FOCUS}
        return render_template(
            "projeto3/relatorio.html",
            techniques=TECHNIQUES, targets=TARGETS, target=target, focus=FOCUS, main=GROUP_TEAMS,
            league=LEAGUE, k=K, best={team: best(team, target) for team in FOCUS},
            firsts=first_places(target), shared=shared(target), overview=across_targets(),
            strong={team: strong_count(team, target) for team in FOCUS},
            pca=pca_summary(GROUP_TEAMS[0], target), data=data,
            before={team: treated[team][1] for team in FOCUS},
            after={team: treated[team][2] for team in FOCUS},
            critical={team: critical_r(data[team]["linhas"]) for team in FOCUS},
            default=[TECHNIQUES[key]["name"] for key in DEFAULT], samples=SAMPLES,
            window=WINDOW, windows={team: window_scan(team, target) for team in FOCUS},
            descriptions=descriptions(), number=number,
        )

    return bp
