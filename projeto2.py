import numpy as np
import pandas as pd
from flask import Blueprint, abort, redirect, render_template, request, url_for

from analysis import cluster_charts as cc
from analysis.charts import VARIABLE_NAMES
from analysis.clustering import (ALGORITHMS, COMPARISON_EPS, COVARIANCE_TYPE, EPS_VALUES, INIT, K_VALUES,
                                 LEAGUE_ALGORITHMS, LEAGUE_MIN_SAMPLES, LEAGUE_N_NEIGHBORS, MIN_SAMPLES, N_INIT,
                                 N_NEIGHBORS, NOISE, TIE_MARGIN, agreement, biggest_jump, dbscan_roles,
                                 distances_to_centroids, em_history, gmm_criteria, gmm_model, gmm_parameters,
                                 highlights, init_variation, k_distances, labels_at, linkage_comparison, lloyd_history,
                                 merge_history, name_clusters, profile, recommend, spectral_graph, uses_k)
from analysis.features import game_matrix, scale, team_matrix
from analysis.formatting import number
from analysis.league import (DEFENSE, OFFENSE, STRONG, atypical, closest_pairs, monthly_clusters, monthly_means,
                             offensive_groups, rebounders, similar_teams, stability, styles)
from config import GROUP_TEAMS, VARIABLES

SCOPES = {
    "cle": [GROUP_TEAMS[0]],
    "nyk": [GROUP_TEAMS[1]],
    "ambos": GROUP_TEAMS,
}
SCOPE_NAMES = {
    "cle": GROUP_TEAMS[0],
    "nyk": GROUP_TEAMS[1],
    "ambos": " + ".join(GROUP_TEAMS),
}
LEAGUE = "liga"
LEAGUE_NAME = "Liga (30 times)"
NAMES = {**SCOPE_NAMES, LEAGUE: LEAGUE_NAME}
THEORY_SCOPE = "ambos"
THEORY_K = 4
CONVERGENCE_SEEDS = [0, 1, 2]
THEORY_EPS = EPS_VALUES[0]
ROLES = ["central", "borda", "ruído"]
DEGENERATE_GAMES = 3


def to_html(figures):
    return {
        key: fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
        for i, (key, fig) in enumerate(figures.items())
    }


def chosen_scope():
    scope = request.args.get("escopo")
    return scope if scope in SCOPES else "ambos"


def create_blueprint(df):
    bp = Blueprint("projeto2", __name__, url_prefix="/projeto2")

    matrices = {scope: game_matrix(df, teams) for scope, teams in SCOPES.items()}
    matrices[LEAGUE] = team_matrix(df)
    scaled = {scope: scale(X) for scope, X in matrices.items()}
    specs = {scope: LEAGUE_ALGORITHMS if scope == LEAGUE else ALGORITHMS for scope in scaled}
    results = {
        algo: {scope: {o: specs[scope][algo]["run"](Xs, o) for o in spec["options"]} for scope, Xs in scaled.items()}
        for algo, spec in ALGORITHMS.items()
    }
    months = monthly_means(df)
    teams = list(matrices[LEAGUE].index)
    criteria = {}

    def setting(scope):
        if scope == LEAGUE:
            return dict(league=True, unit=cc.TEAM_UNIT, base="/projeto2/liga", table=matrices[LEAGUE],
                        min_samples=LEAGUE_MIN_SAMPLES, n_neighbors=LEAGUE_N_NEIGHBORS)
        return dict(league=False, unit=cc.GAME_UNIT, base="/projeto2", table=df, min_samples=MIN_SAMPLES,
                    n_neighbors=N_NEIGHBORS)

    def extra_figures(algo, scope, option, unit, min_samples):
        Xs = scaled[scope]
        if algo == "hierarquico":
            return {"dendrogram": cc.dendrogram(Xs, option, unit)}
        if algo == "dbscan":
            return {"k_distance": cc.k_distance(k_distances(Xs, min_samples), EPS_VALUES, min_samples, unit)}
        if algo == "gmm":
            if scope not in criteria:
                criteria[scope] = gmm_criteria(Xs)
            return {"gmm_criteria": cc.gmm_criteria_chart(criteria[scope], COVARIANCE_TYPE)}
        return {}

    def season(scope, labels):
        if scope != LEAGUE:
            return df.loc[labels.index, "data_jogo"].dt.to_period("M"), labels, None
        monthly = monthly_clusters(matrices[LEAGUE], scaled[LEAGUE], labels, months)
        month = pd.Series(monthly.index.get_level_values("mes"), index=monthly.index)
        return month, monthly, monthly

    def cluster_rows(scope, labels):
        if scope == LEAGUE:
            table = matrices[LEAGUE].reset_index()
            table.index = table["time"].to_numpy()
            order = "time"
        else:
            table = df.loc[labels.index, ["data_jogo", "confronto"] + VARIABLES]
            order = "data_jogo"
        return {cluster: table[labels == cluster].sort_values(order).to_dict("records")
                for cluster in sorted(labels.unique())}

    def team_card(team, labels, monthly):
        Xs = scaled[LEAGUE]
        similar = similar_teams(Xs, team)
        return {
            "name": team,
            "cluster": int(labels[team]),
            "similar": [{"time": t, "distancia": d, "cluster": int(labels[t])} for t, d in similar.items()],
            "months": [(p, int(c)) for p, c in monthly.loc[team].items()],
        }

    def algorithm_page(algo, scope):
        if algo not in ALGORITHMS:
            abort(404)
        spec = ALGORITHMS[algo]
        place = setting(scope)
        unit = place["unit"]
        value = request.args.get("opcao", type=float)
        option = next((o for o in spec["options"] if o == value), spec["options"][-1])
        variable = request.args.get("variavel")
        if variable not in VARIABLES:
            variable = VARIABLES[0]
        team = request.args.get("time")
        if team not in teams:
            team = GROUP_TEAMS[0]

        Xs = scaled[scope]
        table = place["table"]
        by_option = results[algo][scope]
        result = by_option[option]
        labels = result["labels"]
        marks = highlights(Xs, labels)
        names = name_clusters(Xs, labels, marks)
        valid = [o for o in spec["options"] if by_option[o]["silhouette"] is not None]
        best = max(valid, key=lambda o: by_option[o]["silhouette"]) if valid else None
        month, month_labels, monthly = season(scope, labels)

        charts = to_html({
            **extra_figures(algo, scope, option, unit, place["min_samples"]),
            "pca": cc.pca_scatter(table, Xs, labels, names, unit),
            "scatter": cc.scatter(table, labels, names, unit=unit),
            "box": cc.cluster_boxplot(table, labels, names, variable, unit),
            "radar": cc.radar(Xs, labels, names),
            "hist": cc.cluster_histogram(table, labels, names, variable, unit),
            "season": cc.season_line(month, month_labels, names, unit),
            "counts": cc.cluster_counts(labels, names, unit),
            "k": cc.k_comparison(by_option, best, spec["option"], spec["second"], unit),
        })

        return render_template(
            "projeto2/algoritmo.html",
            algo=algo, algorithms=ALGORITHMS, spec=spec, **place,
            scopes=SCOPE_NAMES, scope=scope, scope_name=NAMES[scope], option=option, variable=variable,
            option_label=cc.option_label, variable_names=VARIABLE_NAMES,
            color=cc.cluster_color, short=cc.short_label, noise=NOISE,
            result=result, names=names, marks=marks,
            profile=profile(matrices[scope], labels), games=cluster_rows(scope, labels),
            all_results=by_option, best=best, charts=charts, number=number,
            linkages=linkage_comparison(Xs, option) if algo == "hierarquico" else None,
            eps_values=EPS_VALUES, n_variables=len(VARIABLES), teams=teams, team=team,
            card=team_card(team, labels, monthly) if monthly is not None else None,
            steady=stability(monthly, labels) if monthly is not None else None,
            month_name=lambda p: f"{cc.MONTH_ABBREVIATIONS[p.month - 1]}/{p.year}",
        )

    def comparison_page(scope):
        place = setting(scope)
        by_algo = {algo: results[algo][scope] for algo in ALGORITHMS}
        ranking = recommend(by_algo)
        choice = ranking[0] if ranking else None
        default_k = choice["option"] if choice and uses_k(choice["algo"]) else K_VALUES[0]
        k = request.args.get("k", type=int)
        if k not in K_VALUES:
            k = default_k
        matrix = agreement(labels_at(by_algo, k))
        dbscan_clusters = max(r["n_clusters"] for r in by_algo["dbscan"].values())

        charts = to_html({
            "silhouette": cc.silhouette_heatmap(by_algo, (choice["algo"], choice["option"]) if choice else None),
            "agreement": cc.agreement_heatmap(matrix, k),
        })

        return render_template(
            "projeto2/comparacao.html",
            algorithms=ALGORITHMS, scopes=SCOPE_NAMES, scope=scope, scope_name=NAMES[scope], k=k,
            k_values=K_VALUES, by_algo=by_algo, ranking=ranking, choice=choice, matrix=matrix, uses_k=uses_k,
            comparison_eps=COMPARISON_EPS, tie_margin=TIE_MARGIN, dbscan_clusters=dbscan_clusters,
            option_label=cc.option_label, charts=charts, number=number, **place,
        )

    @bp.route("/")
    def inicio():
        return render_template("projeto2/inicio.html", main=GROUP_TEAMS, variables=VARIABLES,
                               rows_group=len(matrices["ambos"]), teams=len(teams), algorithms=ALGORITHMS)

    @bp.route("/kmeans")
    def kmeans():
        return redirect(url_for("projeto2.algoritmo", algo="kmeans", **request.args))

    @bp.route("/algoritmo/<algo>")
    def algoritmo(algo):
        return algorithm_page(algo, chosen_scope())

    @bp.route("/comparacao")
    def comparacao():
        return comparison_page(chosen_scope())

    @bp.route("/liga/algoritmo/<algo>")
    def liga_algoritmo(algo):
        return algorithm_page(algo, LEAGUE)

    @bp.route("/liga/comparacao")
    def liga_comparacao():
        return comparison_page(LEAGUE)

    @bp.route("/liga/")
    def liga():
        X = matrices[LEAGUE]
        Xs = scaled[LEAGUE]
        by_algo = {algo: results[algo][LEAGUE] for algo in ALGORITHMS}
        ranking = recommend(by_algo)
        choice = ranking[0]
        default_k = choice["option"] if uses_k(choice["algo"]) else K_VALUES[0]
        k = request.args.get("k", type=int)
        if k not in K_VALUES:
            k = default_k
        result = results["kmeans"][LEAGUE][k]
        labels = result["labels"]
        marks = highlights(Xs, labels)
        names = name_clusters(Xs, labels, marks)
        members = {cluster: sorted(labels[labels == cluster].index) for cluster in sorted(labels.unique())}
        noise = results["dbscan"][LEAGUE][COMPARISON_EPS]["labels"]
        matrix = agreement(labels_at(by_algo, k))
        others = matrix.drop(index="dbscan", columns="dbscan").to_numpy()
        pairs_ari = others[np.triu_indices_from(others, 1)]
        monthly = monthly_clusters(X, Xs, labels, months)
        top = X["pontos"].nlargest(5).index
        wins = df.groupby("time")["vitoria"].mean() * 100

        charts = to_html({
            "points": cc.scatter(X, labels, names, unit=cc.TEAM_UNIT),
            "rebounds": cc.scatter(X, labels, names, x="rebotes", y="pontos", unit=cc.TEAM_UNIT),
        })

        return render_template(
            "projeto2/liga.html",
            algorithms=ALGORITHMS, k=k, k_values=K_VALUES, default_k=default_k, choice=choice, result=result,
            names=names, marks=marks, members=members, pairs=closest_pairs(Xs), offense=offensive_groups(X, k),
            offense_vars=OFFENSE, defense_vars=DEFENSE, strong=STRONG,
            r_assists=X["pontos"].corr(X["assistencias"]), r_rebounds=X["pontos"].corr(X["rebotes"]),
            top=[{"time": t, "pontos": X.loc[t, "pontos"], "assistencias": X.loc[t, "assistencias"],
                  "posicao": int(X["assistencias"].rank(ascending=False)[t])} for t in top],
            rebounders=[{"time": t, "rebotes": X.loc[t, "rebotes"], "pontos": X.loc[t, "pontos"],
                         "z_reb": z.rebotes, "z_pts": z.pontos} for t, z in rebounders(Xs).iterrows()],
            styles=styles(Xs, labels), atypical=atypical(Xs, noise), comparison_eps=COMPARISON_EPS,
            ari_min=pairs_ari.min(), ari_max=pairs_ari.max(), steady=stability(monthly, labels),
            wins=wins.groupby(labels).mean(), r_wins=wins.corr(X["pontos"]), group=GROUP_TEAMS, group_clusters={t: int(labels[t]) for t in GROUP_TEAMS},
            variable_names=VARIABLE_NAMES, color=cc.cluster_color, short=cc.short_label,
            option_label=cc.option_label, charts=charts, number=number,
        )

    def game_text(game):
        row = df.loc[game]
        return f"{row.confronto} ({row.data_jogo:%d/%m/%Y})"

    def cluster_names(algo):
        Xs = scaled[THEORY_SCOPE]
        labels = results[algo][THEORY_SCOPE][THEORY_K]["labels"]
        return labels, name_clusters(Xs, labels, highlights(Xs, labels))

    def kmeans_theory(Xs):
        result = results["kmeans"][THEORY_SCOPE][THEORY_K]
        labels, names = cluster_names("kmeans")
        game = Xs.index[0]
        variation = init_variation(Xs, THEORY_K)
        histories = {seed: lloyd_history(Xs, THEORY_K, seed) for seed in CONVERGENCE_SEEDS}
        context = dict(
            n_init=N_INIT, init=INIT, names=names, game=df.loc[game], z=Xs.loc[game],
            centroids=result["centroids"], distances=distances_to_centroids(Xs, result["centroids"], game),
            assigned=int(labels.loc[game]), histories=histories,
            variation=variation.groupby("init")["inercia"].agg(["min", "max", "mean"]), best_inertia=result["inertia"],
        )
        figures = {
            "convergence": cc.convergence_lines(
                histories, "Convergência do K-Means: inércia a cada iteração (início aleatório, 3 sementes)",
                "Inércia", "Iteração (atribuição + recálculo)", "Inércia / WCSS (soma das distâncias² em z)"),
            "init": cc.init_strip(variation, result["inertia"]),
        }
        return context, figures

    def hierarquico_theory(Xs):
        merges = merge_history(Xs)
        n = len(Xs)

        def member(i):
            return game_text(Xs.index[i]) if i < n else f"grupo do passo {i - n + 1}"

        first = [
            {"passo": i + 1, "a": member(row.a), "b": member(row.b), "altura": row.altura, "tamanho": row.tamanho}
            for i, row in enumerate(merges.head(3).itertuples())
        ]
        jump = biggest_jump(merges)
        silhouettes = results["hierarquico"][THEORY_SCOPE]
        best_k = max(silhouettes, key=lambda k: silhouettes[k]["silhouette"])
        context = dict(merges=merges, first=first, last=merges.tail(6), jump=jump, silhouettes=silhouettes,
                       best_k=best_k)
        return context, {"heights": cc.merge_heights(merges, jump)}

    def dbscan_theory(Xs):
        tables = {eps: dbscan_roles(Xs, eps) for eps in EPS_VALUES}
        summary = [
            {"eps": eps, "papeis": table["papel"].value_counts().reindex(ROLES, fill_value=0),
             "clusters": table.loc[table["cluster"] != NOISE, "cluster"].nunique(),
             "mediana": table["vizinhos"].median()}
            for eps, table in tables.items()
        ]
        roles = tables[THEORY_EPS]
        examples = []
        for role in ROLES:
            rows = roles[roles["papel"] == role]
            game = rows["vizinhos"].idxmin() if role == "ruído" else rows["vizinhos"].idxmax()
            examples.append({"papel": role, "jogo": game_text(game), "vizinhos": rows.loc[game, "vizinhos"]})
        context = dict(eps=THEORY_EPS, min_samples=MIN_SAMPLES, summary=summary, examples=examples, roles=ROLES)
        return context, {}

    def gmm_theory(Xs):
        model = gmm_model(Xs, THEORY_K)
        labels, names = cluster_names("gmm")
        proba = model.predict_proba(Xs)
        uncertain = Xs.index[proba.max(axis=1).argmin()]
        runs = {seed: em_history(Xs, THEORY_K, seed) for seed in CONVERGENCE_SEEDS}
        n, d = Xs.shape
        context = dict(
            covariance=COVARIANCE_TYPE, n_init=N_INIT, names=names, weights=model.weights_,
            variances=model.covariances_, sizes=labels.value_counts().sort_index(),
            uncertain=game_text(uncertain), uncertain_proba=proba[Xs.index.get_loc(uncertain)],
            loglik=model.score(Xs) * n, n_params=gmm_parameters(THEORY_K, d), d=d,
            bic=model.bic(Xs), aic=model.aic(Xs), runs=runs, degenerate=DEGENERATE_GAMES, ln_n=np.log(n),
            collapsed=[seed for seed, run in runs.items() if run["weights"].min() * n < DEGENERATE_GAMES],
        )
        figures = {
            "em": cc.convergence_lines(
                {seed: run["history"] for seed, run in runs.items()},
                "Convergência do EM: log-verossimilhança a cada iteração (início aleatório, 3 sementes)",
                "Log-verossimilhança", "Iteração (passo E + passo M)", "Log-verossimilhança (maior = melhor)",
                dtick=None),
        }
        return context, figures

    def espectral_theory(Xs):
        graph = spectral_graph(Xs)
        context = dict(graph=graph, n_neighbors=N_NEIGHBORS)
        return context, {"eigen": cc.eigenvalue_bars(graph)}

    theories = {
        "kmeans": kmeans_theory,
        "hierarquico": hierarquico_theory,
        "dbscan": dbscan_theory,
        "gmm": gmm_theory,
        "espectral": espectral_theory,
    }

    @bp.route("/teoria/<algo>")
    def teoria(algo):
        if algo not in theories:
            abort(404)
        Xs = scaled[THEORY_SCOPE]
        context, figures = theories[algo](Xs)
        return render_template(
            f"projeto2/teoria_{algo}.html",
            algo=algo, algorithms=ALGORITHMS, scope_name=SCOPE_NAMES[THEORY_SCOPE], k=THEORY_K, rows=len(Xs),
            variable_names=VARIABLE_NAMES, colors=cc.CLUSTER_COLORS, charts=to_html(figures), number=number,
            **context,
        )

    return bp
