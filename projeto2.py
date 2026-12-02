from flask import Blueprint, abort, redirect, render_template, request, url_for

from analysis import cluster_charts as cc
from analysis.charts import VARIABLE_NAMES
from analysis.clustering import (ALGORITHMS, COMPARISON_EPS, COVARIANCE_TYPE, EPS_VALUES, INIT, K_VALUES, MIN_SAMPLES,
                                 N_INIT, NOISE, TIE_MARGIN, agreement, distances_to_centroids, gmm_criteria,
                                 highlights, init_variation, k_distances, labels_at, linkage_comparison, lloyd_history,
                                 name_clusters, profile, recommend, uses_k)
from analysis.features import game_matrix, scale
from analysis.formatting import number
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
THEORY_SCOPE = "ambos"
THEORY_K = 4
CONVERGENCE_SEEDS = [0, 1, 2]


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
    scaled = {scope: scale(X) for scope, X in matrices.items()}
    results = {
        algo: {scope: {o: spec["run"](Xs, o) for o in spec["options"]} for scope, Xs in scaled.items()}
        for algo, spec in ALGORITHMS.items()
    }
    criteria = {}

    def extra_figures(algo, scope, option):
        Xs = scaled[scope]
        if algo == "hierarquico":
            return {"dendrogram": cc.dendrogram(Xs, option)}
        if algo == "dbscan":
            return {"k_distance": cc.k_distance(k_distances(Xs))}
        if algo == "gmm":
            if scope not in criteria:
                criteria[scope] = gmm_criteria(Xs)
            return {"gmm_criteria": cc.gmm_criteria_chart(criteria[scope], COVARIANCE_TYPE)}
        return {}

    @bp.route("/")
    def inicio():
        return render_template("projeto2/inicio.html", main=GROUP_TEAMS, variables=VARIABLES, rows=len(df),
                               algorithms=ALGORITHMS)

    @bp.route("/kmeans")
    def kmeans():
        return redirect(url_for("projeto2.algoritmo", algo="kmeans", **request.args))

    @bp.route("/algoritmo/<algo>")
    def algoritmo(algo):
        if algo not in ALGORITHMS:
            abort(404)
        spec = ALGORITHMS[algo]
        scope = chosen_scope()
        value = request.args.get("opcao", type=float)
        option = next((o for o in spec["options"] if o == value), spec["options"][-1])
        variable = request.args.get("variavel")
        if variable not in VARIABLES:
            variable = VARIABLES[0]

        Xs = scaled[scope]
        by_option = results[algo][scope]
        result = by_option[option]
        labels = result["labels"]
        marks = highlights(Xs, labels)
        names = name_clusters(Xs, labels, marks)
        valid = [o for o in spec["options"] if by_option[o]["silhouette"] is not None]
        best = max(valid, key=lambda o: by_option[o]["silhouette"]) if valid else None

        games = df.loc[labels.index, ["data_jogo", "confronto"] + VARIABLES]
        games_by_cluster = {
            cluster: games[labels == cluster].sort_values("data_jogo").to_dict("records")
            for cluster in sorted(names)
        }

        charts = to_html({
            **extra_figures(algo, scope, option),
            "pca": cc.pca_scatter(df, Xs, labels, names),
            "scatter": cc.scatter(df, labels, names),
            "box": cc.cluster_boxplot(df, labels, names, variable),
            "radar": cc.radar(Xs, labels, names),
            "hist": cc.cluster_histogram(df, labels, names, variable),
            "season": cc.season_line(df, labels, names),
            "counts": cc.cluster_counts(labels, names),
            "k": cc.k_comparison(by_option, best, spec["option"], spec["second"]),
        })

        return render_template(
            "projeto2/algoritmo.html",
            algo=algo, algorithms=ALGORITHMS, spec=spec,
            scopes=SCOPE_NAMES, scope=scope, option=option, variable=variable,
            option_label=cc.option_label, variable_names=VARIABLE_NAMES,
            color=cc.cluster_color, short=cc.short_label, noise=NOISE,
            result=result, names=names, marks=marks,
            profile=profile(matrices[scope], labels), games=games_by_cluster,
            all_results=by_option, best=best, charts=charts, number=number,
            linkages=linkage_comparison(Xs, option) if algo == "hierarquico" else None,
            eps_values=EPS_VALUES, min_samples=MIN_SAMPLES, n_variables=len(VARIABLES),
        )

    @bp.route("/comparacao")
    def comparacao():
        scope = chosen_scope()
        by_algo = {algo: results[algo][scope] for algo in ALGORITHMS}
        ranking = recommend(by_algo)
        choice = ranking[0] if ranking else None
        default_k = choice["option"] if choice and uses_k(choice["algo"]) else K_VALUES[0]
        k = request.args.get("k", type=int)
        if k not in K_VALUES:
            k = default_k
        matrix = agreement(labels_at(by_algo, k))

        charts = to_html({
            "silhouette": cc.silhouette_heatmap(by_algo, (choice["algo"], choice["option"]) if choice else None),
            "agreement": cc.agreement_heatmap(matrix, k),
        })

        return render_template(
            "projeto2/comparacao.html",
            algorithms=ALGORITHMS, scopes=SCOPE_NAMES, scope=scope, k=k, k_values=K_VALUES,
            by_algo=by_algo, ranking=ranking, choice=choice, matrix=matrix, uses_k=uses_k,
            comparison_eps=COMPARISON_EPS, tie_margin=TIE_MARGIN,
            option_label=cc.option_label, charts=charts, number=number,
        )

    @bp.route("/teoria/kmeans")
    def teoria_kmeans():
        Xs = scaled[THEORY_SCOPE]
        result = results["kmeans"][THEORY_SCOPE][THEORY_K]
        labels = result["labels"]
        names = name_clusters(Xs, labels, highlights(Xs, labels))
        game = Xs.index[0]
        distances = distances_to_centroids(Xs, result["centroids"], game)
        variation = init_variation(Xs, THEORY_K)
        histories = {seed: lloyd_history(Xs, THEORY_K, seed) for seed in CONVERGENCE_SEEDS}

        charts = to_html({
            "convergence": cc.convergence_lines(histories),
            "init": cc.init_strip(variation, result["inertia"]),
        })

        return render_template(
            "projeto2/teoria_kmeans.html",
            scope_name=SCOPE_NAMES[THEORY_SCOPE], k=THEORY_K, rows=len(Xs), n_init=N_INIT, init=INIT,
            variable_names=VARIABLE_NAMES, colors=cc.CLUSTER_COLORS, names=names,
            game=df.loc[game], z=Xs.loc[game], centroids=result["centroids"], distances=distances,
            assigned=int(labels.loc[game]), histories=histories,
            variation=variation.groupby("init")["inercia"].agg(["min", "max", "mean"]),
            best_inertia=result["inertia"], charts=charts, number=number,
        )

    return bp
