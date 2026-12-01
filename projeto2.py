from flask import Blueprint, render_template, request

from analysis import cluster_charts as cc
from analysis.charts import VARIABLE_NAMES
from analysis.clustering import (INIT, K_VALUES, N_INIT, distances_to_centroids, highlights, init_variation,
                                 lloyd_history, name_clusters, profile, run_kmeans)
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


def create_blueprint(df):
    bp = Blueprint("projeto2", __name__, url_prefix="/projeto2")

    matrices = {scope: game_matrix(df, teams) for scope, teams in SCOPES.items()}
    scaled = {scope: scale(X) for scope, X in matrices.items()}
    results = {scope: {k: run_kmeans(Xs, k) for k in K_VALUES} for scope, Xs in scaled.items()}

    @bp.route("/")
    def inicio():
        return render_template("projeto2/inicio.html", main=GROUP_TEAMS, variables=VARIABLES, rows=len(df))

    @bp.route("/kmeans")
    def kmeans():
        scope = request.args.get("escopo")
        if scope not in SCOPES:
            scope = "ambos"
        k = request.args.get("k", type=int)
        if k not in K_VALUES:
            k = K_VALUES[-1]
        variable = request.args.get("variavel")
        if variable not in VARIABLES:
            variable = VARIABLES[0]

        Xs = scaled[scope]
        result = results[scope][k]
        labels = result["labels"]
        names = name_clusters(Xs, labels)
        best = max(K_VALUES, key=lambda value: results[scope][value]["silhouette"])

        games = df.loc[labels.index, ["data_jogo", "confronto"] + VARIABLES]
        games_by_cluster = {
            cluster: games[labels == cluster].sort_values("data_jogo").to_dict("records")
            for cluster in sorted(names)
        }

        charts = to_html({
            "pca": cc.pca_scatter(df, labels, names),
            "scatter": cc.scatter(df, labels, names),
            "box": cc.cluster_boxplot(df, labels, names, variable),
            "radar": cc.radar(df, labels, names),
            "hist": cc.cluster_histogram(df, labels, names, variable),
            "season": cc.season_line(df, labels, names),
            "counts": cc.cluster_counts(labels, names),
            "k": cc.k_comparison(results[scope]),
        })

        return render_template(
            "projeto2/kmeans.html",
            scopes=SCOPE_NAMES, scope=scope, k_values=K_VALUES, k=k, variable=variable,
            variable_names=VARIABLE_NAMES, colors=cc.CLUSTER_COLORS,
            result=result, names=names, marks=highlights(Xs, labels),
            profile=profile(matrices[scope], labels), games=games_by_cluster,
            all_results=results[scope], best=best, charts=charts, number=number,
        )

    @bp.route("/teoria/kmeans")
    def teoria_kmeans():
        Xs = scaled[THEORY_SCOPE]
        result = results[THEORY_SCOPE][THEORY_K]
        labels = result["labels"]
        names = name_clusters(Xs, labels)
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
