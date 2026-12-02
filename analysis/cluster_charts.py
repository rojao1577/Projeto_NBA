import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram
from scipy.cluster.hierarchy import linkage as scipy_linkage

from analysis.charts import INK, MONTH_ABBREVIATIONS, VARIABLE_NAMES
from analysis.clustering import (ALGORITHMS, COMPARISON_EPS, EPS_VALUES, K_VALUES, LINKAGE, MIN_SAMPLES, NOISE,
                                 NOISE_NAME, uses_k)
from analysis.formatting import number
from config import VARIABLES

CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
NOISE_COLOR = "#8a8984"
LAYOUT = dict(template="plotly_white", separators=",.")
HEAT_SCALE = [[0, "#f4f8fd"], [1, CLUSTER_COLORS[0]]]
GAME_UNIT = {
    "one": "partida", "plural": "partidas", "article": "as", "of": "das partidas", "count": "jogos",
    "value": "quantidade por jogo", "y": "%{y}",
    "season": "participação de cada cluster nos jogos do mês", "share": "Jogos do mês no cluster (%)",
    "order": "Partidas, da mais cercada para a mais isolada",
}
TEAM_UNIT = {
    "one": "time", "plural": "times", "article": "os", "of": "dos times", "count": "times",
    "value": "média por jogo", "y": "%{y:.2f}",
    "season": "% dos times em cada cluster pela média do mês", "share": "Times no cluster pela média do mês (%)",
    "order": "Times, do mais cercado para o mais isolado",
}


def cluster_color(cluster):
    return NOISE_COLOR if cluster == NOISE else CLUSTER_COLORS[cluster % len(CLUSTER_COLORS)]


def short_label(cluster):
    return NOISE_NAME if cluster == NOISE else f"Cluster {cluster + 1}"


def cluster_label(cluster, names):
    return NOISE_NAME if cluster == NOISE else f"{short_label(cluster)} · {names[cluster]}"


def option_label(option, value):
    return f"{option} = {value if isinstance(value, int) else number(value)}"


def _clusters(labels):
    return sorted(int(c) for c in labels.unique())


def _games(df, labels):
    return df.loc[labels.index]


def _hover(games):
    if "data_jogo" not in games:
        return pd.Series(games.index, index=games.index)
    texts = [f"{d:%d/%m/%Y} · {t} × {a}" for d, t, a in zip(games["data_jogo"], games["time"], games["adversario"])]
    return pd.Series(texts, index=games.index)


def _value(value):
    return str(int(value)) if float(value).is_integer() else number(value)


def _legend(y=-0.2):
    return dict(orientation="h", y=y, x=0, xanchor="left")


def pca_scatter(df, Xs, labels, names, unit=GAME_UNIT):
    games = _games(df, labels)
    pca = PCA(n_components=2)
    points = pd.DataFrame(pca.fit_transform(Xs), index=Xs.index)
    ratio = pca.explained_variance_ratio_ * 100
    hover = _hover(games)
    fig = go.Figure()
    for cluster in _clusters(labels):
        rows = labels == cluster
        p = points[rows]
        fig.add_trace(go.Scatter(
            x=p[0], y=p[1], mode="markers", name=cluster_label(cluster, names),
            marker=dict(size=9, color=cluster_color(cluster), opacity=0.85, line=dict(color="white", width=1)),
            hovertext=list(hover[rows]), hoverinfo="text",
        ))
        if cluster == NOISE:
            continue
        fig.add_trace(go.Scatter(
            x=[p[0].mean()], y=[p[1].mean()], mode="markers", name="Centro do cluster", legendgroup="centroide",
            showlegend=cluster == 0, legendrank=1001,
            marker=dict(symbol="x", size=16, color=cluster_color(cluster), line=dict(color=INK, width=2)),
            hovertext=f"Centro do {cluster_label(cluster, names)}", hoverinfo="text",
        ))
    fig.update_layout(
        title=f"Dispersão {unit['of']} nos 2 componentes principais ({number(ratio.sum())}% da variância das 7 variáveis)",
        xaxis_title=f"Componente principal 1 ({number(ratio[0])}% da variância, em z)",
        yaxis_title=f"Componente principal 2 ({number(ratio[1])}% da variância, em z)",
        height=580, legend=_legend(-0.22), **LAYOUT,
    )
    return fig


def scatter(df, labels, names, x="pontos", y="assistencias", unit=GAME_UNIT):
    games = _games(df, labels)
    hover = _hover(games)
    fig = go.Figure()
    for cluster in _clusters(labels):
        rows = labels == cluster
        g = games[rows]
        fig.add_trace(go.Scatter(
            x=g[x], y=g[y], mode="markers", name=cluster_label(cluster, names),
            marker=dict(size=9, color=cluster_color(cluster), opacity=0.85, line=dict(color="white", width=1)),
            hovertext=[f"{h}<br>{VARIABLE_NAMES[x]}: {_value(a)}<br>{VARIABLE_NAMES[y]}: {_value(b)}"
                       for h, a, b in zip(hover[rows], g[x], g[y])],
            hoverinfo="text",
        ))
    fig.update_layout(
        title=f"Dispersão — {VARIABLE_NAMES[x]} × {VARIABLE_NAMES[y]} por {unit['one']}",
        xaxis_title=f"{VARIABLE_NAMES[x]} ({unit['value']})",
        yaxis_title=f"{VARIABLE_NAMES[y]} ({unit['value']})",
        height=560, legend=_legend(-0.22), **LAYOUT,
    )
    return fig


def cluster_boxplot(df, labels, names, col, unit=GAME_UNIT):
    games = _games(df, labels)
    hover = _hover(games)
    fig = go.Figure()
    for cluster in _clusters(labels):
        rows = labels == cluster
        fig.add_trace(go.Box(
            y=games.loc[rows, col], name=short_label(cluster), legendgroup=str(cluster),
            boxmean="sd", quartilemethod="linear", boxpoints="outliers",
            marker=dict(color=cluster_color(cluster), size=8),
            line=dict(color=cluster_color(cluster), width=2),
            text=list(hover[rows]),
            hovertemplate="%{text}<br>" + unit["y"] + "<extra>" + short_label(cluster) + "</extra>",
        ))
    fig.update_layout(
        title=f"Boxplot por cluster — {VARIABLE_NAMES[col]} ({unit['value']}) "
              "(linha tracejada = média, losango = ± 1 desvio padrão)",
        xaxis_title="Cluster",
        yaxis_title=f"{VARIABLE_NAMES[col]} ({unit['value']})",
        height=540, showlegend=False, **LAYOUT,
    )
    return fig


def radar(Xs, labels, names):
    z = Xs.groupby(labels).mean()
    theta = [VARIABLE_NAMES[c] for c in VARIABLES] + [VARIABLE_NAMES[VARIABLES[0]]]
    fig = go.Figure()
    for cluster in _clusters(labels):
        values = list(z.loc[cluster]) + [z.loc[cluster].iloc[0]]
        fig.add_trace(go.Scatterpolar(
            r=values, theta=theta, name=cluster_label(cluster, names), fill="toself",
            line=dict(color=cluster_color(cluster), width=2), opacity=0.75,
            hovertemplate="%{theta}: %{r:.2f} desvios da média<extra></extra>",
        ))
    fig.update_layout(
        title="Radar — perfil médio de cada cluster (z-score: 0 = média do recorte)",
        polar=dict(radialaxis=dict(title=dict(text="z"), gridcolor="#e5e5e5")),
        height=600, legend=_legend(-0.12), **LAYOUT,
    )
    return fig


def cluster_histogram(df, labels, names, col, unit=GAME_UNIT):
    games = _games(df, labels)
    s = games[col]
    q1, q3 = s.quantile([0.25, 0.75])
    raw = 2 * (q3 - q1) / len(s) ** (1 / 3)
    whole = (s == s.round()).all()
    width = max(1, round(raw)) if whole else max(0.1, round(raw, 1))
    start = s.min() - width / 2 if whole else s.min()
    fig = go.Figure()
    for cluster in _clusters(labels):
        fig.add_trace(go.Histogram(
            x=s[labels == cluster], name=cluster_label(cluster, names),
            xbins=dict(start=start, end=s.max() + width, size=width),
            marker=dict(color=cluster_color(cluster), line=dict(color="white", width=1)),
            hovertemplate=f"{short_label(cluster)}<br>{VARIABLE_NAMES[col]}: %{{x}}<br>%{{y}} {unit['count']}<extra></extra>",
        ))
    fig.update_layout(
        title=f"Histograma — {VARIABLE_NAMES[col]} ({unit['value']}), empilhado por cluster (faixas de {_value(width)})",
        xaxis_title=f"{VARIABLE_NAMES[col]} ({unit['value']})",
        yaxis_title=f"Número de {unit['count']}",
        barmode="stack", bargap=0.05, height=500, legend=dict(_legend(-0.25), traceorder="normal"), **LAYOUT,
    )
    return fig


def season_line(month, labels, names, unit=GAME_UNIT):
    counts = pd.crosstab(month, labels)
    share = counts.div(counts.sum(axis=1), axis=0) * 100
    x = [f"{MONTH_ABBREVIATIONS[p.month - 1]}/{p.year}" for p in share.index]
    fig = go.Figure()
    for cluster in _clusters(labels):
        fig.add_trace(go.Scatter(
            x=x, y=share[cluster], mode="lines+markers", name=cluster_label(cluster, names),
            line=dict(color=cluster_color(cluster), width=2), marker=dict(size=8),
            customdata=list(zip(counts[cluster], counts.sum(axis=1))),
            hovertemplate=f"{short_label(cluster)}<br>%{{x}}: %{{y:.2f}}% "
                          f"(%{{customdata[0]}} de %{{customdata[1]}} {unit['count']})<extra></extra>",
        ))
    fig.update_layout(
        title=f"Evolução dos clusters ao longo da temporada ({unit['season']})",
        xaxis_title="Mês",
        yaxis=dict(title=unit["share"], range=[0, 100], ticksuffix="%"),
        height=500, legend=_legend(-0.25), **LAYOUT,
    )
    return fig


def cluster_counts(labels, names, unit=GAME_UNIT):
    clusters = _clusters(labels)
    counts = labels.value_counts().reindex(clusters)
    share = counts / counts.sum() * 100
    fig = go.Figure(go.Bar(
        x=[short_label(c) for c in clusters], y=counts.values,
        marker=dict(color=[cluster_color(c) for c in clusters], cornerradius=4),
        text=[f"{n} ({number(p)}%)" for n, p in zip(counts, share)], textposition="outside",
        hovertext=[f"{cluster_label(c, names)}<br>{n} {unit['count']} ({number(p)}%)" for c, n, p in zip(clusters, counts, share)],
        hoverinfo="text", showlegend=False,
    ))
    fig.update_layout(
        title=f"Quantidade de {unit['count']} por cluster (total: {counts.sum()} {unit['count']})",
        xaxis_title="Cluster",
        yaxis=dict(title=f"Número de {unit['count']}", range=[0, counts.max() * 1.18]),
        bargap=0.4, height=440, **LAYOUT,
    )
    return fig


SECOND_METRICS = {
    "inertia": ("Inércia / WCSS (menor = grupos mais compactos)", "Inércia (soma das distâncias² em z)"),
    "bic": ("BIC (menor = melhor ajuste)", "BIC"),
    "davies_bouldin": ("Davies-Bouldin (menor = grupos mais separados)", "Índice de Davies-Bouldin"),
    "n_noise": ("Ruído: {plural} sem cluster", "Número de {plural}"),
}


def _metric_text(value):
    if value is None:
        return "não definido"
    return number(value) if isinstance(value, float) else str(value)


def k_comparison(results, best, option="K", second="inertia", unit=GAME_UNIT):
    values = list(results)
    silhouettes = [results[v]["silhouette"] for v in values]
    seconds = [results[v][second] for v in values]
    valid = [s for s in silhouettes if s is not None]
    labels = [option_label(option, v) for v in values]
    second_title, second_axis = (text.format(plural=unit["plural"]) for text in SECOND_METRICS[second])
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["Silhouette Score (maior = grupos mais separados)", second_title])
    fig.add_trace(go.Bar(
        x=labels, y=[s or 0 for s in silhouettes], showlegend=False,
        marker=dict(color=[CLUSTER_COLORS[0] if v == best else "#b6d5f8" for v in values], cornerradius=4),
        text=[_metric_text(s) for s in silhouettes], textposition="outside",
        hovertext=[f"{l}: silhouette {_metric_text(s)}" for l, s in zip(labels, silhouettes)], hoverinfo="text",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=labels, y=seconds, mode="lines+markers+text", showlegend=False,
        line=dict(color=INK, width=2), marker=dict(size=9, color=INK),
        text=[_metric_text(x) for x in seconds], textposition="top center",
        hovertext=[f"{l}: {_metric_text(x)}" for l, x in zip(labels, seconds)], hoverinfo="text",
    ), row=1, col=2)
    finite = [x for x in seconds if x is not None]
    fig.update_xaxes(title_text="Número de clusters (K)" if option == "K" else "Raio da vizinhança (eps)")
    fig.update_yaxes(title_text="Silhouette (−1 a 1)", range=[0, (max(valid) if valid else 1) * 1.25], row=1, col=1)
    fig.update_yaxes(title_text=second_axis, range=[0, (max(finite) if finite else 1) * 1.15], row=1, col=2)
    highlight = f" (destaque: maior silhouette, {option_label(option, best)})" if best is not None else ""
    fig.update_layout(title=f"Comparação entre {', '.join(labels)}{highlight}", height=460, **LAYOUT)
    return fig


def dendrogram(Xs, k, unit=GAME_UNIT):
    Z = scipy_linkage(Xs, method=LINKAGE)
    tree = scipy_dendrogram(Z, no_plot=True)
    cut = (Z[-k, 2] + Z[-(k - 1), 2]) / 2
    fig = go.Figure()
    for xs, ys in zip(tree["icoord"], tree["dcoord"]):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=INK, width=1),
                                 hoverinfo="skip", showlegend=False))
    fig.add_hline(y=cut, line=dict(color=CLUSTER_COLORS[1], dash="dash", width=2),
                  annotation_text=f"corte para K = {k} (altura {number(cut)})", annotation_position="top right")
    fig.update_layout(
        title=f"Dendrograma (ligação {LINKAGE}): cada junção une os dois grupos mais parecidos",
        xaxis=dict(title=f"{unit['plural'].capitalize()} ({len(Xs)}, na ordem da árvore)", showticklabels=False),
        yaxis_title="Distância da junção (em z)",
        height=520, **LAYOUT,
    )
    if unit is TEAM_UNIT:
        fig.update_xaxes(showticklabels=True, tickangle=-60, tickvals=[5 + 10 * i for i in range(len(Xs))],
                         ticktext=[Xs.index[int(leaf)] for leaf in tree["ivl"]])
        fig.update_layout(height=640)
    return fig


def k_distance(distances, eps_values=EPS_VALUES, min_samples=MIN_SAMPLES, unit=GAME_UNIT):
    fig = go.Figure(go.Scatter(
        x=list(range(1, len(distances) + 1)), y=distances, mode="lines+markers",
        line=dict(color=CLUSTER_COLORS[0], width=2), marker=dict(size=5), showlegend=False,
        hovertemplate=unit["one"].capitalize() + " %{x}<br>Distância: %{y:.2f}<extra></extra>",
    ))
    for i, eps in enumerate(eps_values):
        fig.add_hline(y=eps, line=dict(color=INK, dash=["dot", "dash", "longdash"][i % 3], width=1.5),
                      annotation_text=f"eps = {number(eps)}", annotation_position="top left")
    fig.update_layout(
        title=f"Gráfico de k-distância: distância de cada {unit['one']} ao seu {min_samples}º vizinho mais próximo",
        xaxis_title=unit["order"],
        yaxis_title=f"Distância ao {min_samples}º vizinho (em z)",
        height=460, **LAYOUT,
    )
    return fig


def gmm_criteria_chart(table, chosen):
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["BIC (menor = melhor)", "AIC (menor = melhor)"])
    for i, (covariance, rows) in enumerate(table.groupby("covariance", sort=False)):
        for col, metric in enumerate(["bic", "aic"], start=1):
            fig.add_trace(go.Scatter(
                x=rows["k"], y=rows[metric], mode="lines+markers", name=covariance, legendgroup=covariance,
                showlegend=col == 1,
                line=dict(color=CLUSTER_COLORS[i], width=3 if covariance == chosen else 1.5),
                marker=dict(size=8 if covariance == chosen else 6),
                hovertemplate=f"{covariance}<br>K = %{{x}}<br>{metric.upper()}: %{{y:.2f}}<extra></extra>",
            ), row=1, col=col)
    fig.update_xaxes(title_text="Número de componentes (K)", dtick=1)
    fig.update_yaxes(title_text="Critério de informação")
    fig.update_layout(title=f"GMM: BIC e AIC por tipo de covariância (linha grossa = {chosen}, a escolhida)",
                      height=480, legend=dict(_legend(-0.25), title=dict(text="covariance_type ")), **LAYOUT)
    return fig


def convergence_lines(histories, title, metric, x_title, y_title, dtick=1):
    fig = go.Figure()
    for i, (seed, history) in enumerate(histories.items()):
        fig.add_trace(go.Scatter(
            x=list(range(1, len(history) + 1)), y=history, mode="lines+markers", name=f"Semente {seed}",
            line=dict(color=CLUSTER_COLORS[i % len(CLUSTER_COLORS)], width=2), marker=dict(size=7),
            hovertemplate=f"Semente {seed}<br>Iteração %{{x}}<br>{metric}: %{{y:.2f}}<extra></extra>",
        ))
    fig.update_layout(
        title=title,
        xaxis=dict(title=x_title, dtick=dtick),
        yaxis_title=y_title,
        height=480, legend=_legend(-0.25), **LAYOUT,
    )
    return fig


def init_strip(table, reference):
    names = {"random": "Aleatório (random)", "k-means++": "k-means++"}
    fig = go.Figure()
    for i, (init, name) in enumerate(names.items()):
        rows = table[table["init"] == init]
        fig.add_trace(go.Box(
            x=rows["inercia"], name=name, boxpoints="all", jitter=0.4, pointpos=0,
            marker=dict(color=CLUSTER_COLORS[i], size=9, opacity=0.8), line=dict(color=CLUSTER_COLORS[i]),
            fillcolor="rgba(0,0,0,0)", customdata=rows[["semente", "iteracoes"]],
            hovertemplate="Semente %{customdata[0]}<br>Inércia: %{x:.2f}<br>%{customdata[1]} iterações<extra></extra>",
        ))
    fig.add_vline(x=reference, line=dict(color=INK, dash="dash", width=2),
                  annotation_text=f"n_init = 10: {number(reference)}", annotation_position="top")
    fig.update_layout(
        title=f"Inércia final com 1 inicialização, {len(table) // 2} sementes por método",
        xaxis_title="Inércia / WCSS (menor = melhor)",
        yaxis_title="Inicialização",
        height=420, showlegend=False, **LAYOUT,
    )
    return fig


def silhouette_heatmap(results, best):
    algos = [a for a in results if uses_k(a)]
    z = [[results[a][k]["silhouette"] for k in K_VALUES] for a in algos]
    text = [[_metric_text(v) + (" ★" if (a, k) == best else "") for k, v in zip(K_VALUES, row)]
            for a, row in zip(algos, z)]
    fig = go.Figure(go.Heatmap(
        z=z, x=[option_label("K", k) for k in K_VALUES], y=[ALGORITHMS[a]["name"] for a in algos],
        colorscale=HEAT_SCALE, zmin=0, colorbar=dict(title="Silhouette"),
        text=text, texttemplate="%{text}", textfont=dict(size=14),
        hovertemplate="%{y}, %{x}<br>Silhouette: %{text}<extra></extra>",
    ))
    fig.update_layout(
        title="Silhouette Score por algoritmo e K (mais escuro = grupos mais separados; ★ = recomendado)",
        xaxis_title="Número de clusters (K)",
        yaxis=dict(title="Algoritmo", autorange="reversed"),
        height=420, **LAYOUT,
    )
    return fig


def agreement_heatmap(matrix, k):
    names = [ALGORITHMS[a]["name"] if uses_k(a) else f"{ALGORITHMS[a]['name']} (eps = {number(COMPARISON_EPS)})"
             for a in matrix.index]
    fig = go.Figure(go.Heatmap(
        z=matrix.values, x=names, y=names,
        colorscale=HEAT_SCALE, zmin=0, zmax=1, colorbar=dict(title="ARI"),
        text=[[number(v) for v in row] for row in matrix.values], texttemplate="%{text}", textfont=dict(size=14),
        hovertemplate="%{y} × %{x}<br>ARI: %{text}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Concordância entre os algoritmos com K = {k} (Adjusted Rand Index; 1 = mesmos grupos)",
        xaxis_title="Algoritmo",
        yaxis=dict(title="Algoritmo", autorange="reversed"),
        height=500, **LAYOUT,
    )
    return fig


def merge_heights(merges, jump, last=10):
    rows = merges.tail(last)
    groups = rows["grupos"] + 1
    biggest = jump["k"]
    fig = go.Figure(go.Bar(
        x=[f"{g} → {g - 1}" for g in groups], y=rows["altura"],
        marker=dict(color=[CLUSTER_COLORS[1] if g == biggest else "#b6d5f8" for g in groups], cornerradius=4),
        text=[number(h) for h in rows["altura"]], textposition="outside",
        hovertemplate="De %{x} grupos<br>Altura da junção: %{y:.2f}<extra></extra>", showlegend=False,
    ))
    fig.update_layout(
        title=f"Altura das últimas {last} junções (destaque: o maior salto, de {biggest} para {biggest - 1} grupos)",
        xaxis_title="Número de grupos antes → depois da junção",
        yaxis=dict(title="Altura da junção (em z)", range=[0, rows["altura"].max() * 1.15]),
        height=460, **LAYOUT,
    )
    return fig


def eigenvalue_bars(graph):
    values = graph["values"]
    suggested = graph["suggested"]
    fig = go.Figure(go.Scatter(
        x=list(range(1, len(values) + 1)), y=values, mode="lines+markers+text",
        line=dict(color=CLUSTER_COLORS[0], width=2), marker=dict(size=9),
        text=[number(v) for v in values], textposition="top left",
        hovertemplate="Autovalor λ%{x}<br>%{y:.3f}<extra></extra>", showlegend=False,
    ))
    fig.add_vrect(x0=suggested, x1=suggested + 1, fillcolor=CLUSTER_COLORS[1], opacity=0.12, line_width=0,
                  annotation_text=f"maior salto: entre λ{suggested} e λ{suggested + 1}",
                  annotation_position="top left")
    fig.update_layout(
        title=f"Os {len(values)} menores autovalores do Laplaciano normalizado (o maior salto sugere K = {suggested})",
        xaxis=dict(title="Posição do autovalor (do menor para o maior)", dtick=1),
        yaxis=dict(title="Autovalor (0 a 2)", range=[-0.03, values.max() * 1.2]),
        height=460, **LAYOUT,
    )
    return fig
