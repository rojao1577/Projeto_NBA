import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

from analysis.charts import INK, MONTH_ABBREVIATIONS, VARIABLE_NAMES
from analysis.features import scale
from analysis.formatting import number
from config import VARIABLES

CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
LAYOUT = dict(template="plotly_white", separators=",.")


def cluster_label(cluster, names):
    return f"Cluster {cluster + 1} · {names[cluster]}"


def _clusters(labels):
    return sorted(int(c) for c in labels.unique())


def _games(df, labels):
    return df.loc[labels.index]


def _hover(games):
    if "data_jogo" not in games:
        return list(games.index)
    return [f"{d:%d/%m/%Y} · {t} × {a}" for d, t, a in zip(games["data_jogo"], games["time"], games["adversario"])]


def _legend(y=-0.2):
    return dict(orientation="h", y=y, x=0, xanchor="left")


def pca_scatter(df, labels, names):
    games = _games(df, labels)
    pca = PCA(n_components=2)
    points = pd.DataFrame(pca.fit_transform(scale(games[VARIABLES])), index=games.index)
    ratio = pca.explained_variance_ratio_ * 100
    hover = _hover(games)
    fig = go.Figure()
    for cluster in _clusters(labels):
        rows = labels == cluster
        p = points[rows]
        fig.add_trace(go.Scatter(
            x=p[0], y=p[1], mode="markers", name=cluster_label(cluster, names),
            marker=dict(size=9, color=CLUSTER_COLORS[cluster], opacity=0.85, line=dict(color="white", width=1)),
            hovertext=[h for h, r in zip(hover, rows) if r], hoverinfo="text",
        ))
        fig.add_trace(go.Scatter(
            x=[p[0].mean()], y=[p[1].mean()], mode="markers", name="Centroide", legendgroup="centroide",
            showlegend=cluster == 0, legendrank=1001,
            marker=dict(symbol="x", size=16, color=CLUSTER_COLORS[cluster], line=dict(color=INK, width=2)),
            hovertext=f"Centroide do {cluster_label(cluster, names)}", hoverinfo="text",
        ))
    fig.update_layout(
        title=f"Dispersão das partidas nos 2 componentes principais ({number(ratio.sum())}% da variância das 7 variáveis)",
        xaxis_title=f"Componente principal 1 ({number(ratio[0])}% da variância, em z)",
        yaxis_title=f"Componente principal 2 ({number(ratio[1])}% da variância, em z)",
        height=580, legend=_legend(-0.22), **LAYOUT,
    )
    return fig


def scatter(df, labels, names, x="pontos", y="assistencias"):
    games = _games(df, labels)
    hover = _hover(games)
    fig = go.Figure()
    for cluster in _clusters(labels):
        rows = labels == cluster
        g = games[rows]
        fig.add_trace(go.Scatter(
            x=g[x], y=g[y], mode="markers", name=cluster_label(cluster, names),
            marker=dict(size=9, color=CLUSTER_COLORS[cluster], opacity=0.85, line=dict(color="white", width=1)),
            hovertext=[f"{h}<br>{VARIABLE_NAMES[x]}: {a}<br>{VARIABLE_NAMES[y]}: {b}"
                       for h, a, b in zip([h for h, r in zip(hover, rows) if r], g[x], g[y])],
            hoverinfo="text",
        ))
    fig.update_layout(
        title=f"Dispersão — {VARIABLE_NAMES[x]} × {VARIABLE_NAMES[y]} por partida",
        xaxis_title=f"{VARIABLE_NAMES[x]} (quantidade por jogo)",
        yaxis_title=f"{VARIABLE_NAMES[y]} (quantidade por jogo)",
        height=560, legend=_legend(-0.22), **LAYOUT,
    )
    return fig


def cluster_boxplot(df, labels, names, col):
    games = _games(df, labels)
    hover = _hover(games)
    fig = go.Figure()
    for cluster in _clusters(labels):
        rows = labels == cluster
        fig.add_trace(go.Box(
            y=games.loc[rows, col], name=f"Cluster {cluster + 1}", legendgroup=str(cluster),
            boxmean="sd", quartilemethod="linear", boxpoints="outliers",
            marker=dict(color=CLUSTER_COLORS[cluster], size=8),
            line=dict(color=CLUSTER_COLORS[cluster], width=2),
            text=[h for h, r in zip(hover, rows) if r],
            hovertemplate="%{text}<br>%{y}<extra>" + f"Cluster {cluster + 1}" + "</extra>",
        ))
    fig.update_layout(
        title=f"Boxplot por cluster — {VARIABLE_NAMES[col]} por jogo "
              "(linha tracejada = média, losango = ± 1 desvio padrão)",
        xaxis_title="Cluster",
        yaxis_title=f"{VARIABLE_NAMES[col]} (quantidade por jogo)",
        height=540, showlegend=False, **LAYOUT,
    )
    return fig


def radar(df, labels, names):
    games = _games(df, labels)
    z = scale(games[VARIABLES]).groupby(labels).mean()
    theta = [VARIABLE_NAMES[c] for c in VARIABLES] + [VARIABLE_NAMES[VARIABLES[0]]]
    fig = go.Figure()
    for cluster in _clusters(labels):
        values = list(z.loc[cluster]) + [z.loc[cluster].iloc[0]]
        fig.add_trace(go.Scatterpolar(
            r=values, theta=theta, name=cluster_label(cluster, names), fill="toself",
            line=dict(color=CLUSTER_COLORS[cluster], width=2), opacity=0.75,
            hovertemplate="%{theta}: %{r:.2f} desvios da média<extra></extra>",
        ))
    fig.update_layout(
        title="Radar — perfil médio de cada cluster (z-score: 0 = média do recorte)",
        polar=dict(radialaxis=dict(title=dict(text="z"), gridcolor="#e5e5e5")),
        height=600, legend=_legend(-0.12), **LAYOUT,
    )
    return fig


def cluster_histogram(df, labels, names, col):
    games = _games(df, labels)
    s = games[col]
    q1, q3 = s.quantile([0.25, 0.75])
    width = max(1, round(2 * (q3 - q1) / len(s) ** (1 / 3)))
    fig = go.Figure()
    for cluster in _clusters(labels):
        fig.add_trace(go.Histogram(
            x=s[labels == cluster], name=cluster_label(cluster, names),
            xbins=dict(start=s.min() - 0.5, end=s.max() + 0.5, size=width),
            marker=dict(color=CLUSTER_COLORS[cluster], line=dict(color="white", width=1)),
            hovertemplate=f"Cluster {cluster + 1}<br>{VARIABLE_NAMES[col]}: %{{x}}<br>%{{y}} jogos<extra></extra>",
        ))
    fig.update_layout(
        title=f"Histograma — {VARIABLE_NAMES[col]} por jogo, empilhado por cluster (faixas de {width})",
        xaxis_title=f"{VARIABLE_NAMES[col]} (quantidade por jogo)",
        yaxis_title="Número de jogos",
        barmode="stack", bargap=0.05, height=500, legend=dict(_legend(-0.25), traceorder="normal"), **LAYOUT,
    )
    return fig


def season_line(df, labels, names):
    games = _games(df, labels)
    month = games["data_jogo"].dt.to_period("M")
    counts = pd.crosstab(month, labels)
    share = counts.div(counts.sum(axis=1), axis=0) * 100
    x = [f"{MONTH_ABBREVIATIONS[p.month - 1]}/{p.year}" for p in share.index]
    fig = go.Figure()
    for cluster in _clusters(labels):
        fig.add_trace(go.Scatter(
            x=x, y=share[cluster], mode="lines+markers", name=cluster_label(cluster, names),
            line=dict(color=CLUSTER_COLORS[cluster], width=2), marker=dict(size=8),
            customdata=list(zip(counts[cluster], counts.sum(axis=1))),
            hovertemplate=f"Cluster {cluster + 1}<br>%{{x}}: %{{y:.2f}}% "
                          "(%{customdata[0]} de %{customdata[1]} jogos)<extra></extra>",
        ))
    fig.update_layout(
        title="Evolução dos clusters ao longo da temporada (participação de cada cluster nos jogos do mês)",
        xaxis_title="Mês",
        yaxis=dict(title="Jogos do mês no cluster (%)", range=[0, 100], ticksuffix="%"),
        height=500, legend=_legend(-0.25), **LAYOUT,
    )
    return fig


def cluster_counts(labels, names):
    clusters = _clusters(labels)
    counts = labels.value_counts().reindex(clusters)
    share = counts / counts.sum() * 100
    fig = go.Figure(go.Bar(
        x=[f"Cluster {c + 1}" for c in clusters], y=counts.values,
        marker=dict(color=[CLUSTER_COLORS[c] for c in clusters], cornerradius=4),
        text=[f"{n} ({number(p)}%)" for n, p in zip(counts, share)], textposition="outside",
        hovertext=[f"{cluster_label(c, names)}<br>{n} jogos ({number(p)}%)" for c, n, p in zip(clusters, counts, share)],
        hoverinfo="text", showlegend=False,
    ))
    fig.update_layout(
        title=f"Quantidade de jogos por cluster (total: {counts.sum()} jogos)",
        xaxis_title="Cluster",
        yaxis=dict(title="Número de jogos", range=[0, counts.max() * 1.18]),
        bargap=0.4, height=440, **LAYOUT,
    )
    return fig


def k_comparison(results):
    ks = sorted(results)
    silhouettes = [results[k]["silhouette"] for k in ks]
    inertias = [results[k]["inertia"] for k in ks]
    best = ks[silhouettes.index(max(silhouettes))]
    labels = [f"K = {k}" for k in ks]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["Silhouette Score (maior = grupos mais separados)",
                                        "Inércia / WCSS (menor = grupos mais compactos)"])
    fig.add_trace(go.Bar(
        x=labels, y=silhouettes, showlegend=False,
        marker=dict(color=[CLUSTER_COLORS[0] if k == best else "#b6d5f8" for k in ks], cornerradius=4),
        text=[number(s) for s in silhouettes], textposition="outside",
        hovertext=[f"K = {k}: silhouette {number(s)}" for k, s in zip(ks, silhouettes)], hoverinfo="text",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=labels, y=inertias, mode="lines+markers+text", showlegend=False,
        line=dict(color=INK, width=2), marker=dict(size=9, color=INK),
        text=[number(i) for i in inertias], textposition="top center",
        hovertext=[f"K = {k}: inércia {number(i)}" for k, i in zip(ks, inertias)], hoverinfo="text",
    ), row=1, col=2)
    fig.update_xaxes(title_text="Número de clusters (K)")
    fig.update_yaxes(title_text="Silhouette (−1 a 1)", range=[0, max(silhouettes) * 1.25], row=1, col=1)
    fig.update_yaxes(title_text="Inércia (soma das distâncias² em z)", range=[0, max(inertias) * 1.15], row=1, col=2)
    fig.update_layout(title=f"Comparação entre K = {', '.join(map(str, ks))} (destaque: maior silhouette, K = {best})",
                      height=460, **LAYOUT)
    return fig


def convergence_lines(histories):
    fig = go.Figure()
    for i, (seed, history) in enumerate(histories.items()):
        fig.add_trace(go.Scatter(
            x=list(range(1, len(history) + 1)), y=history, mode="lines+markers", name=f"Semente {seed}",
            line=dict(color=CLUSTER_COLORS[i % len(CLUSTER_COLORS)], width=2), marker=dict(size=7),
            hovertemplate=f"Semente {seed}<br>Iteração %{{x}}<br>Inércia: %{{y:.2f}}<extra></extra>",
        ))
    fig.update_layout(
        title="Convergência do K-Means: inércia a cada iteração (início aleatório, 3 sementes)",
        xaxis=dict(title="Iteração (atribuição + recálculo)", dtick=1),
        yaxis_title="Inércia / WCSS (soma das distâncias² em z)",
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
