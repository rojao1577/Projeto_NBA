import math

import plotly.graph_objects as go

from analysis.charts import SEQUENTIAL_BLUES
from analysis.formatting import number
from analysis.selection.diagnostics import ALPHA, VIF_EXACT, VIF_LIMIT
from analysis.selection.methods import MODULES

TOP_COLOR = "#257de0"
REST_COLOR = "#8a8984"
LINE_COLOR = "#3a3936"
LAYOUT = dict(template="plotly_white", separators=",.")
ROW_HEIGHT = 26
PADDING = 0.18
AXES = {
    "pearson": "|r| (0 = nenhuma relação linear, 1 = linha reta perfeita)",
    "spearman": "|ρ| (0 = nenhuma relação de ordem, 1 = ordem perfeita)",
    "pvalue": "p-value (menor = menos parece acaso)",
    "vif": "VIF (escala log; menor = menos redundante)",
    "mutual_info": "Informação mútua (nats; 0 = independentes)",
    "random_forest": "Importância MDI (fração da separação feita pela floresta)",
    "lasso": "λ de entrada (maior = sobrevive a multas mais altas)",
    "permutation": "Aumento do erro médio ao embaralhar (unidades do alvo)",
}
LINES = {
    "pvalue": (ALPHA, f"α = {number(ALPHA)}"),
    "vif": (VIF_LIMIT, f"VIF = {VIF_LIMIT}"),
}


def score_text(technique, score):
    if technique == "vif" and score > VIF_EXACT:
        return "∞"
    return number(score, 3)


def x_axis(technique, scores):
    if technique == "vif":
        return dict(title=AXES[technique], type="log", dtick=1)
    low, high = min(scores.min(), 0), max(scores.max(), 0)
    pad = PADDING * (high - low)
    return dict(title=AXES[technique], range=[low - pad * (low < 0), high + pad])


def reference_line(fig, technique):
    value, label = LINES[technique]
    fig.add_vline(x=value, line=dict(color=LINE_COLOR, dash="dash"))
    position = math.log10(value) if technique == "vif" else value
    fig.add_annotation(
        x=position, y=1, yref="paper", yanchor="bottom", text=label, showarrow=False
    )


def ranking_bars(table, technique, k):
    scores = table["score"]
    if technique == "vif":
        scores = scores.clip(upper=VIF_EXACT)
    colors = [TOP_COLOR if i < k else REST_COLOR for i in range(len(table))]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=table["variavel"],
            orientation="h",
            marker=dict(color=colors, cornerradius=4),
            text=[score_text(technique, s) for s in table["score"]],
            textposition="outside",
            hovertext=table["criterio"],
            hoverinfo="text",
            cliponaxis=False,
            showlegend=False,
        )
    )
    if technique in LINES:
        reference_line(fig, technique)
    fig.update_layout(
        title=f"{MODULES[technique].NAME}: as {k} primeiras em destaque",
        xaxis=x_axis(technique, scores),
        yaxis=dict(autorange="reversed"),
        height=120 + ROW_HEIGHT * len(table),
        **LAYOUT,
    )
    return fig


def position_text(position):
    if position % 1:
        return f"{number(position, 1)}º (empate)"
    return f"{int(position)}º"


def position_heatmap(positions, k):
    names = [MODULES[t].NAME for t in positions.columns]
    fig = go.Figure(
        go.Heatmap(
            z=positions.values,
            x=names,
            y=positions.index,
            colorscale=SEQUENTIAL_BLUES,
            reversescale=True,
            zmin=1,
            zmax=len(positions),
            text=positions.map(position_text).values,
            texttemplate="%{text}",
            hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>",
            xgap=2,
            ygap=2,
            colorbar=dict(title="Posição"),
        )
    )
    fig.update_layout(
        title=f"Posição de cada variável em cada técnica (mais escuro = mais perto do 1º; top {k} = até {k}º)",
        xaxis=dict(side="top"),
        yaxis=dict(autorange="reversed"),
        height=160 + ROW_HEIGHT * len(positions),
        **LAYOUT,
    )
    return fig
