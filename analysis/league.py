import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from analysis.clustering import NOISE, cluster_means, run_kmeans
from analysis.features import scale
from config import VARIABLES

OFFENSE = ["pontos", "assistencias", "cestas_3_convertidas"]
DEFENSE = ["roubos", "tocos"]
STRONG = 0.5
SIMILAR = 3
PAIRS = 5


def distances(Xs):
    return pd.DataFrame(squareform(pdist(Xs)), index=Xs.index, columns=Xs.index)


def similar_teams(Xs, team, n=SIMILAR):
    return distances(Xs)[team].drop(team).nsmallest(n)


def closest_pairs(Xs, n=PAIRS):
    D = distances(Xs)
    upper = D.where(np.triu(np.ones(D.shape, dtype=bool), 1)).stack().dropna()
    return upper.nsmallest(n)


def monthly_means(df):
    month = df["data_jogo"].dt.to_period("M").rename("mes")
    return df.groupby(["time", month])[VARIABLES].mean()


def monthly_clusters(X, Xs, labels, months):
    z = (months - X.mean()) / X.std(ddof=0)
    centers = cluster_means(Xs, labels)
    gaps = ((z.to_numpy()[:, None, :] - centers.to_numpy()[None, :, :]) ** 2).sum(axis=2)
    return pd.Series(centers.index[gaps.argmin(axis=1)], index=months.index, name="cluster")


def stability(monthly, labels):
    teams = monthly.index.get_level_values("time")
    season = labels.reindex(teams).to_numpy()
    table = pd.DataFrame({"time": teams, "igual": monthly.to_numpy() == season, "ruido": season == NOISE})
    table = table[~table["ruido"]]
    by_team = table.groupby("time")["igual"].agg(["sum", "count"])
    return {"share": table["igual"].mean() * 100 if len(table) else None, "by_team": by_team}


def styles(Xs, labels):
    z = cluster_means(Xs, labels)
    table = pd.DataFrame({
        "ataque": z[OFFENSE].mean(axis=1),
        "defesa": z[DEFENSE].mean(axis=1),
        "distancia": np.sqrt((z ** 2).sum(axis=1)),
    })
    table["perfil"] = [
        "ofensivo" if a >= STRONG and a >= d else "defensivo" if d >= STRONG else
        "de baixa produção" if a <= -STRONG else "equilibrado"
        for a, d in zip(table["ataque"], table["defesa"])
    ]
    return table


def offensive_groups(X, k):
    result = run_kmeans(scale(X[OFFENSE]), k)
    labels = result["labels"]
    means = X[OFFENSE].groupby(labels).mean().sort_values("pontos", ascending=False)
    teams = {cluster: sorted(labels[labels == cluster].index) for cluster in means.index}
    return {"silhouette": result["silhouette"], "means": means, "teams": teams}


def atypical(Xs, labels):
    rows = []
    for team in labels[labels == NOISE].index:
        z = Xs.loc[team]
        col = z.abs().idxmax()
        rows.append({"time": team, "variavel": col, "z": z[col]})
    return rows


def rebounders(Xs):
    rows = Xs[(Xs["rebotes"] >= STRONG) & (Xs["pontos"] < 0)]
    return rows.sort_values("rebotes", ascending=False)
