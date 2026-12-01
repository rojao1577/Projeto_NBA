import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from analysis.charts import VARIABLE_NAMES

K_VALUES = [2, 3, 4]
INIT = "k-means++"
N_INIT = 10
RANDOM_STATE = 42

HIGHLIGHTS = {
    "pontos": "Maior pontuação",
    "assistencias": "Mais assistências",
    "rebotes": "Mais rebotes",
    "cestas_3_convertidas": "Mais cestas de 3",
    "faltas": "Mais faltas",
}
BALANCED = "Equilibrado"


def run_kmeans(Xs, k):
    model = KMeans(n_clusters=k, init=INIT, n_init=N_INIT, random_state=RANDOM_STATE)
    labels = pd.Series(model.fit_predict(Xs), index=Xs.index, name="cluster")
    return {
        "labels": labels,
        "centroids": pd.DataFrame(model.cluster_centers_, columns=Xs.columns),
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "silhouette": silhouette_score(Xs, labels),
        "params": {"n_clusters": k, "init": INIT, "n_init": N_INIT, "random_state": RANDOM_STATE},
    }


def profile(X, labels):
    table = X.groupby(labels).mean()
    table.insert(0, "jogos", labels.value_counts())
    return table


def highlights(Xs, labels):
    z = Xs.groupby(labels).mean()
    result = {title: int(z[col].idxmax()) for col, title in HIGHLIGHTS.items()}
    distance = np.sqrt((z ** 2).sum(axis=1))
    result[BALANCED] = int(distance.idxmin())
    return result


def name_clusters(Xs, labels):
    z = Xs.groupby(labels).mean()
    names = {cluster: [] for cluster in z.index}
    for title, cluster in highlights(Xs, labels).items():
        names[cluster].append(title)
    for cluster, titles in names.items():
        if not titles:
            col = z.loc[cluster].abs().idxmax()
            word = "Mais" if z.loc[cluster, col] > 0 else "Menos"
            titles.append(f"{word} {VARIABLE_NAMES[col].lower()}")
    return {cluster: " · ".join(titles) for cluster, titles in names.items()}


THEORY_SEEDS = range(20)
MAX_ITER = 300


def lloyd_history(Xs, k, seed):
    X = Xs.to_numpy()
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), k, replace=False)]
    history = []
    for _ in range(MAX_ITER):
        distances = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)
        history.append(distances[np.arange(len(X)), labels].sum())
        new = np.array([X[labels == c].mean(axis=0) if (labels == c).any() else centroids[c] for c in range(k)])
        if np.allclose(new, centroids):
            break
        centroids = new
    return history


def init_variation(Xs, k):
    rows = []
    for seed in THEORY_SEEDS:
        for init in ["random", INIT]:
            model = KMeans(n_clusters=k, init=init, n_init=1, random_state=seed).fit(Xs)
            rows.append({"semente": seed, "init": init, "inercia": model.inertia_, "iteracoes": model.n_iter_})
    return pd.DataFrame(rows)


def distances_to_centroids(Xs, centroids, game):
    return np.sqrt(((centroids - Xs.loc[game]) ** 2).sum(axis=1))
