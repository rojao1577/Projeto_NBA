import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from analysis.charts import VARIABLE_NAMES

K_VALUES = [2, 3, 4]
INIT = "k-means++"
N_INIT = 10
RANDOM_STATE = 42
LINKAGE = "ward"
LINKAGES = ["ward", "complete", "average", "single"]
EPS_VALUES = [2.0, 2.25, 2.5]
MIN_SAMPLES = 8
COVARIANCE_TYPE = "spherical"
COVARIANCE_TYPES = ["spherical", "diag", "tied", "full"]
GMM_COMPONENTS = range(1, 7)
AFFINITY = "nearest_neighbors"
N_NEIGHBORS = 10
NOISE = -1

HIGHLIGHTS = {
    "pontos": "Maior pontuação",
    "assistencias": "Mais assistências",
    "rebotes": "Mais rebotes",
    "cestas_3_convertidas": "Mais cestas de 3",
    "faltas": "Mais faltas",
}
BALANCED = "Equilibrado"
NOISE_NAME = "Ruído"


def scores(Xs, labels):
    valid = labels != NOISE
    clusters = labels[valid].nunique()
    result = {
        "labels": labels,
        "n_clusters": clusters,
        "n_noise": int((~valid).sum()),
        "silhouette": None,
        "davies_bouldin": None,
    }
    if clusters > 1:
        result["silhouette"] = silhouette_score(Xs[valid], labels[valid])
        result["davies_bouldin"] = davies_bouldin_score(Xs[valid], labels[valid])
    return result


def as_series(Xs, values):
    return pd.Series(values, index=Xs.index, name="cluster")


def run_kmeans(Xs, k):
    model = KMeans(n_clusters=k, init=INIT, n_init=N_INIT, random_state=RANDOM_STATE)
    result = scores(Xs, as_series(Xs, model.fit_predict(Xs)))
    result.update({
        "centroids": pd.DataFrame(model.cluster_centers_, columns=Xs.columns),
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "params": {"n_clusters": k, "init": INIT, "n_init": N_INIT, "random_state": RANDOM_STATE},
    })
    return result


def run_hierarchical(Xs, k, linkage=LINKAGE):
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
    result = scores(Xs, as_series(Xs, model.fit_predict(Xs)))
    result["params"] = {"n_clusters": k, "linkage": linkage, "metric": "euclidean"}
    return result


def run_dbscan(Xs, eps):
    model = DBSCAN(eps=eps, min_samples=MIN_SAMPLES)
    result = scores(Xs, as_series(Xs, model.fit_predict(Xs)))
    result["params"] = {"eps": eps, "min_samples": MIN_SAMPLES, "metric": "euclidean"}
    return result


def run_gmm(Xs, k):
    model = GaussianMixture(n_components=k, covariance_type=COVARIANCE_TYPE, n_init=N_INIT, random_state=RANDOM_STATE)
    result = scores(Xs, as_series(Xs, model.fit(Xs).predict(Xs)))
    result.update({
        "bic": model.bic(Xs),
        "aic": model.aic(Xs),
        "probabilities": model.predict_proba(Xs).max(axis=1),
        "params": {"n_components": k, "covariance_type": COVARIANCE_TYPE, "n_init": N_INIT,
                   "random_state": RANDOM_STATE},
    })
    return result


def run_spectral(Xs, k):
    model = SpectralClustering(n_clusters=k, affinity=AFFINITY, n_neighbors=N_NEIGHBORS, random_state=RANDOM_STATE)
    result = scores(Xs, as_series(Xs, model.fit_predict(Xs)))
    result["params"] = {"n_clusters": k, "affinity": AFFINITY, "n_neighbors": N_NEIGHBORS,
                        "random_state": RANDOM_STATE}
    return result


ALGORITHMS = {
    "kmeans": {"name": "K-Means", "run": run_kmeans, "options": K_VALUES, "option": "K", "second": "inertia"},
    "hierarquico": {"name": "Hierárquico", "run": run_hierarchical, "options": K_VALUES, "option": "K",
                    "second": "davies_bouldin"},
    "dbscan": {"name": "DBSCAN", "run": run_dbscan, "options": EPS_VALUES, "option": "eps", "second": "n_noise"},
    "gmm": {"name": "GMM", "run": run_gmm, "options": K_VALUES, "option": "K", "second": "bic"},
    "espectral": {"name": "Spectral", "run": run_spectral, "options": K_VALUES, "option": "K",
                  "second": "davies_bouldin"},
}


def linkage_comparison(Xs, k):
    rows = []
    for linkage in LINKAGES:
        result = run_hierarchical(Xs, k, linkage)
        sizes = result["labels"].value_counts().sort_values(ascending=False)
        rows.append({"linkage": linkage, "silhouette": result["silhouette"], "tamanhos": list(sizes)})
    return rows


def k_distances(Xs):
    distances = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(Xs).kneighbors(Xs)[0][:, -1]
    return np.sort(distances)


def gmm_criteria(Xs):
    rows = []
    for covariance in COVARIANCE_TYPES:
        for k in GMM_COMPONENTS:
            model = GaussianMixture(n_components=k, covariance_type=covariance, n_init=N_INIT,
                                    random_state=RANDOM_STATE).fit(Xs)
            rows.append({"covariance": covariance, "k": k, "bic": model.bic(Xs), "aic": model.aic(Xs)})
    return pd.DataFrame(rows)


def profile(X, labels):
    table = X.groupby(labels).mean()
    table.insert(0, "jogos", labels.value_counts())
    return table


def _cluster_means(Xs, labels):
    valid = labels[labels != NOISE]
    return Xs.loc[valid.index].groupby(valid).mean()


def highlights(Xs, labels):
    z = _cluster_means(Xs, labels)
    result = {title: int(z[col].idxmax()) for col, title in HIGHLIGHTS.items()}
    distance = np.sqrt((z ** 2).sum(axis=1))
    result[BALANCED] = int(distance.idxmin())
    return result


def name_clusters(Xs, labels):
    z = _cluster_means(Xs, labels)
    names = {cluster: [] for cluster in z.index}
    for title, cluster in highlights(Xs, labels).items():
        names[cluster].append(title)
    for cluster, titles in names.items():
        if not titles:
            col = z.loc[cluster].abs().idxmax()
            word = "Mais" if z.loc[cluster, col] > 0 else "Menos"
            titles.append(f"{word} {VARIABLE_NAMES[col].lower()}")
    result = {cluster: " · ".join(titles) for cluster, titles in names.items()}
    if (labels == NOISE).any():
        result[NOISE] = NOISE_NAME
    return result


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
