import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage as scipy_linkage
from scipy.sparse.csgraph import connected_components, laplacian
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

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
COMPARISON_EPS = EPS_VALUES[-1]
TIE_MARGIN = 0.02
LEAGUE_MIN_SAMPLES = 4
LEAGUE_N_NEIGHBORS = 5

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
        "calinski_harabasz": None,
    }
    if clusters > 1:
        result["silhouette"] = silhouette_score(Xs[valid], labels[valid])
        result["davies_bouldin"] = davies_bouldin_score(Xs[valid], labels[valid])
        result["calinski_harabasz"] = calinski_harabasz_score(Xs[valid], labels[valid])
    return result


def fit(model, Xs):
    return scores(Xs, pd.Series(model.fit_predict(Xs), index=Xs.index, name="cluster"))


def run_kmeans(Xs, k):
    model = KMeans(n_clusters=k, init=INIT, n_init=N_INIT, random_state=RANDOM_STATE)
    result = fit(model, Xs)
    result.update({
        "centroids": pd.DataFrame(model.cluster_centers_, columns=Xs.columns),
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "params": {"n_clusters": k, "init": INIT, "n_init": N_INIT, "random_state": RANDOM_STATE},
    })
    return result


def run_hierarchical(Xs, k, linkage=LINKAGE):
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
    result = fit(model, Xs)
    result["params"] = {"n_clusters": k, "linkage": linkage, "metric": "euclidean"}
    return result


def run_dbscan(Xs, eps, min_samples=MIN_SAMPLES):
    model = DBSCAN(eps=eps, min_samples=min_samples)
    result = fit(model, Xs)
    result["params"] = {"eps": eps, "min_samples": min_samples, "metric": "euclidean"}
    return result


def run_gmm(Xs, k):
    model = GaussianMixture(n_components=k, covariance_type=COVARIANCE_TYPE, n_init=N_INIT, random_state=RANDOM_STATE)
    result = fit(model, Xs)
    result.update({
        "bic": model.bic(Xs),
        "aic": model.aic(Xs),
        "probabilities": model.predict_proba(Xs).max(axis=1),
        "params": {"n_components": k, "covariance_type": COVARIANCE_TYPE, "n_init": N_INIT,
                   "random_state": RANDOM_STATE},
    })
    return result


def run_spectral(Xs, k, n_neighbors=N_NEIGHBORS):
    model = SpectralClustering(n_clusters=k, affinity=AFFINITY, n_neighbors=n_neighbors, random_state=RANDOM_STATE)
    result = fit(model, Xs)
    result["params"] = {"n_clusters": k, "affinity": AFFINITY, "n_neighbors": n_neighbors,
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
LEAGUE_ALGORITHMS = {
    **ALGORITHMS,
    "dbscan": {**ALGORITHMS["dbscan"], "run": lambda Xs, eps: run_dbscan(Xs, eps, LEAGUE_MIN_SAMPLES)},
    "espectral": {**ALGORITHMS["espectral"], "run": lambda Xs, k: run_spectral(Xs, k, LEAGUE_N_NEIGHBORS)},
}


def uses_k(algo):
    return ALGORITHMS[algo]["option"] == "K"


def labels_at(results, k):
    return {algo: by_option[k if uses_k(algo) else COMPARISON_EPS]["labels"] for algo, by_option in results.items()}


def agreement(labels):
    names = list(labels)
    return pd.DataFrame([[adjusted_rand_score(labels[a], labels[b]) for b in names] for a in names],
                        index=names, columns=names)


def mean_agreement(results, algo, option):
    result = results[algo][option]
    k = result["n_clusters"]
    others = [results[a][k]["labels"] for a in results if a != algo and uses_k(a) and k in results[a]]
    if not others:
        return 0.0
    return float(np.mean([adjusted_rand_score(result["labels"], labels) for labels in others]))


def recommend(results):
    rows = [
        {"algo": algo, "option": option, "silhouette": r["silhouette"]}
        for algo, by_option in results.items() for option, r in by_option.items() if r["silhouette"] is not None
    ]
    if not rows:
        return []
    top = max(row["silhouette"] for row in rows)
    close = [row for row in rows if row["silhouette"] >= top - TIE_MARGIN]
    for row in close:
        row["agreement"] = mean_agreement(results, row["algo"], row["option"])
    return sorted(close, key=lambda row: (row["agreement"], row["silhouette"]), reverse=True)


def linkage_comparison(Xs, k):
    rows = []
    for linkage in LINKAGES:
        result = run_hierarchical(Xs, k, linkage)
        sizes = result["labels"].value_counts().sort_values(ascending=False)
        rows.append({"linkage": linkage, "silhouette": result["silhouette"], "tamanhos": list(sizes)})
    return rows


def k_distances(Xs, min_samples=MIN_SAMPLES):
    distances = NearestNeighbors(n_neighbors=min_samples).fit(Xs).kneighbors(Xs)[0][:, -1]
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


def cluster_means(Xs, labels):
    valid = labels[labels != NOISE]
    return Xs.loc[valid.index].groupby(valid).mean()


def highlights(Xs, labels):
    z = cluster_means(Xs, labels)
    result = {title: int(z[col].idxmax()) for col, title in HIGHLIGHTS.items()}
    distance = np.sqrt((z ** 2).sum(axis=1))
    result[BALANCED] = int(distance.idxmin())
    return result


def name_clusters(Xs, labels, marks):
    z = cluster_means(Xs, labels)
    names = {cluster: [] for cluster in z.index}
    for title, cluster in marks.items():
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


def merge_history(Xs):
    Z = scipy_linkage(Xs, method=LINKAGE)
    n = len(Xs)
    return pd.DataFrame({
        "a": Z[:, 0].astype(int), "b": Z[:, 1].astype(int), "altura": Z[:, 2],
        "tamanho": Z[:, 3].astype(int), "grupos": n - 1 - np.arange(len(Z)),
    })


def biggest_jump(merges, last=10):
    rows = merges.tail(last)
    i = rows["altura"].diff().idxmax()
    return {"k": int(rows.loc[i, "grupos"]) + 1, "altura": rows.loc[i, "altura"], "anterior": rows.loc[i - 1, "altura"]}


def dbscan_roles(Xs, eps):
    model = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit(Xs)
    neighbors = NearestNeighbors().fit(Xs).radius_neighbors(Xs, radius=eps, return_distance=False)
    core = np.zeros(len(Xs), dtype=bool)
    core[model.core_sample_indices_] = True
    roles = np.where(core, "central", np.where(model.labels_ == NOISE, "ruído", "borda"))
    return pd.DataFrame({"vizinhos": [len(n) for n in neighbors], "papel": roles, "cluster": model.labels_},
                        index=Xs.index)


def gmm_model(Xs, k):
    return GaussianMixture(n_components=k, covariance_type=COVARIANCE_TYPE, n_init=N_INIT,
                           random_state=RANDOM_STATE).fit(Xs)


def gmm_parameters(k, d):
    return k * d + k + (k - 1)


def em_history(Xs, k, seed):
    model = GaussianMixture(n_components=k, covariance_type=COVARIANCE_TYPE, max_iter=1, warm_start=True,
                            init_params="random_from_data", random_state=seed)
    history = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for _ in range(MAX_ITER):
            model.fit(Xs)
            history.append(model.score(Xs) * len(Xs))
            if model.converged_:
                break
    return {"history": history, "weights": model.weights_, "variances": model.covariances_}


def spectral_graph(Xs, n_values=10):
    A = kneighbors_graph(Xs, N_NEIGHBORS, include_self=True)
    W = 0.5 * (A + A.T)
    values = np.linalg.eigvalsh(laplacian(W, normed=True).toarray())[:n_values]
    gaps = np.diff(values)
    return {
        "edges": int(((W > 0).sum() - len(Xs)) // 2),
        "degrees": np.asarray((W > 0).sum(axis=1)).ravel() - 1,
        "components": connected_components(W)[0],
        "values": values,
        "gaps": gaps,
        "suggested": int(np.argmax(gaps)) + 1,
    }
