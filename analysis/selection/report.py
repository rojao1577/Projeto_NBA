from functools import lru_cache

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from analysis.selection.dataset import feature_name, summary
from analysis.selection.hybrid import DEFAULT, hybrid
from analysis.selection.methods import MODULES, ranking, variables_for
from config import GROUP_TEAMS, LEAGUE, TARGETS

FOCUS = [*GROUP_TEAMS, LEAGUE]
K = 5
VARIANCE_GOAL = 0.8
LOADINGS = 5


def best(team, target, k=K):
    table = hybrid(DEFAULT, team, target, k)[1].head(k)
    return [
        {"variavel": name, "posicao_media": row.posicao_media, "passa": int(row.passa)}
        for name, row in table.iterrows()
    ]


def first_places(target):
    rows = []
    for technique, module in MODULES.items():
        row = {"tecnica": module.NAME}
        for team in FOCUS:
            table = ranking(technique, team, target)
            row[team] = table["variavel"].iloc[0]
            row[f"{team}_passam"] = int(table["passa"].sum())
            row[f"{team}_total"] = len(table)
        rows.append(row)
    return rows


def shared(target, k=K):
    first, second = ({item["variavel"] for item in best(team, target, k)} for team in GROUP_TEAMS)
    return sorted(first & second)


@lru_cache(maxsize=1)
def across_targets(k=K):
    rows = []
    for target in TARGETS:
        league = best(LEAGUE, target, k)
        rows.append(
            {
                "alvo": target,
                "comuns": len(shared(target, k)),
                "primeiro_liga": league[0]["variavel"],
                "proprio_alvo": league[0]["variavel"] == feature_name(target),
                **{team: best(team, target, k)[0]["variavel"] for team in GROUP_TEAMS},
            }
        )
    return pd.DataFrame(rows)


def strong_count(team, target, k=K):
    half = len(DEFAULT) / 2
    return sum(item["passa"] >= half for item in best(team, target, k))


@lru_cache(maxsize=32)
def pca_summary(team, target):
    X, _ = variables_for(team, target, "tratadas")
    pca = PCA().fit(StandardScaler().fit_transform(X))
    ratio = pca.explained_variance_ratio_
    loadings = pd.Series(pca.components_[0], index=X.columns)
    top = loadings.abs().sort_values(ascending=False).head(LOADINGS).index
    return {
        "variaveis": X.shape[1],
        "primeira": ratio[0],
        "segunda": ratio[1],
        "para_meta": int((ratio.cumsum() < VARIANCE_GOAL).sum()) + 1,
        "cargas": [(name, loadings[name]) for name in top],
    }


def sizes(target):
    return {team: summary(team, target) for team in FOCUS}
