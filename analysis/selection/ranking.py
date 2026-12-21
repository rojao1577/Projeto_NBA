import pandas as pd


def make_ranking(scores, criteria, passed, ascending=False):
    order = scores.sort_values(ascending=ascending, kind="stable").index
    ordered = scores[order]
    return pd.DataFrame(
        {
            "variavel": order,
            "score": ordered.values,
            "posicao": ordered.rank(ascending=ascending, method="average").values,
            "lugar": ordered.rank(ascending=ascending, method="min").astype(int).values,
            "criterio": criteria[order].values,
            "passa": passed[order].values,
        }
    )


def top(table, k):
    return table.head(k)["variavel"].tolist()
