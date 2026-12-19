import pandas as pd


def make_ranking(scores, criteria, passed, ascending=False):
    order = scores.sort_values(ascending=ascending).index
    return pd.DataFrame(
        {
            "variavel": order,
            "score": scores[order].values,
            "posicao": range(1, len(order) + 1),
            "criterio": criteria[order].values,
            "passa": passed[order].values,
        }
    )


def top(table, k):
    return table.head(k)["variavel"].tolist()
