from functools import lru_cache

import pandas as pd

from analysis.cleaning import clean
from analysis.loader import load_raw
from config import CANDIDATES, CONTEXT, WINDOW, WINDOW_OPTIONS


def feature_name(column):
    return f"media_{column}"


@lru_cache(maxsize=1)
def _games():
    return clean(load_raw()).sort_values(["time", "data_jogo"])


def team_games(team):
    return _games().loc[lambda d: d["time"] == team].reset_index(drop=True)


def past_means(games, window):
    means = games[CANDIDATES].shift(1).rolling(window).mean()
    return means.rename(columns=feature_name)


@lru_cache(maxsize=64)
def _build(team, target, window):
    games = team_games(team)
    X = pd.concat([past_means(games, window), games[CONTEXT]], axis=1)
    y = games[target].rename(target)
    keep = X.notna().all(axis=1)
    return X[keep], y[keep]


def build(team, target, window=WINDOW):
    X, y = _build(team, target, window)
    return X.copy(), y.copy()


def summary(team, target, window=WINDOW):
    X, y = build(team, target, window)
    return {
        "jogos": len(team_games(team)),
        "linhas": len(X),
        "perdidos": len(team_games(team)) - len(X),
        "variaveis": X.shape[1],
        "janela": window,
    }


def window_scan(team, target):
    rows = []
    for window in WINDOW_OPTIONS:
        X, y = build(team, target, window)
        corr = X.corrwith(y).abs()
        rows.append({"janela": window, "linhas": len(X), "maior_r": corr.max(), "variavel": corr.idxmax()})
    return pd.DataFrame(rows)
