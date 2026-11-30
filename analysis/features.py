import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import VARIABLES


def game_matrix(df, teams):
    return df.loc[df["time"].isin(teams), VARIABLES].copy()


def team_matrix(df):
    return df.groupby("time")[VARIABLES].mean()


def scale(X):
    values = StandardScaler().fit_transform(X)
    return pd.DataFrame(values, index=X.index, columns=X.columns)
