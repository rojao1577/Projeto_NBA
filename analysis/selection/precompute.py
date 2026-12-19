from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from analysis.selection.dataset import build, team_games
from analysis.selection.methods import KEYS, MODULES
from config import LEAGUE, RANKINGS_CSV, TARGETS


def rank_all(team, target):
    X, y = build(team, target)
    tables = []
    for technique, module in MODULES.items():
        table = module.rank(X, y)
        for name, value in zip(KEYS, [technique, team, target]):
            table[name] = value
        tables.append(table)
    return pd.concat(tables)


def main():
    teams = [*sorted(team_games(LEAGUE)["time"].unique()), LEAGUE]
    jobs = [(team, target) for team in teams for target in TARGETS]
    with ProcessPoolExecutor() as pool:
        tables = list(pool.map(rank_all, *zip(*jobs)))
    table = pd.concat(tables)
    table[KEYS + [c for c in table.columns if c not in KEYS]].to_csv(RANKINGS_CSV, index=False)
    print(f"{len(jobs)} combinações de time e alvo, {len(table)} linhas em {RANKINGS_CSV.name}")


if __name__ == "__main__":
    main()
