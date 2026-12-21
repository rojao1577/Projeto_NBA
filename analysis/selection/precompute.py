import gzip
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from analysis.selection.dataset import build, team_games
from analysis.selection.hybrid import BOOTSTRAP, compute_samples, store_key as sample_key
from analysis.selection.methods import ALL, KEYS, MODULES, TREATED
from analysis.selection.problems import compute_treatment, kept_columns, store_key, to_record
from config import BOOTSTRAP_NPZ, LEAGUE, RANKINGS_CSV, TARGETS, TREATMENT_JSON


def rank_all(team, target):
    X, y = build(team, target)
    table, before, after = compute_treatment(team, target)
    sets = {ALL: X, TREATED: X[kept_columns(table)]}
    tables = []
    samples = {}
    for variables, data in sets.items():
        for technique, module in MODULES.items():
            ranked = module.rank(data, y)
            for name, value in zip(KEYS, [variables, technique, team, target]):
                ranked[name] = value
            tables.append(ranked)
        samples[sample_key(variables, team, target)] = compute_samples(data, y, BOOTSTRAP[variables])
    treatment = (store_key(team, target), to_record(table, before, after))
    return treatment, pd.concat(tables), samples


def main():
    teams = [*sorted(team_games(LEAGUE)["time"].unique()), LEAGUE]
    jobs = [(team, target) for team in teams for target in TARGETS]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(rank_all, *zip(*jobs)))
    with gzip.open(TREATMENT_JSON, "wt", encoding="utf-8") as file:
        json.dump(dict(treatment for treatment, _, _ in results), file, ensure_ascii=False)
    table = pd.concat([ranked for _, ranked, _ in results])
    table[KEYS + [c for c in table.columns if c not in KEYS]].to_csv(RANKINGS_CSV, index=False)
    np.savez_compressed(BOOTSTRAP_NPZ, **{k: v for _, _, s in results for k, v in s.items()})
    print(f"{len(jobs)} combinações de time e alvo, {len(table)} linhas em {RANKINGS_CSV.name}")


if __name__ == "__main__":
    main()
