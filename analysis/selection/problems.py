import gzip
import json
from functools import lru_cache

import pandas as pd

from analysis.formatting import number
from analysis.selection import pvalue
from analysis.selection.dataset import build, feature_name
from analysis.selection.diagnostics import LOW_CV, VIF_EXACT, VIF_LIMIT, vif_values
from config import TREATMENT_JSON

REDUNDANT = "Redundante"
INADEQUATE = "Inadequada"
KEPT = "Mantida"


def show_vif(value):
    return "∞" if value > VIF_EXACT else number(value, 1)


def low_variability(X, keep):
    spread = (X.std() / X.mean().abs()).fillna(0)
    return [c for c in spread[spread < LOW_CV].index if c != keep]


def vif_steps(X, keep):
    steps = []
    vif = vif_values(X).drop(keep, errors="ignore")
    while vif.iloc[0] > VIF_LIMIT:
        column = vif.index[0]
        steps.append((column, vif.iloc[0]))
        X = X.drop(columns=column)
        vif = vif_values(X).drop(keep, errors="ignore")
    return steps


def find_reasons(X, keep):
    reasons = {}
    for column in low_variability(X, keep):
        reasons[column] = (
            INADEQUATE,
            f"Quase constante (coeficiente de variação < {number(LOW_CV)})",
        )
    steps = vif_steps(X.drop(columns=list(reasons)), keep)
    for step, (column, vif) in enumerate(steps, 1):
        reasons[column] = (
            REDUNDANT,
            f"Passo {step}: maior VIF da vez ({show_vif(vif)}); o que ela diz já está nas outras",
        )
    return reasons


def reason(column, reasons, keep):
    if column in reasons:
        return reasons[column]
    if column == keep:
        return KEPT, "Média recente do próprio alvo: fica protegida"
    return KEPT, f"VIF ≤ {VIF_LIMIT} depois do tratamento"


def measures(X, y):
    vif = vif_values(X)
    return {
        "variaveis": X.shape[1],
        "jogos_por_variavel": len(X) / X.shape[1],
        "vif_maximo": show_vif(vif.iloc[0]),
        "acima_do_limite": int((vif > VIF_LIMIT).sum()),
        "passam_pvalue": int(pvalue.rank(X, y)["passa"].sum()),
    }


def compute_treatment(team, target):
    X, y = build(team, target)
    keep = feature_name(target)
    reasons = find_reasons(X, keep)
    treated = X.drop(columns=list(reasons))
    before = vif_values(X)
    after = vif_values(treated)
    rows = []
    for column in X.columns:
        status, why = reason(column, reasons, keep)
        rows.append(
            {
                "variavel": column,
                "vif_antes": show_vif(before[column]),
                "situacao": status,
                "motivo": why,
                "vif_depois": show_vif(after[column]) if column in after else "—",
            }
        )
    return pd.DataFrame(rows), measures(X, y), measures(treated, y)


def store_key(team, target):
    return f"{team}|{target}"


def to_record(table, before, after):
    return {"tabela": table.to_dict("records"), "antes": before, "depois": after}


@lru_cache(maxsize=1)
def _stored():
    if not TREATMENT_JSON.exists():
        return {}
    with gzip.open(TREATMENT_JSON, "rt", encoding="utf-8") as file:
        return json.load(file)


@lru_cache(maxsize=64)
def _treat(team, target):
    record = _stored().get(store_key(team, target))
    if record is None:
        return compute_treatment(team, target)
    return pd.DataFrame(record["tabela"]), record["antes"], record["depois"]


def treat(team, target):
    table, before, after = _treat(team, target)
    return table.copy(), dict(before), dict(after)


def kept_columns(table):
    return table.loc[table["situacao"] == KEPT, "variavel"].tolist()
