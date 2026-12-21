from analysis.selection.dataset import summary
from analysis.selection.methods import MODULES, TREATED, ranking
from config import LEAGUE

SHOWN = 5


def names(variables):
    shown = ", ".join(variables[:SHOWN])
    extra = len(variables) - SHOWN
    return f"{shown} e mais {extra}" if extra > 0 else shown


def rule_line(table, technique):
    module = MODULES[technique]
    passed = table.loc[table["passa"], "variavel"].tolist()
    count = f"{len(passed)} de {len(table)} variáveis passam na régua ({module.RULE})"
    return f"{count}: {names(passed)}." if passed else f"{count}."


def top_line(table, technique, k, target):
    inside = int(table.head(k)["passa"].sum())
    if technique == "vif":
        return f"{inside} das {k} primeiras não são redundantes. O VIF não olha o alvo: ficar no topo quer dizer repetir pouco as outras, não prever {target}."
    if inside == k:
        return f"As {k} primeiras passam na régua."
    reason = f"estão no topo só porque as outras são ainda mais fracas, não porque ajudam a prever {target}"
    if inside == 0:
        return f"Nenhuma das {k} primeiras passa na régua: {reason}."
    verb = "passa" if inside == 1 else "passam"
    return f"Das {k} primeiras, só {inside} {verb} na régua; as demais {reason}."


def league_line(table, technique, team, target, variables):
    if team == LEAGUE:
        if technique in ("pearson", "spearman"):
            games = summary(team, target)["linhas"]
            return f"Com {games} jogos, até correlações pequenas passam no teste: significativo não quer dizer forte. Um r de 0,10 explica só 1% da variação do alvo."
        return "Com os 30 times juntos a amostra é bem maior, por isso mais variáveis podem passar na régua do que num time sozinho."
    league = ranking(technique, LEAGUE, target, variables)
    same = table["variavel"].iloc[0] == league["variavel"].iloc[0]
    first = "o mesmo 1º lugar" if same else f"outro 1º lugar ({league['variavel'].iloc[0]})"
    return f"Na Liga, {int(league['passa'].sum())} variáveis passam e a técnica aponta {first}."


def commentary(technique, team, target, k, variables=TREATED):
    table = ranking(technique, team, target, variables)
    return [
        rule_line(table, technique),
        top_line(table, technique, k, target),
        league_line(table, technique, team, target, variables),
    ]
