from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


RAW_CSV = DATA_DIR / "stats_times_regular_final.csv"
RANKINGS_CSV = DATA_DIR / "rankings_projeto3.csv.gz"
TREATMENT_JSON = DATA_DIR / "tratamento_projeto3.json.gz"
BOOTSTRAP_NPZ = DATA_DIR / "bootstrap_projeto3.npz"


GROUP_TEAMS: list[str] = ["Cleveland Cavaliers", "New York Knicks"]


VARIABLES = [
    "pontos",
    "rebotes",
    "assistencias",
    "roubos",
    "tocos",
    "faltas",
    "cestas_3_convertidas",
]

DECIMALS = 2


TARGETS = VARIABLES + ["erros"]

CANDIDATES = [
    "pontos",
    "arremessos_convertidos",
    "arremessos_tentados",
    "aproveitamento_arremessos",
    "cestas_3_convertidas",
    "cestas_3_tentadas",
    "aproveitamento_3pts",
    "lances_livres_convertidos",
    "lances_livres_tentados",
    "aproveitamento_lances_livres",
    "rebotes_ofensivos",
    "rebotes_defensivos",
    "rebotes",
    "assistencias",
    "roubos",
    "tocos",
    "erros",
    "faltas",
    "minutos",
    "vitoria",
]

CONTEXT = ["casa"]

WINDOW = 5

WINDOW_OPTIONS = [3, 5, 10]

RANDOM_STATE = 42

LEAGUE = "Liga"
