# NBA 2025-26: Cleveland Cavaliers e New York Knicks

Sistema web em Flask com a análise de uma base de jogos da temporada regular 2025-26 da NBA. O foco são o
**Cleveland Cavaliers** e o **New York Knicks**; os outros 28 times servem de comparação.

- **Projeto 1:** análise exploratória e de qualidade dos dados.
- **Projeto 2:** descoberta de padrões com 5 algoritmos de clustering (em `/projeto2/`).
- **Projeto 3:** seleção de variáveis para prever o próximo jogo, com 8 técnicas e um ranking híbrido (em `/projeto3/`).

Laboratório de Ciência de Dados · UFAPE 2026.2 · Prof. Ryan Azevedo

**Site publicado:** <https://projeto-nba.onrender.com>

## Como rodar localmente

Requisito: **Python 3.14** (testado com 3.14.5).

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python app.py
```

**Linux / macOS:**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Depois de instalado, o site sobe com **um único comando** (`python app.py`, dentro do ambiente) e fica em
<http://127.0.0.1:5000>. A primeira carga leva cerca de 10 segundos: os 7 métodos de detecção de outliers e os 5
algoritmos de clustering são calculados uma vez quando o site inicia.

## Seções do site

### Projeto 1

| Endereço | Conteúdo |
|---|---|
| `/` | Apresentação, os dois times principais e a grade com os 30 times |
| `/dados` | Tamanho da base, tipos das colunas e dicionário de dados |
| `/tratamento` | Conversão da data, novos nomes, colunas categóricas e exclusões para aprendizado de máquina |
| `/qualidade` | Valores especiais, correção dos percentuais, ausentes (MCAR/MAR/MNAR) e inconsistências |
| `/outliers` | Z-score, IQR, Grubbs, ECOD, K-NN, DBSCAN e LOF, coluna a coluna e em conjunto |
| `/descritiva` | Medidas descritivas, boxplot e gráficos de barras com z-score |
| `/assimetria` | Coeficiente de assimetria, histograma com KDE e boxplot |
| `/cv` | Coeficiente de variação e quadro-resumo |
| `/iqr` | Intervalo interquartil, robustez e conferência da regra de outliers |
| `/sintese` | Conclusões sobre o CLE e o NYK |
| `/time/<sigla>` | Resumo de cada time em relação à liga (ex.: `/time/CLE`) |

### Projeto 2

| Endereço | Conteúdo | Parte do enunciado |
|---|---|---|
| `/projeto2/` | Mapa das três partes | |
| `/projeto2/algoritmo/kmeans` | K-Means nas partidas: clusters, os 7 gráficos, silhouette por K | Parte 1 |
| `/projeto2/teoria/kmeans` | Teoria do K-Means com exemplos das partidas | Parte 1 |
| `/projeto2/algoritmo/<algo>` | Hierárquico, DBSCAN, GMM e Spectral (`hierarquico`, `dbscan`, `gmm`, `espectral`) | Parte 2 |
| `/projeto2/teoria/<algo>` | Teoria e matemática de cada algoritmo | Parte 2 |
| `/projeto2/comparacao` | Comparação dos 5 algoritmos e recomendação | Parte 2 |
| `/projeto2/liga/` | Respostas às 6 perguntas do enunciado com os 30 times | Parte 3 |
| `/projeto2/liga/algoritmo/<algo>` | Os 5 algoritmos com os 30 times | Parte 3 |
| `/projeto2/liga/comparacao` | Comparação dos 5 algoritmos com os 30 times | Parte 3 |

Nas páginas com seletores, escolha o time, o recorte, o K (ou o eps) e/ou a variável e clique em “Ver”.

### Projeto 3

| Endereço | Conteúdo | Item do enunciado |
|---|---|---|
| `/projeto3/` | O problema (prever o próximo jogo), alvos, candidatas e as técnicas | Contextualização |
| `/projeto3/metodo/<tecnica>` | Ranking de uma técnica: top 3/5/10, gráfico, régua, tabela de critérios e leitura (`pearson`, `spearman`, `pvalue`, `vif`, `mutual_info`, `random_forest`, `lasso`, `permutation`) | Implemente; top 3/5/10; tabela de critérios |
| `/projeto3/hibrido` | Ranking híbrido com as técnicas escolhidas, mapa de posições e estabilidade por bootstrap | Ranking híbrido |
| `/projeto3/problemas` | Os 12 itens do “Sempre verifique” e o tratamento das variáveis redundantes, inadequadas e problemáticas (antes → depois) | Variáveis problemáticas; Sempre verifique |
| `/projeto3/relatorio` | Critérios matemáticos, resultados de CLE, NYK e Liga, seleção × PCA, limitações e conclusões | Relatório técnico |

Em todas, o usuário escolhe o time (os 30 ou a “Liga”, com os 30 juntos), o alvo e, quando cabe, o top k e o conjunto
de variáveis (tratadas ou todas).

## Base de dados

`data/stats_times_regular_final.csv`: **2238 linhas × 28 colunas**, cada linha é um time em um jogo (30 times,
1119 jogos, de 21/10/2025 a 29/03/2026, 74 a 76 jogos por time). O arquivo original nunca é alterado: o tratamento
gera uma cópia em memória.

Variáveis analisadas: pontos (PTS), rebotes (REB), assistências (AST), roubos de bola (STL), tocos (BLK),
faltas (PF) e cestas de 3 convertidas (FG3M).

## Estrutura

```
projeto-nba/
├── app.py              # cria o site e as rotas do Projeto 1 (as rotas só chamam funções de analysis/)
├── projeto2.py         # rotas do Projeto 2 (Blueprint em /projeto2)
├── projeto3.py         # rotas do Projeto 3 (Blueprint em /projeto3)
├── config.py           # caminhos, times principais e variáveis analisadas
├── analysis/
│   ├── loader.py       # leitura do CSV
│   ├── dictionary.py   # dicionário de dados, jogos por time, siglas e logos
│   ├── cleaning.py     # tratamento: data, nomes, confronto, percentuais, exclusões
│   ├── quality.py      # valores especiais, domínio, ausentes e regras de consistência
│   ├── outliers.py     # os 7 métodos de detecção de outliers
│   ├── descriptive.py  # medidas descritivas, z-score e campanha dos times
│   ├── shape.py        # assimetria, CV e IQR
│   ├── charts.py       # gráficos Plotly e cores dos times
│   ├── formatting.py   # números com 2 casas e vírgula decimal
│   ├── features.py     # matrizes de partidas e de times e padronização (z-score)
│   ├── clustering.py   # os 5 algoritmos, métricas, nomes dos clusters e recomendação
│   ├── cluster_charts.py  # gráficos do Projeto 2
│   ├── league.py       # Parte 3: semelhança entre times, médias mensais e perfis
│   ├── selection_charts.py  # gráficos do Projeto 3
│   └── selection/      # Projeto 3: um módulo por técnica (pearson.py, spearman.py, pvalue.py, vif.py,
│                       # mutual_info.py, random_forest.py, lasso.py, permutation.py), dataset.py (X e y),
│                       # diagnostics.py (checklist), problems.py (tratamento), hybrid.py, report.py e
│                       # precompute.py (gera os resultados guardados em data/)
├── templates/          # páginas HTML (Jinja2); as dos Projetos 2 e 3 ficam em templates/projeto2/ e templates/projeto3/
├── static/style.css
├── data/               # base original e resultados guardados do Projeto 3
├── requirements.txt
├── .python-version     # versão do Python usada na hospedagem
└── render.yaml         # configuração da hospedagem no Render
```

## Principais decisões

- **Percentuais:** muitos vieram sem o “0,” (554 em vez de 0,554). Valores acima de 1 foram divididos por 1000 e
  validados recalculando cada um a partir de convertidos ÷ tentados.
- **Convenções:** desvio padrão amostral (n − 1); quartis por interpolação linear (os mesmos na tabela, no boxplot e
  no IQR); outliers por 1,5 × IQR e |z| > 3; assimetria de Fisher-Pearson ajustada; CV em percentual; 2 casas
  decimais.
- **Outliers:** nenhum foi removido, porque são jogos reais (parte deles com prorrogação). Os métodos multivariados
  rodam na liga inteira e depois são filtrados por time.
- **z-score dos times:** (média do time − média dos 30 times) ÷ desvio padrão entre os 30 times.
- **Exclusões para aprendizado de máquina:** identificadores, colunas acumuladas (vazamento de dados), confronto e data
  bruta. A análise do site usa a base tratada completa.

### Projeto 2

- **Padronização:** as 7 variáveis passam pelo `StandardScaler` antes de qualquer algoritmo; sem isso, os pontos
  (~115 por jogo) dominariam os tocos (~5) na distância.
- **Observação:** nas Partes 1 e 2, cada observação é uma partida de CLE e/ou NYK; na Parte 3, cada observação é um
  time, com a média por jogo na temporada.
- **Hiperparâmetros:** K = 2, 3 e 4; `k-means++` com `n_init = 10` e `random_state = 42` (resultado reprodutível);
  Ward no Hierárquico; DBSCAN com eps 2,00/2,25/2,50 escolhidos pelo gráfico de k-distância (min_samples 8 nas
  partidas e 4 nos times); GMM `spherical` (menor BIC estimável); Spectral com rede de vizinhos (10 nas partidas e
  5 nos times).
- **Nomes dos clusters:** cada critério do enunciado (maior pontuação, mais assistências, mais rebotes, mais cestas
  de 3, mais faltas) vai para o cluster com a maior média; o equilibrado é o cluster de centro mais perto da média
  geral.
- **Recomendação:** maior silhouette; quando outras configurações ficam a menos de 0,02, vence a que mais concorda
  com os outros algoritmos (Adjusted Rand Index).
- **Resultado principal:** todos os silhouettes ficam abaixo de 0,25, faixa sem estrutura forte de grupos; os
  clusters são lidos como perfis (mais ofensivo, mais faltas etc.), não como tipos bem separados.

### Projeto 3

- **Problema:** prever o valor do alvo no **próximo jogo**. X = média de cada estatística nos 5 jogos anteriores do
  próprio time (`shift(1)`: o jogo previsto nunca entra) + mando de campo. Usar as estatísticas do próprio jogo seria
  vazamento de dados (pontos = 2 × arremessos convertidos + cestas de 3 + lances livres).
- **8 técnicas**, cada uma num módulo independente com a mesma saída (`variavel`, `score`, `posicao`, `criterio`,
  `passa`): Pearson, Spearman, p-value (OLS), VIF, Informação Mútua, Random Forest, LASSO e Permutation Importance.
  Cada técnica tem uma **régua** própria (valor crítico de r, p < 0,05, VIF ≤ 10, ruído, sondas aleatórias, coeficiente
  ≠ 0, piora em 4 de 5 períodos), que separa a variável útil da que só ficou à frente das outras.
- **Tratamento antes da seleção:** saem as variáveis quase constantes e, uma por vez, a de maior VIF, até todas ficarem
  com VIF ≤ 10; a média do próprio alvo nunca sai. As páginas usam as variáveis tratadas por padrão; “todas” fica para
  comparação.
- **Ranking híbrido:** posição média nas técnicas escolhidas (desempate: presença no top k), com estabilidade medida em
  20 amostras bootstrap: nas variáveis tratadas entram 6 técnicas (a Permutation fica fora pelo custo e a Mutual Information porque jogos
  repetidos no sorteio inflam o estimador); em “todas”, só
  Pearson, Spearman, p-value e VIF.
- **Times e Liga:** qualquer um dos 30 times ou a Liga (os 30 juntos, com as médias calculadas dentro de cada time).
- **Resultados guardados:** o servidor gratuito é lento demais para calcular a Permutation Importance na hora (passava de
  120 s). Por isso os rankings das 8 técnicas, o tratamento e os sorteios do bootstrap de todos os times e alvos ficam em
  `data/rankings_projeto3.csv.gz`, `data/tratamento_projeto3.json.gz` e `data/bootstrap_projeto3.npz`, gerados por
  `python -m analysis.selection.precompute` (cerca de 20 minutos num PC de 12 núcleos). O resultado é idêntico ao calculado na hora
  (`random_state` fixo); se a base ou uma técnica mudar, é preciso rodar o comando de novo. Sem os arquivos, o site
  calcula tudo na hora.

## Hospedagem

O site está configurado para o [Render](https://render.com) (plano gratuito) pelo arquivo `render.yaml`:

- instalação: `pip install -r requirements.txt`
- execução: `gunicorn app:app --workers 1 --timeout 120`
- memória usada: cerca de 300 MB (o limite do plano gratuito é 512 MB)

Cada `git push` no ramo `main` atualiza o site publicado. No plano gratuito, o site “dorme” após cerca de 15 minutos
sem visitas, e o primeiro acesso depois disso leva até 1 minuto.

## Créditos

- Logos dos times e fotos de Donovan Mitchell e Jalen Brunson: marcas registradas e imagens da NBA e dos times,
  carregadas de cdn.nba.com e usadas apenas com fins educacionais.
- Cores dos times: [teamcolorcodes.com](https://teamcolorcodes.com/nba-team-color-codes/).
