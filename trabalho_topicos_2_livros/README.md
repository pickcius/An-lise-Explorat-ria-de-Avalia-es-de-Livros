# Análise Exploratória de Avaliações de Livros

Projeto Django para análise exploratória e Processamento de Linguagem Natural de avaliações da Amazon.

## Objetivo

A aplicação mantém o painel Django existente e incorpora três análises de PLN:

1. Análise de sentimentos com VADER.
2. Representação textual com Bag of Words.
3. Representação textual com TF-IDF.

## Tecnologias

- Python
- Django
- Pandas e NumPy
- NLTK/VADER
- Scikit-learn
- Plotly
- WordCloud

## Estrutura principal

```text
trabalho_topicos_2_livros/
├── analise_exploratoria_de_avaliacoes_de_livros2/
├── core/
├── templates/
├── dados/
├── graficos/
├── books-15k.csv
├── db.sqlite3
├── manage.py
├── main.py
├── requirements.txt
└── README.md
```

A base original disponível no projeto é `books-15k.csv` e permanece na raiz do projeto Django. Ela contém 15.000 avaliações. As colunas relevantes são `review/text` para o texto e `review/score` para a nota. Somente os CSV preparados e derivados ficam em `dados/`.

## Classificação

- Nota 1 ou 2: `Ruim`
- Nota 3: `Neutro`
- Nota 4 ou 5: `Bom`

## Questões implementadas

### Questão 1 — VADER

O pipeline calcula `neg`, `neu`, `pos` e `compound`, preservando o identificador, texto, score e classificação.

Arquivo: `dados/dados_vader.csv`.

### Questão 2 — Bag of Words

O texto é limpo, tokenizado e vetorizado com `CountVectorizer`. A matriz preserva identificação, score e classificação.

Arquivo: `dados/dados_bag_of_words.csv`.

### Questão 3 — TF-IDF

Os textos são vetorizados com `TfidfVectorizer`, mantendo o alinhamento das linhas e dos metadados.

Arquivo: `dados/dados_tfidf.csv`.

## Gráficos HTML

- `graficos/questao1_vader.html`
- `graficos/questao2_bag_of_words.html`
- `graficos/questao3_tfidf.html`

## Configuração do ambiente virtual

No Windows:

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Executar o pipeline PLN

Na raiz do projeto Django:

```powershell
python main.py
```

## Executar o Django

Na raiz do projeto Django:

```powershell
python manage.py migrate
python manage.py runserver
```

A aplicação fica disponível em `http://127.0.0.1:8000/`.

## Limitação do vocabulário

Para evitar matrizes densas excessivas, Bag of Words e TF-IDF usam `max_features=1000` e `min_df=2`. Essa configuração limita explicitamente o vocabulário; não descarrega registros silenciosamente.

O VADER é mais adequado ao inglês. O dataset disponível está predominantemente em inglês, portanto não foi realizada tradução automática dos textos.

## Organização dos Templates

O arquivo `templates/base.html` é o layout compartilhado do projeto. Os HTML específicos ficam em `core/templates/core/` porque pertencem ao aplicativo Django `core`. Eles devem continuar separados, pois apresentam páginas diferentes e reutilizam o mesmo layout base.

## Navegação

A navegação entre as páginas é feita através de três botões principais:

1. **Início**: Retorna à página principal do projeto.
2. **Análises**: Direciona para a página com as análises de PLN.
3. **Gráficos**: Leva à página com os gráficos das análises.
