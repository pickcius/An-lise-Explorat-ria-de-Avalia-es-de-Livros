# Análise de Avaliações de Livros da Amazon

Projeto acadêmico em Python e Django para analisar avaliações de livros da Amazon utilizando Processamento de Linguagem Natural (PLN).

## O que o projeto faz

A aplicação utiliza a base `trabalho_topicos_2_livros/books-15k.csv` e apresenta as seguintes análises:

1. **Questão 1 — VADER:** calcula os sentimentos negativo, neutro, positivo e composto das avaliações.
2. **Questão 2 — Bag of Words:** transforma os textos em uma matriz com a frequência de cada palavra.
3. **Questão 3 — TF-IDF:** utiliza `TfidfVectorizer` para calcular os pesos TF-IDF das palavras.

As notas originais das avaliações são agrupadas em:

- Notas 1 e 2: **Ruim**
- Nota 3: **Neutro**
- Notas 4 e 5: **Bom**

## Como o projeto está organizado

Os arquivos principais do projeto estão em `trabalho_topicos_2_livros/`:

- `main.py`: executa o processamento das três questões.
- `manage.py`: inicia e gerencia o projeto Django.
- `dados/`: contém os CSVs gerados pelas análises.
- `graficos/`: contém os gráficos interativos em HTML produzidos pelo Plotly.
- `core/`: contém views, URLs e templates da aplicação Django.
- `requirements.txt`: lista as dependências necessárias.

Arquivos gerados:

- `dados/dados_vader.csv`
- `dados/dados_bag_of_words.csv`
- `dados/dados_tfidf.csv`
- `graficos/questao1_vader.html`
- `graficos/questao2_bag_of_words.html`
- `graficos/questao3_tfidf.html`

## Como funciona

O pipeline principal em `main.py`:

1. Carrega o arquivo de avaliações.
2. Limpa e prepara os textos.
3. Remove duplicatas e avaliações sem texto.
4. Preserva o identificador, o score e a classificação de cada avaliação.
5. Executa VADER, Bag of Words e TF-IDF.
6. Salva os CSVs e gera os gráficos HTML.

No TF-IDF, cada linha representa uma avaliação e cada coluna representa uma palavra. Os valores armazenados são os pesos TF-IDF calculados pelo Scikit-learn. O vocabulário é limitado a 1.000 termos com `max_features=1000`.

## Tecnologias utilizadas

- Python
- Django
- Pandas e NumPy
- NLTK/VADER
- Scikit-learn
- Plotly
- WordCloud

## Instalação

Na pasta `trabalho_topicos_2_livros`, crie e ative o ambiente virtual:

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Executar o processamento

```powershell
python main.py
```

Esse comando gera ou atualiza os CSVs em `dados/` e os gráficos em `graficos/`.

## Executar o projeto Django

```powershell
python manage.py runserver 8080
```

Acesse:

- Página inicial: `http://127.0.0.1:8080/`
- Questão 1 — VADER: `http://127.0.0.1:8080/questao/1-vader/`
- Questão 2 — Bag of Words: `http://127.0.0.1:8080/questao/2-bag-of-words/`
- Questão 3 — TF-IDF: `http://127.0.0.1:8080/questao/3-tfidf/`

A aplicação utiliza os arquivos HTML da pasta `graficos/` para mostrar os gráficos das três questões.

## Estado atual

O ambiente, as dependências e o banco de dados estão configurados. O pipeline gera os dados das três questões e a página TF-IDF está funcionando após a correção da conversão da matriz esparsa utilizada pelo gráfico.
