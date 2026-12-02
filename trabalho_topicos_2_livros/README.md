# Análise Exploratória de Avaliações de Livros

Projeto Django existente com um pipeline acadêmico independente de PLN em `main.py`.

## Base utilizada

O projeto contém o arquivo real `books-15k.csv`. Ele possui as seguintes colunas principais:

- `Id`: identificador da avaliação
- `Title`: título do livro
- `Price`: preço
- `User_id`: identificador do usuário
- `profileName`: nome do perfil
- `review/helpfulness`: utilidade da avaliação
- `review/score`: nota original
- `review/time`: timestamp da avaliação
- `review/summary`: resumo
- `review/text`: texto completo da avaliação

A coluna usada como texto é `review/text` e a coluna usada como nota é `review/score`.

## Execução

Instale as dependências e execute o programa diretamente, sem criar ou ativar um ambiente virtual:

```powershell
pip install -r requirements.txt
python main.py
```

Caso `python` não esteja configurado no Windows, utilize o executável Python instalado no sistema.

## Técnica de classificação

A coluna `classificacao` é criada pelas regras:

- notas 1 ou 2: `Ruim`
- nota 3: `Neutro`
- notas 4 ou 5: `Bom`

## Arquivos gerados

### Dados

- `dados/dados_preparados.csv`
- `dados/dados_vader.csv`
- `dados/dados_bag_of_words.csv`
- `dados/dados_tfidf.csv`

### Gráficos interativos

- `graficos/questao1_vader.html`
- `graficos/questao2_bag_of_words.html`
- `graficos/questao3_tfidf.html`

## Configuração e limitações

- Bag of Words e TF-IDF usam `CountVectorizer` e `TfidfVectorizer` do scikit-learn.
- Os textos são convertidos para minúsculas e limpos por meio de expressão regular.
- Foram configuradas stopwords em inglês, pois a base predominante é em inglês.
- VADER é aplicado diretamente ao texto original. Não houve tradução automática.
- Para controlar memória e tamanho dos artefatos, o vocabulário é limitado às 1.000 palavras mais frequentes entre os documentos (`max_features=1000`) e termos com ocorrência mínima em dois documentos (`min_df=2`). Essa configuração é aplicada igualmente ao Bag of Words e ao TF-IDF.
