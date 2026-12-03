"""Pipeline acadêmico de PLN para o dataset de avaliações de livros da Amazon."""

from pathlib import Path
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "books-15k.csv"
ALTERNATIVE_DATASET_PATH = BASE_DIR / "books-15.csv"
DATA_DIR = BASE_DIR / "dados"
GRAPH_DIR = BASE_DIR / "graficos"
MAX_VOCABULARY = 1000


def encontrar_dataset():
    """Encontra o CSV disponível sem alterar o arquivo original."""
    if DATASET_PATH.exists():
        return DATASET_PATH
    if ALTERNATIVE_DATASET_PATH.exists():
        return ALTERNATIVE_DATASET_PATH
    raise FileNotFoundError("Não foi encontrado 'books-15k.csv' nem 'books-15.csv'.")


def limpar_texto(texto):
    """Normaliza o texto para vetorização, mantendo as palavras relevantes."""
    if pd.isna(texto):
        return ""
    texto = str(texto).lower()
    texto = re.sub(r"[^a-záàâãéêíóôõúçü0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def detectar_idioma(df, coluna_texto):
    """Faz uma indicação prática do idioma predominante."""
    texto = " ".join(df[coluna_texto].dropna().astype(str).head(3000).str.lower())
    ingles = {"the", "and", "is", "of", "to", "in", "for", "it", "with", "this", "that", "book", "story", "read", "was"}
    portugues = {"que", "não", "uma", "para", "com", "livro", "leitura", "história", "foi", "muito", "este", "esta"}
    tokens = set(re.findall(r"[a-záàâãéêíóôõúç]+", texto))
    ing = len(tokens & ingles)
    por = len(tokens & portugues)
    return "inglês" if ing >= por else ("português" if por > 0 else "indeterminado")


def preparar_dados(caminho_csv):
    """Carrega, limpa e cria a classificação baseada no score."""
    df = pd.read_csv(caminho_csv, encoding="utf-8")

    texto_coluna = "review/text"
    score_coluna = "review/score"
    if texto_coluna not in df.columns:
        candidatos = [c for c in df.columns if "text" in c.lower() or "review" in c.lower()]
        raise KeyError(f"Não encontrei '{texto_coluna}'. Colunas semelhantes: {candidatos}")
    if score_coluna not in df.columns:
        candidatos = [c for c in df.columns if "score" in c.lower() or "nota" in c.lower()]
        raise KeyError(f"Não encontrei '{score_coluna}'. Colunas semelhantes: {candidatos}")

    print("Analisando estrutura da base...")
    print("- Colunas:", list(df.columns))
    print("- Linhas lidas:", len(df))
    print("- Nulos por coluna:", df.isna().sum().to_dict())
    print("- Registros duplicados exatos:", int(df.duplicated().sum()))
    print("- Duplicados por Id+texto:", int(df.duplicated(subset=["Id", texto_coluna], keep="first").sum()) if "Id" in df.columns else "não disponível")

    idioma = detectar_idioma(df, texto_coluna)
    print("- Idioma predominante identificado:", idioma)

    df[score_coluna] = pd.to_numeric(df[score_coluna], errors="coerce")
    df[texto_coluna] = df[texto_coluna].fillna("").astype(str).str.strip()
    if "review/summary" in df.columns:
        df["review/summary"] = df["review/summary"].fillna("").astype(str).str.strip()

    # Remove duplicatas exatas e duplicatas pelo identificador + texto da avaliação.
    df = df.drop_duplicates().reset_index(drop=True)
    if "Id" in df.columns:
        df = df.drop_duplicates(subset=["Id", texto_coluna], keep="first").reset_index(drop=True)

    df = df[df[texto_coluna].str.len() > 0].copy()
    df = df[df[score_coluna].between(1, 5)].copy()

    df["classificacao"] = pd.cut(
        df[score_coluna],
        bins=[0, 2, 3, 5],
        labels=["Ruim", "Neutro", "Bom"],
        include_lowest=True,
        right=True,
    ).astype(str)

    df["texto_limpo"] = df[texto_coluna].map(limpar_texto)
    df = df[df["texto_limpo"].str.len() > 0].reset_index(drop=True)

    if "Id" in df.columns:
        df["avaliacao_id"] = df["Id"]
    else:
        df["avaliacao_id"] = np.arange(1, len(df) + 1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saida = DATA_DIR / "dados_preparados.csv"
    df.to_csv(saida, index=False, encoding="utf-8")
    print("- Dados preparados:", saida)
    return df, texto_coluna, score_coluna, idioma


def configurar_sentimento():
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer
        import nltk
        nltk.download("vader_lexicon", quiet=True)
        return SentimentIntensityAnalyzer()
    except ImportError:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            return SentimentIntensityAnalyzer()
        except ImportError as exc:
            raise RuntimeError(
                "Instale uma implementação VADER: nltk ou vaderSentiment."
            ) from exc


def executar_vader(df, texto_coluna, score_coluna, idioma):
    """Gera a matriz VADER numérica da questão 1."""
    print("Executando a questão 1 — VADER...")
    if idioma != "inglês":
        print("AVISO: VADER é voltado ao inglês. Os resultados para outro idioma são indicativos.")

    # Usa a base original, sem remover ou desalinhar avaliações.
    df_original = pd.read_csv(DATASET_PATH, encoding="utf-8")
    textos = df_original[texto_coluna].fillna("").astype(str)
    scores = pd.to_numeric(df_original[score_coluna], errors="coerce")

    rotulos = pd.cut(
        scores,
        bins=[0, 2, 3, 5],
        labels=["ruim", "neutro", "bom"],
        include_lowest=True,
        right=True,
    ).astype(str)

    analyzer = configurar_sentimento()
    lexicon = {str(palavra).lower(): float(valor) for palavra, valor in analyzer.lexicon.items()}

    resultados = textos.map(analyzer.polarity_scores)
    vader_geral = pd.DataFrame({
        "neg": [r["neg"] for r in resultados],
        "neu": [r["neu"] for r in resultados],
        "pos": [r["pos"] for r in resultados],
        "compound": [r["compound"] for r in resultados],
    })

    # Vocabulário formado somente por palavras que aparecem no léxico real do VADER.
    frequencias = Counter()
    tokens_por_avaliacao = []
    for texto in textos:
        tokens = re.findall(r"(?u)[a-záàâãéêíóôõúçü]+(?:'[a-záàâãéêíóôõúçü]+)?", texto.lower())
        tokens_lexicos = [token for token in tokens if token in lexicon]
        tokens_por_avaliacao.append(tokens_lexicos)
        frequencias.update(set(tokens_lexicos))

    vocabulario = [palavra for palavra, _ in frequencias.most_common(MAX_VOCABULARY)]
    indice_vocabulario = {palavra: indice for indice, palavra in enumerate(vocabulario)}

    # Matriz esparsa durante o processamento. Cada ocorrência soma a pontuação real da palavra no léxico.
    linhas = []
    colunas = []
    valores = []
    for linha, tokens in enumerate(tokens_por_avaliacao):
        soma_por_coluna = Counter()
        for token in tokens:
            if token in indice_vocabulario:
                soma_por_coluna[token] += lexicon[token]
        for token, valor in soma_por_coluna.items():
            linhas.append(linha)
            colunas.append(indice_vocabulario[token])
            valores.append(float(valor))

    try:
        from scipy.sparse import csr_matrix
        matriz_esparsa = csr_matrix(
            (valores, (linhas, colunas)),
            shape=(len(df_original), len(vocabulario)),
            dtype=np.float32,
        )
        matriz_palavras = pd.DataFrame(
            matriz_esparsa.toarray(),
            columns=vocabulario,
            index=df_original.index,
        )
    except ImportError:
        matriz_palavras = pd.DataFrame(0.0, index=df_original.index, columns=vocabulario)
        for linha, tokens in enumerate(tokens_por_avaliacao):
            soma_por_coluna = Counter()
            for token in tokens:
                if token in indice_vocabulario:
                    soma_por_coluna[token] += lexicon[token]
            for token, valor in soma_por_coluna.items():
                matriz_palavras.iloc[linha, indice_vocabulario[token]] = float(valor)

    identificador = df_original["Id"] if "Id" in df_original.columns else pd.Series(range(1, len(df_original) + 1), name="Id")
    vader = pd.concat([
        identificador.rename("Id").reset_index(drop=True),
        scores.rename("score").reset_index(drop=True),
        rotulos.rename("rotulo").reset_index(drop=True),
        vader_geral.reset_index(drop=True),
        matriz_palavras.reset_index(drop=True),
    ], axis=1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saida = DATA_DIR / "1_vader_sentimentos.csv"
    vader.to_csv(saida, index=False, encoding="utf-8")

    # Remove a saída antiga para não manter uma versão paralela do mesmo resultado.
    saida_antiga = DATA_DIR / "dados_vader.csv"
    if saida_antiga.exists():
        saida_antiga.unlink()

    vader_num = vader[["neg", "neu", "pos", "compound"]].copy()
    vader_num["sentimento_vader_num"] = vader_num["compound"].map(
        lambda valor: 1 if valor >= 0.05 else (-1 if valor <= -0.05 else 0)
    )

    cores = {-1: "#ef4444", 0: "#a3a3a3", 1: "#22c55e"}
    nomes = {-1: "Negativo", 0: "Neutro", 1: "Positivo"}
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Distribuição pelo VADER", "Sentimento por classificação Amazon", "Distribuição de compound", "Índices médios por classificação")
    )

    counts = vader_num["sentimento_vader_num"].value_counts().reindex([-1, 0, 1], fill_value=0)
    fig.add_trace(go.Bar(x=[nomes[v] for v in counts.index], y=counts.values,
                         marker_color=[cores[v] for v in counts.index], name="Quantidade"), row=1, col=1)

    classificacao_num = pd.cut(scores, bins=[0, 2, 3, 5], labels=[-1, 0, 1], include_lowest=True, right=True).astype("Int64")
    cruzado = pd.crosstab(classificacao_num, vader_num["sentimento_vader_num"])
    for sentimento_num in [-1, 0, 1]:
        if sentimento_num in cruzado:
            fig.add_trace(go.Bar(
                x=[nomes.get(int(v), str(v)) for v in cruzado.index],
                y=cruzado[sentimento_num],
                name=nomes[sentimento_num],
                marker_color=cores[sentimento_num],
            ), row=1, col=2)

    fig.add_trace(go.Histogram(x=vader_num["compound"], nbinsx=40, marker_color="#3b82f6", name="compound"), row=2, col=1)

    medias_aux = vader_num[["neg", "neu", "pos"]].copy()
    medias_aux["classificacao_num"] = classificacao_num
    medias = medias_aux.groupby("classificacao_num", observed=True)[["neg", "neu", "pos"]].mean()
    for coluna, nome, cor in [("neg", "Negativo", cores[-1]), ("neu", "Neutro", cores[0]), ("pos", "Positivo", cores[1])]:
        fig.add_trace(go.Bar(
            x=[nomes.get(int(v), str(v)) for v in medias.index],
            y=medias[coluna],
            name=f"Índice {nome}",
            marker_color=cor,
        ), row=2, col=2)

    fig.update_layout(title="Questão 1 — Análise de sentimentos com VADER", barmode="group", template="plotly_white", height=820)
    fig.update_xaxes(title_text="Sentimento", row=1, col=1)
    fig.update_yaxes(title_text="Quantidade", row=1, col=1)
    fig.update_xaxes(title_text="Classificação da nota", row=1, col=2)
    fig.update_yaxes(title_text="Quantidade", row=1, col=2)
    fig.update_xaxes(title_text="Pontuação compound", row=2, col=1)
    fig.update_yaxes(title_text="Quantidade", row=2, col=1)
    fig.update_xaxes(title_text="Classificação da nota", row=2, col=2)
    fig.update_yaxes(title_text="Índice médio", row=2, col=2)

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    graficos = GRAPH_DIR / "questao1_vader.html"
    fig.write_html(graficos, include_plotlyjs="cdn", full_html=True)
    print("- CSV VADER por palavra:", saida)
    print("- Colunas numéricas VADER:", list(vader_geral.columns))
    print("- Vocabulário VADER:", len(vocabulario), "palavras")
    print("- Gráfico VADER:", graficos)


def adicionar_matriz_csv(df, matriz, vocabulario, nome_arquivo):
    """Exporta matriz alinhada aos registros por meio de colunas densas explicitamente nomeadas."""
    if not hasattr(matriz, "toarray"):
        raise TypeError("A matriz vetorial não oferece conversão para array denso.")

    matriz_densa = matriz.toarray().astype(np.float32)
    matriz_df = pd.DataFrame(matriz_densa, columns=list(vocabulario), index=df.index)
    resultado = df[["avaliacao_id", "review/score", "classificacao"]].copy().reset_index(drop=True)
    resultado = pd.concat([resultado, matriz_df.reset_index(drop=True)], axis=1)
    saida = DATA_DIR / nome_arquivo
    resultado.to_csv(saida, index=False, encoding="utf-8")
    print("- Matriz exportada:", saida)
    print("- Dimensões:", matriz.shape, "linhas x palavras")
    print("- Vocabulário limitado a", MAX_VOCABULARY, "termos por limitação de memória/documentada no README.")
    return matriz, matriz_df


def executar_bag_of_words(df, texto_coluna):
    print("Executando a questão 2 — Bag of Words...")
    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=MAX_VOCABULARY,
        token_pattern=r"(?u)\b[a-záàâãéêíóôõúçü][a-záàâãéêíóôõúçü0-9]*\b",
        min_df=2,
    )
    matriz = vectorizer.fit_transform(df[texto_coluna].fillna("").astype(str).map(limpar_texto))
    vocabulario = vectorizer.get_feature_names_out()
    matriz, matriz_df = adicionar_matriz_csv(df, matriz, vocabulario, "dados_bag_of_words.csv")

    frequencias = np.asarray(matriz.sum(axis=0)).ravel()
    top = pd.DataFrame({"palavra": vocabulario, "frequencia": frequencias}).sort_values("frequencia", ascending=False).head(25)

    fig = make_subplots(rows=1, cols=2, subplot_titles=("25 palavras mais frequentes", "Frequência por classificação"))
    fig.add_trace(go.Bar(x=top["frequencia"], y=top["palavra"], orientation="h", marker_color="#3b82f6", name="Frequência"), row=1, col=1)

    cores = {"Ruim": "#ef4444", "Neutro": "#a3a3a3", "Bom": "#22c55e"}
    termos = top["palavra"].head(12).tolist()
    for classificacao, cor in cores.items():
        indices = df["classificacao"].eq(classificacao).to_numpy(dtype=bool)
        if bool(indices.any()):
            valores = matriz_df.loc[indices, termos].sum(axis=0).to_numpy(dtype=float)
        else:
            valores = np.zeros(len(termos), dtype=float)
        fig.add_trace(go.Bar(
            x=list(termos),
            y=list(valores),
            name=classificacao,
            marker_color=cor,
        ), row=1, col=2)

    fig.update_layout(title="Questão 2 — Bag of Words", template="plotly_white", barmode="group", height=650)
    fig.update_xaxes(title_text="Frequência", row=1, col=1)
    fig.update_yaxes(title_text="Palavra", row=1, col=1, autorange="reversed")
    fig.update_xaxes(title_text="Palavra", row=1, col=2)
    fig.update_yaxes(title_text="Frequência", row=1, col=2)

    graficos = GRAPH_DIR / "questao2_bag_of_words.html"
    fig.write_html(graficos, include_plotlyjs="cdn", full_html=True)
    print("- Gráfico Bag of Words:", graficos)


def executar_tfidf(df, texto_coluna):
    print("Executando a questão 3 — TF-IDF...")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=MAX_VOCABULARY,
        token_pattern=r"(?u)\b[a-záàâãéêíóôõúçü][a-záàâãéêíóôõúçü0-9]*\b",
        min_df=2,
    )
    matriz = vectorizer.fit_transform(df[texto_coluna].fillna("").astype(str).map(limpar_texto))
    vocabulario = vectorizer.get_feature_names_out()
    matriz, matriz_df = adicionar_matriz_csv(df, matriz, vocabulario, "dados_tfidf.csv")

    pesos = matriz.max(axis=0).toarray().ravel()
    top = pd.DataFrame({
        "palavra": list(vocabulario),
        "peso_maximo": [float(valor) for valor in pesos],
    }).sort_values("peso_maximo", ascending=False).head(25).reset_index(drop=True)

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Maiores pesos TF-IDF", "Pesos médios por classificação"))
    fig.add_trace(go.Bar(
        x=[float(valor) for valor in top["peso_maximo"]],
        y=[str(valor) for valor in top["palavra"]],
        orientation="h",
        marker_color="#8b5cf6",
        name="Peso máximo",
    ), row=1, col=1)

    cores = {"Ruim": "#ef4444", "Neutro": "#a3a3a3", "Bom": "#22c55e"}
    termos = [str(valor) for valor in top["palavra"].head(12).tolist()]
    for classificacao, cor in cores.items():
        mascara = df["classificacao"].eq(classificacao).to_numpy(dtype=bool)
        if bool(mascara.any()):
            posicoes = np.flatnonzero(mascara)
            valores = matriz_df.iloc[posicoes][termos].mean(axis=0)
            valores_lista = [float(valor) for valor in valores.to_numpy().reshape(-1)]
        else:
            valores_lista = [0.0] * len(termos)
        fig.add_trace(go.Bar(
            x=list(termos),
            y=valores_lista,
            name=classificacao,
            marker_color=cor,
        ), row=1, col=2)

    fig.update_layout(title="Questão 3 — TF-IDF", template="plotly_white", barmode="group", height=650)
    fig.update_xaxes(title_text="Peso TF-IDF máximo", row=1, col=1)
    fig.update_yaxes(title_text="Palavra", row=1, col=1, autorange="reversed")
    fig.update_xaxes(title_text="Palavra", row=1, col=2)
    fig.update_yaxes(title_text="Peso médio TF-IDF", row=1, col=2)

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    graficos = GRAPH_DIR / "questao3_tfidf.html"
    fig.write_html(graficos, include_plotlyjs="cdn", full_html=True)
    print("- Gráfico TF-IDF:", graficos)


def validar_arquivos():
    obrigatorios = [
        DATA_DIR / "dados_preparados.csv",
        DATA_DIR / "1_vader_sentimentos.csv",
        DATA_DIR / "dados_bag_of_words.csv",
        DATA_DIR / "dados_tfidf.csv",
        GRAPH_DIR / "questao1_vader.html",
        GRAPH_DIR / "questao2_bag_of_words.html",
        GRAPH_DIR / "questao3_tfidf.html",
    ]
    print("Validando arquivos gerados...")
    for arquivo in obrigatorios:
        if not arquivo.exists() or arquivo.stat().st_size == 0:
            raise RuntimeError(f"Arquivo não foi gerado corretamente: {arquivo}")
        print("✓", arquivo.relative_to(BASE_DIR), f"({arquivo.stat().st_size / 1024:.1f} KB)")


def main():
    print("=" * 72)
    print("Pipeline de PLN — Avaliações de Livros da Amazon")
    print("=" * 72)
    try:
        caminho = encontrar_dataset()
        print("Dataset utilizado:", caminho.name)
        df, texto_coluna, score_coluna, idioma = preparar_dados(caminho)
        executar_vader(df, texto_coluna, score_coluna, idioma)
        executar_bag_of_words(df, texto_coluna)
        executar_tfidf(df, texto_coluna)
        validar_arquivos()
        print("Conclusão: todas as etapas foram executadas com sucesso.")
    except Exception as exc:
        print("ERRO:", exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
