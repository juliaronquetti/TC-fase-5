"""Carregamento, validação e inferência do modelo de risco de defasagem."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores.*",
    category=UserWarning,
)

import joblib
import numpy as np
import pandas as pd


RAIZ_PROJETO = Path(__file__).resolve().parents[1]
CAMINHO_MODELO_PADRAO = RAIZ_PROJETO / "modelos" / "modelo_risco_defasagem.joblib"

FEATURES = (
    "fase_num",
    "idade",
    "tempo_programa",
    "defasagem_atual",
    "iaa",
    "ieg",
    "ips",
    "ida",
    "ipv",
    "matematica",
    "portugues",
    "numero_avaliacoes",
)

ROTULOS_FEATURES = {
    "fase_num": "Fase atual",
    "idade": "Idade",
    "tempo_programa": "Tempo no programa",
    "defasagem_atual": "Defasagem atual",
    "iaa": "Autoavaliação (IAA)",
    "ieg": "Engajamento (IEG)",
    "ips": "Aspectos psicossociais (IPS)",
    "ida": "Desempenho acadêmico (IDA)",
    "ipv": "Ponto de virada (IPV)",
    "matematica": "Matemática",
    "portugues": "Português",
    "numero_avaliacoes": "Número de avaliações",
}

ORDEM_FAIXAS = ("Baixo", "Atenção", "Alto", "Crítico")


class ErroEntradaModelo(ValueError):
    """Erro legível para entradas incompatíveis com o modelo."""


def carregar_artefato(
    caminho: str | Path = CAMINHO_MODELO_PADRAO,
) -> dict[str, Any]:
    """Carrega e valida o pacote de modelo salvo pelo notebook 03."""
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {caminho}. "
            "Execute o notebook 03_modelo_risco.ipynb."
        )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Could not find the number of physical cores",
            category=UserWarning,
        )
        artefato = joblib.load(caminho)
    chaves_obrigatorias = {"pipeline", "features", "threshold", "metadata"}
    ausentes = chaves_obrigatorias.difference(artefato)
    if ausentes:
        raise RuntimeError(
            "Artefato do modelo incompleto. Chaves ausentes: "
            + ", ".join(sorted(ausentes))
        )

    features_artefato = tuple(artefato["features"])
    if features_artefato != FEATURES:
        raise RuntimeError(
            "As variáveis do aplicativo não correspondem às do modelo."
        )
    return artefato


def normalizar_entrada(dados: pd.DataFrame) -> pd.DataFrame:
    """Normaliza aliases, valida colunas e converte as features em números."""
    if not isinstance(dados, pd.DataFrame):
        raise TypeError("A entrada deve ser um DataFrame do pandas.")
    if dados.empty:
        raise ErroEntradaModelo("O arquivo não possui linhas para pontuar.")

    normalizado = dados.copy()
    if (
        "defasagem_atual" not in normalizado.columns
        and "defasagem" in normalizado.columns
    ):
        normalizado = normalizado.rename(
            columns={"defasagem": "defasagem_atual"}
        )

    colunas_ausentes = [coluna for coluna in FEATURES if coluna not in normalizado]
    if colunas_ausentes:
        rotulos = [ROTULOS_FEATURES[coluna] for coluna in colunas_ausentes]
        raise ErroEntradaModelo(
            "Faltam colunas obrigatórias: " + ", ".join(rotulos)
        )

    for coluna in FEATURES:
        original = normalizado[coluna]
        convertido = pd.to_numeric(original, errors="coerce")
        invalidos = original.notna() & convertido.isna()
        if invalidos.any():
            exemplos = original.loc[invalidos].astype(str).head(3).tolist()
            raise ErroEntradaModelo(
                f"A coluna '{ROTULOS_FEATURES[coluna]}' contém valores "
                f"não numéricos, como: {', '.join(exemplos)}."
            )
        normalizado[coluna] = convertido

    return normalizado


def classificar_faixa(probabilidade: float, limiar: float) -> str:
    """Converte a probabilidade em uma faixa operacional legível."""
    if probabilidade < min(0.25, limiar):
        return "Baixo"
    if probabilidade < limiar:
        return "Atenção"
    if probabilidade < 0.70:
        return "Alto"
    return "Crítico"


def prever_dataframe(
    dados: pd.DataFrame,
    artefato: dict[str, Any],
    limiar: float | None = None,
) -> pd.DataFrame:
    """Pontua uma ou mais linhas e preserva as colunas recebidas."""
    normalizado = normalizar_entrada(dados)
    limiar_usado = float(
        artefato["threshold"] if limiar is None else limiar
    )
    if not 0 < limiar_usado < 1:
        raise ErroEntradaModelo("O limiar precisa estar entre 0 e 1.")

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Could not find the number of physical cores",
            category=UserWarning,
        )
        probabilidades = artefato["pipeline"].predict_proba(
            normalizado[list(FEATURES)]
        )[:, 1]

    resultado = normalizado.copy()
    resultado["probabilidade_risco"] = probabilidades
    resultado["faixa_risco"] = [
        classificar_faixa(float(probabilidade), limiar_usado)
        for probabilidade in probabilidades
    ]
    resultado["alerta_modelo"] = (
        resultado["probabilidade_risco"] >= limiar_usado
    ).astype(int)
    resultado["limiar_utilizado"] = limiar_usado
    return resultado


def recomendar_acoes(
    entrada: dict[str, float],
    probabilidade: float,
    faixa: str,
) -> list[str]:
    """Gera orientações de acompanhamento sem atribuir causalidade."""
    recomendacoes: list[str] = []

    if faixa == "Baixo":
        recomendacoes.append(
            "Manter o acompanhamento regular e atualizar os indicadores no "
            "próximo ciclo."
        )
    elif faixa == "Atenção":
        recomendacoes.append(
            "Revisar a trajetória recente antes que o risco ultrapasse o "
            "limiar de alerta."
        )
    else:
        recomendacoes.append(
            "Priorizar uma avaliação humana e construir um plano de "
            "acompanhamento individual."
        )

    if entrada.get("defasagem_atual", 0) < 0:
        recomendacoes.append(
            "O aluno já apresenta defasagem: acompanhar permanência e "
            "possibilidade de agravamento no próximo ciclo."
        )
    if entrada.get("ida", 10) < 6:
        recomendacoes.append(
            "Investigar necessidades de apoio acadêmico, especialmente nas "
            "disciplinas com menor nota."
        )
    if entrada.get("ieg", 10) < 6:
        recomendacoes.append(
            "Conversar sobre participação e barreiras de engajamento nas "
            "atividades."
        )
    if entrada.get("ips", 10) < 6:
        recomendacoes.append(
            "Considerar escuta psicossocial pela equipe responsável, sem usar "
            "o escore como diagnóstico."
        )
    if entrada.get("ipv", 10) < 6:
        recomendacoes.append(
            "Acompanhar sinais ligados ao ponto de virada e à trajetória "
            "recente do aluno."
        )

    if probabilidade >= 0.70:
        recomendacoes.append(
            "Registrar a decisão e revisar o caso com prioridade, preservando "
            "a avaliação humana."
        )
    return recomendacoes


def criar_modelo_csv() -> pd.DataFrame:
    """Retorna uma linha de exemplo para o upload em lote."""
    return pd.DataFrame(
        [
            {
                "id_aluno": "exemplo_001",
                "fase_num": 3,
                "idade": 12,
                "tempo_programa": 1,
                "defasagem_atual": 0,
                "iaa": 8.75,
                "ieg": 8.33,
                "ips": 7.51,
                "ida": 6.75,
                "ipv": 7.50,
                "matematica": 6.50,
                "portugues": 6.50,
                "numero_avaliacoes": 3,
            }
        ]
    )
