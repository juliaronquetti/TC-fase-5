"""Aplicação Streamlit para apoio à priorização do risco de defasagem."""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")

import pandas as pd
import streamlit as st

from src.modelo_risco import (
    ErroEntradaModelo,
    FEATURES,
    ORDEM_FAIXAS,
    ROTULOS_FEATURES,
    carregar_artefato,
    criar_modelo_csv,
    prever_dataframe,
    recomendar_acoes,
)


RAIZ = Path(__file__).resolve().parent
CAMINHO_DEMO = RAIZ / "dados_tratados" / "escores_risco_2025.csv"
CAMINHO_IMPORTANCIA = (
    RAIZ / "figuras" / "modelo" / "07_importancia_variaveis.png"
)

st.set_page_config(
    page_title="Radar de Risco Educacional",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --azul: #155A8A;
        --azul-escuro: #123B57;
        --azul-claro: #E8F1F7;
        --verde: #2E8B57;
        --laranja: #F28E2B;
        --vermelho: #C73E1D;
        --texto: #183B56;
    }
    .stApp { background: #F7FAFC; }
    .block-container {
        max-width: 1240px;
        padding-top: 1.7rem;
        padding-bottom: 3rem;
    }
    .hero {
        padding: 1.65rem 1.8rem;
        border-radius: 18px;
        color: white;
        background: linear-gradient(120deg, #123B57 0%, #155A8A 65%, #2E8B57 100%);
        box-shadow: 0 12px 30px rgba(21, 90, 138, 0.18);
        margin-bottom: 1.25rem;
    }
    .hero-kicker {
        font-size: .78rem;
        text-transform: uppercase;
        letter-spacing: .13em;
        opacity: .82;
        font-weight: 700;
    }
    .hero h1 {
        color: white;
        margin: .35rem 0 .25rem 0;
        font-size: 2.25rem;
    }
    .hero p {
        margin: 0;
        max-width: 850px;
        color: rgba(255, 255, 255, .9);
        font-size: 1.02rem;
    }
    .risk-card {
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        color: white;
        min-height: 132px;
        box-shadow: 0 8px 22px rgba(20, 45, 65, .12);
    }
    .risk-card small {
        opacity: .86;
        text-transform: uppercase;
        letter-spacing: .08em;
        font-weight: 700;
    }
    .risk-card .prob {
        font-size: 2.35rem;
        font-weight: 750;
        line-height: 1.1;
        margin: .25rem 0;
    }
    .risk-card .faixa { font-size: 1rem; font-weight: 650; }
    .risk-baixo { background: linear-gradient(135deg, #237A4B, #2E8B57); }
    .risk-atencao { background: linear-gradient(135deg, #C56E12, #F28E2B); }
    .risk-alto { background: linear-gradient(135deg, #A94727, #D86632); }
    .risk-critico { background: linear-gradient(135deg, #8D2217, #C73E1D); }
    .note {
        border-left: 4px solid var(--azul);
        background: var(--azul-claro);
        border-radius: 8px;
        padding: .85rem 1rem;
        color: var(--texto);
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #DDE7EE;
        padding: .8rem 1rem;
        border-radius: 12px;
    }
    [data-testid="stSidebar"] {
        background: #EEF4F8;
        border-right: 1px solid #D9E5EC;
    }
    div.stButton > button, div.stFormSubmitButton > button {
        border-radius: 10px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Carregando o modelo...")
def obter_artefato():
    return carregar_artefato()


def ler_csv(conteudo: bytes) -> pd.DataFrame:
    """Lê CSV com vírgula, ponto e vírgula ou separador detectável."""
    try:
        return pd.read_csv(BytesIO(conteudo))
    except Exception:
        return pd.read_csv(BytesIO(conteudo), sep=None, engine="python")


def nome_fase(numero: int) -> str:
    return "Alfa" if numero == 0 else f"Fase {numero}"


def exibir_rodape():
    st.divider()
    st.caption(
        "Ferramenta de apoio à priorização. A probabilidade não substitui "
        "avaliação pedagógica, psicossocial ou psicopedagógica."
    )


try:
    artefato = obter_artefato()
except Exception as erro:
    st.error(f"Não foi possível carregar o modelo: {erro}")
    st.stop()

metadata = artefato["metadata"]
metricas = metadata["metricas_teste"]
limiar_modelo = float(artefato["threshold"])

st.markdown(
    """
    <section class="hero">
        <div class="hero-kicker">Passos Mágicos · Datathon</div>
        <h1>Radar de Risco Educacional</h1>
        <p>
            Estime a probabilidade de defasagem no próximo ciclo e transforme
            o resultado em uma fila de acompanhamento responsável.
        </p>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("Configuração do alerta")
    limiar_usuario = st.slider(
        "Limiar de probabilidade",
        min_value=0.10,
        max_value=0.80,
        value=round(limiar_modelo, 2),
        step=0.01,
        help=(
            "O notebook escolheu 0,39 no treino. Reduzir o limiar aumenta "
            "a sensibilidade, mas também os falsos alertas."
        ),
    )
    st.caption(f"Limiar validado no notebook: {limiar_modelo:.2f}")
    st.divider()
    st.success("Modelo carregado")
    st.write(f"**Algoritmo:** {metadata['modelo']}")
    st.write("**Alvo:** risco de defasagem no próximo ciclo")
    st.write(f"**ROC-AUC temporal:** {metricas['roc_auc']:.3f}")
    st.divider()
    st.caption(
        "Gênero, nome, RA, turma e instituição não são usados na previsão."
    )

aba_individual, aba_lote, aba_modelo = st.tabs(
    ["Avaliação individual", "Priorização em lote", "Sobre o modelo"]
)

with aba_individual:
    st.subheader("Avaliação individual")
    st.write(
        "Preencha os indicadores mais recentes. O resultado representa a "
        "probabilidade estimada de defasagem no próximo ciclo anual."
    )

    with st.form("formulario_individual"):
        st.markdown("##### Contexto atual")
        contexto_1, contexto_2, contexto_3, contexto_4 = st.columns(4)
        with contexto_1:
            fase_num = st.selectbox(
                "Fase atual",
                options=list(range(10)),
                index=3,
                format_func=nome_fase,
            )
        with contexto_2:
            idade = st.number_input(
                "Idade", min_value=6, max_value=30, value=12, step=1
            )
        with contexto_3:
            tempo_programa = st.number_input(
                "Tempo no programa (anos)",
                min_value=0,
                max_value=10,
                value=1,
                step=1,
            )
        with contexto_4:
            defasagem_atual = st.slider(
                "Defasagem atual",
                min_value=-3,
                max_value=3,
                value=0,
                step=1,
                help=(
                    "Valor negativo indica que a fase atual está abaixo da "
                    "fase esperada."
                ),
            )

        st.markdown("##### Indicadores e desempenho")
        indicadores_1, indicadores_2, indicadores_3 = st.columns(3)
        with indicadores_1:
            iaa = st.slider(
                "Autoavaliação (IAA)", 0.0, 10.0, 8.75, 0.05
            )
            ieg = st.slider(
                "Engajamento (IEG)", 0.0, 10.0, 8.35, 0.05
            )
            ips = st.slider(
                "Aspectos psicossociais (IPS)", 0.0, 10.0, 7.50, 0.05
            )
        with indicadores_2:
            ida = st.slider(
                "Desempenho acadêmico (IDA)", 0.0, 10.0, 6.75, 0.05
            )
            ipv = st.slider(
                "Ponto de virada (IPV)", 0.0, 10.0, 7.50, 0.05
            )
            numero_avaliacoes = st.number_input(
                "Número de avaliações",
                min_value=0,
                max_value=10,
                value=3,
                step=1,
            )
        with indicadores_3:
            matematica = st.slider(
                "Nota de Matemática", 0.0, 10.0, 6.50, 0.05
            )
            portugues = st.slider(
                "Nota de Português", 0.0, 10.0, 6.50, 0.05
            )

        calcular = st.form_submit_button(
            "Calcular probabilidade", type="primary", width="stretch"
        )

    if calcular:
        st.session_state["ultima_entrada"] = {
            "fase_num": fase_num,
            "idade": idade,
            "tempo_programa": tempo_programa,
            "defasagem_atual": defasagem_atual,
            "iaa": iaa,
            "ieg": ieg,
            "ips": ips,
            "ida": ida,
            "ipv": ipv,
            "matematica": matematica,
            "portugues": portugues,
            "numero_avaliacoes": numero_avaliacoes,
        }

    if "ultima_entrada" in st.session_state:
        entrada = st.session_state["ultima_entrada"]
        resultado = prever_dataframe(
            pd.DataFrame([entrada]), artefato, limiar=limiar_usuario
        ).iloc[0]
        probabilidade = float(resultado["probabilidade_risco"])
        faixa = str(resultado["faixa_risco"])
        classe_css = {
            "Baixo": "risk-baixo",
            "Atenção": "risk-atencao",
            "Alto": "risk-alto",
            "Crítico": "risk-critico",
        }[faixa]

        st.divider()
        resultado_principal, resultado_detalhes = st.columns([1, 2])
        with resultado_principal:
            st.markdown(
                f"""
                <div class="risk-card {classe_css}">
                    <small>Probabilidade no próximo ciclo</small>
                    <div class="prob">{probabilidade:.1%}</div>
                    <div class="faixa">Faixa: {faixa}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(
                min(max(probabilidade, 0.0), 1.0),
                text=f"Limiar de alerta: {limiar_usuario:.0%}",
            )
        with resultado_detalhes:
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Alerta", "Sim" if resultado["alerta_modelo"] else "Não")
            col_b.metric("Situação atual", "Com defasagem" if entrada["defasagem_atual"] < 0 else "Sem defasagem")
            col_c.metric("Horizonte", "Próximo ciclo")

            st.markdown("##### Ações sugeridas para revisão da equipe")
            for recomendacao in recomendar_acoes(
                entrada, probabilidade, faixa
            ):
                st.write(f"- {recomendacao}")

        with st.expander("Ver os valores utilizados na previsão"):
            valores = pd.DataFrame(
                {
                    "Indicador": [
                        ROTULOS_FEATURES[coluna] for coluna in FEATURES
                    ],
                    "Valor": [entrada[coluna] for coluna in FEATURES],
                }
            )
            st.dataframe(valores, hide_index=True, width="stretch")

        st.markdown(
            """
            <div class="note">
                A previsão organiza prioridades. Ela não identifica a causa do
                risco e não deve gerar decisões automáticas sobre o aluno.
            </div>
            """,
            unsafe_allow_html=True,
        )

with aba_lote:
    st.subheader("Priorização em lote")
    st.write(
        "Envie um CSV com uma linha por aluno. Colunas extras, como "
        "`id_aluno` ou `ra`, serão preservadas no arquivo de saída."
    )

    modelo_csv = criar_modelo_csv()
    st.download_button(
        "Baixar modelo de CSV",
        data=modelo_csv.to_csv(index=False).encode("utf-8-sig"),
        file_name="modelo_entrada_risco.csv",
        mime="text/csv",
    )

    origem_1, origem_2 = st.columns([2, 1])
    with origem_1:
        arquivo_upload = st.file_uploader(
            "Arquivo CSV",
            type=["csv"],
            help="Valores ausentes são tratados pelo mesmo pipeline do modelo.",
        )
    with origem_2:
        usar_demo = st.checkbox(
            "Usar base 2024 de demonstração",
            value=False,
            disabled=not CAMINHO_DEMO.exists(),
        )

    dados_lote = None
    nome_saida = "predicoes_risco.csv"
    if arquivo_upload is not None:
        dados_lote = ler_csv(arquivo_upload.getvalue())
        nome_saida = f"predicoes_{Path(arquivo_upload.name).stem}.csv"
    elif usar_demo and CAMINHO_DEMO.exists():
        dados_lote = pd.read_csv(CAMINHO_DEMO, low_memory=False)
        nome_saida = "predicoes_base_2024.csv"

    if dados_lote is not None:
        try:
            resultado_lote = prever_dataframe(
                dados_lote, artefato, limiar=limiar_usuario
            ).sort_values("probabilidade_risco", ascending=False)

            resumo_1, resumo_2, resumo_3, resumo_4 = st.columns(4)
            resumo_1.metric("Alunos pontuados", f"{len(resultado_lote):,}")
            resumo_2.metric(
                "Probabilidade média",
                f"{resultado_lote['probabilidade_risco'].mean():.1%}",
            )
            resumo_3.metric(
                "Alertas",
                f"{int(resultado_lote['alerta_modelo'].sum()):,}",
            )
            resumo_4.metric(
                "Alertas (%)",
                f"{resultado_lote['alerta_modelo'].mean():.1%}",
            )

            distribuicao = (
                resultado_lote["faixa_risco"]
                .value_counts()
                .reindex(ORDEM_FAIXAS, fill_value=0)
                .rename_axis("Faixa")
                .to_frame("Alunos")
            )
            st.bar_chart(
                distribuicao,
                color="#155A8A",
                horizontal=True,
            )

            colunas_identificacao = [
                coluna
                for coluna in ["id_aluno", "ra"]
                if coluna in resultado_lote.columns
            ]
            colunas_exibicao = colunas_identificacao + [
                "probabilidade_risco",
                "faixa_risco",
                "alerta_modelo",
            ]
            st.dataframe(
                resultado_lote[colunas_exibicao],
                hide_index=True,
                width="stretch",
                column_config={
                    "probabilidade_risco": st.column_config.ProgressColumn(
                        "Probabilidade",
                        min_value=0.0,
                        max_value=1.0,
                        format="percent",
                    ),
                    "faixa_risco": "Faixa",
                    "alerta_modelo": st.column_config.CheckboxColumn("Alerta"),
                },
            )

            st.download_button(
                "Baixar resultados",
                data=resultado_lote.to_csv(index=False).encode("utf-8-sig"),
                file_name=nome_saida,
                mime="text/csv",
                type="primary",
            )
        except ErroEntradaModelo as erro:
            st.error(str(erro))
            with st.expander("Colunas esperadas"):
                st.write(", ".join(FEATURES))
        except Exception as erro:
            st.error(f"Não foi possível pontuar o arquivo: {erro}")
    else:
        st.info(
            "Envie um CSV ou selecione a base de demonstração para visualizar "
            "a fila priorizada."
        )

with aba_modelo:
    st.subheader("Transparência do modelo")
    st.write(
        "O modelo foi escolhido por validação cruzada em 2022→2023 e avaliado "
        "em um período posterior, 2023→2024."
    )

    metrica_1, metrica_2, metrica_3, metrica_4 = st.columns(4)
    metrica_1.metric("ROC-AUC", f"{metricas['roc_auc']:.3f}")
    metrica_2.metric("Recall", f"{metricas['recall']:.1%}")
    metrica_3.metric("Precisão", f"{metricas['precisao']:.1%}")
    metrica_4.metric("F1", f"{metricas['f1']:.3f}")

    coluna_metodo, coluna_limites = st.columns(2)
    with coluna_metodo:
        st.markdown("##### Como a previsão foi construída")
        st.write(
            "- **Alvo:** `defasagem_futuro < 0`.\n"
            "- **Algoritmo:** gradient boosting.\n"
            "- **Treino:** transição 2022→2023.\n"
            "- **Teste:** transição 2023→2024.\n"
            "- **Limiar validado:** 0,39.\n"
            "- **Variáveis:** 12 indicadores numéricos do ano atual."
        )
        st.info(
            "Entre os alunos sem defasagem atual, os 20% de maior escore "
            "concentraram 56% dos novos casos observados."
        )
    with coluna_limites:
        st.markdown("##### Limitações importantes")
        st.write(
            "- Há apenas duas transições anuais disponíveis.\n"
            "- A prevalência mudou entre os períodos.\n"
            "- Importância preditiva não significa causalidade.\n"
            "- O desempenho por gênero apresentou diferenças e deve ser "
            "monitorado.\n"
            "- O modelo precisa ser recalibrado quando novos ciclos forem "
            "adicionados."
        )

    st.markdown("##### Variáveis utilizadas")
    tabela_features = pd.DataFrame(
        {
            "Coluna": FEATURES,
            "Significado": [ROTULOS_FEATURES[coluna] for coluna in FEATURES],
        }
    )
    st.dataframe(tabela_features, hide_index=True, width="stretch")

    if CAMINHO_IMPORTANCIA.exists():
        st.markdown("##### Sinais que mais contribuíram no teste temporal")
        st.image(
            str(CAMINHO_IMPORTANCIA),
            caption=(
                "Importância por permutação. A medida indica associação "
                "preditiva, não efeito causal."
            ),
            width="stretch",
        )

exibir_rodape()
