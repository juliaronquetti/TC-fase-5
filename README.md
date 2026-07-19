# Datathon Passos Mágicos — Previsão de Risco de Defasagem

Projeto desenvolvido para o Datathon da Pós-Tech, com dados educacionais da Associação Passos Mágicos referentes aos anos de 2022, 2023 e 2024.

O trabalho combina análise exploratória, storytelling, acompanhamento longitudinal e machine learning para compreender a evolução dos alunos e estimar a probabilidade de risco de defasagem no próximo ciclo.

## Aplicação publicada

- **Streamlit:** https://juliaronquetti-tc-fase-5-app-o20feh.streamlit.app/
- **Repositório:** [github.com/juliaronquetti/TC-fase-5](https://github.com/juliaronquetti/TC-fase-5)
- **Relatório completo:** [Relatório com perguntas, respostas e evidências](entregaveis/Relatorio_Editavel_Datathon_Perguntas_Respostas_Evidencias.docx)

## Contexto

A Associação Passos Mágicos atua na transformação da vida de crianças e jovens em situação de vulnerabilidade social por meio da educação. A base PEDE reúne indicadores acadêmicos, de engajamento, autoavaliação, aspectos psicossociais, avaliações psicopedagógicas e adequação de fase.

O projeto procura responder a duas necessidades:

1. compreender como os indicadores e a defasagem evoluem ao longo do tempo;
2. identificar antecipadamente alunos que podem entrar ou permanecer em risco de defasagem.

## Objetivo

Construir uma análise longitudinal e um modelo preditivo capaz de gerar uma probabilidade de risco de defasagem para o próximo ano. O resultado é disponibilizado em uma aplicação Streamlit para apoiar a priorização do acompanhamento humano.

O modelo não substitui a avaliação pedagógica, psicossocial ou psicopedagógica. A probabilidade funciona como um sinal de apoio à equipe responsável.

## Base de dados

A unidade de análise adotada é **aluno-ano**.

| Informação | Resultado |
|---|---:|
| Registros aluno-ano | 3.030 |
| Alunos distintos | 1.661 |
| Período analisado | 2022–2024 |
| Variáveis na base longitudinal | 40 |
| Registros em 2022 | 860 |
| Registros em 2023 | 1.014 |
| Registros em 2024 | 1.156 |

Os principais indicadores analisados são:

| Indicador | Interpretação |
|---|---|
| IAN | Adequação do nível/fase do aluno |
| IDA | Desempenho acadêmico |
| IEG | Engajamento nas atividades |
| IAA | Autoavaliação |
| IPS | Aspectos psicossociais |
| IPP | Aspectos psicopedagógicos |
| IPV | Ponto de virada |
| INDE | Índice de Desenvolvimento Educacional |

## Eixos de análise

As perguntas do enunciado foram organizadas em quatro eixos para tornar a apresentação dos resultados mais clara.

### 1. Defasagem e desempenho

Analisa IAN, defasagem, IDA e INDE. A parcela de alunos com alguma defasagem caiu de **69,9% em 2022 para 46,2% em 2024**. O IDA mediano passou de **6,30 em 2022 para 6,80 em 2023**, com leve recuo para **6,75 em 2024**.

![Perfil de defasagem por ano](figuras/storytelling/01_perfil_defasagem.png)

### 2. Engajamento, autoavaliação e aspectos psicossociais

Compara IEG, IAA, IPS e IPP com desempenho e ponto de virada. O engajamento apresentou associação positiva moderada com IDA e IPV em todos os anos. A autoavaliação mostrou associação mais fraca com o desempenho observado.

### 3. INDE e ponto de virada

Investiga quais indicadores estão mais associados ao IPV e quais combinações aparecem nos maiores valores do INDE. IDA e IEG estiveram entre as associações mais relevantes com o IPV, enquanto o IPP se destacou em 2024.

### 4. Evolução longitudinal e efetividade

Acompanha os mesmos alunos em anos consecutivos. Entre os alunos pareados, **30,8% melhoraram a adequação de fase em 2022–2023** e **40,9% melhoraram em 2023–2024**. Os demais indicadores não apresentaram uma trajetória uniforme.

## Variável dependente

A variável prevista pelo modelo é:

```text
alvo_risco_proximo_ano = 1 quando defasagem_futuro < 0
alvo_risco_proximo_ano = 0 caso contrário
```

Assim, os indicadores observados no ano atual são usados para estimar a probabilidade de o aluno apresentar defasagem no ano seguinte.

O campo de defasagem existente na base representa a situação observada em cada ano. Para o treinamento supervisionado, foi necessário relacionar a situação atual do aluno com sua situação no ciclo seguinte.

## Modelo preditivo

Foram comparados:

- baseline;
- regressão logística;
- gradient boosting.

O **gradient boosting** apresentou o melhor desempenho na validação e foi escolhido para a aplicação.

### Estratégia temporal

- Transição 2022→2023: desenvolvimento, validação interna e escolha do modelo;
- Transição 2023→2024: teste temporal final;
- o período de teste não foi usado para escolher o algoritmo ou o limiar;
- após a avaliação, o artefato utilizado no deploy foi ajustado com as transições disponíveis.

Essa separação reduz o risco de vazamento temporal e representa melhor o uso real do modelo em um novo ciclo.

### Variáveis utilizadas

- fase atual;
- idade;
- tempo no programa;
- defasagem atual;
- IAA;
- IEG;
- IPS;
- IDA;
- IPV;
- notas de Matemática e Português;
- número de avaliações.

Nome, RA, turma, instituição e gênero não são utilizados para produzir a previsão.

### Desempenho no teste temporal

| Métrica | Resultado |
|---|---:|
| ROC-AUC | 0,896 |
| Average Precision | 0,848 |
| Acurácia | 81,3% |
| Acurácia balanceada | 81,5% |
| Precisão | 73,9% |
| Recall | 82,8% |
| F1-score | 0,781 |
| Brier Score | 0,132 |

O limiar operacional escolhido foi **0,39**. Probabilidades iguais ou superiores a esse valor geram um alerta para revisão humana.

Entre os alunos sem defasagem atual, a priorização dos 20% com maiores probabilidades reuniu 74 alunos e encontrou 47 novos casos, capturando **56,0% dos eventos observados**, com lift de **2,8 vezes** em relação a uma seleção aleatória.

![Importância das variáveis do modelo](figuras/modelo/07_importancia_variaveis.png)

## Aplicação Streamlit

O **Radar de Risco Educacional** possui três áreas:

1. **Avaliação individual:** recebe os indicadores de um aluno e apresenta probabilidade, faixa de risco e recomendações;
2. **Priorização em lote:** permite enviar um CSV, pontuar vários registros e baixar a fila ordenada;
3. **Sobre o modelo:** apresenta métricas, variáveis, limitações e orientações para uso responsável.

O usuário também pode ajustar o limiar de alerta conforme a capacidade de acompanhamento. Reduzir o limiar aumenta a sensibilidade, mas também tende a aumentar os falsos alertas.

## Como executar localmente

### 1. Clonar o repositório

```bash
git clone https://github.com/juliaronquetti/TC-fase-5.git
cd TC-fase-5
```

### 2. Criar e ativar o ambiente virtual

No Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

No Linux ou macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Instalar as dependências

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Executar a aplicação

```bash
python -m streamlit run app.py
```

O Streamlit exibirá o endereço local da aplicação no terminal, normalmente `http://localhost:8501`.

## Como reproduzir as análises

Execute os notebooks na seguinte ordem:

1. [`01_eda_qualidade.ipynb`](notebooks/01_eda_qualidade.ipynb) — leitura, tratamento, qualidade e criação da base longitudinal;
2. [`02_analise_storytelling.ipynb`](notebooks/02_analise_storytelling.ipynb) — perguntas do enunciado, gráficos e análise longitudinal;
3. [`03_modelo_risco.ipynb`](notebooks/03_modelo_risco.ipynb) — criação do alvo, validação temporal, treinamento e exportação do modelo.

O modelo treinado usado pela aplicação está em:

```text
modelos/modelo_risco_defasagem.joblib
```

## Estrutura do projeto

```text
TC-fase-5/
├── app.py
├── requirements.txt
├── notebooks/
│   ├── 01_eda_qualidade.ipynb
│   ├── 02_analise_storytelling.ipynb
│   └── 03_modelo_risco.ipynb
├── src/
│   └── modelo_risco.py
├── modelos/
│   ├── modelo_risco_defasagem.joblib
│   └── modelo_risco_metadata.json
├── dados_tratados/
├── figuras/
│   ├── storytelling/
│   └── modelo/
├── entregaveis/
├── materiais_originais/
└── tests/
```

## Principais arquivos

| Arquivo | Finalidade |
|---|---|
| `app.py` | Aplicação Streamlit |
| `src/modelo_risco.py` | Validação das entradas, inferência e recomendações |
| `notebooks/01_eda_qualidade.ipynb` | EDA e preparação dos dados |
| `notebooks/02_analise_storytelling.ipynb` | Respostas analíticas e storytelling |
| `notebooks/03_modelo_risco.ipynb` | Modelo preditivo e avaliação |
| `modelos/modelo_risco_defasagem.joblib` | Pipeline treinado |
| `modelos/modelo_risco_metadata.json` | Metadados e métricas |
| `entregaveis/Relatorio_Editavel_Datathon_Perguntas_Respostas_Evidencias.docx` | Relatório completo |

## Limitações

- existem apenas duas transições anuais rotuladas;
- a composição da base e a cobertura dos indicadores mudam entre os anos;
- o IPP não estava disponível em 2022 e não foi utilizado no modelo;
- as relações encontradas são associativas e preditivas, não necessariamente causais;
- o desempenho deve ser acompanhado em novos ciclos;
- diferenças de desempenho entre grupos devem motivar monitoramento e investigação;
- todo alerta precisa ser contextualizado e revisado por profissionais responsáveis.

## Uso responsável

A probabilidade não deve ser usada para excluir, punir ou tomar decisões automáticas sobre alunos. Sua finalidade é organizar uma fila de acompanhamento, apoiar a equipe e permitir que os casos com maior sinal de risco sejam analisados com antecedência.

