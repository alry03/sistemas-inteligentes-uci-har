# Sistemas Inteligentes — Reconhecimento de Atividades Humanas

Projeto acadêmico de Sistemas Inteligentes para comparar modelos de classificação na base **Human Activity Recognition Using Smartphones (UCI HAR)**. O programa treina quatro classificadores, seleciona hiperparâmetros por validação cruzada agrupada por participante e avalia o desempenho no conjunto de teste oficial.

## Objetivo

Investigar o reconhecimento de seis atividades humanas a partir de atributos extraídos dos sensores de acelerômetro e giroscópio de um smartphone. O trabalho compara modelos clássicos de aprendizado de máquina e gera tabelas, relatórios e gráficos para análise.

## Base de dados

A base contém registros de 30 participantes realizando seis atividades, com 561 atributos por observação. Ela foi dividida pelos autores em conjuntos de treino e teste por participante. Os dados brutos **não são versionados neste repositório**; baixe-os da [página oficial da UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) e mantenha a atribuição e as condições de uso descritas pelos autores.

Após extrair o arquivo, coloque a pasta `UCI HAR Dataset` na raiz do projeto, ou em `data/raw/UCI HAR Dataset`. O script também reconhece os diretórios `train/` e `test/` diretamente na raiz. A estrutura esperada inclui:

```text
UCI HAR Dataset/
├── features.txt
├── activity_labels.txt
├── train/
│   ├── X_train.txt
│   ├── y_train.txt
│   └── subject_train.txt
└── test/
    ├── X_test.txt
    ├── y_test.txt
    └── subject_test.txt
```

A pasta completa extraída inclui ainda sinais inerciais e arquivos de descrição. O `.gitignore` exclui os dados brutos para manter o repositório leve.

## Modelos e metodologia

- Árvore de Decisão
- K vizinhos mais próximos (KNN)
- Random Forest
- Perceptron multicamadas (MLP)

A padronização é feita dentro de um `Pipeline`, ajustado separadamente em cada partição de treino. A busca de hiperparâmetros usa `GridSearchCV`, F1 macro e `GroupKFold` com os identificadores dos participantes, reduzindo vazamento entre pessoas durante a validação. O conjunto de teste oficial é usado apenas para a avaliação final. Para modelos com aleatoriedade, o script repete o ajuste com sementes diferentes e registra média e desvio padrão.

## Resultados incluídos

Os arquivos em `results/` são os resultados de uma execução já realizada. Nessa execução, o MLP obteve a maior F1 macro média no teste (**0,9455**) e acurácia média de **0,9453**. O desempenho pode variar conforme versões de bibliotecas e ambiente de execução.

Os artefatos incluem a comparação dos modelos, matrizes de confusão, relatório por classe e importâncias de atributos do Random Forest.

## Requisitos

- Python 3.10 ou superior
- Dependências listadas em `requirements.txt`
- Base UCI HAR baixada e extraída localmente

## Instalação e execução

Na raiz do projeto, crie um ambiente virtual e instale as dependências:

```bash
python -m venv .venv
```

Ative o ambiente:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux ou macOS
source .venv/bin/activate
```

Instale os pacotes e execute:

```bash
python -m pip install -r requirements.txt
python src/har_experimentos.py
```

Se a base estiver em outro local, informe o caminho como argumento:

```bash
python src/har_experimentos.py "caminho/para/UCI HAR Dataset"
```

Os resultados são gravados em `results/`, ao lado do projeto, e os arquivos existentes podem ser substituídos na próxima execução.

## Estrutura do repositório

```text
.
├── data/
│   └── README.md              # instruções para obter os dados
├── results/                   # resultados de referência já gerados
├── src/
│   └── har_experimentos.py    # pipeline de treinamento e análise
├── .gitignore
├── README.md
└── requirements.txt
```

## Citação e atribuição

A base foi criada por Jorge L. Reyes-Ortiz, Davide Anguita, Alessandro Ghio, Luca Oneto e Xavier Parra. Ao utilizar ou publicar resultados da base, consulte e cite a referência indicada na documentação oficial:

> Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra e Jorge L. Reyes-Ortiz. “A Public Domain Dataset for Human Activity Recognition Using Smartphones.” ESANN, 2013.

Consulte a [página da UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) e o `README.txt` da distribuição para detalhes de atribuição e condições de uso da base.

## Escopo

Este repositório documenta um projeto acadêmico. Os resultados apresentados são experimentais e não devem ser interpretados como validação para aplicações críticas.
