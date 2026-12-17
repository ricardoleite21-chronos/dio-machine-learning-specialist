# Machine Learning Specialist | DIO

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![R](https://img.shields.io/badge/R-4.6.2-276DC3?logo=r&logoColor=white)
![Scilab](https://img.shields.io/badge/Scilab-2025.1-326CE5)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.16-D00000?logo=keras&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.12-5C3EE8?logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLOv8n-CPU-0055A4)
![Streamlit](https://img.shields.io/badge/Streamlit-1.52-FF4B4B?logo=streamlit&logoColor=white)
![DIO](https://img.shields.io/badge/DIO-Forma%C3%A7%C3%A3o%20%7C%2092h-EC407A)
![Tests](https://img.shields.io/badge/Testes%20locais-35%20aprovados-238636)
[![License](https://img.shields.io/badge/Licen%C3%A7a-MIT-2D6A4F)](LICENSE)

Laboratório técnico de **Machine Learning, Deep Learning e Visão Computacional**, constituído por oito módulos práticos, com experimentos reproduzíveis, avaliação estatística, algoritmos bioinspirados, frameworks de redes neurais, visão computacional e processamento de linguagem natural.

**Autor:** Ricardo Oliveira Junqueira Leite

Este repositório foi organizado posteriormente à conclusão da **Formação Machine Learning Specialist da DIO**. Os experimentos são implementações complementares de portfólio, não cópias de submissões originais de 2022 nem material oficial da instituição.

## 1. Certificação

| Informação | Detalhe |
|---|---|
| Instituição | Digital Innovation One (DIO) |
| Formação | Machine Learning Specialist |
| Carga horária | **92 horas** |
| Conclusão | 23/08/2022 |
| Credencial | 672A55DA |
| Certificado | [Documento original](docs/certificates/certificate-dio.pdf) |
| Matriz curricular | [Página oficial](https://www.dio.me/curso-machine-learning) |

O certificado confirma a data e a carga horária. A matriz atualmente publicada contém oito módulos (59 atividades). A edição histórica completa aula a aula de 2022 não foi recuperada; o [alinhamento curricular](docs/curriculum.md) diferencia referências oficiais, relatos públicos e extensões.

## 2. Organização por módulos

| Módulo | Atividades divulgadas | Implementações do laboratório |
|---|---:|---|
| [01 — Introdução ao Machine Learning](01-machine-learning-fundamentals/) | 8 | Perceptron, SVM, MLP, algoritmo genético |
| [02 — Programação para Machine Learning](02-programming-for-machine-learning/) | 9 | Python, Pandas, R, Scilab, Jupyter |
| [03 — Algoritmos de Treinamento](03-training-algorithms/) | 7 | Classificação, regressão, K-Means, PCA, Q-learning |
| [04 — Teoria do Aprendizado Estatístico](04-statistical-learning/) | 6 | GridSearchCV, validação cruzada, métricas e IC |
| [05 — Fundamentos e Práticas de Deep Learning](05-deep-learning/) | 7 | CNN, transferência de aprendizado e segmentação |
| [06 — Frameworks de Deep Learning](06-deep-learning-frameworks/) | 7 | TensorFlow/Keras e PyTorch |
| [07 — Processamento de Imagens](07-image-processing/) | 8 | OpenCV, filtros, bordas, Otsu, PCA |
| [08 — Visão Computacional](08-computer-vision/) | 7 | YOLOv8n, rastreamento, avatares, recomendação visual e PLN |

## 3. Projetos práticos integrados

- **Classificação e seleção de atributos:** treinamento de múltiplos modelos e algoritmo genético com validação interna.
- **Regressão multiplataforma:** cálculo independente de OLS em Python, R e Scilab, com a mesma base de treino e teste.
- **Avaliação de aprendizado:** seleção de hiperparâmetros em CV, matriz de confusão, macro-F1 e bootstrap de acurácia.
- **Transfer Learning:** CNN pré-treinada localmente e transferência para tarefa distinta (paridade de dígitos).
- **Redução de dimensionalidade e segmentação:** PCA, transformação e filtros OpenCV, CNN semântica.
- **Detecção e rastreamento:** criação de dados anotados e treinamento real de YOLOv8n; rastreamento de formas em sequência.
- **Similaridade e recomendação:** vizinhos por cosseno e demonstração de correspondência de avatares fictícios.
- **Assistente virtual:** classificação de intenções e respostas em português; síntese e reconhecimento de uma frase genérica validados separadamente.

## 4. Arquitetura

```mermaid
flowchart LR
    A[Dados públicos: dígitos e regressão] --> B[Preparação e divisão]
    S[Geradores sintéticos] --> B
    B --> C[ML clássico / R / Scilab]
    B --> D[TensorFlow e PyTorch]
    B --> E[OpenCV e YOLO]
    T[Frases de treino e teste] --> F[Assistente PLN]
    C --> G[Métricas e evidências]
    D --> G
    E --> G
    F --> G
    G --> H[Dashboard Streamlit]
    G --> I[Notebook e relatório]
```

## 5. Resultados de execuções reais

| Experimento | Conjunto | Métrica obtida |
|---|---|---:|
| SVM RBF — fundamentos | Dígitos, teste reservado | Acurácia **99,44%** |
| SVM com GridSearchCV | Dígitos, teste reservado | Macro F1 **98,05%** |
| MLP TensorFlow/Keras | Dígitos, teste reservado | Acurácia **96,67%** |
| MLP PyTorch | Dígitos, teste reservado | Acurácia **96,67%** |
| CNN — classificação de dígitos | Dígitos, teste reservado | Acurácia **95,28%** |
| Transferência congelada — paridade | Dígitos, teste reservado | Acurácia **91,11%** |
| CNN do zero — paridade | Mesmo teste | Acurácia **96,39%** |
| CNN — segmentação | Formas sintéticas | IoU **98,79%** |
| YOLOv8n | 40 imagens sintéticas reservadas | mAP@50 **91,62%**, mAP@50:95 **80,52%** |
| Recomendação de imagens | Dígitos, 360 consultas | Precisão@5 **96,33%** |
| Assistente PLN | 12 frases de teste | Acurácia com abstenção **100%** |

Os números representam experimentos pequenos e didáticos, não desempenho
generalizável. A transferência com encoder congelado ficou abaixo da CNN do
zero na tarefa-alvo; o resultado negativo foi mantido, sem seleção retrospectiva
para aparentar ganho. A elevada acurácia de PLN decorre de uma base pequena.

### Validação por três linguagens

| Python (scikit-learn) | R (lm) | Scilab (álgebra linear) |
|---:|---:|---:|
| 53,8534458368 | 53,8534458368 | 53,8534458368 |

RMSE independente no mesmo teste de 89 amostras do dataset de regressão. O exemplo
não é uma aplicação clínica.

### Matriz de confusão

![Matriz de confusão em teste de dígitos](evidence/confusion-matrix.png)

### Deep Learning e segmentação

![Segmentação semântica CNN de imagens sintéticas](evidence/segmentation.png)

### Detecção YOLOv8n

![Predições reais de formas sintéticas no conjunto de teste](evidence/yolo-predictions.png)

### Recomendação por imagens

![Recuperação de dígitos visualmente semelhantes](evidence/image-recommendation.png)

[Relatório executivo e qualidade](docs/quality-assessment.md) · [Dados e governança](docs/data-and-governance.md)

## 6. Executar localmente

**Ambiente de referência:** Linux x86_64, Python 3.12. O modo básico e o dashboard não carregam TensorFlow ou PyTorch.

Extraia o repositório e, na raiz:

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instalação e dashboard:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

O dashboard lê evidências incluídas ao baixar o repositório e oferece um assistente
local. Não é necessário repetir os treinamentos para explorar os resultados.

### Módulos clássicos e OpenCV

```bash
python -m ml_specialist.runner --module 1
python -m ml_specialist.runner --module 2
python -m ml_specialist.runner --module 3
python -m ml_specialist.runner --module 4
python -m ml_specialist.runner --module 7
```

Os resultados são salvos em `outputs/`, sem sobrescrever as evidências arquivadas.

### Treinamento real de Deep Learning e YOLO

Instale em ambiente Linux CPU com espaço livre para bibliotecas (vários GB):

```bash
python -m pip install -r requirements-deep.txt -r requirements-yolo.txt
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps ultralytics==8.3.228
python -m ml_specialist.runner --module all
```

A instalação explícita de Ultralytics sem dependências evita instalar também
OpenCV não-headless; as dependências são listadas nos arquivos de requisitos
e nos comandos anteriores. Não é necessário baixar pesos YOLO: a rede é
inicializada da arquitetura YOLOv8n e treinada do zero em dados sintéticos.
Use `--quick` para teste rápido, não para comparar desempenho; `--skip-yolo`
pula explicitamente esse treino. Pesos e dataset YOLO são gerados localmente,
não incluídos no ZIP. A instalação original foi feita em CPU Linux;
Windows e macOS não foram validados diretamente.

### R e Scilab

Instale [R](https://cran.r-project.org/) e [Scilab](https://www.scilab.org/download).
Após a execução do módulo 2, rode:

```bash
Rscript scripts/regression.R outputs
scilab-cli -nb -f scripts/regression.sce
```

As saídas `r_regression.csv` e `scilab_regression.csv` permitem reconciliar o
mesmo RMSE. Use `ML_OUTPUT_DIR` para alterar o diretório de leitura do Scilab.

### Jupyter e Colab

```bash
python -m pip install jupyterlab
jupyter lab notebooks/portfolio-lab.ipynb
```

O [notebook](notebooks/portfolio-lab.ipynb) executa os experimentos leves e
consulta as evidências dos treinamentos mais pesados já executados. O
`environment.yml` oferece configuração Conda/Anaconda; a importação no Colab
é possível com o projeto extraído e dependências instaladas. Esses ambientes
hospedados não foram executados nesta avaliação.

### Voz (opcional e online, com consentimento)

A demonstração de voz foi realizada com uma frase genérica de teste. Se desejar
repeti-la, instale FFmpeg e execute:

```bash
python -m scripts.voice_demo --allow-network
```

**Atenção:** esse comando envia textualmente a frase de exemplo e o áudio sintetizado
a serviços externos de TTS e STT. O assistente de texto e a ingestão WAV
funcionam localmente sem envio externo.

## 7. Estrutura

```text
.
├── 01-machine-learning-fundamentals/
├── 02-programming-for-machine-learning/
├── 03-training-algorithms/
├── 04-statistical-learning/
├── 05-deep-learning/
├── 06-deep-learning-frameworks/
├── 07-image-processing/
├── 08-computer-vision/
├── ml_specialist/           # Implementações Python compartilhadas
├── scripts/                 # R, Scilab e voz opcional
├── notebooks/               # Jupyter/Colab
├── evidence/                # Métricas reais, plots, modelos próprios e registros
├── docs/                    # Certificado, matriz, qualidade e LinkedIn
├── models/                  # Orientações de pesos
├── tests/                   # Testes de dados, algoritmos e UI
├── .github/workflows/       # CI e reprodução completa sob demanda
├── app.py                   # Dashboard Streamlit e assistente
├── requirements*.txt
└── LICENSE
```

## 8. Testes e qualidade

```bash
python -m unittest discover -s tests -v
python -m pip install ruff
ruff check .
ruff format --check .
```

**35 testes aprovados localmente** e análise estática Ruff concluída. A CI está
configurada para rodar os testes e os módulos leves após publicação; o workflow
de treinamento completo é disparável sob demanda. Nenhuma execução remota foi
realizada neste GitHub ainda.

[Validação](docs/quality-assessment.md) · [Log](evidence/test-results.txt) · [Matriz de competências](docs/curriculum.md)

## 9. Governança e licença

Dados reais públicos de referência (dígitos e regressão) e dados sintéticos
(formas, avatares, frases). Não há dados internos de empresas, imagens reais
de pessoas, produção, avaliação clínica nem automação de decisões.
O código original utiliza [licença MIT](LICENSE). Bibliotecas, modelos de terceiros
e certificado possuem suas respectivas licenças e condições. Ultralytics é
um componente instalado separadamente; os seus pesos não são distribuídos.
Consulte a [documentação de dados e governança](docs/data-and-governance.md).

## 10. Referências e formação

- [Digital Innovation One — Formação Machine Learning Specialist](https://www.dio.me/curso-machine-learning)
- [DIO — Scilab para Machine Learning](https://www.dio.me/courses/scilab-para-ml)
- [Scikit-learn — documentação](https://scikit-learn.org/)
- [TensorFlow](https://www.tensorflow.org/) · [PyTorch](https://pytorch.org/) · [OpenCV](https://opencv.org/) · [Ultralytics](https://docs.ultralytics.com/)
- [R](https://www.r-project.org/) · [Scilab](https://www.scilab.org/) · [Jupyter](https://jupyter.org/)

[Descrição para LinkedIn e GitHub](docs/linkedin.md)
