# Formação e rastreabilidade curricular

| Campo | Evidência |
|---|---|
| Formação | Machine Learning Specialist — Digital Innovation One |
| Conclusão | 23/08/2022 |
| Carga horária | 92 horas |
| Titular | Ricardo Oliveira Junqueira Leite |
| Credencial | 672A55DA |
| Curso | [Página oficial DIO](https://www.dio.me/curso-machine-learning) |
| Certificado | [PDF original fornecido pelo titular](certificates/certificate-dio.pdf) |

A página pública consultada em 17/12/2026 lista oito módulos com, respectivamente,
8, 9, 7, 6, 7, 7, 8 e 7 atividades (59 no total). O certificado confirma 92 horas
e a conclusão de 2022. Não foi recuperada a matriz histórica aula a aula. As oito
pastas do projeto correspondem aos eixos divulgados, e não a 59 aulas recriadas.

## Matriz de cobertura

| Módulo oficial | Ativ. | Implementação complementar | Evidência |
|---|---:|---|---|
| Introdução ao Machine Learning | 8 | Dataset, SVM, perceptron, MLP, algoritmo genético | [01](../evidence/01_introducao.json) |
| Programação para Machine Learning | 9 | Python, Pandas, R, Scilab, notebook, ambiente Conda | [02](../evidence/02_programacao.json), [R](../evidence/r_regression.csv), [Scilab](../evidence/scilab_regression.csv) |
| Algoritmos de Treinamento em Machine Learning | 7 | Classificação, regressão, clustering, PCA; Q-learning como extensão | [03](../evidence/03_algoritmos.json) |
| Teoria do Aprendizado Estatístico | 6 | CV, otimização de hiperparâmetros, relatório e IC bootstrap | [04](../evidence/04_validacao.json) |
| Fundamentos e Práticas de Deep Learning | 7 | CNN, transferência, treino do zero, segmentação | [05](../evidence/05_deep_learning.json) |
| Frameworks de Deep Learning | 7 | TensorFlow/Keras e PyTorch: mesmo MLP e mesma divisão | [06](../evidence/06_frameworks.json) |
| Processamento de Imagens com Machine Learning | 8 | OpenCV, filtros, bordas, PCA, Otsu | [07](../evidence/07_processamento.json) |
| Visão Computacional com Machine Learning | 7 | YOLO, tracking, similaridade, avatar, PLN; geometria estéreo ilustrativa | [08](../evidence/08_visao.json), [YOLO](../evidence/08_yolo.json) |

## Temas de projetos práticos relacionados

A matriz oficial destaca reconhecimento facial e assistente virtual. O registro
público de um participante em 2026 também lista transferência, redução de dimensões,
métricas, YOLO e recomendação visual. As implementações abaixo são releituras
independentes, não cópias de entregas do curso.

| Tema | Implementação |
|---|---|
| Transfer Learning | CNN pré-treinada em classificação de dígitos, encoder congelado na tarefa de paridade |
| Redução de dimensionalidade | PCA de 64 para 16 atributos e reconstrução |
| Métricas de avaliação | Matriz de confusão, macro F1, precisão, recall, validação cruzada |
| Base e YOLO | 240 imagens sintéticas anotadas e treino YOLOv8n em CPU |
| Reconhecimento facial | Correspondência de **avatares desenhados**, sem rostos reais ou biometria |
| Recomendação por imagem | PCA + vizinhos por similaridade cosseno, precisão@5/hit@5 |
| Assistente virtual | TF-IDF, regressão logística, respostas fixas, WAV, gTTS e STT com áudio sintético |

## Referências

- DIO. [Formação Machine Learning Specialist](https://www.dio.me/curso-machine-learning).
- DIO. [Scilab para Machine Learning](https://www.dio.me/courses/scilab-para-ml).
- DIO. [Trilha na plataforma](https://web.dio.me/track/formacao-machine-learning-specialist).
- Jocile Notas. [Registro público da matriz e dos desafios](https://jocile.com/formacao/ciencia-de-dados/machine-learning-especialist) (fonte secundária posterior à edição 2022).
- [Scikit-learn — datasets de brinquedo](https://scikit-learn.org/stable/datasets/toy_dataset.html).
- [TensorFlow/Keras](https://www.tensorflow.org/), [PyTorch](https://pytorch.org/), [OpenCV](https://opencv.org/), [Ultralytics](https://docs.ultralytics.com/).
- [R Project](https://www.r-project.org/), [Scilab](https://www.scilab.org/), [Jupyter](https://jupyter.org/), [Colab](https://colab.research.google.com/).
