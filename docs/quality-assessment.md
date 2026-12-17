# Relatório técnico de qualidade

**Avaliação:** 17/12/2026 · **Escopo:** laboratório acadêmico, CPU Linux x86_64.

## Status de execução

| Eixo | Resultado | Evidência |
|---|---|---|
| Módulos 1–4 | Executados | JSONs 01–04, matriz de confusão, tabela de CV |
| Python / R / Scilab | Executados nativamente | RMSE equivalente em três implementações |
| TensorFlow / Keras | Executados | CNN, MLP, transferência, segmentação, pesos próprios |
| PyTorch | Executado | MLP e state_dict |
| Persistência de modelos | Validada | Reload e reconciliação de quatro métricas em model-roundtrip.json |
| OpenCV | Executado | Filtros, Canny, Otsu, PCA, tracking, HOG |
| YOLOv8n / Ultralytics | Executado | 25 épocas em CPU, avaliação de 40 imagens de teste reservadas |
| Similaridade visual | Executada | 360 consultas no teste de dígitos; avatares fictícios |
| Assistente de texto | Executado | 12 frases de teste e abstenção no exemplo fora de escopo |
| Síntese gTTS / reconhecimento SpeechRecognition | Executados (online) | Frase genérica e áudio de demonstração; transcrição correspondente |
| Notebook | 9 células executadas | IPython no processo local, notebook validado com nbformat; kernel TCP bloqueado pelo ambiente |
| Interface Streamlit | Validada | AppTest em todas as dez páginas, navegação e assistente |
| Unittest | 35/35 aprovados | Log de testes |
| Ruff | Aprovado | Check e formatação |
| CI GitHub Actions | Configurada | Não executada remotamente antes do push |
| Colab / Anaconda | Compatibilidade documentada | Notebook e environment.yml; execução hospedada não realizada |

## Resultados relevantes

- SVM RBF: acurácia 99,44% com 360 imagens de dígitos reservadas.
- SVM após busca em CV: acurácia de teste 98,06%; macro F1 98,05%.
- OLS em Python/R/Scilab: RMSE 53,8534458368 no mesmo teste de 89 linhas.
- CNN fonte: acurácia 95,28%; paridade com transferência 91,11%, contra 96,39%
  no treinamento do zero. Mantemos o resultado negativo da transferência.
- Keras/PyTorch: ambos 96,67% em dígitos, com a mesma divisão.
- Segmentação CNN: IoU 98,79% em 40 formas sintéticas.
- YOLOv8n: mAP@50 91,62%, mAP@50:95 80,52%, precisão 89,39%, recall 81,66%;
  dataset sintético simples de 160 treino, 40 validação e 40 teste.
- Recomendação visual: precisão@5 96,33%, hit@5 98,89% em 360 consultas de dígitos.
- PLN: 12/12 intenções corretas em amostra pequena; exemplo fora de escopo rejeitado.
- Avatares: 20/20 correspondências em conjunto fechado artificial. Não é biometria.

## Como reproduzir

Os módulos leves e pesados têm comandos no README. Cadastro de resultados
originais arquivados em evidence/; novas execuções são gravadas em outputs/.
Os pesos de quatro pequenos modelos originais foram recarregados no processo
seguinte e as métricas reconciliadas com os JSONs arquivados. O modelo YOLO
foi treinado do zero, avaliado com o melhor checkpoint de validação e utilizado
para gerar predições reais; o checkpoint não é distribuído.

Execute `python -m scripts.validate_models` para recarregar os quatro pesos
originais incluídos. O script requer as dependências deep e torch.

## Limites e interpretação

A execução de 2026 demonstra competências relacionadas à formação concluída em
2022, não prova que as mesmas implementações foram submetidas durante o curso.
As bibliotecas e seus números de versão são modernas. Não há garantias de
reprodução binária entre plataformas, benchmarks independentes de produção,
dados de empresas ou avaliação biométrica de pessoas. As métricas em dados
sintéticos e tarefas pequenas não devem ser tratadas como desempenho real.
Anaconda e Colab foram documentados, não executados. Voz depende de serviços
externos e disponibilidade de rede; o modo texto permanece offline.

## Referências locais

- [Testes](../evidence/test-results.txt)
- [Versões](../evidence/runtime-versions.json)
- [Recarga dos modelos](../evidence/model-roundtrip.json)
- [YOLO](../evidence/08_yolo.json)
- [Voz](../evidence/voice-services.json)
- [Matriz curricular](curriculum.md)
- [Dados e governança](data-and-governance.md)
