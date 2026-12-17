# Dados, metodologia e governança

## Origens e separações

| Dados | Origem | Uso | Divisão |
|---|---|---|---|
| Dígitos 8×8 | scikit-learn load_digits, 1.797 amostras | Classificação, PCA, retrieval, transfer | 1.437 treino, 360 teste estratificado, semente 42 |
| Diabetes | scikit-learn load_diabetes, 442 amostras | Regressão numérica educacional | 353 treino, 89 teste |
| Segmentação | Gerador de círculos e retângulos com ruído | CNN semântica | 180 treino, 40 teste, sementes disjuntas |
| YOLO | Imagens artificiais 96×96, anotadas pelo gerador | Detecção de círculos e quadrados | 160 treino, 40 val, 40 teste, sementes disjuntas |
| Avatares | Desenhos de rostos fictícios | Similaridade HOG (conjunto fechado) | 32 referências, 20 sondas, sementes disjuntas |
| Assistente | 32 frases originais de treino e 12 de teste | Classificação de intenção | Frases distintas, 4 classes; teste de tamanho pequeno |
| Rastreamento | Sequência artificial de círculos | Correspondência entre centroides | 12 quadros |
| Voz | Frase genérica sintetizada por gTTS | Integração externa de voz | Uma frase; não é benchmark |

Os conjuntos públicos são carregados pelas APIs do scikit-learn. Não é necessário
baixar dados externos para os experimentos básicos. Arquivos CSV de treino/teste
para R e Scilab são regenerados pelo módulo 2; dados e pesos YOLO também são gerados
durante a execução, não redistribuídos.

O conjunto de teste não participa das buscas de hiperparâmetros. O experimento de
transferência divide o treino original em origem e alvo, mantendo 360 imagens de
teste reservadas. As comparações são didáticas; múltiplos experimentos no mesmo
conjunto não constituem benchmark independente.

## Riscos e limites

- Os dados de diabetes são usados apenas como exemplo de regressão, não como
  avaliação clínica ou recomendação médica.
- O reconhecimento visual de avatares é deliberadamente fictício e de conjunto
  fechado. Não habilita identificação de pessoas reais, vigilância, autenticação
  ou decisões de acesso. Não oferece rejeição de identidades desconhecidas.
- A métrica YOLO mede duas formas geométricas em um cenário simples. Não equivale
  a detectar objetos em condições reais.
- O assistente responde a quatro intenções com conteúdo fixo; não é um LLM, não
  executa ações, e o escore de probabilidade não é garantia de correção.
- O modo interativo de texto funciona offline. A demonstração separada de voz
  envia apenas texto e áudio genéricos aos serviços externos quando explicitamente
  habilitada; não envie voz identificável, conteúdo sensível ou dados de clientes.
- Não há deploy, integração de produção ou resultados do empregador.
- O certificado representa conclusão do bootcamp. O repositório é uma revisão de
  portfólio posterior, não comprovação de submissões específicas em 2022.
