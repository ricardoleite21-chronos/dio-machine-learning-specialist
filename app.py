"""Interactive evidence explorer and Portuguese NLP assistant."""

import json
from pathlib import Path
import pandas as pd
import streamlit as st
from ml_specialist.assistant_pt import answer, train_assistant

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
st.set_page_config(page_title="Machine Learning Specialist", page_icon="📊", layout="wide")
st.markdown(
    """<style>
.block-container {max-width:1320px;padding-top:2.2rem;}
[data-testid="stMetric"] {border:1px solid #DFE7EC;background:#fff;padding:16px;border-radius:12px;}
[data-testid="stSidebar"] {background:#142D41;}
[data-testid="stSidebar"] * {color:#e8f4f3;}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def read(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


@st.cache_resource
def assistant_model():
    return train_assistant()


def pct(v):
    return f"{v * 100:.1f}%"


st.sidebar.title("Machine Learning")
st.sidebar.caption("Specialist • DIO • 92 h • 2022")
page = st.sidebar.radio(
    "Laboratório",
    [
        "Visão geral",
        "01 · Fundamentos",
        "02 · Programação",
        "03 · Algoritmos",
        "04 · Validação",
        "05 · Deep Learning",
        "06 · Frameworks",
        "07 · Imagens",
        "08 · Visão e PLN",
        "Certificação",
    ],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.caption("Experimentos de portfólio posteriores à formação. Dados abertos e sintéticos.")

if page == "Visão geral":
    st.title("Machine Learning Specialist")
    st.caption("Portfólio técnico | Ricardo Oliveira Junqueira Leite")
    a, b, c, d = st.columns(4)
    a.metric("Módulos", "8")
    b.metric("Carga horária certificada", "92 h")
    c.metric("Dígitos · SVM CV", pct(read("04_validacao.json")["test_accuracy"]))
    d.metric("YOLO · mAP@50 (sintético)", pct(read("08_yolo.json")["test_map50"]))
    st.subheader("Modelos avaliados no mesmo teste de dígitos")
    m1 = read("01_introducao.json")["test_accuracy"]
    m6 = read("06_frameworks.json")
    df = pd.DataFrame(
        {
            "Modelo": ["Perceptron", "SVM RBF", "MLP scikit-learn", "MLP Keras", "MLP PyTorch"],
            "Acurácia": [
                m1["perceptron"],
                m1["svm_rbf"],
                m1["mlp"],
                m6["keras"]["accuracy"],
                m6["pytorch"]["accuracy"],
            ],
        }
    )
    st.bar_chart(df.set_index("Modelo"), horizontal=True, color="#0B766E")
    st.caption(
        "Comparação ilustrativa no mesmo teste reservado (360 imagens); não é benchmark geral."
    )
    x, y = st.columns(2)
    x.image(str(EVIDENCE / "confusion-matrix.png"), caption="SVM com busca em validação cruzada")
    y.image(str(EVIDENCE / "segmentation.png"), caption="Segmentação de formas sintéticas por CNN")
elif page.startswith("01"):
    st.title("Introdução ao Machine Learning")
    st.write("Perceptron, SVM, redes neurais e seleção bioinspirada de características.")
    m = read("01_introducao.json")
    st.json(m)
    st.line_chart(m["genetic_algorithm"]["internal_fitness"])
elif page.startswith("02"):
    st.title("Programação para Machine Learning")
    st.write("Leitura, transformação e regressão: Python, R e Scilab.")
    p = read("02_programacao.json")
    r = pd.read_csv(EVIDENCE / "r_regression.csv")
    s = pd.read_csv(EVIDENCE / "scilab_regression.csv", header=None, names=["rows", "rmse"])
    st.dataframe(
        pd.DataFrame(
            {
                "Motor": ["Python", "R", "Scilab"],
                "RMSE": [p["regression_test_rmse"], r.rmse[0], s.rmse[0]],
            }
        ),
        hide_index=True,
    )
    st.json(p)
elif page.startswith("03"):
    st.title("Algoritmos de treinamento")
    st.json(read("03_algoritmos.json"))
elif page.startswith("04"):
    st.title("Teoria do aprendizado estatístico")
    m = read("04_validacao.json")
    a, b, c = st.columns(3)
    a.metric("F1 macro em CV", pct(m["cv_macro_f1"]))
    b.metric("Acurácia teste", pct(m["test_accuracy"]))
    c.metric("F1 macro teste", pct(m["test_macro_f1"]))
    st.image(str(EVIDENCE / "confusion-matrix.png"), width=600)
    st.dataframe(pd.read_csv(EVIDENCE / "cv_results.csv"), hide_index=True)
elif page.startswith("05"):
    st.title("Fundamentos e práticas de Deep Learning")
    m = read("05_deep_learning.json")
    a, b, c = st.columns(3)
    a.metric("CNN dígitos", pct(m["source_digits_accuracy"]))
    b.metric("Transferência par/ímpar", pct(m["parity_transfer_accuracy"]))
    c.metric("Do zero par/ímpar", pct(m["parity_scratch_accuracy"]))
    st.info(
        "Neste experimento, o treinamento direto superou a transferência congelada. O resultado não foi omitido."
    )
    a, b = st.columns(2)
    a.image(str(EVIDENCE / "transfer-learning.png"))
    b.image(str(EVIDENCE / "segmentation.png"))
elif page.startswith("06"):
    st.title("Frameworks de Deep Learning")
    m = read("06_frameworks.json")
    a, b = st.columns(2)
    a.metric("Keras · teste", pct(m["keras"]["accuracy"]))
    b.metric("PyTorch · teste", pct(m["pytorch"]["accuracy"]))
    st.line_chart(pd.DataFrame({"Keras": m["keras"]["loss"], "PyTorch": m["pytorch"]["loss"]}))
elif page.startswith("07"):
    st.title("Processamento de imagens")
    m = read("07_processamento.json")
    a, b = st.columns(2)
    a.metric("IoU Otsu · sintético", pct(m["otsu_iou"]))
    b.metric("Variância PCA (16 comp.)", pct(m["pca"]["explained_variance"]))
    st.image(str(EVIDENCE / "opencv-processing.png"))
elif page.startswith("08"):
    st.title("Visão computacional e PLN")
    m = read("08_visao.json")
    y = read("08_yolo.json")
    a, b, c = st.columns(3)
    a.metric("YOLO mAP@50 · sintético", pct(y["test_map50"]))
    b.metric("Precisão@5 · dígitos", pct(m["recommendation"]["precision_at_5"]))
    c.metric("PLN · teste pequeno", pct(m["virtual_assistant"]["accuracy_with_abstention"]))
    tab1, tab2, tab3 = st.tabs(
        ["Detecção e rastreamento", "Similaridade", "Assistente em português"]
    )
    with tab1:
        st.caption(
            "YOLOv8n treinado do zero em formas geométricas. Não avaliado em objetos do mundo real."
        )
        a, b = st.columns(2)
        a.image(str(EVIDENCE / "yolo-predictions.png"), width="stretch")
        b.image(str(EVIDENCE / "tracking.png"))
    with tab2:
        st.image(str(EVIDENCE / "image-recommendation.png"))
        st.image(str(EVIDENCE / "avatar-matching.png"))
        st.caption("Somente avatares desenhados, conjunto fechado. Não é um sistema biométrico.")
    with tab3:
        query = st.text_input("Pergunte sobre dados, treino, métricas ou visão", max_chars=500)
        if query:
            result = answer(assistant_model(), query)
            st.write(result["answer"])
            st.caption(
                f"Intenção: {result['intent']} · escore do classificador: {pct(result['confidence'])}"
            )
        st.audio(str(EVIDENCE / "assistant-sample.mp3"))
        st.caption(
            "Áudio demonstrativo sintetizado via gTTS; consulta do exemplo transcrita via SpeechRecognition. O assistente interativo é local e não envia conteúdo."
        )
else:
    st.title("Formação e certificado")
    st.write("Formação Machine Learning Specialist — DIO | 92 horas | Concluída em 23/08/2022.")
    st.link_button("Matriz curricular da DIO", "https://www.dio.me/curso-machine-learning")
    st.download_button(
        "Certificado PDF",
        (ROOT / "docs/certificates/certificate-dio.pdf").read_bytes(),
        "certificate-dio.pdf",
        "application/pdf",
    )
    st.markdown(
        "Projeto independente, construído posteriormente. Não representa uma entrega original de 2022."
    )
