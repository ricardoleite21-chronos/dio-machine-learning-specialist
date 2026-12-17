"""Small Portuguese intent classifier; answers from a fixed knowledge base."""

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

TRAIN = {
    "metricas": [
        "o que é acurácia",
        "como calcular precisão",
        "explique recall",
        "quero saber sobre f1",
        "qual métrica de classificação",
        "matriz de confusão",
        "como avaliar o modelo",
        "métricas de avaliação",
    ],
    "treino": [
        "como treinar uma rede",
        "quero ajustar o modelo",
        "o que é treinamento",
        "como funciona transfer learning",
        "treinamento supervisionado",
        "como treinar svm",
        "treino de cnn",
        "treinar um classificador",
    ],
    "dados": [
        "como preparar dados",
        "limpeza do dataset",
        "como separar treino e teste",
        "dividir dados",
        "quero carregar uma base",
        "dataset faltando valores",
        "pré processamento de dados",
        "organizar os dados",
    ],
    "visao": [
        "como detectar objetos",
        "para que serve yolo",
        "processar imagens",
        "visão computacional",
        "segmentação de imagens",
        "reconhecer objetos",
        "detecção de imagens",
        "como localizar formas em imagem",
    ],
}
TEST = {
    "metricas": [
        "qual a métrica de avaliação",
        "explique a matriz de confusão",
        "precisão e recall",
    ],
    "treino": [
        "como é o treino de uma cnn",
        "quero treinar um modelo",
        "como fazer transfer learning",
    ],
    "dados": [
        "como limpar os dados",
        "separar o dataset de treino e teste",
        "preparar uma base de dados",
    ],
    "visao": ["detectar objetos com yolo", "segmentar imagens", "o que é visão computacional"],
}
ANSWERS = {
    "metricas": "Avalie no conjunto de teste: acurácia, precisão, recall e F1 descrevem aspectos diferentes. Consulte o módulo 4.",
    "treino": "Separe treino, validação e teste; ajuste hiperparâmetros sem usar o teste. Consulte os módulos 3, 5 e 6.",
    "dados": "Confira tipos, ausências, origem e duplicatas. Divida os dados antes de ajustar transformações. Consulte o módulo 2.",
    "visao": "Use imagens anotadas, divisão independente e métricas adequadas. Consulte os módulos 7 e 8.",
}


def train_assistant():
    x = [item for items in TRAIN.values() for item in items]
    y = [label for label, items in TRAIN.items() for _ in items]
    return make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2),
            strip_accents="unicode",
            stop_words=[
                "a",
                "as",
                "o",
                "os",
                "de",
                "do",
                "da",
                "e",
                "em",
                "um",
                "uma",
                "como",
                "para",
                "que",
                "qual",
            ],
        ),
        LogisticRegression(C=8, max_iter=1000, random_state=42),
    ).fit(x, y)


def answer(model, query, threshold=0.40):
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        return {
            "intent": "desconhecido",
            "confidence": 0.0,
            "answer": "Informe uma pergunta de até 500 caracteres.",
        }
    probabilities = model.predict_proba([query])[0]
    ix = probabilities.argmax()
    score = float(probabilities[ix])
    # Reject text with no known tokens, or weak classification.
    if model[0].transform([query]).nnz == 0 or score < threshold:
        return {
            "intent": "desconhecido",
            "confidence": score,
            "answer": "Não identifiquei a intenção. Pergunte sobre dados, treino, métricas ou visão.",
        }
    key = str(model.classes_[ix])
    return {"intent": key, "confidence": score, "answer": ANSWERS[key]}


def read_audio(path):
    """Offline WAV ingestion; no speech model/network invocation."""
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    with sr.AudioFile(str(path)) as source:
        data = recognizer.record(source)
    return {"sample_rate": data.sample_rate, "bytes": len(data.frame_data)}


def synthesize_external(text, path):
    """Explicit online TTS, sends chosen text to external service."""
    from gtts import gTTS

    gTTS(text=text, lang="pt", timeout=15).save(str(Path(path)))


def recognize_external(path):
    """Opt-in voice transcription; sends supplied audio to Google."""
    import speech_recognition as sr

    r = sr.Recognizer()
    with sr.AudioFile(str(path)) as source:
        audio = r.record(source)
    r.operation_timeout = 15
    return r.recognize_google(audio, language="pt-BR")
