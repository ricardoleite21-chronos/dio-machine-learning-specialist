"""Modules 7–8: OpenCV, image retrieval, synthetic avatars, tracking and PLN."""

from .common import SEED, digits, report, outdir
from .assistant_pt import train_assistant, answer, TEST, read_audio
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.neighbors import NearestNeighbors
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wave


def module7(directory):
    d = outdir(directory)
    rng = np.random.default_rng(SEED)
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.circle(image, (45, 48), 24, (160, 210, 250), -1)
    cv2.rectangle(image, (80, 76), (110, 106), (100, 200, 170), -1)
    truth = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) > 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    noisy = np.clip(gray.astype(float) + rng.normal(0, 25, gray.shape), 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(noisy, (5, 5), 0)
    edges = cv2.Canny(blurred, 45, 100)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    def mse(a):
        return float(np.mean((a.astype(float) - gray.astype(float)) ** 2))

    pred = mask > 0
    iou = float(np.logical_and(pred, truth).sum() / np.logical_or(pred, truth).sum())
    x, t, _, _ = digits()
    pca = PCA(n_components=16, random_state=SEED).fit(x)
    decoded = pca.inverse_transform(pca.transform(t))
    fig, ax = plt.subplots(2, 3, figsize=(9, 6))
    for a, img, title in zip(
        ax.flat,
        [gray, noisy, blurred, edges, mask, decoded[0].reshape(8, 8)],
        [
            "Original",
            "Ruído gaussiano",
            "Filtro gaussiano",
            "Bordas Canny",
            "Segmentação Otsu",
            "PCA: dígito reconstruído",
        ],
    ):
        a.imshow(img, cmap="gray")
        a.set_title(title)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(d / "opencv-processing.png", dpi=150)
    plt.close(fig)
    return report(
        d,
        "07_processamento",
        {
            "opencv": cv2.__version__,
            "data": "synthetic shapes and sklearn digits",
            "noise_mse": mse(noisy),
            "filtered_mse": mse(blurred),
            "otsu_iou": iou,
            "pca": {
                "input_features": 64,
                "components": 16,
                "explained_variance": float(pca.explained_variance_ratio_.sum()),
                "heldout_mse": float(np.mean((decoded - t) ** 2)),
            },
        },
    )


def avatar(identity, seed):
    """Fictitious cartoony faces: not real humans or biometric identifiers."""
    rng = np.random.default_rng(seed)
    im = np.full((64, 64), 30, np.uint8)
    dx, dy = rng.integers(-2, 3, 2)
    cx, cy = 32 + int(dx), 32 + int(dy)
    cv2.circle(im, (cx, cy), 25, 190, -1)
    sep = [8, 12, 15, 10][identity % 4]
    cv2.circle(im, (cx - sep, cy - 7), 3, 25, -1)
    cv2.circle(im, (cx + sep, cy - 7), 3, 25, -1)
    if identity % 4 == 0:
        cv2.ellipse(im, (cx, cy + 7), (11, 7), 0, 0, 180, 35, 2)
    elif identity % 4 == 1:
        cv2.line(im, (cx - 11, cy + 11), (cx + 11, cy + 11), 35, 3)
    elif identity % 4 == 2:
        cv2.circle(im, (cx, cy + 10), 5, 35, 2)
    else:
        cv2.ellipse(im, (cx, cy + 12), (11, 7), 0, 180, 360, 35, 2)
    return np.clip(im.astype(float) + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)


def avatar_embedding(img):
    hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    a = hog.compute(img).ravel()
    return a / max(np.linalg.norm(a), 1e-8)


def avatar_experiment(d):
    # Known gallery uses distinct generated views; held-out seeds are never used for gallery.
    gallery = [(i, avatar(i, 100 + i * 20 + j)) for i in range(4) for j in range(8)]
    x = np.array([avatar_embedding(im) for _, im in gallery])
    y = np.array([i for i, _ in gallery])
    probes = [(i, avatar(i, 1000 + i * 20 + j)) for i in range(4) for j in range(5)]
    near = NearestNeighbors(n_neighbors=1, metric="cosine").fit(x)
    dist, idx = near.kneighbors([avatar_embedding(im) for _, im in probes])
    pred = y[idx.ravel()]
    fig, axs = plt.subplots(1, 4, figsize=(8, 2.5))
    for i, ax in enumerate(axs):
        ax.imshow(probes[i * 5][1], cmap="gray")
        ax.set_title(f"Avatar {i + 1} → {pred[i * 5] + 1}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(d / "avatar-matching.png", dpi=140)
    plt.close(fig)
    return {
        "data": "fictional cartoon avatars; no real biometrics",
        "gallery": len(gallery),
        "probe_count": len(probes),
        "closed_set_accuracy": float(accuracy_score([i for i, _ in probes], pred)),
        "mean_cosine_distance": float(dist.mean()),
        "limitation": "closed-set toy; no unknown-person rejection or deployment",
    }


def image_retrieval(d):
    x, t, y, u = digits()
    pca = PCA(n_components=24, random_state=SEED).fit(x)
    idx = NearestNeighbors(n_neighbors=5, metric="cosine").fit(pca.transform(x))
    distances, neighbors = idx.kneighbors(pca.transform(t))
    relevant = y[neighbors] == u[:, None]
    fig, ax = plt.subplots(1, 6, figsize=(10, 2))
    for i, a in enumerate(ax):
        im = t[0] if i == 0 else x[neighbors[0, i - 1]]
        a.imshow(im.reshape(8, 8), cmap="gray")
        a.set_title("Consulta" if i == 0 else f"#{i}")
        a.axis("off")
    fig.tight_layout()
    fig.savefig(d / "image-recommendation.png", dpi=140)
    plt.close(fig)
    return {
        "dataset": "sklearn digits",
        "gallery_count": len(y),
        "queries": len(u),
        "k": 5,
        "precision_at_5": float(relevant.mean()),
        "hit_rate_at_5": float(relevant.any(axis=1).mean()),
    }


def object_tracking(d):
    """Centroid matching of two synthetic objects in a short sequence."""
    histories = {0: [], 1: []}
    previous = None
    for frame in range(12):
        img = np.zeros((96, 128), np.uint8)
        for point in [(15 + 4 * frame, 24), (108 - 3 * frame, 70)]:
            cv2.circle(img, point, 7, 255, -1)
        _, _, stats, centroids = cv2.connectedComponentsWithStats(img)
        detected = centroids[1:]
        if previous is None:
            previous = detected.copy()
        else:
            cost = np.linalg.norm(previous[:, None] - detected[None, :], axis=2)
            rows, cols = linear_sum_assignment(cost)
            previous = detected[cols[np.argsort(rows)]]
        for identity, xy in enumerate(previous):
            histories[identity].append(xy.tolist())
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for identity, points in histories.items():
        p = np.array(points)
        ax.plot(p[:, 0], p[:, 1], "-o", label=f"Objeto {identity + 1}")
    ax.set(
        xlim=(0, 128),
        ylim=(96, 0),
        xlabel="x (px)",
        ylabel="y (px)",
        title="Rastreamento 2D de formas sintéticas",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "tracking.png", dpi=140)
    plt.close(fig)
    depth = 800 * 0.1 / 40  # focal length pixels, baseline m, disparity pixels
    return {
        "frames": 12,
        "tracks": histories,
        "stereo_depth_example_m": depth,
        "stereo_note": "analytical Z=fB/d example, not calibrated sensor measurement",
    }


def assistant_experiment(d):
    m = train_assistant()
    pairs = [(label, text) for label, items in TEST.items() for text in items]
    predictions = [answer(m, text) for _, text in pairs]
    # Synthetic test tone ensures WAV parser actually works; not speech or transcription.
    sample_rate = 16000
    t = np.arange(sample_rate) / sample_rate
    audio = (0.1 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    wav = d / "test-tone.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(audio.tobytes())
    return {
        "test_count": len(pairs),
        "accuracy_with_abstention": float(
            accuracy_score([x[0] for x in pairs], [p["intent"] for p in predictions])
        ),
        "examples": [
            {"expected": label, "query": text, **p} for (label, text), p in zip(pairs, predictions)
        ],
        "unknown_example": answer(m, "astronauta em marte"),
        "offline_audio_ingestion": read_audio(wav),
        "voice_note": "WAV parser tested with synthetic tone; external voice recognition and gTTS optional, separately recorded",
    }


def module8(directory, quick=False, skip_yolo=False):
    d = outdir(directory)
    result = {
        "avatar_matching": avatar_experiment(d),
        "recommendation": image_retrieval(d),
        "tracking": object_tracking(d),
        "virtual_assistant": assistant_experiment(d),
    }
    report(d, "08_visao", result)
    if skip_yolo:
        result["yolo"] = {"status": "SKIPPED by explicit flag"}
    else:
        from .yolo_lab import run_yolo

        result["yolo"] = run_yolo(d, quick=quick)
    return report(d, "08_visao", result)
