"""Modules 5 and 6: transfer learning, segmentation and framework comparison."""

from .common import SEED, digits, outdir, report
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def tensorflow():
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    return tf


def fit_batches(model, x, y, epochs=10, batch=64, seed=SEED):
    """Keras real optimizer, explicit batches (no implicit generator threads)."""
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        losses = []
        for ids in np.array_split(order, int(np.ceil(len(x) / batch))):
            model.reset_metrics()
            result = model.train_on_batch(x[ids], y[ids], return_dict=True)
            losses.append(float(result["loss"]))
        history.append(float(np.mean(losses)))
    return history


def encoder(tf):
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(8, 8, 1)),
            tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(32, activation="relu"),
        ],
        name="encoder",
    )


def make_cnn(tf, classes, backbone=None):
    base = encoder(tf) if backbone is None else backbone
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(8, 8, 1)),
            base,
            tf.keras.layers.Dense(classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.003),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def shape_masks(n, seed, size=24):
    """Synthetic circles/rectangles, separate seeds per sample split."""
    rng = np.random.default_rng(seed)
    xs = np.zeros((n, size, size, 1), dtype=np.float32)
    ys = np.zeros_like(xs)
    yy, xx = np.mgrid[:size, :size]
    for i in range(n):
        cx, cy = rng.integers(6, size - 6, 2)
        r = int(rng.integers(3, 6))
        mask = (
            (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
            if i % 2 == 0
            else ((abs(xx - cx) <= r) & (abs(yy - cy) <= r))
        )
        ys[i, :, :, 0] = mask
        xs[i, :, :, 0] = np.clip(0.18 + 0.65 * mask + rng.normal(0, 0.13, (size, size)), 0, 1)
    return xs, ys


def module5(directory, quick=False):
    tf = tensorflow()
    d = outdir(directory)
    x, t, y, u = digits()
    x = x.astype("float32").reshape(-1, 8, 8, 1)
    t = t.astype("float32").reshape(-1, 8, 8, 1)
    source, target, source_y, target_y = train_test_split(
        x, y, test_size=0.4, random_state=SEED, stratify=y
    )
    source_model = make_cnn(tf, 10)
    source_history = fit_batches(source_model, source, source_y, epochs=2 if quick else 18)
    source_pred = source_model(t, training=False).numpy().argmax(1)
    # Source labels are digits, target labels are parity on disjoint training rows.
    backbone = source_model.layers[0]
    backbone.trainable = False
    transfer = make_cnn(tf, 2, backbone)
    target_history = fit_batches(transfer, target, target_y % 2, epochs=2 if quick else 12)
    transferred = transfer(t, training=False).numpy().argmax(1)
    # Matched architecture and target rows, no source pretraining.
    scratch = make_cnn(tf, 2)
    scratch_history = fit_batches(scratch, target, target_y % 2, epochs=2 if quick else 12)
    scratch_pred = scratch(t, training=False).numpy().argmax(1)
    transfer.save(d / "parity-transfer.keras")
    # Pixelwise semantic segmentation with an actual convolutional network.
    sx, sy = shape_masks(180, 11)
    tx, ty = shape_masks(40, 29)
    segment = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(24, 24, 1)),
            tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(1, 1, activation="sigmoid"),
        ]
    )
    segment.compile(optimizer=tf.keras.optimizers.Adam(0.006), loss="binary_crossentropy")
    seg_history = fit_batches(segment, sx, sy, epochs=2 if quick else 12, batch=16)
    predicted = segment(tx, training=False).numpy() >= 0.5
    actual = ty.astype(bool)
    iou = float(
        np.logical_and(predicted, actual).sum() / max(1, np.logical_or(predicted, actual).sum())
    )
    segment.save(d / "shape-segmentation.keras")
    fig, ax = plt.subplots(2, 3, figsize=(9, 5.8))
    for row in range(2):
        for col, arr in enumerate((tx, ty, predicted)):
            ax[row, col].imshow(arr[row, :, :, 0], cmap="gray", vmin=0, vmax=1)
            ax[row, col].axis("off")
    for a, title in zip(ax[0], ["Imagem sintética", "Máscara real", "Predição CNN"]):
        a.set_title(title)
    fig.tight_layout()
    fig.savefig(d / "segmentation.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(target_history, label="Transferência com encoder congelado", color="#006c74")
    ax.plot(scratch_history, label="Do zero", color="#ed8936")
    ax.set(xlabel="Época (alvo par/ímpar)", ylabel="Cross entropy", title="Treino da tarefa-alvo")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "transfer-learning.png", dpi=150)
    plt.close(fig)
    return report(
        d,
        "05_deep_learning",
        {
            "runtime": tf.__version__,
            "digits_source_train": len(source),
            "parity_target_train": len(target),
            "heldout_test": len(t),
            "source_digits_accuracy": float(accuracy_score(u, source_pred)),
            "parity_transfer_accuracy": float(accuracy_score(u % 2, transferred)),
            "parity_scratch_accuracy": float(accuracy_score(u % 2, scratch_pred)),
            "source_loss": source_history,
            "transfer_loss": target_history,
            "scratch_loss": scratch_history,
            "segmentation": {
                "data": "synthetic",
                "test_images": len(tx),
                "iou_micro": iou,
                "train_loss": seg_history,
            },
            "quick": quick,
        },
    )


def module6(directory, quick=False):
    tf = tensorflow()
    import torch
    from torch import nn

    d = outdir(directory)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    x, t, y, u = digits()
    x = x.astype("float32")
    t = t.astype("float32")
    keras_model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(64,)),
            tf.keras.layers.Dense(48, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
    keras_model.compile(
        optimizer=tf.keras.optimizers.Adam(0.003), loss="sparse_categorical_crossentropy"
    )
    epochs = 2 if quick else 20
    losses = fit_batches(keras_model, x, y, epochs=epochs)
    kp = keras_model(t, training=False).numpy().argmax(1)
    torch_model = nn.Sequential(nn.Linear(64, 48), nn.ReLU(), nn.Linear(48, 10))
    opt = torch.optim.Adam(torch_model.parameters(), lr=0.003)
    loss = nn.CrossEntropyLoss()
    tx = torch.tensor(x)
    ty = torch.tensor(y, dtype=torch.long)
    rng = np.random.default_rng(SEED)
    th = []
    for _ in range(epochs):
        batch_losses = []
        for idx in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / 64))):
            opt.zero_grad()
            batch_loss = loss(torch_model(tx[idx]), ty[idx])
            batch_loss.backward()
            opt.step()
            batch_losses.append(float(batch_loss.detach()))
        th.append(float(np.mean(batch_losses)))
    torch_model.eval()
    with torch.no_grad():
        tp = torch_model(torch.tensor(t)).argmax(1).numpy()
    torch.save(torch_model.state_dict(), d / "digits-torch-state.pt")
    keras_model.save(d / "digits-keras.keras")
    return report(
        d,
        "06_frameworks",
        {
            "tf": tf.__version__,
            "torch": str(torch.__version__),
            "same_train": len(y),
            "same_test": len(u),
            "architecture": "64-48-10 MLP",
            "epochs": epochs,
            "keras": {
                "accuracy": float(accuracy_score(u, kp)),
                "macro_f1": float(f1_score(u, kp, average="macro")),
                "loss": losses,
            },
            "pytorch": {
                "accuracy": float(accuracy_score(u, tp)),
                "macro_f1": float(f1_score(u, tp, average="macro")),
                "loss": th,
            },
        },
    )
