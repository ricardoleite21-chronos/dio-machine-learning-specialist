"""Reload saved original model artifacts and reconcile held-out metrics."""

from pathlib import Path
import numpy as np
import tensorflow as tf
import torch
from sklearn.metrics import accuracy_score
from ml_specialist.common import digits, write_json
from ml_specialist.deep import shape_masks


def main():
    evidence = Path("evidence")
    _, x, _, y = digits()
    keras = tf.keras.models.load_model(evidence / "digits-keras.keras")
    pred_keras = keras(x.astype("float32"), training=False).numpy().argmax(1)
    model = torch.nn.Sequential(torch.nn.Linear(64, 48), torch.nn.ReLU(), torch.nn.Linear(48, 10))
    model.load_state_dict(
        torch.load(evidence / "digits-torch-state.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    with torch.no_grad():
        pred_torch = model(torch.tensor(x, dtype=torch.float32)).argmax(1).numpy()
    transfer = tf.keras.models.load_model(evidence / "parity-transfer.keras")
    pred_transfer = (
        transfer(x.astype("float32").reshape(-1, 8, 8, 1), training=False).numpy().argmax(1)
    )
    seg = tf.keras.models.load_model(evidence / "shape-segmentation.keras")
    xx, yy = shape_masks(40, 29)
    pp = seg(xx, training=False).numpy() >= 0.5
    yy = yy.astype(bool)
    results = {
        "keras_test_accuracy": float(accuracy_score(y, pred_keras)),
        "torch_test_accuracy": float(accuracy_score(y, pred_torch)),
        "parity_transfer_accuracy": float(accuracy_score(y % 2, pred_transfer)),
        "segmentation_iou": float(np.logical_and(yy, pp).sum() / np.logical_or(yy, pp).sum()),
    }
    import json

    a = json.loads((evidence / "06_frameworks.json").read_text())
    b = json.loads((evidence / "05_deep_learning.json").read_text())
    expected = [
        a["keras"]["accuracy"],
        a["pytorch"]["accuracy"],
        b["parity_transfer_accuracy"],
        b["segmentation"]["iou_micro"],
    ]
    np.testing.assert_allclose(list(results.values()), expected, atol=1e-10)
    write_json(evidence / "model-roundtrip.json", {"status": "PASS", "metrics": results})
    print(results)


if __name__ == "__main__":
    main()
