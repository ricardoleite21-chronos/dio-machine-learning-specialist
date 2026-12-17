"""Data splits, reproducibility and artifact utilities."""

from pathlib import Path
import json
import os

# Defaults must be set before CPU numerical libraries are loaded.
for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
):
    os.environ.setdefault(key, "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
from sklearn.datasets import load_digits, load_diabetes  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

SEED = 42
ROOT = Path(__file__).resolve().parents[1]


def outdir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, payload):
    path = Path(path)
    outdir(path.parent)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def digits():
    """Immutable 80/20 stratified split; no held-out training."""
    x, y = load_digits(return_X_y=True)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y)
    return x[tr] / 16.0, x[te] / 16.0, y[tr], y[te]


def regression():
    x, y = load_diabetes(return_X_y=True)
    return train_test_split(x, y, test_size=0.2, random_state=SEED)


def report(directory, name, result):
    path = outdir(directory) / f"{name}.json"
    write_json(path, result)
    return result
