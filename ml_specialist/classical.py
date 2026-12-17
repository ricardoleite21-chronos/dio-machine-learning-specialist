"""Modules 1–4: learning, Python, algorithms, and statistical evaluation."""

from .common import SEED, digits, regression, report, outdir
import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression, Perceptron, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    mean_squared_error,
    r2_score,
    adjusted_rand_score,
    silhouette_score,
    classification_report,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ga_select(x, y, generations=8, population=10, seed=SEED):
    """Genetic feature selection with internal validation only."""
    rng = np.random.default_rng(seed)
    xt, xv, yt, yv = train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
    masks = rng.random((population, x.shape[1])) < 0.65
    history = []

    def fitness(mask):
        if not mask.any():
            return -1.0
        model = SVC(C=3).fit(xt[:, mask], yt)
        return accuracy_score(yv, model.predict(xv[:, mask])) - 0.015 * mask.mean()

    for _ in range(generations):
        scores = np.array([fitness(mask) for mask in masks])
        elite = masks[scores.argsort()[-max(2, population // 3) :]]
        history.append(float(scores.max()))
        children = [elite[-1].copy()]
        while len(children) < population:
            a, b = elite[rng.integers(len(elite), size=2)]
            choose = rng.random(x.shape[1]) < 0.5
            child = np.where(choose, a, b)
            child ^= rng.random(x.shape[1]) < 0.04
            children.append(child)
        masks = np.array(children)
    best = masks[np.argmax([fitness(m) for m in masks])]
    return best, history


def module1(directory):
    x, t, y, u = digits()
    models = {
        "perceptron": Perceptron(random_state=SEED, max_iter=1500),
        "svm_rbf": SVC(C=3),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(32,), max_iter=250, random_state=SEED, early_stopping=True
        ),
    }
    results = {}
    for name, model in models.items():
        model.fit(x, y)
        results[name] = float(accuracy_score(u, model.predict(t)))
    mask, history = ga_select(x, y)
    selected = SVC(C=3).fit(x[:, mask], y)
    return report(
        directory,
        "01_introducao",
        {
            "dataset": "sklearn.load_digits",
            "train": len(y),
            "test": len(u),
            "test_accuracy": results,
            "genetic_algorithm": {
                "features": int(mask.sum()),
                "total_features": len(mask),
                "internal_fitness": history,
                "test_accuracy": float(accuracy_score(u, selected.predict(t[:, mask]))),
            },
        },
    )


def module2(directory):
    d = outdir(directory)
    x, t, y, u = digits()
    frame = pd.DataFrame(x, columns=[f"pixel_{n:02}" for n in range(x.shape[1])])
    frame["label"] = y
    counts = frame.groupby("label").size().to_dict()
    train, test, target, target_test = regression()
    for name, values, labels in (("train", train, target), ("test", test, target_test)):
        df = pd.DataFrame(values, columns=[f"x{i}" for i in range(values.shape[1])])
        df["y"] = labels
        df.to_csv(d / f"regression_{name}.csv", index=False)
    pred = LinearRegression().fit(train, target).predict(test)
    return report(
        d,
        "02_programacao",
        {
            "rows_train": len(frame),
            "features": x.shape[1],
            "label_counts": {str(k): int(v) for k, v in counts.items()},
            "missing": int(frame.isna().sum().sum()),
            "regression_test_rmse": float(np.sqrt(mean_squared_error(target_test, pred))),
        },
    )


def q_learning(seed=SEED, episodes=1200):
    """Small deterministic 4x4 navigation task, complementary demonstration."""
    rng = np.random.default_rng(seed)
    q = np.zeros((16, 4))
    goal = 15

    def step(s, a):
        r, c = divmod(s, 4)
        dr, dc = [(-1, 0), (1, 0), (0, -1), (0, 1)][a]
        return max(0, min(3, r + dr)) * 4 + max(0, min(3, c + dc))

    for ep in range(episodes):
        s = 0
        for _ in range(100):
            a = (
                int(rng.integers(4))
                if rng.random() < max(0.05, 1 - ep / episodes)
                else int(q[s].argmax())
            )
            n = step(s, a)
            reward = 1 if n == goal else -0.05
            q[s, a] += 0.25 * (reward + (0.95 * q[n].max() if n != goal else 0) - q[s, a])
            s = n
            if s == goal:
                break
    path = [0]
    for _ in range(30):
        path.append(step(path[-1], int(q[path[-1]].argmax())))
        if path[-1] == goal:
            break
    return {"path": path, "reaches_goal": path[-1] == goal}


def module3(directory):
    x, t, y, u = digits()
    cls = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)).fit(
        x, y
    )
    a, b, c, d = regression()
    reg = Ridge(alpha=0.5).fit(a, c)
    pca = PCA(n_components=20, random_state=SEED).fit(x)
    low = pca.transform(x)
    clusters = KMeans(n_clusters=10, n_init=10, random_state=SEED).fit_predict(low)
    return report(
        directory,
        "03_algoritmos",
        {
            "classification": {
                "accuracy": float(accuracy_score(u, cls.predict(t))),
                "macro_f1": float(f1_score(u, cls.predict(t), average="macro")),
            },
            "regression": {
                "rmse": float(np.sqrt(mean_squared_error(d, reg.predict(b)))),
                "r2": float(r2_score(d, reg.predict(b))),
            },
            "clustering": {
                "adjusted_rand": float(adjusted_rand_score(y, clusters)),
                "silhouette": float(silhouette_score(low, clusters)),
            },
            "pca": {
                "components": 20,
                "explained_variance": float(pca.explained_variance_ratio_.sum()),
            },
            "reinforcement_learning": q_learning(),
        },
    )


def module4(directory):
    d = outdir(directory)
    x, t, y, u = digits()
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    grid = GridSearchCV(
        make_pipeline(StandardScaler(), SVC()),
        {"svc__C": [0.5, 3, 10], "svc__gamma": ["scale", 0.02]},
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
    )
    grid.fit(x, y)
    pred = grid.predict(t)
    cm = confusion_matrix(u, pred, labels=np.arange(10))
    rng = np.random.default_rng(SEED)
    correct = (pred == u).astype(float)
    ci = bootstrap(
        (correct,),
        np.mean,
        confidence_level=0.95,
        n_resamples=2000,
        random_state=rng,
        method="percentile",
    ).confidence_interval
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=9,
                color="white" if cm[i, j] > cm.max() / 2 else "#142a40",
            )
    ax.set(
        xlabel="Predito",
        ylabel="Real",
        title="Matriz de confusão — dígitos (teste reservado)",
        xticks=range(10),
        yticks=range(10),
    )
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(d / "confusion-matrix.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(grid.cv_results_)[
        ["param_svc__C", "param_svc__gamma", "mean_test_score", "std_test_score"]
    ].to_csv(d / "cv_results.csv", index=False)
    return report(
        d,
        "04_validacao",
        {
            "best_params": grid.best_params_,
            "cv_macro_f1": float(grid.best_score_),
            "test_accuracy": float(accuracy_score(u, pred)),
            "test_macro_f1": float(f1_score(u, pred, average="macro")),
            "accuracy_bootstrap_ci95": [float(ci.low), float(ci.high)],
            "test_count": len(u),
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(
                u, pred, output_dict=True, zero_division=0
            ),
        },
    )
