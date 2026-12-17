"""Generate fully synthetic annotated assets and train Ultralytics YOLOv8n."""

from .common import outdir, report, SEED
from pathlib import Path
import numpy as np
import cv2
import yaml
import shutil


def make_dataset(directory, quick=False):
    d = outdir(directory).resolve()
    # Independent seeds / rows. One object per image; geometry, color and noise vary.
    sizes = {"train": 32 if quick else 160, "val": 12 if quick else 40, "test": 12 if quick else 40}
    imsize = 96
    for z, (split, n) in enumerate(sizes.items()):
        rng = np.random.default_rng(SEED + 100 * z)
        ip = outdir(d / "images" / split)
        lp = outdir(d / "labels" / split)
        for i in range(n):
            cls = i % 2
            cx, cy = rng.integers(24, 72, 2)
            r = int(rng.integers(11, 21))
            image = rng.integers(0, 30, (imsize, imsize, 3), dtype=np.uint8)
            color = tuple(int(v) for v in rng.integers(125, 255, 3))
            if cls == 0:
                cv2.circle(image, (int(cx), int(cy)), r, color, -1)
            else:
                cv2.rectangle(
                    image, (int(cx - r), int(cy - r)), (int(cx + r), int(cy + r)), color, -1
                )
            cv2.imwrite(str(ip / f"{i:04d}.png"), image)
            (lp / f"{i:04d}.txt").write_text(
                f"{cls} {cx / imsize:.8f} {cy / imsize:.8f} {(2 * r + 1) / imsize:.8f} {(2 * r + 1) / imsize:.8f}\n"
            )
    config = {
        "path": str(d),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "circulo", 1: "quadrado"},
    }
    p = d / "dataset.yaml"
    p.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return p, sizes


def plot_predictions(inferences, path):
    """Render actual model detections, with labels outside the small image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(2, 3, figsize=(10, 8), layout="constrained")
    for i, (ax, result) in enumerate(zip(axes.flat, inferences)):
        ax.imshow(cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB))
        parts = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cls = int(box.cls.item())
            conf = float(box.conf.item())
            color = "#66e3d5" if cls == 0 else "#ffc276"
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2, edgecolor=color))
            parts.append(f"{result.names[cls]} {conf:.2f}")
        ax.set_title(
            f"Teste {i + 1:02d} · " + (", ".join(parts) if parts else "sem detecção"), fontsize=10
        )
        ax.axis("off")
    fig.suptitle(
        "YOLOv8n · predições em imagens sintéticas reservadas", fontsize=14, fontweight="bold"
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_yolo(directory, quick=False):
    from ultralytics import YOLO
    import torch

    d = outdir(directory).resolve()
    torch.set_num_threads(2)
    config, sizes = make_dataset(d / "yolo_dataset", quick)
    model = YOLO("yolov8n.yaml")
    epochs = 1 if quick else 25
    model.train(
        data=str(config),
        epochs=epochs,
        imgsz=96,
        batch=16,
        device="cpu",
        workers=0,
        seed=SEED,
        deterministic=True,
        pretrained=False,
        amp=False,
        project=str(d / "runs"),
        name="yolo_shapes",
        exist_ok=True,
        plots=False,
        mosaic=0,
        fliplr=0.5,
        translate=0.05,
        scale=0.05,
        verbose=False,
    )
    run = Path(model.trainer.save_dir)
    best = YOLO(str(run / "weights" / "best.pt"))
    metrics = best.val(
        data=str(config),
        split="test",
        imgsz=96,
        device="cpu",
        batch=16,
        workers=0,
        plots=False,
        project=str(d / "runs"),
        name="yolo_test",
        verbose=False,
    )
    test_images = sorted((config.parent / "images" / "test").glob("*.png"))
    inferences = best.predict(
        [str(x) for x in test_images[:6]], imgsz=96, device="cpu", conf=0.15, verbose=False
    )
    plot_predictions(inferences, d / "yolo-predictions.png")
    shutil.copyfile(run / "results.csv", d / "yolo-training.csv")
    return report(
        d,
        "08_yolo",
        {
            "dataset": "synthetic geometric shapes",
            "split": sizes,
            "architecture": "YOLOv8n from scratch",
            "epochs": epochs,
            "imgsz": 96,
            "device": "CPU",
            "test_map50": float(metrics.box.map50),
            "test_map50_95": float(metrics.box.map),
            "test_precision": float(metrics.box.mp),
            "test_recall": float(metrics.box.mr),
            "predictions_first_6": [len(i.boxes) for i in inferences],
            "quick": quick,
            "weights_location": "outputs/runs/yolo_shapes/weights/best.pt (generated, not distributed)",
        },
    )
