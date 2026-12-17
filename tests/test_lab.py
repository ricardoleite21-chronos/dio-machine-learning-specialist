"""Regression, data, algorithms, artifacts and UI quality gates."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ml_specialist.common import ROOT, digits, regression
from ml_specialist.classical import ga_select, module2, q_learning
from ml_specialist.assistant_pt import TEST, TRAIN, answer, train_assistant, read_audio
from ml_specialist.vision import avatar, avatar_embedding, object_tracking
from ml_specialist.yolo_lab import make_dataset

E = ROOT / "evidence"


def read(name):
    return json.loads((E / name).read_text())


class Splits(unittest.TestCase):
    def test_digits_dimensions(self):
        x, t, y, u = digits()
        self.assertEqual((x.shape, t.shape), ((1437, 64), (360, 64)))

    def test_digits_range(self):
        x, t, _, _ = digits()
        self.assertTrue((x >= 0).all() and (t <= 1).all())

    def test_digits_reproducible(self):
        for a, b in zip(digits(), digits()):
            np.testing.assert_array_equal(a, b)

    def test_classes(self):
        _, _, y, u = digits()
        self.assertEqual(set(y), set(range(10)))
        self.assertEqual(set(y), set(u))

    def test_regression_shapes(self):
        x, t, y, u = regression()
        self.assertEqual(len(y) + len(u), 442)
        self.assertEqual((x.shape[1], t.shape[1]), (10, 10))

    def test_programming_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = module2(tmp)
            self.assertEqual(r["missing"], 0)
            self.assertTrue((Path(tmp) / "regression_train.csv").exists())

    def test_ga_small(self):
        x, _, y, _ = digits()
        mask, h = ga_select(x, y, generations=2, population=4)
        self.assertEqual(mask.shape, (64,))
        self.assertTrue(mask.any())
        self.assertEqual(len(h), 2)
        self.assertGreaterEqual(h[-1], h[0])

    def test_q_learning(self):
        self.assertTrue(q_learning()["reaches_goal"])

    def test_q_path(self):
        p = q_learning()["path"]
        self.assertEqual((p[0], p[-1]), (0, 15))
        self.assertTrue(
            all(abs(a // 4 - b // 4) + abs(a % 4 - b % 4) == 1 for a, b in zip(p, p[1:]))
        )


class Assistant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train_assistant()

    def test_all_intents(self):
        self.assertEqual(set(self.model.classes_), set(TRAIN))

    def test_holdout_distinct(self):
        train = {s for group in TRAIN.values() for s in group}
        test = {s for group in TEST.values() for s in group}
        self.assertFalse(train & test)

    def test_recognize(self):
        self.assertEqual(answer(self.model, "como avaliar a precisão")["intent"], "metricas")

    def test_ood(self):
        self.assertEqual(answer(self.model, "astronauta em marte")["intent"], "desconhecido")

    def test_blank(self):
        self.assertEqual(answer(self.model, "   ")["intent"], "desconhecido")

    def test_limit(self):
        self.assertEqual(answer(self.model, "a" * 501)["intent"], "desconhecido")

    def test_wav(self):
        self.assertEqual(read_audio(E / "test-tone.wav")["sample_rate"], 16000)


class Vision(unittest.TestCase):
    def test_avatar_deterministic(self):
        np.testing.assert_array_equal(avatar(1, 4), avatar(1, 4))

    def test_avatar_distinct(self):
        self.assertFalse(np.array_equal(avatar(0, 4), avatar(1, 4)))

    def test_embedding(self):
        self.assertAlmostEqual(float(np.linalg.norm(avatar_embedding(avatar(1, 4)))), 1.0, places=5)

    def test_yolo_dataset_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, s = make_dataset(tmp, quick=True)
            for split, n in s.items():
                self.assertEqual(len(list((p.parent / "images" / split).glob("*.png"))), n)
                self.assertEqual(len(list((p.parent / "labels" / split).glob("*.txt"))), n)

    def test_yolo_annotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, _ = make_dataset(tmp, quick=True)
            for label in (p.parent / "labels").rglob("*.txt"):
                cls, cx, cy, w, h = map(float, label.read_text().split())
                self.assertIn(cls, (0, 1))
                self.assertTrue(
                    0 <= cx - w / 2 < cx + w / 2 <= 1 and 0 <= cy - h / 2 < cy + h / 2 <= 1
                )

    def test_tracking(self):
        with tempfile.TemporaryDirectory() as tmp:
            obj = object_tracking(Path(tmp))
            self.assertEqual([len(x) for x in obj["tracks"].values()], [12, 12])
            self.assertAlmostEqual(obj["stereo_depth_example_m"], 2.0)


class Evidence(unittest.TestCase):
    def test_all_modules(self):
        for i in range(1, 9):
            self.assertTrue(list(E.glob(f"{i:02d}_*.json")))

    def test_three_engines_agree(self):
        p = read("02_programacao.json")["regression_test_rmse"]
        with (E / "r_regression.csv").open() as f:
            r = float(next(csv.DictReader(f))["rmse"])
        with (E / "scilab_regression.csv").open() as f:
            s = float(next(csv.reader(f))[1])
        self.assertAlmostEqual(p, r, places=7)
        self.assertAlmostEqual(p, s, places=7)

    def test_confusion_sum(self):
        m = read("04_validacao.json")
        self.assertEqual(np.array(m["confusion_matrix"]).sum(), m["test_count"])

    def test_transfer_runs(self):
        m = read("05_deep_learning.json")
        self.assertFalse(m["quick"])
        self.assertEqual(len(m["transfer_loss"]), 12)
        self.assertGreater(m["source_digits_accuracy"], 0.8)

    def test_frameworks_runs(self):
        m = read("06_frameworks.json")
        self.assertEqual(m["epochs"], 20)
        self.assertGreater(m["keras"]["accuracy"], 0.8)
        self.assertGreater(m["pytorch"]["accuracy"], 0.8)

    def test_segmentation(self):
        self.assertGreater(read("05_deep_learning.json")["segmentation"]["iou_micro"], 0.5)

    def test_yolo_real_training(self):
        m = read("08_yolo.json")
        self.assertEqual(m["epochs"], 25)
        self.assertEqual(m["split"]["test"], 40)
        self.assertTrue(0 < m["test_map50_95"] <= m["test_map50"] <= 1)
        self.assertTrue((E / "yolo-training.csv").exists())

    def test_retrieval(self):
        m = read("08_visao.json")["recommendation"]
        self.assertTrue(0 <= m["precision_at_5"] <= m["hit_rate_at_5"] <= 1)

    def test_voice_evidence(self):
        m = read("voice-services.json")
        self.assertEqual(m["gTTS"]["status"], "EXECUTED")
        self.assertEqual(m["SpeechRecognition_google"]["status"], "EXECUTED")

    def test_certificate(self):
        self.assertEqual((ROOT / "docs/certificates/certificate-dio.pdf").read_bytes()[:4], b"%PDF")

    def test_unknown_evidence(self):
        self.assertEqual(
            read("08_visao.json")["virtual_assistant"]["unknown_example"]["intent"], "desconhecido"
        )

    def test_synthetic_disclosed(self):
        self.assertIn("synthetic", read("08_yolo.json")["dataset"])
        self.assertIn("fictional", read("08_visao.json")["avatar_matching"]["data"])


class App(unittest.TestCase):
    def test_pages(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 4)
        for label in app.sidebar.radio[0].options[1:]:
            app.sidebar.radio[0].set_value(label).run()
            self.assertEqual(len(app.exception), 0, label)
        app.sidebar.radio[0].set_value("08 · Visão e PLN").run()
        app.text_input[0].set_value("como preparar os dados").run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("dados" in x.value for x in app.markdown))


if __name__ == "__main__":
    unittest.main()
