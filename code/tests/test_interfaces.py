"""Behavior tests: formulas, artifact rejection, round trips, and test isolation."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data_io import FEATURES, load_split, load_split_full
from src.evaluate import compute_metrics
from src.predict import load_model, predict_samples
from src.result_contract import read_json, validate_result, write_json
from src.run_experiments import collect_results, run_baseline


class MetricsTests(unittest.TestCase):
    def test_hand_calculated_three_classes(self):
        # M = [[1,1,0], [0,1,1], [0,0,2]]
        m = compute_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 2])
        self.assertEqual(m["confusion_matrix"], [[1, 1, 0], [0, 1, 1], [0, 0, 2]])
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        self.assertAlmostEqual(m["macro_precision"], (1 + 1 / 2 + 2 / 3) / 3)
        self.assertAlmostEqual(m["macro_recall"], (1 / 2 + 1 / 2 + 1) / 3)
        self.assertAlmostEqual(m["macro_f1"], (2 / 3 + 1 / 2 + 4 / 5) / 3)

    def test_absent_class_and_invalid_inputs(self):
        result = compute_metrics([0, 0], [1, 1])
        self.assertEqual(result["per_class"]["2"],
                         {"precision": 0., "recall": 0., "f1": 0., "support": 0})
        for truth, pred in [([], []), ([0], [3]), ([0], [float("nan")]),
                            ([0], [0, 1]), ([True], [1]), (["0"], [0])]:
            with self.subTest(truth=truth, pred=pred), self.assertRaises(ValueError):
                compute_metrics(truth, pred)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.directory = run_baseline("test_run", self.root / "results")
        self.original = read_json(self.directory / "metrics.json")
        self.predictions = pd.read_csv(self.directory / "predictions.csv")

    def test_round_trip_and_summary(self):
        X_val, _ = load_split("val")
        _, y_train = load_split("train")
        majority = int(y_train.value_counts().idxmax())
        model = load_model(self.directory)
        self.assertTrue((model.predict(X_val) == majority).all())
        samples = X_val.iloc[:2].to_dict("records")
        self.assertEqual([row["quality_grade"] for row in predict_samples(self.directory, samples)],
                         model.predict(X_val.iloc[:2]).tolist())
        collect_results([self.directory], self.root / "summary")
        self.assertTrue((self.root / "summary/majority_confusion_matrix.png").is_file())
        with self.assertRaisesRegex(ValueError, "不完整"):
            collect_results([self.directory], self.root / "full", require_all=True)
        self.assertFalse((self.root / "full").exists())
        with self.assertRaisesRegex(ValueError, "多个版本"):
            collect_results([self.directory, self.directory], self.root / "duplicate")

    def test_complete_four_models_and_reordered_predictions(self):
        # Protocol fixtures only: renamed majority artifacts are NOT model experiment results.
        import shutil
        directories = [self.directory]
        for model_id in ("logistic_regression", "decision_tree", "random_forest"):
            target = self.root / "results" / model_id / "fixture"
            shutil.copytree(self.directory, target)
            record = copy.deepcopy(self.original)
            record.update(model_id=model_id, run_id="fixture")
            write_json(target / "metrics.json", record)
            self.predictions.iloc[::-1].to_csv(target / "predictions.csv", index=False)
            directories.append(target)
        rows = collect_results(directories, self.root / "all", require_all=True)
        self.assertEqual(len(rows), 4)

    def test_bad_metrics(self):
        modifications = [lambda r: r.update(macro_f1=.9),
                         lambda r: r.update(schema_version="2.0"),
                         lambda r: r["data_fingerprints"].update({"train.csv": "bad"}),
                         lambda r: r["per_class"]["0"].update(support=1.5),
                         lambda r: r.update(confusion_matrix=[[0., 0., 0.]] * 3),
                         lambda r: r.update(fit_seconds=-1)]
        for change in modifications:
            record = copy.deepcopy(self.original)
            change(record)
            write_json(self.directory / "metrics.json", record)
            with self.assertRaises(ValueError):
                validate_result(self.directory)
        (self.directory / "metrics.json").write_text('{"accuracy":NaN}', encoding="utf-8")
        with self.assertRaises(ValueError):
            validate_result(self.directory)

    def test_bad_predictions(self):
        frames = [self.predictions.iloc[:-1],
                  pd.concat([self.predictions, self.predictions.iloc[:1]]),
                  self.predictions.assign(y_true=2), self.predictions.assign(y_pred=3),
                  self.predictions.assign(y_pred=float("inf")),
                  self.predictions.assign(__row_id=self.predictions["__row_id"] + .5)]
        for frame in frames:
            frame.to_csv(self.directory / "predictions.csv", index=False)
            with self.assertRaises(ValueError):
                validate_result(self.directory)

    def test_prediction_errors(self):
        sample = load_split("val")[0].iloc[0].to_dict()
        inputs = [{key: value for key, value in sample.items() if key != FEATURES[0]},
                  {**sample, "quality": 6}, {**sample, FEATURES[0]: "7.0"},
                  {**sample, FEATURES[0]: float("nan")}, {**sample, FEATURES[0]: True}, []]
        for value in inputs:
            with self.assertRaises(ValueError):
                predict_samples(self.directory, value)
        record = copy.deepcopy(self.original)
        record["environment"]["scikit_learn"] = "0.0"
        write_json(self.directory / "metrics.json", record)
        with self.assertRaisesRegex(ValueError, "environment.scikit_learn"):
            load_model(self.directory)

    def test_no_test_csv_access(self):
        original_read = pd.read_csv
        original_bytes = Path.read_bytes

        def guarded_read(path, *args, **kwargs):
            if Path(path).name == "test.csv":
                raise AssertionError("test.csv must remain unopened")
            return original_read(path, *args, **kwargs)

        def guarded_bytes(path):
            if path.name == "test.csv":
                raise AssertionError("test.csv must remain unopened")
            return original_bytes(path)

        with patch("pandas.read_csv", side_effect=guarded_read), patch.object(Path, "read_bytes", guarded_bytes):
            directory = run_baseline("guarded", self.root / "results")
            collect_results([directory], self.root / "guarded_summary")
            predict_samples(directory, load_split_full("val")[FEATURES].iloc[0].to_dict())


if __name__ == "__main__":
    unittest.main()
