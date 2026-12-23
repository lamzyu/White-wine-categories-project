"""Run the train/val majority baseline or collect explicitly selected submissions."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".mplconfig"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import ConfusionMatrixDisplay

from .data_io import ROOT, load_split, load_split_full
from .evaluate import compute_metrics
from .result_contract import MODEL_IDS, METRIC_KEYS, make_metadata, validate_identity, validate_result, write_json


def run_baseline(run_id="baseline_v1", output_root=None) -> Path:
    validate_identity("majority", run_id)
    destination = Path(output_root or ROOT / "results/models") / "majority" / run_id
    if destination.exists():
        raise ValueError(f"{destination}: 已存在；请使用新的 run_id，避免覆盖留档")
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    model = DummyClassifier(strategy="most_frequent")
    start = perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = perf_counter() - start
    predicted = model.predict(X_val)
    record = make_metadata("majority", run_id, {"strategy": "most_frequent"}, {})
    record.update(compute_metrics(y_val, predicted))
    record["fit_seconds"] = fit_seconds
    destination.mkdir(parents=True)
    write_json(destination / "metrics.json", record)
    pd.DataFrame({"__row_id": load_split_full("val")["__row_id"],
                  "y_true": y_val, "y_pred": predicted}).to_csv(
        destination / "predictions.csv", index=False, encoding="utf-8-sig")
    joblib.dump(model, destination / "model.joblib")
    validate_result(destination)
    return destination


def collect_results(result_dirs, output_dir, require_all=False):
    if not result_dirs:
        raise ValueError("至少指定一个结果目录")
    records = [validate_result(Path(directory)) for directory in result_dirs]
    ids = [record["model_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("同一模型存在多个版本，请明确只选择一个版本")
    if require_all and set(ids) != MODEL_IDS:
        raise ValueError(f"四模型交付不完整，缺少 {sorted(MODEL_IDS - set(ids))}")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"{output_dir}: 已存在，请指定新的汇总目录")
    # Every submission is checked before any summary output is created.
    records.sort(key=lambda record: (-record["macro_f1"], record["model_id"]))
    output_dir.mkdir(parents=True)
    rows, per_class = [], []
    for record in records:
        identity = {key: record[key] for key in ("model_id", "run_id", "split")}
        rows.append({**identity, **{key: record[key] for key in METRIC_KEYS},
                     "fit_seconds": record.get("fit_seconds")})
        for c, values in record["per_class"].items():
            per_class.append({**identity, "class_id": int(c), **values})
        display = ConfusionMatrixDisplay(np.asarray(record["confusion_matrix"]),
                                         display_labels=[0, 1, 2])
        display.plot(cmap="Blues", values_format="d", colorbar=False)
        display.ax_.set_title(f"{record['model_id']} / {record['run_id']} / val")
        display.figure_.tight_layout()
        display.figure_.savefig(output_dir / f"{record['model_id']}_confusion_matrix.png", dpi=160)
        plt.close(display.figure_)
    pd.DataFrame(rows).to_csv(output_dir / "comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_class).to_csv(output_dir / "per_class.csv", index=False, encoding="utf-8-sig")
    write_json(output_dir / "manifest.json", {
        "schema_version": "1.0", "split": "val", "require_all": require_all,
        "sources": [str(Path(directory).resolve()) for directory in result_dirs],
        "results": records,
    })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    baseline = sub.add_parser("baseline")
    baseline.add_argument("--run-id", default="baseline_v1")
    collect = sub.add_parser("collect")
    collect.add_argument("result_dirs", nargs="+", type=Path)
    collect.add_argument("--output", required=True, type=Path)
    collect.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    if args.command == "baseline":
        print(run_baseline(args.run_id))
    else:
        rows = collect_results(args.result_dirs, args.output, args.require_all)
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
