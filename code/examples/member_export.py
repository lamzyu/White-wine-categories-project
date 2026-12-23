"""Copy the export function into your training script; this file does not train a model.

Example call AFTER selecting your final configuration on val:
    export_selected_model(model, "logistic_regression", "selected_v1",
                          {"C": 1.0}, {"C": [0.1, 1.0, 10.0]})
Run from the project root so `src` is importable. params/search_space must be JSON-native.
"""
from pathlib import Path

import joblib
import pandas as pd

from src.data_io import ROOT, load_split, load_split_full
from src.evaluate import compute_metrics
from src.result_contract import make_metadata, validate_result, write_json


def export_selected_model(model, model_id, run_id, params, search_space, fit_seconds=None):
    """The caller owns fitting; this example only predicts val and writes files."""
    record = make_metadata(model_id, run_id, params, search_space)
    X_val, y_val = load_split("val")
    predicted = model.predict(X_val)
    record.update(compute_metrics(y_val, predicted))
    if fit_seconds is not None:
        record["fit_seconds"] = fit_seconds
    destination = ROOT / "results/models" / model_id / run_id
    if destination.exists():
        raise ValueError(f"{destination}: 已存在，请更换 run_id")
    destination.mkdir(parents=True)
    write_json(destination / "metrics.json", record)
    pd.DataFrame({"__row_id": load_split_full("val")["__row_id"],
                  "y_true": y_val, "y_pred": predicted}).to_csv(
        destination / "predictions.csv", encoding="utf-8-sig", index=False)
    joblib.dump(model, destination / "model.joblib")
    validate_result(destination)
    return Path(destination)
