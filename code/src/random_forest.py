"""Train, evaluate, and export the final random forest model.

Run from the project root:

    python -m src.random_forest --run-id rf_final

The model is fitted on train and evaluated on val; the test split remains
sealed for the team's final evaluation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

# Support both `python -m src.random_forest` and PyCharm's "Run file".
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "code"))

from src.data_io import GRADE_NAMES, ROOT, load_split, load_split_full
from src.evaluate import compute_metrics
from src.result_contract import make_metadata, validate_identity, validate_result, write_json

MODEL_ID = "random_forest"
FINAL_PARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "max_depth": 16,
    "min_samples_split": 2,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "class_weight": "balanced_subsample",
    "random_state": 42,
    "n_jobs": -1,
}
SEARCH_SPACE: dict[str, Any] = {
    "n_estimators": [400, 600, 800, 1000],
    "max_depth": [8, 12, 16, 24, None],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", 0.35, 0.5, 0.75, None],
    "class_weight": [None, "balanced", "balanced_subsample"],
    "selection_metric": "val_macro_f1",
    "strategy": "staged comparison on train/val without cross-validation",
}


def build_model(params: dict[str, Any] | None = None) -> Pipeline:
    """Build the complete estimator saved for the team's prediction interface."""
    model_params = {**FINAL_PARAMS, **(params or {})}
    return Pipeline(
        [
            (
                "classifier",
                RandomForestClassifier(**model_params),
            )
        ]
    )


def print_metrics(title: str, metrics: dict[str, Any]) -> None:
    """Print overall, per-class, and confusion-matrix metrics to the terminal."""
    print(f"\n{title}")
    print("-" * 72)
    print(f"Accuracy:        {metrics['accuracy']:.6f}")
    print(f"Macro Precision: {metrics['macro_precision']:.6f}")
    print(f"Macro Recall:    {metrics['macro_recall']:.6f}")
    print(f"Macro F1:        {metrics['macro_f1']:.6f}")
    print("\nPer-class metrics:")
    print(f"{'class':<6}{'name':<8}{'precision':>12}{'recall':>12}{'f1':>12}{'support':>10}")
    for class_id in ("0", "1", "2"):
        values = metrics["per_class"][class_id]
        print(
            f"{class_id:<6}{GRADE_NAMES[int(class_id)]:<8}"
            f"{values['precision']:>12.6f}{values['recall']:>12.6f}"
            f"{values['f1']:>12.6f}{values['support']:>10d}"
        )
    print("\nConfusion matrix (rows=true, columns=predicted):")
    for row in metrics["confusion_matrix"]:
        print("  " + " ".join(f"{value:>6d}" for value in row))


def export_model(
    model: Pipeline,
    run_id: str,
    params: dict[str, Any],
    fit_seconds: float,
) -> tuple[Path, dict[str, Any]]:
    """Save the final model and its validation results, then validate them."""
    record = make_metadata(MODEL_ID, run_id, params, search_space=SEARCH_SPACE)
    X_val, y_val = load_split("val")
    predicted = model.predict(X_val)
    record.update(compute_metrics(y_val, predicted))
    record["fit_seconds"] = float(fit_seconds)

    destination = ROOT / "results" / "models" / MODEL_ID / run_id
    if destination.exists():
        raise ValueError(f"{destination}: 已存在，请更换 run_id")
    destination.mkdir(parents=True)

    write_json(destination / "metrics.json", record)
    pd.DataFrame(
        {
            "__row_id": load_split_full("val")["__row_id"],
            "y_true": y_val,
            "y_pred": predicted,
        }
    ).to_csv(destination / "predictions.csv", index=False, encoding="utf-8-sig")
    joblib.dump(model, destination / "model.joblib")
    validate_result(destination)
    return destination, record


def train_and_export(
    run_id: str,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Fit on train, export validation artifacts, and return both evaluations."""
    validate_identity(MODEL_ID, run_id)
    destination = ROOT / "results" / "models" / MODEL_ID / run_id
    if destination.exists():
        raise ValueError(f"{destination}: 已存在，请更换 run_id")

    X_train, y_train = load_split("train")
    model = build_model()
    start = perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = perf_counter() - start
    train_metrics = compute_metrics(y_train, model.predict(X_train))
    destination, val_metrics = export_model(
        model,
        run_id,
        dict(model.named_steps["classifier"].get_params()),
        fit_seconds,
    )
    return destination, train_metrics, val_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        default="rf_final",
        help="Result directory name under results/models/random_forest/",
    )
    args = parser.parse_args()

    print("Random forest parameters:")
    for key, value in FINAL_PARAMS.items():
        print(f"  {key}: {value}")
    destination, train_metrics, val_metrics = train_and_export(args.run_id)
    print_metrics("Train metrics (diagnostic only; not used for model selection)", train_metrics)
    print_metrics("Validation metrics", val_metrics)
    print(f"\nArtifacts: {destination}")


if __name__ == "__main__":
    main()
