"""Protocol v1.0: metadata, strict JSON, data identity and artifact validation."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

from .data_io import FEATURES, SPLIT_DIR, load_split_full
from .evaluate import compute_metrics

MODEL_IDS = {"majority", "logistic_regression", "decision_tree", "random_forest"}
METRIC_KEYS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")


def environment() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__, "joblib": joblib.__version__}


def data_fingerprints() -> dict:
    # Deliberately never hash or open test.csv.
    return {name: hashlib.sha256((SPLIT_DIR / name).read_bytes()).hexdigest()
            for name in ("split_indices.json", "X_columns.json", "train.csv", "val.csv")}


def validate_identity(model_id: str, run_id: str) -> None:
    if model_id not in MODEL_IDS:
        raise ValueError(f"model_id: 可选 {sorted(MODEL_IDS)}")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError("run_id: 使用 ASCII 字母、数字、下划线或短横线，并以字母数字开头")


def make_metadata(model_id: str, run_id: str, params: dict, search_space: dict) -> dict:
    """Metadata helper only; members retain control of fitting and file export."""
    validate_identity(model_id, run_id)
    return {"schema_version": "1.0", "model_id": model_id, "run_id": run_id,
            "split": "val", "seed": 42, "trained_on": "train", "features": list(FEATURES),
            "params": params, "search_space": search_space,
            "environment": environment(), "data_fingerprints": data_fingerprints()}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _reject_constant(value):
    raise ValueError(f"JSON 不允许 {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 重复键: {key}")
        result[key] = value
    return result


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=_reject_constant,
                      object_pairs_hook=_unique_object)


def validate_metadata(record: dict) -> None:
    if not isinstance(record, dict):
        raise ValueError("metrics.json: 顶层必须为对象")
    required = {"schema_version", "model_id", "run_id", "split", "seed", "trained_on",
                "features", "params", "search_space", "environment", "data_fingerprints"}
    missing = required - record.keys()
    if missing:
        raise ValueError(f"metrics.json: 缺少字段 {sorted(missing)}")
    validate_identity(record["model_id"], record["run_id"])
    if type(record["seed"]) is not int:
        raise ValueError("seed: 必须为整数 42")
    for key, value in {"schema_version": "1.0", "split": "val", "seed": 42,
                       "trained_on": "train", "features": FEATURES,
                       "data_fingerprints": data_fingerprints()}.items():
        if record[key] != value:
            raise ValueError(f"{key}: 与本地冻结约定不一致")
    for key in ("params", "search_space", "environment"):
        if not isinstance(record[key], dict):
            raise ValueError(f"{key}: 必须为对象")
    for key in environment():
        if not isinstance(record["environment"].get(key), str) or not record["environment"][key]:
            raise ValueError(f"environment.{key}: 缺少版本字符串")
    if "fit_seconds" in record:
        _number(record["fit_seconds"], "fit_seconds", upper=None)


def _number(value, name, upper=1):
    if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name}: 必须为有限非负数字")
    if upper is not None and value > upper:
        raise ValueError(f"{name}: 必须在 0—{upper} 之间")


def _compare_metrics(record, actual):
    for key in METRIC_KEYS:
        _number(record.get(key), key)
        if abs(record[key] - actual[key]) > 1e-8:
            raise ValueError(f"{key}: 与 predictions.csv 重算结果不一致")
    per_class = record.get("per_class")
    if not isinstance(per_class, dict) or set(per_class) != {"0", "1", "2"}:
        raise ValueError("per_class: 必须包含且仅包含 0/1/2")
    for c in ("0", "1", "2"):
        if not isinstance(per_class[c], dict):
            raise ValueError(f"per_class.{c}: 必须为对象")
        for key in ("precision", "recall", "f1"):
            value = per_class[c].get(key)
            _number(value, f"per_class.{c}.{key}")
            if abs(value - actual["per_class"][c][key]) > 1e-8:
                raise ValueError(f"per_class.{c}.{key}: 重算不一致")
        support = per_class[c].get("support")
        if type(support) is not int or support != actual["per_class"][c]["support"]:
            raise ValueError(f"per_class.{c}.support: 必须为正确的整数计数")
    matrix = record.get("confusion_matrix")
    if (not isinstance(matrix, list) or len(matrix) != 3
            or any(not isinstance(row, list) or len(row) != 3 for row in matrix)
            or any(type(v) is not int or v < 0 for row in matrix for v in row)
            or matrix != actual["confusion_matrix"]):
        raise ValueError("confusion_matrix: 必须为正确的 3×3 非负整数矩阵")


def validate_result(result_dir: Path) -> dict:
    """Validate without deserializing the submitted model or reading test data."""
    result_dir = Path(result_dir)
    try:
        record = read_json(result_dir / "metrics.json")
        validate_metadata(record)
        if result_dir.name != record["run_id"] or result_dir.parent.name != record["model_id"]:
            raise ValueError("目录: 必须为 <model_id>/<run_id>")
        if not (result_dir / "model.joblib").is_file():
            raise ValueError("model.joblib: 文件不存在")
        if not (result_dir / "model.joblib").stat().st_size:
            raise ValueError("model.joblib: 文件为空")
        predictions = pd.read_csv(result_dir / "predictions.csv", encoding="utf-8-sig")
        if list(predictions.columns) != ["__row_id", "y_true", "y_pred"]:
            raise ValueError("predictions.csv: 列必须为 __row_id,y_true,y_pred")
        ids = predictions["__row_id"]
        if ids.dtype.kind not in "iu" or ids.isna().any() or ids.duplicated().any():
            raise ValueError("__row_id: 必须为不重复的整数")
        expected = load_split_full("val").set_index("__row_id")
        if set(ids) != set(expected.index):
            raise ValueError("__row_id: 验证集样本缺失或存在多余样本")
        actual = compute_metrics(predictions["y_true"], predictions["y_pred"])
        truth = expected.loc[ids, "quality_grade"].to_numpy()
        if not np.array_equal(predictions["y_true"].to_numpy(), truth):
            raise ValueError("y_true: 与原始行号对应的验证标签不一致")
        _compare_metrics(record, actual)
        return record
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise ValueError(f"{result_dir}: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(description="查询数据指纹，或只读校验成员交付")
    parser.add_argument("--validate", type=Path)
    args = parser.parse_args()
    if args.validate:
        record = validate_result(args.validate)
        print(f"通过: {record['model_id']}/{record['run_id']}")
    else:
        print(json.dumps({"features": FEATURES, "data_fingerprints": data_fingerprints(),
                          "environment": environment()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
