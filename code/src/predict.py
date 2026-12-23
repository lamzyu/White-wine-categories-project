"""Load a local team artifact and predict complete 11-feature samples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data_io import FEATURES, GRADE_NAMES
from .evaluate import validate_labels
from .result_contract import environment, read_json, validate_metadata


def load_model(result_dir):
    result_dir = Path(result_dir)
    record = read_json(result_dir / "metrics.json")
    validate_metadata(record)
    current = environment()
    for name, version in current.items():
        if record["environment"][name] != version:
            raise ValueError(f"environment.{name}: 保存版本 {record['environment'][name]}，"
                             f"当前版本 {version}；请使用成员记录的环境")
    # joblib is for trusted local team artifacts, not arbitrary downloaded files.
    model = joblib.load(result_dir / "model.joblib")
    if not callable(getattr(model, "predict", None)):
        raise ValueError("model.joblib: 必须提供 predict(X)")
    if getattr(model, "n_features_in_", None) != len(FEATURES):
        raise ValueError("model.joblib: 输入特征数必须为 11")
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != FEATURES:
        raise ValueError("model.joblib: 特征顺序与冻结约定不一致")
    return model


def _prepare_samples(samples):
    if isinstance(samples, dict):
        samples = [samples]
    if not isinstance(samples, list) or not samples:
        raise ValueError("samples: 必须为单样本对象或非空对象列表")
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"samples[{index}]: 必须为对象")
        missing, extra = set(FEATURES) - sample.keys(), sample.keys() - set(FEATURES)
        if missing or extra:
            raise ValueError(f"samples[{index}]: 缺列 {sorted(missing)}；多余列 {sorted(extra)}")
        for key, value in sample.items():
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError(f"samples[{index}].{key}: 必须为有限数字，不能为字符串或布尔值")
    return pd.DataFrame(samples, columns=FEATURES)


def predict_samples(result_dir, samples):
    inputs = _prepare_samples(samples)
    predictions = validate_labels(load_model(result_dir).predict(inputs), "model.predict")
    if len(predictions) != len(inputs):
        raise ValueError("model.predict: 返回样本数不一致")
    return [{"quality_grade": int(c), "grade_name": GRADE_NAMES[int(c)]} for c in predictions]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--input", required=True, type=Path, help="UTF-8 JSON 单样本对象或对象列表")
    args = parser.parse_args()
    print(json.dumps(predict_samples(args.result_dir, read_json(args.input)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
