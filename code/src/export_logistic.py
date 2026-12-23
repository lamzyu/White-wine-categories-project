"""逻辑回归最终模型导出（结果协议 v1.0）。

从项目代码包根目录运行：
    python code/run.py export-logistic

最终配置（val 网格 8 组打平后按方案取最强正则）：
    C=0.01, class_weight="balanced", L2 + lbfgs, max_iter=2000, seed=42
流程：train 拟合 -> val 预测 -> 写 metrics.json / predictions.csv / model.joblib -> 自校验

导出函数统一复用 code/examples/member_export.py，避免重复维护结果写出逻辑。
"""
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_io import ROOT, load_split, load_split_full
from src.evaluate import compute_metrics
from src.result_contract import make_metadata, validate_result, write_json

MODEL_ID = "logistic_regression"
RUN_ID = "selected_v2_refit"

PARAMS = {"C": 0.01, "class_weight": "balanced", "penalty": "l2",
          "solver": "lbfgs", "max_iter": 2000}
SEARCH_SPACE = {"C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"]}


def build_logistic_model(C=1.0, class_weight=None, max_iter=2000, random_state=42):
    """标准化 + 多分类逻辑回归 Pipeline（与成员 B 交付代码一致）。"""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=C, max_iter=max_iter,
                                  class_weight=class_weight,
                                  random_state=random_state)),
    ])


from examples.member_export import export_selected_model


def main():
    X_train, y_train = load_split("train")
    model = build_logistic_model(C=PARAMS["C"], class_weight=PARAMS["class_weight"],
                                 max_iter=PARAMS["max_iter"])
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    destination = export_selected_model(model, MODEL_ID, RUN_ID,
                                        PARAMS, SEARCH_SPACE,
                                        fit_seconds=round(fit_seconds, 4))
    print(f"导出并校验通过: {destination}")


if __name__ == "__main__":
    main()
