"""
train_logistic.py —— 成员 B：逻辑回归训练与验证脚本
=====================================================
阶段 1：初版模型跑通
  train 拟合 → val 评估（Macro-F1 主指标，Accuracy 与各类 P/R/F1 辅助）
  对照多数类基线（由 train 决定），确认模型显著优于基线。

口径红线：
  * 只使用 train / val；test 封存，本脚本绝不读取
  * 不重新划分数据，全部走 data_io 接口
  * 评估统一调用 src.evaluate.compute_metrics

用法：
    python src/train_logistic.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from .data_io import GRADE_NAMES, load_split, majority_baseline
from .logistic_models import build_logistic_model


def macro_f1(y_true, y_pred) -> float:
    """主指标：各类别 F1 的等权平均（组内统一口径，zero_division=0）。"""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def evaluate_predictions(y_true, y_pred) -> dict:
    """返回汇总指标 + 各类别指标（统一公共指标的表格展示适配）。"""
    from .evaluate import compute_metrics
    result = compute_metrics(y_true, y_pred)
    result["per_class"] = pd.DataFrame([
        {"等级": GRADE_NAMES[i], **result["per_class"][str(i)]}
        for i in (0, 1, 2)
    ])
    return result



def main() -> None:
    Xtr, ytr = load_split("train")
    Xva, yva = load_split("val")

    # ---- 对照：多数类基线（E 的正式实现到位前，这里仅作量级参考）----
    baseline_cls = majority_baseline()
    y_base = np.full_like(yva, baseline_cls)
    base = evaluate_predictions(yva, y_base)

    # ---- 初版逻辑回归：C=1.0，不加权 ----
    model = build_logistic_model(C=1.0, class_weight=None)
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    train_seconds = time.perf_counter() - t0

    lr = evaluate_predictions(yva, model.predict(Xva))

    # ---- 输出 ----
    print("=" * 56)
    print("阶段 1：初版逻辑回归（C=1.0, class_weight=None）")
    print("=" * 56)
    print(f"train={Xtr.shape[0]} 条 / val={Xva.shape[0]} 条，训练耗时 {train_seconds:.3f}s")
    print(f"\n[多数类基线] 全猜“{GRADE_NAMES[baseline_cls]}”")
    print(f"  Macro-F1 = {base['macro_f1']:.4f}   Accuracy = {base['accuracy']:.4f}")
    print(f"\n[逻辑回归]")
    print(f"  Macro-F1 = {lr['macro_f1']:.4f}   Accuracy = {lr['accuracy']:.4f}")
    print(f"  相对基线 Macro-F1 提升 = {lr['macro_f1'] - base['macro_f1']:+.4f}")
    print("\n各类别指标（val）：")
    print(lr["per_class"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
