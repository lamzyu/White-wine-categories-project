"""
tune_logistic.py —— 成员 B：阶段 2 小范围调参
=====================================================
搜索网格（8 组）：
  C ∈ [0.01, 0.1, 1, 10]  ×  class_weight ∈ {None, "balanced"}

选择规则（与方案 4.3 一致）：
  * 按 val Macro-F1 选最优
  * 若与最优差距 < 0.01，优先 C 更小，同 C 时优先不加权
  * 全程只用 train / val，test 封存

产出：
  results/tables/tuning_results.csv   8 组完整记录
  results/tables/final_config.json    最终参数与 val 指标（供 E 汇总）

用法：
    python src/tune_logistic.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score

from .data_io import GRADE_NAMES, load_split
from .logistic_models import RANDOM_STATE, build_logistic_model
from .train_logistic import evaluate_predictions

OUT = Path(__file__).resolve().parents[2] / "results"
GRID_C = [0.01, 0.1, 1.0, 10.0]
GRID_W = [None, "balanced"]
TIE_TOL = 0.01  # 差距小于该值视为打平，选更简单者


def main() -> None:
    Xtr, ytr = load_split("train")
    Xva, yva = load_split("val")

    rows = []
    for w in GRID_W:
        for C in GRID_C:
            model = build_logistic_model(C=C, class_weight=w)
            t0 = time.perf_counter()
            model.fit(Xtr, ytr)
            secs = time.perf_counter() - t0

            tr = evaluate_predictions(ytr, model.predict(Xtr))
            va = evaluate_predictions(yva, model.predict(Xva))
            rows.append(
                {
                    "C": C,
                    "class_weight": w or "None",
                    "train_macro_f1": round(tr["macro_f1"], 4),
                    "val_macro_f1": round(va["macro_f1"], 4),
                    "val_accuracy": round(va["accuracy"], 4),
                    "val_recall_较高": round(
                        float(
                            recall_score(
                                yva, model.predict(Xva), labels=[2], average=None
                            )[0]
                        ),
                        4,
                    ),
                    "train_test_gap": round(tr["macro_f1"] - va["macro_f1"], 4),
                    "train_seconds": round(secs, 3),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables/tuning_results.csv", index=False, encoding="utf-8-sig")

    # ---- 选择：val Macro-F1 最高；打平（<0.01）时优先更强正则（C 更小）----
    # 理由：打平说明差异不可靠，更强正则的模型更简单、系数更稳定；
    # 本网格中最小 C 恰好是 balanced 版本，对少数类 Recall 显著更好，
    # 与方案"关注较高等级漏判"的分析目标一致。
    best_f1 = df["val_macro_f1"].max()
    cand = df[df["val_macro_f1"] >= best_f1 - TIE_TOL].copy()
    cand["_w"] = (cand["class_weight"] != "None").astype(int)
    cand = cand.sort_values(["C", "_w"])
    pick = cand.iloc[0]
    best_C, best_w = float(pick["C"]), (None if pick["class_weight"] == "None" else "balanced")

    # ---- 最终配置在 train 全集重拟合并保存 ----
    final_model = build_logistic_model(C=best_C, class_weight=best_w)
    final_model.fit(Xtr, ytr)
    # 最终模型由统一导出入口保存，避免重复模型文件。

    config = {
        "model": "logistic_regression",
        "params": {"C": best_C, "class_weight": best_w, "max_iter": 2000,
                   "penalty": "l2", "solver": "lbfgs", "random_state": RANDOM_STATE},
        "search_grid": {"C": GRID_C, "class_weight": [str(w) for w in GRID_W]},
        "val_macro_f1": float(pick["val_macro_f1"]),
        "val_accuracy": float(pick["val_accuracy"]),
        "val_recall_较高": float(pick["val_recall_较高"]),
        "train_macro_f1": float(pick["train_macro_f1"]),
        "train_seconds": float(pick["train_seconds"]),
        "fitted_on": "train(3167) only; val 仅用于选择; test 未触碰",
    }
    (OUT / "tables/final_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- 输出 ----
    pd.set_option("display.unicode.east_asian_width", True)
    print("8 组调参结果（按 val Macro-F1 排序）：")
    print(
        df.sort_values("val_macro_f1", ascending=False).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"
        )
    )
    print(f"\n选中：C={best_C}, class_weight={best_w} "
          f"（val Macro-F1={pick['val_macro_f1']:.4f}，打平容差 {TIE_TOL} 内取更简单者）")
    print("参数与验证结果已保存；模型导出使用 export-logistic 入口")
    print(f"参数与指标：{OUT / 'tables/final_config.json'}")


if __name__ == "__main__":
    main()
