"""
coef_analysis.py —— 成员 B：阶段 3 逻辑回归系数分析
=====================================================
对 results/models/logistic_regression/selected_v2/model.joblib（C=0.01, class_weight=balanced，
在 train 全集上拟合）提取标准化后的系数，回答：
  哪些理化指标与质量等级关联最明显？方向如何？

解读口径（方案 4.4 要求）：
  系数反映的是"控制其他指标后，该指标与某等级的条件关联方向"，
  只能说明关联，不能写成"改变某指标就能提高酒质"的因果结论。

产出：
  results/tables/logistic_coefficients.csv   3 类 × 11 特征系数表
  image/05_逻辑回归系数.png        分面横向条形图

用法：
    python src/coef_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from .data_io import FEATURES, GRADE_NAMES

OUT = Path(__file__).resolve().parents[2] / "results"
MODEL_PATH = OUT / "models/logistic_regression/selected_v2/model.joblib"

# Windows 中文字体，避免图中文字变方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FEATURE_CN = {
    "fixed acidity": "固定酸度", "volatile acidity": "挥发酸",
    "citric acid": "柠檬酸", "residual sugar": "残糖",
    "chlorides": "氯化物", "free sulfur dioxide": "游离二氧化硫",
    "total sulfur dioxide": "总二氧化硫", "density": "密度",
    "pH": "pH", "sulphates": "硫酸盐", "alcohol": "酒精度",
}


def main() -> None:
    model = joblib.load(MODEL_PATH)
    lr = model.named_steps["lr"]
    # coef_ 形状 (3, 11)：每个等级一行，特征已标准化，系数大小可横向比较
    coef = pd.DataFrame(
        lr.coef_, columns=[FEATURE_CN[f] for f in FEATURES],
        index=[GRADE_NAMES[i] for i in lr.classes_],
    )
    coef.to_csv(OUT / "tables/logistic_coefficients.csv", encoding="utf-8-sig")

    # ---- 分面横向条形图：每个等级一列 ----
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5), sharex=True)
    for ax, grade in zip(axes, coef.index):
        s = coef.loc[grade].sort_values()
        colors = ["#c0392b" if v > 0 else "#2c7fb8" for v in s]
        ax.barh(s.index, s.values, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"等级「{grade}」")
        ax.set_xlabel("标准化系数")
    fig.suptitle("逻辑回归系数分析（C=0.01, class_weight=balanced）\n"
                 "红=正向关联，蓝=负向关联", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT.parent / "image/05_逻辑回归系数.png", dpi=150)
    print(f"图已保存：{OUT.parent / 'image/05_逻辑回归系数.png'}")
    print(f"系数表已保存：{OUT / 'tables/logistic_coefficients.csv'}")

    # ---- 控制台输出各等级 |系数| 前 5 ----
    print("\n各等级影响最大的 5 个指标（按 |系数| 排序）：")
    for grade in coef.index:
        top = coef.loc[grade].abs().sort_values(ascending=False).head(5)
        print(f"\n【{grade}】")
        for name in top.index:
            v = coef.loc[grade, name]
            print(f"  {name:<8} {v:+.3f}  {'正向' if v > 0 else '负向'}")


if __name__ == "__main__":
    main()
