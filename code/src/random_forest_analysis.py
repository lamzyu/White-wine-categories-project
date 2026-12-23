"""Compute and visualize feature importance for the final random forest.

Run from the project root:

    python -m src.random_forest_analysis

The analysis is read-only with respect to the trained model and data. It writes
one CSV table, one JSON metadata file, and one PNG figure under results/ and image/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Support both `python -m src.random_forest_analysis` and PyCharm "Run file".
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "code"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.font_manager import FontProperties
from sklearn.inspection import permutation_importance

from src.data_io import FEATURES, ROOT, load_split
from src.evaluate import compute_metrics
from src.predict import load_model
from src.result_contract import validate_result

DEFAULT_RESULT_DIR = ROOT / "results" / "models" / "random_forest" / "rf_final"
DEFAULT_TABLE = ROOT / "results" / "tables" / "random_forest_feature_importance.csv"
DEFAULT_META = ROOT / "results" / "tables" / "random_forest_feature_importance_meta.json"
DEFAULT_FIGURE = ROOT / "image" / "05_随机森林特征重要性.png"

FEATURE_NAMES_CN = {
    "fixed acidity": "非挥发性酸",
    "volatile acidity": "挥发性酸",
    "citric acid": "柠檬酸",
    "residual sugar": "残糖",
    "chlorides": "氯化物",
    "free sulfur dioxide": "游离二氧化硫",
    "total sulfur dioxide": "总二氧化硫",
    "density": "密度",
    "pH": "pH",
    "sulphates": "硫酸盐",
    "alcohol": "酒精度",
}


def compute_importance(
    result_dir: Path,
    n_repeats: int,
    seed: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute training impurity importance and validation permutation importance."""
    validate_result(result_dir)
    model = load_model(result_dir)
    X_val, y_val = load_split("val")
    baseline_macro_f1 = compute_metrics(y_val, model.predict(X_val))["macro_f1"]

    classifier = model.named_steps["classifier"]
    impurity = classifier.feature_importances_
    perm = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="f1_macro",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=n_jobs,
    )

    table = pd.DataFrame(
        {
            "feature": FEATURES,
            "feature_cn": [FEATURE_NAMES_CN[name] for name in FEATURES],
            "impurity_importance": impurity.astype(float),
            "permutation_macro_f1_mean": perm.importances_mean.astype(float),
            "permutation_macro_f1_std": perm.importances_std.astype(float),
        }
    )
    table["impurity_pct"] = table["impurity_importance"] * 100.0
    table["impurity_rank"] = (
        table["impurity_importance"].rank(method="min", ascending=False).astype(int)
    )
    table["permutation_rank"] = (
        table["permutation_macro_f1_mean"].rank(method="min", ascending=False).astype(int)
    )
    table["rank_change_impurity_to_permutation"] = (
        table["impurity_rank"] - table["permutation_rank"]
    )
    table = table.sort_values("permutation_macro_f1_mean", ascending=False).reset_index(drop=True)

    metadata = {
        "model_id": "random_forest",
        "run_id": result_dir.name,
        "split": "val",
        "n_validation_samples": int(len(X_val)),
        "permutation_scoring": "f1_macro",
        "baseline_val_macro_f1": float(baseline_macro_f1),
        "n_repeats": int(n_repeats),
        "seed": int(seed),
        "impurity_source": "RandomForestClassifier.feature_importances_",
        "impurity_scope": "training fit; lower impurity decrease weighted by class weights",
        "permutation_scope": "validation Macro-F1 decrease after shuffling one feature",
        "interpretation": "importance is predictive association, not causal effect",
    }
    return table, metadata


def save_figure(table: pd.DataFrame, metadata: dict[str, Any], destination: Path) -> None:
    """Create a two-panel comparison of impurity and permutation importance."""
    # The project-local matplotlib cache may predate the Windows fonts. Loading
    # explicit font files avoids missing-glyph warnings while staying portable.
    regular_font = Path(r"C:\Windows\Fonts\msyh.ttc")
    if not regular_font.is_file():
        regular_font = Path(r"C:\Windows\Fonts\simhei.ttf")
    bold_font = Path(r"C:\Windows\Fonts\msyhbd.ttc")
    if not bold_font.is_file():
        bold_font = regular_font
    zh_font = (
        FontProperties(fname=str(regular_font))
        if regular_font.is_file()
        else FontProperties(family=["Microsoft YaHei", "SimHei"])
    )
    zh_font_bold = (
        FontProperties(fname=str(bold_font))
        if bold_font.is_file()
        else FontProperties(family=["Microsoft YaHei", "SimHei"], weight="bold")
    )

    # Display both panels in permutation-importance order to expose rank changes.
    ordered = table.sort_values("permutation_macro_f1_mean", ascending=True).reset_index(drop=True)
    labels = [
        f"{row.feature}（{row.feature_cn}）"
        for row in ordered.itertuples(index=False)
    ]
    y = list(range(len(ordered)))
    color_blue = "#3B6EA8"
    color_orange = "#D9772A"
    text_color = "#222222"
    grid_color = "#D9DDE3"

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.5, 7.2),
        sharey=True,
        constrained_layout=True,
    )

    impurity = ordered["impurity_importance"].to_numpy()
    perm_mean = ordered["permutation_macro_f1_mean"].to_numpy()
    perm_std = ordered["permutation_macro_f1_std"].to_numpy()

    axes[0].barh(y, impurity, color=color_blue, height=0.68)
    axes[0].set_title(
        "A. 不纯度重要性（训练集拟合）",
        fontsize=13,
        pad=12,
        fontproperties=zh_font_bold,
    )
    axes[0].set_xlabel(
        "归一化平均不纯度下降（合计为 1）",
        fontsize=11,
        fontproperties=zh_font,
    )
    axes[0].set_xlim(0, max(impurity) * 1.23)
    for yi, value in zip(y, impurity):
        axes[0].text(
            value + max(impurity) * 0.015,
            yi,
            f"{value:.4f}",
            va="center",
            ha="left",
            fontsize=9.5,
            color=text_color,
        )

    axes[1].barh(
        y,
        perm_mean,
        xerr=perm_std,
        color=color_orange,
        height=0.68,
        error_kw={"ecolor": "#444444", "elinewidth": 1.1, "capsize": 3},
    )
    axes[1].set_title(
        "B. 置换重要性（验证集 Macro-F1 下降）",
        fontsize=13,
        pad=12,
        fontproperties=zh_font_bold,
    )
    axes[1].set_xlabel(
        "Macro-F1 平均下降量（误差线：±1 标准差）",
        fontsize=11,
        fontproperties=zh_font,
    )
    axes[1].set_xlim(0, max(perm_mean + perm_std) * 1.38)
    for yi, mean_value, std_value in zip(y, perm_mean, perm_std):
        axes[1].text(
            mean_value + std_value + max(perm_mean + perm_std) * 0.025,
            yi,
            f"{mean_value:.4f} ± {std_value:.4f}",
            va="center",
            ha="left",
            fontsize=9.3,
            color=text_color,
        )

    axes[0].set_yticks(y, labels, fontsize=10.5, fontproperties=zh_font)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x", color=grid_color, linewidth=0.8, alpha=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=9.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#999999")
        ax.spines["bottom"].set_color("#999999")

    fig.suptitle(
        f"随机森林特征重要性（验证集 Macro-F1 = {metadata['baseline_val_macro_f1']:.4f}）",
        fontsize=16,
        fontproperties=zh_font_bold,
    )
    fig.text(
        0.5,
        -0.015,
        (
            f"验证集 n={metadata['n_validation_samples']}；置换重复 "
            f"{metadata['n_repeats']} 次；随机种子 {metadata['seed']}。"
            "两种重要性均表示预测关联，不代表因果效应。"
        ),
        ha="center",
        fontsize=9.5,
        color="#555555",
        fontproperties=zh_font,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--output-figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--n-repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Parallel jobs for permutation importance; 1 is the portable default.",
    )
    args = parser.parse_args()
    if args.n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")

    table, metadata = compute_importance(
        args.result_dir,
        args.n_repeats,
        args.seed,
        args.n_jobs,
    )
    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    args.output_meta.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_table, index=False, encoding="utf-8-sig")
    args.output_meta.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    save_figure(table, metadata, args.output_figure)

    print(
        table[
            [
                "feature",
                "feature_cn",
                "impurity_importance",
                "impurity_rank",
                "permutation_macro_f1_mean",
                "permutation_macro_f1_std",
                "permutation_rank",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print(f"\nTable:  {args.output_table}")
    print(f"Meta:   {args.output_meta}")
    print(f"Figure: {args.output_figure}")


if __name__ == "__main__":
    main()
