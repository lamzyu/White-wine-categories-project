"""
data_io.py —— 成员 A 提供给全组的统一数据接口
================================================
B/C/D/E 一律通过本模块取数据，不要各自 read_csv 或重新划分，保证：
  * 特征列顺序一致（FEATURES）
  * 标签编码一致（quality_grade: 0/1/2）
  * 划分一致（train/val/test，来自 data/splits/split_indices.json）

实验采用 train 训练 / val 选择 / test 封存 的三分方案，**不做交叉验证**：
  train → 拟合模型、调参
  val   → 选择模型与参数（唯一的开发期验证信号）
  test  → 原冻结配置已于 2026-12-19 首次评估，后续不用于消融选择

用法：
    from src.data_io import load_split, load_meta, FEATURES, TARGET, GRADE_NAMES
    Xtr, ytr = load_split("train")          # 返回 DataFrame / Series
    Xva, yva = load_split("val")
    Xte, yte = load_split("test")

    model.fit(Xtr, ytr)
    val_score = macro_f1(yva, model.predict(Xva))   # 用 val 选模型
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "data/splits"

RAW_LABEL = "quality"
TARGET = "quality_grade"
GRADE_NAMES = {0: "较低", 1: "中等", 2: "较高"}

_meta = json.loads((SPLIT_DIR / "X_columns.json").read_text(encoding="utf-8"))
FEATURES: list[str] = _meta["features"]

_CACHE: dict[str, pd.DataFrame] = {}


def load_split(name: str) -> tuple[pd.DataFrame, pd.Series]:
    """读取 train / val / test，返回 (X, y)。X 列顺序固定为 FEATURES。"""
    if name not in {"train", "val", "test"}:
        raise ValueError(f"未知集合 {name!r}，可选 train/val/test")
    if name not in _CACHE:
        _CACHE[name] = pd.read_csv(SPLIT_DIR / f"{name}.csv")
    df = _CACHE[name]
    return df[FEATURES].copy(), df[TARGET].astype(int).copy()


def load_split_full(name: str) -> pd.DataFrame:
    """含 quality / quality_grade / __row_id 的完整表，用于误判分析等。"""
    if name not in _CACHE:
        _CACHE[name] = pd.read_csv(SPLIT_DIR / f"{name}.csv")
    return _CACHE[name].copy()


def load_meta() -> dict:
    """划分元信息：种子、比例、等级规则、各集合行数、原始行号映射。"""
    return json.loads((SPLIT_DIR / "split_indices.json").read_text(encoding="utf-8"))


def majority_baseline() -> int:
    """多数类基线预测的类别（E 的对照基线用），由训练集决定。"""
    _, y = load_split("train")
    return int(y.value_counts().idxmax())


if __name__ == "__main__":
    for s in ("train", "val", "test"):
        X, y = load_split(s)
        print(f"{s:<5} X={X.shape} y 分布={y.value_counts().sort_index().to_dict()}")
    print("多数类基线类别:", majority_baseline(), GRADE_NAMES[majority_baseline()])
    print("划分基准:", load_meta()["split_by"])
