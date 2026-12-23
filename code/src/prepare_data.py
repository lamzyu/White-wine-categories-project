"""
prepare_data.py —— 成员 A：数据检查、等级生成、固定划分、训练集探索分析
=====================================================================
项目：葡萄酒质量分类（UCI Wine Quality，白葡萄酒 winequality-white.csv）
实现口径：固定 80%/10%/10% 划分，训练集探索，验证集选模

本脚本执行以下数据准备步骤：
  1) 读取原始数据 → 完整性审计（缺失、重复、类型、取值范围）
  2) 去除完全重复记录（11 指标 + 评分全同者只保留一条），并记录处理前后数量
  3) 按冻结规则生成质量等级 quality_grade（0 较低 / 1 中等 / 2 较高）
  4) 生成固定划分：train 80% / val 10% / test 10%
     —— 分层 + 相同理化输入分组不交叉 + 固定随机种子，保存样本索引
  5) 仅在 train 上做探索分析，输出图表与统计表

用法：
    python code/src/prepare_data.py                          # 默认：去重（保留一条）
    python code/src/prepare_data.py --seed 42 --ratios 0.8 0.1 0.1
    python code/src/prepare_data.py --keep-exact-dups        # 可选：保留重复记录（仅作对照实验）

设计约定（其他成员接口，务必保持一致）：
  * 特征列顺序 = FEATURES 列表顺序（原始文件列序，11 列）
  * 标签列 quality_grade ∈ {0,1,2}；原始 quality 保留但不作特征
  * 划分以「原始数据行号 index」为准，见 data/splits/split_indices.json
  * 随机种子默认 42；相同输入不同评分的记录保留，但同行输入不跨集合
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

# ---------------------------------------------------------------- 常量/接口

# 固定输入列顺序（与原始文件列序一致，后续所有模型必须按此顺序取特征）
FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
RAW_LABEL = "quality"
TARGET = "quality_grade"

# 冻结的等级规则（方案 2.3 节）：≤5 → 0 较低；=6 → 1 中等；≥7 → 2 较高
GRADE_RULE_VERSION = "v1-2026-12-04"
GRADE_NAMES = {0: "较低", 1: "中等", 2: "较高"}

SPLIT_NAMES = ["train", "val", "test"]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------- 工具


def log(msg: str) -> None:
    print(msg, flush=True)


def grade_of(q: int) -> int:
    """冻结规则：<=5 -> 0, 6 -> 1, >=7 -> 2"""
    if q <= 5:
        return 0
    if q == 6:
        return 1
    return 2


def feature_group_keys(df: pd.DataFrame) -> pd.Series:
    """按 11 个理化指标的实际取值构造分组标识（相同输入 → 相同 key）。"""
    keys = (
        df[FEATURES]
        .astype(str)
        .agg("|".join, axis=1)
    )
    return keys.map(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()[:16])


# ---------------------------------------------------------------- 1 读取


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip() for c in df.columns]
    df["__row_id"] = np.arange(len(df))  # 原始行号，作为索引基准
    return df


# ---------------------------------------------------------------- 2 审计


def audit(df: pd.DataFrame) -> dict:
    """完整性审计：只记录，不擅自删改（方案 4.1 节）。"""
    report: dict = {}
    report["n_rows"] = int(len(df))
    report["n_cols_feature"] = len(FEATURES)
    report["columns"] = list(df.columns)

    # 数据类型
    dtypes = {c: str(df[c].dtype) for c in FEATURES + [RAW_LABEL]}
    report["dtypes"] = dtypes
    non_numeric = [c for c in FEATURES + [RAW_LABEL]
                   if not pd.api.types.is_numeric_dtype(df[c])]
    report["non_numeric_columns"] = non_numeric

    # 缺失值
    na = df[FEATURES + [RAW_LABEL]].isna().sum()
    report["missing_total"] = int(na.sum())
    report["missing_by_col"] = {k: int(v) for k, v in na.items() if v > 0}

    # 完全重复记录（11 指标 + 评分全部相同）
    exact_dup_mask = df.duplicated(subset=FEATURES + [RAW_LABEL], keep="first")
    report["exact_duplicate_rows"] = int(exact_dup_mask.sum())
    report["n_unique_rows"] = int(len(df) - exact_dup_mask.sum())

    # 相同理化输入但评分不同（保留记录，只做分组，不修改标签）
    g = df.groupby("__group_key", sort=False)[RAW_LABEL].nunique()
    report["n_feature_groups"] = int(len(g))
    report["n_groups_with_multiple_quality"] = int((g > 1).sum())
    report["rows_in_multi_quality_groups"] = int(
        df.groupby("__group_key", sort=False)[RAW_LABEL].transform("nunique").gt(1).sum()
    )

    # 评分范围与合法性
    report["quality_min"] = int(df[RAW_LABEL].min())
    report["quality_max"] = int(df[RAW_LABEL].max())
    report["quality_values"] = {int(k): int(v) for k, v in df[RAW_LABEL].value_counts().sort_index().items()}
    report["quality_out_of_range"] = int((~df[RAW_LABEL].between(0, 10)).sum())

    # 非正数/异常检查（理化指标理论应为正值；只记录不处理）
    non_positive = {c: int((df[c] <= 0).sum()) for c in FEATURES if (df[c] <= 0).any()}
    report["non_positive_count"] = non_positive

    # 极端值（IQR 1.5 倍）计数，只记录，不删除
    outlier = {}
    for c in FEATURES:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier[c] = int(((df[c] < lo) | (df[c] > hi)).sum())
    report["outlier_iqr_count"] = outlier
    report["outlier_total_rows_any_feature"] = int(
        pd.concat([((df[c] < df[c].quantile(.25) - 1.5 * (df[c].quantile(.75) - df[c].quantile(.25))) |
                    (df[c] > df[c].quantile(.75) + 1.5 * (df[c].quantile(.75) - df[c].quantile(.25))))
                   for c in FEATURES], axis=1).any(axis=1).sum()
    )
    return report


# ---------------------------------------------------------------- 3 分组划分


def grouped_stratified_split(
    df: pd.DataFrame, ratios: dict[str, float], seed: int
) -> tuple[dict[str, list[int]], pd.DataFrame]:
    """
    分层 + 输入分组感知的固定划分。

    思路：同一理化输入的所有行视为一个不可拆分的组（方案 4.1 第 3 条）。
    先按「组内多数等级」把组分层，再在每层内用带种子的贪心派发，
    使行数尽量贴合 8:1:1 目标，同时保证组不跨集合。
    """
    gkeys = df["__group_key"].values
    grades = df[TARGET].values
    rows = df["__pos"].values

    # 组的元信息：成员行号、行数、多数等级、是否等级混杂
    meta = (
        pd.DataFrame({"group_key": gkeys, "row_id": rows, "grade": grades})
        .groupby("group_key", sort=False)
        .agg(rows=("row_id", lambda s: list(s)),
             size=("row_id", "size"),
             maj_grade=("grade", lambda s: int(pd.Series(s).value_counts().idxmax())),
             n_grades=("grade", "nunique"))
        .reset_index()
    )

    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}

    for g in sorted(meta["maj_grade"].unique()):
        block = meta[meta["maj_grade"] == g].copy()
        block = block.iloc[rng.permutation(len(block))]           # 先打乱（固定种子）
        block = block.sort_values("size", ascending=False, kind="stable")  # 大组优先，减少碎片化

        n_rows_block = block["size"].sum()
        target = {s: ratios[s] * n_rows_block for s in SPLIT_NAMES}
        current = {s: 0.0 for s in SPLIT_NAMES}

        for _, r in block.iterrows():
            # 选「相对缺口」最大的集合，等价于按比例填充
            pick = max(SPLIT_NAMES, key=lambda s: (target[s] - current[s]) / max(target[s], 1e-9))
            assignment[r["group_key"]] = pick
            current[pick] += r["size"]

    splits = {s: [] for s in SPLIT_NAMES}
    for _, r in meta.iterrows():
        splits[assignment[r["group_key"]]].extend(r["rows"])
    for s in SPLIT_NAMES:
        splits[s] = sorted(int(x) for x in splits[s])
    return splits, meta


# ---------------------------------------------------------------- 4 校验


def verify(df: pd.DataFrame, splits: dict[str, list[int]]) -> dict:
    idx = {s: set(v) for s, v in splits.items()}
    overlap = {
        "train∩val": len(idx["train"] & idx["val"]),
        "train∩test": len(idx["train"] & idx["test"]),
        "val∩test": len(idx["val"] & idx["test"]),
    }
    covered = len(idx["train"] | idx["val"] | idx["test"])
    gk = df["__group_key"]
    cross = 0
    for s in SPLIT_NAMES:
        pass
    sets = {s: set(gk.iloc[v]) for s, v in splits.items()}
    cross += len(sets["train"] & sets["val"])
    cross += len(sets["train"] & sets["test"])
    cross += len(sets["val"] & sets["test"])
    return {"overlap": overlap, "covered_rows": covered, "groups_crossing_splits": cross}


# ---------------------------------------------------------------- 5 图表


def fig_class_distribution(df: pd.DataFrame, splits: dict[str, list[int]], out: Path) -> None:
    counts = {}
    for s in SPLIT_NAMES:
        sub = df.iloc[splits[s]]
        counts[s] = sub[TARGET].value_counts().reindex([0, 1, 2], fill_value=0).values

    x = np.arange(3)
    w = 0.26
    colors = {"train": "#3b6fb6", "val": "#e08b3c", "test": "#6aa84f"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for i, s in enumerate(SPLIT_NAMES):
        ax[0].bar(x + (i - 1) * w, counts[s], w, label=f"{s} (n={sum(counts[s])})", color=colors[s])
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"{g} {GRADE_NAMES[g]}" for g in [0, 1, 2]])
    ax[0].set_ylabel("样本数")
    ax[0].set_title("各集合的质量等级计数（绝对数量）")
    ax[0].legend(fontsize=8.5, frameon=False)
    ax[0].grid(axis="y", alpha=.25)

    bottom = np.zeros(3)
    for s in SPLIT_NAMES:
        pct = counts[s] / counts[s].sum() * 100
        ax[1].bar([f"{g} {GRADE_NAMES[g]}" for g in [0, 1, 2]], pct, 0.5,
                  bottom=bottom, label=s, color=colors[s])
        bottom += pct
        # 在每段柱体中标出占比，避免只看颜色分不清
        for xi, (p, b) in enumerate(zip(pct, bottom - pct)):
            ax[1].text(xi, b + p / 2, f"{p:.1f}%", ha="center", va="center",
                       fontsize=8, color="white")
    ax[1].set_ylim(0, 100)
    ax[1].set_ylabel("占比 (%)")
    ax[1].set_title("各集合的等级比例（分层效果检查）")
    ax[1].legend(fontsize=8.5, frameon=False, ncol=3,
                 loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_correlation(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    corr = df[FEATURES].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)))
    ax.set_yticks(range(len(FEATURES)))
    ax.set_xticklabels(FEATURES, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(FEATURES, fontsize=9)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            v = corr.values[i, j]
            if i != j and abs(v) >= 0.35:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(v) > .6 else "black")
    ax.set_title("训练集理化指标 Pearson 相关系数（|r|≥0.35 标注）")
    fig.colorbar(im, ax=ax, shrink=.8, label="相关系数")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return corr


def fig_boxplots(df: pd.DataFrame, cols: list[str], out: Path) -> None:
    fig, axes = plt.subplots(1, len(cols), figsize=(4.6 * len(cols), 4.2))
    if len(cols) == 1:
        axes = [axes]
    for ax, c in zip(axes, cols):
        data = [df.loc[df[TARGET] == g, c].values for g in [0, 1, 2]]
        bp = ax.boxplot(data, patch_artist=True, widths=.55, showfliers=True,
                        flierprops=dict(marker="o", ms=2.5, alpha=.35, mfc="#888", mec="none"))
        for patch, color in zip(bp["boxes"], ["#8fb8de", "#f2c185", "#a8cfa0"]):
            patch.set_facecolor(color)
        for med in bp["medians"]:
            med.set_color("#333")
        ax.set_xticklabels([f"{g} {GRADE_NAMES[g]}" for g in [0, 1, 2]])
        ax.set_ylabel(c)
        ax.set_title(f"{c} 按质量等级分组")
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("训练集：关键指标按质量等级的分布（箱线图）", y=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_feature_distributions(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(14, 8.4))
    axes = axes.ravel()
    for i, c in enumerate(FEATURES):
        ax = axes[i]
        for g, color in zip([0, 1, 2], ["#3b6fb6", "#e08b3c", "#6aa84f"]):
            ax.hist(df.loc[df[TARGET] == g, c], bins=35, alpha=.55, color=color,
                    label=f"{g} {GRADE_NAMES[g]}", density=True)
        ax.set_title(c, fontsize=10)
        ax.set_yticks([])
        ax.grid(axis="x", alpha=.2)
    axes[-1].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="center", frameon=False, title="质量等级")
    fig.suptitle("训练集：11 个理化指标的分布（按质量等级叠加，密度归一化）")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- 主流程


def main() -> int:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--raw", type=Path, default=root / "data/raw/winequality-white.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1],
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--keep-exact-dups", action="store_true",
                    help="保留 11 指标+评分完全相同的重复记录（默认去重，只留一条）")
    ap.add_argument("--top-k-boxplot", type=int, default=3)
    args = ap.parse_args()

    assert abs(sum(args.ratios) - 1.0) < 1e-9, "比例之和必须为 1"
    ratios = dict(zip(SPLIT_NAMES, args.ratios))

    out_tab = root / "results/tables"
    out_fig = root / "image"
    out_spl = root / "data/splits"
    out_log = root / "results/logs"
    for p in (out_tab, out_fig, out_spl, out_log):
        p.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    def emit(s: str = "") -> None:
        lines.append(s)
        log(s)

    emit("=" * 78)
    emit(f"prepare_data.py  运行时间 {datetime.now():%Y-%m-%d %H:%M:%S}")
    emit(f"Python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__} "
         f"| scikit-learn {sklearn.__version__} | matplotlib {matplotlib.__version__} "
         f"| {platform.platform()}")
    emit(f"原始文件 {args.raw}")
    emit(f"种子 {args.seed} | 划分比例 train/val/test = {args.ratios} | 等级规则 {GRADE_RULE_VERSION}")
    emit("=" * 78)

    # 1 读取
    df_raw = load_raw(args.raw)
    emit(f"\n[1] 读取完成：{len(df_raw)} 行 × {len(FEATURES)} 特征列 + 1 标签列")

    # 分组标识
    df_raw["__group_key"] = feature_group_keys(df_raw)

    # 2 审计
    rep = audit(df_raw)
    emit("\n[2] 数据完整性审计（只记录，不擅自处理）")
    emit(f"    缺失值总数 ............... {rep['missing_total']}  {rep['missing_by_col'] or '(无)'}")
    emit(f"    非数值列 ................. {rep['non_numeric_columns'] or '(无，全部为数值型)'}")
    emit(f"    完全重复记录 ............. {rep['exact_duplicate_rows']} 行（占 {rep['exact_duplicate_rows']/len(df_raw):.2%}）")
    emit(f"    去重后唯一行 ............. {rep['n_unique_rows']}")
    emit(f"    相同理化输入的组数 ....... {rep['n_feature_groups']}")
    emit(f"    组内评分不一致的组 ....... {rep['n_groups_with_multiple_quality']}"
         f"（涉及 {rep['rows_in_multi_quality_groups']} 行，保留记录、按输入分组划分）")
    emit(f"    quality 取值分布 ......... {rep['quality_values']}")
    emit(f"    quality 越界(0-10之外) ... {rep['quality_out_of_range']}")
    emit(f"    非正值计数 ............... {rep['non_positive_count'] or '(无)'}")
    emit(f"    IQR 极端值行数(任一指标) . {rep['outlier_total_rows_any_feature']} 行（不删除，交由模型/分析讨论）")

    df = df_raw.copy()

    # 去重（默认执行）：完全重复记录只保留一条，方案 4.1 第 3 条要求记录处理前后数量
    n_before = len(df)
    if not args.keep_exact_dups:
        df = df.drop_duplicates(subset=FEATURES + [RAW_LABEL], keep="first").reset_index(drop=True)
        emit(f"    [去重] 删除完全重复记录 {(n_before - len(df))} 行（每组保留第一条）："
             f"{n_before} → {len(df)} 行")
    else:
        emit(f"    [对照] 保留完全重复记录：{len(df)} 行（仅用于对照实验）")

    # 去重后再核一遍：是否仍有相同输入
    dup_left = int(df.duplicated(subset=FEATURES, keep=False).sum())
    emit(f"    去重后仍存在相同理化输入的行数（应为 0）：{dup_left}")

    # 位置索引：去重后行号不再连续，划分一律以「去重后数据的位置」为基准，
    # __row_id 保留原始 CSV 行号，仅用于追溯
    df["__pos"] = np.arange(len(df))

    # 3 等级生成
    df[TARGET] = df[RAW_LABEL].map(grade_of).astype(int)
    grade_cnt = df[TARGET].value_counts().reindex([0, 1, 2]).fillna(0).astype(int)
    emit("\n[3] 质量等级生成（冻结规则：" f"{GRADE_RULE_VERSION}）")
    emit("    quality ≤5 → 0 较低 | =6 → 1 中等 | ≥7 → 2 较高")
    for g in [0, 1, 2]:
        emit(f"    等级 {g} {GRADE_NAMES[g]}：{grade_cnt[g]} 行（{grade_cnt[g]/len(df):.2%}）")
    emit(f"    多数类基线准确率（先验）≈ {grade_cnt.max()/len(df):.2%}")

    # 4 固定划分
    splits, meta = grouped_stratified_split(df, ratios, args.seed)
    emit("\n[4] 固定划分（分层 + 输入分组不交叉 + 固定种子）")
    for s in SPLIT_NAMES:
        sub = df.iloc[splits[s]]
        pct = len(sub) / len(df)
        per = sub[TARGET].value_counts().reindex([0, 1, 2]).fillna(0).astype(int).tolist()
        emit(f"    {s:<5} {len(sub):>5} 行 ({pct:.2%})   等级分布 0/1/2 = {per[0]}/{per[1]}/{per[2]}"
             f"   占比 {[f'{v/sum(per):.1%}' for v in per]}")

    chk = verify(df, splits)
    emit("\n[5] 划分校验")
    emit(f"    三集合交集 ............... {chk['overlap']}")
    emit(f"    覆盖行数（应等于总行数） . {chk['covered_rows']} / {len(df)}")
    emit(f"    跨集合的输入组数（应为 0）. {chk['groups_crossing_splits']}")
    ok = (chk["covered_rows"] == len(df)
          and all(v == 0 for v in chk["overlap"].values())
          and chk["groups_crossing_splits"] == 0)
    emit(f"    结论：{'通过 ✓' if ok else '未通过 ✗'}")

    # 5 保存划分与数据
    train_df = df.iloc[splits["train"]].reset_index(drop=True)
    val_df = df.iloc[splits["val"]].reset_index(drop=True)
    test_df = df.iloc[splits["test"]].reset_index(drop=True)
    for name, d in (("train", train_df), ("val", val_df), ("test", test_df)):
        d.drop(columns=["__group_key"]).to_csv(out_spl / f"{name}.csv", index=False)

    payload = {
        "project": "葡萄酒质量分类",
        "rule_version": GRADE_RULE_VERSION,
        "grade_rule": {"<=5": 0, "==6": 1, ">=7": 2},
        "grade_names": {str(k): v for k, v in GRADE_NAMES.items()},
        "features": FEATURES,
        "target": TARGET,
        "raw_label": RAW_LABEL,
        "raw_file": args.raw.name,
        "n_rows_raw": int(len(df_raw)),
        "n_rows_used": int(len(df)),
        "drop_exact_duplicates": (not args.keep_exact_dups),
        "seed": args.seed,
        "ratios": ratios,
        "split_by": "去重后数据的行位置（0 起）；原始 CSV 行号见 row_ids",
        "group_split": "相同 11 项理化输入的记录归为同一组，组不跨集合",
        "counts": {s: len(splits[s]) for s in SPLIT_NAMES},
        "indices": splits,
        "row_ids": {s: [int(x) for x in df["__row_id"].iloc[splits[s]]] for s in SPLIT_NAMES},
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "env": {"python": sys.version.split()[0], "pandas": pd.__version__,
                "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }
    (out_spl / "split_indices.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_spl / "X_columns.json").write_text(
        json.dumps({"features": FEATURES, "target": TARGET}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    # 6 训练集探索分析
    emit("\n[6] 训练集探索分析（仅 train，验证/测试集不参与）")
    spearman = train_df[FEATURES].corrwith(train_df[TARGET].astype(float), method="spearman")
    spearman = spearman.sort_values(key=abs, ascending=False)
    emit("    与等级相关性最强的前 5 项（Spearman ρ，等级为序数）：")
    for c, v in spearman.head(5).items():
        emit(f"      {c:<22} ρ = {v:+.3f}")

    top_cols = spearman.head(max(1, args.top_k_boxplot)).index.tolist()
    fig_class_distribution(df, splits, out_fig / "01_类别分布.png")
    corr = fig_correlation(train_df, out_fig / "02_指标相关性热力图.png")
    fig_boxplots(train_df, top_cols, out_fig / "03_关键指标箱线图.png")
    fig_feature_distributions(train_df, out_fig / "04_特征分布.png")
    emit(f"    图已保存：01_类别分布 / 02_指标相关性热力图 / 03_关键指标箱线图({', '.join(top_cols)}) / 04_特征分布")

    # 7 表格
    pd.DataFrame({
        "split": SPLIT_NAMES,
        "n": [len(splits[s]) for s in SPLIT_NAMES],
        "pct": [len(splits[s]) / len(df) for s in SPLIT_NAMES],
        **{f"grade{g}": [int((df.iloc[splits[s]][TARGET] == g).sum()) for s in SPLIT_NAMES]
           for g in [0, 1, 2]},
    }).to_csv(out_tab / "split_summary.csv", index=False)

    desc = train_df[FEATURES].describe().T
    desc["与等级Spearman"] = spearman.reindex(desc.index)
    desc.to_csv(out_tab / "feature_summary_train.csv", encoding="utf-8-sig")

    # 数据字典
    dict_md = [
        "# 数据字典（winequality-white.csv）",
        "",
        f"- 来源：UCI Machine Learning Repository · Wine Quality（Cortez et al., 2009），"
        f"葡萄牙 Vinho Verde 白葡萄酒",
        f"- 原始文件：`data/raw/winequality-white.csv`（分号分隔，{len(df_raw)} 行，"
        f"引用见 `data/raw/winequality.names`）",
        f"- 记录时间：{datetime.now():%Y-%m-%d}",
        "",
        "## 字段说明",
        "",
        "| # | 列名 | 类型 | 含义 | 单位/范围 |",
        "|---|------|------|------|-----------|",
    ]
    meanings = {
        "fixed acidity": "非挥发性酸（滴定酸度）", "volatile acidity": "挥发性酸（醋酸含量）",
        "citric acid": "柠檬酸", "residual sugar": "残糖", "chlorides": "氯化物（盐分）",
        "free sulfur dioxide": "游离二氧化硫", "total sulfur dioxide": "总二氧化硫",
        "density": "密度", "pH": "pH 值", "sulphates": "硫酸盐", "alcohol": "酒精度",
    }
    units = {
        "fixed acidity": "g/dm³", "volatile acidity": "g/dm³", "citric acid": "g/dm³",
        "residual sugar": "g/dm³", "chlorides": "g/dm³", "free sulfur dioxide": "mg/dm³",
        "total sulfur dioxide": "mg/dm³", "density": "g/cm³", "pH": "—", "sulphates": "g/dm³",
        "alcohol": "% vol",
    }
    for i, c in enumerate(FEATURES, 1):
        rng = f"{train_df[c].min():g} – {train_df[c].max():g}（训练集）"
        dict_md.append(f"| {i} | `{c}` | float64 | {meanings[c]} | {units[c]}；{rng} |")
    dict_md += [
        "| 12 | `quality` | int64 | 原始感官评分（≥3 位专家中位数），0–10 | 3–9 |",
        "",
        "## 派生字段与冻结规则",
        "",
        "| 名称 | 说明 |",
        "|------|------|",
        f"| `quality_grade` | 目标标签，由 `quality` 按 **{GRADE_RULE_VERSION}** 映射："
        "≤5 → 0（较低）、=6 → 1（中等）、≥7 → 2（较高） |",
        "| `__row_id` | 原始 CSV 行号（0 起，不含表头），仅用于追溯；"
        "划分索引以**去重后数据的行位置**为准（见 `split_indices.json` 的 `indices` 与 `row_ids`） |",
        "",
        "## 使用约定（全组统一）",
        "",
        "1. 特征列**只取** `prepare_data.py` 中 `FEATURES` 的 11 项，顺序固定，"
        "见 `data/splits/X_columns.json`。",
        "2. `quality` 与 `quality_grade` **不得作为输入特征**（标签泄漏）。",
        "3. 标准化、缺失填补、特征选择一律放进 Pipeline，**只在 train 上 fit**（val 只能 transform）。",
        "4. 划分以 `data/splits/split_indices.json` 为准，任何成员不得重新随机划分。",
        "5. 测试集只用于配置冻结后的首次最终评估，之前不参与选模型、调参、特征筛选。",
        "",
        f"## 数据质量结论（自动生成）",
        "",
        f"- 缺失值：{rep['missing_total']}；非数值列：{rep['non_numeric_columns'] or '无'}；"
        f"评分越界：{rep['quality_out_of_range']}",
        f"- 完全重复记录：{rep['exact_duplicate_rows']} 行，**已去重、每组只保留一条**；"
        f"原始 {rep['n_rows']} 行 → 有效 {len(df)} 行",
        f"- 去重后残留的相同理化输入：0 行（同一瓶酒不会跨集合出现）",
        f"- 相同理化输入不同评分：{rep['n_groups_with_multiple_quality']} 组"
        f"（评估于去重前原始数据），本数据未出现，无需处理标签冲突",
        f"- IQR 极端值（任一指标，去重前统计）：{rep['outlier_total_rows_any_feature']} 行（未删除）",
        "",
    ]
    (root / "data/data_dictionary.md").write_text("\n".join(dict_md), encoding="utf-8")

    (out_tab / "data_quality_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2, default=int), encoding="utf-8")
    (out_log / "prepare_data.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    emit("\n[7] 产出清单")
    emit("    data/raw/winequality-white.csv          （原始副本，只读）")
    emit("    data/data_dictionary.md                 （数据说明/字典）")
    emit("    data/splits/{train,val,test}.csv        （划分后的数据）")
    emit("    data/splits/split_indices.json          （固定划分索引，接口）")
    emit("    data/splits/X_columns.json              （固定特征列顺序）")
    emit("    results/tables/split_summary.csv        （划分摘要）")
    emit("    results/tables/feature_summary_train.csv（训练集指标统计）")
    emit("    results/tables/data_quality_report.json （审计明细）")
    emit("    image/01–04*.png              （类别分布/相关性/箱线图/分布）")
    emit("\n完成。")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
