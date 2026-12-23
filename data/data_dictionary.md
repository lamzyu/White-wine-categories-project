# 数据字典（winequality-white.csv）

- 来源：UCI Machine Learning Repository · Wine Quality（Cortez et al., 2009），葡萄牙 Vinho Verde 白葡萄酒
- 原始文件：`data/raw/winequality-white.csv`（分号分隔，4898 行，引用见 `data/raw/winequality.names`）
- 记录时间：2026-12-07

## 字段说明

| # | 列名 | 类型 | 含义 | 单位/范围 |
|---|------|------|------|-----------|
| 1 | `fixed acidity` | float64 | 非挥发性酸（滴定酸度） | g/dm³；3.8 – 14.2（训练集） |
| 2 | `volatile acidity` | float64 | 挥发性酸（醋酸含量） | g/dm³；0.08 – 1.1（训练集） |
| 3 | `citric acid` | float64 | 柠檬酸 | g/dm³；0 – 1.66（训练集） |
| 4 | `residual sugar` | float64 | 残糖 | g/dm³；0.7 – 65.8（训练集） |
| 5 | `chlorides` | float64 | 氯化物（盐分） | g/dm³；0.009 – 0.346（训练集） |
| 6 | `free sulfur dioxide` | float64 | 游离二氧化硫 | mg/dm³；3 – 289（训练集） |
| 7 | `total sulfur dioxide` | float64 | 总二氧化硫 | mg/dm³；9 – 440（训练集） |
| 8 | `density` | float64 | 密度 | g/cm³；0.98711 – 1.03898（训练集） |
| 9 | `pH` | float64 | pH 值 | —；2.72 – 3.82（训练集） |
| 10 | `sulphates` | float64 | 硫酸盐 | g/dm³；0.23 – 1.06（训练集） |
| 11 | `alcohol` | float64 | 酒精度 | % vol；8 – 14.05（训练集） |
| 12 | `quality` | int64 | 原始感官评分（≥3 位专家中位数），0–10 | 3–9 |

## 派生字段与冻结规则

| 名称 | 说明 |
|------|------|
| `quality_grade` | 目标标签，由 `quality` 按 **v1-2026-12-04** 映射：≤5 → 0（较低）、=6 → 1（中等）、≥7 → 2（较高） |
| `__row_id` | 原始 CSV 行号（0 起，不含表头），仅用于追溯；划分索引以**去重后数据的行位置**为准（见 `split_indices.json` 的 `indices` 与 `row_ids`） |

## 使用约定（全组统一）

1. 特征列**只取** `prepare_data.py` 中 `FEATURES` 的 11 项，顺序固定，见 `data/splits/X_columns.json`。
2. `quality` 与 `quality_grade` **不得作为输入特征**（标签泄漏）。
3. 标准化、缺失填补、特征选择一律放进 Pipeline，**只在 train 上 fit**（val 只能 transform）。
4. 划分以 `data/splits/split_indices.json` 为准，任何成员不得重新随机划分。
5. 测试集只用于第 10 天统一最终评估，之前不参与选模型、调参、特征筛选。

## 数据质量结论（自动生成）

- 缺失值：0；非数值列：无；评分越界：0
- 完全重复记录：937 行，**已去重、每组只保留一条**；原始 4898 行 → 有效 3961 行
- 去重后残留的相同理化输入：0 行（同一瓶酒不会跨集合出现）
- 相同理化输入不同评分：0 组（评估于去重前原始数据），本数据未出现，无需处理标签冲突
- IQR 极端值（任一指标，去重前统计）：883 行（未删除）
