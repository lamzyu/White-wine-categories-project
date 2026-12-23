"""
models.py —— 三位模型负责人的模型构建函数
================================================
约定（与 A/E 的冻结接口一致）：
  * 每个函数返回一个未拟合的 sklearn Pipeline / 模型，超参数通过参数传入
  * 数据一律通过 src.data_io 的 load_split 获取，本模块不读文件、不划分数据
  * 预处理（标准化等）必须放进 Pipeline，只在 train 上 fit
  * random_state 固定 42，保证可复现

当前实现：
  * build_logistic_model  成员 B：标准化 + 逻辑回归

待补充：
  * build_decision_tree   成员 C
  * build_random_forest   成员 D
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def build_logistic_model(
    C: float = 1.0,
    class_weight: str | dict | None = None,
    max_iter: int = 2000,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """成员 B：标准化 + 多分类逻辑回归 Pipeline（L2 正则 + lbfgs，sklearn 默认）。

    为什么先标准化：11 个理化指标量纲差异大（total sulfur dioxide 达数百，
    pH 仅约 3），不标准化时 L2 正则会不公平地惩罚大尺度特征，
    且系数大小无法横向比较（阶段 3 系数分析依赖标准化后的系数）。

    参数
    ----
    C : 正则化强度的倒数，越小正则越强；调参范围见 train_logistic.py
    class_weight : None 或 "balanced"，后者按类别频率反比加权，
        用于处理等级不平衡（0/1/2 ≈ 34%/45%/21%）
    """
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    C=C,
                    max_iter=max_iter,
                    class_weight=class_weight,
                    random_state=random_state,
                ),
            ),
        ]
    )
