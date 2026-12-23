# 白葡萄酒质量等级分类

基于 UCI Wine Quality 白葡萄酒数据，比较逻辑回归、决策树、随机森林及特征删除消融模型。完整实验报告位于同批提交的“报告汇总”文件夹。模型统一接收完整的 11 项理化指标，返回 0（较低）、1（中等）、2（较高）等级。

## 目录

| 路径 | 内容 |
| --- | --- |
| data/ | 原始数据、数据字典、冻结划分与特征顺序 |
| code/run.py | 命令行统一入口 |
| code/src/ | 数据接口、训练、指标、预测、模型导出及核验 |
| code/members/ | 三类模型及受控删特征 Pipeline 构建 |
| code/examples/ | 训练入口实际调用的模型导出函数 |
| code/tests/ | 指标、输入校验、模型接口与测试集隔离测试 |
| code/make_figures.py | 验证集模型比较图与混淆矩阵生成 |
| image/ | 数据探索、模型解释及比较图 |
| results/models/ | 九个主模型/消融版本及一个多数类基线 |
| results/experiments/ | 三类模型各 67 个配置记录、入选清单和消融分析 |
| results/tables/ | 数据分析、逻辑回归调参及模型解释结果 |
| results/verification/ | 保存模型的验证集核验结果和演示输入 |
| results/final_test/ | 首次测试与补充评估的冻结清单、预测及指标 |

## 环境与快速核验

使用 Python **3.12.16**，依赖见 requirements.txt。模型加载时要求环境版本与保存记录一致。先安装对应的 Python，再在“项目代码包”目录执行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/run.py verify
PYTHONPATH=code python -m unittest discover -s code/tests -v
python code/run.py audit-frozen
```

Windows 可用 `py -3.12 -m venv .venv` 创建环境，通过 `.venv\Scripts\activate` 激活；解释器补丁版本同样需为 3.12.16。

`run.py` 必须提供子命令。在 IDE 中选择相应虚拟环境的 Python 解释器，运行参数填写 `verify`；不带参数会显示 Usage 后退出。

`verify` 加载全部十个保存模型，核对各模型的 397 条验证预测及指标，并检查单条/批量一致性和错误输入拒绝。不训练模型、不读取 test.csv。使用 `--output 独立目录` 可以另存核验结果。

## 预测

```bash
python code/run.py predict results/models/random_forest/rf_final --input results/verification/demo_correct_input.json
python code/run.py predict results/models/random_forest/rf_final --input results/verification/demo_incorrect_input.json
```

两个输入均来自验证集，分别展示分类正确与分类错误案例。输入包含数据字典中的全部 11 项数值特征；输出为等级编号和中文名称，不含置信度。

## 训练与分析入口

- `python code/run.py reproduce --output /tmp/wine_reproduce_new`：重新训练三个模型家族的全部 201 个配置，必须使用独立输出目录；不替换原始实验表及保存模型。
- `python code/run.py tune-logistic`：逻辑回归八组参数比较。
- `python code/run.py export-logistic`：训练并导出逻辑回归新版本 selected_v2_refit。
- `python code/run.py train-forest --run-id rf_refit`：训练并导出随机森林新版本。
- `python code/run.py baseline --run-id baseline_new`：导出多数类基线新版本。
- `python code/run.py logistic-coefficients`：读取逻辑回归保存模型并绘制系数。
- `python code/run.py forest-importance --help`：随机森林重要性分析参数。
- `python code/make_figures.py`：生成验证比较图和混淆矩阵。
- `python code/run.py prepare`：重建数据划分、分析表及探索图；应在工作副本中运行，以免改变冻结文件字节指纹。

调参和绘图入口会更新对应分析表或图，建议在副本中执行。新版本目录存在时，模型导出会拒绝覆盖。`collect` 用于每类模型仅一个版本的汇总；多版本比较使用 `verify/reproduce`。

## 实验协议与结果记录

固定 train/val/test = **3167/397/397**，随机种子 42。训练和消融仅使用 train/val，验证集是开发阶段的选模依据。每类模型包含一个完整特征对照、11 个单删和 55 个双删配置。

`results/final_test/frozen_v1/` 保存 2026-12-19 首次测试的四个模型记录；`delivered_v2/` 保存 2026-12-21 对九个保存模型和多数类基线的补充评估。两次使用同一测试集，补充评估不是新的独立留出测试，不能依据测试排名重新选模。验证集预选为随机森林删除密度版本。

`audit-frozen` 只核对首次测试模型指纹，不读取测试集。`evaluate-delivered` 为补充评估入口，结果目录存在时拒绝覆盖。历史冻结文件保持原始内容，其中的旧目录和脚本名称为当时记录；当前运行方式以本 README 为准。

数据来源：UCI Wine Quality（Cortez 等，2009），白葡萄酒。分工：A 数据准备与探索，B 逻辑回归，C 决策树，D 随机森林，E 公共评估、结果整合及汇报。
