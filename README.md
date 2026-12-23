# WillisFlow · Willis 环血流预测

用血管几何和一维波形，预测一个心动周期内 40 帧三维速度。

| 模块 | 从这里开始 | 做什么 |
| --- | --- | --- |
| [数据](data/) | [case.py](data/case.py) | 读入病例、网格和波形，构建特征 |
| [训练](training/) | [train.py](training/train.py) | 采样、计算损失、更新参数 |
| [模型](model/) | [predict.py](model/predict.py) | CycleNet 预测速度，RotorNet 做局部修正 |
| [评估](evaluation/) | [测评表](evaluation/results/summary.csv) | 看分组和逐例误差，核对结果 |

## 查看结果

在仓库根目录运行以下命令。只用 Python 标准库，无需 GPU、权重或病例。

```bash
python run.py
```

[分组汇总](evaluation/results/summary.csv) · [脱敏逐例评分](evaluation/results/per_case.csv) · [40 帧时相均值](evaluation/results/phase_means.csv)

## 预测一例

按 [数据说明](data/) 准备病例，按 [模型说明](model/) 放好权重。使用 Python 3.12 和支持 BF16 的 NVIDIA GPU。

```bash
python -m pip install -r requirements.txt
python run.py --check
python run.py path/to/case --output outputs/example
```

输出为 `velocity.npz` 和 `run.json`。训练方法见 [训练说明](training/)。病例、权重和训练名单保留在本地。
