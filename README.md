# WillisFlow · Willis 环血流预测

PhysCal 处理一维波形，CycleNet 估计速度先验，RotorNet 在局部三维窗口中修正速度。模型输出一个心动周期内的 40 帧三维速度，单位为 m/s。

## 测评结果

当前 **WillisFlow（46 人训练）** 在 6 例开发验证上的全周期速度矢量相对误差为 **22.29%**。每例固定抽取 4,096 个位置，覆盖 40 帧。这 6 例参与了模型选择。当前版本的公开测试和院内截断测试尚无可发布的整组评分。

下表为历史模型在两个测试组的全周期速度矢量相对误差。每例使用完整解剖区网格，组内按病例等权平均，数值越低越好。

| 历史模型 | 训练人数 | 公开测试（6 例） | 院内截断外测（9 例） |
| --- | ---: | ---: | ---: |
| B1 | 26 | 23.53% | 25.94% |
| B1 | 52 | 22.43% | 24.24% |
| E2 | 26 | 22.74% | 24.65% |
| E2 | 52 | 21.77% | 23.14% |

[查看测评报告](results/README.md) · [分组汇总](results/summary.csv) · [脱敏逐例对照](results/per_case.csv) · [40 个时相的组均值](results/phase_means.csv)

## 代码目录

| 目录 | 内容 |
| --- | --- |
| [code](code/README.md) | 模型、几何特征、训练接口和推理入口，对应工作站 `Z:/willis/code` 的源码快照 |
| [46版六例验证](46版六例验证/protocol.md) | 六例验证协议、版本校验、两阶段预测和分岔区分析 |
| [分岔形状响应](分岔形状响应/verify.py) | 可独立运行的二维分岔流动数值实验 |

## 运行独立实验

使用装有 NumPy 和 SciPy 的 Python 3.10 或更高版本，在仓库根目录执行以下命令。实验使用合成几何，可在 CPU 上运行。

```powershell
python "分岔形状响应/verify.py" --levels 10
```

省略 `--levels 10` 可计算默认的四档网格。结果以 JSON 输出。

## 使用预测模型

主程序的依赖版本见 [requirements.txt](code/requirements.txt)。完整推理需要支持 BF16 的 NVIDIA GPU。请将本地保存的 `cycle_400.pt`、`cycle_1600.pt`、`rotor.pt` 和 `recipe.json` 放入 `code/WillisFlow/weights/`，再检查环境与权重。

```powershell
python -I -B -X utf8 code/run.py --check
```

[工作站运行说明](code/README.md) 列出了病例输入格式、训练接口及输出字段。六例验证脚本沿用工作站上的绝对路径和原始校验清单，运行前请核对 [common.py](46版六例验证/common.py) 及相关脚本中的路径。绘制分岔流场还需 Matplotlib 和微软雅黑字体。

仓库提供源码和脱敏后的误差统计。模型权重、含病例对应关系的配置、原始网格、CFD 参考场和逐病例三维预测场均保留在本地。
