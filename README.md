# WillisFlow · Willis 环血流预测

PhysCal 处理一维波形，CycleNet 估计速度先验，RotorNet 在局部三维窗口中修正速度。模型输出一个心动周期内的 40 帧三维速度，单位为 m/s。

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

模型权重、含病例对应关系的配置、原始网格、流场和实验输出均保留在本地。
