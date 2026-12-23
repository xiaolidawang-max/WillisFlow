# 训练

[train.py](train.py) 提供单步训练接口。[batches.py](batches.py) 负责抽样，[supervision.py](supervision.py) 从 CFD 速度生成监督信号。

1. 用 `data.case.read_case` 和 `load_mesh` 读取病例，构造 `data.patient.Patient(case, mesh)` 并调用 `build_geometry()`。参考速度按 40 帧、全网格单元、三个分量排列，单位为 m/s。
2. 训练 CycleNet 时，为每例建立 `CyclePool(patient, velocity)`。使用训练组的 `pool.q` 计算归一化统计。每步从 4 名不同训练者中分别采样，轮换 4 套锚点。
3. 训练 RotorNet 时，按 `recipe.json` 的三折划分，为每例提供排除了整折的 CycleNet 快照。构造 `RotorPool(patient, velocity, nets, fitted_on)`，用 `pool.g` 计算归一化统计。

下面以 CycleNet 为例。`pools` 是全部训练者的采样池列表，`selected` 包含当前步选中的 4 个池。

```python
from model.predict import move
from training.train import CYCLE, normalization, setup, train_step

stats = normalization(CYCLE, [pool.q for pool in pools])
model, optimizer, ema = setup(CYCLE, stats, device="cuda")

step = 1
batch = [move(pool.sample(seed=step, bank=(step - 1) % 4)) for pool in selected]
metrics = train_step(model, optimizer, ema, batch, step)
```

训练 RotorNet 时用 `ROTOR` 配置和 `pool.sample(seed=step)`。跨病例调度、验证和检查点保存由调用方管理。已发布模型使用 CycleNet 的第 400 和 1600 步、RotorNet 的第 5200 步 EMA 权重。
