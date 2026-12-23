# 模型

从 [predict.py](predict.py) 的 `predict()` 开始。PhysCal 提供一维波形，[CycleNet](cycle.py) 用两份快照估计速度先验，[RotorNet](rotor.py) 在重叠的三维窗口中做两轮修正。最后将速度映射到原始网格的解剖区单元。

## 权重

将 `cycle_400.pt`、`cycle_1600.pt`、`rotor.pt` 放入 `model/weights/`，或用 `--weights` 指定文件夹。训练和 `--check` 还需要同目录下的 `recipe.json`。权重在加载前会校验 SHA-256。

原工作站上若没有本地权重目录，程序会复用 `Z:/willis/code/WillisFlow/weights`。独立网格环境可用 `--mesh-python` 指定装有 PyVista、h5py、NumPy 和 SciPy 的解释器。

## 输出

- `velocity.npz` 中的 `velocity_m_s` 形状为 `[40, N, 3]`，按世界坐标 x、y、z 排列，单位为 m/s。`phase_ms` 从 20 到 800 ms，步长 20 ms。
- `native_index_zero_based` 对应原始网格的零基单元编号。`cell_xyz_m` 和 `cell_vol_m3` 记录单元中心和体积。
- `run.json` 保存输入与权重版本、单元数和耗时。默认输出到 `outputs/` 下的新目录，已有目录不会被覆盖。
