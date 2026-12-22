# Willis 血管速度预测

**PhysCal 1D → CycleNet GNN → RotorNet 3D CNN**，输入求解前几何和一维波形，输出一个心动周期的解剖区三维速度。预测时不读 CFD 速度场、压力场或上一个周期的流场。

## 在这台机器上运行

在 PowerShell 中先检查环境，再运行一个病例。需要支持 BF16 的 NVIDIA GPU。程序会等待工作站的 CFD 队列释放 GPU。

```powershell
$py = 'D:/software/anaconda/envs/lab-gatr/python.exe'
& $py -I -B -X utf8 'Z:/willis/code/run.py' --check
& $py -I -B -X utf8 -u 'Z:/willis/code/run.py' 'Z:/willis/cfd_runs/Public62_20261214/IS0017'
```

- 病例目录应有预检记录指定的 `*.msh.h5`、`<病例号>.vtp`、`qc/input.json`、`qc/preflight.json` 和 `qc/offline.json`。1D 阶段读取已有的 PhysCal 波形，做相位对齐、刚壁流量守恒修正和压力处理。请预先生成这些输入。
- 中心线优先读 `qc/centerline.npz`，其次读离线记录中的路径。可用 `--centerline` 指定相同版本的 NPZ。程序核对输入文件和权重的 SHA-256。
- 制网与求解中心线不同的 8 例需保留两份 NPZ。程序按 `input.json` 和预检记录校验原制网版 `qc/centerline_at_export.npz`，核对 `qc/identity.json` 的修复记录，再按预检和 PhysCal 波形校验求解版 `qc/centerline.npz`。计算只使用求解版，`--centerline` 也必须与求解版同哈希。两版 SHA-256 分别记入 `run.json` 的 `inputs.mesh_centerline_at_export` 和 `inputs.centerline_sha256`。单版本病例无需额外文件。
- 本机自动调用 `D:/software/anaconda/envs/L/python.exe` 解析网格。换机时可用 `--mesh-python` 指定装有 PyVista、h5py、NumPy、SciPy 的解释器。合并环境时可指定主解释器。
- 默认输出到 `Z:/willis/cfd_runs/WillisFlow/<日期_时间>/<病例号>/`。可用 `--output` 指定新的病例输出目录，已有目录不会被覆盖。

## 读取结果

`run.json` 记录输入版本、权重、单元数和耗时。`velocity.npz` 中的 `velocity_m_s` 形状为 `[40, N, 3]`，最后一维按世界坐标 x、y、z 排列，单位 m/s。`phase_ms` 为 20、40、…、800 ms。`native_index_zero_based` 将 N 个解剖区单元映射回原网格，另附单元中心 `cell_xyz_m` 和体积 `cell_vol_m3`。

## 代码与权重

`WillisFlow/predict.py` 串联 `physics/`、`features/`、`model/` 和 `windows/`。`weights/` 只含本框架所需的三份权重和 `recipe.json`。同一个 CycleNet 在第 400 和 1600 步的 EMA 快照共同构成 CNN 的输入，提供均值和差值。第 5200 步的 RotorNet 在血管局部窗口中共享权重，连续修正两次。

## 训练接口

`recipe.json` 保留原患者划分、训练超参数及部署版本。将训练病例的 `read_case` 和 `load_mesh` 结果传入 `predict.Patient`，调用 `build_geometry()`。仅训练时提供与网格对应的原始速度真值，数组形状为 `[40, 全部单元数, 3]`，单位 m/s，时间顺序同上。

1. 用 `batches.CyclePool(d, velocity)` 准备每名训练者的采样池。用各池的 `q` 调用 `training.normalization(CYCLE, rows)`，再用 `training.setup(CYCLE, stats, "cuda")` 创建模型、优化器和 EMA。每步轮换 4 名患者，调用各池的 `sample(seed, bank)`，其中 bank 为 0 到 3。用 `predict.move` 迁移各字典至 GPU，传给 `training.train_step(model, opt, ema, patients, step)`，步数从 1 开始。
2. 原版 CNN 训练使用训练组内部留出的 GNN 预测。按 `rotor_training_holdouts` 排除当前组的人，用其余训练者拟合 GNN 和归一化统计，再将两个冻结快照与实际训练名单传给 `batches.RotorPool(d, velocity, nets, fitted_on)`。用各池的 `g` 做归一化，改用 `ROTOR` 和 `sample(seed)` 训练。部署时统一用全部 46 人拟合的两个 GNN 快照。
3. 验证、公开测试和外部测试分别为 6、6、9 人，均不参与训练。单步接口由调用方管理跨患者调度、验证和检查点保存。请单独保存新权重，避免覆盖发布版。

迁移核验用 IS0017 对照原版冻结预测，40 帧、636,018 个单元的所有速度分量逐项一致。该核验只衡量迁移差异。
