# 数据

[case.py](case.py) 读取病例和网格，[patient.py](patient.py) 将其转换成两个网络共用的输入。

```text
病例目录/
├── <病例号>.vtp
├── <预检记录中的网格名>.msh.h5
└── qc/
    ├── input.json
    ├── preflight.json
    ├── offline.json
    └── centerline.npz
```

[physics](physics/) 处理网格与离线 PhysCal 波形，[features](features/) 构建图特征和时间基，[windows](windows/) 准备局部三维窗口。预测只用求解前输入，训练和评分才需要 CFD 参考速度。

中心线优先使用 `qc/centerline.npz`，也可以用 `--centerline` 指定同一版本。若制网与求解中心线不同，还需在 `qc/` 保留 `centerline_at_export.npz` 和 `identity.json`。程序会校验两份中心线的 SHA-256，并用求解版计算。
