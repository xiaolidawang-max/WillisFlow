"""单例速度误差。预测和 CFD 参考必须使用相同的网格编号与时相。"""

import numpy as np


def velocity_errors(predicted, reference, volume, *, peak_ms=None):
    """输入两组 [40, N, 3] 速度和 N 个单元体积，返回相对误差百分比。"""
    volume = np.asarray(volume, dtype=np.float64)
    if volume.ndim != 1 or not np.isfinite(volume).all() or not (volume > 0).all():
        raise ValueError("需要一维、有限且为正的单元体积")
    shape = (40, volume.size, 3)
    if predicted.shape != shape or reference.shape != shape:
        raise ValueError(f"预测和参考速度的形状都应为 {shape}")

    # 逐帧计算，避免为整段流场分配多个双精度副本。
    energy = np.empty((40, 3))
    for t in range(40):
        pred = np.asarray(predicted[t], dtype=np.float64)
        ref = np.asarray(reference[t], dtype=np.float64)
        speed = np.linalg.norm(ref, axis=1)
        energy[t] = (
            volume @ (speed**2),
            volume @ np.sum((pred - ref) ** 2, axis=1),
            volume @ ((np.linalg.norm(pred, axis=1) - speed) ** 2),
        )

    if not np.isfinite(energy).all():
        raise ValueError("速度或误差能量包含非有限值")

    def relative(values):
        truth, vector, speed = values.sum(axis=0)
        if truth <= 0:
            raise ValueError("参考速度能量为零，无法计算相对误差")
        return 100 * np.sqrt(vector / truth), 100 * np.sqrt(speed / truth)

    vector, speed = relative(energy)
    result = {"vector_pct": float(vector), "speed_pct": float(speed)}
    if peak_ms is not None:
        if peak_ms not in range(20, 801, 20):
            raise ValueError("峰值时相应为 20 至 800 ms，间隔 20 ms")
        # 第一帧是 20 ms，峰值之后的三帧允许跨越周期末端。
        after = (int(peak_ms) // 20 + np.arange(3)) % 40
        result["post_peak_vector_pct"] = float(relative(energy[after])[0])
    return result
