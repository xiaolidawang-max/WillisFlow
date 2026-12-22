"""将求解前的 PhysCal 一维波形转换为单主干使用的刚壁流量和静压。"""

import numpy as np
import torch

from .config import DT_MS, FRAMES, ROLES
from .geometry import build_hydraulics, prepare_1d_graph


DT_S = DT_MS / 1000.0


def _waveform(waves, name, width):
    values = np.asarray(waves[name], dtype=np.float64)
    if values.shape != (FRAMES, width) or not np.isfinite(values).all():
        raise ValueError(f"{name} 应为 {FRAMES} × {width} 的有限数值数组")
    return values


def _endpoints(values):
    """相邻两个时间窗的均值插值到帧末，末帧与首帧周期相连。"""
    return 0.5 * (values + np.roll(values, -1, axis=0))


def _check_graph(hyd, cow):
    ports = [int(hyd["role_to_node"][role]) for role in ROLES]
    if list(cow["cow_port_node"]) != ports:
        raise ValueError("PhysCal 端口节点与中心线不一致")
    ends = np.column_stack((cow["cow_u"], cow["cow_v"]))
    if not np.array_equal(ends, hyd["end_nodes"]):
        raise ValueError("PhysCal 支路编号或方向与中心线不一致")
    return ports


def _conserve(flow, incidence, internal, resistance):
    """对内部节点施加 Kirchhoff 约束，按支路黏性阻力最小化修正代价。"""
    if not internal:
        return flow
    a = incidence[:, internal].T
    inv_r = 1.0 / np.maximum(np.asarray(resistance, dtype=np.float64), 1e-12)
    weighted = a * inv_r[None, :]
    gram = weighted @ a.T
    reg = max(float(np.mean(np.diag(gram))) * 1e-15, 1e-30)
    rhs = (flow @ a.T).T
    multipliers = np.linalg.solve(gram + reg * np.eye(len(internal)), rhs).T
    return flow - multipliers @ weighted


def solve(line, front, areas):
    """读取中心线、offline.json 内容和端口面积（m²），返回水力几何与一周期状态。"""
    waves = front["waveforms_40frames"]
    if (
        waves["sampling"] != "nonoverlapping_window_mean"
        or waves["window_s"] != DT_S
        or front["cardiac_period_s"] != FRAMES * DT_S
    ):
        raise ValueError("PhysCal 输入应覆盖 0.8 s 周期，采用 40 个互不重叠的 20 ms 平均窗")
    if tuple(waves["port_roles"]) != tuple(ROLES):
        raise ValueError(f"PhysCal 端口顺序应为 {ROLES}")
    if not set(ROLES).issubset(areas):
        raise ValueError("缺少一维图所需的端口面积")

    hyd = build_hydraulics(line)
    ports = _check_graph(hyd, front["offline_1d_cow_graph"])
    incidence, outlets = prepare_1d_graph(hyd, port_areas=areas)
    internal = [i for i in range(hyd["n_nodes"]) if i not in ports]

    # 端口原始流量仅用于校验。局部修正使用刚壁投影后从支路重新计算的入口流量。
    _waveform(waves, "q_ports_m3_s", len(ROLES))
    raw = _waveform(waves, "q_branch_m3_s", hyd["n_branches"])
    flow = _conserve(_endpoints(raw), incidence, internal, hyd["R_b"])
    node_flow = flow @ incidence
    inlet = node_flow[:, ports[:3]]
    flux = np.concatenate((inlet, flow @ outlets.T), axis=1)
    scale = np.maximum(np.abs(inlet.sum(axis=1)), 1e-18)
    imbalance = float(np.max(np.abs(flux.sum(axis=1)) / scale))
    if not np.isfinite(imbalance) or imbalance >= 1e-7:
        raise ValueError(f"一维端口流量不守恒，相对不平衡量为 {imbalance:.4g}")

    # 出口用端口静压覆盖解耦电阻上游的节点压。GNN 不再扣除动压。
    pressure = _endpoints(_waveform(waves, "p_cow_nodes_pa", hyd["n_nodes"]))
    pressure[:, ports[3:]] = _endpoints(_waveform(waves, "p_ports_pa", len(ROLES)))[:, 3:]
    p = torch.from_numpy(pressure)
    q = torch.from_numpy(flow)
    ends = torch.as_tensor(hyd["end_nodes"], dtype=torch.long)
    dqdt = (torch.roll(q, -1, 0) - torch.roll(q, 1, 0)) / (2 * DT_S)
    dp = p[:, ends[:, 0]] - p[:, ends[:, 1]]
    state = {
        "P": p.float(),
        "Q": q.float(),
        "dQdt": dqdt.float(),
        "dP_b": dp.float(),
        "q_tgt9_64": torch.from_numpy(flux),
    }
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError("一维流量或静压计算产生非有限值")
    state.update(
        max_port_imbalance_rel=imbalance,
        max_internal_node_imbalance_m3_s=float(np.max(np.abs(node_flow[:, internal]), initial=0.0)),
    )
    return hyd, state
