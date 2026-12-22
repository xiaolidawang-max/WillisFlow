"""单个 O(3) 锚点 GNN。状态字典只包含预训练模型的 gnn_3d 参数。"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from .config import IN_DIM, MU, N_INIT_VEC, RHO


def vnorm(x: Tensor) -> Tensor:
    """Strictly O(3)-invariant smoothed Euclidean norm along last dimension."""
    return torch.sqrt(torch.sum(x * x, dim=-1) + 1.0e-12)


def build_dynamic_features(
    pgeom: dict[str, Any],
    Q_f: Tensor,
    dQdt_f: Tensor,
    P_f: Tensor,
    dP_b_f: Tensor,
    arc_len_b: Tensor,
    return_v_norms: bool = False,
) -> tuple[Tensor, ...]:
    """用静压、流量和几何生成 46 个标量、12 个向量和速度、压力先验。"""
    alpha_m = pgeom["alpha_m"]
    b_m = pgeom["b_m"]
    u_m = pgeom["u_m"]
    v_m = pgeom["v_m"]
    xi_res_m = pgeom["xi_res_m"]
    A_m = pgeom["A_m"]
    R_m = pgeom["R_m"]
    phi2_m = pgeom["phi2_m"]
    prox_m = pgeom["prox_m"]
    k_norm_m = pgeom["k_norm_m"]
    odd_sf_m = pgeom["odd_static_m"]
    t_m_world = pgeom["t_m_world"]
    t_m_loc = pgeom["t_m_loc"]
    k_diff_m_loc = pgeom["k_diff_m_loc"]
    F_P_u_m = pgeom["F_P_u_m"]
    F_P_v_m = pgeom["F_P_v_m"]
    w_from_u_m = pgeom["w_from_u_m"]
    w_from_v_m = pgeom["w_from_v_m"]
    dean_u_m_loc = pgeom["dean_u_m_loc"]
    dean_v_m_loc = pgeom["dean_v_m_loc"]

    frame = pgeom["frame"]
    sf_raw = pgeom["static_feats"]
    r_perp_loc = pgeom["r_perp_loc"]
    k0_loc = pgeom["k0_loc"]
    k_sym_loc = pgeom["k_sym_loc"]
    g_wall_loc = pgeom["g_wall_loc"]
    g_wall_norm = pgeom["g_wall_norm"]
    omega_rad_s = float(pgeom.get("omega_rad_s", 2.0 * math.pi / 0.80))

    # 1D hydraulic area A_m = pi * R_cl^2
    A_eff_m = torch.clamp(A_m, min=1.0e-12)

    Q_m = Q_f[b_m]
    U_m = Q_m / A_eff_m
    s_flow_m = torch.tanh(U_m / 0.02)
    w_fwd_m = 0.5 * (1.0 + s_flow_m)
    w_rev_m = 1.0 - w_fwd_m

    # 1. Upstream incoming axial impingement momentum at every graph node
    end_nodes_b = pgeom["end_nodes_b"]
    t_out_u_b = pgeom["t_out_u_b"]
    t_out_v_b = pgeom["t_out_v_b"]
    n_gn = int(pgeom["n_graph_nodes"])
    q0_s = 1.0e-8
    q_to_v = torch.nn.functional.softplus(Q_f / q0_s) * q0_s
    q_to_u = torch.nn.functional.softplus(-Q_f / q0_s) * q0_s
    v_in_sum = Q_f.new_zeros((n_gn, 3))
    q_in_sum = Q_f.new_zeros((n_gn,))
    v_in_sum.index_add_(0, end_nodes_b[:, 1], q_to_v.unsqueeze(-1) * (-t_out_v_b))
    q_in_sum.index_add_(0, end_nodes_b[:, 1], q_to_v)
    v_in_sum.index_add_(0, end_nodes_b[:, 0], q_to_u.unsqueeze(-1) * (-t_out_u_b))
    q_in_sum.index_add_(0, end_nodes_b[:, 0], q_to_u)
    v_in_node = (
        torch.tanh(q_in_sum / 5.0e-8).unsqueeze(-1)
        * v_in_sum
        / (vnorm(v_in_sum).unsqueeze(-1) + 1.0e-12)
    )

    m_u_raw = torch.einsum("nmab,nmb->nma", F_P_u_m, v_in_node[u_m]) * w_from_u_m.unsqueeze(-1)
    m_v_raw = torch.einsum("nmab,nmb->nma", F_P_v_m, v_in_node[v_m]) * w_from_v_m.unsqueeze(-1)
    m_u_perp = m_u_raw - torch.sum(m_u_raw * t_m_loc, dim=-1, keepdim=True) * t_m_loc
    m_v_perp = m_v_raw - torch.sum(m_v_raw * t_m_loc, dim=-1, keepdim=True) * t_m_loc
    m_imp_m = w_fwd_m.unsqueeze(-1) * m_u_perp + w_rev_m.unsqueeze(-1) * m_v_perp
    m_imp_loc = torch.sum(alpha_m.unsqueeze(-1) * m_imp_m, dim=1)

    # 2. Local intra-branch 4.5R curvature transport
    c_dean_m = w_fwd_m.unsqueeze(-1) * dean_u_m_loc + w_rev_m.unsqueeze(-1) * dean_v_m_loc
    c_dean_loc = torch.sum(alpha_m.unsqueeze(-1) * c_dean_m, dim=1)

    t_flow_loc = torch.sum((alpha_m * s_flow_m).unsqueeze(-1) * t_m_loc, dim=1)
    k_anti_loc = torch.sum((alpha_m * s_flow_m).unsqueeze(-1) * k_diff_m_loc, dim=1)

    # 3. Dimensionless Buckingham-Pi numbers (Re, local Dean, Womersley) + Hagen-Poiseuille prior
    Re_m = RHO * torch.abs(U_m) * (2.0 * R_m) / MU
    k_eff_m = torch.clamp(k_norm_m, min=0.0)
    Dn_eff_m = Re_m * torch.sqrt(k_eff_m)
    wo_fac = math.sqrt(omega_rad_s * RHO / MU)
    Wo_m = R_m * wo_fac

    u_prior_m = U_m * phi2_m
    u_prior_world = torch.sum((alpha_m * u_prior_m).unsqueeze(-1) * t_m_world, dim=1)
    u_prior_loc_raw = torch.sum((alpha_m * u_prior_m).unsqueeze(-1) * t_m_loc, dim=1)

    u_scale = torch.sqrt(
        torch.sum(alpha_m * (U_m**2), dim=1) + 0.5 * torch.sum((prox_m * U_m) ** 2, dim=1) + 1.0e-4
    )
    q_dyn = 0.5 * RHO * (u_scale**2) + 25.0

    u0_vec_loc = u_prior_loc_raw / u_scale.unsqueeze(-1)
    u_prox_loc = torch.sum((prox_m * U_m / u_scale.unsqueeze(-1)).unsqueeze(-1) * t_m_loc, dim=1)
    prox_denom = torch.sum(prox_m, dim=1, keepdim=True).clamp_min(1.0)
    u_nbr_sum = u_prox_loc - torch.sum(
        (alpha_m * U_m / u_scale.unsqueeze(-1)).unsqueeze(-1) * t_m_loc, dim=1
    )
    u_nbr_vec_loc = u_nbr_sum / prox_denom

    # 4. Full-O(3) True Polar Secondary-Flow Vector Basis (`(-1) * (-1) = +1` under det = -1)
    ax_r = torch.cross(t_flow_loc, r_perp_loc, dim=-1)
    ax_k0 = torch.cross(t_flow_loc, k0_loc, dim=-1)
    ax_imp = torch.cross(t_flow_loc, m_imp_loc, dim=-1)

    chi_k0 = torch.tanh(torch.sum(ax_k0 * r_perp_loc, dim=-1, keepdim=True) / 0.35)
    chi_imp = torch.tanh(torch.sum(ax_imp * r_perp_loc, dim=-1, keepdim=True) / 0.35)

    dipole_r_k0_loc = chi_k0 * ax_r
    dipole_b_k0_loc = chi_k0 * ax_k0
    dipole_imp_loc = chi_imp * ax_imp

    v_init_loc = torch.stack(
        [
            u0_vec_loc,  # 0
            u_nbr_vec_loc,  # 1
            r_perp_loc,  # 2
            k0_loc,  # 3
            k_sym_loc,  # 4
            k_anti_loc,  # 5
            dipole_r_k0_loc,  # 6
            dipole_b_k0_loc,  # 7
            g_wall_loc,  # 8
            m_imp_loc,  # 9
            c_dean_loc,  # 10
            dipole_imp_loc,  # 11
        ],
        dim=1,
    )
    # Compute all 12 vector norms ONCE and reuse slots 9 (`m_imp`) and 10 (`c_dean`) directly
    v_init_norms = vnorm(v_init_loc)
    m_imp_norm = v_init_norms[:, 9]
    c_dean_norm = v_init_norms[:, 10]

    abs_u_bar = torch.sum(alpha_m * torch.abs(U_m), dim=1) / u_scale
    u_nbr_norm = vnorm(u_nbr_sum)
    u_disp_norm = torch.sqrt(
        torch.sum(
            alpha_m * ((torch.abs(U_m) / u_scale.unsqueeze(-1) - abs_u_bar.unsqueeze(-1)) ** 2),
            dim=1,
        )
        + 1.0e-8
    )
    u_nbr_dot_u0 = torch.sum(u_nbr_sum * u0_vec_loc, dim=-1)
    u_nbr_dot_r = torch.sum(u_nbr_sum * r_perp_loc, dim=-1)

    g_wall_dot_tflow = torch.sum(g_wall_loc * t_flow_loc, dim=-1)
    g_wall_dot_r = torch.sum(g_wall_loc * r_perp_loc, dim=-1)
    m_imp_dot_r = torch.sum(m_imp_loc * r_perp_loc, dim=-1)
    m_imp_dot_g = torch.sum(m_imp_loc * g_wall_loc, dim=-1)
    c_dean_dot_r = torch.sum(c_dean_loc * r_perp_loc, dim=-1)
    c_dean_dot_g = torch.sum(c_dean_loc * g_wall_loc, dim=-1)

    log_Re = torch.sum(alpha_m * (torch.log1p(Re_m) / 7.0), dim=1)
    log_Dn_eff = torch.sum(alpha_m * (torch.log1p(Dn_eff_m) / 7.0), dim=1)
    log_Wo = torch.sum(alpha_m * (torch.log1p(Wo_m) / 2.5), dim=1)
    log_Dn_over_Wo = torch.sum(alpha_m * (torch.log1p(Dn_eff_m / (1.0 + Wo_m**2)) / 5.0), dim=1)

    dUdt_m = dQdt_f[b_m] / A_eff_m
    accel_m = torch.clamp(
        (s_flow_m * dUdt_m) * R_m / torch.clamp((u_scale**2).unsqueeze(-1), min=0.01), -5.0, 5.0
    )
    accel_flow = torch.sum(alpha_m * accel_m, dim=1)

    dp_ds_m = dP_b_f[b_m] / torch.clamp(arc_len_b[b_m], min=1.0e-4)
    dp_m = torch.clamp(
        (s_flow_m * dp_ds_m) * R_m / (RHO * (u_scale**2).unsqueeze(-1) + 10.0), -5.0, 5.0
    )
    dp_flow = torch.sum(alpha_m * dp_m, dim=1)

    q_bar = torch.sum(alpha_m * torch.abs(Q_m), dim=1)
    q_prox_sum = torch.sum(prox_m * torch.abs(Q_m), dim=1)
    q_ratio_sum = torch.clamp((q_prox_sum - q_bar) / (q_bar + 1.0e-7), 0.0, 6.0)
    q_ratio_disp = torch.sqrt(
        torch.sum(alpha_m * ((torch.abs(Q_m) / (q_bar.unsqueeze(-1) + 1.0e-7) - 1.0) ** 2), dim=1)
        + 1.0e-8
    )
    flow_active = torch.sum(alpha_m * torch.tanh(torch.abs(U_m) / 0.05), dim=1)

    # Replace raw log(R) at column 6 with dimensionless Womersley `log_Wo` -> 20 static dims
    sf_clean = torch.cat([sf_raw[:, :6], log_Wo.unsqueeze(-1), sf_raw[:, 7:]], dim=1)
    odd_clean = torch.sum((alpha_m * s_flow_m).unsqueeze(-1) * odd_sf_m, dim=1)

    # PhysCal 提供静压，沿支路按累积阻力插值，无需再扣除动压。
    p_br_m = (1.0 - xi_res_m) * P_f[u_m] + xi_res_m * P_f[v_m]
    p_prior = torch.sum(alpha_m * p_br_m, dim=1)

    dp_branch_loc = torch.sum(alpha_m * torch.abs(dP_b_f[b_m]), dim=1)
    p_env = 850.0 * torch.tanh((q_dyn + 35.0) / 850.0) + 350.0 * torch.tanh(
        (0.30 * dp_branch_loc) / 350.0
    )

    feats = torch.cat(
        [
            sf_clean,  # 20 (0..19)
            odd_clean,  # 4  (20..23)
            abs_u_bar.unsqueeze(-1),  # 1  (24)
            u_nbr_norm.unsqueeze(-1),  # 1  (25)
            u_disp_norm.unsqueeze(-1),  # 1  (26)
            u_nbr_dot_u0.unsqueeze(-1),  # 1  (27)
            u_nbr_dot_r.unsqueeze(-1),  # 1  (28)
            log_Re.unsqueeze(-1),  # 1  (29)
            log_Dn_eff.unsqueeze(-1),  # 1  (30)
            log_Dn_over_Wo.unsqueeze(-1),  # 1  (31)
            accel_flow.unsqueeze(-1),  # 1  (32)
            dp_flow.unsqueeze(-1),  # 1  (33)
            q_ratio_sum.unsqueeze(-1),  # 1  (34)
            q_ratio_disp.unsqueeze(-1),  # 1  (35)
            flow_active.unsqueeze(-1),  # 1  (36)
            g_wall_norm.unsqueeze(-1),  # 1  (37)
            g_wall_dot_tflow.unsqueeze(-1),  # 1  (38)
            g_wall_dot_r.unsqueeze(-1),  # 1  (39)
            m_imp_norm.unsqueeze(-1),  # 1  (40)
            m_imp_dot_r.unsqueeze(-1),  # 1  (41)
            m_imp_dot_g.unsqueeze(-1),  # 1  (42)
            c_dean_norm.unsqueeze(-1),  # 1  (43)
            c_dean_dot_r.unsqueeze(-1),  # 1  (44)
            c_dean_dot_g.unsqueeze(-1),  # 1  (45) -> total = 46
        ],
        dim=1,
    )

    out: list[Tensor] = [feats, v_init_loc, frame, u_prior_world, p_prior, u_scale, p_env]
    if return_v_norms:
        out.append(v_init_norms)
    return tuple(out)
