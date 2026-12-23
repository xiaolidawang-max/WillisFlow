"""Pre-solve junction inputs for a whole-cycle velocity predictor.

The first 12 scalars and four vectors describe fluid arriving from upstream.
The second group describes the receiving branches downstream. Each frame uses
the sign of its own branch flow. All vectors are polar, in the query's local
frame. No statistic is fitted across subjects.
"""

from __future__ import annotations

import torch


NS = 24
NV = 8
SCALARS = (
    "support",
    "flow_share",
    "area_fraction",
    "momentum_fraction",
    "jet_speed",
    "flow_alignment",
    "momentum_alignment",
    "axial_second_moment",
    "radial_deflection",
    "radial_second_moment",
    "pulse_flow_share",
    "pulse_speed",
)
VECTORS = ("cross_momentum", "cross_sibling_flow", "radial_tensor_response", "pulse_cross_momentum")
assert (NS, NV) == (2 * len(SCALARS), 2 * len(VECTORS))

# Q in mL/s, area in mm², so Q/A is in m/s. The momentum flux is divided
# by the common density. The floors have units and do not add phantom flows.
_FLOW_FLOOR = 0.02
_MOM_FLOOR = 0.002
_U_REF = 0.4
_CHUNK = 32768


def _end_area(hyd, device):
    """Centreline-based area proxy a short distance inside each branch.

    The centre of a bifurcation may have the same large inscribed radius
    for every daughter. Use the nearest sample to 1.5 mean radii inwards,
    capped at 40% of branch length. s_frac_pt follows the u -> v direction
    even for a polyline exported in the reverse order.
    """

    def real(k):
        return torch.as_tensor(hyd[k], device=device, dtype=torch.float32)

    b = torch.as_tensor(hyd["pt_branch"], device=device, dtype=torch.long)
    r = real("radius_m").clamp_min(1.5e-4)
    s = real("s_frac_pt")
    length = real("arc_len_b").clamp_min(1e-4)
    count = length.new_zeros(length.shape).index_add_(0, b, torch.ones_like(r))
    mean = length.new_zeros(length.shape).index_add_(0, b, r) / count.clamp_min(1.0)
    offset = (1.5 * mean / length).clamp_max(0.4)
    # Average ties to preserve invariance to centreline storage order.
    err = (torch.stack((s, 1.0 - s), dim=-1) - offset[b, None]).abs()
    shape = (len(length), 2)
    best = length.new_full(shape, float("inf"))
    best.scatter_reduce_(0, b[:, None].expand_as(err), err, reduce="amin", include_self=True)
    take = (err <= best[b] + 1.0e-6).float()
    norm = length.new_zeros(shape).index_add_(0, b, take)
    rend = length.new_zeros(shape).index_add_(0, b, r[:, None] * take) / norm.clamp_min(1.0)
    return torch.pi * (rend.flatten() * 1000.0).clamp_min(0.15).square()


def _tables(state, hyd, device):
    """Reduce 40 phases on the small network before evaluating spatial queries."""

    def real(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    ends = torch.as_tensor(hyd["end_nodes"], device=device, dtype=torch.long)
    flow = real(state["Q"]) * 1.0e6
    if flow.shape != (40, len(ends)) or ends.shape != (len(ends), 2):
        raise ValueError("expected 40 branch-flow frames and one pair of endpoints per branch")
    # Rows 2*b and 2*b+1 always refer to the u and v endpoint, respectively.
    node = ends.flatten()
    branch = torch.arange(len(ends), device=device).repeat_interleave(2)
    tang = torch.stack((real(hyd["t_out_u"]), real(hyd["t_out_v"])), 1).reshape(-1, 3)
    tang = tang / torch.linalg.vector_norm(tang, dim=1, keepdim=True).clamp_min(1.0e-6)
    area = _end_area(hyd, device)
    q = torch.stack((flow, -flow), dim=-1).flatten(1)
    other = ((node[:, None] == node[None, :]) & (branch[:, None] != branch[None, :])).float()
    is_junction = (real(hyd["node_deg"])[node] >= 3).float()

    # Same signed total inlet flow as PhysCal. Centre prior to scaling and
    # suppress pulse channels when the prescribed cycle is nearly steady.
    ports = [int(hyd["role_to_node"][r]) for r in ("LICA", "RICA", "BA")]
    at_inlet = (node[:, None] == node.new_tensor(ports)[None, :]).any(1).float()
    inlet = (q * at_inlet).sum(1)
    delta = inlet - inlet[:1]
    delta = delta - delta.mean()
    pulse = (
        delta
        / (delta.square().mean() + (0.02 * inlet.abs().mean()).square() + _FLOW_FLOOR**2).sqrt()
    )
    pulse = pulse[:, None]

    def direction(sign):
        # sign=+1: the queried branch leaves the junction, so contributors
        # enter it. sign=-1 reverses both directions at a downstream split.
        own = (sign * q).clamp_min(0.0)
        opp = (-sign * q).clamp_min(0.0)
        rate = opp[:, None, :] * other
        mom = rate.square() / area
        total = rate.sum(-1)
        impulse = mom.sum(-1)
        gate = is_junction * own / (own.square() + _FLOW_FLOOR**2).sqrt()
        gate = gate * total / (total.square() + _FLOW_FLOOR**2).sqrt()
        frac = (own / (total + _FLOW_FLOOR)).clamp_max(1.0)
        own_m = own.square() / area
        mfrac = own_m / (own_m + impulse + _MOM_FLOOR)
        # Mean incident area is flux-weighted, so a practically stagnant
        # collateral cannot distort the area ratio at the active split.
        amean = (rate * area).sum(-1) / (total + _FLOW_FLOOR)
        afrac = area / (area + amean)
        speed = impulse / (impulse + _U_REF * total + _MOM_FLOOR)

        axis = sign * tang
        incident = -axis
        direction_q = (rate @ incident) / (total + _FLOW_FLOOR)[..., None]
        direction_m = (mom @ incident) / (impulse + _MOM_FLOOR)[..., None]
        sibling_q = own[:, None, :] * other
        sibling = (sibling_q @ axis) / (sibling_q.sum(-1) + own + _FLOW_FLOOR)[..., None]
        tensor = (incident[:, :, None] * incident[:, None, :]).flatten(1)
        tensor = ((mom @ tensor) / (impulse + _MOM_FLOOR)[..., None]).unflatten(-1, (3, 3))
        dot_q = (direction_q * axis).sum(-1)
        dot_m = (direction_m * axis).sum(-1)
        axial2 = ((tensor @ axis[:, :, None]).squeeze(-1) * axis).sum(-1)
        # Remove axial components before parallel transport. The symmetric
        # tensor is transported by conjugation, not as three polar vectors.
        eye = torch.eye(3, device=device, dtype=torch.float32)
        proj = eye - tang[:, :, None] * tang[:, None, :]
        cross = proj @ (gate[..., None, None] * tensor).mean(0) @ proj
        raw = torch.stack(
            (direction_m, sibling, 2.0 * (pulse * speed)[..., None] * direction_m), dim=2
        )
        vec = (gate[..., None, None] * raw).mean(0) @ proj
        scalar = torch.stack(
            (
                gate,
                gate * frac,
                gate * afrac,
                gate * mfrac,
                gate * speed,
                gate * dot_q,
                gate * dot_m,
                gate * axial2,
                gate * pulse * frac,
                2.0 * gate * pulse * speed,
            ),
            dim=2,
        ).mean(0)
        return scalar, vec, cross

    return direction(1.0), direction(-1.0)


def _interpolate(q, sl, table):
    """Transport end moments, then mix up to four centreline assignments."""
    scalar, vec, cross = table
    alpha = q["alpha_m"][sl].float()
    b = q["b_m"][sl].long()
    radial = q["r_perp_loc"][sl].float()
    radial = radial / torch.linalg.vector_norm(radial, dim=-1, keepdim=True).clamp_min(1.0)
    scalars = alpha.new_zeros((len(alpha), 10))
    vectors = alpha.new_zeros((len(alpha), 3, 3))
    response = alpha.new_zeros((len(alpha), 3))
    for side, key in enumerate(("u", "v")):
        idx = 2 * b + side
        weight = alpha * q["w_from_" + key + "_m"][sl].float()
        # F_P = query frame times the world-space transport from this end.
        fp = q["F_P_" + key + "_m"][sl].float()
        scalars = scalars + (weight[..., None] * scalar[idx]).sum(1)
        rotated = vec[idx] @ fp.transpose(-1, -2)
        vectors = vectors + (weight[..., None, None] * rotated).sum(1)
        r_end = (radial[:, None, None, :] @ fp).transpose(-1, -2)
        v = (fp @ (cross[idx] @ r_end)).squeeze(-1)
        response = response + (weight[..., None] * v).sum(1)
    deflection = (vectors[:, 0] * radial).sum(-1, keepdim=True)
    radial2 = (response * radial).sum(-1, keepdim=True)
    return (
        torch.cat((scalars[:, :8], deflection, radial2, scalars[:, 8:]), dim=1),
        torch.cat((vectors[:, :2], response[:, None], vectors[:, 2:]), dim=1),
    )


def features(q, state, hyd):
    """Return float32 tensors [n, 24] and [n, 8, 3] on the alpha_m device.

    q can be either the anchor geometry or a query geometry dictionary.
    Q is the signed, pre-solve PhysCal series in m³/s. No target is consumed.
    """
    device = q["alpha_m"].device
    n = len(q["alpha_m"])
    with torch.autocast(device_type=device.type, enabled=False):
        if n == 0:
            return (
                torch.empty(0, NS, device=device, dtype=torch.float32),
                torch.empty(0, NV, 3, device=device, dtype=torch.float32),
            )
        tables = _tables(state, hyd, device)
        ss, vv = [], []
        for i in range(0, n, _CHUNK):
            sl = slice(i, min(n, i + _CHUNK))
            up, down = (_interpolate(q, sl, t) for t in tables)
            ss.append(torch.cat((up[0], down[0]), dim=1))
            vv.append(torch.cat((up[1], down[1]), dim=1))
        return torch.cat(ss, dim=0), torch.cat(vv, dim=0)
