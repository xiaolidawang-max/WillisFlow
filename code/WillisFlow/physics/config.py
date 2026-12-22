"""固定的输入约定及图网络特征维度。"""

from hashlib import sha256

RHO = 1050.0
MU = 0.0035
ROLES = ("LICA", "RICA", "BA", "LACA", "LMCA", "RACA", "RMCA", "LPCA", "RPCA")
N_SMOOTH_BRANCHES = 4
IN_DIM = 46
N_INIT_VEC = 12
FRAMES = 40
DT_MS = 20


def anchor_seed(geometry_id: str) -> int:
    """沿用原 G 方案的第一次锚点采样，固定几何编号对应的随机种子。"""
    cid = geometry_id + "_v3"
    offset = int(sha256(cid.encode("utf-8")).hexdigest()[:8], 16) % 50000
    return 20261400 + offset + 999983
