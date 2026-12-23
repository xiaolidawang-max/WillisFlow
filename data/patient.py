"""从单例网格和一维波形构建训练、预测共用的图与三维窗口。"""

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import features, windows
from .physics import geometry, physcal
from .physics.config import anchor_seed


class Patient:
    def __init__(self, case, mesh):
        self.name, self.geometry_id = case.name, case.geometry_id
        self.mesh = mesh
        self.xyz = mesh["cell_xyz_m"]
        self.wall = mesh["cell_dw_m"]
        if len(self.xyz) != case.cells:
            raise ValueError("网格与预检记录的单元数量不一致")
        self.ids = np.flatnonzero(mesh["anat_cell"])
        self.seed = anchor_seed(case.geometry_id)
        self.h, wave = physcal.solve(case.line, case.front, case.areas)
        self.imbalance = wave["max_port_imbalance_rel"]
        self.B, self.state = features.temporal_data(wave)
        self.arc = torch.as_tensor(self.h["arc_len_b"], dtype=torch.float32)
        self.tree = cKDTree(self.xyz)
        self.lumen = features.lumen_values(mesh)

    def build_geometry(self):
        self.grad = geometry.compute_wall_dist_gradient(
            self.xyz, self.wall, self.xyz, self.wall, k=12, ref_tree=self.tree
        )
        self.anchors = geometry.build_anchor_graph(
            self.h, self.xyz, self.wall, self.mesh["anat_cell"], seed=self.seed, ref_tree=self.tree
        )
        ai = self.anchors["anc_ids"]
        self.graph = features.fmt_cpu(
            features.anchor(
                geometry.dict_to_device(self.anchors, "cpu"),
                self.state,
                self.arc,
                self.B,
                self.h,
                torch.from_numpy(self.lumen[ai].astype("f4")),
            )
        )
        self.layout = windows.tl.prepare(self.h, self.mesh, self.state)
        table = windows.make_tables(self.h, self.mesh, self.state)
        near = self.tree.query(self.layout["loc"], workers=1)[1]
        points = windows.points(
            self.h, self.mesh, near, self.grad, self.lumen, self.state, self.arc, self.B, table
        )
        self.local_graph = features.fmt_cpu(
            dict(s=points["s"], v=points["v"]) | windows.inter_edges(self.layout, self.h)
        )
        self.grid = windows.make_grid(
            self.mesh, self.grad, self.tree, self.layout, self.h, self.B, self.state, table
        )
        self.mat = torch.from_numpy(self.layout["mat"]).float()

    def local_sites(self):
        # Use the actual position of every occupied slot. Only the auxiliary
        # wall gradient and lumen moments come from the nearest mesh cell.
        idx = self.grid["idx"].numpy().astype("i8")
        win, slot = np.divmod(idx, windows.tl.A)
        pos = np.empty((len(idx), 3), dtype="f8")
        layout = self.layout
        ptr = self.grid["ptr"].numpy()
        for i in range(0, len(self.mat), 12):
            j = min(i + 12, len(self.mat))
            block = (
                layout["loc"][i:j, None]
                + layout["r"][i:j, None, None] * (windows.tl.grid[None] @ layout["mat"][i:j])
            ).reshape(-1, 3)
            sl = slice(ptr[i], ptr[j])
            pos[sl] = block[idx[sl] - i * windows.tl.A]
        near = self.tree.query(pos, workers=geometry.KD_WORKERS)[1]
        dw = self.grid["x"][:, 1].numpy().astype("f8") * layout["r"][win]
        return pos, dw, near

    def inputs(self, pos, dw, nearest, anchors=None):
        geom = geometry.precompute_point_geom(self.h, pos, dw, g_wall_world=self.grad[nearest])
        mapping = geometry.build_query_map(
            self.anchors if anchors is None else anchors, self.h, pos, geom, k_q=12
        )
        raw = geometry.dict_to_device(mapping, "cpu")
        z = torch.from_numpy(self.lumen[nearest].astype("f4"))
        q = features.nodes(raw, self.state, self.arc, self.B, self.h, z)
        return features.fmt_cpu(q), features.fmt_cpu(features.edge(raw, raw["frame"]))
