"""Symmetric 2-D splitter, dimensionless Stokes flow, Taylor-Hood P2/P1.
Usage: python evaluation/bifurcation.py [--regions path/to/regions.csv] [--out results.json]
No patient CFD files, model weights, GPU, or third-party solvers required.
Python 3.10+, numpy, scipy. Prints JSON by default; --out creates a new file.
"""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import json
import platform
from pathlib import Path
import numpy as np
import scipy
from scipy.sparse import coo_matrix, bmat
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, cKDTree

R = 0.35
LEFT, RIGHT = -2.5, 3.0
LOCAL = 1.5
CLIP = 0.60
TOL = 1e-9


def curve(a, b, n):
    return np.linspace(a, b, int(np.ceil(np.linalg.norm(np.subtract(a, b)) * n)) + 1)


def make_mesh(n, channel=False):
    """Mirror-symmetric model, solved on the upper half only.
    The x <= 0 symmetry line ends at the rounded nose of a fixed divider.
    Mesh connectivity is identical for all perturbations at a given n.
    """
    boundary = [curve([LEFT, 1], [RIGHT, 1], n), curve([LEFT, 0], [LEFT, 1], n)]
    if channel:
        boundary += [curve([LEFT, 0], [RIGHT, 0], n), curve([RIGHT, 0], [RIGHT, 1], n)]
    else:
        t = np.linspace(0, np.pi / 2, int(np.ceil(n * R * np.pi / 2)) + 1)
        boundary += [
            curve([LEFT, 0], [0, 0], n),
            np.c_[R * (1 - np.cos(t)), R * np.sin(t)],
            curve([R, R], [RIGHT, R], n),
            curve([RIGHT, R], [RIGHT, 1], n),
        ]
    required = set()
    for pts in boundary:
        pts = np.round(pts, 12)
        for a, b in zip(pts, pts[1:]):
            required.add(tuple(sorted((tuple(a), tuple(b)))))
    bd = np.unique(np.round(np.vstack(boundary), 12), axis=0)
    x, y = np.meshgrid(np.arange(round(LEFT * n) + 1, round(RIGHT * n)) / n, np.arange(1, n) / n)
    # A slight deterministic stagger avoids ambiguous square-cell diagonals.
    aligned = np.isin(x, [-1.0, -0.2, 0.0, LOCAL])
    x = x + (0.23 / n) * (np.rint(y * n).astype(int) % 2) * (~aligned)
    interior = np.c_[x.ravel(), y.ravel()]
    if not channel:
        u, v = interior.T
        interior = interior[(u <= 0) | (v >= R) | ((u < R) & ((u - R) ** 2 + v * v >= R**2))]
    interior = interior[cKDTree(bd).query(interior)[0] > 0.62 / n]
    pts = np.vstack([bd, interior])
    t = Delaunay(pts).simplices.copy()
    if not channel:
        x, y = pts[t].mean(axis=1).T
        t = t[(x <= 0) | (y >= R) | ((x < R) & ((x - R) ** 2 + y * y >= R**2))]
    # Each triangle is CCW. Local P2 nodes = vertices, then edges 01, 12, 20.
    edges = np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, inv, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    free_edges = count == 1
    actual = {tuple(sorted((tuple(a), tuple(b)))) for a, b in pts[edges[free_edges]]}
    assert actual == required and (count <= 2).all(), (
        n,
        len(actual - required),
        len(required - actual),
    )
    assert np.unique(t).size == len(pts)
    cell = np.c_[t, len(pts) + inv.reshape(-1, 3)]
    nodes = np.vstack([pts, pts[edges].mean(axis=1)])
    exterior = np.c_[edges[free_edges], len(pts) + np.flatnonzero(free_edges)]
    return pts, t, nodes, cell, exterior


def motion(x, y):
    """Vertical displacement per unit a. Zero at the ports and observation strips."""
    taper = 0.5 * (1 + np.cos(np.pi * np.clip((y - R) / (CLIP - R), 0, 1)))
    return taper * np.sin(np.pi * np.clip(x / LOCAL, 0, 1)) ** 2 * ((x > 0) & (x < LOCAL))


def area(X):
    e = X[:, 1] - X[:, 0]
    f = X[:, 2] - X[:, 0]
    return 0.5 * (e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])


def assemble(points, tri, cells, ndof):
    """Weak form (grad u,grad v) - (p,div v) - (q,div u); natural open outlet.
    Degree two exact midpoint quadrature for P2 stiffness and P1/P2 coupling.
    All operations are holomorphic in a near zero for the complex-step derivative.
    """
    x = points[tri]
    A = area(x)
    assert A.real.min() > 0
    d = x[:, [1, 2, 0]] - x[:, [2, 0, 1]]
    g = np.stack([d[:, :, 1], -d[:, :, 0]], axis=2) / (2 * A[:, None, None])
    K = np.zeros((len(A), 6, 6), dtype=A.dtype)
    B = np.zeros((len(A), 3, 6, 2), dtype=A.dtype)
    for b in np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]):
        d0 = (4 * b - 1)[None, :, None] * g
        d1 = 4 * (b[None, :, None] * g[:, [1, 2, 0]] + b[None, [1, 2, 0], None] * g)
        grad = np.concatenate([d0, d1], axis=1)
        K += (A[:, None, None] / 3) * (grad @ grad.transpose(0, 2, 1))
        B -= (A[:, None, None, None] / 3) * b[None, :, None, None] * grad[:, None]

    def sparse(a, r, c, n, m):
        rows = np.broadcast_to(r[:, :, None], a.shape).ravel()
        cols = np.broadcast_to(c[:, None, :], a.shape).ravel()
        return coo_matrix((a.ravel(), (rows, cols)), shape=(n, m)).tocsc()

    ku = sparse(K, cells, cells, ndof, ndof)
    bx, by = (sparse(B[..., k], tri, cells, len(points), ndof) for k in (0, 1))
    return bmat([[ku, None, bx.T], [None, ku, by.T], [bx, by, None]], format="csc")


def boundary(nodes, exterior, npres):
    m = len(nodes)
    x, y = nodes.T
    e = exterior
    mid = e[:, 2]
    outlet = np.abs(x[mid] - RIGHT) < TOL
    inlet = np.abs(x[mid] - LEFT) < TOL
    symmetry = np.abs(y[mid]) < TOL
    wall = ~(outlet | inlet | symmetry)
    fixed = np.unique(e[wall | inlet])
    fixed_y = np.unique(e[~outlet])
    free = np.ones(2 * m + npres, dtype=bool)
    free[fixed] = False
    free[m + fixed_y] = False
    g = np.zeros(len(free))
    k = np.flatnonzero(np.abs(x - LEFT) < TOL)
    g[k] = 0.75 * (1 - y[k] ** 2)
    assert len(e[outlet]) and len(e[inlet])
    return free, g, e[outlet], e[inlet]


def trace_flux(nodes, bdy, ux):
    w = np.abs(nodes[bdy[:, 0], 1] - nodes[bdy[:, 1], 1])
    return (w @ (ux[bdy] @ np.array([1.0, 1.0, 4.0]))) / 6


def solve_system(K, free, g):
    decomp = splu(K[free, :][:, free], permc_spec="COLAMD")
    z = g.copy()
    z[free] = decomp.solve(-(K @ g)[free])
    defect = np.max(np.abs((K @ z)[free]))
    assert defect < 1e-8, defect
    return z, decomp, defect


def mass():
    """Exact consistent P2 mass on a unit-area triangle (Duffy quadrature)."""
    p, w = np.polynomial.legendre.leggauss(3)
    M = np.zeros((6, 6))
    for r, wr in zip((1 + p) / 2, w / 2):
        for s, ws in zip((1 + p) / 2, w / 2):
            b = np.array([r, (1 - r) * s, (1 - r) * (1 - s)])
            phi = np.r_[b * (2 * b - 1), 4 * b * b[[1, 2, 0]]]
            M += 2 * wr * ws * (1 - r) * np.outer(phi, phi)
    assert abs(M.sum() - 1) < 1e-13
    return M


def analytic_check():
    # Exact P2 plane Poiseuille solution and P1 pressure in an unsplit channel.
    pts, t, nodes, cells, ed = make_mesh(8, True)
    m = len(nodes)
    free, g, outlet, inlet = boundary(nodes, ed, len(pts))
    z, _, res = solve_system(assemble(pts, t, cells, m), free, g)
    exact = np.r_[0.75 * (1 - nodes[:, 1] ** 2), np.zeros(m), 1.5 * (RIGHT - pts[:, 0])]
    err = np.abs(z - exact)
    assert err.max() < 1e-8
    # At a fixed spatial point in a circular pipe, u = G*(R^2-r^2)/(4 mu).
    # With fixed Q, G = 8 mu Q/(pi R^4). Radius and viscosity are 1 at baseline.
    r = np.linspace(0, 0.95, 96)
    hh = 1e-5
    pipe = {}
    for name, k in [("pressure", 0), ("flow", 4)]:

        def u(a):
            return ((1 + a) ** 2 - r**2) / (1 + a) ** k

        exact_slope = 2 - k * (1 - r**2)
        fd = (u(hh) - u(-hh)) / (2 * hh)
        assert np.max(abs(fd - exact_slope)) < 2e-8
        pipe[name] = dict(
            center_slope=float(fd[0]), max_abs_error=float(np.max(abs(fd - exact_slope)))
        )
    return dict(
        plane_velocity_max=float(err[: 2 * m].max()),
        plane_pressure_max=float(err[2 * m :].max()),
        plane_q=float(trace_flux(nodes, outlet, z[:m])),
        circle=pipe,
    )


def bifurcation(n):
    pts, t, nodes, cells, ed = make_mesh(n)
    m = len(nodes)
    free, g, outlet, inlet = boundary(nodes, ed, len(pts))
    shift = motion(*pts.T)
    v = np.c_[np.zeros_like(shift), shift]
    # A second deformation with the same reflection symmetry, but opposite
    # motion of the front and back halves of the divider.
    v2 = v * (np.sin(2 * np.pi * pts[:, 0] / LOCAL) * 8 / (3 * np.sqrt(3)))[:, None]

    def system(a):
        return assemble(pts + a * v, t, cells, m)

    K = system(0.0)
    z0, lu, defect = solve_system(K, free, g)
    dK = system(1e-25j).imag / 1e-25
    dz = np.zeros_like(z0)
    dz[free] = lu.solve(-(dK @ z0)[free])
    dK2 = assemble(pts + 1e-25j * v2, t, cells, m).imag / 1e-25
    dz2 = np.zeros_like(z0)
    dz2[free] = lu.solve(-(dK2 @ z0)[free])
    derivative_defect = max(
        np.max(np.abs((K @ dz + dK @ z0)[free])), np.max(np.abs((K @ dz2 + dK2 @ z0)[free]))
    )
    assert derivative_defect < 1e-8
    del lu, dK, dK2
    # Integrate on the same unmoved triangles for all displacements.
    # Exclude every triangle touching a moving vertex. At the default grid
    # resolutions these fixed strips fit the grid exactly.
    X = pts[t]
    masks = dict(
        downstream=(
            (X[:, :, 0] >= -TOL) & (X[:, :, 0] <= LOCAL + TOL) & (X[:, :, 1] >= CLIP - TOL)
        ).all(axis=1),
        upstream=((X[:, :, 0] >= -1 - TOL) & (X[:, :, 0] <= -0.2 + TOL)).all(axis=1),
    )
    weights = area(X)
    M = mass()

    def energy(z, mask):
        ids = cells[mask]
        return sum(
            np.einsum("ti,ij,tj,t->", u[ids], M, u[ids], weights[mask], optimize=True)
            for u in (z[:m], z[m : 2 * m])
        )

    zones = {}
    for key, mask in masks.items():
        assert mask.any() and np.max(np.abs(shift[t[mask]])) < 1e-14
        if n % 10 == 0:
            assert abs(weights[mask].sum() - {"upstream": 0.8, "downstream": 0.6}[key]) < 1e-10
        ref = energy(z0, mask)
        tangent = energy(dz, mask)
        alt = energy(dz2, mask)
        cross = (energy(dz + dz2, mask) - tangent - alt) / 2
        best_scale = cross / tangent
        remainder = np.sqrt(energy(dz2 - best_scale * dz, mask) / alt)
        zones[key] = dict(
            area=float(weights[mask].sum()),
            sensitivity=float(np.sqrt(tangent / ref)),
            other_sensitivity=float(np.sqrt(alt / ref)),
            best_scale=float(best_scale),
            other_residual_pct=float(100 * remainder),
            results=[],
        )
    q0 = trace_flux(nodes, inlet, z0[:m])
    flux_error = abs(q0 - trace_flux(nodes, outlet, z0[:m]))
    # Sample a fixed line inside the downstream strip. This is a visual aid,
    # not the quadrature used for any reported L2 norms.
    yline = np.linspace(CLIP, 1.0, 49)

    def sample_line(z):
        pos = np.array([LOCAL / 2.0, 0.0])
        r = pts[t]
        mat = np.stack((r[:, 1] - r[:, 0], r[:, 2] - r[:, 0]), axis=2)
        inv = np.linalg.inv(mat)
        result = []
        for yy in yline:
            pos[1] = yy
            weights2 = np.einsum("tij,tj->ti", inv, pos[None] - r[:, 0])
            bc = np.c_[1 - weights2.sum(axis=1), weights2]
            idx = np.argmax(bc.min(axis=1))
            b = bc[idx]
            assert b.min() > -TOL
            phi = np.r_[b * (2 * b - 1), 4 * b * b[[1, 2, 0]]]
            result.append(float(z[cells[idx]] @ phi))
        return result

    profile = dict(y=yline.tolist(), base=sample_line(z0), slope=sample_line(dz), curves=[])
    for h in [0.08, 0.04, 0.02, 0.01]:
        sides = []
        for a in [-h, h]:
            z, fac, res = solve_system(system(a), free, g)
            del fac
            flux_error = max(flux_error, abs(trace_flux(nodes, outlet, z[:m]) - q0))
            defect = max(defect, res)
            sides.append(z)
        zm, zp = sides
        profile["curves"].append(dict(h=h, minus=sample_line(zm), plus=sample_line(zp)))
        centered = (zp - zm) / (2 * h)
        for key, mask in masks.items():
            ref = energy(z0, mask)
            zones[key]["results"].append(
                dict(
                    h=h,
                    pair_gap_pct=float(100 * np.sqrt(energy(zp - zm, mask) / ref)),
                    tangent_fd_error_pct=float(
                        100 * np.sqrt(energy(centered - dz, mask) / energy(dz, mask))
                    ),
                    uncorrected_pct=float(100 * np.sqrt(energy(zp - z0, mask) / ref)),
                    first_order_pct=float(100 * np.sqrt(energy(zp - z0 - h * dz, mask) / ref)),
                )
            )
    bstep = 0.01
    alt_diff = []
    for a in (-bstep, bstep):
        za, fac, res = solve_system(assemble(pts + a * v2, t, cells, m), free, g)
        del fac
        alt_diff.append(za)
        defect = max(defect, res)
        flux_error = max(flux_error, abs(q0 - trace_flux(nodes, outlet, za[:m])))
    for key, mask in masks.items():
        de = (alt_diff[1] - alt_diff[0]) / (2 * bstep) - dz2
        zones[key]["other_fd_error_pct"] = float(
            100 * np.sqrt(energy(de, mask) / energy(dz2, mask))
        )
        assert zones[key]["other_fd_error_pct"] < 1.0
    assert abs(q0 - 0.5) < 1e-10 and flux_error < 1e-8
    assert min(area((pts + sign * 0.08 * v)[t]).min() for sign in [-1.0, 1.0]) > 0
    for zone in zones.values():
        y = [r["tangent_fd_error_pct"] for r in zone["results"]]
        assert min(np.log2(np.array(y[:-1]) / y[1:])) > 1.75
    return dict(
        n=n,
        elements=len(t),
        unknowns=int(free.sum()),
        max_residual=float(defect),
        max_linearized_residual=float(derivative_defect),
        upper_flux=float(q0),
        max_flux_defect=float(flux_error),
        zones=zones,
        profile=profile,
    )


def ceilings(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == "mean" and r["region"] == "junction"]
    assert len({r["case"] for r in rows}) == len(rows) == 46
    E = np.array([float(r["full"]) for r in rows])
    P = np.array([float(r["error_energy_pct"]) / 100 for r in rows])
    ideal = np.array([float(r["erased"]) for r in rows])
    assert np.max(np.abs(E * np.sqrt(1 - P) - ideal)) < 1e-9

    def avg(a, b):
        return float(np.mean(E * np.sqrt(P * a * a + (1 - P) * b * b)))

    return dict(
        n=len(rows),
        base=avg(1, 1),
        energy_pct=float(100 * P.mean()),
        error_grid=[[avg(i / 20, j / 20) for j in range(21)] for i in range(21)],
        scenarios=[
            dict(inside=a, outside=b, patient_mean=avg(a, b))
            for a, b in [(1, 1), (0.75, 1), (0.5, 1), (0.25, 1), (0, 1), (0.5, 0.75)]
        ],
        under15_if_zero=int((ideal < 15).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int, nargs="+", default=[10, 20, 30, 40])
    parser.add_argument("--regions", type=Path, help="Optional archived training-only regions.csv")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        analytic=analytic_check(),
        splitter=[bifurcation(n) for n in args.levels],
    )
    for grid in report["splitter"][:-1]:
        del grid["profile"]
    if args.regions:
        report["training_only"] = ceilings(args.regions)
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
