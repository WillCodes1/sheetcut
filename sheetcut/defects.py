"""Where a vertex grid stops following one sheet.

Take the two ends a and b of a grid edge, with unit normals na and nb measured
on the far side of each. On a sheet that bends evenly, na.(b - a) and nb.(b - a)
are equal and opposite, so their mean is zero however strongly the sheet curves.
Where the mesh climbs towards a neighbouring sheet both normals see the climb and
the mean is its height. One edge is noisy; a jump runs along a seam, so the
heights are averaged along it. That is ``step_height``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from .tifxyz import Mesh

DEFECTS = ("jump", "stretch", "fold", "crease", "pinch")


@dataclass(frozen=True)
class Limits:
    """Lengths are in vertex steps (20 voxels for the usual scale of 0.05)."""

    jump: float = 0.07  # step across one edge, averaged along the seam
    along: int = 9  # vertices in that average
    stretch: float = 1.60  # edge length
    crease: float = 60.0  # degrees between neighbouring cells
    pinch: float = 0.25  # cell area


def cell_normals(p: np.ndarray) -> np.ndarray:
    """Area vector of every cell (half the cross product of its diagonals)."""
    return 0.5 * np.cross(p[1:, 1:] - p[:-1, :-1], p[1:, :-1] - p[:-1, 1:])


def _unit(v: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.full_like(v, np.nan), where=length > 1e-9)


def _end_normals(p: np.ndarray, outward: int) -> np.ndarray:
    """Vertex normals from the row's own column tangent and the row tangent on
    the side away from the window, so a step inside it does not tilt them."""
    down = np.full_like(p, np.nan)
    if outward < 0:
        down[1:] = p[1:] - p[:-1]
    else:
        down[:-1] = p[1:] - p[:-1]
    across = np.full_like(p, np.nan)
    if p.shape[1] > 1:
        across[:, 1:-1] = p[:, 2:] - p[:, :-2]
        across[:, 0], across[:, -1] = p[:, 1] - p[:, 0], p[:, -1] - p[:, -2]
    side = np.isnan(across[..., 0])
    ahead, behind = np.full_like(p, np.nan), np.full_like(p, np.nan)
    ahead[:, :-1] = behind[:, 1:] = p[:, 1:] - p[:, :-1]
    across[side] = np.where(np.isnan(ahead), behind, ahead)[side]
    return _unit(np.cross(down, across))


def step_height(p: np.ndarray, along: int = 9) -> np.ndarray:
    """Signed step between rows i and i + 1, averaged over ``along`` columns, in
    the units of ``p``. Shape (rows - 1, cols); NaN where there is no edge."""
    na, nb = _end_normals(p, -1)[:-1], _end_normals(p, 1)[1:]
    with np.errstate(invalid="ignore"):
        s = 0.5 * ((na + nb) * (p[1:] - p[:-1])).sum(-1)
    known = np.isfinite(s)
    total = uniform_filter1d(np.where(known, s, 0.0), along, axis=1, mode="constant")
    share = uniform_filter1d(known.astype(float), along, axis=1, mode="constant")
    return np.where(known, total / np.maximum(share, 1 / along), np.nan)


def _cells(row_edges: np.ndarray, col_edges: np.ndarray) -> np.ndarray:
    return row_edges[:, 1:] | row_edges[:, :-1] | col_edges[1:] | col_edges[:-1]


def find_defects(mesh: Mesh, limits: Limits = Limits()) -> dict[str, np.ndarray]:
    """Boolean cell maps (rows - 1, cols - 1): ``jump``, ``stretch``, ``fold``,
    ``crease``, ``pinch``, and ``cell`` for the cells that exist."""
    p, step = mesh.points, mesh.step
    q = p.swapaxes(0, 1)
    area = cell_normals(p)
    cell = np.isfinite(p[1:, 1:] + p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:]).all(-1)
    if not cell.any():
        return {k: np.zeros(cell.shape, bool) for k in ("cell", *DEFECTS)}
    out = {"cell": cell}
    with np.errstate(invalid="ignore"):
        steps = [np.abs(step_height(a, limits.along)) > limits.jump * step for a in (p, q)]
        out["jump"] = _cells(steps[0], steps[1].T)
        long_ = [np.linalg.norm(np.diff(a, axis=0), axis=-1) > limits.stretch * step for a in (p, q)]
        out["stretch"] = _cells(long_[0], long_[1].T)
        # A fold turns part of a cell over: its two triangles disagree.
        e = p[:-1, 1:] - p[:-1, :-1], p[1:, :-1] - p[:-1, :-1], p[1:, 1:] - p[:-1, :-1]
        t1, t2 = np.cross(e[0], e[2]), np.cross(e[2], e[1])
        out["fold"] = (t1 * t2).sum(-1) < 0
        n = _unit(area)
        crease = np.zeros(cell.shape, bool)
        c = np.cos(np.radians(limits.crease))
        down, right = (n[1:] * n[:-1]).sum(-1) < c, (n[:, 1:] * n[:, :-1]).sum(-1) < c
        crease[1:] |= down
        crease[:-1] |= down
        crease[:, 1:] |= right
        crease[:, :-1] |= right
        out["crease"] = crease
        out["pinch"] = np.linalg.norm(area, axis=-1) < limits.pinch * step**2
    return {k: v & cell for k, v in out.items()}
