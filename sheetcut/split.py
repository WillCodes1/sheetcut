"""Remove the cells where the mesh leaves its sheet and separate what is left."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .defects import DEFECTS, Limits, cell_normals, find_defects
from .tifxyz import Mesh

CUT = ("jump", "stretch", "fold")


@dataclass
class Piece:
    mesh: Mesh  # cropped to the piece
    offset: tuple[int, int]  # row, column of its first vertex in the source grid
    area: float  # voxels squared
    seeds: np.ndarray  # (n, 3) x, y, z on the cut edge, where tracing can resume


def check_names(cut) -> None:
    if unknown := sorted(set(cut) - set(DEFECTS)):
        raise ValueError(f"unknown defect {', '.join(unknown)}; choose from {', '.join(sorted(DEFECTS))}")


def _vertices(cells: np.ndarray) -> np.ndarray:
    v = np.zeros((cells.shape[0] + 1, cells.shape[1] + 1), bool)
    for a in (slice(None, -1), slice(1, None)):
        for b in (slice(None, -1), slice(1, None)):
            v[a, b] |= cells
    return v


def _whole(v: np.ndarray) -> np.ndarray:
    return v[1:, 1:] & v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:]


def seams(bad: np.ndarray, length: int) -> np.ndarray:
    """The connected parts of ``bad`` that span at least ``length`` cells."""
    labels, n = ndimage.label(bad, np.ones((3, 3)))
    spans = [max(s.stop - s.start for s in box) for box in ndimage.find_objects(labels)]
    return np.r_[False, np.array(spans, int) >= length][labels]


def _parts(cells: np.ndarray, least: int) -> list[np.ndarray]:
    """``cells`` as connected cell maps of at least ``least`` cells, each of
    which reads back from its own vertices as the same cells."""
    out, todo = [], [cells]
    while todo:
        labels, n = ndimage.label(todo.pop())
        for i in np.flatnonzero(np.bincount(labels.ravel(), minlength=n + 1)[1:] >= least) + 1:
            part = labels == i
            keep = _vertices(part)
            # A cut cell whose four corners all belong to this part would come
            # back as a quad of the written grid, so its corners go too. That can
            # break a narrow neck, so what is left is labelled again.
            back = _whole(keep) & ~part
            if back.any():
                todo.append(_whole(keep & ~_vertices(back)))
            else:
                out.append(part)
    return out


def split(mesh: Mesh, limits: Limits = Limits(), cut=CUT, length: int = 12, min_cells: int = 100,
          bridge: int = 1, seed_every: int = 10) -> tuple[list[Piece], np.ndarray, dict]:
    """Returns the pieces (largest first), a cell map of piece numbers (0 = cut
    or dropped, 1 = largest) and the defect maps.

    Jumps and other defects count only as seams of at least ``length`` cells;
    folds are always cut.
    ``bridge`` closes gaps of up to that many cells per side in the cut line, so
    a seam that is missed for a cell or two still separates its two sides."""
    check_names(cut)
    found = find_defects(mesh, limits)
    if not found["cell"].any():
        return [], np.zeros(found["cell"].shape, int), found
    bad = seams(np.any([found[k] for k in cut if k != "fold"] or [np.zeros_like(found["cell"])], axis=0), length)
    if "fold" in cut:
        bad |= found["fold"]
    if bridge:
        r = np.arange(-bridge, bridge + 1)
        disc = r[:, None] ** 2 + r**2 <= bridge**2 + 1
        bad |= ndimage.binary_closing(np.pad(bad, bridge), disc)[bridge:-bridge, bridge:-bridge] & found["cell"]
    parts = sorted(_parts(found["cell"] & ~bad, max(min_cells, 1)), key=np.count_nonzero, reverse=True)
    area = np.linalg.norm(cell_normals(mesh.points), axis=-1)
    numbered, pieces = np.zeros(bad.shape, int), []
    for cells in parts:
        keep = _vertices(cells)
        numbered[cells] = len(pieces) + 1
        rows, cols = (np.flatnonzero(keep.any(a)) for a in (1, 0))
        box = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
        points = np.where(keep[..., None], mesh.points, np.nan)
        rim = points[keep & ndimage.binary_dilation(_vertices(bad & ~cells))]
        pieces.append(Piece(Mesh(points[box], mesh.step, dict(mesh.meta)), (int(rows[0]), int(cols[0])),
                            float(area[cells].sum()), rim[::seed_every]))
    return pieces, numbered, found
