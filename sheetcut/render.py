"""Pictures: the defect map over the grid, and a mesh drawn on a CT slice."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .defects import cell_normals
from .tifxyz import Mesh

DEFECT = {"pinch": (120, 94, 240), "crease": (100, 143, 255), "stretch": (255, 176, 0), "jump": (220, 38, 127), "fold": (254, 97, 0)}
PIECES = ((86, 180, 233), (230, 159, 0), (0, 158, 115), (240, 228, 66), (204, 121, 167), (0, 114, 178), (213, 94, 0))


def shade(mesh: Mesh) -> np.ndarray:
    """Cells lit from one side, so folds and steps show as relief."""
    n = cell_normals(mesh.points)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    known = np.isfinite(n).all(-1)
    if not known.any():
        return np.zeros(known.shape, np.uint8)
    mean = n[known].mean(0)
    side = np.cross(mean, (0.0, 0.0, 1.0))
    light = mean + 0.8 * side / max(np.linalg.norm(side), 1e-9)
    lit = (n * (light / max(np.linalg.norm(light), 1e-9))).sum(-1)
    return np.where(known, 70 + 150 * np.clip(np.where(known, lit, 0), 0, 1), 0).astype(np.uint8)


def _scaled(rgb: np.ndarray, size: int) -> Image.Image:
    if not rgb.size:  # a mesh one vertex wide has no cells to draw
        return Image.new("RGB", (size, size))
    return Image.fromarray(rgb).resize((rgb.shape[1] * size, rgb.shape[0] * size), Image.NEAREST)


def defect_map(mesh: Mesh, found: dict, show=("jump", "stretch", "fold", "crease"), size: int = 4) -> Image.Image:
    rgb = np.repeat(shade(mesh)[..., None], 3, -1)
    for name in reversed(show):
        rgb[found[name]] = DEFECT[name]
    return _scaled(rgb, size)


def piece_map(mesh: Mesh, numbered: np.ndarray, size: int = 4) -> Image.Image:
    base = shade(mesh)[..., None] / 255.0
    color = np.array(((60, 60, 60),) + PIECES)[np.where(numbered > 0, (numbered - 1) % len(PIECES) + 1, 0)]
    return _scaled((color * (0.35 + 0.65 * base)).astype(np.uint8) * (base > 0), size)


def section(mesh: Mesh, z: float, cells: np.ndarray | None = None) -> np.ndarray:
    """Where the mesh meets the plane z: segments (n, 2, 2) of x, y."""
    p = mesh.points
    out = []
    corners = p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]
    for tri in ((0, 1, 2), (0, 2, 3)):
        t = np.stack([corners[i] for i in tri], -2)
        ok = np.isfinite(t).all((-1, -2))
        t = t[ok & cells if cells is not None else ok]
        up = t[..., 2] >= z
        t, up = t[up.any(1) & ~up.all(1)], up[up.any(1) & ~up.all(1)]
        if not len(t):
            continue
        # The vertex alone on its side of the plane; both of its edges cross it.
        lone = np.where(up.sum(1) == 1, up.argmax(1), (~up).argmax(1))
        i = np.arange(len(t))
        a = t[i, lone]
        ends = []
        for k in (1, 2):
            b = t[i, (lone + k) % 3]
            f = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
            ends.append(a[:, :2] + f[:, None] * (b[:, :2] - a[:, :2]))
        out.append(np.stack(ends, 1))
    return np.concatenate(out) if out else np.zeros((0, 2, 2))


def on_slice(ct: np.ndarray, origin, layers, zoom: int = 2, width: int = 2) -> Image.Image:
    """Draw segments on a CT slice. ``origin`` is the x, y of its first pixel;
    ``layers`` is a list of (segments, color)."""
    lo, hi = np.percentile(ct[ct > 0], (1, 99)) if (ct > 0).any() else (0, 1)
    grey = (np.clip((ct.astype(float) - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(grey).convert("RGB").resize((ct.shape[1] * zoom, ct.shape[0] * zoom), Image.BICUBIC)
    draw = ImageDraw.Draw(im)
    for segments, color in layers:
        for a, b in (np.asarray(segments) - np.asarray(origin) + 0.5) * zoom:
            draw.line([*a, *b], fill=color, width=width)
    return im
