"""tifxyz folders: x.tif, y.tif, z.tif (float32 vertex grids), meta.json and an optional mask.tif."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile


@dataclass
class Mesh:
    points: np.ndarray  # (rows, cols, 3) in x, y, z order; NaN where invalid
    step: float  # nominal vertex spacing in voxels
    meta: dict = field(default_factory=dict)

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.points[..., 0])


def read(folder) -> Mesh:
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    points = np.stack([tifffile.imread(folder / f"{c}.tif") for c in "xyz"], -1).astype(np.float64)
    # VC3D's rule: a -1 or non-finite component, or z <= 0, marks a missing vertex.
    ok = np.isfinite(points).all(-1) & (points != -1).all(-1) & (points[..., 2] > 0)
    if (folder / "mask.tif").exists():
        mask = tifffile.imread(folder / "mask.tif")
        # A mask may be stored at pixel resolution; take it at the vertices.
        fy, fx = (m // s for m, s in zip(mask.shape, ok.shape))
        if fy < 1 or fx < 1:
            raise ValueError(f"{folder}: mask {mask.shape} is smaller than the grid {ok.shape}")
        ok &= mask[::fy, ::fx][: ok.shape[0], : ok.shape[1]] > 0
    points[~ok] = np.nan
    scale = meta["scale"]
    if abs(scale[0] - scale[1]) > 1e-3 * scale[0]:
        raise ValueError(f"{folder}: row and column scale differ: {scale}")
    return Mesh(points, 1.0 / scale[0], meta)


def write(folder, mesh: Mesh, **meta) -> Path:
    """Write ``mesh``; invalid vertices are stored as -1, as VC3D does."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stored = np.where(mesh.valid[..., None], mesh.points, -1).astype(np.float32)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(folder / f"{c}.tif", stored[..., i], compression="lzw")
    inside = mesh.points[mesh.valid]
    bbox = [inside.min(0).tolist(), inside.max(0).tolist()] if len(inside) else [[0.0] * 3] * 2
    out = {k: v for k, v in mesh.meta.items() if k not in ("area_vx2", "area_cm2")}
    out.update(format="tifxyz", type=out.get("type", "seg"), uuid=folder.name.removesuffix(".tifxyz"),
               scale=[1 / mesh.step] * 2, bbox=bbox, **meta)
    (folder / "meta.json").write_text(json.dumps(out, indent=2) + "\n")
    return folder
