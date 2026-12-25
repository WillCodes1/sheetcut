"""sheetcut audit | split | section"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import render
from .defects import Limits, find_defects
from .split import CUT, check_names, split
from .tifxyz import read, write


def _names(text: str) -> tuple[str, ...]:
    names = tuple(k.strip() for k in text.split(",") if k.strip())
    try:
        check_names(names)
    except ValueError as e:
        raise argparse.ArgumentTypeError(e) from e
    return names


def _limits(a) -> Limits:
    return Limits(jump=a.jump, stretch=a.stretch)


def _shares(found: dict) -> dict:
    cells = int(found["cell"].sum())
    return {"cells": cells, **{k: round(float(v.sum()) / max(cells, 1), 5) for k, v in found.items() if k != "cell"}}


def audit(a) -> dict:
    mesh = read(a.mesh)
    found = find_defects(mesh, _limits(a))
    if a.png:
        render.defect_map(mesh, found).save(a.png)
    return {"mesh": str(a.mesh), "share_of_cells": _shares(found)}


def cut(a) -> dict:
    mesh = read(a.mesh)
    pieces, numbered, found = split(mesh, _limits(a), a.cut, a.length, a.min_cells)
    out, name = Path(a.out), Path(a.mesh).name.removesuffix(".tifxyz")
    rows = []
    for i, p in enumerate(pieces, 1):
        folder = write(out / f"{name}_p{i:02d}.tifxyz", p.mesh, area_vx2=p.area, source_mesh=name, source_offset=list(p.offset))
        rows.append({"piece": folder.name, "area_vx2": round(p.area), "offset": p.offset, "resume_xyz": np.round(p.seeds, 1).tolist()})
    out.mkdir(parents=True, exist_ok=True)
    render.defect_map(mesh, found).save(out / "defects.png")
    render.piece_map(mesh, numbered).save(out / "pieces.png")
    report = {"mesh": str(a.mesh), "share_of_cells": _shares(found), "kept": round(float((numbered > 0).sum() / max(found["cell"].sum(), 1)), 4), "pieces": rows}
    (out / "pieces.json").write_text(json.dumps(report, indent=1) + "\n")
    return {**report, "pieces": [{k: v for k, v in r.items() if k != "resume_xyz"} for r in rows]}


def draw(a) -> dict:
    import zarr

    ct = zarr.open(a.ct, mode="r")
    if a.level is not None:
        ct = ct[str(a.level)]
    f = 2 ** (a.level or 0)
    lines = [render.section(read(m), a.z) / f for m in a.mesh]
    if not any(len(s) for s in lines):
        raise SystemExit(f"no mesh crosses z {a.z}")
    x0, y0, x1, y1 = a.box or (*np.concatenate(lines).min((0, 1)) * f - 40, *np.concatenate(lines).max((0, 1)) * f + 40)
    x0, y0, x1, y1 = (max(int(v // f), 0) for v in (x0, y0, x1, y1))
    image = np.asarray(ct[int(a.z // f), y0:y1, x0:x1])
    render.on_slice(image, (x0, y0), [(s, render.PIECES[i % len(render.PIECES)]) for i, s in enumerate(lines)], a.zoom).save(a.png)
    return {"png": str(a.png), "box": [v * f for v in (x0, y0, x1, y1)]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="sheetcut", description="Cut tifxyz meshes where they jump to another sheet.")
    sub = ap.add_subparsers(required=True)
    d = Limits()

    def common(s):
        s.add_argument("--jump", type=float, default=d.jump, help="step across an edge, in vertex steps (%(default)s)")
        s.add_argument("--stretch", type=float, default=d.stretch, help="edge length, in vertex steps (%(default)s)")

    s = sub.add_parser("audit", help="count the defects and draw them")
    s.add_argument("mesh")
    s.add_argument("--png")
    common(s)
    s.set_defaults(run=audit)
    s = sub.add_parser("split", help="write the pieces that stay on one sheet")
    s.add_argument("mesh")
    s.add_argument("out")
    s.add_argument("--cut", type=_names, default=",".join(CUT), help="defects to cut at (%(default)s)")
    s.add_argument("--length", type=int, default=12, help="shortest seam to cut, in cells (%(default)s)")
    s.add_argument("--min-cells", type=int, default=100, help="smallest piece to keep (%(default)s)")
    common(s)
    s.set_defaults(run=cut)
    s = sub.add_parser("section", help="draw meshes on an XY slice of the CT")
    s.add_argument("mesh", nargs="+")
    s.add_argument("--ct", required=True, help="Zarr array, or an OME-Zarr group with --level")
    s.add_argument("--level", type=int)
    s.add_argument("--z", type=float, required=True, help="full-resolution z")
    s.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="full-resolution crop")
    s.add_argument("--zoom", type=int, default=2)
    s.add_argument("--png", required=True)
    s.set_defaults(run=draw)
    a = ap.parse_args(argv)
    print(json.dumps(a.run(a), indent=1))


if __name__ == "__main__":
    main()
