# sheetcut

Automatic tracers such as `vc_grow_seg_from_seed` often leave their sheet and carry on along a neighbour, or fold back over themselves. The result is one tifxyz mesh made of several sheets, and someone has to find the bad parts by hand before it can be flattened or used as a patch.

`sheetcut` finds the seams where that happens, removes them, and writes what is left as separate tifxyz meshes on the original coordinates. It works from the mesh alone: no CT download, no GPU, under a second per mesh.

![PHerc0358](docs/PHerc0358.png)

PHerc0358, a raw trace. In the CT slice the mesh leaves its sheet and doubles back inside the one next to it (middle, magenta). After the cut only the part along the sheet remains (right). It also lost a short stretch of good surface where the two met.

![PHerc0211](docs/PHerc0211.png)

PHerc0211, a raw trace. The slice crosses the mesh twice, on two layers about 13 voxels apart. One of them is removed.

Both slices were picked by a script that looks only at the mesh (most kept surface next to about 300 voxels of cut surface), not by eye.

## Use

```
pip install .            # add [ct] for the section command
sheetcut split mesh.tifxyz out/
```

`out/` gets one `*_p01.tifxyz`, `*_p02.tifxyz`, ... per piece, largest first, `defects.png`, `pieces.png`, and `pieces.json`. For each piece the JSON has its place in the source grid (`offset`) and points on its cut edges (`resume_xyz`, full-resolution x, y, z), which can serve as seeds to trace on from.

```
sheetcut audit mesh.tifxyz --png defects.png
sheetcut section mesh.tifxyz out/*.tifxyz --ct volume.zarr --level 1 --z 4672 --png section.png
```

`audit` only counts and draws the defects. `section` draws meshes on an XY slice of a local Zarr volume.

## What it looks for

| defect | test | cut by default |
|---|---|---|
| jump | step between neighbouring rows, averaged over 9 vertices along the seam, above 0.07 vertex steps | yes |
| stretch | edge longer than 1.6 vertex steps | yes |
| fold | the two triangles of a cell face opposite ways | yes |
| crease | more than 60° between neighbouring cells | no, papyrus has real creases |
| pinch | cell area under a quarter of nominal | no |

The jump test uses one fact. Take the two ends of an edge and their normals, each measured on its far side. On an evenly curved sheet the edge rises by the same amount above one tangent plane as it falls below the other, so the mean is zero, however tight the curve. When the mesh climbs to another sheet, both normals see the climb. The rest is averaging along the seam, and ignoring seams shorter than 12 cells (`--length`).

## How well it works

`bench/plant.py` makes jumps with known positions from three published PHerc0139 wraps (w025, w026, w027). It takes a 90 x 90 cell window of one wrap and moves everything past a line onto the neighbouring wrap, over 1 to 6 cells. The wraps are 14 voxels apart at the median. The limit of each test was chosen on w025/w026, allowing 5% of clean mesh to be lost, and scored on 100 windows of w026/w027. A jump counts as found only if its two sides end up in different pieces.

| | jump test | edge length | crease angle |
|---|---:|---:|---:|
| **as planted**, jumps separated | **54%** | 35% | 16% |
| clean mesh lost | 1.6% | 1.7% | 0.7% |
| **after re-gridding to even spacing**, jumps separated | **38%** | 0% | 12% |
| clean mesh lost | 1.5% | 2.5% | 0.8% |

By width of the transition, for the jump test:

| cells | 1 | 2 | 3 | 4 | 6 |
|---|---:|---:|---:|---:|---:|
| as planted | 95% | 90% | 55% | 30% | 0% |
| re-gridded | 100% | 70% | 20% | 0% | 0% |

Edge length is the obvious test, and it works on a raw trace. Flattening and re-gridding evens the spacing out and hides the jump from it.

On whole meshes with the default settings:

| mesh | cells kept | pieces |
|---|---:|---:|
| PHerc0139 w025, published | 88% | 1 |
| PHerc0139 w027, published | 93% | 1 |
| PHerc0211 raw traces (3) | 72%, 76%, 80% | 2, 2, 2 |
| PHerc0358 raw traces (2) | 47%, 48% | 3, 4 |
| PHerc0343 raw trace | 39% | 11 |

## Limits

- A jump spread over 3 or more cells (60 voxels) is often missed. It looks like a bend, and telling them apart needs the CT.
- It costs good surface: 7 to 12% of the two published wraps above, mostly at tight undulations. Raise `--jump` to cut less.
- A piece is a part of the mesh without a visible seam. That is not proof that it lies on one sheet. Check it in VC3D.
- When a seam ends inside the mesh, both of its sides stay in one piece, joined around the tip.
- I have not yet run a spiral fit or a flattening on the pieces.

## Reproduce

```
pip install .[test]
pytest
python bench/fetch.py data               # 4.7 MB
python bench/plant.py data plant.json    # about 2 minutes, 6 processes
```

`bench/plant.json` holds the numbers above. The PHerc0211, PHerc0343 and PHerc0358 traces are from [Bullo27/first-letters-survey](https://github.com/Bullo27/first-letters-survey) (MIT), files `PHerc0211_v2_s0`, `_v3_s0`, `_v3_s9`, `PHerc0358_v2_s0`, `_v3_s0` and `PHerc0343_v3_s0`. The CT slices are level 1 of the public 9.362 µm volumes `20250821151803` (PHerc0211, z 7182) and `20250821151737` (PHerc0358, z 4672). Both figures show `_v3_s0`.

MIT license.
