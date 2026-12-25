import json
import sys

import numpy as np
import pytest
import tifffile
from scipy import ndimage

from sheetcut import Limits, Mesh, find_defects, read, split, step_height, write
from sheetcut.cli import main
from sheetcut.render import on_slice, section

STEP = 20.0


def roll(rows=60, cols=80, radius=900.0, height=None):
    """Part of a cylinder around z with even spacing. ``height`` moves the
    vertices outwards, per row or per column."""
    angle = np.arange(cols) * STEP / radius
    r = radius + (np.zeros((rows, cols)) if height is None else np.broadcast_to(height, (rows, cols)))
    z = 500 + np.arange(rows)[:, None] * STEP
    p = np.stack([2000 + r * np.cos(angle), 2000 + r * np.sin(angle), np.broadcast_to(z, r.shape)], -1)
    return Mesh(p, STEP, {"scale": [0.05, 0.05], "type": "seg"})


def jump(n, at, width=1, size=15.0):
    return size * np.clip((np.arange(n) - at) / width, 0, 1)


def test_an_even_bend_has_no_step():
    for radius in (150.0, 300.0, 900.0):
        s = step_height(roll(radius=radius).points.swapaxes(0, 1), 9)
        assert np.nanmax(np.abs(s)) < 1e-6
        assert not find_defects(roll(radius=radius))["jump"].any()


def test_a_step_is_measured_at_its_height():
    s = step_height(roll(height=jump(60, 30)[:, None]).points, 9)
    assert np.abs(s[30, 10:-10]) == pytest.approx(15.0, rel=0.02)
    assert np.nanmax(np.abs(s[:28])) < 1e-6


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("width", [1, 2])
def test_a_jump_separates_its_two_sides(axis, width):
    h = jump(60, 30, width)[:, None] if axis == 0 else jump(80, 40, width)[None]
    pieces, numbered, _ = split(roll(height=h))
    assert len(pieces) == 2
    first, last = (numbered[:28], numbered[34:]) if axis == 0 else (numbered[:, :38], numbered[:, 44:])
    assert len(np.unique(first)) == len(np.unique(last)) == 1
    assert first[0, 0] != last[0, 0]


def test_a_clean_mesh_is_kept_whole():
    pieces, numbered, _ = split(roll())
    assert len(pieces) == 1 and (numbered == 1).all()


def test_a_short_defect_is_not_a_seam():
    m = roll()
    m.points[30, 40, :2] += 15.0
    found = find_defects(m, Limits(jump=0.02))
    assert found["jump"].any()
    assert (split(m, Limits(jump=0.02), length=30)[1] == 1).all()


def test_folds_and_pinches_are_named():
    m = roll()
    m.points[20, 20] = m.points[20, 22] + (m.points[20, 22] - m.points[20, 21])
    assert find_defects(m)["fold"][19:21, 19:21].any()
    m = roll()
    m.points[:, 41] = m.points[:, 40] + 0.05 * (m.points[:, 41] - m.points[:, 40])
    assert find_defects(m)["pinch"][:, 40].all()


def test_no_cut_cell_returns_in_a_written_piece(tmp_path):
    # A seam that ends inside the mesh leaves one piece around its tip.
    h = np.zeros((60, 80))
    h[31:, :40] = 15.0
    m = roll(height=h)
    pieces, _, found = split(m, bridge=0)
    whole = np.zeros_like(found["cell"])
    for i, p in enumerate(pieces):
        v = read(write(tmp_path / f"p{i}.tifxyz", p.mesh)).valid
        r, c = p.offset
        whole[r : r + v.shape[0] - 1, c : c + v.shape[1] - 1] |= v[1:, 1:] & v[:-1, 1:] & v[1:, :-1] & v[:-1, :-1]
    assert not (whole & found["stretch"]).any()
    assert not whole[30, 2:36].any()


def test_pieces_keep_their_coordinates(tmp_path):
    m = roll(height=jump(60, 30)[:, None])
    m.points[:3] = np.nan
    write(tmp_path / "in.tifxyz", m)
    main(["split", str(tmp_path / "in.tifxyz"), str(tmp_path / "out")])
    report = json.loads((tmp_path / "out/pieces.json").read_text())
    assert len(report["pieces"]) == 2
    for row in report["pieces"]:
        piece, (r, c) = read(tmp_path / "out" / row["piece"]), row["offset"]
        same = m.points[r : r + piece.points.shape[0], c : c + piece.points.shape[1]]
        np.testing.assert_allclose(piece.points[piece.valid], same[piece.valid], atol=1e-3)
        assert piece.step == pytest.approx(STEP)
        assert row["resume_xyz"]


def test_invalid_vertices_and_masks(tmp_path):
    m = roll()
    m.points[5, 5] = np.nan
    folder = write(tmp_path / "m.tifxyz", m)
    assert tifffile.imread(folder / "x.tif")[5, 5] == -1
    mask = np.full((60, 80), 255, np.uint8)
    mask[10:20] = 0
    tifffile.imwrite(folder / "mask.tif", mask)
    back = read(folder)
    assert not back.valid[5, 5] and not back.valid[10:20].any() and back.valid[20:].all()


def test_section_lies_on_the_surface():
    s = section(roll(), 777.0)
    r = np.hypot(s[..., 0] - 2000, s[..., 1] - 2000)
    assert len(s) and np.abs(r - 900).max() < 0.1
    im = on_slice(np.full((50, 60), 9, np.uint8), (2850, 2000), [(s, (255, 0, 0))])
    assert im.size == (120, 100) and (np.asarray(im)[..., 0] == 255).any()


def small(rows, cols):
    m = roll(max(rows, 1), max(cols, 1))
    return Mesh(m.points[:rows, :cols], m.step, m.meta)


def holes(rows=20, cols=30):
    m = roll(rows, cols)
    m.points[:] = np.nan
    return m


def strict_json(path):
    def refuse(name):
        raise AssertionError(f"{name} is not JSON")

    return json.loads(path.read_text(), parse_constant=refuse)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("mesh", [holes(), small(1, 30), small(30, 1), small(1, 1)], ids=["all invalid", "one row", "one column", "one vertex"])
def test_a_mesh_without_cells_gives_an_empty_report(tmp_path, mesh):
    write(tmp_path / "in.tifxyz", mesh)
    main(["split", str(tmp_path / "in.tifxyz"), str(tmp_path / "out")])
    report = strict_json(tmp_path / "out/pieces.json")
    assert report["kept"] == 0 and report["pieces"] == [] and report["share_of_cells"]["cells"] == 0
    assert (tmp_path / "out/defects.png").exists() and (tmp_path / "out/pieces.png").exists()
    main(["audit", str(tmp_path / "in.tifxyz"), "--png", str(tmp_path / "a.png")])


@pytest.mark.parametrize("shape", [(1, 30), (30, 1), (1, 1), (2, 30), (30, 2)])
def test_defect_maps_of_thin_meshes(shape):
    found = find_defects(small(*shape))
    assert all(v.shape == (shape[0] - 1, shape[1] - 1) for v in found.values())
    assert found["cell"].all() and not found["jump"].any()


def test_step_height_of_one_column_is_unknown():
    assert np.isnan(step_height(small(30, 1).points)).all()


def test_zero_is_a_coordinate_and_minus_one_is_not(tmp_path):
    m = roll()
    m.points[4, 4, 0] = m.points[5, 5, 1] = 0.0
    m.points[6, 6, 2] = 0.0
    m.points[7, 7, 0] = -1.0
    folder = write(tmp_path / "m.tifxyz", m)
    valid = read(folder).valid
    assert valid[4, 4] and valid[5, 5]
    assert not valid[6, 6] and not valid[7, 7]
    assert valid.sum() == valid.size - 2


def test_an_empty_mesh_survives_writing(tmp_path):
    folder = write(tmp_path / "m.tifxyz", holes())
    assert strict_json(folder / "meta.json")["bbox"] == [[0.0] * 3] * 2
    back = read(folder)
    assert back.points.shape == (20, 30, 3) and not back.valid.any()


def test_an_unknown_defect_name_is_refused(tmp_path, capsys):
    with pytest.raises(ValueError, match="jmp.*crease, fold, jump, pinch, stretch"):
        split(roll(), cut=("jmp", "fold"))
    write(tmp_path / "in.tifxyz", roll())
    with pytest.raises(SystemExit):
        main(["split", str(tmp_path / "in.tifxyz"), str(tmp_path / "out"), "--cut", "jmp"])
    assert "unknown defect jmp; choose from" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    main(["split", str(tmp_path / "in.tifxyz"), str(tmp_path / "out"), "--cut", "jump, fold"])


def written_cells(piece, shape):
    v, (r, c) = piece.mesh.valid, piece.offset
    out = np.zeros(shape, bool)
    out[r : r + v.shape[0] - 1, c : c + v.shape[1] - 1] = v[1:, 1:] & v[:-1, 1:] & v[1:, :-1] & v[:-1, :-1]
    return out


def split_at(monkeypatch, cut, **options):
    """Split a clean mesh with ``cut`` as its folds."""
    m = roll(cut.shape[0] + 1, cut.shape[1] + 1)
    found = {**find_defects(m), "fold": cut}
    monkeypatch.setattr(sys.modules["sheetcut.split"], "find_defects", lambda *_: found)
    return split(m, cut=("fold",), bridge=0, **options)


def test_a_neck_lost_to_pruning_separates_its_two_sides(monkeypatch):
    cut = np.zeros((20, 31), bool)
    cut[:, 15] = True
    cut[8:12, 15] = False  # the neck, four cells high ...
    cut[9:11, 15] = True  # ... with a hole whose corners belong to both sides
    pieces, numbered, _ = split_at(monkeypatch, cut, min_cells=20)
    assert len(pieces) == 2
    assert numbered[0, 0] != numbered[0, -1]


def test_every_piece_is_one_connected_part(monkeypatch):
    rng = np.random.default_rng(3)
    for share in np.repeat((0.05, 0.12, 0.25), 20):
        cut = rng.random((30, 40)) < share
        pieces, numbered, _ = split_at(monkeypatch, cut, min_cells=5)
        sizes = [int((numbered == i + 1).sum()) for i in range(len(pieces))]
        assert pieces and sizes == sorted(sizes, reverse=True) and min(sizes) >= 5
        assert not (cut & (numbered > 0)).any()
        for i, p in enumerate(pieces, 1):
            assert ndimage.label(numbered == i)[1] == 1
            assert (written_cells(p, cut.shape) == (numbered == i)).all()
