"""Sheet jumps at known places, made from two published neighbouring wraps.

A window of wrap A keeps its left (or top) part; the rest is moved along A's
normals onto wrap B, over a transition of 1 to 6 cells. Both sides are
traced papyrus and the step is the real distance between the two wraps, so the
seam is known exactly.

    python bench/plant.py DATA OUT.json

DATA is the folder bench/fetch.py filled. Settings that a detector needs are chosen
on w025 -> w026 alone; the reported rows are w026 -> w027 and w027 -> w026.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sheetcut import Limits, Mesh, read, split

SIZE, WIDTHS, BUDGET = 90, (1, 2, 3, 4, 6), 0.05
WRAPS = {"w025": "20250108000000-w025_2025010863", "w026": "20250108000001-w026_2025010854",
         "w027": "20250108000002-w027_2025010845"}


def load(data, name):
    s = WRAPS[name]
    return read(Path(data) / f"PHerc0139/segments/{s}/mesh/{s.split('-')[0]}-on-20250728140407-9.362um.tifxyz")


def dense(p, n=5):
    """The vertex grid upsampled n times, as a point list."""
    f = np.linspace(0, 1, n, endpoint=False)
    a, b = f[:, None, None], f[None, :, None]
    c = p[:-1, :-1, None, None], p[:-1, 1:, None, None], p[1:, :-1, None, None], p[1:, 1:, None, None]
    q = (1 - a) * (1 - b) * c[0] + (1 - a) * b * c[1] + a * (1 - b) * c[2] + a * b * c[3]
    q = q.reshape(-1, 3)
    return q[np.isfinite(q).all(1)]


def onto(a: Mesh, tree, reach=80.0):
    """Signed distance from every vertex of A along its normal to B (NaN if none)."""
    p = a.points
    n = np.full_like(p, np.nan)
    n[1:-1, 1:-1] = np.cross(p[2:, 1:-1] - p[:-2, 1:-1], p[1:-1, 2:] - p[1:-1, :-2])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    t = np.arange(-reach, reach + 1, 2.0)
    ok = np.isfinite(n[..., 0]) & a.valid
    d = tree.query((p[ok][:, None] + n[ok][:, None] * t[None, :, None]).reshape(-1, 3), workers=4)[0].reshape(-1, t.size)
    out = np.full(ok.shape, np.nan)
    best = d.argmin(1)
    out[ok] = np.where(d.min(1) < 4.0, t[best], np.nan)
    return out, n


def cases(a: Mesh, b: Mesh, rng, count):
    h, n = onto(a, cKDTree(dense(b.points)))
    # The wrap spacing varies smoothly; drop hits on another part of B.
    med = median_filter(np.where(np.isfinite(h), h, np.nanmedian(h)), 9, mode="nearest")
    h[np.abs(h - med) > 6] = np.nan
    R, C = h.shape
    made = tries = 0
    while made < count and tries < 4000:
        tries += 1
        r, c = rng.integers(0, R - SIZE), rng.integers(0, C - SIZE)
        w = slice(r, r + SIZE), slice(c, c + SIZE)
        p, dh, nn = a.points[w], h[w], n[w]
        if np.isfinite(dh).mean() < 0.97 or abs(np.nanmedian(dh)) < 8:
            continue
        axis, width = made % 2, WIDTHS[made // 2 % len(WIDTHS)]
        at = int(rng.integers(25, SIZE - 25 - width))
        ramp = np.clip((np.arange(SIZE) - at) / width, 0, 1)
        ramp = ramp[:, None] if axis == 0 else ramp[None, :]
        q = np.where(ramp > 0, 1.0, 0.0)
        moved = np.where((q > 0)[..., None], p + (ramp * dh)[..., None] * nn, p)
        yield dict(axis=axis, width=width, at=at, height=float(np.nanmedian(np.abs(dh)))), Mesh(moved, a.step), Mesh(p.copy(), a.step)
        made += 1


def score(truth, pieces_map):
    """Do the two sides end up in different pieces? Share of cells whose side is
    the majority side of their piece, over the cells away from the transition."""
    lab = pieces_map if truth["axis"] == 0 else pieces_map.T
    one, two = lab[: truth["at"] - 1], lab[truth["at"] + truth["width"] + 1 :]
    n = max(lab.max() + 1, 2)
    a, b = np.bincount(one.ravel(), minlength=n)[1:], np.bincount(two.ravel(), minlength=n)[1:]
    kept = a.sum() + b.sum()
    mixed = np.minimum(a, b).sum()
    return dict(separated=bool(kept and mixed / kept < 0.01), mixed=float(mixed / max(kept, 1)))


def regrid(m: Mesh, axis: int) -> Mesh:
    """Even spacing across the seam again, as after flattening and re-gridding."""
    p = m.points if axis == 0 else m.points.swapaxes(0, 1)
    fill = np.where(np.isfinite(p), p, np.nanmean(p, axis=(0, 1)))
    d = np.r_[np.zeros((1, p.shape[1])), np.cumsum(np.linalg.norm(np.diff(fill, axis=0), axis=-1), 0)]
    t = np.arange(p.shape[0]) * m.step
    out = np.stack([[np.interp(t, d[:, c], fill[:, c, k], right=np.nan) for c in range(p.shape[1])] for k in range(3)], -1).swapaxes(0, 1)
    out[~np.isfinite(p)] = np.nan
    return Mesh(out if axis == 0 else out.swapaxes(0, 1), m.step)


OFF = dict(jump=1e9, stretch=1e9, crease=1e9)
GRID = {"jump": (.03, .04, .05, .06, .07, .08, .1, .13), "stretch": (1.01, 1.02, 1.03, 1.05, 1.08, 1.15, 1.3),
        "crease": (6, 8, 10, 12, 15, 20, 30)}


def run(job):
    cs, name, x, even = job
    rows = []
    for truth, planted, clean in cs:
        if even:
            planted, clean = regrid(planted, truth["axis"]), regrid(clean, truth["axis"])
        lim = Limits(**{**OFF, name: x})
        _, m, _ = split(planted, lim, (name,))
        _, m0, f0 = split(clean, lim, (name,))
        rows.append({**truth, **score(truth, m), "lost": float(1 - (m0 > 0).sum() / f0["cell"].sum())})
    return rows


def summary(rows):
    by = {w: float(np.mean([r["separated"] for r in rows if r["width"] == w])) for w in WIDTHS}
    return dict(separated=float(np.mean([r["separated"] for r in rows])), lost=float(np.mean([r["lost"] for r in rows])), by_width=by, n=len(rows))


if __name__ == "__main__":
    data, out = sys.argv[1:3]
    m = {k: load(data, k) for k in WRAPS}
    rng = np.random.default_rng(0)
    tune = list(cases(m["w025"], m["w026"], rng, 40))
    test = [c for a, b in (("w026", "w027"), ("w027", "w026")) for c in cases(m[a], m[b], rng, 50)]
    res = {}
    with get_context("fork").Pool(6) as pool:
        for even in (False, True):
            jobs = [(n, x) for n, g in GRID.items() for x in g]
            tuned = dict(zip(jobs, map(summary, pool.map(run, [(tune, n, x, even) for n, x in jobs], 1))))
            for name in GRID:
                # The most separating setting that costs clean mesh at most BUDGET.
                best = max((x for x in GRID[name] if tuned[name, x]["lost"] <= BUDGET), key=lambda x: tuned[name, x]["separated"])
                parts = [test[i::6] for i in range(6)]
                got = summary([r for p in pool.map(run, [(p, name, best, even) for p in parts], 1) for r in p])
                res[f"{'regridded' if even else 'as planted'}/{name}"] = dict(setting=best, tune=tuned[name, best], test=got)
                print("regridded " if even else "as planted", f"{name:8s} limit {best:<5} test: separated {got['separated']:.2f}, clean mesh lost {got['lost']:.3f}, by width", {k: round(v, 2) for k, v in got["by_width"].items()}, flush=True)
            if "-v" in sys.argv:
                for k, v in tuned.items():
                    print("   ", even, k, round(v["separated"], 2), round(v["lost"], 3))
    res["wrap_distance_voxels"] = np.quantile([c[0]["height"] for c in test], [0, .5, 1]).tolist()
    json.dump(res, open(out, "w"), indent=1)
