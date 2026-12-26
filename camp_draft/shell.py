"""Model surface -> finished half shell: cells, profile and exits.

Two builders make the first shape (face.py builds a human face, general.py lays
columns and rows around any other head). This file then makes it buildable: straight shared
lines, nothing shorter than MIN_GAP, a closed flat bottom, one connected shell."""
from dataclasses import dataclass, field

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon

from . import face, general, human, relief
from .base import Base, crossing, on_a_line
from .net import Net
from .squares import Squares
from .surface import Surface
from .thin import Shell as Thin

MIN_GAP = 6.0  # cm: two parallel beams can not be closer
SHELL_RGB = (226, 150, 96)


@dataclass
class Settings:
    kind: str = "auto"      # auto / human / other
    cell: float = 11.0      # size of the cells at the face, cm
    side: int = 1           # the half that is copied: 1 = +x, -1 = -x


@dataclass
class Draft:
    raw_section: list
    pts: np.ndarray
    tris: list              # (a, b, c, visible edge bits: ab=1 bc=2 ca=4)
    mats: list              # material index per triangle
    palette: list           # [(name, (r, g, b))]
    cells: list
    exits: list             # (y, z, x)
    profile: list           # (y1, z1, y2, z2): the contour, then only horizontals and verticals
    contour: int = 0        # how many of the profile lines are the contour
    kind: str = "other"
    notes: list = field(default_factory=list)


def mid_section(V, F, side=1):
    mesh = trimesh.Trimesh(V, F, process=False)
    # cut a hair off x=0: models built by mirroring have a seam of vertices exactly at x=0,
    # where a cut at exactly 0 is degenerate
    segs = trimesh.intersections.mesh_plane(mesh, plane_normal=[1, 0, 0],
                                            plane_origin=[0.05 * side, 0, 0])
    if len(segs) == 0:
        raise ValueError("The middle plane x=0 does not cut the model – check orientation / mid-plane shift.")
    return np.asarray(segs)[:, :, 1:]  # (n, 2, [y, z])


# ---------------------------------------------------------------- closing and cleaning
def _edges(T):
    d = {}
    for t, f in enumerate(T):
        for k in range(3):
            d.setdefault(frozenset((int(f[k]), int(f[(k + 1) % 3]))), []).append((t, k))
    return d


def close_bottom(P, T, V, M, ring):
    """flat plate under the head from the lowest row (front seam -> back seam)"""
    # the middle of the plate goes as low as its lowest corners, so it is inside the profile
    yz = P[ring][:, 1:]
    a, b = yz[0], yz[-1]
    low = []
    if abs(b[0] - a[0]) > 1:
        hull = shapely.MultiPoint(yz).convex_hull
        c = np.round(np.array(hull.exterior.coords[:-1])) if hull.geom_type == "Polygon" else yz[:0]
        t = (c[:, 0] - a[0]) / (b[0] - a[0]) if len(c) else c
        low = [p for p, u in zip(c, t) if 0.02 < u < 0.98 and p[1] < a[1] + u * (b[1] - a[1]) - 1.5]
        low = sorted(low, key=lambda p: abs(p[0] - b[0]))
        keep = []
        for p in low:  # corners closer together than a beam become one
            if all(np.hypot(*(p - q)) >= 2 * MIN_GAP for q in keep + [a, b]):
                keep.append(p)
        low = keep
    if low:
        n = len(P)
        P = np.vstack([P, [[0.0, p[0], p[1]] for p in low]])
        ring = list(ring) + list(range(n, n + len(low)))
    poly = Polygon([(P[i][0], P[i][1]) for i in ring])
    new = []
    if poly.is_valid and poly.area > 1:
        look = {(round(P[i][0], 3), round(P[i][1], 3)): i for i in ring}
        for g in shapely.constrained_delaunay_triangles(poly).geoms:
            t = [look.get((round(x, 3), round(y, 3))) for x, y in g.exterior.coords[:-1]]
            if None not in t:
                new.append(t)
    if len(new) != len(ring) - 2:  # not flat enough for that: strip between front and back
        new, a, b = [], 0, len(ring) - 1
        while b - a > 1:
            if (a + b) % 2:
                new.append([ring[a], ring[a + 1], ring[b]]); a += 1
            else:
                new.append([ring[a], ring[b - 1], ring[b]]); b -= 1
    e = _edges(T)
    for t in new:
        T.append(t)
        V.append(0)
        near = [M[e[frozenset((t[k], t[(k + 1) % 3]))][0][0]] for k in range(3) if frozenset((t[k], t[(k + 1) % 3])) in e]
        M.append(max(set(near), key=near.count) if near else M[0])
    return P


def whole(made):
    """no gaps: every side of a triangle has a neighbour, except on the middle plane and the floor"""
    W, T = made[0], made[1]
    return len(T) > 80 and np.isfinite(W).all() and all(
        len(u) == 2 or all(W[i][0] == 0 for i in e) or all(W[i][2] == 0 for i in e) for e, u in _edges(T.tolist()).items())


def straighten(P, fixed_z=False, reach_y=3.0):
    """nodes that almost share a horizontal or a vertical of the profile get exactly the same one"""
    for ax, reach in (((1, reach_y),) if fixed_z else ((2, 1.0), (1, reach_y))):
        v = P[:, ax].copy()
        left = np.ones(len(v), bool)
        lo, hi = v.min(), v.max()
        lines = []
        while left.any():
            grid = np.unique(np.round(v[left]))
            n = [np.sum(left & (np.abs(v - g) <= reach)) for g in grid]
            g = grid[int(np.argmax(n))]
            m = left & (np.abs(v - g) <= reach)
            t = lo if abs(g - lo) <= reach else hi if abs(g - hi) <= reach else np.round(np.mean(v[m]))
            near = [q for q in lines if abs(q - t) < MIN_GAP]
            if near and max(np.abs(v[m] - near[0])) <= 1.5 * reach:
                t = near[0]
            lines.append(t)
            v[m] = t
            left &= ~m
        P[:, ax] = v
    P[:] = np.round(P)


def _normal(P, f):
    return np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]])


def collapse_short(P, T, V, M, gap, seam=True):
    """join the two ends of every line shorter than the gap, when the shell stays closed and clean"""
    skip = set()
    while True:
        E = _edges(T)
        c = sorted((np.linalg.norm(P[a] - P[b]), a, b) for a, b in (tuple(sorted(e)) for e in E))
        done = True
        for L, a, b in c:
            if L >= gap:
                break
            if (a, b) in skip:
                continue
            na = {v for f in T if a in f for v in f}
            nb = {v for f in T if b in f for v in f}
            seam_a, seam_b = P[a][0] == 0, P[b][0] == 0
            shared = {v for f in T if a in f and b in f for v in f} - {a, b}
            ok = (seam or not (seam_a and seam_b)) and (na & nb) - {a, b} == shared and not (seam_a and seam_b and len(E[frozenset((a, b))]) == 2)
            for keep, drop in (((a, b), (b, a)) if seam_a or not seam_b else ((b, a), (a, b))):
                if not ok or (P[drop][0] == 0 and P[keep][0] != 0):
                    continue
                new = [[keep if v == drop else v for v in f] for f in T]
                bad = False
                for f, g in zip(T, new):
                    if f != g and len(set(g)) == 3:
                        n0, n1 = _normal(P, f), _normal(P, g)
                        if np.linalg.norm(n1) < 4 or (np.linalg.norm(n0) > 4 and n0 @ n1 < 0.35 * np.linalg.norm(n0) * np.linalg.norm(n1)):
                            bad = True
                if bad:
                    continue
                # an edge that was visible on either side stays visible
                seen = {frozenset(keep if v == drop else v for v in (f[k], f[(k + 1) % 3])) for f, q in zip(T, V) for k in range(3) if q >> k & 1}
                live = [t for t, g in enumerate(new) if len(set(g)) == 3]
                T[:] = [new[t] for t in live]
                V[:] = [sum(1 << k for k in range(3) if frozenset((g[k], g[(k + 1) % 3])) in seen) for g in T]
                M[:] = [M[t] for t in live]
                done = False
                break
            if not done:
                break
            skip.add((a, b))
        if done:
            return


def lines_and_cells(P, T, V, M, fold):
    """visible lines: borders of cells and colors, never a loose end. Returns the cells."""
    E = _edges(T)
    for e, u in E.items():
        a, b = tuple(e)
        show = any(V[t] >> k & 1 for t, k in u) or len(u) != 2 or M[u[0][0]] != M[u[1][0]]
        if not show:  # a sharp fold is a beam, also inside a cell
            n = [_normal(P, T[t]) for t, _ in u]
            c = n[0] @ n[1] / (np.linalg.norm(n[0]) * np.linalg.norm(n[1]) + 1e-9)
            show = c < np.cos(np.radians(fold))
        for t, k in u:
            V[t] = V[t] | 1 << k if show else V[t] & ~(1 << k)
    root = human._cells(T, V)
    out = []
    for r in np.unique(root):
        border = {}
        for t in np.where(root == r)[0]:
            for k in range(3):
                if V[t] >> k & 1:
                    border[int(T[t][k])] = int(T[t][(k + 1) % 3])
        a = next(iter(border)); ring = [a]
        while border.get(ring[-1]) not in (None, a) and len(ring) <= len(border):
            ring.append(border[ring[-1]])
        out.append((ring, int(M[np.where(root == r)[0][0]])))
    return out


def outward(P, T, V):
    vol = sum(np.dot(P[a], np.cross(P[b], P[c])) for a, b, c in T)
    if vol < 0:
        T[:] = [[a, c, b] for a, b, c in T]
        V[:] = [(4 if v & 1 else 0) | (v & 2) | (1 if v & 4 else 0) for v in V]


def check(d):
    """what must hold for a head that can be built (used by the tests and the page)"""
    P, T = d.pts, [t[:3] for t in d.tris]
    E = _edges(T)
    part = {i: i for f in T for i in f}

    def r(i):
        while part[i] != i:
            i = part[i]
        return i
    for a, b, c in T:
        part[r(a)] = r(b); part[r(b)] = r(c)
    seen = {e for e, u in E.items() if any(d.tris[t][3] >> k & 1 for t, k in u)}
    L = np.array([np.linalg.norm(P[a] - P[b]) for a, b in map(tuple, seen)])
    inner = d.profile[d.contour:]
    net = Net(P, [list(f) for f in T], [t[3] for t in d.tris], d.mats)
    tips = len({i for f in T for i in f if P[i][0] > 0})
    # exits of one row: is the tip joined to its neighbours of that row by horizontal lines?
    level = {i: 0 for f in T for i in f if P[i][0] > 0}
    for e in seen:
        a, b = tuple(e)
        if P[a][2] == P[b][2]:
            for i in (a, b):
                if i in level:
                    level[i] += 1
    big = max(len(c[0]) for c in d.cells)
    miss, far = net.missing(), net.missing(wide=np.tan(np.radians(72)))
    return dict(off=sum(not crossing(y, z, d.profile) for y, z, x in d.exits), level=round(float(np.mean([v > 1 for v in level.values()])), 3), sides=big, joined=round(1 - len(miss) / tips, 3), alone=len(far), slanted=sum(a != c and b != e for a, b, c, e in inner), inner=len(inner),
                loose=sum(not on_a_line((y, z), d.profile[:d.contour], inner) for y, z, x in d.exits), open=sum(1 for e, u in E.items() if len(u) != 2 and not all(P[i][0] == 0 for i in e)),
                seam=sum(1 for e, u in E.items() if len(u) == 2 and all(P[i][0] == 0 for i in e)),
                parts=len({r(i) for i in part}), flat=int(sum(np.linalg.norm(_normal(P, f)) < 4 for f in T)),
                short=int((L < MIN_GAP).sum()), shortest=float(L.min()), lines=len(L),
                cells=len(d.cells), quads=float(np.mean([len(c[0]) == 4 for c in d.cells])),
                tris=len(T), exits=len(d.exits), rows=len(np.unique(P[:, 2])), cols=len(np.unique(P[:, 1])))


# ---------------------------------------------------------------- main
def build_draft(V, F, st=None, skin=None, notes=None):
    from .load_model import surface_samples
    st, notes = st or Settings(), notes if notes is not None else []
    H = float(V[:, 2].max())
    P, f, b = surface_samples(V, F, 900000)
    keep = P[:, 0] * st.side >= 0
    P, f, b = P[keep] * [st.side, 1, 1], f[keep], b[keep]
    if len(P) < 1000:
        raise ValueError("That half of the model is empty.")
    colored = skin is not None and (len(skin.images) > 0 or np.ptp(skin.rgb, axis=0).max() > 0.02)
    rgb = skin.sample(f, b) if skin is not None else None
    marks = human.looks_human(P, H) if st.kind == "auto" else human.landmarks(P, H) if st.kind == "human" else None
    if st.kind == "human" and marks is None:
        t = human.template()
        marks = human.landmarks(human.dense(t[0], t[1]), t[0][:, 2].max())
        notes.append("No clear nose was found, so the face features sit at their usual heights.")
    made = None
    if marks:
        try:
            made = face.fit(P, H, marks, rgb if colored else None)
        except Exception:  # a face that cannot be read is built like a mask
            made = None
        if made is None or not whole(made):
            made = None
            notes.append("The face could not be read, so it was built like a mask.")
    if made:
        kind = "human"
        W, T, vis, mat, pal, bottom = made
        T, vis, mat = T.tolist(), vis.tolist(), mat.tolist()
        P2 = close_bottom(W, T, vis, mat, bottom)
        straighten(P2, fixed_z=True, reach_y=2.0)
    else:
        kind = "other"
        y0, y1 = P[:, 1].min(), P[:, 1].max()
        sf = Surface(P, [0, (y0 + y1) / 2, 0.5 * H], rgb if colored else None)
        inside = np.linalg.norm(P - sf.c, axis=1) < 0.72 * sf.look(sf.R, *sf.angles(P))
        if inside.mean() > 0.08:
            notes.append("This model is not one compact head (legs, open parts or several figures), "
                         "so parts of it are simplified a lot. A model of only the head works best.")
        g = general.Shell(P, H, max(st.cell, MIN_GAP + 1), rgb if colored else None, sf)
        P2, T, vis, mat, bottom = g.result()
        T, vis, mat = T.tolist(), vis.tolist(), mat.tolist()
        P2 = close_bottom(P2, T, vis, mat, bottom)
        if g.pal is None or len(g.pal) < 2:
            plain = rgb.mean(0) if g.pal is None and rgb is not None else g.pal[0] if g.pal is not None else None
            one = tuple(int(v) for v in plain) if plain is not None and (g.pal is not None or np.ptp(plain) > 12) else SHELL_RGB
            pal = [("shell", one), ("hollow", tuple(int(0.3 * v) for v in one)), ("eye", (245, 245, 245)), ("mask", (104, 112, 120)), ("plate", (136, 145, 154)), ("shade", (56, 61, 68))]
        else:
            pal = [("color%d" % (k + 1), tuple(int(v) for v in np.clip(c, 0, 255))) for k, c in enumerate(g.pal)]
        P2[:, 1] -= P2[:, 1].min()
        P2[:, 2] -= P2[:, 2].min()
        straighten(P2, fixed_z=True, reach_y=1.2)
    outward(P2, T, vis)
    if kind == "human" or g.mask is None:  # the plates of a mask have their depth already
        P2 = relief.carve(P2, T, vis, mat, [n for n, _ in pal], kind)
    P2[:, 1] -= P2[:, 1].min()
    P2[:] = np.round(P2)
    gap = MIN_GAP if kind == "other" else 4.0 * min(1.0, H / 223.0)
    collapse_short(P2, T, vis, mat, gap)
    used = sorted({i for f in T for i in f})
    new = {o: n for n, o in enumerate(used)}
    P2 = P2[used] + 0.0
    T = [[new[i] for i in f] for f in T]
    s = Thin(P2, T, vis, mat, [n for n, _ in pal])
    s.run()
    Net(P2, s.T, s.V, s.M).unfold()
    q = Squares(s, P2, s.T, s.M, 500)  # squares first, so the tips that belong together stand above each other
    q.run()
    q.line_up()
    s.take(*q.result())
    base = Base(s)
    edge, inner = base.build()
    T, vis, mat = s.T, s.V, s.M
    collapse_short(P2, T, vis, mat, gap, seam=False)  # the base may have brought two tips together
    used = sorted({i for f in T for i in f})
    new = {o: n for n, o in enumerate(used)}
    P2, T = P2[used], [[new[i] for i in f] for f in T]
    Net(P2, T, vis, mat).unfold()
    T, vis, mat = Squares(s, P2, T, mat).run()  # every exit has its place: now which tips are joined
    cells = lines_and_cells(P2, T, vis, mat, 180)
    prof = [tuple(round(float(v), 1) for v in l) for l in edge + inner]
    exits = sorted({(int(p[1]), int(p[2])): int(p[0]) for p in sorted(P2.tolist()) if p[0] > 0}.items())
    d = Draft(raw_section=mid_section(V, F, st.side), pts=P2, tris=[(*f, v) for f, v in zip(T, vis)], mats=mat,
              palette=pal, cells=cells, exits=[(y, z, x) for (y, z), x in exits], profile=prof, contour=len(edge), kind=kind, notes=notes)
    return d
