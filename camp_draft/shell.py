"""Draft shell by the presentation steps: profile -> simplify -> verticals/horizontals
-> exits to the model surface -> shell of cells (quads etc.) split into triangles
with hidden helper diagonals.

All lengths are cm. Profile plane is x = 0, (y, z) = (depth from the front, height).
"""
from dataclasses import dataclass, field
import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import linemerge, polygonize, unary_union

MIN_GAP = 6.0  # presentation: lines at least 6 cm apart


@dataclass
class Settings:
    face_zone: float = 0.30      # front part of the depth that gets small bricks
    face_step: float = 10.0      # vertical spacing in the face zone
    back_step: float = 25.0      # vertical spacing behind the face zone
    row_step: float = 14.0      # horizontal spacing (every 2nd row stops at the face zone)
    simplify: float = 3.0        # profile simplification tolerance
    snap: float = 3.0            # snap outline corners onto a grid line closer than this
    sliver: float = 3.0          # merge cells thinner than this into a neighbour
    side: int = 1                # +1: take exits on the +x half, -1: on the -x half


@dataclass
class Draft:
    raw_section: list            # list of (y,z) segment pairs of the raw mid-plane cut
    outline: Polygon             # simplified profile
    ys: list                     # vertical line positions
    zs: list                     # horizontal line positions
    face_y: float
    pts: np.ndarray              # half-shell points (x, y, z), int cm
    tris: list                   # (a, b, c, visbits) CCW in (y,z) -> normal +x
    cells: list                  # list of point-id rings
    exits: list                  # (y, z, x)
    profile: list                # (y1, z1, y2, z2) cell borders at x = 0
    notes: list = field(default_factory=list)


# ---------------------------------------------------------------- profile
def mid_section(V, F, side=1):
    mesh = trimesh.Trimesh(V, F, process=False)
    # cut a hair off x=0: models built by mirroring have a seam of vertices exactly at x=0,
    # where a cut at exactly 0 is degenerate
    segs = trimesh.intersections.mesh_plane(mesh, plane_normal=[1, 0, 0],
                                            plane_origin=[0.05 * side, 0, 0])
    if len(segs) == 0:
        raise ValueError("The middle plane x=0 does not cut the model – check orientation / mid-plane shift.")
    return np.asarray(segs)[:, :, 1:]  # (n, 2, [y, z])


def profile_polygon(segs, notes):
    """Outer outline of the middle cut. Open ends (an open neck, gaps in the mesh) are
    joined to the nearest other open end by a straight line; holes inside (mouth
    interior, eye sockets) are filled."""
    q = np.round(segs, 2)
    lines = [LineString(s) for s in q if not np.allclose(s[0], s[1])]
    work = linemerge(unary_union(lines))
    parts = list(getattr(work, "geoms", [work]))
    ends = {}
    for g in parts:
        if g.is_closed:
            continue
        for p in (g.coords[0], g.coords[-1]):
            k = (round(p[0], 2), round(p[1], 2))
            ends[k] = ends.get(k, 0) + 1
    loose = [np.array(k) for k, n in ends.items() if n == 1]
    joins = []
    while len(loose) > 1:
        L = np.array(loose)
        D = np.linalg.norm(L[:, None] - L[None], axis=2) + np.eye(len(L)) * 1e9
        i, j = np.unravel_index(np.argmin(D), D.shape)
        joins.append(LineString([loose[i], loose[j]]))
        loose = [p for k, p in enumerate(loose) if k not in (i, j)]
    if joins:
        longest = max(j.length for j in joins)
        if longest > 5:
            notes.append("The middle cut was open (open neck or gaps); %d gap(s) were closed with "
                         "straight lines, the longest %d cm." % (len(joins), round(longest)))
    faces = list(polygonize(unary_union(lines + joins)))
    if not faces:
        raise ValueError("Could not make a closed profile from the middle cut.")
    poly = unary_union(faces)
    parts = sorted(getattr(poly, "geoms", [poly]), key=lambda g: g.area, reverse=True)
    if len(parts) > 1 and parts[1].area > 0.05 * parts[0].area:
        notes.append("The middle cut has %d separate pieces – only the biggest one is used." % len(parts))
    return Polygon(parts[0].exterior)


def side_silhouette(V, F):
    """Outline of the whole model seen from the side (all triangles projected on the
    y-z plane). Used when parts of the model (a jaw, a body part off the middle) do not
    cross the middle plane and would be lost from the middle cut."""
    T = V[np.asarray(F)][:, :, 1:]                       # (n, 3, [y, z])
    a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])  # 2D cross product (newer numpy refuses np.cross in 2D)
    T = T[area > 1e-6]
    rings = np.concatenate([T, T[:, :1]], axis=1)
    shape = shapely.union_all(shapely.polygons(rings)).buffer(1.0).buffer(-1.0)
    parts = sorted(getattr(shape, "geoms", [shape]), key=lambda g: g.area, reverse=True)
    return Polygon(parts[0].exterior)


def covers_model(poly, V, frac=0.9):
    y0, z0, y1, z1 = poly.bounds
    span = V.max(0) - V.min(0)
    return (y1 - y0) >= frac * span[1] and (z1 - z0) >= frac * span[2]


def grid_positions(poly, st):
    y0, z0, y1, z1 = poly.bounds
    fs, bs, rs = max(st.face_step, MIN_GAP), max(st.back_step, MIN_GAP), max(st.row_step, MIN_GAP)
    face_y = round(y0 + st.face_zone * (y1 - y0))
    ys, y = [], y0 + fs
    while y < face_y - MIN_GAP + 1e-6:
        ys.append(round(y)); y += fs
    y = face_y
    while y < y1 - MIN_GAP:
        ys.append(round(y)); y += bs
    zs, z = [], z0 + rs
    while z < z1 - MIN_GAP:
        zs.append(round(z)); z += rs
    return sorted(set(ys)), sorted(set(zs)), face_y


def snap_outline(poly, ys, zs, snap):
    def sn(v, grid):
        if not grid:
            return v
        g = min(grid, key=lambda t: abs(t - v))
        return g if abs(g - v) <= snap else v
    c = [(sn(y, ys), sn(z, zs)) for y, z in poly.exterior.coords]
    p = shapely.make_valid(Polygon(c))
    if p.geom_type != "Polygon":
        p = max((g for g in getattr(p, "geoms", [p]) if g.geom_type == "Polygon"), key=lambda g: g.area)
    return Polygon(p.exterior)


# ---------------------------------------------------------------- cells
def make_cells(poly, ys, zs, face_y):
    y0, z0, y1, z1 = poly.bounds
    lines = [LineString([(y, z0 - 10), (y, z1 + 10)]) for y in ys]
    for i, z in enumerate(zs):
        # every 2nd horizontal only runs through the face zone -> bigger bricks at the back
        end = y1 + 10 if (i % 2 == 0 or face_y >= y1) else face_y
        lines.append(LineString([(y0 - 10, z), (end, z)]))
    clipped = [l.intersection(poly) for l in lines]
    work = unary_union([poly.exterior] + [g for g in clipped if not g.is_empty])
    work = shapely.set_precision(work, 1.0)  # whole cm, keeps topology
    cells = [c for c in polygonize(work) if c.area > 0 and poly.contains(c.representative_point())]
    return cells


def merge_slivers(cells, thick):
    cells = list(cells)
    changed = True
    while changed:
        changed = False
        for i, c in enumerate(cells):
            if 2 * c.area / c.length >= thick:
                continue
            best, bl = None, 0.0
            for j, d in enumerate(cells):
                if j == i:
                    continue
                L = c.boundary.intersection(d.boundary).length
                if L > bl:
                    best, bl = j, L
            if best is None:
                continue
            u = unary_union([c, cells[best]])
            if u.geom_type != "Polygon":
                continue
            u = Polygon(u.exterior)
            cells = [x for k, x in enumerate(cells) if k not in (i, best)] + [u]
            changed = True
            break
    return cells


def cell_rings(cells):
    """Int-coordinate rings (CCW) with every shared node inserted (no T-junctions)."""
    rings = []
    for c in cells:
        r = [(int(round(y)), int(round(z))) for y, z in shapely.orient_polygons(c).exterior.coords[:-1]]
        rr = [p for k, p in enumerate(r) if p != r[k - 1]]
        rings.append(rr)
    nodes = sorted({p for r in rings for p in r})
    N = np.array(nodes)
    out = []
    for r in rings:
        full = []
        for k in range(len(r)):
            a, b = np.array(r[k]), np.array(r[(k + 1) % len(r)])
            full.append(tuple(a))
            d = b - a
            cr = d[0] * (N[:, 1] - a[1]) - d[1] * (N[:, 0] - a[0])
            t = ((N - a) @ d) / max(d @ d, 1)
            on = (cr == 0) & (t > 0) & (t < 1)
            for idx in np.argsort(t[on]):
                full.append(tuple(N[on][idx]))
        full = [(int(y), int(z)) for y, z in full]
        if len(full) >= 3:
            out.append(full)
    return out


# ---------------------------------------------------------------- exits
def ray_x(V, F, qyz, side):
    """Outermost hit of rays from (0, y, z) along side*x. nan where nothing is hit."""
    T = V[F]
    T = T[(T[:, :, 0] * side).max(1) > 0]
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    ymin, ymax = T[:, :, 1].min(1), T[:, :, 1].max(1)
    zmin, zmax = T[:, :, 2].min(1), T[:, :, 2].max(1)
    out = np.full(len(qyz), np.nan)
    for i, (qy, qz) in enumerate(qyz):
        m = (ymin <= qy) & (ymax >= qy) & (zmin <= qz) & (zmax >= qz)
        if not m.any():
            continue
        a, b, c = A[m], B[m], C[m]
        v0, v1 = b[:, 1:] - a[:, 1:], c[:, 1:] - a[:, 1:]
        v2 = np.array([qy, qz]) - a[:, 1:]
        d = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        ok = np.abs(d) > 1e-12
        d = np.where(ok, d, 1)
        u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / d
        v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / d
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        if not hit.any():
            continue
        x = (a[:, 0] + u * (b[:, 0] - a[:, 0]) + v * (c[:, 0] - a[:, 0]))[hit] * side
        x = x[x > 0]
        if len(x):
            out[i] = x.max()
    return out


# ---------------------------------------------------------------- main
def build_draft(V, F, st: Settings = Settings()):
    notes = []
    segs = mid_section(V, F, st.side)
    raw = profile_polygon(segs, notes)
    if not covers_model(raw, V):
        # e.g. a skull whose jaw only touches the middle at the chin: the middle cut
        # misses whole parts, so use the side outline of the whole model instead
        sil = side_silhouette(V, F)
        if sil.area > raw.area:
            notes.append("Parts of the model do not cross the middle plane (for example a separate "
                         "jaw), so the profile is the side outline of the whole model.")
            raw = sil
    poly = raw.simplify(st.simplify, preserve_topology=True)
    ys, zs, face_y = grid_positions(poly, st)
    poly = snap_outline(poly, ys, zs, st.snap)
    cells = make_cells(poly, ys, zs, face_y)
    cells = merge_slivers(cells, st.sliver)
    rings = cell_rings(cells)

    nodes = sorted({p for r in rings for p in r})
    nid = {p: i for i, p in enumerate(nodes)}
    region = unary_union([Polygon(r) for r in rings])
    region = Polygon(region.exterior) if region.geom_type == "Polygon" else region.convex_hull
    on_outline = np.array([region.exterior.distance(Point(p)) < 0.6 for p in nodes])

    qyz = np.array(nodes, dtype=float)
    xs = np.zeros(len(nodes))
    inner = ~on_outline
    hits = ray_x(V, F, qyz[inner], st.side)
    xi = xs[inner]
    good = ~np.isnan(hits)
    if not good.any():
        raise ValueError("No exit reached the model surface – check the orientation and the side.")
    xi[good] = hits[good]
    if (~good).any():
        notes.append("%d exits found no surface; they were filled from their neighbours." % (~good).sum())
        Q, G = qyz[inner], qyz[inner][good]
        for k in np.where(~good)[0]:
            d = np.linalg.norm(G - Q[k], axis=1)
            nn = np.argsort(d)[:4]
            w = 1 / (d[nn] + 1)
            xi[k] = (hits[good][nn] * w).sum() / w.sum()
    xs[inner] = np.maximum(np.round(xi), 1)
    pts = np.array([[xs[i], y, z] for i, (y, z) in enumerate(nodes)], dtype=float)

    tris, profile_edges = [], set()
    for r in rings:
        ids = [nid[p] for p in r]
        ring_pairs = {tuple(sorted((ids[k], ids[(k + 1) % len(ids)]))) for k in range(len(ids))}
        profile_edges |= ring_pairs
        if len(ids) == 3:
            tri_ids = [ids]
        else:
            g = shapely.constrained_delaunay_triangles(Polygon(r))
            tri_ids = []
            for t in g.geoms:
                c = [(int(round(y)), int(round(z))) for y, z in t.exterior.coords[:-1]]
                if all(p in nid for p in c):
                    tri_ids.append([nid[p] for p in c])
        for a, b, c in tri_ids:
            (ay, az), (by, bz), (cy, cz) = nodes[a], nodes[b], nodes[c]
            cr = (by - ay) * (cz - az) - (bz - az) * (cy - ay)
            if cr == 0:
                continue
            if cr < 0:
                b, c = c, b
            vis = 0
            for bit, (i, j) in enumerate([(a, b), (b, c), (c, a)]):
                if tuple(sorted((i, j))) in ring_pairs:
                    vis |= 1 << bit
            tris.append((a, b, c, vis))

    exits = [(y, z, int(xs[i])) for i, (y, z) in enumerate(nodes) if inner[i]]
    profile = [(nodes[a][0], nodes[a][1], nodes[b][0], nodes[b][1]) for a, b in sorted(profile_edges)]
    return Draft(raw_section=segs, outline=poly, ys=ys, zs=zs, face_y=face_y, pts=pts,
                 tris=tris, cells=[[nid[p] for p in r] for r in rings], exits=exits,
                 profile=profile, notes=notes)
