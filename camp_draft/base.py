"""The base that is built first: the contour of the middle plane, filled with ONLY horizontal
and vertical lines (partial lines allowed), and exits that all start on one of those lines.

The shell is already finished here. Its nodes only shift a little, along the surface, so that
every exit sits on a line; the shape of the head stays the same."""
import numpy as np
from shapely.geometry import LineString, Point, Polygon

GAP = 6      # cm between parallel lines that run next to each other
REACH = 3.0  # cm a node may shift to get onto a line
SINK = 1.3   # cm it may leave the old surface by doing so


def contour(P, T):
    """closed polygon of the shell's nodes on the middle plane, as node ids"""
    n = {}
    for f in T:
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            if P[a][0] == 0 and P[b][0] == 0:
                e = frozenset((a, b))
                n[e] = n.get(e, 0) + 1
    nb = {}
    for e, c in n.items():
        if c == 1:
            a, b = tuple(e)
            nb.setdefault(a, []).append(b)
            nb.setdefault(b, []).append(a)
    best = []
    left = set(nb)
    while left:
        a = left.pop()
        ring, prev, cur = [a], None, a
        while True:
            nxt = [v for v in nb[cur] if v != prev]
            if not nxt or nxt[0] == a:
                break
            prev, cur = cur, nxt[0]
            if cur not in left:
                break
            left.discard(cur)
            ring.append(cur)
        if len(ring) > len(best):
            best = ring
    return best


def normals(P, T):
    N = np.zeros_like(P)
    for a, b, c in T:
        v = np.cross(P[b] - P[a], P[c] - P[a])
        N[[a, b, c]] += v
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)


class Base:
    def __init__(self, P, T):
        self.P, self.T = P, T
        self.ring = contour(P, T)
        poly = Polygon(P[self.ring][:, 1:])
        if not poly.is_valid:
            poly = max(getattr(poly.buffer(0), "geoms", [poly.buffer(0)]), key=lambda g: g.area)
        self.poly = poly
        self.y0, self.z0, self.y1, self.z1 = poly.bounds
        self.N = normals(P, T)
        self.lines = {"v": [], "h": []}  # [position, from, to]

    # a line at p through the inside of the contour, in the part that holds the point q
    def chord(self, kind, p, q):
        a, b = (self.z0 - 9, self.z1 + 9) if kind == "v" else (self.y0 - 9, self.y1 + 9)
        l = LineString([(p, a), (p, b)] if kind == "v" else [(a, p), (b, p)]).intersection(self.poly)
        k = 1 if kind == "v" else 0
        parts = [sorted((g.coords[0][k], g.coords[-1][k])) for g in getattr(l, "geoms", [l]) if g.geom_type == "LineString" and g.length > 2]
        if not parts:
            return None
        return min(parts, key=lambda s: max(s[0] - q, q - s[1], 0))

    def free(self, kind, p, lo, hi, skip=None):
        return all(l is skip or abs(l[0] - p) >= GAP or l[1] >= hi - 1 or l[2] <= lo + 1 for l in self.lines[kind])

    def cost(self, i, kind, p):
        """how much the shell changes when node i moves onto the line"""
        ax = 1 if kind == "v" else 2
        d = abs(self.P[i][ax] - p)
        return d, d * abs(self.N[i][ax])

    def fits(self, i, kind, p):
        d, s = self.cost(i, kind, p)
        return d <= REACH and s <= SINK

    def hugs(self, kind, p, lo, hi):
        """does the line run right beside a straight piece of the contour?"""
        k = 0 if kind == 'v' else 1
        c = list(self.poly.exterior.coords)
        for a, b in zip(c[:-1], c[1:]):
            if a[k] == b[k] and abs(a[k] - p) < GAP:
                if min(hi, max(a[1 - k], b[1 - k])) - max(lo, min(a[1 - k], b[1 - k])) > 1:
                    return True
        return False

    # ------------------------------------------------ choosing the lines
    def verticals(self, ids):
        """close together at the face, far apart behind it, where most nodes already are"""
        D = self.y1 - self.y0
        face = self.y0 + 0.3 * D
        ys = np.arange(int(np.ceil(self.y0)) + GAP, int(self.y1) - GAP + 1)
        if not len(ys):
            return
        gain = np.array([sum(self.fits(i, "v", y) for i in ids) + 0.01 for y in ys])
        for k, y in enumerate(ys):
            t = self.chord('v', float(y), (self.z0 + self.z1) / 2)
            if t is None or self.hugs('v', y, *t):
                gain[k] = -30
        near = lambda y: (8, 15) if y < face else (18, 40)
        best = {}
        for k, y in enumerate(ys):  # best chain of lines from front to back
            lo, hi = near(y)
            c = [(0.0, None)] if y - self.y0 <= hi else []
            c += [(best[j][0], j) for j in range(k) if j in best and lo <= y - ys[j] <= hi]
            if c:
                g, j = max(c, key=lambda t: t[0])
                best[k] = (g + gain[k], j)
        ends = [k for k in best if self.y1 - ys[k] <= 40] or list(best)
        k = max(ends, key=lambda k: best[k][0])
        while k is not None:
            y = float(ys[k])
            s = self.chord("v", y, (self.z0 + self.z1) / 2)
            if s:
                self.lines["v"].append([y, *s])
            k = best[k][1]

    def horizontals(self, ids):
        H = self.z1 - self.z0
        on = {i for i in ids if any(self.fits(i, "v", l[0]) and l[1] - 1 <= self.P[i][2] <= l[2] + 1 for l in self.lines["v"])}
        left = set(ids)
        while left:
            c = []
            for z in range(int(np.ceil(self.z0)) + GAP, int(self.z1) - GAP + 1):
                m = [i for i in left if self.fits(i, "h", z)]
                if m and self.free("h", z, self.y0, self.y1) and not self.hugs("h", z, self.y0, self.y1):
                    c.append((sum(1.0 if i not in on else 0.6 for i in m) - 0.15 * np.mean([self.cost(i, "h", z)[1] for i in m]), z, m))
            if not c:
                break
            g, z, m = max(c, key=lambda t: t[0])
            if g < 1.0 and len(self.lines["h"]) >= 6:
                break
            y = self.P[m][:, 1]
            s = self.chord("h", z, float(np.median(y)))
            left -= set(m)
            if s:
                self.lines["h"].append([float(z), *s])
        # no empty band higher than a tall cell
        for a, b in zip(*(lambda q: (q[:-1], q[1:]))(sorted([self.z0, self.z1] + [l[0] for l in self.lines["h"]]))):
            if b - a > 0.2 * H:
                z = float(round((a + b) / 2)); s = self.chord("h", z, (self.y0 + self.y1) / 2)
                if s:
                    self.lines["h"].append([z, *s])

    def settle(self, ids):
        """every exit onto a line: the nearest one, or a short new one between two others"""
        off = []
        for i in ids:
            y, z = self.P[i][1:]
            c = []
            for kind, p, q in (("v", y, z), ("h", z, y)):
                for l in self.lines[kind]:
                    d, s = self.cost(i, kind, l[0])
                    if l[1] - .5 <= q <= l[2] + .5 and d <= REACH:
                        c.append((s + 0.05 * d, kind, l[0]))
            good = [t for t in c if t[0] <= SINK]
            if good:
                _, kind, p = min(good)
            else:
                kind = p = None
                for k, a, q in (("v", y, z), ("h", z, y)):
                    s = self.chord(k, a, q)
                    if s is None or not s[0] - .5 <= q <= s[1] + .5:
                        continue
                    o = [l[0] for l in self.lines["h" if k == "v" else "v"] if l[1] - .5 <= a <= l[2] + .5 and s[0] <= l[0] <= s[1]]
                    lo = max([t for t in o if t <= q + .01] + [s[0]]); hi = min([t for t in o if t > q + .01] + [s[1]])
                    if self.free(k, a, lo, hi) and hi - lo > 2 and not self.hugs(k, a, lo, hi):
                        kind, p = k, float(a)
                        self.lines[k].append([p, lo, hi])
                        break
                if kind is None and c:
                    _, kind, p = min(c)
                if kind is None:
                    off.append(i)
                    continue
            self.P[i][1 if kind == "v" else 2] = p
        return off

    def trim(self, ids):
        """in areas without exits a line stops at the last crossing it needs"""
        D, H = self.y1 - self.y0, self.z1 - self.z0
        for kind in ("h", "v"):
            other = "v" if kind == "h" else "h"
            ax, q = (2, 1) if kind == "h" else (1, 2)
            for l in self.lines[kind]:
                mine = [self.P[i][q] for i in ids if abs(self.P[i][ax] - l[0]) < .01 and l[1] - .5 <= self.P[i][q] <= l[2] + .5]
                if not mine:
                    continue
                room = 0.22 * (D if kind == "h" else H)
                x = [o[0] for o in self.lines[other] if o[1] - .01 <= l[0] <= o[2] + .01]
                lo = [t for t in x if l[1] < t <= min(mine) + .01]
                hi = [t for t in x if max(mine) - .01 <= t < l[2]]
                if lo and min(mine) - l[1] > room:
                    l[1] = max(lo)
                if hi and l[2] - max(mine) > room:
                    l[2] = min(hi)
        # ends that lost the line they stopped at run on to the next one (or the contour)
        for _ in range(4):
            for kind in ("h", "v"):
                other = "v" if kind == "h" else "h"
                for l in self.lines[kind]:
                    s = self.chord(kind, l[0], (l[1] + l[2]) / 2)
                    x = [o[0] for o in self.lines[other] if o[1] - .01 <= l[0] <= o[2] + .01]
                    l[1] = max([t for t in x + [s[0]] if t <= l[1] + .01], default=s[0])
                    l[2] = min([t for t in x + [s[1]] if t >= l[2] - .01], default=s[1])

    def build(self):
        inside = self.poly.buffer(0.6)
        every = sorted({int(i) for f in self.T for i in f if self.P[i][0] > 0})
        ids = [i for i in every if inside.contains(Point(self.P[i][1:]))]
        self.verticals(ids)
        self.horizontals(ids)
        off = self.settle(ids)
        self.trim([i for i in ids if i not in off])
        arms = self.arms([i for i in every if i not in ids])
        edge = [(*self.P[a][1:], *self.P[b][1:]) for a, b in zip(self.ring, self.ring[1:] + self.ring[:1])]
        inner = [(l[0], l[1], l[0], l[2]) for l in self.lines["v"]] + [(l[1], l[0], l[2], l[0]) for l in self.lines["h"]]
        return edge, inner + arms

    def arms(self, ids):
        """parts that reach past the contour (the edge of a hood, a cheek guard): the straight
        line simply runs on, out of the contour, up to the exit"""
        got = {}
        for i in ids:
            y, z = self.P[i][1:]
            c = []
            for kind, p, q in (("h", z, y), ("v", y, z)):
                for t in [l[0] for l in self.lines[kind]] + [float(round(p))]:
                    if abs(t - p) > REACH:
                        continue
                    s = self.chord(kind, t, q)
                    if s:
                        a = s[0] if q < s[0] else s[1]
                        c.append((abs(a - q) + 4 * abs(t - p), kind, t, a, q))
            if not c:  # diagonal corner: go to the nearest point of the contour, straight in two steps
                n = self.poly.exterior.interpolate(self.poly.exterior.project(Point(y, z)))
                got["v", float(y), n.y] = [min(n.y, z), max(n.y, z)]
                got["h", float(n.y), y] = [min(n.x, y), max(n.x, y)]
                continue
            _, kind, t, a, q = min(c)
            self.P[i][2 if kind == "h" else 1] = t
            k = (kind, t, a)
            lo, hi = got.get(k, [a, a])
            got[k] = [min(lo, q), max(hi, q)]
        return [(a, p, b, p) if kind == "h" else (p, a, p, b) for (kind, p, _), (a, b) in got.items()]


def on_a_line(p, edge, inner, tol=0.6):
    q = Point(p)
    return any(LineString([(a, b), (c, d)]).distance(q) <= tol for a, b, c, d in list(inner) + list(edge))
