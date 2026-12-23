"""The base that is built first: the profile on the middle plane.

* Every row of exits is one horizontal line. It runs as far as there are exits on it and ends at an
  upright line, after at least two of them; only a few rows go from the face to the back of the
  head, where there are no details. A few upright lines run from bottom to top.
* The outline is only a connector between the ends of those lines: each of its corners is the end
  of a horizontal or an upright line, and an upright never ends in the middle of a slanted piece.
  So behind every slanted piece there is a right-angled triangle, or a four-sided piece between
  two parallel lines, and nothing hangs in the air.

The shell is already finished here. Only corners of the outline shift a little to the front or
the back, until the uprights end at them; an exit moves only when it would just stick out."""
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon

GAP = 6             # cm between parallel lines
NEAR, FAR = 18, 46  # cm between uprights
MOVE = 16           # cm a corner of the outline may shift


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


class Base:
    def __init__(self, P, T):
        self.P, self.T = P, T
        self.ring = contour(P, T)
        self.y = P[self.ring, 1].astype(float)
        self.z = P[self.ring, 2].astype(float)
        self.low, self.high = self.z.min(), self.z.max()
        self.k = (self.high - self.low) / 223.0  # everything grows with the head
        self.gap = GAP * min(1.0, self.k)
        self.move, self.bend = MOVE * self.k, 0.5
        self.old = LineString([*zip(self.y, self.z), (self.y[0], self.z[0])])
        # triangles at every corner of the outline, to see that none of them folds over
        used = {int(i) for f in T for i in f if P[i][0] > 0}
        self.row = [np.array([P[i][1] for i in used if P[i][2] == z] or [np.nan]) for z in self.z]
        # where the rows of the face end: an upright right behind them lets them stop there
        back = {z for y, z in zip(self.y, self.z) if y > (self.y.min() + self.y.max()) / 2}
        rows = {}
        for i in used:
            if P[i][2] not in back:
                rows[P[i][2]] = max(rows.get(P[i][2], 0), P[i][1])
        self.ends = np.array(list(rows.values()) or [np.nan])
        self.at = [[f for f in T if i in f] for i in self.ring]

    def hit(self, ys, y):
        """slanted pieces of the outline that an upright at y meets between their two ends"""
        a, b = ys, np.roll(ys, -1)
        return [int(k) for k in np.where((np.minimum(a, b) < y - .01) & (np.maximum(a, b) > y + .01) & (self.z != np.roll(self.z, -1)))[0]]

    def beside(self, ys, y):
        """does the upright run right beside an upright piece of the outline?"""
        a, b = ys, np.roll(ys, -1)
        return bool(np.any((a == b) & (np.abs(a - y) > .01) & (np.abs(a - y) < self.gap) & (np.abs(self.z - np.roll(self.z, -1)) > 1)))

    def loss(self, ys, k, y):
        """how much the outline changes when corner k moves to y; None when the shell would fold"""
        d = abs(y - self.P[self.ring[k]][1])
        if d > self.move:
            return None
        i, P = self.ring[k], self.P
        for f in self.at[k]:
            q = P[list(f)].astype(float)
            n0 = np.cross(q[1] - q[0], q[2] - q[0])
            q[list(f).index(i), 1] = y
            n1 = np.cross(q[1] - q[0], q[2] - q[0])
            if n1 @ n0 < self.bend * np.linalg.norm(n0) * np.linalg.norm(n1) or np.linalg.norm(n1) < 12 * min(1, self.k):
                return None
        new = ys.copy()
        new[k] = y
        r = [(k - 1) % len(ys), k, (k + 1) % len(ys)]
        line = LineString([(new[j], self.z[j]) for j in r])
        if line.length < 1 or min(np.hypot(new[r[1]] - new[j], self.z[r[1]] - self.z[j]) for j in (r[0], r[2])) < 4 * min(1, self.k):
            return None
        # no exit of this row may be left outside, on a beam in the air
        y0, e = self.y[k], self.row[k]
        out = 0.0
        if np.isfinite(e).all():
            if y0 >= np.max(e) - 1:
                out = max(0.0, np.max(e) - y)
            elif y0 <= np.min(e) + 1:
                out = max(0.0, y - np.min(e))
        if out > 8 * self.k:
            return None
        return 3 * out ** 2 + self.old.distance(Point(y, self.z[k])) ** 2 + line.distance(Point(P[i][1], self.z[k])) ** 2 + 0.02 * d

    def place(self, ys, done, y):
        """every way to let an upright at y end at corners of the outline: (corners, cost)"""
        out, todo = [], [(ys, 0.0, frozenset())]
        while todo:
            q, c, moved = todo.pop()
            bad = self.hit(q, y)
            if not bad:
                if not self.beside(q, y) and not any(self.hit(q, v) or self.beside(q, v) for v in done):
                    out.append((q, c))
                continue
            if len(moved) >= 6:
                continue
            for k in (bad[0], (bad[0] + 1) % len(q)):
                if k in moved or any(abs(q[k] - v) < .01 for v in done):
                    continue
                e = self.loss(q, k, y)
                if e is not None:
                    n = q.copy()
                    n[k] = y
                    todo.append((n, c + e, moved | {k}))
        return sorted(out, key=lambda t: t[1])[:3]

    def uprights(self):
        """first with small shifts of the outline; when that is not possible, with larger ones"""
        for move, bend, far, tight in ((MOVE, .5, FAR, True), (24, .3, FAR + 8, True), (34, .1, 70, True), (34, .1, 90, False)):
            self.move, self.bend = move * self.k, bend
            v, ys = self.search(NEAR * self.k, far * self.k, tight)
            if v and Polygon(list(zip(ys, self.z))).is_valid:
                return v, ys
        return (), self.y

    def search(self, NEAR, FAR, tight):
        """from the face to the back, 18 to 46 cm apart, with the least change of the outline"""
        y0, y1 = self.y.min(), self.y.max()
        tops = [k for k in range(len(self.y)) if self.z[k] in (self.low, self.high)]
        lone = [k for k in tops if self.z[k - 1] != self.z[k] and self.z[(k + 1) % len(self.y)] != self.z[k]]
        states, best = [(0.0, (), self.y)], []
        while states:
            nxt = []
            for c, v, ys in states:
                last = v[-1] if v else None
                if last is not None and (y1 - last <= FAR or not tight) and (not tight or len(v) > 1) and all(any(abs(ys[k] - u) < .01 for u in v) for k in lone):
                    best.append((c, v, ys))
                lo, hi = (y0 + 8 * self.k, y0 + (32 if tight else 90) * self.k) if last is None else (last + NEAR, last + FAR)
                for y in np.arange(np.ceil(lo), min(hi, y1 - self.gap) + .5):
                    over = self.ends[(self.ends > (last if last is not None else -1) + .6) & (self.ends <= y + .6)]
                    run = 0.1 * np.sum(y - over) / self.k if last is not None else 0.0
                    for q, e in self.place(ys, v, y):
                        e += run
                        gap = 0 if last is None else y - last
                        nxt.append((c + e + (0.02 * (gap / self.k - 30) ** 2 if gap else 0), v + (float(y),), q))
            nxt.sort(key=lambda t: t[0])
            seen, states = {}, []
            for q in nxt:  # a few of the best for every place of the last upright
                n = seen.get(q[1][-1], 0)
                if n < 4 and len(states) < 90:
                    seen[q[1][-1]] = n + 1
                    states.append(q)
        if not best:
            return (), self.y
        c, v, ys = min(best, key=lambda t: t[0] + (0 if tight else 400 * (y1 - t[1][-1]) / FAR))
        return v, ys

    def through(self, poly, kind, p):
        """the whole line at p, from outline to outline"""
        k = 1 if kind == "v" else 0
        a, b = poly.bounds[k] - 9, poly.bounds[k + 2] + 9
        l = LineString([(p, a), (p, b)] if kind == "v" else [(a, p), (b, p)])
        l = l.intersection(poly)
        l = MultiLineString([g for g in getattr(l, "geoms", [l]) if g.geom_type == "LineString" and not g.is_empty]).difference(poly.exterior)
        s = sorted(sorted((g.coords[0][k], g.coords[-1][k])) for g in getattr(l, "geoms", [l]) if g.geom_type == "LineString" and g.length > .5)
        out = []
        for a, b in s:
            if out and a - out[-1][1] < .01:
                out[-1][1] = b
            else:
                out.append([a, b])
        return [(p, a, p, b) if kind == "v" else (a, p, b, p) for a, b in out]

    def cut(self, lines, z, v, used):
        """a row goes on as long as it has exits; behind them it ends at the next upright. It always
        holds on to two uprights, and it runs from side to side when the outline needs its far end."""
        eps = .6
        exits = [self.P[i][1] for i in used if self.P[i][2] == z and self.P[i][0] > 0]
        corner = [self.P[i][1] for i in self.ring if self.P[i][2] == z]
        out = []
        for a, _, b, _ in lines:
            stop = [u for u in v if a - eps < u < b - eps]
            need = [y for y in exits + corner if a - eps <= y <= b + eps]
            if not need:
                continue
            end = [u for k, u in enumerate(stop) if k >= 1 and u >= max(need) - eps]
            out.append((a, z, end[0] if end else b, z))
        return out

    def build(self):
        v, ys = self.uprights()
        self.P[self.ring, 1] = ys
        poly = Polygon(list(zip(ys, self.z)))
        if not poly.is_valid:
            poly = max(getattr(poly.buffer(0), "geoms", [poly.buffer(0)]), key=lambda g: g.area)
        used = {int(i) for f in self.T for i in f}
        inner = []
        for z in sorted({float(self.P[i][2]) for i in used} - {self.low, self.high}):
            inner += self.cut(self.through(poly, "h", z), z, v, used)
        for y in v:
            inner += self.through(poly, "v", y)
        edge = [(*self.P[a][1:], *self.P[b][1:]) for a, b in zip(self.ring, self.ring[1:] + self.ring[:1])]
        # parts that reach past the outline (the edge of a hood): their row simply runs on to the exit
        near, arms = poly.buffer(0.6), {}
        for i in used:
            x, y, z = self.P[i]
            if x > 0 and not near.contains(Point(y, z)):
                e = [q for l in inner + edge if l[1] == l[3] == z for q in (l[0], l[2])] or [poly.exterior.interpolate(poly.exterior.project(Point(y, z))).x]
                a = min(e, key=lambda q: abs(q - y))
                if abs(a - y) <= 8:  # it only just sticks out: onto the end of its line
                    self.P[i][1] = a
                    continue
                lo, hi = arms.get((z, a), (a, a))
                arms[z, a] = min(lo, y), max(hi, y)
        return edge, inner + self.post(arms, used, poly)

    def post(self, arms, used, poly):
        """rows that reach out in front of the face (to the edge of a hood) end on one upright, so
        every one of them is held at both ends"""
        front = sorted((z, a, b) for (z, _), (a, b) in arms.items() if b < (self.y.min() + self.y.max()) / 2)
        rest = [(a, z, b, z) for (z, _), (a, b) in arms.items() if b >= (self.y.min() + self.y.max()) / 2]
        if len(front) < 2:
            return rest + [(a, z, b, z) for z, a, b in front]
        y = float(np.round(np.median([a for _, a, _ in front])))
        lo, hi = front[0][0], front[-1][0]
        c = {self.P[i][2]: self.P[i][1] for i in self.ring if self.P[i][1] < (self.y.min() + self.y.max()) / 2}
        under, over = max((v for v in c if v < lo), default=None), min((v for v in c if v > hi), default=None)
        if under is not None and abs(c[under] - y) <= 8 * self.k:  # it can stand on a corner of the outline
            y, lo = c[under], under
        if over is not None and abs(c[over] - y) <= (.6 if lo == under else 8 * self.k):
            y, hi = c[over], over
        for z, a, b in front:
            for i in used:
                p = self.P[i]
                if p[2] == z and p[0] > 0 and p[1] < b - .6 and abs(p[1] - y) <= 14 * self.k:
                    p[1] = y
            rest.append((min([y] + [self.P[i][1] for i in used if self.P[i][2] == z and self.P[i][0] > 0]), z, b, z))
        return rest + [(y, lo, y, hi)]


def held(edge, inner):
    """the rule of the outline: corners that are not the end of a straight line, and uprights that
    end in the middle of a slanted piece. Both lists are empty when nothing hangs in the air."""
    flat = [l for l in list(inner) + list(edge) if l[0] == l[2] or l[1] == l[3]]
    end = {(round(q[0], 1), round(q[1], 1)) for l in flat for q in (l[:2], l[2:])}
    air = [p for l in edge for p in (l[:2],) if (round(p[0], 1), round(p[1], 1)) not in end]
    cut = []
    for y, a, y2, b in inner:
        if y == y2:
            for q in (a, b):
                for l in edge:
                    if l[0] != l[2] and l[1] != l[3] and min(l[0], l[2]) + .1 < y < max(l[0], l[2]) - .1 and LineString([l[:2], l[2:]]).distance(Point(y, q)) < .3:
                        cut.append((y, q))
    return air, cut


def on_a_line(p, edge, inner, tol=0.6):
    q = Point(p)
    return any(LineString([(a, b), (c, d)]).distance(q) <= tol for a, b, c, d in list(inner) + list(edge))
