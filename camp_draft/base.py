"""The base that is built first: the profile on the middle plane, and the place of every exit on it.

* Inside the outline there are only horizontal and upright lines. A few uprights run from bottom to
  top, more of them are short and go from one row to another.
* Every exit starts where a horizontal and an upright line meet. The tip slides along the surface
  of the head until its exit stands on such a crossing. When there is none near enough, a short
  upright is put there for as many exits as possible; an exit that is not worth one goes away.
* A row runs as far as its last exit and holds on to two uprights at least.
* The outline is only a connector between the ends of those lines: each of its corners is the end
  of a horizontal or an upright line, and an upright never ends in the middle of a slanted piece.
  So nothing hangs in the air."""
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon

from .thin import WORTH, cross

GAP = 6             # cm between parallel lines
NEAR, FAR = 18, 46  # cm between uprights
MOVE = 16           # cm a corner of the outline may shift
HOLD = 0.8          # what an exit that stands on an upright is worth
APART = 9           # cm between two uprights on the side of the head; behind the face GAP is enough
FACE = 60           # cm behind the face
POST, BEAM, SLIDE = (14, 45), .4, 5  # behind the face and on the side of the head: the price of a new upright, of a cm of it, and of a cm the surface moves
OPEN, REACH = 44, 38  # cm: a gap in a row, and how far apart the rows are that go across there
FAR_ROW = 16        # cm an exit may go up or down to another row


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
    def __init__(self, shell):
        self.s, self.P, self.T = shell, shell.P, shell.T
        P, T = self.P, self.T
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
        # the places in its own row every exit can slide to, and what that costs
        self.most = WORTH * self.k
        self.known = {}
        self.can = {i: self.places(i) for i in used - set(self.ring)}
        self.held = np.zeros(int(self.y.max()) + 40)
        for c in self.can.values():
            for y, (e, _) in c.items():
                if 0 <= y < len(self.held):
                    self.held[y] += 1 - .7 * e / self.most

    def places(self, i, most=None):
        most, y0, z = most or self.most, int(round(self.P[i][1])), self.P[i][2]
        out = {y0: (0.0, self.P[i][0])}
        for d in (-1, 1):
            miss = 0
            for n in range(1, 22):
                c = self.s.shift(i, y0 + d * n, z)
                if c and c[0] <= most:
                    out[y0 + d * n] = c
                    miss = 0
                else:
                    miss += 1
                    if miss > 2:
                        break
        return out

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
        key = (k, y, ys[k - 1], ys[(k + 1) % len(ys)], self.move, self.bend)
        if key not in self.known:
            self.known[key] = self.weigh(ys, k, y)
        return self.known[key]

    def weigh(self, ys, k, y):
        d = abs(y - self.P[self.ring[k]][1])
        if d > self.move:
            return None
        i, P = self.ring[k], self.P
        for f in self.at[k]:
            q = P[list(f)].astype(float)
            n0 = cross(q[1] - q[0], q[2] - q[0])
            q[list(f).index(i), 1] = y
            n1 = cross(q[1] - q[0], q[2] - q[0])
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
                    run -= HOLD * self.held[int(y)]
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

    # ------------------------------------------------ every exit on a crossing
    def post_price(self, y):
        return POST[0 if y < self.y.min() + FACE * self.k else 1] * self.k

    def go(self, i, y, z, most, bold=False):
        """tip i slides to (y, z), when that is cheap enough and no other tip is there"""
        P = self.P
        c = (0.0, P[i][0]) if P[i][1] == y and P[i][2] == z else self.s.shift(i, y, z, bold)
        if not c or c[0] > most:
            return False
        if any(j != i and P[j][0] > 0 and P[j][1] == y and P[j][2] == z and abs(P[j][0] - c[1]) < 7 * self.k for j in self.live()):
            return False
        P[i] = [c[1], y, z]
        return True

    def live(self):
        return {int(i) for f in self.s.T for i in f}

    def spans(self, y):
        """the free pieces of the upright line at y"""
        if y not in self.free:
            self.free[y] = [(l[1], l[3]) for l in self.through(self.poly, "v", y)]
        return self.free[y]

    def fits(self, y, lo, hi, up):
        """can a short upright stand at y between the rows lo and hi?"""
        k = self.k
        near = (GAP if y < self.y.min() + FACE * k else APART) * min(1, k)
        if not any(a - .6 <= lo and hi <= b + .6 for a, b in self.spans(y)):
            return False
        if any(.01 < abs(y - u) < near and min(hi, b) - max(lo, a) > 1 for u, a, b in up):
            return False
        for z, r in self.rows.items():
            if lo <= z <= hi and not any(a + 3.9 * k <= y <= b - 3.9 * k or z in (lo, hi) and (y, z) in self.corner for a, b in r):
                return False
        return True

    def settle(self, up):
        """up = [(y, low, high)] are the uprights that stand already. Adds the short ones."""
        P, k, eps = self.P, self.k, .6
        up = [tuple(u) for u in up]
        n_tall = len(up)
        inside = self.poly.buffer(8 * k)
        todo = {i for i in self.can if inside.contains(Point(P[i][1:]))}
        out = set(self.can) - todo  # the edge of a hood gets an upright of its own, one lock of hair does not
        y = np.median([P[i][1] for i in out]) if out else 0
        hood = {i for i in out if abs(P[i][1] - y) <= 12 * k}
        todo = set(self.can) - (hood if len({P[i][2] for i in hood}) > 1 else set())
        at = lambda z: [u for u in up if u[1] - eps <= z <= u[2] + eps]
        # 1: what stands on a long upright, or very near to one
        c = sorted((self.can[i][int(u[0])][0], i, u[0]) for i in todo for u in at(P[i][2]) if int(u[0]) in self.can[i])
        for e, i, y in c:
            if i in todo and e <= .6 * self.most and self.go(i, y, P[i][2], .8 * self.most):
                todo.discard(i)
        # 2: short uprights, always the one that costs least for every exit it holds
        can = {i: self.places(i) for i in todo}
        for _ in range(60):
            best = None
            for y in sorted({y for i in todo for y in can[i]}):
                on = {}
                for i in todo:
                    if y in can[i] and (P[i][2] not in on or can[i][y][0] < can[on[P[i][2]]][y][0]):
                        on[P[i][2]] = i
                zs = sorted(on)
                old = [u for u in up[n_tall:] if u[0] == y]
                for p in range(len(zs)):
                    for q in range(p, len(zs)):
                        lo, hi, got = zs[p], zs[q], [on[z] for z in zs[p:q + 1]]
                        price = self.post_price(y)
                        length = hi - lo
                        for u in old:  # an upright that is there already may grow
                            if min(abs(u[1] - hi), abs(lo - u[2])) < 40 * k or min(hi, u[2]) >= max(lo, u[1]):
                                a, b = min(lo, u[1]), max(hi, u[2])
                                lo, hi, price, length = a, b, 0, b - a - (u[2] - u[1])
                        if lo == hi:
                            continue
                        s = (price + BEAM * length + SLIDE * sum(can[i][y][0] for i in got)) / len(got)
                        if (best is None or s < best[0]) and (len(got) > 1 or price == 0) and self.fits(y, lo, hi, [u for u in up if u[0] != y]):
                            best = (s, y, lo, hi, got)
            if best is None or best[0] > 40 * k:
                break
            _, y, lo, hi, got = best
            ok = [i for i in got if self.go(i, float(y), P[i][2], 1.2 * self.most)]
            for i in got:
                if i not in ok:
                    can[i].pop(y, None)
            z = [P[i][2] for i in ok] + [q for u in up[n_tall:] if u[0] == y and min(hi, u[2]) >= max(lo, u[1]) for q in u[1:]]
            todo -= set(ok)
            if ok and min(z) < max(z):
                up = [u for n, u in enumerate(up) if n < n_tall or u[0] != y or u[2] < min(z) or u[1] > max(z)] + [(float(y), min(z), max(z))]
            else:
                todo |= set(ok)
                for i in ok:
                    can[i].pop(y, None)
        # 3: the rest: the cheapest of another crossing, a small upright of its own, or nothing at all
        most = self.most
        for step in range(9):
            bold = (step > 2) + (step > 5)  # at last: where no crossing can be, there is no exit either
            for i in sorted(todo, key=lambda i: (not self.s.detail(i), -P[i][1])):  # eyes, brows and lips choose first
                if i not in self.live():
                    todo.discard(i)
                    continue
                z0, c = P[i][2], self.ways(i, up, bold)
                for y, (e, _) in can.get(i, {}).items():
                    for z in self.beside_rows(z0):
                        if self.fits(y, min(z, z0), max(z, z0), up):
                            c.append((e + (.55 if y < self.y.min() + FACE * k else 1.6) * self.most + .02 * abs(z - z0), "new", y, z))
                for e, what, y, z in sorted(c):
                    if e > most:
                        break
                    if what == "drop" and self.s.drop(i, most, bold) or what == "go" and self.go(i, float(y), z, most, bold) or what == "new" and self.go(i, float(y), z0, most):
                        if what == "new":
                            up.append((float(y), min(z, z0), max(z, z0)))
                        todo.discard(i)
                        break
            most *= 1.5
        self.left = todo
        return self.trim(up, n_tall)

    def ways(self, i, up, bold=False):
        """what can become of exit i: (cost, what, y, z)"""
        P, k, eps = self.P, self.k, .6
        y0, z0, c = P[i][1], P[i][2], []
        alive = {P[j][2] for j in self.live()}
        edge = y0 < self.s.front and len({self.s.M[t] for t in self.s.around(i)}) > 1
        # the price of another row: an eye or the edge of a hat keeps its height, the rest of the face nearly so
        other = 2 * self.most if edge or self.s.detail(i) else .8 * self.most if y0 < self.s.front else .3 * k
        for z in self.rows:
            if abs(z - z0) <= FAR_ROW * k and z in alive and (z == self.low) == (z0 == self.low):
                for u, lo, hi in up:
                    if abs(u - y0) <= (60 if bold == 2 else 26) * k and lo - eps <= z <= hi + eps and any(a - eps <= u <= b + eps for a, b in self.rows[z]):
                        e = self.s.shift(i, u, z, bold)
                        if e:
                            c.append((e[0] + (0 if z == z0 else other), "go", u, z))
        r = [q[0] for j in {j for f in self.s.T if i in f for j in f} - {i} for q in [self.s.without(i, j, bold)] if q]
        if r:
            c.append((min(r) + (2 * self.most if self.s.detail(i) else 0), "drop", 0, 0))
        return c

    def trim(self, up, n_tall):
        """a short upright whose exits can do without it goes away"""
        P, k = self.P, self.k
        on = lambda u: [i for i in self.live() if P[i][0] > 0 and P[i][1] == u[0] and u[1] <= P[i][2] <= u[2]]
        for most in (1.0, 1.4, 1.9):
            for u in sorted(up[n_tall:], key=lambda u: (len(on(u)), u[2] - u[1])):
                rest, was, paid = [q for q in up if q != u], self.s.keep(), 0.0
                bold = len(on(u)) < 2  # an upright for only one exit: it should really be worth it
                for i in on(u):
                    if i not in self.live():
                        continue
                    for e, what, y, z in sorted(self.ways(i, rest, bold)):
                        if e <= most * self.most and (what == "drop" and self.s.drop(i, most * self.most, bold) or what == "go" and self.go(i, float(y), z, most * self.most, bold)):
                            paid += e
                            break
                    else:
                        paid = None
                        break
                if paid is None or SLIDE * paid > 1.6 * (self.post_price(u[0]) + BEAM * (u[2] - u[1])):
                    self.s.back(was)
                else:
                    up = rest
        # what is left of an upright: from its lowest exit to its highest
        out = up[:n_tall]
        for u in up[n_tall:]:
            z = [P[i][2] for i in on(u)]
            if z and min(z) < max(z):
                u = (u[0], min(z), max(z))
            if z:
                out.append(u)
        return out

    def beside_rows(self, z):
        """the next rows above and below"""
        r = sorted(self.rows)
        n = r.index(z) if z in r else None
        return [] if n is None else [r[m] for m in (n - 1, n + 1) if 0 <= m < len(r)]

    def cut(self, zs, up):
        """the pieces of every row: over all its exits and corners, on two uprights at least. Where
        nothing needs it for a long way (the side and the back of the head) it is left open."""
        eps, P, k, live = .6, self.P, self.k, self.live()
        out, last = [], {}
        for n, z in enumerate(zs):
            need = [P[i][1] for i in live if P[i][2] == z and P[i][0] > 0] + [u[0] for u in up if z in u[1:]]
            need += [P[i][1] for i in self.ring if P[i][2] == z]
            above = zs[n + 1] if n + 1 < len(zs) else self.high
            for a, b in self.inner[z]:
                stop = sorted({y for y, lo, hi in up if a - eps < y < b + eps and lo - eps <= z <= hi + eps})
                todo = sorted(min(max(y, a), b) for y in need if a - eps <= y <= b + eps)
                if not todo:
                    continue
                part = [[todo[0], todo[0]]]
                for y in todo[1:]:
                    if y - part[-1][1] >= OPEN * k:
                        part.append([y, y])
                    part[-1][1] = y
                for p in part:
                    while sum(p[0] - eps <= y <= p[1] + eps for y in stop) < 2:
                        side = [(abs(y - q), y) for y in stop + [a, b] for q in p if not p[0] - eps <= y <= p[1] + eps]
                        if not side:
                            break
                        y = min(side)[1]
                        p[0], p[1] = min(p[0], y), max(p[1], y)
                line = [part[0]]
                for p in part[1:]:
                    q = line[-1]
                    free = [y for y in range(0, int(self.y.max()) + 1, 6) if q[1] < y < p[0]]
                    if p[0] - q[1] < .8 * OPEN * k or any(above - last.get(y, self.low) > REACH * k for y in free):
                        q[1] = max(q[1], p[1])
                    else:
                        line.append(p)
                for p in line:
                    out.append((p[0], z, p[1], z))
                    last.update({y: z for y in range(0, int(self.y.max()) + 1, 6) if p[0] <= y <= p[1]})
        return out

    def build(self):
        v, ys = self.uprights()
        self.P[self.ring, 1] = ys
        poly = Polygon(list(zip(ys, self.z)))
        if not poly.is_valid:
            poly = max(getattr(poly.buffer(0), "geoms", [poly.buffer(0)]), key=lambda g: g.area)
        self.poly, self.free = poly, {}
        self.corner = {(float(self.P[i][1]), float(self.P[i][2])) for i in self.ring}
        edge = [(*self.P[a][1:], *self.P[b][1:]) for a, b in zip(self.ring, self.ring[1:] + self.ring[:1])]
        self.edge = edge
        wall = [(l[0], min(l[1], l[3]), max(l[1], l[3])) for l in edge if l[0] == l[2] and l[1] != l[3]]
        tall = [(l[0], l[1], l[3]) for y in v for l in self.through(poly, "v", y)]
        zs = sorted({float(self.P[i][2]) for i in self.live()})
        self.inner = {z: [(l[0], l[2]) for l in self.through(poly, "h", z)] for z in zs}
        self.rows = {}
        for z in zs:  # level pieces of the outline are rows as well
            self.rows[z] = []
            for a, b in sorted(self.inner[z] + [(min(l[0], l[2]), max(l[0], l[2])) for l in edge if l[1] == l[3] == z]):
                if self.rows[z] and a <= self.rows[z][-1][1] + .6:
                    self.rows[z][-1] = (self.rows[z][-1][0], max(b, self.rows[z][-1][1]))
                else:
                    self.rows[z].append((a, b))
        up = self.settle(tall + wall)
        used = self.live()
        inner = self.cut([z for z in sorted({float(self.P[i][2]) for i in used}) if self.low < z < self.high], up)
        inner += [(y, a, y, b) for y, a, b in up if (y, a, b) not in wall]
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
        under, over = max((v for v in c if v < lo), default=None), min((v for v in c if v > hi and abs(c[v] - y) <= 8 * self.k), default=None)
        if under is not None and abs(c[under] - y) <= 8 * self.k:  # it can stand on a corner of the outline
            y, lo = c[under], under
        if over is not None and abs(c[over] - y) <= (.6 if lo == under else 8 * self.k):
            y, hi = c[over], over
            for i in used:  # the tip of the hood stands on it as well
                if self.P[i][0] > 0 and self.P[i][2] == hi and abs(self.P[i][1] - y) <= 8 * self.k:
                    self.P[i][1] = y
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


def crossing(y, z, lines, tol=0.6):
    """do a horizontal and an upright line meet at (y, z)?"""
    h = any(abs(b - e) < .05 and abs(b - z) < tol and min(a, c) - tol <= y <= max(a, c) + tol for a, b, c, e in lines)
    return h and any(abs(a - c) < .05 and abs(a - y) < tol and min(b, e) - tol <= z <= max(b, e) + tol for a, b, c, e in lines)


def on_a_line(p, edge, inner, tol=0.6):
    q = Point(p)
    return any(LineString([(a, b), (c, d)]).distance(q) <= tol for a, b, c, d in list(inner) + list(edge))
