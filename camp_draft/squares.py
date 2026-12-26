"""Which tips are joined to each other: squares, and a triangle only where the shape needs one.

A part of the shell without a tip in its middle is taken out, and the best way to fill that hole again
with squares and triangles is found exactly (every way to cut the hole is weighed). That is done many
times, mostly for the pieces that lie between two triangles, because those two can become one square.
A square costs nothing when its lines run level and upright and it is flat; a triangle always costs
something; a cell that leaves the surface of the head, folds over or joins tips of different colors is
not allowed.

`line_up` slides the tips a little along their rows, over the surface of the head, until the ones that
are joined stand above each other: then the squares are square and not diamonds."""
from itertools import combinations

import numpy as np

from .net import WIDE, Net
from .thin import cross, to_triangles

TRIANGLE = 1.5      # the price of a triangle
CORNER = 1.0        # of corners that are not square
SLANT = .7          # of a line that is neither level nor upright
BEND, MOST = 30, 44 # degrees: a square bends a little over its hidden line; more than MOST never
OFF = 1.1           # of leaving the surface by WORTH cm
WORTH = 4.2
LOST = .5           # of a tip without a neighbour above, below or to a side
FAR = 110           # cm: no line gets longer
ROUNDS = 700
SIZE = 11           # corners of the largest hole
REACH = 13          # cm a tip may slide along its row to stand above the next one


def turns(q):
    """corners in degrees, corner normals and sides of cells q (n, 3 or 4, 3)"""
    d = np.roll(q, -1, 1) - q
    e = np.roll(d, 1, 1)
    l = np.sqrt((d * d).sum(-1)) + 1e-9
    cos = -(e * d).sum(-1) / (np.roll(l, 1, 1) * l)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))), cross(e, d), l


def unit(n):
    return n / (np.sqrt((n * n).sum(-1, keepdims=True)) + 1e-9)


def square(q):
    """(price of the form, can it be built, bend over the first and over the second diagonal)"""
    turn, n, l = turns(q)
    mean = unit(n.sum(1))
    up = (n * mean[:, None]).sum(-1)
    size = np.sqrt((n * n).sum(-1))
    ok = (up > .2 * size).all(1) & (size.min(1) > 12) & (turn.max(1) < 158) & (turn.min(1) > 22) & (l.min(1) > .5)
    c = CORNER * ((np.abs(turn - 90) / 60) ** 2).mean(1)
    u = unit(n)
    bend = [np.degrees(np.arccos(np.clip((u[:, a] * u[:, b]).sum(-1), -1, 1))) for a, b in ((1, 3), (2, 0))]
    return c, ok, bend[0], bend[1]


def three(q):
    """(price of the form of a triangle, can it be built)"""
    n = cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    a = np.sqrt((n * n).sum(-1))
    s = np.max([((q[:, j] - q[:, j - 1]) ** 2).sum(-1) for j in range(3)], axis=0)
    return TRIANGLE + 2.2 * np.maximum(0, .45 - a / (s + 1e-9)) / .45, a > 10


class Squares:
    def __init__(self, shell, P, T, M, rounds=ROUNDS):
        self.s, self.P, self.k = shell, P, np.ptp(P[:, 2]) / 223.0
        self.rounds = rounds
        self.cell = {t: tuple(map(int, f)) for t, f in enumerate(T)}
        self.mat = dict(enumerate(M))
        self.next = len(T)
        self.index()
        # the first surface, each color for itself
        mats = np.array(shell.first_mat)
        self.old = {m: shell.first[mats == m] for m in set(shell.first_mat)}
        self.norm = {m: unit(cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])) for m, a in self.old.items()}
        self.front = P[:, 1].min() + .3 * np.ptp(P[:, 1])
        self.measure()

    def measure(self):
        """every pair of tips: the price of a line between them, and the direction it goes"""
        P, k = self.P.astype(float), self.k
        T = [list(f[:3]) for f in self.cell.values()]
        self.net = n = Net(P, T, [7] * len(T), list(self.mat.values()))
        d = P[None] - P[:, None]  # from i to j
        s, u = np.abs((d * n.side[:, None]).sum(-1)), (d * n.up[:, None]).sum(-1)
        back = (d * n.side[:, None]).sum(-1) > 0
        lean = np.minimum(s, np.abs(u)) / (np.maximum(s, np.abs(u)) + 1e-9)
        l = np.sqrt((d * d).sum(-1))
        up = np.where(np.abs(n.side[:, 1:2]) > .6, np.abs(d[..., 1]) / (np.abs(d[..., 2]) + 1e-9), 1)  # on the side of the head: right on one upright
        lean = np.minimum(lean, up)
        lean = np.minimum(lean, lean.T) * (d[..., 2] != 0)
        self.slant = SLANT * lean * np.clip(.5 + l / (30 * k), 0, 1.6) + .5 * np.maximum(0, l / k - 45) / 30
        self.slant[l > FAR * k] = np.inf
        self.dirs = ((s <= WIDE * np.abs(u)) & (u > 0)) * 1 + ((s <= WIDE * np.abs(u)) & (u <= 0)) * 2 + ((np.abs(u) <= WIDE * s) & back) * 4 + ((np.abs(u) <= WIDE * s) & ~back) * 8
        self.price, self.mid = {}, {}
        self.fixed = [P[i][0] == 0 or i in n.floor for i in range(len(P))]
        self.lost = [LOST * (4 - bin(b).count("1")) for b in range(16)]

    def index(self):
        """the cells at every line and at every tip"""
        self.on, self.at = {}, {}
        for t, f in self.cell.items():
            for e in self.sides(f):
                self.on.setdefault(e, set()).add(t)
            for i in f:
                self.at.setdefault(i, set()).add(t)

    @staticmethod
    def sides(f):
        return [frozenset((f[j - 1], f[j])) for j in range(len(f))]

    # ---------------------------------------------------------------- prices
    @staticmethod
    def name(f):
        j = f.index(min(f))
        return f[j:] + f[:j]

    def cost(self, f, m):
        """(price, how the cell is cut in triangles); None when it can not be built"""
        f = self.name(f)
        if (f, m) not in self.price:
            self.weigh([f], m)
        return self.price[f, m]

    def weight(self, y, m):
        return np.where(y < self.front, 1.5, 1.0) if m not in self.s.fine else np.full(np.shape(y), 2.6)

    def middle(self, I, J, m):
        """how far the middle of a line is from the first surface"""
        new = sorted({(min(a, b), max(a, b)) for a, b in zip(I.tolist(), J.tolist())} - self.mid.get(m, {}).keys())
        d = self.mid.setdefault(m, {})
        if new:
            q = (self.P[[a for a, _ in new]] + self.P[[b for _, b in new]]) / 2
            a = self.old[m]
            for e, v, w in zip(new, to_triangles(q, a[:, 0], a[:, 1], a[:, 2]).min(1), self.weight(q[:, 1], m)):
                d[e] = float(v * w)
        return np.array([d[(min(a, b), max(a, b))] for a, b in zip(I.tolist(), J.tolist())])

    def off(self, F, m):
        """triangles: (price of leaving the first surface, do they face the right way)"""
        if m not in self.old or not len(F):
            return np.zeros(len(F)), np.ones(len(F), bool)
        t = self.P[F].astype(float)
        n = cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        l = np.sqrt((n * n).sum(-1))
        a, q = self.old[m], t.mean(1)
        d = to_triangles(q, a[:, 0], a[:, 1], a[:, 2])
        low = d.min(1)
        face = np.where(d < low[:, None] + 3 * self.k, unit(n) @ self.norm[m].T, -1).max(1)
        far = np.max([low * self.weight(q[:, 1], m)] + [self.middle(F[:, j - 1], F[:, j], m) for j in range(3)], axis=0)
        return OFF * (far / (WORTH * self.k)) ** 2, (face > .25) & (l > 10 * self.k ** 2)

    def weigh(self, cells, m):
        """many cells at once"""
        for size in (3, 4):
            f = [c for c in cells if len(c) == size]
            if not f:
                continue
            F = np.array(f)
            line = sum(self.slant[F[:, j - 1], F[:, j]] for j in range(size)) / 2
            q = self.P[F].astype(float) / self.k
            if size == 3:
                c, ok = three(q)
                ok &= np.isfinite(line)
                r, good = np.zeros(len(F)), np.zeros(len(F), bool)
                r[ok], good[ok] = self.off(F[ok], m)
                for i, c1 in enumerate(f):
                    self.price[c1, m] = (float(line[i] + c[i] + r[i]), [c1]) if good[i] else None
                continue
            c, ok, b1, b2 = square(q)
            ok &= np.isfinite(line)
            best, cut = np.full(len(F), np.inf), np.zeros(len(F), int)
            for w, (b, one, two) in enumerate(((b1, (0, 1, 2), (0, 2, 3)), (b2, (1, 2, 3), (1, 3, 0)))):
                i = np.where(ok & (b < MOST))[0]
                if not len(i):
                    continue
                r1, g1 = self.off(F[i][:, one], m)
                r2, g2 = self.off(F[i][:, two], m)
                r = np.where(g1 & g2, np.maximum(r1, r2) + .5 * (b[i] / BEND) ** 2, np.inf)
                less = r < best[i]
                best[i[less]], cut[i[less]] = r[less], w
            for i, c1 in enumerate(f):
                a, b, d, e = c1
                self.price[c1, m] = (float(line[i] + c[i] + best[i]), [(a, b, d), (a, d, e)] if cut[i] == 0 else [(b, d, e), (b, e, a)]) if np.isfinite(best[i]) else None

    def tip(self, i, near):
        """what tip i misses when these are its neighbours"""
        if self.fixed[i]:
            return 0.0
        b = 0
        for j in near:
            b |= int(self.dirs[i, j])
        return self.lost[b]

    # ---------------------------------------------------------------- holes
    def hole(self, start, size, rng, goal=None):
        """cells around this one, without a tip in the middle: (cells, ring)"""
        ring, took = list(self.cell[start]), [start]
        m = self.mat[start]
        while len(ring) < size:
            c = []
            for j in range(len(ring)):
                e = frozenset((ring[j - 1], ring[j]))
                if len(self.on[e]) != 2:
                    continue
                for t in self.on[e]:
                    if t not in took and self.mat[t] == m:
                        rest = [i for i in self.cell[t] if i not in e]
                        if not set(rest) & set(ring) and len(ring) + len(rest) <= size:
                            c.append((j, t))
            if not c:
                break
            if goal:
                w = np.array([goal.get(t, 99) for _, t in c], float)
                c = [c[n] for n in np.where(w == w.min())[0]]
            j, t = c[rng.integers(len(c))]
            f = self.cell[t]
            a = f.index(ring[j])  # the neighbour runs the other way round
            f = f[a:] + f[:a]
            ring[j:j] = [i for i in f[1:] if i != ring[j - 1]][::-1] if f[1] != ring[j - 1] else list(f[2:])
            took.append(t)
            if goal and goal.get(t) == 0:
                break
        return took, ring

    def fill(self, ring, m, taken, rng, noise):
        """the cheapest way to fill the ring with squares and triangles"""
        n = len(ring)
        price, name = self.price, self.name
        a, b = np.triu_indices(n, 1)
        I = np.array(ring)
        good = np.isfinite(self.slant[I[a], I[b]])
        if m in self.old:  # a line that goes through the head or far above it is no side of any cell
            good &= OFF * (self.middle(I[a], I[b], m) / (WORTH * self.k)) ** 2 < 6
        good |= (b == a + 1) | (b - a == n - 1)
        good = {(i, j) for i, j, g in zip(a.tolist(), b.tolist(), good) if g}
        got = {}
        for r in (3, 4):
            for c in combinations(range(n), r):
                if (c[0], c[-1]) in good and all(p in good for p in zip(c, c[1:])):
                    got[c] = name(tuple(ring[i] for i in c))
        new = {f for f in got.values() if (f, m) not in price}
        if new:
            self.weigh(sorted(new), m)
        fee = {c: price[f, m][0] + noise * rng.random() for c, f in got.items() if price[f, m]}
        best = {(i, i + 1): (0.0, []) for i in range(n)}
        for w in range(2, n):
            for i in range(0, n - w):
                j = i + w
                if w < n - 1 and frozenset((ring[i], ring[j])) in taken:
                    continue
                top, how = np.inf, None
                for a in range(i + 1, j):
                    l = best.get((i, a))
                    if l is None or l[0] >= top:
                        continue
                    r, c = best.get((a, j)), fee.get((i, a, j))
                    if r is not None and c is not None and l[0] + r[0] + c < top:
                        top, how = l[0] + r[0] + c, (a,)
                    for b in range(a + 1, j):
                        c = fee.get((i, a, b, j))
                        if c is None:
                            continue
                        u, v = best.get((a, b)), best.get((b, j))
                        if u is not None and v is not None and l[0] + u[0] + v[0] + c < top:
                            top, how = l[0] + u[0] + v[0] + c, (a, b)
                if how:
                    p = (i,) + how + (j,)
                    best[i, j] = (top, sum((best[x, y][1] for x, y in zip(p, p[1:])), []) + [tuple(ring[x] for x in p)])
        return best.get((0, n - 1))

    def near(self, i, but=(), plus=()):
        out = set()
        for f in [self.cell[t] for t in self.at[i] if t not in but] + [f for f in plus if i in f]:
            j = f.index(i)
            out.add(f[j - 1])
            out.add(f[(j + 1) % len(f)])
        return out

    def total(self, cells, m):
        c = [self.cost(f, m) for f in cells]
        return sum(1e3 if v is None else v[0] for v in c)  # 1000: a cell that should not be there

    def try_one(self, start, size, rng, heat, goal=None):
        took, ring = self.hole(start, size, rng, goal)
        if len(took) < 2:
            return False
        m, old = self.mat[start], [self.cell[t] for t in took]
        inside = {e for f in old for e in self.sides(f)} - set(self.sides(tuple(ring)))
        taken = {frozenset((a, b)) for a in ring for b in ring if a < b and frozenset((a, b)) in self.on} - inside
        r = self.fill(ring, m, taken, rng, 1.2 * heat)
        if not r:
            return False
        new = r[1]
        if {tuple(sorted(f)) for f in new} == {tuple(sorted(f)) for f in old}:
            return False
        a = self.total(old, m) + sum(self.tip(i, self.near(i)) for i in ring)
        b = self.total(new, m) + sum(self.tip(i, self.near(i, took, new)) for i in ring)
        if b > a and (heat <= 0 or rng.random() > np.exp((a - b) / heat)):
            return False
        for t in took:
            for e in self.sides(self.cell[t]):
                self.on[e].discard(t)
                if not self.on[e]:
                    del self.on[e]
            for i in self.cell[t]:
                self.at[i].discard(t)
            del self.cell[t], self.mat[t]
        for f in new:
            t, self.next = self.next, self.next + 1
            self.cell[t], self.mat[t] = f, m
            for e in self.sides(f):
                self.on.setdefault(e, set()).add(t)
            for i in f:
                self.at[i].add(t)
        return True

    def way(self, start):
        """how many cells away every cell is from the nearest other triangle of its color"""
        m = self.mat[start]
        far = {t: 0 for t, f in self.cell.items() if len(f) == 3 and self.mat[t] == m and t != start}
        todo = list(far)
        for t in todo:
            for e in self.sides(self.cell[t]):
                for o in self.on[e]:
                    if o not in far and self.mat[o] == m and o != start:
                        far[o] = far[t] + 1
                        todo.append(o)
        return far

    def sum(self):
        return sum(self.total([f], self.mat[t]) for t, f in self.cell.items()) + sum(self.tip(i, self.near(i)) for i in self.at)

    def run(self, hot=.55):
        rng = np.random.default_rng(7)
        best = None
        for n in range(self.rounds):
            u = n / self.rounds
            heat = hot * (1 - u) ** 2 if u < .85 else 0.0
            tri = [t for t, f in self.cell.items() if len(f) == 3]
            if tri and rng.random() < .7:
                t = tri[rng.integers(len(tri))]
                self.try_one(t, SIZE, rng, heat, self.way(t) if rng.random() < .6 else None)
            else:
                c = list(self.cell)
                self.try_one(c[rng.integers(len(c))], int(rng.integers(6, 11)), rng, heat)
            if u > .5 and n % 20 == 0 or n == self.rounds - 1:
                s = self.sum()
                if best is None or s < best[0]:
                    best = (s, dict(self.cell), dict(self.mat))
        self.cell, self.mat = best[1], best[2]
        self.index()
        return self.result()

    def result(self):
        """triangles, visible sides (ab=1 bc=2 ca=4), material"""
        T, V, M, used = [], [], [], set(self.on)
        for t, f in self.cell.items():
            c, m = self.cost(f, self.mat[t]), self.mat[t]
            cut = c[1] if c else [f] if len(f) == 3 else [f[:3], (f[0], f[2], f[3])]
            real = set(self.sides(f))
            if len(f) == 4:  # its hidden line may not be there already, between two other cells
                a, b = frozenset(cut[0]) & frozenset(cut[1]), frozenset(f)
                if a in used and b - a not in used:
                    cut, a = [(f[0], f[1], f[2]), (f[0], f[2], f[3])] if f[1] in a else [(f[1], f[2], f[3]), (f[1], f[3], f[0])], b - a
                used.add(a)
            for g in cut:
                T.append(list(g))
                V.append(sum(1 << j for j in range(3) if frozenset((g[j], g[(j + 1) % 3])) in real))
                M.append(m)
        return T, V, M

    # ---------------------------------------------------------------- tips above each other
    def row(self, z):
        """points of the first surface at this height, about 1 cm apart"""
        a = self.s.first
        out = []
        h = a[:, :, 2] - z
        for t in np.where((h.min(1) <= 0) & (h.max(1) >= 0) & (np.ptp(h, axis=1) > 0))[0]:
            p = []
            for i, j in ((0, 1), (1, 2), (2, 0)):
                u, v = h[t, i], h[t, j]
                if u == 0:
                    p.append(a[t, i])
                elif u * v < 0:
                    p.append(a[t, i] + u / (u - v) * (a[t, j] - a[t, i]))
            if len(p) >= 2:
                n = max(2, int(np.linalg.norm(p[1] - p[0])) + 1)
                out.append(p[0] + np.linspace(0, 1, n)[:, None] * (p[1] - p[0]))
        return np.concatenate(out) if out else np.zeros((0, 3))

    def line_up(self, sweeps=5):
        """slide the tips along their rows until the joined ones stand above each other"""
        P, k = self.P, self.k
        color = {i: {self.mat[t] for t in ts} for i, ts in self.at.items()}
        fine = {i for i, c in color.items() if (c & self.s.fine or len(c) > 1) and P[i][1] < self.front}
        move = [i for i in self.at if P[i][0] > 0 and i not in self.net.floor and i not in fine]
        first = {i: P[i].astype(float).copy() for i in move}
        rows = {z: self.row(z) for z in {P[i][2] for i in move}}
        for n in range(sweeps):
            most = 0.0
            for i in sorted(move, key=lambda i: (P[i][2], P[i][1])):
                p, r = first[i], rows[P[i][2]]
                if not len(r):
                    continue
                d = np.sqrt(((r - p) ** 2).sum(1))
                reach = REACH * k * (.45 if len(color[i]) > 1 else .6 if p[1] < self.front else 1)
                c = np.concatenate([P[i][None].astype(float), r[(d < reach) & (r[:, 0] > 5 * k)]])
                c = np.unique(np.round(c), axis=0) if len(c) > 1 else c
                near = [j for j in self.at if j != i and np.abs(P[j] - P[i]).max() < 30 * k]
                e = self.form(i, c, near)
                e += (1.6 if len(color[i]) > 1 else .5) * (((c - p) ** 2).sum(1) / (REACH * k) ** 2)
                now = np.abs(c - P[i]).sum(1).argmin()
                b = int(e.argmin())
                if e[b] < e[now] - .02:
                    most = max(most, float(np.abs(c[b] - P[i]).max()))
                    P[i] = c[b]
            if most < 1:
                break
        self.measure()

    def form(self, i, c, near):
        """the price of everything around tip i, for every place c it can be at"""
        P, k = self.P.astype(float), self.k
        out = np.zeros(len(c))
        for t in self.at[i]:
            f = self.cell[t]
            q = np.repeat(P[list(f)][None], len(c), 0)
            q[:, f.index(i)] = c
            if len(f) == 3:
                e, ok = three(q / k)
                n = cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            else:
                e, ok, b1, b2 = square(q / k)
                b = np.minimum(b1, b2)
                e = e + .5 * (b / BEND) ** 2 + 4 * (b > MOST)
                n = cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
            was = P[list(f)]
            w = cross(was[1] - was[0], was[2] - was[0]) if len(f) == 3 else cross(was[2] - was[0], was[3] - was[1])
            out += e + 50 * ~ok + 50 * ((unit(n) * unit(w)).sum(-1) < .5)
        for j in self.near(i):
            d = c - P[j]
            s, u = np.abs(d @ self.net.side[j]), np.abs(d @ self.net.up[j])
            lean = np.minimum(s, u) / (np.maximum(s, u) + 1e-9)
            if abs(self.net.side[j][1]) > .6:
                lean = np.minimum(lean, np.abs(d[:, 1]) / (np.abs(d[:, 2]) + 1e-9))
            out += 1.5 * SLANT * lean * (P[i][2] != P[j][2])
        if near:
            d = np.sqrt(((c[:, None] - P[near][None]) ** 2).sum(-1)).min(1)
            out += 50 * (d < 7 * k)
        return out
