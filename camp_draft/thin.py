"""Only the exits that shape something.

Every tip is asked what the head would lose without it: it is joined to one of its neighbours, and
the largest distance between the old surface and the new one (each color for itself) is what it was
worth. The tip that is worth the least goes first, until every one that is left matters. Eyes, brows,
nose and lips count more than cheeks, and cheeks more than the back of the head."""
import numpy as np

from .net import Net

WORTH = 4.5         # cm the surface may move on the plain parts of a head of 223 cm
FACE, LINE, DETAIL = 1.6, 2.6, 5.0  # how much more a centimetre counts on the face, on a line between two colors there, and on its details
THINNEST = .35      # a long thin triangle is ugly and weak: it costs extra
LONG, LONGEST = 58, 74  # cm: no beam between two tips gets longer; when a lone exit would go, a bit more
DETAILS = {"eye", "iris", "brow", "mouth", "lip", "nostril", "mask", "plate", "shade", "dark"}


def cross(a, b):
    """np.cross for 3D vectors, without its long preparations"""
    a, b = np.asarray(a), np.asarray(b)
    out = np.empty(np.broadcast(a, b).shape)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def edges(T):
    d = {}
    for t, f in enumerate(T):
        for k in range(3):
            d.setdefault(frozenset((int(f[k]), int(f[(k + 1) % 3]))), []).append((t, k))
    return d


def to_triangles(q, A, B, C):
    """distance from every point q to every triangle"""
    q = q[:, None, :]
    ab, ac = B - A, C - A
    n = cross(ab, ac)
    nn = (n * n).sum(-1) + 1e-12
    w = q - A
    v = (cross(w, ac) * n).sum(-1) / nn
    u = (cross(ab, w) * n).sum(-1) / nn
    inside = (v >= 0) & (u >= 0) & (u + v <= 1)
    flat = np.abs((w * n).sum(-1)) / np.sqrt(nn)
    best = np.full(flat.shape, np.inf)
    for a, b in ((A, B), (B, C), (C, A)):
        e = b - a
        t = np.clip(((q - a) * e).sum(-1) / ((e * e).sum(-1) + 1e-12), 0, 1)
        best = np.minimum(best, np.linalg.norm(q - a - t[..., None] * e, axis=-1))
    return np.where(inside, flat, best)


def shape(p):
    """height over longest side of the thinnest of these triangles: 0.87 is as good as it gets"""
    a = np.linalg.norm(cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    return float((a / (np.max([((p[:, j] - p[:, j - 1]) ** 2).sum(1) for j in range(3)], axis=0) + 1e-9)).min())


def ugly(new, old):
    return 4 * max(0.0, min(THINNEST, shape(old)) - shape(new)) / THINNEST


class Shell:
    """triangles that can lose a point"""

    def __init__(self, P, T, V, M, name):
        self.P, self.T, self.V, self.M = P, [list(map(int, f)) for f in T], list(V), list(M)
        self.k = np.ptp(P[:, 2]) / 223.0
        self.name = name
        self.net = Net(P, self.T, self.V, self.M)
        self.floor = P[:, 2].min()
        self.first = P[np.array(self.T)].astype(float)  # the shell as it was
        self.first_mat = list(M)
        self.sample()

    def sample(self):
        """points on the first surface, each with its color, its weight and the triangle it lies on"""
        P, k = self.P, self.k
        area = np.zeros(len(self.name) + 1)
        size = [np.linalg.norm(cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]])) / 2 for f in self.T]
        for m, a in zip(self.M, size):
            area[m] += a
        named = bool(DETAILS & set(self.name))
        fine = {m for m in range(len(self.name)) if (self.name[m] in DETAILS if named else 0 < area[m] < .08 * area.sum())}
        y0, y1 = P[:, 1].min(), P[:, 1].max()
        self.front = y0 + .3 * (y1 - y0)
        spots = [P[i] for f, m in zip(self.T, self.M) if m in fine for i in f]
        lo, hi = (min(p[2] for p in spots) - 14 * k, max(p[2] for p in spots) + 4 * k) if spots else (.2 * 223 * k, .65 * 223 * k)
        q, w, c, on = [], [], [], []
        E = edges(self.T)
        line = {e for e, u in E.items() if len(u) == 2 and self.M[u[0][0]] != self.M[u[1][0]]}
        ends = {i for e in line for i in e}
        for t, f in enumerate(self.T):
            a, b, d = P[f]
            two = [f[j] in ends for j in range(3)] + [frozenset((f[j], f[(j + 1) % 3])) in line for j in range(3)] + [False]
            for p, border in zip((a, b, d, (a + b) / 2, (b + d) / 2, (d + a) / 2, (a + b + d) / 3), two):
                q.append(p)
                c.append(self.M[t])
                on.append(t)
                face = p[1] < y0 + .3 * (y1 - y0) and lo < p[2] < hi
                w.append(DETAIL if self.M[t] in fine else LINE if border and p[1] < y0 + .3 * (y1 - y0) else FACE if face else 1.0)
        self.q, self.w, self.c, self.on = np.array(q), np.array(w), np.array(c), np.array(on)
        self.fine = fine

    def take(self, T, V, M):
        """the same tips, joined in another way"""
        self.T, self.V, self.M = T, V, M
        self.net = Net(self.P, T, V, M)
        F, M = np.array(T), np.array(M)
        for m in np.unique(self.c):
            t, q = np.where(M == m)[0], np.where(self.c == m)[0]
            if len(t):
                a = self.P[F[t]].astype(float)
                self.on[q] = t[to_triangles(self.q[q], a[:, 0], a[:, 1], a[:, 2]).argmin(1)]

    def detail(self, i):
        """is this the tip of an eye, a brow, the mouth?"""
        return any(i in f and m in self.fine for f, m in zip(self.T, self.M))

    def around(self, i):
        return [t for t, f in enumerate(self.T) if i in f]

    def misses(self, i, T):
        """directions in which no line at all leaves point i"""
        if self.P[i][0] == 0:
            return 0
        need = {"up", "back", "front"} | (set() if self.P[i][2] == self.floor or i in self.net.floor else {"down"})
        for j in {j for f in T if i in f for j in f} - {i}:
            need -= set(self.net.ways(i, j))
        return len(need)

    def without(self, drop, keep, bold=False):
        """(cost, new triangles) when point drop is joined to point keep; None when that breaks something"""
        P, T = self.P, self.T
        seam = P[drop][0] == 0
        if seam and P[keep][0] != 0 or (P[drop][2] == self.floor) != (P[keep][2] == self.floor):
            return None
        ts = self.around(drop)
        if P[drop][1] < self.front and bold < 2:  # on the face a color never spreads to a tip that did not have it
            if not {self.M[t] for t in ts} <= {self.M[t] for t in self.around(keep)}:
                return None
        nd = {v for t in ts for v in T[t]} - {drop}
        nk = {v for t in self.around(keep) for v in T[t]} - {keep}
        both = {v for t in ts if keep in T[t] for v in T[t]} - {drop, keep}
        if (nd & nk) - {drop, keep} != both or seam and len(both) != 1 or not seam and len(both) != 2:
            return None
        new = {}
        for t in ts:
            if keep in T[t]:
                continue
            f = [keep if v == drop else v for v in T[t]]
            n0 = cross(P[T[t][1]] - P[T[t][0]], P[T[t][2]] - P[T[t][0]])
            n1 = cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]])
            l1 = np.linalg.norm(n1)
            side = max(np.linalg.norm(P[f[j]] - P[f[j - 1]]) for j in range(3))
            if l1 / side < 5 * self.k or n1 @ n0 < (.1 if bold else .3) * l1 * np.linalg.norm(n0):
                return None
            new[t] = f
        if not new or any(np.linalg.norm(P[keep] - P[v]) > (LONGEST if bold else LONG) * self.k for v in nd - nk - {keep}):
            return None
        mine = np.isin(self.on, ts)
        worst = 0.0
        for m in np.unique(self.c[mine]):
            s = mine & (self.c == m)
            f = [f for t, f in new.items() if self.M[t] == m]
            if not f:
                f = [T[t] for t in range(len(T)) if self.M[t] == m and t not in ts and keep in T[t]]
                if not f:
                    return None  # a color would disappear
            f = np.array(f)
            d = to_triangles(self.q[s], P[f[:, 0]], P[f[:, 1]], P[f[:, 2]]).min(1)
            worst = max(worst, float((d * self.w[s]).max()))
        # the net: no neighbour loses the line above it, below it or to a side
        rest = [f for t, f in enumerate(T) if t not in ts and nd & set(f)]
        old = [T[t] for t in ts]
        for v in nd:
            if self.misses(v, rest + list(new.values())) > self.misses(v, rest + old) + bold:
                return None
        return worst + self.k * ugly(P[np.array(list(new.values()))], P[np.array(old)]), new, ts

    def surface(self, y, z):
        """where the first shell is, seen from the profile at (y, z)"""
        A, B, C = self.first[:, 0], self.first[:, 1], self.first[:, 2]
        d = (B[:, 1] - A[:, 1]) * (C[:, 2] - A[:, 2]) - (C[:, 1] - A[:, 1]) * (B[:, 2] - A[:, 2])
        ok = np.abs(d) > 1e-6
        d = np.where(ok, d, 1)
        u = ((y - A[:, 1]) * (C[:, 2] - A[:, 2]) - (C[:, 1] - A[:, 1]) * (z - A[:, 2])) / d
        v = ((B[:, 1] - A[:, 1]) * (z - A[:, 2]) - (y - A[:, 1]) * (B[:, 2] - A[:, 2])) / d
        ok &= (u > -.02) & (v > -.02) & (u + v < 1.02)
        return (A[:, 0] + u * (B[:, 0] - A[:, 0]) + v * (C[:, 0] - A[:, 0]))[ok]

    def shift(self, i, y, z, bold=False):
        """(cost, x) when tip i goes to (y, z) of the profile, along the surface or straight; None when
        the shell would fold there or a beam would get too short"""
        P, k = self.P, self.k
        ts = self.around(i)
        F = np.array([self.T[t] for t in ts])
        old = P[F].astype(float)
        n0 = cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
        l0 = np.linalg.norm(n0, axis=1)
        nb = np.array(sorted(set(F.ravel().tolist()) - {i}))
        was = np.linalg.norm(P[nb] - P[i], axis=1)
        mine = np.isin(self.on, ts)
        q, w, c, on = self.q[mine], self.w[mine], self.c[mine], np.array([self.M[t] for t in ts])
        xs = {round(float(P[i][0]))}
        near = self.surface(y, z)
        if len(near):
            xs.add(round(float(near[np.abs(near - P[i][0]).argmin()])))
        best = None
        for x in xs:
            if x < 4 * k or abs(x - P[i][0]) > 16 * k:
                continue
            p = np.array([x, y, z], float)
            new = old.copy()
            new[F == i] = p
            n1 = cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
            l1 = np.linalg.norm(n1, axis=1)
            side = np.max([np.linalg.norm(new[:, j] - new[:, j - 1], axis=1) for j in range(3)], axis=0)
            if np.any((n1 * n0).sum(1) < (.05 if bold else .3) * l0 * l1) or np.any(l1 / side < np.minimum((2.5 if bold else 4) * k, .9 * l0 / side)):
                continue
            d = np.linalg.norm(P[nb] - p, axis=1)
            if np.any(d < np.minimum((6 if bold else 7) * k, was)) or np.any(d > np.maximum(LONG * k, was + (16 if bold else 5) * k)):
                continue
            worst = 0.0
            for m in np.unique(c):
                s, g = c == m, on == m
                if not g.any():
                    continue
                a = to_triangles(q[s], new[g][:, 0], new[g][:, 1], new[g][:, 2]).min(1)
                b = to_triangles(q[s], old[g][:, 0], old[g][:, 1], old[g][:, 2]).min(1)
                worst = max(worst, float((a * w[s] * (a > b + .2)).max()))
            worst += k * ugly(new, old)
            if best is None or worst < best[0]:
                best = (worst, x)
        return best

    def keep(self):
        return self.P.copy(), [list(f) for f in self.T], list(self.V), list(self.M), self.on.copy()

    def back(self, was):
        self.P[:], (self.T, self.V, self.M, self.on) = was[0], was[1:]

    def drop(self, i, most, bold=False):
        """take tip i away when that costs no more than this"""
        c = [(r[0], j, r) for j in {j for f in self.T if i in f for j in f} - {i} for r in [self.without(i, j, bold)] if r]
        if not c or min(c, key=lambda t: t[0])[0] > most:
            return False
        _, j, r = min(c, key=lambda t: t[0])
        self.apply(i, j, r[1], r[2])
        return True

    def apply(self, drop, keep, new, ts):
        E = edges(self.T)
        seen = {e for e, u in E.items() if any(self.V[t] >> k & 1 for t, k in u)}
        seen = {frozenset(keep if v == drop else v for v in e) for e in seen}
        gone = [t for t in ts if t not in new]
        for t, f in new.items():
            self.T[t] = f
        # samples of the triangles that change find their place again
        mine = np.where(np.isin(self.on, ts))[0]
        for m in np.unique(self.c[mine]):
            s = mine[self.c[mine] == m]
            c = [t for t, f in new.items() if self.M[t] == m] or [t for t, f in enumerate(self.T) if self.M[t] == m and t not in gone and keep in f]
            f = np.array([self.T[t] for t in c])
            self.on[s] = np.array(c)[to_triangles(self.q[s], self.P[f[:, 0]], self.P[f[:, 1]], self.P[f[:, 2]]).argmin(1)]
        live = [t for t in range(len(self.T)) if t not in gone]
        at = {t: n for n, t in enumerate(live)}
        self.on = np.array([at[t] for t in self.on])
        self.T = [self.T[t] for t in live]
        self.M = [self.M[t] for t in live]
        self.V = [sum(1 << k for k in range(3) if frozenset((f[k], f[(k + 1) % 3])) in seen) for f in self.T]

    def run(self, worth=WORTH, only=None):
        """take away what is worth less than this many cm"""
        cost = {}
        while True:
            E = edges(self.T)
            best = None
            for e in E:
                a, b = tuple(e)
                for d, q in ((a, b), (b, a)):
                    if only is not None and d not in only:
                        continue
                    if (d, q) not in cost:
                        cost[d, q] = self.without(d, q)
                    c = cost[d, q]
                    if c is None:
                        continue
                    flat = self.P[d][2] == self.P[q][2]
                    s = c[0] + (0 if flat else .3 * self.k) + .004 * np.linalg.norm(self.P[d] - self.P[q])
                    if c[0] <= worth * self.k and (best is None or s < best[0]):
                        best = (s, d, q)
            if best is None:
                return
            _, d, q = best
            near = {v for t in self.around(d) + self.around(q) for v in self.T[t]}
            near |= {v for f in self.T if near & set(f) for v in f}
            _, new, ts = self.without(d, q)
            self.apply(d, q, new, ts)
            cost = {p: c for p, c in cost.items() if not near & set(p)}
