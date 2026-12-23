"""The net between the tips: the tip of every exit is joined to the tip above it, the tip below it
and the tips on both sides.

The surface is already there as triangles. A missing line is either a hidden helper line that
becomes a beam, or a helper line that is turned the other way first. Slanted beams that no tip
needs go away again, so the cells stay as square as they can be."""
import numpy as np

WIDE = np.tan(np.radians(55))  # a line counts as "up" when it leans less than this
NAMES = ("up", "down", "back", "front")


def _edges(T):
    d = {}
    for t, f in enumerate(T):
        for k in range(3):
            d.setdefault(frozenset((int(f[k]), int(f[(k + 1) % 3]))), []).append((t, k))
    return d


class Net:
    def __init__(self, P, T, V, M):
        self.P, self.T, self.V, self.M = P, T, V, M
        lo, hi = P.min(0), P.max(0)
        c = np.array([0, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2])
        r = (P - c) / (np.linalg.norm(P - c, axis=1, keepdims=True) + 1e-9)
        az = np.stack([-r[:, 1], r[:, 0], 0 * r[:, 0]], 1)
        n = np.linalg.norm(az, axis=1, keepdims=True)
        # around the head: sideways (from the face to the back) and up
        self.side = np.where(n > 0.05, az / (n + 1e-9), [0, 1, 0])
        self.up = np.cross(r, self.side)
        self.up *= np.where(self.up[:, 2:] < 0, -1, 1)
        self.scan()

    def scan(self):
        self.E = _edges(self.T)
        self.seen = {e for e, u in self.E.items() if any(self.V[t] >> k & 1 for t, k in u)}
        # the plate under the head is no part of the net: nothing hangs below its corners
        self.floor = set()
        z0 = self.P[:, 2].min()
        for f in self.T:
            a, b, c = self.P[f]
            n = np.cross(b - a, c - a)
            if n[2] < -0.8 * np.linalg.norm(n) and max(a[2], b[2], c[2]) < z0 + 0.25 * np.ptp(self.P[:, 2]):
                self.floor.update(int(i) for i in f)

    def ways(self, i, j, wide=WIDE):
        """the directions in which j lies, seen from i"""
        d = self.P[j] - self.P[i]
        s, u = d @ self.side[i], d @ self.up[i]
        out = []
        if abs(s) <= wide * abs(u):
            out.append("up" if u > 0 else "down")
        if abs(u) <= wide * abs(s):
            out.append("back" if s > 0 else "front")
        return out

    def missing(self, edges=None, wide=WIDE):
        edges = self.seen if edges is None else edges
        need = {i: set(NAMES) - ({"down"} if i in self.floor else set())
                for f in self.T for i in f if self.P[i][0] > 0}
        for e in edges:
            a, b = tuple(e)
            for i, j in ((a, b), (b, a)):
                if i in need:
                    need[i] -= set(self.ways(i, j, wide))
        # a ledge: the surface goes straight forward before it goes on, so that beam is the way there
        for e in edges:
            a, b = tuple(e)
            if self.P[a][0] == self.P[b][0] and self.P[a][2] == self.P[b][2]:
                for i in (a, b):
                    if need.get(i):
                        need[i].discard(next(n for n in NAMES if n in need[i]))
        return {i: m for i, m in need.items() if m}

    # ------------------------------------------------ changing the net
    def turned(self, e, bold=False):
        """the two triangles at a hidden line with their diagonal the other way, if that keeps the shape"""
        u = self.E[e]
        if len(u) != 2 or self.M[u[0][0]] != self.M[u[1][0]]:
            return None
        (t, k), (s, q) = u
        f, g = self.T[t], self.T[s]
        a, b, c, d = f[k], f[(k + 1) % 3], f[(k + 2) % 3], g[(q + 2) % 3]
        if c == d or frozenset((c, d)) in self.E or (self.P[c][0] == 0 and self.P[d][0] == 0):
            return None
        P = self.P
        n = lambda x, y, z: np.cross(P[y] - P[x], P[z] - P[x])
        old = [n(a, b, c), n(b, a, d)]
        new = [n(c, a, d), n(d, b, c)]
        mean = old[0] + old[1]
        mean = mean / (np.linalg.norm(mean) + 1e-9)
        if any(v @ mean < (0.2 if bold else 0.55) * np.linalg.norm(v) or np.linalg.norm(v) < 24 for v in new):
            return None
        # how far the surface moves in the middle of the cell
        x = P[b] - P[a]; y = P[d] - P[c]
        w = np.cross(x, y)
        gap = abs((P[c] - P[a]) @ w) / (np.linalg.norm(w) + 1e-9)
        return (int(c), int(d), t, s, [int(c), int(a), int(d)], [int(d), int(b), int(c)], gap)

    def bits(self, f):
        return sum(1 << k for k in range(3) if frozenset((f[k], f[(k + 1) % 3])) in self.seen)

    def show(self, e):
        self.seen.add(e)
        for t, k in self.E[e]:
            self.V[t] |= 1 << k

    def hide(self, e):
        self.seen.discard(e)
        for t, k in self.E[e]:
            self.V[t] &= ~(1 << k)

    def turn(self, w):
        c, d, t, s, f, g, _ = w
        self.seen.discard(frozenset(set(f + g) - {c, d}))
        self.seen.add(frozenset((c, d)))
        self.T[t], self.T[s] = f, g
        self.V[t], self.V[s] = self.bits(f), self.bits(g)
        self.E = _edges(self.T)

    def lean(self, i, j):
        """0 for a line that is straight up or sideways, 1 for one at 45 degrees"""
        d = self.P[j] - self.P[i]
        s, u = abs(d @ self.side[i]), abs(d @ self.up[i])
        return min(s, u) / (max(s, u) + 1e-9)

    def gain(self, a, b, need, wide):
        g = 0
        for i, j in ((a, b), (b, a)):
            if i in need:
                g += len(need[i] & set(self.ways(i, j, wide)))
        return g

    def connect(self, most=4.0):
        far = np.tan(np.radians(72))
        for wide, gap, bold in ((WIDE, most, False), (WIDE, 1.6 * most, False), (far, most, False), (far, 2 * most, True)):
            while True:
                need = self.missing(wide=wide)  # at last: a tip that stands a little off is good enough
                best = (0.0, None)
                for e in self.E:
                    if len(self.E[e]) != 2:
                        continue
                    a, b = tuple(e)
                    if e in self.seen:  # a beam its own two tips can do without may be turned
                        w = self.turned(e, bold)
                        g = self.gain(w[0], w[1], need, wide) if w and w[6] <= gap else 0
                        if g:
                            now = self.missing(self.seen - {e}, wide)
                            g -= sum(len(now.get(i, set()) - need.get(i, set())) for i in (a, b))
                            s = g - 0.5 - 0.4 * max(self.lean(w[0], w[1]), self.lean(w[1], w[0])) - 0.08 * w[6]
                            best = max(best, (s, ("turn", w)), key=lambda t: t[0])
                        continue
                    if self.P[a][0] == 0 and self.P[b][0] == 0:
                        continue
                    g = self.gain(a, b, need, wide)
                    if g:
                        s = g - 0.4 * max(self.lean(a, b), self.lean(b, a))
                        best = max(best, (s, ("show", e)), key=lambda t: t[0])
                    w = self.turned(e, bold)
                    if w and w[6] <= gap:
                        g = self.gain(w[0], w[1], need, wide)
                        if g:
                            s = g - 0.4 * max(self.lean(w[0], w[1]), self.lean(w[1], w[0])) - 0.08 * w[6]
                            best = max(best, (s, ("turn", w)), key=lambda t: t[0])
                if best[1] is None:
                    break
                if best[1][0] == "show":
                    self.show(best[1][1])
                else:
                    self.turn(best[1][1])

    def unfold(self):
        """a tip in the middle of a straight line makes an empty triangle: turn its long side"""
        for t in range(len(self.T)):
            f = self.T[t]
            if np.linalg.norm(np.cross(self.P[f[1]] - self.P[f[0]], self.P[f[2]] - self.P[f[0]])) >= 6:
                continue
            e = max((frozenset((f[k], f[(k + 1) % 3])) for k in range(3)), key=lambda e: np.linalg.norm(np.subtract(*self.P[list(e)])))
            u = [q for q, _ in self.E[e] if q != t]
            if len(u) != 1:
                continue
            keep = self.M[t]
            self.M[t] = self.M[u[0]]
            w, was = self.turned(e), e in self.seen
            if not w:
                self.M[t] = keep
                continue
            if was:
                for k in f:
                    if k not in e:
                        for o in e:
                            self.show(frozenset((k, o)))
            self.turn(w)
            self.hide(frozenset(w[:2]))

    def level(self, far=48.0):
        """neighbouring exits of one row: their tips are joined by one horizontal line"""
        P = self.P
        c = (P[:, 1].min() + P[:, 1].max()) / 2
        turn = np.degrees(np.arctan2(P[:, 0], c - P[:, 1]))
        used = {int(i) for f in self.T for i in f}
        for z in np.unique(P[list(used), 2]):
            row = sorted((i for i in used if P[i][2] == z), key=lambda i: turn[i])
            for a, b in zip(row, row[1:]):
                e = frozenset((a, b))
                if e in self.seen or np.linalg.norm(P[a] - P[b]) > far or (P[a][0] == 0 and P[b][0] == 0):
                    continue
                if e in self.E:
                    self.show(e)
                    continue
                for o in list(self.E):
                    w = self.turned(o, True) if len(self.E[o]) == 2 else None
                    if w and {w[0], w[1]} == {a, b} and w[6] < 7 and P[list(o)][0][2] != P[list(o)][1][2]:
                        self.turn(w)
                        break

    def prune(self, fold=14):
        """slanted beams that no tip needs: gone, when the cell stays flat enough without them"""
        c = []
        for e in self.seen:
            u = self.E[e]
            a, b = tuple(e)
            if len(u) != 2 or self.M[u[0][0]] != self.M[u[1][0]] or self.P[a][0] == 0 and self.P[b][0] == 0:
                continue
            n = [np.cross(self.P[f[1]] - self.P[f[0]], self.P[f[2]] - self.P[f[0]]) for f in (self.T[u[0][0]], self.T[u[1][0]])]
            bend = np.degrees(np.arccos(np.clip(n[0] @ n[1] / (np.linalg.norm(n[0]) * np.linalg.norm(n[1]) + 1e-9), -1, 1)))
            l = min(self.lean(a, b), self.lean(b, a))
            if l > 0.35 and bend < fold:
                c.append((l, e))
        for _, e in sorted(c, key=lambda t: -t[0]):
            a, b = tuple(e)
            had = self.missing()
            rest = self.seen - {e}
            now = self.missing(rest)
            deg = min(sum(1 for x in rest if i in x) for i in (a, b))
            if deg >= 3 and all(now.get(i, set()) <= had.get(i, set()) for i in (a, b)):
                self.hide(e)


def tidy(P, T, V, M):
    n = Net(P, T, V, M)
    n.unfold()
    n.level()
    n.prune()
    n.connect()
    n.level()
    n.prune()
    return n


def legal(P, T, V, M):
    """a cell has three or four sides: anything bigger gets a beam across, as straight as possible"""
    n = Net(P, T, V, M)
    while True:
        group = list(range(len(T)))

        def root(i):
            while group[i] != i:
                i = group[i]
            return i
        for e, u in n.E.items():
            if e not in n.seen and len(u) == 2:
                group[root(u[0][0])] = root(u[1][0])
        cells = {}
        for t in range(len(T)):
            cells.setdefault(root(t), []).append(t)
        done = True
        for ts in cells.values():
            if len(ts) < 3:  # one or two triangles: three or four sides
                continue
            c = []
            for e, u in n.E.items():
                if e not in n.seen and len(u) == 2 and u[0][0] in ts:
                    a, b = tuple(e)
                    c.append((min(n.lean(a, b), n.lean(b, a)), e))
            if c:
                n.show(min(c, key=lambda q: q[0])[1])
                done = False
        if done:
            return
