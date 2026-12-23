"""Any other head (mask, skull, hood, animal).

Every row is one exact height, so all exits of a row start on one horizontal line and their tips
are joined by one horizontal line. The heights are chosen where the face needs them (eyes, nose,
mouth, edge of a mask); the columns then bend along the edges of the features and the colors.
Details first; even squares only where nothing happens. Every cell has three or four sides."""
import heapq

import numpy as np

from . import plates
from .surface import color_zones, lab

NA = 240            # directions around one half, front (0) .. back (180 degrees)
DA = 180.0 / NA
FACE = 50.0         # degrees that belong to the face
GAP = 6             # cm between two rows
CAP = 12.0          # cm: an error bigger than this does not count more


# ---------------------------------------------------------------- the surface, height by height
def _pad(a, k):
    a = np.pad(a, ((k, k), (0, 0)), mode="symmetric")   # both ends are the mirror plane
    return np.pad(a, ((0, 0), (k, k)), mode="edge")


def _win(a, k):
    return np.lib.stride_tricks.sliding_window_view(_pad(a, k), (2 * k + 1, 2 * k + 1))


def _low(a, k):
    return _win(a, k).min((-1, -2))


def _high(a, k):
    return _win(a, k).max((-1, -2))


def _big(f, a, k):
    """the same filter with a big window, in small steps"""
    while k > 0:
        a = f(a, min(k, 3)); k -= 3
    return a


class Slices:
    """distance from an axis inside the head to its surface, per direction and per cm of height"""

    def __init__(self, P, H):
        self.H, self.nz = H, int(np.ceil(H))
        z = np.clip(P[:, 2].astype(int), 0, self.nz - 1)
        lo, hi = np.full(self.nz, np.inf), np.full(self.nz, -np.inf)
        np.minimum.at(lo, z, P[:, 1]); np.maximum.at(hi, z, P[:, 1])
        ok = np.isfinite(lo)
        mid = np.interp(np.arange(self.nz), np.where(ok)[0], (lo[ok] + hi[ok]) / 2)
        g = np.exp(-0.5 * (np.arange(-15, 16) / 6.0) ** 2)
        self.mid = np.convolve(np.pad(mid, 15, mode="edge"), g / g.sum(), "valid")
        d = P[:, 1] - self.mid[z]
        a = np.minimum((np.degrees(np.arctan2(P[:, 0], -d)) / DA).astype(int), NA - 1)
        R = np.zeros(NA * self.nz)
        np.maximum.at(R, a * self.nz + z, np.hypot(P[:, 0], d))
        R = R.reshape(NA, self.nz)
        ok = R > 0
        while not ok.all():
            n = _win(ok.astype(float), 1).sum((-1, -2))
            s = _win(np.where(ok, R, 0.0), 1).sum((-1, -2))
            new = ~ok & (n > 0)
            R[new] = s[new] / n[new]
            ok |= new
        # slits that a look passes through and hair-thin cracks are no shape; everything else stays
        R = _high(_low(R, 2), 2)
        R = _low(_high(R, 1), 1)
        self.R = np.median(_win(R, 1).reshape(NA, self.nz, -1), axis=-1)
        self.a = (np.arange(NA) + .5) * DA
        self.z = np.arange(self.nz) + .5
        self.P = self.at(self.a[:, None], self.z[None])
        self.hood()

    def hood(self):
        """a face that sits deep inside a hood or a helmet: where the face ends (inside) and where
        the edge of the hood is (outside), per cm of height; NaN where there is no such edge"""
        R, H = self.R, self.H
        inside, outside = np.full(self.nz, np.nan), np.full(self.nz, np.nan)
        for z in range(self.nz):
            for a in range(int(5 / DA), int(75 / DA)):
                if R[a + 4, z] - R[a, z] > 9:
                    b = a + 1 + int(np.argmax(R[a + 1:a + 14, z]))
                    if R[b, z] - R[a, z] > 14 and np.median(R[b:b + 20, z]) - R[a, z] > 9:
                        inside[z], outside[z] = a, b
                        break
        ok = np.isfinite(inside)
        m = (self.z > 0.15 * H) & (self.z < 0.6 * H)
        self.rim = None
        if ok[m].mean() < 0.7:
            return
        zs = np.where(ok & (self.z < 0.85 * H))[0]
        w = np.arange(-9, 10)
        got = []
        for v in (inside, outside):
            med = np.array([np.nanmedian(v[np.clip(z + w, zs[0], zs[-1])]) for z in range(zs[0], zs[-1] + 1)])
            got.append(np.interp(np.arange(self.nz), np.arange(zs[0], zs[-1] + 1), med) * DA + DA / 2)
        self.rim = got
        self.apex = zs[-1] + 1.5

    def look(self, M, a, z):
        u = np.clip(np.asarray(a, float) / DA - .5, 0, NA - 1.001)
        v = np.clip(np.asarray(z, float) - .5, 0, self.nz - 1.001)
        i, j = u.astype(int), v.astype(int)
        p, q = u - i, v - j
        return M[i, j] * (1 - p) * (1 - q) + M[i + 1, j] * p * (1 - q) + M[i, j + 1] * (1 - p) * q + M[i + 1, j + 1] * p * q

    def at(self, a, z):
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        r, t = self.look(self.R, a, z), np.radians(a)
        y = np.interp(z, np.arange(self.nz) + .5, self.mid)
        return np.stack([r * np.sin(t), y - r * np.cos(t), z], -1)

    def hollows(self, seal=5, shallow=1.2, limit=2.6):
        """eye sockets, nose holes, an open mouth: places closed in on all sides, found the way water
        would stay in them. 0 = nothing, 1 = hole (dark), 2 = eye. A cheek under a mask is open
        downwards, so it is none."""
        m, H = int(72 / DA), self.H
        R = self.R[:m].copy()
        if self.rim is not None:
            for z in range(int(self.apex)):
                e = int(np.clip(self.rim[0][z] / DA - 1, 1, m - 1))
                R[e:, z] = R[e - 3:e + 1, z].max()
        W = _low(_high(R, seal), seal) if seal else R  # thin gaps in the edge do not let it run out
        out = np.zeros((NA, self.nz), int)
        end = np.full(self.nz, m - 1)
        if self.rim is not None:
            end = np.where(self.z < self.apex, np.clip((self.rim[0] / DA).astype(int) - 1, 1, m - 1), 0)
        lo, hi = int(0.05 * H), int(0.8 * H)
        level = np.full(R.shape, np.inf)
        todo = []
        for z in range(lo, hi):
            for a in range(end[z] + 1):
                if z in (lo, hi - 1) or a == end[z] or a > end[z - 1] or a > end[z + 1]:
                    level[a, z] = W[a, z]
                    todo.append((W[a, z], a, z))
        heapq.heapify(todo)
        while todo:
            v, a, z = heapq.heappop(todo)
            if v > level[a, z]:
                continue
            for b, y in ((a - 1, z), (a + 1, z), (a, z - 1), (a, z + 1)):
                if 0 <= b < m and lo <= y < hi and b <= end[y]:
                    n = max(v, W[b, y])
                    if n < level[b, y]:
                        level[b, y] = n
                        heapq.heappush(todo, (n, b, y))
        d = np.where(np.isfinite(level), level - R, 0.0)
        deep = d > np.where(self.z < 0.36 * H, shallow, limit)[None]
        cm = np.radians(DA) * R
        left = deep.copy()
        self.holes = []
        while left.any():
            a, z = np.argwhere(left)[0]
            left[a, z] = False
            q, got = [(a, z)], []
            while q:
                a, z = q.pop(); got.append((a, z))
                for b, y in ((a - 1, z), (a + 1, z), (a, z - 1), (a, z + 1)):
                    if 0 <= b < m and 0 <= y < self.nz and left[b, y]:
                        left[b, y] = False; q.append((b, y))
            g = np.array(got)
            self.holes.append(g)
        self.eyes = []
        self.marks = []  # heights where a row has to be: over and under the eyes and the mouth
        mouth = None
        for g in self.holes:
            v = d[g[:, 0], g[:, 1]]
            z = g[:, 1].mean() / H
            if 0.42 < z < 0.66:
                k = (g[:, 0] * DA > 7) & (v > 3)  # the dent between the brows is no eye
                g, v = g[k], v[k]
                if len(g) and cm[g[:, 0], g[:, 1]].sum() > 60:
                    if np.median(v) >= 12:  # the empty socket of a skull
                        out[g[:, 0], g[:, 1]] = 1
                        self.marks.append(np.percentile(g[:, 1], [4, 97]))
                        continue
                    # an eye: a dark slot with straight edges and a white eyeball in the middle
                    z0, z1 = np.round(np.percentile(g[:, 1], [4, 97]))
                    if z1 - z0 < 8:
                        z0, z1 = np.round((z0 + z1) / 2 - 4), np.round((z0 + z1) / 2 + 4)
                    az = g[:, 0] * DA
                    a0, a1 = np.percentile(az, [3, 97])
                    low, up = az[g[:, 1] < (z0 + z1) / 2], az[g[:, 1] >= (z0 + z1) / 2]
                    p = [a0, (a1 + np.percentile(low, 95)) / 2] if len(low) else [a0, a1]
                    q = [(a0 + np.percentile(up, 5)) / 2, a1] if len(up) else [a0, a1]
                    if self.rim is not None:
                        end = np.interp([z0, z1], self.z, self.rim[0]) - 3.5
                        p[1], q[1] = min(p[1], end[0]), min(q[1], end[1])
                    c = [np.array([s, s + .28 * (e - s), s + .74 * (e - s), e]) for s, e in (p, q)]
                    if min(p[1] - p[0], q[1] - q[0]) < 8:
                        continue
                    for y in range(int(z0), int(z1)):
                        f = (y + .5 - z0) / (z1 - z0)
                        k = (c[0] * (1 - f) + c[1] * f)[:, None]
                        row = self.a[None]
                        out[(row[0] >= k[0]) & (row[0] < k[3]), y] = 1
                        out[(row[0] >= k[1]) & (row[0] < k[2]), y] = 2
                    self.marks.append((z0, z1))
                    self.eyes.append((z0, z1, *c))
            elif 0.25 < z <= 0.42 and g[:, 0].mean() * DA < 12 and np.ptp(g[:, 1]) >= 14:
                out[g[:, 0], g[:, 1]] = 1  # the nose hole of a skull
            elif 0.12 < z < 0.31 and g[:, 0].min() * DA < 2 and np.ptp(g[:, 1]) < 15:
                wide = g[:, 0].max()
                if wide * DA > 8 and (mouth is None or wide > mouth[0]):
                    mouth = wide, g
        if mouth is not None:
            wide, g = mouth
            mid = np.median(g[:, 1]); h = max(np.ptp(g[:, 1]) / 2, 4.0)
            out[:wide + 1, int(round(mid - h)):int(round(mid + h))] = 1
            self.marks.append((mid - h, mid + h))
        return out, d


# ---------------------------------------------------------------- choosing rows and columns
def chain(E, n, least, most, count):
    """the best 'count' steps from 0 to n-1; E[a, b] = error of the piece between lines a and b"""
    best = {0: {0: (0.0, None)}}
    for k in range(1, count + 1):
        cur = {}
        prev = best[k - 1]
        for b in range(1, n):
            c = [(prev[a][0] + E[a, b], a) for a in range(max(0, b - most(b)), b) if a in prev and b - a >= least(a, b)]
            if c:
                cur[b] = min(c)
        best[k] = cur
    ks = [k for k in best if n - 1 in best[k]]
    if not ks:
        return list(np.linspace(0, n - 1, count + 1).round().astype(int))
    k, b, out = max(ks), n - 1, []
    while b is not None:
        out.append(b)
        b = best[k][b][1]; k -= 1
    return out[::-1]


def piece_errors(X, w, C, most):
    """X[line, sample, xyz]: error when only lines a and b are kept, for all a < b"""
    n = len(X)
    E = np.full((n, n), 1e12)
    for a in range(n):
        for b in range(a + 1, min(n, a + most + 1)):
            t = ((np.arange(a, b + 1) - a) / (b - a))[:, None, None]
            e = X[a:b + 1] - (X[a] * (1 - t) + X[b] * t)
            u = w[a:b + 1] if len(w) == n else w
            v = (np.minimum((e ** 2).sum(-1), CAP ** 2) * u).sum()
            if C is not None:
                q = C[a:b + 1]
                v += (((q - q.mean(0)) ** 2).sum(-1) * u).sum()
            E[a, b] = v
    return E


class Shell:
    def __init__(self, P, H, step, rgb, sf):
        self.S = S = Slices(P, H)
        self.H = H
        self.zones(sf)
        self.mask = None
        if S.rim is not None and (self.pal is None or len(self.pal) < 2):
            try:  # a mask in a hood: built from its plates; without clear plates, like any other head
                self.mask = plates.Plates(P, S, H)
            except Exception:
                self.mask = None
        self.rows(step)
        self.cols(step)

    # ------------------------------------------------ flat paint zones
    def zones(self, sf):
        S = self.S
        lm, self.pal = color_zones(sf)
        if self.pal is not None and len(self.pal) > 1:
            L = lab(self.pal)
            if np.linalg.norm(L[:, None] - L[None], axis=2).max() < 32:  # shades of one color
                self.pal = self.pal[[int(np.bincount(lm.ravel()).argmax())]]
        if self.pal is not None:
            az, el = sf.angles(S.P)
            i = np.clip((az / 1.5).astype(int), 0, 119); j = np.clip(((el + 90) / 1.5).astype(int), 0, 119)
            self.lab = lm[i, j]
            self.color = None if len(self.pal) < 2 else lab(self.pal)[self.lab] / 9.0
        S.marks, S.eyes = [], []
        if self.pal is None or len(self.pal) < 2:  # one plain color: the holes tell where the features are
            self.lab, self.depth = S.hollows()
            self.color = np.stack([self.lab > 0, self.lab == 2], -1) * 5.0
            if S.rim is not None:  # the face inside a hood gets its own color
                self.lab[(self.lab == 0) & (S.a[:, None] < S.rim[0][None] + 1.5) & (S.z[None] < S.apex)] = 3
        self.nl = int(self.lab.max()) + 1

    # ------------------------------------------------ heights
    def rows(self, step):
        S = self.S
        top = int(round(0.95 * self.H))
        w = np.where(S.a < FACE, 1.0, np.where(S.a < 90, 0.25, 0.12))
        X = S.P[:, :top + 1, :].transpose(1, 0, 2)[:, ::2]
        C = None if self.color is None else self.color[:, :top + 1].transpose(1, 0, 2)[:, ::2]
        w = np.repeat(w[None, ::2], len(X), 0)
        if S.rim is not None:  # the face counts, not the slanted edge of the hood
            w = np.where(S.a[None, ::2] < S.rim[0][:len(X), None], 2.0, 0.06)
        E = piece_errors(X, w, C, 44)
        for m in {int(round(v)) for q in S.marks for v in q}:
            E[:m, m + 1:] += 1e9
        n = int(round(15 * 11.0 / step))
        z = chain(E, top + 1, lambda a, b: GAP + 1, lambda b: 44, n)
        if self.mask is not None:
            m = self.mask.rows
            a, b = m[-1] + 9 * self.H / 223, 0.95 * self.H
            z = [int(v) for v in m] + [int(round(v)) for v in (a, (a + b) / 2, b)]
        self.Z = np.array(z, float)
        # rows that run right around the head
        w = np.where(S.a > 60, 1.0, 0.0)[None, ::2]
        F = np.full((len(z), len(z)), 1e12)
        for i in range(len(z)):
            for j in range(i + 1, len(z)):
                a, b = z[i], z[j]
                if b - a > 52:
                    break
                t = ((np.arange(a, b + 1) - a) / (b - a))[:, None, None]
                e = X[a:b + 1] - (X[a] * (1 - t) + X[b] * t)
                F[i, j] = (np.minimum((e ** 2).sum(-1), CAP ** 2) * w).sum() + 1e4 * max(0, 17 - (b - a)) ** 2 + 120.0 * max(0, (b - a) - 34) ** 2
        count = max(4, int(round(top / 30)))
        k = chain(F, len(z), lambda a, b: 1, lambda b: len(z), min(count, len(z) - 1))
        self.far = np.zeros(len(z), bool)
        self.far[k] = True

    # ------------------------------------------------ columns: even start, then bent to the edges
    def cols(self, step):
        S = self.S
        m = S.z < 0.7 * self.H
        near = np.median(S.R[:int(FACE / DA)][:, m])
        X = S.P[:, m][:, ::3]
        C = None if self.color is None else self.color[:, m][:, ::3]
        E = piece_errors(X, np.ones((1, X.shape[1])), C, 60)
        lo = max(4, int(np.degrees(7.5 / near) / DA))
        front = int(FACE / DA)
        nf = max(5, int(round(8 * 11.0 / step)))
        a = chain(E[:front + 1, :front + 1], front + 1, lambda p, q: lo, lambda q: 3 * lo, nf)
        Eb = E[front:, front:]
        b = chain(Eb, NA - front, lambda p, q: 18, lambda q: 44, 5)
        self.A = np.r_[0.0, (np.array(a[1:]) + .5) * DA, (np.array(b[1:-1]) + front + .5) * DA, 180.0]
        self.nf = len(a) - 1
        self.edge = self.nf + 1  # up to this column all rows are there
        n, k = len(self.Z), len(self.A)
        self.q = np.repeat(self.A[None], n, 0)
        self.fixed = ()
        if S.rim is not None:
            r0, r1 = (np.interp(self.Z, S.z, v) for v in S.rim)
            wide = np.median((np.radians(r0) * S.look(S.R, r0 / 2, self.Z))[(self.Z > 0.15 * self.H) & (self.Z < 0.55 * self.H)])
            nf = int(np.clip(round(wide / (0.68 * step)), 5 if S.eyes else 4, 8))
            back = np.array([0, .16, .36, .58, .79, 1.0])
            self.nf, self.edge = nf, nf + 1
            self.q = np.zeros((n, nf + 1 + len(back)))
            for i in range(n):
                f = np.clip((self.Z[i] - S.apex) / (0.2 * self.H), 0, 1)  # above the opening it widens again
                lo, hi = r0[i] * (1 - f) + 38 * f, r1[i] * (1 - f) + 46 * f
                self.q[i] = np.r_[np.linspace(0, lo, nf + 1), hi + back * (180 - hi)]
            self.fixed = (nf, nf + 1)
            k = self.q.shape[1]
            self.A = np.median(self.q, 0)
        self.pins = {}
        for z0, z1, c0, c1 in S.eyes[:1]:  # four columns go through the corners of the eye and the eyeball
            for z, c in ((z0, c0), (z1, c1)):
                i = int(np.argmin(np.abs(self.Z - z)))
                js = np.arange(1, self.nf)
                if len(js) < 4:
                    break
                b = min(range(1, len(js) - 2), key=lambda s: np.abs(self.q[i, s:s + 4] - c).sum()) if len(js) > 4 else 1
                old = self.q[i].copy()
                self.q[i, b:b + 4] = c
                self.q[i, 1:b] = np.linspace(0, c[0], b + 1)[1:-1]
                r = self.nf - (b + 3)
                self.q[i, b + 4:self.nf] = np.linspace(c[3], old[self.nf], r + 1)[1:-1]
                for x in range(b, b + 4):
                    self.pins[i, x] = True
        self.even = self.q.copy()
        for sweep, f in enumerate((1.0, 0.6, 0.35, 0.2)):
            for j in range(1, k - 1):
                if j not in self.fixed:
                    self.bend(j, f)

    def cell(self, a0, b0, a1, b1, z0, z1):
        """error of the four-sided cells between two rows; the angles may be arrays"""
        u, t = np.meshgrid((np.arange(6) + .5) / 6, (np.arange(5) + .5) / 5)
        u, t = u.ravel(), t.ravel()
        a0, b0, a1, b1 = (np.asarray(v, float)[..., None] for v in (a0, b0, a1, b1))
        S = self.S
        p = [S.at(np.clip(v, 0, 180), z) for v, z in ((a0, z0), (b0, z0), (b1, z1), (a1, z1))]
        a = (a0 * (1 - u) + b0 * u) * (1 - t) + (a1 * (1 - u) + b1 * u) * t
        z = z0 * (1 - t) + z1 * t
        q = S.at(a, z)
        u_, t_ = u[:, None], t[:, None]
        flat = (p[0] * (1 - u_) + p[1] * u_) * (1 - t_) + (p[3] * (1 - u_) + p[2] * u_) * t_
        e = np.minimum(((q - flat) ** 2).sum(-1), CAP ** 2).mean(-1)
        wide = np.linalg.norm(p[1] - p[0], axis=-1)[..., 0] + np.linalg.norm(p[2] - p[3], axis=-1)[..., 0]
        size = np.maximum(wide / 2, 4) * (z1 - z0)
        if self.nl > 1:
            i = np.clip((a / DA).astype(int), 0, NA - 1); k = np.clip(np.broadcast_to(z, a.shape).astype(int), 0, S.nz - 1)
            L = self.lab[i, k]
            one = np.stack([L == c for c in range(self.nl)], -1).astype(float)
            m0 = 1 - one.mean(-2).max(-1)
            for side in (u > t, u > 1 - t):  # the cell may be cut corner to corner
                m = 1 - (one[..., side, :].sum(-2).max(-1) + one[..., ~side, :].sum(-2).max(-1)) / len(u)
                m0 = np.minimum(m0, m + 0.03)
            e = e + 90.0 * m0
        return e * size, wide / 2

    def bend(self, j, f):
        """the best course of one column from the bottom to the top, its neighbours held still"""
        Z, q = self.Z, self.q
        n = len(Z)
        lo, hi = q[:, j - 1], q[:, j + 1]
        home = self.even[:, j]
        gap = np.maximum((self.even[:, j + 1] - self.even[:, j - 1]) / 2, 0.5)
        near = np.degrees(6.5 / np.maximum(self.S.look(self.S.R, q[:, j], Z), 12))
        near = np.minimum(near, (hi - lo) / 2)
        off = np.linspace(-1, 1, 13)[None] * f * 1.3 * gap[:, None]
        c = np.clip(q[:, j, None] + off, (lo + near)[:, None], (hi - near)[:, None])  # candidates per row
        for i in range(n):
            if (i, j) in self.pins:
                c[i] = q[i, j]
        m = c.shape[1]
        S0 = self.S.rim
        front = 1.0 if self.A[j] < FACE + 5 else 0.35
        cost = np.zeros((n, m)); back = np.zeros((n, m), int)
        rest = lambda i: 0.35 * ((c[i] - home[i]) / gap[i]) ** 2 * 60
        cost[0] = rest(0)
        for i in range(1, n):
            a, b = np.meshgrid(c[i - 1], c[i], indexing="ij")
            e = 0
            for o in (j - 1, j + 1):
                l0, l1 = np.full(a.shape, q[i - 1, o]), np.full(a.shape, q[i, o])
                v = self.cell(l0, a, l1, b, Z[i - 1], Z[i]) if o < j else self.cell(a, l0, b, l1, Z[i - 1], Z[i])
                e = e + v[0] / 25.0
            r = (Z[i] - Z[i - 1])
            lean = np.radians(np.abs(a - b)) * self.S.R[int(q[i, j] / DA) % NA, min(int(Z[i]), self.S.nz - 1)] / r
            e = e * front + 6.0 * lean ** 2 + (40.0 if S0 is None else 8.0) * np.maximum(lean - 1.2, 0) ** 2
            t = cost[i - 1][:, None] + e
            back[i] = t.argmin(0)
            cost[i] = t.min(0) + rest(i)
        k = int(cost[-1].argmin())
        for i in range(n - 1, -1, -1):
            q[i, j] = c[i, k]
            k = back[i, k]

    # ------------------------------------------------ cells
    def result(self):
        """points, triangles (outside to the right), visible sides, colors, palette, bottom ring"""
        Z, n, k = self.Z, len(self.Z), len(self.A)
        # on the forehead every second face column stops
        self.brow = next((i for i in range(n) if Z[i] > 0.6 * self.H and self.far[i]), n - 1)
        half = [j for j in range(k) if j > self.nf or j % 2 == 0]
        if self.nf not in half:
            half = sorted(half + [self.nf])
        ids, pts = {}, []
        same = {}
        for i in range(n):
            js = [j for j in range(k) if (j <= self.edge or self.far[i]) and (i <= self.brow or j in half)]
            p = {j: self.S.at(self.q[i, j], Z[i]) * ([0, 1, 1] if j in (0, k - 1) else [1, 1, 1]) for j in js}
            keep = [0]
            for j in js[1:]:
                near = GAP + 1 if Z[i] < 0.75 * self.H else 11  # at the top the columns run together
                if np.linalg.norm(p[j] - p[keep[-1]]) < near and j != k - 1:
                    same[i, j] = keep[-1]
                else:
                    if j == k - 1 and np.linalg.norm(p[j] - p[keep[-1]]) < GAP and len(keep) > 1:
                        same[i, keep.pop()] = j
                    keep.append(j)

        plate = {}
        last = len(self.mask.rows) - 1 if self.mask is not None else -1  # below this row the face is plates
        for i, v in enumerate(self.mask.rows if self.mask is not None else ()):
            plate[i, self.nf] = next(q for m, q in self.mask.p.items() if m[:2] == "h_" and q[2] == v or m in ("b3", "b4") and q[2] == v)
        if plate:
            plate[last, 0] = self.mask.p["c_top"]
            for j in range(1, self.nf + 1):
                same[last, j] = 0
            for q in [q for q in same if q[0] < last and q[1] <= self.edge]:
                del same[q]

        def node(i, j):
            while (i, j) in same:
                j = same[i, j]
            if (i, j) not in ids:
                p = np.array(plate[i, j]) if (i, j) in plate else self.S.at(self.q[i, j], Z[i])
                if j in (0, k - 1):
                    p[0] = 0.0
                p[2] = Z[i]
                ids[i, j] = len(pts); pts.append(p)
            return ids[i, j]

        def have(i, j):
            return (j <= self.edge or self.far[i]) and (i <= self.brow or j in half)
        T, vis, mat = [], [], []

        def cell(r):
            """r: (i, j) corners, counterclockwise seen from outside"""
            v = [node(*c) for c in r]
            keep = [x for x in range(len(r)) if v[x] != v[x - 1]]
            if len(set(v)) < 3 or len(keep) < 3:
                return
            r, v = [r[x] for x in keep], [v[x] for x in keep]
            if len(r) == 3:
                T.append(v); vis.append(7); mat.append(self.paint([r])[0])
                return
            best = None
            for d in ((0, 1, 2, 3), (1, 2, 3, 0)):
                t = [[r[d[0]], r[d[1]], r[d[2]]], [r[d[0]], r[d[2]], r[d[3]]]]
                e = sum(self.fit(x) for x in t)
                if best is None or e < best[0]:
                    best = e, t
            c1, c2, pure = self.paint(best[1], both=True)
            other = None
            for d in ((0, 1, 2, 3), (1, 2, 3, 0)):
                t = [[r[d[0]], r[d[1]], r[d[2]]], [r[d[0]], r[d[2]], r[d[3]]]]
                a, b, g = self.paint(t, both=True)
                if a != b and g > 0.2 and (other is None or g > other[0]):
                    other = g, t, a, b
            if other:
                _, t, a, b = other
                for x, c in zip(t, (a, b)):
                    T.append([node(*y) for y in x]); vis.append(7); mat.append(c)
                return
            c = self.paint([r])[0]
            x, y = best[1]
            T.append([node(*w) for w in x]); vis.append(3); mat.append(c)
            T.append([node(*w) for w in y]); vis.append(6); mat.append(c)
        for i in range(n - 1):
            js = [j for j in range(k) if have(i, j) and (j <= self.edge or True)]
            for j in range(k - 1):
                if i < last and j < self.nf:
                    continue
                if i >= self.brow and (j not in half):
                    continue
                if j >= self.edge and not self.far[i]:
                    continue
                o = j + 1 if i < self.brow else half[half.index(j) + 1]
                if j < self.edge:
                    if i == self.brow and o > j + 1:  # columns that end here lean on the next corner
                        s = list(range(j, o + 1))
                        h = len(s) // 2
                        for x in range(h):
                            cell([(i, s[x]), (i, s[x + 1]), (i + 1, j)])
                        cell([(i, s[h]), (i, o), (i + 1, o), (i + 1, j)]) if o - s[h] == 1 else None
                    else:
                        cell([(i, j), (i, o), (i + 1, o), (i + 1, j)])
                    continue
                up = next(u for u in range(i + 1, n) if self.far[u])
                if j == self.edge and up > i + 1:  # rows that end here lean on the next corner
                    s = list(range(i, up + 1))
                    h = (len(s) - 1) // 2
                    for x in range(h):
                        cell([(s[x], j), (i, o), (s[x + 1], j)])
                    cell([(s[h], j), (i, o), (up, o), (s[h + 1], j)])
                    for x in range(h + 1, len(s) - 1):
                        cell([(s[x], j), (up, o), (s[x + 1], j)])
                else:
                    cell([(i, j), (i, o), (up, o), (up, j)])
        if plate:
            at = {id(q): c for c, q in plate.items()}
            ids_ = {m: node(*at[id(q)]) for m, q in self.mask.p.items() if id(q) in at}
            for m, q in self.mask.p.items():
                if m not in ids_:
                    ids_[m] = len(pts); pts.append(np.array(q))
            mat[:] = [0] * len(mat)  # everything around the plates is the hood
            for t, v, m in self.mask.cells():
                T.append([ids_[x] for x in t]); vis.append(v); mat.append(m)
        # the crown
        top = [node(n - 1, j) for j in half]
        c = len(pts)
        a, b = pts[top[0]], pts[top[-1]]
        pts.append(np.array([0.0, (a[1] + b[1]) / 2, self.H]))
        for j, (u, v) in zip(half, zip(top[:-1], top[1:])):
            if u == v:
                continue
            T.append([u, v, c]); vis.append(7); mat.append(int(self.lab[min(int(self.q[n - 1, j] / DA), NA - 1), min(int(Z[-1]), self.S.nz - 1)]))
        if plate:
            plates.orient(T, vis)
            bottom = [ids_["c_z0"], ids_["k_z0"], ids_["j_z0"]] + [node(0, j) for j in range(self.nf, k)]
            return np.array(pts), np.array(T), np.array(vis), np.array(mat), list(dict.fromkeys(bottom))
        bottom = list(dict.fromkeys(node(0, j) for j in range(k) if have(0, j)))
        return np.array(pts), np.array(T), np.array(vis), np.array(mat), bottom

    def spots(self, r):
        """places spread over a triangle or a four-sided cell, as (angle, height) and as flat points"""
        q = np.array([[self.q[i, j], self.Z[i]] for i, j in r])
        p = self.S.at(q[:, 0], q[:, 1])
        out, flat = [], []
        for t in ([0, 1, 2], [0, 2, 3])[:len(r) - 2]:
            u, v = np.meshgrid((np.arange(9) + .5) / 9, (np.arange(9) + .5) / 9)
            m = u + v < 1
            w = np.stack([1 - u[m] - v[m], u[m], v[m]], 1)
            out.append(w @ q[t]); flat.append(w @ p[t])
        return np.vstack(out), np.vstack(flat)

    def fit(self, r):
        s, flat = self.spots(r)
        e = ((self.S.at(s[:, 0], s[:, 1]) - flat) ** 2).sum(1)
        p = flat
        return float(np.minimum(e, CAP ** 2).mean()) * max(np.ptp(s[:, 1]) * np.ptp(p[:, 0] + p[:, 1]), 10)

    def paint(self, parts, both=False):
        h = []
        for r in parts:
            s, _ = self.spots(r)
            i = np.clip((s[:, 0] / DA).astype(int), 0, NA - 1); k = np.clip(s[:, 1].astype(int), 0, self.S.nz - 1)
            c = np.bincount(self.lab[i, k], minlength=self.nl).astype(float)
            if self.pal is None or len(self.pal) < 2:
                c[1:3] *= 2.2  # eyes and mouth are small but matter most
            h.append(c)
        if not both:
            return [int(v.argmax()) for v in h]
        whole = h[0] + h[1]
        return int(h[0].argmax()), int(h[1].argmax()), (h[0].max() + h[1].max() - whole.max()) / whole.sum()
