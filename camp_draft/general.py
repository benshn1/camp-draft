"""Any other head (mask, skull, hood, animal): even columns and rows around the head, big cells
on the skull and small ones at the face. Every node then slides along the surface until the
flat cells lie on the model and their borders follow its edges and colors."""
import numpy as np

from .surface import N, STEP, color_zones

FACE = 48.0  # degrees from the front that belong to the face


def columns(step_cm, H, width):
    d = np.degrees(np.arctan(step_cm / (0.5 * max(width, 0.6 * H))))
    d = np.clip(d, 5.0, 12.0)
    n = max(4, 2 * int(round(FACE / d / 2)))
    front = np.linspace(0, FACE, n + 1)
    return np.r_[front, 61, 76, 93, 111, 128, 145, 162, 180]


def rows(H, step, line):
    top = 0.62 * H
    n = max(4, 2 * int(round(top / step / 2)))
    low = np.linspace(0, top, n + 1)
    # the row next to a turning point of the front line moves onto it (brow, nose, mouth, chin)
    if line is not None:
        f = line * H
        for k in range(4, 60):
            w = f[k - 4:k + 5]
            if (f[k] == w.min() or f[k] == w.max()) and np.ptp(w) > 0.012 * H:
                z = (k + .5) / 100 * H
                i = 1 + int(np.argmin(np.abs(low[1:-1] - z)))
                if abs(low[i] - z) < 0.45 * step and z - low[i - 1] > 6 and low[i + 1] - z > 6:
                    low[i] = z
    return np.r_[low, [0.715 * H, 0.81 * H, 0.885 * H, 0.95 * H]]


class Shell:
    def __init__(self, sf, H, step, line, weight_color=1.0):
        self.sf, self.H = sf, H
        self.lab, self.pal = color_zones(sf)
        self.W = sf.weight()
        width = 2 * sf.P[..., 0].max()
        self.A, self.Z = columns(step, H, width), rows(H, step * 1.1, line)
        self.place()
        self.blocks()

    # ------------------------------------------------ start: a node on every row x column
    def place(self):
        sf, zc = self.sf, self.sf.c[2]
        el = np.linspace(-89, 89, 357)
        node = np.zeros((len(self.Z), len(self.A), 2))
        for j, a in enumerate(self.A):
            c = sf.at(np.full(len(el), min(max(a, .75), 179.25)), el)
            rad = np.hypot(c[:, 0], c[:, 1] - sf.c[1])
            low = (el < 0) & (rad > 0.55 * rad[el < 0].max())
            zlow = c[low, 2].min()
            for i, z in enumerate(self.Z):
                zt = z if z >= zc else zlow + z * (zc - zlow) / zc
                side = (el >= 0) if zt >= zc else (el <= 0)
                e, zz = el[side], c[side, 2]
                if zt < zc:
                    e, zz = e[::-1], zz[::-1]
                    hit = np.where(zz <= zt)[0]
                else:
                    hit = np.where(zz >= zt)[0]
                node[i, j] = a, (e[hit[0]] if len(hit) else e[np.argmin(np.abs(zz - zt))])
            for i in range(1, len(self.Z)):  # rows never cross
                node[i, j, 1] = max(node[i, j, 1], node[i - 1, j, 1] + 2.0)
        self.node = node.reshape(-1, 2)
        self.nj = len(self.A)
        self.node = np.vstack([self.node, [[0.0, 90.0]]])  # the crown
        self.start = self.node.copy()
        self.crown = len(self.node) - 1

    def xyz(self, q):
        q = np.asarray(q, float)
        p = self.sf.at(np.clip(q[..., 0], 0, 180), np.clip(q[..., 1], -89.9, 89.9))
        flat = (q[..., 0] <= 0) | (q[..., 0] >= 180) | (q[..., 1] >= 90)
        p[..., 0] = np.where(flat, 0, p[..., 0])
        return p

    # ------------------------------------------------ which cells: 2x2 blocks, split where needed
    def ring(self, i, j, di, dj):
        nj = self.nj
        s = [(i, j + k) for k in range(dj)] + [(i + k, j + dj) for k in range(di)]
        s += [(i + di, j + dj - k) for k in range(dj)] + [(i + di - k, j) for k in range(di)]
        return [a * nj + b for a, b in s]

    def blocks(self):
        I, J = len(self.Z) - 1, self.nj - 1
        face = np.searchsorted(self.A, FACE - .1)
        out = []
        low = 0.62 * self.H
        for j in range(0, J, 2):
            i = 0
            while i < I:
                di = 2
                if j >= face:  # behind the face rows are closer together: join them to big cells
                    q = self.xyz(self.node[[k * self.nj + j + 1 for k in range(I + 1)]])
                    while i + di < I and (np.linalg.norm(q[i + di] - q[i]) < 26 or np.linalg.norm(q[I] - q[i + di]) < 20):
                        di += 2
                r = self.ring(i, j, di, 2)
                e, mix = self.cell_cost([r[0], r[2], r[2 + di], r[4 + di]], parts=True)
                if di == 2 and (j < face and self.Z[i + 1] < low or mix > 0.12 and j < face + 2):
                    out += [(i + a, j + b, 1, 1) for a in (0, 1) for b in (0, 1)]
                elif mix > 0.15 or e > 5.0:
                    out += [(i, j, di // 2, 2), (i + di // 2, j, di // 2, 2)]
                else:
                    out.append((i, j, di, 2))
                i += di
        used = set()
        for b in out:
            r = self.ring(*b)
            di, dj = b[2], b[3]
            used |= {r[0], r[dj], r[dj + di], r[2 * dj + di]}
        top = (len(self.Z) - 1) * self.nj
        used |= {top + j for j in range(0, self.nj, 2)}
        self.cells = [[n for n in self.ring(*b) if n in used] for b in out]
        t = [top + j for j in range(self.nj) if top + j in used]
        for k in range(0, len(t) - 1):
            self.cells.append([t[k], t[k + 1], self.crown])
        self.bottom = [j for j in range(self.nj) if j in used]

    # ------------------------------------------------ how well a flat cell fits
    def tri(self, q):
        """(squared distance to the model, color label histogram, area) of one triangle"""
        a, b, c = q
        lo = np.maximum(((np.minimum(np.minimum(a, b), c) + [0, 90]) / STEP - .5).astype(int), 0)
        hi = np.minimum(((np.maximum(np.maximum(a, b), c) + [0, 90]) / STEP + 1.5).astype(int), N)
        s = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
        x, y = self.sf.az[s], self.sf.el[s]
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if d < 1.0:
            return 1e4, None, 0.0
        u = ((b[0] - x) * (c[1] - y) - (b[1] - y) * (c[0] - x)) / d
        v = ((c[0] - x) * (a[1] - y) - (c[1] - y) * (a[0] - x)) / d
        m = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        A, B, C = self.xyz(np.array(q))
        n = np.cross(B - A, C - A)
        L = np.linalg.norm(n)
        if L < 8 or not m.any():
            return (400.0 if L < 8 else 0.0), None, L / 2
        w = self.W[s][m]
        e = ((self.sf.P[s][m] - A) @ (n / L)) ** 2
        return float((np.minimum(e, 400) * w).sum() / w.sum()), np.bincount(self.lab[s][m], w, len(self.pal) if self.pal is not None else 1), L / 2

    def split(self, ring, node):
        """best way to cut a cell into triangles (hidden helper lines)"""
        k = len(ring)
        T = {}

        def cost(a, b, c):
            if (a, b, c) not in T:
                T[a, b, c] = self.tri((node[ring[a]], node[ring[b]], node[ring[c]]))
            e, _, ar = T[a, b, c]
            return e * max(ar, 30)
        best = {}
        for span in range(2, k):
            for a in range(k - span):
                c = a + span
                best[a, c] = min((best.get((a, b), (0,))[0] + best.get((b, c), (0,))[0] + cost(a, b, c), b) for b in range(a + 1, c))
        tris, todo = [], [(0, k - 1)]
        while todo:
            a, c = todo.pop()
            if c - a < 2:
                continue
            b = best[a, c][1]
            tris.append((a, b, c))
            todo += [(a, b), (b, c)]
        return tris, [T[t] for t in tris]

    def cell_cost(self, ring, node=None, parts=False):
        node = self.node if node is None else node
        _, r = self.split(ring, node)
        area = sum(x[2] for x in r) + 1e-6
        err = sum(x[0] * max(x[2], 30) for x in r) / area
        h = [x[1] for x in r if x[1] is not None]
        h = sum(h) if h else np.ones(1)
        mix = 1 - h.max() / (h.sum() + 1e-9)
        if parts:
            return np.sqrt(err), mix
        return (err + 110.0 * mix) * area / 100.0

    # ------------------------------------------------ slide the nodes
    def relax(self, sweeps=6):
        cells_of = {}
        nb = {}
        for c, r in enumerate(self.cells):
            for k, n in enumerate(r):
                cells_of.setdefault(n, []).append(c)
                nb.setdefault(n, set()).update((r[k - 1], r[(k + 1) % len(r)]))
        now = {c: self.cell_cost(r) for c, r in enumerate(self.cells)}
        size = {n: np.maximum(np.mean([np.abs(self.start[n] - self.start[m]) for m in v], 0) * 1.6, 3) for n, v in nb.items()}
        order = [n for n in cells_of if n != self.crown]
        for s in range(sweeps):
            f = 0.36 * 0.75 ** s
            moved = 0
            for n in order:
                q0 = self.node[n].copy()
                edge, floor = q0[0] <= 0 or q0[0] >= 180, n < self.nj
                base = sum(now[c] for c in cells_of[n]) + self.shape(n, q0, nb, size)
                best = (base - 1e-6, None, None)
                for da, de in (((1, 0), (-1, 0), (0, 1), (0, -1)) if s % 2 == 0 else ((.8, .8), (.8, -.8), (-.8, .8), (-.8, -.8))):
                    if floor:  # the lowest row stays down, so the bottom is flat
                        de = 0
                    if edge and da or not (da or de):
                        continue
                    q = q0 + np.array([da, de]) * f * size[n]
                    if not edge and not 2.5 < q[0] < 177.5 or not -88 < q[1] < 88:
                        continue
                    self.node[n] = q
                    new = {c: self.cell_cost(self.cells[c]) for c in cells_of[n]}
                    t = sum(new.values()) + self.shape(n, q, nb, size)
                    if t < best[0]:
                        best = (t, q, new)
                self.node[n] = q0
                if best[1] is not None:
                    self.node[n] = best[1]
                    now.update(best[2])
                    moved += 1
            if moved < 0.03 * len(order):
                break

    def level(self, reach=4.5):
        """nodes at nearly the same height share one horizontal line, still on the surface"""
        used = np.array(sorted({n for r in self.cells for n in r if n != self.crown}))
        z = self.xyz(self.node[used])[:, 2]
        left, lines = np.ones(len(z), bool), []
        while left.any():
            g = max(np.unique(np.round(z[left])), key=lambda g: np.sum(left & (np.abs(z - g) <= reach)))
            m = left & (np.abs(z - g) <= reach)
            t = float(np.round(np.median(z[m])))
            near = [q for q in lines if abs(q - t) < 6]
            t = min(near, key=lambda q: abs(q - t)) if near else t
            lines.append(t)
            left &= ~m
            for n in used[m]:
                q = self.node[n].copy()
                for _ in range(6):
                    p = self.xyz(q)
                    if abs(p[2] - t) < 0.3:
                        break
                    r = np.linalg.norm(p - self.sf.c) * max(np.cos(np.radians(q[1])), 0.35)
                    q[1] = np.clip(q[1] + np.degrees((t - p[2]) / r) * 0.8, -88, 88)
                if abs(self.xyz(q)[2] - t) < 1.0 and abs(q[1] - self.node[n][1]) < 6:
                    self.node[n] = q

    def shape(self, n, q, nb, size):
        """keep rows and columns straight and evenly spaced, no short edges"""
        d = (q - self.start[n]) / size[n]
        c = 4.0 * float(d @ d) + 9.0 * float(np.maximum(np.abs(d) - 0.55, 0).sum())
        m = np.mean([self.node[k] - self.start[k] for k in nb[n]], axis=0) / size[n]
        c += 7.0 * float(((d - m) ** 2).sum())
        p = self.xyz(q)
        for k in nb[n]:
            L = np.linalg.norm(p - self.xyz(self.node[k]))
            if L < 8:
                c += 1.5 * (8 - L) ** 2
        return c

    # ------------------------------------------------ result
    def result(self):
        used = sorted({n for r in self.cells for n in r})
        idx = {n: k for k, n in enumerate(used)}
        P = self.xyz(self.node[used])
        T, vis, mat = [], [], []
        for r in self.cells:
            tr, info = self.split(r, self.node)
            h = [x[1] for x in info if x[1] is not None]
            col = int(np.argmax(sum(h))) if h else 0
            k = len(r)
            for a, b, c in tr:
                T.append([idx[r[a]], idx[r[b]], idx[r[c]]])
                vis.append(sum(1 << q for q, (u, v) in enumerate(((a, b), (b, c), (c, a))) if (v - u) % k in (1, k - 1)))
                mat.append(col)
        return P, np.array(T), np.array(vis), np.array(mat), [idx[n] for n in self.bottom]
