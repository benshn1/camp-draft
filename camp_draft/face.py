"""Human faces: a net made for the face of this very model.

features.py finds the eyes, brows, nose, mouth, jaw, hairline and ears. Here every one of them
gets its own row: one exact height, so all exits of a row start on one horizontal line. The
points lie on the model's surface; the lines between the rows follow the edges of the features."""
import numpy as np
from matplotlib.path import Path

from . import features
from .surface import lab

SKIN, HAIR = np.array([214, 142, 96.]), np.array([78, 52, 36.])
NEAR = 6.4   # cm: points of one row are never closer
WIDE = 19    # cm: a wider gap in the face gets a point in the middle


class Face:
    def __init__(self, P, H, marks, rgb=None):
        F = features.find(P, H, marks, rgb)
        if F["chin"] < 7:  # cut right under the chin: a short neck, so that the head can stand
            up = 10.0
            P = P.copy()
            P[:, 2] = up + P[:, 2] * (H - up) / H
            marks = dict(marks, tip=(up + marks["tip"] * (H - up)) / H, base=(up + marks["base"] * (H - up)) / H)
            F = features.find(P, H, marks, rgb)
            F["chin"] = max(F["chin"], up)
            F["cut"] = True
        self.P, self.H, self.F, self.M, self.s = P, H, F, F["maps"], H / 223.0
        self.pts, self.ids, self.T, self.want = [], {}, [], set()
        self.deep = F["deep"]
        e = F["ear"]
        self.ye = (e["y"][0] - 8 * self.s) if e else 0.44 * self.deep
        self.rows()
        self.shape()
        self.chains()
        self.behind()
        self.join()

    # ------------------------------------------------ heights
    def rows(self):
        F, s, H = self.F, self.s, self.H
        g = 7.0
        m, b, e = F["mouth"], F["base"], F["eye"]
        r = dict(ll=m - 8 * s, m=m, lu=m + 8 * s, nb=b, nt=b + 9 * s, e0=e - 6 * s, e1=e + 4 * s)
        w = F["brow"]
        r["b1"] = max(w["low"], r["e1"] + 8 * s) if w else r["e1"] + 9 * s
        r["b1"] = min(r["b1"], r["e1"] + 13 * s)
        r["b2"] = np.clip(w["top"][1], r["b1"] + 8 * s, r["b1"] + 15 * s) if w else r["b1"] + 9 * s
        names = ["ll", "m", "lu", "nb", "nt", "e0", "e1", "b1", "b2"]
        z = [round(r[n]) for n in names]
        k = names.index("e0")  # eyes stay; the others make room
        for i in range(k + 1, len(z)):
            z[i] = max(z[i], z[i - 1] + 8)
        for i in range(k - 1, -1, -1):
            z[i] = min(z[i], z[i + 1] - 8)
        self.z = dict(zip(names, (float(v) for v in z)))
        self.z["c"] = float(round(max(min(F["chin"] + 1, self.z["ll"] - 20), 7)))
        full = [0.0, self.z["c"]] + [self.z[n] for n in names]
        # the hairline: its corners sit on rows of their own
        self.knots = self.hairline()
        top1 = round(H - 13 * s)
        # no details on top: the next row is as low as the hairline allows
        top2 = round(np.clip(max([v for _, v in self.knots], default=0) + 9 * s, H - 43 * s, H - 29 * s))
        hz = sorted(max(v, self.z["b2"] + 8) for _, v in self.knots if self.z["b2"] < v < top2 - g)
        pick = []
        while hz:  # corners at almost one height share a row
            c = [v for v in hz if v - hz[0] <= 9 * s]
            v = float(round(np.mean(c)))
            if not pick or v - pick[-1] >= 8:
                pick.append(v)
            hz = hz[len(c):]
        full += pick + [float(top2), float(top1)]
        out = [full[0]]
        for a, b in zip(full, full[1:]):
            n = int(np.ceil((b - a) / (17 * s) - 0.15)) if a > 0 else 1
            for q in range(1, n):
                out.append(float(round(a + (b - a) * q / n)))
            out.append(b)
        self.Z = out
        self.top = float(H)

    def hairline(self):
        """corners of the hairline: as few as possible, never more than 5 cm off"""
        F, s = self.F, self.s
        h = F["hairline"]
        x = np.where(np.isfinite(h))[0]
        x = x[x <= 0.84 * F["face"]]
        if len(x) < 0.4 * F["face"]:
            return []
        y = np.interp(np.arange(x.max() + 1), x, h[x])
        y = np.array([np.median(y[max(0, i - 2):i + 3]) for i in range(len(y))])
        keep = [0, len(y) - 1]
        while True:
            best = (5.0 * s, None)
            for a, b in zip(keep, keep[1:]):
                for i in range(a + int(7 * s), b - int(7 * s) + 1):
                    d = abs(y[i] - (y[a] + (y[b] - y[a]) * (i - a) / (b - a)))
                    if d > best[0]:
                        best = (d, i)
            if best[1] is None or len(keep) > 7:
                break
            keep = sorted(keep + [best[1]])
        out = [(float(i), float(y[i])) for i in keep]
        for k in range(1, len(out) - 1):  # the locks a little longer than they are, and the gaps deeper
            m = (out[k - 1][1] + out[k + 1][1]) / 2
            out[k] = out[k][0], out[k][1] + float(np.clip(.35 * (out[k][1] - m), -7 * s, 7 * s))
        return out

    # ------------------------------------------------ the features as flat shapes, corners on rows
    def shape(self):
        F, z, f = self.F, self.z, self.F["face"]
        xi, xo = F["eye_x"]
        w = xo - xi
        a, b, c, d = xi, xi + .35 * w, xi + .65 * w, xo
        e0, e1, b1, b2 = z["e0"], z["e1"], z["b1"], z["b2"]
        self.zones = [("eye", [(a, e1), (b, e1), (b + 1, e0)]), ("eye", [(c, e1), (d, e1), (c, e0)]),
                      ("iris", [(b, e1), (c, e1), (c, e0), (b + 1, e0)])]
        brow = F["brow"]
        if brow is not None and brow["slope"] > 4 * self.s:  # an angry brow comes down to the eye
            self.zones.append(("brow", [(max(a - .12 * w, 7 * self.s), e1), (a + .5 * w, b1), (d + .28 * w, b1), (d - .1 * w, b2), (a + .4 * w, b2), (max(a - .3 * w, 7 * self.s), b1)]))
        else:
            self.zones.append(("brow", [(a - .1 * w, b1), (d + .22 * w, b1), (d - .12 * w, b2), (a + .16 * w, b2)]))
        m, lu, ll, xc = z["m"], z["lu"], z["ll"], F["corner"][0]
        drop = F["mouth"] - F["corner"][1]
        self.mood = "down" if drop > 2 * self.s else "up" if drop < -2.5 * self.s else "flat"
        if self.mood == "down":
            up = [(0, lu), (.38 * xc, lu), (.75 * xc, m), (xc, ll), (.47 * xc, m), (0, m)]
            lo = [(0, m), (.47 * xc, m), (xc, ll), (.56 * xc, ll), (0, ll)]
        elif self.mood == "up":
            up = [(0, lu), (.42 * xc, lu), (xc, lu), (.47 * xc, m), (0, m)]
            lo = [(0, m), (.47 * xc, m), (xc, lu), (.8 * xc, m), (.5 * xc, ll), (0, ll)]
        else:
            up = [(0, lu), (.42 * xc, lu), (xc, m), (.5 * xc, m), (0, m)]
            lo = [(0, m), (.5 * xc, m), (xc, m), (.55 * xc, ll), (0, ll)]
        self.zones += [("mouth", up), ("lip", lo)]
        nb, nt = z["nb"], z["nt"]
        under = max(v for v in self.Z if v < nb)
        self.zones.append(("shade", [(0, nb), (.25 * f, nb), (.17 * f, under), (0, under)]))
        self.extra = [((0, nb), (.17 * f, under))]
        self.more = {nt: [0, .13 * f, .27 * f], nb: [0, .25 * f], e0: [0, .13 * f], under: [0, .17 * f]}
        # hair: corners go to the nearest row; long slopes get a point on every row they pass
        self.hair = []
        rows = [v for v in self.Z if v >= b2 + 6]
        for x, h in self.knots:
            q = (x, min(rows, key=lambda v: abs(v - h)))
            if self.hair:
                p = self.hair[-1]
                i, j = rows.index(p[1]), rows.index(q[1])
                step = 1 if j > i else -1
                for k in range(i + step, j, step):
                    t = (rows[k] - p[1]) / (q[1] - p[1])
                    self.hair.append((p[0] + (q[0] - p[0]) * t, rows[k]))
            self.hair.append(q)
        if self.hair:
            t = self.top + 9
            self.zones.append(("hair", self.hair + [(self.hair[-1][0], t), (0, t)]))

    # ------------------------------------------------ points
    def node(self, x, y, z):
        k = (round(float(x)), round(float(y)), float(z))
        if k not in self.ids:
            self.ids[k] = len(self.pts)
            self.pts.append(k)
        return self.ids[k]

    def ring(self, z, deg):
        """points of the outline at one height, seen from its middle (for the top of the head)"""
        P = self.P[np.abs(self.P[:, 2] - z) < 2.5 * self.s]
        c = (np.percentile(P[:, 1], 1) + np.percentile(P[:, 1], 99)) / 2
        a = np.degrees(np.arctan2(P[:, 0], c - P[:, 1]))
        r = np.hypot(P[:, 0], P[:, 1] - c)
        out = []
        for d in deg:
            m = np.abs(a - d) < 7
            q = np.percentile(r[m], 85) if m.sum() > 8 else np.percentile(r, 60)
            out.append((0.0 if d in (0, 180) else q * np.sin(np.radians(d)), c - q * np.cos(np.radians(d))))
        return out

    def edge_x(self, z):
        F, s = self.F, self.s
        w = self.M.side(self.ye, z)
        if z < self.z["ll"]:
            w = min(w, 1.02 * self.M.side(self.ye, self.z["ll"]))
        return w

    def chains(self):
        F, s, M, f = self.F, self.s, self.M, self.F["face"]
        self.front, self.jaw = {}, []
        want = {}   # feature corners per row
        lines = []
        for _, q in self.zones[:len(self.zones) - bool(self.hair)]:
            lines += list(zip(q, q[1:] + q[:1]))
        lines += self.extra + list(zip(self.hair, self.hair[1:]))
        for a, b in lines:
            for x, z in (a, b):
                want.setdefault(z, []).append(x)
        for z, xs in self.more.items():
            want.setdefault(z, []).extend(xs)
        move = {}
        tops = self.Z[-2:]
        tip = min(M.front(0, self.z["nt"]), M.front(0, self.z["nt"] - 4 * s))
        flat = np.median([M.front(0, self.z["lu"] + 3), M.front(.2 * f, self.z["lu"] + 3)])
        tip = min(tip, flat - 10 * s)
        jawed = True
        for z in self.Z[1:]:
            if z in tops:
                self.front[z] = [self.node(*p, z) for p in self.ring(z, (0, 28, 56, 86) if z == tops[0] else (0, 45, 90))]
                continue
            xe = self.edge_x(z)
            end, corner = None, False
            if jawed and z < self.z["ll"]:
                j = float(F["jaw"][int(np.clip(z, 0, len(F["jaw"]) - 1))])
                if j < 0.9 * xe:
                    end, corner = j, True
                else:
                    jawed = False
            xs = [0.0]
            for x in sorted(want.get(z, [])):
                if x - xs[-1] < NEAR:
                    move[x, z] = xs[-1]
                    continue
                xs.append(x)
            if corner:
                xs = [x for x in xs if x < end - NEAR] + [end]
            else:
                x = 0.9 * xe
                if M.front(x, z) < self.ye - 12 * s and x - xs[-1] > NEAR:
                    xs.append(x)
            k = 0
            while k < len(xs) - 1:  # wide gaps get points in between
                n = int(np.ceil((xs[k + 1] - xs[k]) / (WIDE * s)))
                if n > 1:
                    xs[k + 1:k + 1] = [xs[k] + (xs[k + 1] - xs[k]) * i / n for i in range(1, n)]
                k += n
            line = []
            for x in xs:
                y = M.front(x if not (corner and x == end) else x - 2, z)
                if z == self.z["nt"] and x < .1 * f:
                    y = tip
                elif z == self.z["nt"] and x < .2 * f:
                    y = min(y, tip + 4 * s)
                elif z == self.z["nb"] and x < .1 * f:
                    y = tip + 3 * s
                line.append(self.node(x, y, z))
                move[x, z] = move.get((x, z), x)
                self.spot = getattr(self, "spot", {})
                self.spot[x, z] = line[-1]
            if corner:
                self.jaw.append(line[-1])
            else:
                line.append(self.node(xe, self.ye, z))
            self.front[z] = [v for i, v in enumerate(line) if i == 0 or v != line[i - 1]]

        def at(q):
            x = move.get(q, q[0])
            return self.spot.get((x, q[1]))
        for a, b in lines:
            i, j = at(a), at(b)
            if i is not None and j is not None and i != j:
                self.want.add(frozenset((i, j)))

    # ------------------------------------------------ side and back
    def wide(self, rows, pair, tops):
        """the few rows that run right around the head. There are no details at the back, so they lie
        about 30 cm apart; all other rows belong to the face and end at the side of the head."""
        s = self.s
        must = {*pair, *tops}
        c = [0.0] + [v for v in rows if v <= tops[1]]
        best = {0.0: (0.0, None)}
        for n, b in enumerate(c[1:], 1):
            q = []
            for a in c[:n]:
                if a not in best or any(a < v < b for v in must):
                    continue
                g = (b - a) / s
                y = [self.M.back(0, v) for v in np.linspace(a, b, 7)] if a > self.z["nb"] else [0, 0]
                off = np.abs(np.array(y) - np.linspace(y[0], y[-1], len(y))).max() / s
                e = max(0, 30 - g) ** 2 + (max(0, g - 44) if a == 0 else max(0, g - 32)) ** 2 + 2 * min(off, 12) ** 2
                q.append((best[a][0] + e, a))
            if q:
                best[b] = min(q)
        out, b = [], tops[1]
        while b is not None:
            out.append(b)
            b = best[b][1]
        return out[::-1]

    def behind(self):
        F, s, M, H = self.F, self.s, self.M, self.H
        ear = F["ear"]
        rows = self.Z
        tops = rows[-2:]
        pair = []
        if ear:
            a, b = ear["z"]
            lo = min(rows[2:-3], key=lambda v: abs(v - (a + .3 * (b - a))))
            hi = min((v for v in rows[3:-2] if v >= lo + 15 * s), key=lambda v: abs(v - (a + .78 * (b - a))))
            pair = [lo, hi]
        j = max((self.pts[i][2] for i in self.jaw), default=self.z["c"])
        self.far = self.wide([v for v in rows if v > j], pair, tops)
        ref = self.z["nb"]
        self.sides = {}
        for z in self.far[1:]:
            if z in tops:
                d = (114, 137, 160, 180) if z == tops[0] else (125, 155, 180)
                self.sides[z] = [self.node(*p, z) for p in self.ring(z, d)]
                continue
            yb = M.back(0, z)
            if z < ref:
                yb = min(yb, M.back(0, ref) + 9 * s)
                if yb < .8 * M.back(0, ref):  # nothing there (the model ends at the chin): a plain neck
                    yb = .9 * M.back(0, ref)
            cap = 1.03 * M.side(self.ye, self.z["nb"]) if z < self.z["nb"] else 1e9  # no shoulders
            line = []
            if z in pair:
                y0, y1 = ear["y"]
                x = lambda y: min(M.side(y, z), ear["out"] - 7 * s)
                k = pair.index(z)
                line = [(x(y0 - 2), y0), (ear["out"] - (2 * s if k == 0 else 0), y0 + .62 * (y1 - y0)), (x(y1 + 4), y1 + 2)]
                fr = (.8,)
            else:
                fr = (.28, .55, .8)
            for t in fr:
                y = self.ye + t * (yb - self.ye)
                line.append((min(M.side(y, z), cap), y))
            x5 = .42 * F["face"]
            y5 = M.back(x5, z)
            line += [(x5, min(y5, yb - 2) if y5 > .86 * yb else .95 * yb), (0, yb)]
            self.sides[z] = [self.node(*p, z) for p in line]
        self.pair = pair
        # an ear is a detail: right over and under it there is a short row that ends behind it
        self.short = {}
        if pair:
            y0, y1 = ear["y"]
            for a, b in zip(self.far, self.far[1:]):
                v = [q for q in rows if a + 8 <= q <= b - 8 and q > j]
                if v and (a == pair[1]) != (b == pair[0]):
                    q = min(v) if a == pair[1] else max(v)
                    cap = 1.03 * M.side(self.ye, self.z["nb"])
                    self.short[a] = q, [self.node(min(M.side(y, q), cap), y, q) for y in (y0, y1 + 2)]

    # ------------------------------------------------ triangles
    def strip(self, a, b):
        """triangles between a lower chain a and an upper chain b, short lines first"""
        P = np.array(self.pts, float)
        best = {(0, 0): (0.0, None)}
        for i in range(len(a)):
            for j in range(len(b)):
                if i == j == 0:
                    continue
                e = np.linalg.norm(P[a[i]] - P[b[j]])
                if frozenset((a[i], b[j])) in self.want:
                    e = -200.0
                c = []
                if i:
                    c.append((best[i - 1, j][0] + e, (i - 1, j)))
                if j:
                    c.append((best[i, j - 1][0] + e, (i, j - 1)))
                best[i, j] = min(c)
        c = (len(a) - 1, len(b) - 1)
        while best[c][1] is not None:
            p = best[c][1]
            t = [a[p[0]], a[c[0]], b[c[1]]] if p[0] != c[0] else [a[c[0]], b[c[1]], b[p[1]]]
            if len(set(t)) == 3:
                self.T.append(t)
            c = p

    def join(self):
        F, s, M = self.F, self.s, self.M
        p = lambda i: np.array(self.pts[i], float)
        rows = self.Z[1:]
        for a, b in zip(rows, rows[1:]):
            self.strip(self.front[a], self.front[b])
        top = self.Z[-1]
        r = self.front[top] + self.sides[top]
        c = self.ring(top, (0, 180))
        peak = self.node(0, (c[0][1] + c[1][1]) / 2, self.top)
        for a, b in zip(r, r[1:]):
            self.T.append([a, b, peak])
        # under the jaw: from its edge back to the neck
        n0 = len(self.T)
        chin = self.front[rows[0]]
        jaw = self.jaw if self.jaw else [chin[-1]]
        k = next(v for v in rows if v > self.pts[jaw[-1]][2])  # here the jaw runs into the neck
        K = self.front[k][-1]
        y0 = p(chin[0])[1]
        yn = M.front(0, 2)
        if F.get("cut") or not y0 + 14 * s < yn < y0 + 45 * s:
            yn = y0 + 29 * s
        z0 = self.pts[chin[0]][2]
        x1 = min(.6 * p(jaw[0])[0] + 12 * s, .42 * F["face"])
        neck = [self.node(0, yn, z0), self.node(x1, yn + 6 * s, z0)]
        edge = []
        for i in jaw[1:]:
            q = p(i) + (p(K) - p(i)) * [.3, .65, 0]
            edge.append(self.node(q[0], max(q[1], yn + 10 * s), self.pts[i][2]))
        self.strip(neck, chin)
        last = neck[-1]
        for a, b, m in zip(jaw, jaw[1:], edge):
            self.T += [[last, m, b], [last, b, a]]
            last = m
        self.T.append([last, K, jaw[-1]])
        self.under = set(range(n0, len(self.T)))
        self.neck = [*neck, *edge, K]
        # the neck, straight down to the floor
        low = self.far[1]
        kn = p(K)
        floor = [self.node(*p(i)[:2], 0) for i in neck + edge]
        if not edge or np.hypot(*(p(edge[-1]) - kn)[:2]) > 8:
            floor.append(self.node(kn[0], kn[1], 0))
        else:
            floor[-1] = self.node(kn[0], kn[1], 0)
        self.strip(floor, self.neck)
        self.sides[0.0] = [self.node(*p(i)[:2], 0) for i in self.sides[low]]
        self.floor = floor + self.sides[0.0]
        # around the head, between rows that go all the way
        for a, b in zip(self.far, self.far[1:]):
            left = [floor[-1]] if a == 0 else [self.front[a][-1]]
            left += [self.front[v][-1] for v in rows if (a < v <= b) and v >= k]
            A, B = self.sides[a], self.sides[b]
            left = [v for i, v in enumerate(left) if i == 0 or v != left[i - 1]]
            if a not in self.short:
                self.strip([A[0], B[0]], left)
                self.strip(A, B)
                continue
            z, L = self.short[a]
            n, m = (3, 2) if a in self.pair else (2, 3)  # points of both rows that belong to the ear
            k0 = next(i for i, v in enumerate(left) if self.pts[v][2] == z)
            self.strip([A[0], L[0]], left[:k0 + 1])
            self.strip([L[0], B[0]], left[k0:])
            self.strip(A[:n], L)
            self.strip(L, B[:m])
            self.strip([A[n], B[m]], [A[n - 1], L[1], B[m - 1]])
            self.strip(A[n:], B[m:])

    # ------------------------------------------------ colors
    def colors(self, rgb):
        P, F, M = np.array(self.pts, float), self.F, self.M
        T = np.array(self.T)
        skin, hair = SKIN.copy(), HAIR.copy()
        kinds = []
        if rgb is not None:
            f = F["face"]
            cheek = M.rgb[int(.3 * f):int(.75 * f), int(F["base"]):int(F["eye"] - 8)].reshape(-1, 3)
            skin = np.nanmedian(cheek, axis=0)
            q = rgb[self.P[:, 2] > .84 * self.H]
            hair = np.median(q, axis=0)
        ls, lh = lab(skin), lab(hair)
        two = rgb is not None and np.linalg.norm(ls - lh) > 14
        lit = lambda v: v
        if rgb is not None and skin.max() < 135:  # a texture that is almost black: more light on it
            more = min(1.8, 150 / max(skin.max(), 1))
            lit = lambda v: np.clip(np.asarray(v) * more, 0, 255)
        ear = {self.sides[z][1] for z in self.pair}
        for n, t in enumerate(T):
            w = P[t]
            c = w.mean(0)
            k = None
            if n in self.under or (w[:, 2] <= self.pts[self.neck[-1]][2]).all() and not set(t.tolist()) & set(self.front[self.Z[1]]) and c[1] > self.ye * .5 and c[2] < self.z["ll"]:
                k = "shade" if n in self.under else "skin"
            elif w[:, 1].max() <= self.ye + 12 * self.s:
                for name, poly in self.zones:
                    if Path(poly).contains_point((c[0], c[2])):
                        k = name
                        break
                if k is None and self.hair and c[0] < self.hair[-1][0] and c[2] > self.z["b2"]:
                    k = "skin"
                if k is None and c[0] < F["eye_x"][1] and self.z["e0"] < c[2] < self.z["b2"]:
                    k = "skin"  # the eyelid: a brow of the model that reaches lower is no hair
            if k is None and set(t.tolist()) & ear:
                k = "ear"
            if k is None:
                k = "skin"
                if two:
                    a = np.cross(w[1] - w[0], w[2] - w[0])
                    a /= np.linalg.norm(a) + 1e-9
                    g, u = (M.C, 0) if a[1] < -.72 else (M.Cb, 0) if a[1] > .72 else (M.Cs, 1)
                    vote = []
                    for q in np.vstack([w.mean(0), (w + 2 * w.mean(0)) / 3, (w + np.roll(w, 1, 0)) / 2 * .8 + w.mean(0) * .2]):
                        i, j = int(np.clip(q[u], 0, g.shape[0] - 1)), int(np.clip(q[2], 0, g.shape[1] - 1))
                        e = g[max(0, i - 2):i + 3, max(0, j - 2):j + 3].reshape(-1, 3)
                        e = e[np.isfinite(e[:, 0])]
                        if len(e):
                            e = np.median(e, axis=0)
                            vote.append(np.linalg.norm(e - lh) < np.linalg.norm(e - ls))
                    if vote and np.mean(vote) > .5:
                        k = "hair"
                elif rgb is None and self.hair and c[2] > (self.hair[-1][1] if c[1] < .6 * self.deep else self.z["nt"]):
                    k = "hair"
            if k == "hair" and c[2] < self.z["nb"] - 8 and c[1] > self.ye + 4:
                k = "skin"  # a collar or a shadow, not hair
            kinds.append(k)
        # single odd cells follow their neighbours (a beard is one patch)
        E = {}
        for t, q in enumerate(T):
            for i in range(3):
                E.setdefault(frozenset((q[i], q[(i + 1) % 3])), []).append(t)
        near = [[] for _ in T]
        for e, u in E.items():
            if len(u) == 2:
                i, j = e
                w = np.linalg.norm(P[i] - P[j])
                near[u[0]].append((u[1], w)); near[u[1]].append((u[0], w))
        free = {"skin", "hair"}
        for _ in range(4):
            old = list(kinds)
            for t in range(len(T)):
                v = {"skin": 0.0, "hair": 0.0}
                for o, w in near[t]:
                    if old[o] in free and frozenset(set(T[t]) & set(T[o])) not in self.want:
                        v[old[o]] += w
                if old[t] in free and not any(frozenset((T[t][i], T[t][(i + 1) % 3])) in self.want for i in range(3)):
                    other = "hair" if old[t] == "skin" else "skin"
                    if v[other] > 1.25 * v[old[t]]:
                        kinds[t] = other
        lips = skin * [.92, .78, .66]
        if F.get("lips"):
            q = M.rgb[:int(.2 * F["face"]), int(F["lips"]) - 1:int(F["lips"]) + 2].reshape(-1, 3)
            lips = np.nanmedian(q, axis=0)
        brow = np.minimum(hair, skin) * .62
        pal = dict(skin=lit(skin), hair=lit(hair), brow=lit(brow), eye=np.array([250, 250, 250.]), iris=lit(np.minimum(brow, 50)) * .8,
                   mouth=lit(lips) * .62, lip=lit(lips), shade=lit(skin) * .72, ear=lit(skin) * .84)
        used = [n for n in pal if n in kinds]
        return [used.index(k) for k in kinds], [(n, tuple(int(v) for v in np.clip(pal[n], 0, 255))) for n in used]

    def lines(self, mats):
        """which lines are beams: all of them but the helper diagonals of cells that are nearly flat"""
        P, T = np.array(self.pts, float), self.T
        E = {}
        for t, f in enumerate(T):
            for k in range(3):
                E.setdefault(frozenset((f[k], f[(k + 1) % 3])), []).append((t, k))
        n = np.array([np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]]) for f in T])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        V, used, c = [7] * len(T), set(), []
        for e, u in E.items():
            a, b = tuple(e)
            if len(u) != 2 or mats[u[0][0]] != mats[u[1][0]] or P[a][2] == P[b][2] or e in self.want:
                continue
            o = [next(v for v in T[t] if v not in e) for t, _ in u]
            bend = np.degrees(np.arccos(np.clip(n[u[0][0]] @ n[u[1][0]], -1, 1)))
            if P[o[0]][2] != P[o[1]][2] and bend < 32:
                c.append((bend - .25 * np.linalg.norm(P[a] - P[b]), u))
        for _, u in sorted(c, key=lambda q: q[0]):
            if u[0][0] in used or u[1][0] in used:
                continue
            used |= {u[0][0], u[1][0]}
            for t, k in u:
                V[t] &= ~(1 << k)
        return V


def fit(P, H, marks, rgb=None):
    """P: points of the model's half. Returns points, triangles, visible sides, materials, palette, floor ring."""
    k = 223.0 / H if H < 200 else 1.0  # a small head gets the same details, only closer together
    f = Face(P * k, H * k, marks, rgb)
    mats, pal = f.colors(rgb)
    vis = f.lines(mats)
    W = np.array(f.pts, float)
    W[:, 1] -= W[:, 1].min()
    W /= k
    return W, np.array(f.T), np.array(vis), np.array(mats), pal, f.floor
