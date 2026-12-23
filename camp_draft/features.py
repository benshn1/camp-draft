"""Finds the features of a face on the model itself: eyes, brows, nose, mouth, jaw, hairline, ears.

Everything is read from flat maps with one value per square centimetre: how far to the front the
surface is (seen from the front), how wide it is (seen from the side), and its color."""
import numpy as np

from .surface import lab


def _grid(u, v, w, shape, lowest=True):
    """per cell of 1 x 1 cm the lowest (or highest) w and the index of that point"""
    i = np.floor(u).astype(int); j = np.floor(v).astype(int)
    ok = np.where((i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1]))[0]
    o = ok[np.argsort(-w[ok] if lowest else w[ok], kind="stable")]
    g = np.full(shape, np.nan); k = np.full(shape, -1)
    g[i[o], j[o]] = w[o]; k[i[o], j[o]] = o
    return g, k


def _smooth(g, r):
    """mean over a (2r+1) square, empty cells left out"""
    ok = np.isfinite(g).astype(float)
    a = np.where(ok > 0, g, 0.0)
    one = np.ones(2 * r + 1)
    for ax in (0, 1):
        a = np.apply_along_axis(lambda q: np.convolve(q, one, "same"), ax, a)
        ok = np.apply_along_axis(lambda q: np.convolve(q, one, "same"), ax, ok)
    return np.where(ok > 0, a / np.maximum(ok, 1e-9), np.nan)


def _mend(g, r=1):
    """single holes and stray points: the middle value of the neighbours"""
    n = [np.roll(np.roll(g, i, 0), j, 1) for i in range(-r, r + 1) for j in range(-r, r + 1)]
    m = np.nanmedian(np.array(n), axis=0)
    full = np.isfinite(np.array(n)).sum(0) >= 5
    return np.where(full, m, np.nan)


class Maps:
    def __init__(self, P, H, rgb=None):
        self.H = H
        self.nz = int(np.ceil(H)) + 1
        self.nx = int(np.ceil(P[:, 0].max())) + 2
        self.ny = int(np.ceil(P[:, 1].max())) + 2
        x, y, z = P.T
        self.D, k = _grid(x, z, y, (self.nx, self.nz))                 # front: y at (x, z)
        self.X, ks = _grid(y, z, x, (self.ny, self.nz), False)         # side: x at (y, z)
        self.B, kb = _grid(x, z, y, (self.nx, self.nz), False)         # back: y at (x, z)
        self.D, self.X, self.B = _mend(self.D), _mend(self.X), _mend(self.B)
        self.C = self.Cs = self.Cb = None
        if rgb is not None:
            L = lab(rgb)
            self.C, self.Cs, self.Cb = (np.where(q[..., None] >= 0, L[q], np.nan) for q in (k, ks, kb))
            self.rgb = np.where(k[..., None] >= 0, rgb[k], np.nan)
            self.rgbs = np.where(ks[..., None] >= 0, rgb[ks], np.nan)

    def _look(self, g, u, z, r=1):
        i, j = int(np.clip(u, 0, g.shape[0] - 1)), int(np.clip(z, 0, g.shape[1] - 1))
        for s in (r, 2, 4, 7, 11, 18):
            w = g[max(0, i - s):i + s + 1, max(0, j - s):j + s + 1]
            if np.isfinite(w).any():
                return float(np.nanmedian(w))
        return float(np.nanmedian(g))

    def front(self, x, z):
        return self._look(self.D, x, z)

    def side(self, y, z):
        return self._look(self.X, y, z)

    def back(self, x, z):
        return self._look(self.B, x, z)


def _peak(v, lo, hi, share=0.55):
    """the lowest strong local top of v between lo and hi"""
    lo, hi = int(max(lo, 1)), int(min(hi, len(v) - 1))
    w = v[lo:hi]
    if not np.isfinite(w).any():
        return None
    top = np.nanmax(w)
    for k in range(lo, hi):
        if v[k] >= share * top and v[k] == np.nanmax(v[max(lo, k - 5):min(hi, k + 6)]):
            return k
    return None


def find(P, H, marks, rgb=None):
    """dict of features in cm; marks: nose tip and nose base as shares of the height"""
    M = Maps(P, H, rgb)
    D = M.D
    s = H / 223.0
    F = dict(maps=M, scale=s)
    tip = marks["tip"] * H
    # the bottom of the nose: walking down from the tip, the front steps back to the lip
    f = np.array([M.front(0, z) for z in range(int(tip) + 1)])
    lo = max(0, int(tip - 17 * s))
    back = f[lo:int(tip) + 1].max() - f[int(tip) - 1:].min()
    base = next((z for z in range(int(tip), lo, -1) if f[z] - f[int(tip)] > 0.45 * back), lo) + 1.0
    base = float(np.clip(base, tip - 15 * s, tip - 3 * s))
    deep = M.back(0, tip + 25 * s)   # from the face to the back of the head
    d = D - _smooth(np.where(D < np.nanmin(D) + 0.55 * H, D, np.nan), int(7 * s))   # hollows are positive

    # ------------------------------------------------ eyes: the first deep hollow beside the nose, above its tip
    band = slice(int(12 * s), int(36 * s))
    v = np.nanmean(np.clip(d[band], -3, 6), axis=0)
    v = np.convolve(np.nan_to_num(v), np.ones(5) / 5, "same")
    eye = _peak(v, tip + 10 * s, tip + 48 * s) or int(tip + 24 * s)
    face = np.nanmedian([_width(M, z) for z in range(int(base), int(eye))])  # half width of the face
    F.update(face=face, deep=deep)
    xe, half = 0.46 * face, 0.23 * face

    # ------------------------------------------------ with colors: the brow, a dark band over the eye
    brow = None
    if M.C is not None:
        cheek = M.C[int(.3 * face):int(.75 * face), int(base):int(tip + 4)].reshape(-1, 3)
        skin = np.nanmedian(cheek, axis=0)
        far = np.linalg.norm(M.C - skin, axis=2)
        F["skin"], F["far"] = skin, far
        dark = (far > 13) & (M.C[..., 0] < skin[0] - 7)
        F["dark"] = dark
        # the eye itself: pupil and white differ from the skin
        z0, z1 = int(eye - 9 * s), int(eye + 9 * s)
        spot = far[int(.18 * face):int(.8 * face), z0:z1] > 16
        rows = []
        for x in range(int(.15 * face), int(.86 * face)):
            up = np.where(dark[x, int(eye + 2 * s):int(eye + 34 * s)])[0]
            if len(up) >= 3:
                runs = np.split(up, np.where(np.diff(up) > 2)[0] + 1)
                run = max(runs, key=len)  # the pupil is a shorter dark run under the brow
                if 4 <= len(run) <= 24 * s:
                    rows.append((x, run[0] + eye + 2 * s, run[-1] + eye + 3 * s))
        if len(rows) >= 0.3 * face:
            brow = np.array(rows)
    F["brow"] = None
    if brow is not None:
        n = len(brow)
        a, b, c = brow[:max(3, n // 5)], brow[n // 3:2 * n // 3], brow[-max(3, n // 6):]
        F["brow"] = dict(inner=(a[0, 0], np.median(a[:, 1])), top=(np.median(b[:, 0]), np.median(b[:, 2])), low=np.median(b[:, 1]), slope=float(np.median(b[:, 1:].mean(1)) - np.median(a[:, 1:].mean(1))),
                         outer=(c[-1, 0], np.median(c[:, 1:].mean(1))))
    F.update(eye=float(eye), eye_x=(xe - half, xe + half), tip=tip, base=base)

    # ------------------------------------------------ mouth: the crease between nose and chin
    m = np.nanmean(np.clip(d[:int(14 * s)], -3, 5), axis=0)
    m = np.convolve(np.nan_to_num(m), np.ones(3) / 3, "same")
    lo = base - 58 * s
    if M.C is not None:  # painted lips: the reddest band
        red = M.C[:int(12 * s), :, 1]
        q = np.nanmedian(red, axis=0) - F["skin"][1]
        q = np.convolve(np.nan_to_num(q), np.ones(5) / 5, "same")
        k = int(max(lo, 6)) + int(np.argmax(q[int(max(lo, 6)):int(base - 9 * s)]))
        F["lips"] = float(k) if q[k] > 12 else None
    else:
        F["lips"] = None
    a, b = int(max(lo, 8 * s)), int(base - 9 * s)
    if F["lips"]:
        a, b = int(F["lips"] - 7 * s), int(F["lips"] + 7 * s)
    # the mouth is the crease nearest to its usual place (0.45 of the way from the nose to the chin)
    tops = [k for k in range(a, b) if m[k] == m[max(0, k - 4):k + 5].max() and m[k] > 0.15]
    F["mouth_tops"] = [(k, round(float(m[k]), 2)) for k in tops]
    F["d"] = d

    # ------------------------------------------------ chin and jaw: where the surface jumps back to the neck
    jaw = {}
    for z in range(1, int(base)):
        row = D[:, z]
        last = None
        for x in range(0, M.nx):
            if not np.isfinite(row[x]):
                if last is not None and x - last > 3:
                    break
                continue
            if last is not None and row[x] - row[last] > 14 * s * max(1, x - last) ** .5:
                break
            if last is not None and row[x] > np.nanmin(row[:6]) + 0.24 * H if np.isfinite(row[:6]).any() else False:
                break
            if last is None and row[x] > np.nanmin(D[:4, int(base) - 20:int(base)]) + 34 * s:
                break
            last = x
        jaw[z] = -1 if last is None else last
    j = np.array([jaw[z] for z in sorted(jaw)])
    j = np.array([np.median(j[max(0, k - 3):k + 4]) for k in range(len(j))])
    chin = next((k for k in range(len(j)) if (j[k:k + 4] > 3).all()), 0) + 1
    F["chin"] = float(chin); F["jaw"] = j
    usual = base - 0.42 * (base - chin)
    F["mouth"] = float(max(tops, key=lambda k: min(m[k], 2.0) - 0.09 * abs(k - usual) / s)) if tops else float(F["lips"] or usual)
    # follow the crease to the corner of the mouth
    z, end, path = F["mouth"], 0, []
    for x in range(0, int(.8 * face)):
        w = d[max(0, x - 1):x + 2, int(z - 4):int(z + 4)]
        w = np.nanmean(w, axis=0) if np.isfinite(w).any() else np.array([0.])
        k = int(np.nanargmax(np.nan_to_num(w, nan=-9)))
        if np.nan_to_num(w)[k] < 0.25:
            if x - end > 5:
                break
            continue
        z = 0.3 * z + 0.7 * (int(z - 4) + k + .5); end = x; path.append((x, z))
    F["corner"] = (float(np.clip(end, .38 * face, .66 * face)), float(np.median([q[1] for q in path[-4:]])) if path else F["mouth"])

    # ------------------------------------------------ hairline: lowest hair over the brows, per cm
    line = np.full(int(face * 1.1), np.nan)
    for x in range(len(line)):
        start = int(eye + (22 if F["brow"] is None else 0) * s)
        if F["brow"] is not None:
            near = brow[np.abs(brow[:, 0] - x) < 2]
            start = int((near[:, 2].max() if len(near) else F["brow"]["low"] if x < face * .8 else eye) + 3)
        if M.C is not None:
            q = F["dark"][x, start:]
            r = np.convolve(q, np.ones(7), "valid")
            k = np.where((r >= 6) & q[:len(r)])[0]
            if len(k):
                line[x] = start + k[0]
        else:  # no colors: the edge of a helmet or a fringe steps out to the front
            r = D[x, start - 14:]
            step = r[:-3] - r[3:]
            k = np.where(step > 5 * s)[0]
            if len(k):
                line[x] = start - 14 + k[0] + 2
    F["hairline"] = line

    # ------------------------------------------------ ears: they stand out of the side of the head
    X = M.X
    w = X - _smooth(X, int(16 * s))
    y0, y1 = int(.42 * deep), int(.72 * deep)
    za, zb = int(base - 14 * s), int(eye + 27 * s)
    q = np.where(np.isfinite(w), w, 0)[y0:y1, za:zb]
    q = _smooth(q, 2)
    F["ear"] = None
    if np.nanmax(q) > 2.5:
        hit = np.argwhere(q > 0.45 * np.nanmax(q)) + [y0, za]
        top = np.array(np.unravel_index(np.nanargmax(q), q.shape)) + [y0, za]
        near = hit[(np.abs(hit[:, 0] - top[0]) < 26 * s) & (np.abs(hit[:, 1] - top[1]) < 34 * s)]
        a, b = np.percentile(near, 6, axis=0), np.percentile(near, 94, axis=0)
        F["ear"] = dict(y=(float(a[0]), float(b[0])), z=(float(a[1]), float(b[1])), out=float(np.nanmax(X[int(a[0]):int(b[0]) + 1, int(a[1]):int(b[1]) + 1])), step=float(np.nanmax(q)))
    return F


def _width(M, z):
    """half width of the face at one height: up to where the front turns sharply to the side"""
    r = M.D[:, int(z)]
    f = np.nanmin(r)
    last = None
    for x in range(len(r)):
        if not np.isfinite(r[x]):
            continue
        if last is not None and (r[x] - r[last] < -6 or r[x] - r[last] > 16 or r[x] > f + 0.42 * M.H):  # a cheek guard, the ear or the side
            break
        last = x
    return float(last) if last is not None else np.nan
