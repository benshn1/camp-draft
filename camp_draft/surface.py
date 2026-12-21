"""The model as seen from a point inside the head: how far the surface is, and which color it
has, in every direction of one half. Everything the builders need is read from these maps."""
import numpy as np

N = 120  # 1.5 degrees per step: az 0 (front) .. 180 (back), el -90 (down) .. 90 (up)
STEP = 180.0 / N


# ---------------------------------------------------------------- small image helpers
def _pad(a, k):
    # both edges in azimuth are the mirror plane, so the map is mirrored there
    w = [(k, k), (k, k)] + [(0, 0)] * (a.ndim - 2)
    return np.pad(a, w, mode="symmetric")


def blur(a, deg):
    s = deg / STEP
    k = max(1, int(3 * s))
    g = np.exp(-0.5 * (np.arange(-k, k + 1) / s) ** 2)
    g /= g.sum()
    b = _pad(a.astype(float), k)
    b = np.apply_along_axis(lambda v: np.convolve(v, g, "valid"), 0, b)
    return np.apply_along_axis(lambda v: np.convolve(v, g, "valid"), 1, b)


def _windows(a, k):
    return np.lib.stride_tricks.sliding_window_view(_pad(a, k), (2 * k + 1, 2 * k + 1), axis=(0, 1))


def mode_filter(lab, k, times=1):
    for _ in range(times):
        w = _windows(lab, k).reshape(N, N, -1)
        lab = np.argmax([(w == c).sum(-1) for c in range(lab.max() + 1)], axis=0)
    return lab


def _fill(a, ok):
    a, ok = a.copy(), ok.copy()
    while not ok.all():
        wo = _windows(ok.astype(float), 1).sum((-1, -2))
        b = np.where(ok[..., None] if a.ndim == 3 else ok, a, 0.0)
        s = _windows(b, 1).sum((-1, -2))
        new = ~ok & (wo > 0)
        a[new] = (s[new].T / wo[new]).T
        ok |= new
    return a


def lab(rgb):
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]])
    x = c @ M.T / [0.9505, 1.0, 1.089]
    f = np.where(x > 0.008856, np.cbrt(np.maximum(x, 1e-9)), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


# ---------------------------------------------------------------- the map
class Surface:
    def __init__(self, pts, center, rgb=None):
        """pts: dense surface points of the half (x >= 0)."""
        self.c = np.asarray(center, float)
        d = pts - self.c
        r = np.linalg.norm(d, axis=1)
        az, el = self.angles(pts)
        i = np.minimum((az / STEP).astype(int), N - 1)
        j = np.minimum(((el + 90) / STEP).astype(int), N - 1)
        k = i * N + j
        R = np.zeros(N * N)
        np.maximum.at(R, k, r)
        ok = (R > 0).reshape(N, N)
        self.coverage = float((ok * self.weight()).sum() / self.weight().sum())
        R = _fill(R.reshape(N, N), ok)
        med = np.median(_windows(R, 1).reshape(N, N, -1), axis=-1)
        self.R = np.where(np.abs(R - med) > 0.06 * med, med, R)
        self.rgb = None
        if rgb is not None:
            top = r > 0.97 * R.reshape(-1)[k]
            n = np.bincount(k[top], minlength=N * N)
            C = np.stack([np.bincount(k[top], rgb[top, q], N * N) for q in range(3)], 1) / np.maximum(n, 1)[:, None]
            self.rgb = _fill(C.reshape(N, N, 3), (n > 0).reshape(N, N))
        a, e = np.meshgrid((np.arange(N) + .5) * STEP, (np.arange(N) + .5) * STEP - 90, indexing="ij")
        self.az, self.el = a, e
        self.P = self.at(a, e)

    def calm(self):
        """close cracks and gaps narrower than a cell, so cells do not fall into them"""
        k = int(round(6 / STEP))
        R = -_windows(-_windows(self.R, k).max((-1, -2)), k).max((-1, -2))
        self.R = blur(R, 1.5)
        self.P = self.at(self.az, self.el)

    @staticmethod
    def weight():
        return np.tile(np.cos(np.radians((np.arange(N) + .5) * STEP - 90)), (N, 1))

    def angles(self, p):
        d = np.asarray(p, float) - self.c
        az = np.degrees(np.arctan2(np.abs(d[..., 0]), -d[..., 1]))
        el = np.degrees(np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1])))
        return az, el

    def look(self, M, az, el):
        """bilinear lookup of map M"""
        u = np.clip(np.asarray(az, float) / STEP - .5, 0, N - 1.001)
        v = np.clip((np.asarray(el, float) + 90) / STEP - .5, 0, N - 1.001)
        i, j = u.astype(int), v.astype(int)
        a, b = u - i, v - j
        if M.ndim == 3:
            a, b = a[..., None], b[..., None]
        return (M[i, j] * (1 - a) * (1 - b) + M[i + 1, j] * a * (1 - b) + M[i, j + 1] * (1 - a) * b + M[i + 1, j + 1] * a * b)

    def at(self, az, el):
        """surface point in a direction"""
        r = self.look(self.R, az, el)
        a, e = np.radians(az), np.radians(el)
        return np.stack([r * np.cos(e) * np.sin(a), self.c[1] - r * np.cos(e) * np.cos(a), self.c[2] + r * np.sin(e)], -1)


def color_zones(sf, most=5, apart=14.0, smallest=0.012):
    """(label map, palette): the few flat colors a painter would use for this model."""
    if sf.rgb is None:
        return np.zeros((N, N), int), None
    w = sf.weight().ravel()
    L = lab(blur(sf.rgb, 1.5)).reshape(-1, 3)
    C = [np.average(L, axis=0, weights=w)]
    for _ in range(most - 1):  # farthest-point start, ignoring tiny specks
        d = np.min([np.linalg.norm(L - c, axis=1) for c in C], axis=0)
        o = np.argsort(-d)
        far = o[np.searchsorted(np.cumsum(w[o]), 0.01 * w.sum())]
        if d[far] < apart:
            break
        C.append(L[far])
    C = np.array(C)
    for _ in range(25):
        k = np.argmin(np.linalg.norm(L[:, None] - C[None], axis=2), axis=1)
        C = np.array([np.average(L[k == q], axis=0, weights=w[k == q]) if (k == q).any() else C[q] for q in range(len(C))])
    while len(C) > 1:  # join colors that look the same
        D = np.linalg.norm(C[:, None] - C[None], axis=2) + 1e9 * np.eye(len(C))
        a, b = np.unravel_index(np.argmin(D), D.shape)
        if D[a, b] >= apart:
            break
        wa, wb = w[k == a].sum() + 1e-9, w[k == b].sum()
        C[a] = (C[a] * wa + C[b] * wb) / (wa + wb)
        C = np.delete(C, b, 0)
        k = np.argmin(np.linalg.norm(L[:, None] - C[None], axis=2), axis=1)
    lm = mode_filter(k.reshape(N, N), 2, 3)
    a, b = int((90 + 74) / STEP), int((90 + 80) / STEP)  # the crown takes the color around it
    lm[:, b:] = np.bincount(lm[:, a:b].ravel()).argmax()
    W = sf.weight()
    size = np.array([W[lm == q].sum() for q in range(len(C))]) / W.sum()
    keep = np.where(size >= smallest)[0]
    if len(keep) < len(C):
        D = np.linalg.norm(L[:, None] - C[keep][None], axis=2)
        lm = mode_filter(np.argmin(D, 1).reshape(N, N), 2, 3)
    else:
        keep = np.arange(len(C))
    flat = sf.rgb.reshape(-1, 3)
    pal = [np.median(flat[lm.ravel() == q], axis=0) if (lm == q).any() else np.array([150.] * 3) for q in range(len(keep))]
    return lm, np.array(pal)
