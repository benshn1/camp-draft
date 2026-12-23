"""Human faces: the proven half (straight columns, eyes under a heavy brow, nose wedge, lips,
jaw, ears, big skull cells) is bent until it has the proportions and colors of the model."""
import json
import os

import numpy as np

from .surface import Surface, blur, lab

HERE = os.path.dirname(os.path.abspath(__file__))


def template():
    with open(os.path.join(HERE, "human_half.json")) as fh:
        d = json.load(fh)
    T = np.array(d["tris"], int)
    return np.array(d["pts"], float), T[:, :3], T[:, 3], T[:, 4], d["zones"]


def dense(P, F, n=250000, seed=2):
    t = P[F]
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    c = np.cumsum(a)
    g = np.random.default_rng(seed)
    f = np.minimum(np.searchsorted(c, g.random(n) * c[-1]), len(F) - 1)
    u, v = np.sqrt(g.random(n)), g.random(n)
    return (1 - u)[:, None] * t[f, 0] + (u * (1 - v))[:, None] * t[f, 1] + (u * v)[:, None] * t[f, 2]


def front_line(P, H, x0=0.0, w=0.025):
    """y of the front of the head per 1% of the height, in a strip around x = x0*H"""
    m = np.abs(P[:, 0] - x0 * H) < w * H
    k = np.clip((P[m, 2] / H * 100).astype(int), 0, 99)
    f = np.full(100, np.inf)
    np.minimum.at(f, k, P[m, 1])
    ok = np.isfinite(f)
    if ok.sum() < 20:
        return None
    f = np.interp(np.arange(100), np.where(ok)[0], f[ok])
    return np.convolve(np.pad(f, 1, mode="edge"), [.25, .5, .25], "valid") / H


def landmarks(P, H):
    """nose tip, bridge and the bottom of the nose from the front line; None if there is no human nose"""
    f = front_line(P, H)
    if f is None:
        return None
    best = None
    for k in range(18, 62):
        if f[k] > f[max(0, k - 3):k + 4].min() + 1e-9:
            continue
        up, dn = f[k:k + 26], f[max(0, k - 12):k + 1]
        rise, under = up.max() - f[k], dn.max() - f[k]
        s = min(rise, 0.12) + min(under, 0.08)
        if rise > 0.03 and under > 0.02 and (best is None or s > best[0]):
            bridge = k + int(np.argmax(up))
            best = (s, k, bridge, max(0, k - 12) + int(np.argmax(dn)), rise, under)
    if best is None:
        return None
    _, tip, bridge, base, rise, under = best
    side = front_line(P, H, 0.11, 0.02)
    eye = front_line(P, H, 0.15, 0.03)
    if side is None or eye is None:
        return None
    return dict(tip=tip / 100, bridge=bridge / 100, base=base / 100, y=f[tip],
                rise=rise, under=under, narrow=side[tip] - f[tip],
                socket=eye[max(0, bridge - 5):bridge + 3].max() - f[bridge])


def looks_human(P, H):
    m = landmarks(P, H)
    if m is None:
        return None
    ok = m["narrow"] > 0.06 and 0 < m["socket"] < 0.2 and 0.24 < m["tip"] < (0.47 if m["narrow"] > 0.12 else 0.54) and 0.03 < m["bridge"] - m["tip"] < 0.27
    return m if ok else None


def _cells(F, vis):
    """triangles joined over hidden edges"""
    own, par = {}, list(range(len(F)))

    def root(i):
        while par[i] != i:
            i = par[i]
        return i
    for t, (f, v) in enumerate(zip(F, vis)):
        for k in range(3):
            if not v >> k & 1:
                e = frozenset((f[k], f[(k + 1) % 3]))
                if e in own:
                    par[root(t)] = root(own[e])
                own[e] = t
    return np.array([root(i) for i in range(len(F))])


def fit(P, H, marks, rgb=None):
    """P: dense points of the model's half. Returns pts, tris, vis bits, material ids, palette."""
    Q, F, vis, zone, names = template()
    h0 = Q[:, 2].max()
    t = landmarks(dense(Q, F), h0)
    # rows: chin, under the nose, nose tip, bridge and crown land on the model's own heights
    src = np.array([0, t["base"], t["tip"], t["bridge"], 1.0]) * h0
    dst = np.array([0, marks["base"], marks["tip"], marks["bridge"], 1.0]) * H
    lim = src / h0 * H
    dst = np.clip(dst, lim - 0.16 * H, lim + 0.16 * H)
    for k in range(1, 5):
        dst[k] = max(dst[k], dst[k - 1] + 0.6 * (lim[k] - lim[k - 1]))
    dst[4] = H
    W = Q.copy()
    # every row stays one height, and rows are never closer than two beams can be
    level = np.unique(Q[:, 2])
    z = np.round(np.interp(level, src, dst))
    for k in range(1, len(z)):
        z[k] = max(z[k], z[k - 1] + 6)
    z[-1] = max(H, z[-1]) if z[-1] - H < 1 else H
    for k in range(len(z) - 2, 0, -1):
        z[k] = min(z[k], z[k + 1] - 6)
    W[:, 2] = np.interp(Q[:, 2], level, z)
    W[:, :2] *= H / h0
    c0 = np.array([0, 0.5 * np.ptp(P[:, 1]) + P[:, 1].min(), 0.5 * H])
    W[:, 1] += c0[1] - (W[:, 1].min() + W[:, 1].max()) / 2
    model = Surface(P, c0, rgb)
    for deg, lo, hi in ((16, .72, 1.4), (8, .9, 1.12), (6, .95, 1.06)):
        own = Surface(dense(W, F), c0)
        q = np.log(np.clip(model.R / own.R, lo, hi))
        # under the head there is a neck or a stand, not the head: fade out
        q = blur(q * np.clip((model.el + 52) / 14, 0, 1), deg)
        s = np.exp(model.look(q, *model.angles(W)))
        W[:, 0] *= s
        W[:, 1] = c0[1] + (W[:, 1] - c0[1]) * s
    # everything that is not face lies right on the model: forehead, hair, skull
    free = np.clip((Q[:, 2] / h0 - 0.535) / 0.03, 0, 1)
    free = np.maximum(free, np.clip((Q[:, 1] - 150) / 25, 0, 1) * np.clip((Q[:, 2] - 45) / 20, 0, 1))
    az, el = model.angles(W)
    r = np.linalg.norm(W - c0, axis=1)
    k = 1 + free * (np.clip(model.look(blur(model.R, 3), az, el) / r, 0.7, 1.35) - 1)
    W[:, 0] *= k
    W[:, 1] = c0[1] + (W[:, 1] - c0[1]) * k
    # the nose reaches exactly as far as the model's nose
    tip = np.argmin(np.abs(Q[:, 2] - t["tip"] * h0) + 3 * Q[:, 0] + Q[:, 1])
    dy = np.clip(marks["y"] * H - W[tip, 1], -0.06 * H, 0.06 * H)
    near = np.exp(-((W[:, 2] - W[tip, 2]) / (0.07 * H)) ** 2 - (W[:, 0] / (0.09 * H)) ** 2) * (W[:, 1] < W[tip, 1] + 0.2 * H)
    W[:, 1] += dy * near
    W[:, 1] -= W[:, 1].min()
    W[Q[:, 0] < 0.5, 0] = 0
    return (W, F, vis) + colors(W + [0, P[:, 1].min(), 0], F, vis, zone, names, model)


SKIN, HAIR = np.array([214, 142, 96.]), np.array([78, 52, 36.])


def colors(W, F, vis, zone, names, model):
    z = np.array(names)[zone]
    cell = _cells(F, vis)
    ids, inv = np.unique(cell, return_inverse=True)
    skin, hair, extra, kind = SKIN, HAIR, None, np.where(np.isin(z, ["beard", "ear"]), "skin", z).astype(object)
    if model.rgb is not None:
        az, el = model.angles(W[F].mean(1))
        smooth = np.stack([blur(model.rgb[..., k], 2.5) for k in range(3)], -1)
        c = model.look(smooth, az, el)
        area = np.linalg.norm(np.cross(W[F[:, 1]] - W[F[:, 0]], W[F[:, 2]] - W[F[:, 0]]), axis=1)
        cc = np.array([np.average(c[inv == k], axis=0, weights=area[inv == k]) for k in range(len(ids))])
        cz = np.array([z[inv == k][0] for k in range(len(ids))])
        H = W[:, 2].max()
        mid = np.array([np.average(W[F[inv == k]].mean(1), axis=0, weights=area[inv == k]) for k in range(len(ids))])
        cheek = (cz == "skin") & (mid[:, 1] < 0.45 * H)
        crown = (cz == "hair") & (mid[:, 2] > 0.75 * H)
        skin, hair = np.median(cc[cheek], axis=0), np.median(cc[crown], axis=0)
        L = lab(cc)
        tones = [skin, hair]
        rest = np.min([np.linalg.norm(L - lab(t), axis=1) for t in tones], axis=0) > 45  # hat, band, collar...
        rest &= np.isin(cz, ["skin", "hair", "beard"])
        if rest.sum() >= 5:
            extra = np.median(cc[rest], axis=0)
            tones.append(extra)
        k = np.argmin([np.linalg.norm(L - lab(t), axis=1) for t in tones], axis=0)
        # single odd cells follow their neighbours
        nb = [{} for _ in ids]
        own = {}
        for t, f in enumerate(F):
            for a, b in zip(f, np.roll(f, -1)):
                e = frozenset((a, b))
                if e in own and inv[own[e]] != inv[t]:
                    L = np.linalg.norm(W[a] - W[b])
                    for i, j in ((inv[t], inv[own[e]]), (inv[own[e]], inv[t])):
                        nb[i][j] = nb[i].get(j, 0) + L
                own[e] = t
        free = np.isin(cz, ["skin", "hair", "beard"])
        for _ in range(2):
            for i in np.where(free)[0]:
                v = np.zeros(len(tones))
                for j, L in nb[i].items():
                    if free[j]:
                        v[k[j]] += L
                if v[k[i]] <= 0.46 * v.sum() and v.any():
                    k[i] = int(v.argmax())
        word = np.array(["skin", "hair", "extra"], object)[k]
        kind = np.where(free[inv], word[inv], z).astype(object)
        lips = cc[cz == "lip"].mean(0)
    pal = {"skin": skin, "hair": hair, "extra": extra, "eye": np.array([250, 250, 250.]),
           "brow": np.minimum(hair, skin) * 0.55, "ear": skin * [.72, .62, .6], "lip": skin * [.8, .55, .58]}
    if model.rgb is not None and np.linalg.norm(lab(lips) - lab(skin)) > 12 and lips[0] > lips[1] * 1.15:
        pal["lip"] = lips
    used = [n for n in pal if pal[n] is not None and ((kind == n).any())]
    return np.array([used.index(n) for n in kind]), [(n, tuple(int(v) for v in np.clip(pal[n], 0, 255))) for n in used]
