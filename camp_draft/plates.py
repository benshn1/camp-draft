"""The face of a metal mask: a few large flat plates.

A mask is not a soft face. It has one hard brow plate over the eyes, a nose plate, a cheek plate
under each eye, a lip plate and a chin plate, and between them real steps. This file finds the
edges of those plates on the model (places where the surface jumps forwards or backwards) and
builds every plate from as few cells as possible. All corners lie on shared rows."""
import numpy as np

MASK, DARK, EYE, PLATE, SHADE = 3, 1, 2, 4, 5   # numbers in the palette


class Missing(Exception):
    """an edge that every mask must have was not found"""


class Front:
    """the model seen from the front: how far the surface is, per cm"""

    def __init__(self, P, H):
        self.w, self.h = int(np.ceil(P[:, 0].max())) + 1, int(np.ceil(H)) + 1
        g = np.full((self.w, self.h), np.inf)
        i = np.clip(P[:, 0].round().astype(int), 0, self.w - 1)
        j = np.clip(P[:, 2].round().astype(int), 0, self.h - 1)
        np.minimum.at(g, (i, j), P[:, 1])
        g[~np.isfinite(g)] = np.nan
        p = np.pad(g, 1, mode="edge")  # single points that shine through a gap are no surface
        n = np.stack([p[a:a + self.w, b:b + self.h] for a in range(3) for b in range(3)])
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.g = np.nanmedian(n, axis=0)

    def y(self, x, z, r=1):
        a, b = int(round(float(x))), int(round(float(z)))
        q = self.g[max(0, a - r):a + r + 1, max(0, b - r):b + r + 1]
        q = q[np.isfinite(q)]
        return float(np.median(q)) if len(q) else np.nan

    def step(self, x, lo, hi, forward, least, gap=3):
        """height between lo and hi where the surface jumps, going up: (height, size)"""
        c = self.g[int(round(x))]
        z = np.arange(max(gap, int(lo)), min(self.h - gap - 1, int(hi)) + 1)
        if not len(z):
            return None
        d = c[z + gap - 1] - c[z - gap + 1]
        d = np.where(np.isfinite(d), -d if forward else d, -1e9)
        k = np.where(d >= least)[0]
        if not len(k):
            return None
        k = k[0] + int(np.argmax(d[k[0]:k[0] + 6]))  # the first jump, where it is highest
        return float(z[k]), float(d[k])

    def side(self, z, start):
        """where the hood begins at this height: the last point of the face before it (x, y)"""
        c = np.nanmedian(self.g[:, max(0, int(z) - 1):int(z) + 2], axis=1)
        for x in range(int(start), self.w - 4):
            if c[x] - np.nanmin(c[x + 1:x + 5]) > 7:
                k = max(int(start), x - 1)
                return float(k), float(np.nanmedian(c[max(0, k - 5):max(1, k - 1)]))
        return None


def read(P, S, H):
    """heights and places of the plates, in cm"""
    s = H / 223.0
    F = Front(P, H)
    mid = np.array([F.y(0, z) for z in range(F.h)])
    a, b = int(.24 * H), int(.5 * H)
    tip = a + int(np.nanargmin(mid[a:b]))
    lip = np.nanmedian(mid[int(tip - 18 * s):int(tip - 10 * s)])
    if not lip - mid[tip] > 8 * s:
        raise Missing("nose")
    base = max(z for z in range(int(tip - 18 * s), tip) if mid[z] > mid[tip] + .6 * (lip - mid[tip]))
    m = [q for q in S.marks if .12 * H < np.mean(q) < base - 8 * s]
    mouth = float(np.mean(m[0])) if m else base - 26 * s
    chin = next((z for z in range(int(mouth - 10 * s), 0, -1) if mid[z] > np.nanmedian(mid[int(mouth - 25 * s):int(mouth - 8 * s)]) + 5 * s), 2)
    # the lower edge of the brow plate: going up, the surface jumps forwards
    low = {}
    for x in np.arange(12, 60) * s:
        q = F.step(x, base + 18 * s, .57 * H, True, 7 * s)
        if q:
            low[float(x)] = q[0]
    if len(low) < 14:
        raise Missing("brow")
    x = np.array(list(low)); z = np.array(list(low.values()))
    for _ in range(3):  # one straight line, without the odd ones
        k = np.polyfit(x, z, 1)
        ok = np.abs(z - np.polyval(k, x)) < max(3 * s, np.median(np.abs(z - np.polyval(k, x))) * 2.5)
        x, z = x[ok], z[ok]
    top = []
    for q in np.arange(10, 45) * s:  # and its upper edge: the surface jumps back again
        v = F.step(q, np.polyval(k, q) + 8 * s, np.polyval(k, q) + 34 * s, False, 3 * s)
        if v:
            top.append((q, v[0]))
    t = np.array([k[0], k[1] + 17 * s])
    if len(top) > 9:
        x, z = np.array(top).T
        for _ in range(3):
            t = np.polyfit(x, z, 1)
            ok = np.abs(z - np.polyval(t, x)) <= max(2 * s, 1.5 * np.median(np.abs(z - np.polyval(t, x))))
            x, z = x[ok], z[ok]
    return dict(F=F, s=s, tip=tip, base=base, mouth=mouth, chin=chin, low=k, inner=x.min(), outer=x.max(), top=t,
                mid=mid, lip=lip, apex=S.apex)


class Plates:
    """corners and cells of the plates. Rows run from the floor to the point of the opening."""

    def __init__(self, P, S, H):
        r = self.r = read(P, S, H)
        F, s = r["F"], r["s"]
        R = lambda v: float(round(v))
        ml = r["mouth"] - 1 * s
        e0 = np.polyval(r["low"], 18 * s)
        e3 = np.polyval(r["top"], 40 * s)
        z = dict(z0=0.0, cb=max(r["chin"] + 5 * s, 9 * s), ct=ml - 8 * s, ml=ml, mh=ml + 8 * s, nb=r["base"] + 1 * s,
                 nt=r["base"] + 8 * s, e0=e0, e1=e0 + 9 * s, e2=e0 + 18 * s, e3=max(e3, e0 + 27 * s), top=r["apex"] - 1.5 * s)
        z["f"] = (z["e3"] + z["top"]) / 2
        z = self.z = {k: R(v) for k, v in sorted(z.items(), key=lambda q: q[1])}
        v = list(z.values())
        if min(b - a for a, b in zip(v, v[1:])) < 6 * min(s, 1) or list(z) != ["z0", "cb", "ct", "ml", "mh", "nb", "nt", "e0", "e1", "e2", "e3", "f", "top"]:
            raise Missing("rows")
        self.rows = v
        p = self.p = {}

        def put(n, x, row, y):
            if not np.isfinite(y):
                raise Missing(n)
            p[n] = np.array([x * s, y, z[row]])
        at = lambda x, v, d=0: F.y(x * s, v + d * s, 2)
        mid = lambda v: float(np.nanmedian(r["mid"][max(0, int(v) - 1):int(v) + 2]))
        # the nose plate, from between the eyes to its tip
        tip = r["mid"][r["tip"]]
        put("c_e0", 0, "e0", mid(z["e0"])); put("n_e0", 7, "e0", min(at(6, z["e0"], -3), p["c_e0"][1] + 6 * s))
        put("c_nt", 0, "nt", tip); put("r_nt", 8, "nt", tip + 3 * s)
        put("n_nt", 21, "nt", at(25, z["nt"], 5))
        # upper lip, mouth, lower lip, chin plate
        put("c_nb", 0, "nb", r["lip"]); put("n_nb", 20, "nb", r["lip"] + 2 * s); put("u_nb", 33, "nb", at(30, z["nb"], -5) + 1 * s)
        put("c_mh", 0, "mh", mid(z["mh"] + 5 * s)); put("m_mh", 22, "mh", p["c_mh"][1] + 3 * s); put("v_mh", 34, "mh", at(31, z["mh"]) + 3 * s)
        chin = float(np.nanmedian(r["mid"][int(z["cb"] + 5 * s):int(z["ct"] - 4 * s)]))
        put("c_ml", 0, "ml", p["c_mh"][1] + 5 * s); put("m_ml", 20, "ml", p["c_ml"][1] + 2 * s)
        put("c_ct", 0, "ct", chin - 2 * s); put("k_ct", 20, "ct", chin - 1 * s); put("m_ct", 31, "ct", chin + 9 * s)
        put("c_cb", 0, "cb", chin); put("k_cb", 24, "cb", chin + 2 * s)
        jaw = lambda v: float(np.clip(at(40, v), chin + 20 * s, chin + 34 * s))
        put("j_ct", 43, "ct", jaw(z["ct"])); put("j_cb", 37, "cb", jaw(z["cb"]))
        put("c_z0", 0, "z0", chin + 14 * s); put("k_z0", 22, "z0", chin + 15 * s); put("j_z0", 35, "z0", p["j_cb"][1] + 7 * s)
        # brow plate, and behind its lower edge the eye
        put("b0", 7, "e1", at(12, z["e1"], 2)); put("b1", 17, "e0", at(20, z["e0"], 5)); put("b2", 37, "e1", at(36, z["e1"], 4))
        put("b5", 10, "e2", at(14, z["e2"])); put("b3", 53, "e2", at(46, z["e2"])); put("b4", 41, "e3", at(36, z["e3"], -5) + 3 * s)
        b = np.mean([p[n][1] for n in ("b0", "b1", "b2", "b5")])
        for n in ("b0", "b1", "b2", "b5"):  # one flat plate
            p[n][1] = b + .25 * (p[n][1] - b)
        deep = lambda x: float(np.clip(at(x, z["e0"], 2), b + 15 * s, b + 24 * s))
        put("a_e0", 18, "e0", b + 14 * s); put("p_e0", 28, "e0", deep(28)); put("q_e0", 36, "e0", deep(34)); put("o_e0", 45, "e0", deep(41))
        put("d_e1", 37, "e1", deep(34) + 1 * s); put("o_e1", 45, "e1", deep(41) + 1 * s)
        put("k_nt", 40, "nt", at(38, z["nt"], 6))
        # forehead
        put("c_e1", 0, "e1", min(mid(z["e1"]), b + 8 * s)); put("c_e2", 0, "e2", mid(z["e2"])); put("t_e2", 10, "e2", max(at(4, z["e2"]), b + 8 * s))
        put("c_e3", 0, "e3", mid(z["e3"])); put("t_e3", 20, "e3", at(18, z["e3"], 4)); put("c_f", 0, "f", mid(z["f"])); put("c_top", 0, "top", mid(z["top"] - 5 * s) + 2 * s)
        # where the mask ends and the hood begins, one point on every row
        wall = chin + 45 * s
        for n, x in (("z0", 47), ("cb", 48), ("ct", 50), ("ml", 50), ("mh", 50), ("nb", 51)):
            put("h_" + n, x, n, wall + (8 * s if n == "z0" else 0))
        put("h_nt", 59, "nt", at(54, z["nt"], 5)); put("h_e0", 58, "e0", at(52, z["e0"], -5) + 1 * s)
        p["h_e2"], p["h_e3"] = p["b3"], p["b4"]
        put("h_e1", 57, "e1", (p["b3"][1] + p["h_e0"][1]) / 2 + 2 * s)
        q = F.side(z["f"], 4 * s)
        put("h_f", (q[0] if q else 20 * s) / s, "f", p["c_f"][1] + 1 * s)
        p["h_top"] = p["c_top"]

    CELLS = (
        ("c_z0 k_z0 k_cb c_cb", MASK), ("k_z0 j_z0 j_cb k_cb", MASK), ("j_z0 h_z0 h_cb j_cb", MASK),
        ("c_cb k_cb k_ct c_ct", PLATE), ("k_cb m_ct k_ct", PLATE), ("k_cb j_cb j_ct m_ct", MASK), ("j_cb h_cb h_ct j_ct", MASK),
        ("c_ct k_ct m_ml c_ml", MASK), ("k_ct m_ct m_ml", MASK), ("c_ml m_ml m_mh c_mh", DARK), ("m_ml m_ct m_mh", DARK),
        ("m_ct v_mh m_mh", MASK), ("m_ct j_ct v_mh", MASK), ("j_ct h_ct h_ml", MASK), ("j_ct h_ml v_mh", MASK), ("v_mh h_ml h_mh", MASK),
        ("c_mh m_mh n_nb c_nb", PLATE), ("m_mh v_mh u_nb n_nb", PLATE), ("v_mh h_mh h_nb u_nb", MASK),
        ("c_nb n_nb r_nt c_nt", SHADE), ("n_nb n_nt r_nt", SHADE), ("n_nb u_nb k_nt n_nt", SHADE), ("u_nb h_nb h_nt k_nt", SHADE),
        ("c_nt r_nt n_e0 c_e0", PLATE), ("r_nt n_nt n_e0", MASK),
        ("n_nt a_e0 n_e0", MASK), ("n_nt p_e0 a_e0", PLATE), ("n_nt k_nt q_e0 p_e0", PLATE), ("k_nt o_e0 q_e0", PLATE), ("k_nt h_nt h_e0 o_e0", PLATE),
        ("a_e0 p_e0 d_e1", EYE), ("p_e0 q_e0 d_e1", DARK), ("q_e0 o_e0 d_e1", EYE), ("o_e0 o_e1 d_e1", SHADE),
        ("n_e0 a_e0 b1", SHADE), ("a_e0 d_e1 b2 b1", SHADE), ("d_e1 b3 b2", SHADE), ("d_e1 o_e1 b3", SHADE), ("o_e1 h_e1 b3", MASK), ("o_e0 h_e0 h_e1 o_e1", MASK),
        ("c_e0 n_e0 b0 c_e1", MASK), ("n_e0 b1 b0", MASK), ("c_e1 b0 b5 c_e2", MASK),
        ("b0 b1 b2 b5", PLATE), ("b5 b2 b3 b4", PLATE),
        ("c_e2 b5 t_e2", MASK), ("b5 b4 t_e2", MASK), ("c_e2 t_e2 t_e3 c_e3", MASK), ("t_e2 b4 t_e3", MASK),
        ("c_e3 t_e3 h_f c_f", MASK), ("t_e3 b4 h_f", MASK), ("c_f h_f c_top", MASK))

    def cells(self):
        """triangles by name, with the bits of their visible sides"""
        p = self.p
        n = lambda t: np.cross(p[t[1]] - p[t[0]], p[t[2]] - p[t[0]])
        for q, m in self.CELLS:
            q = q.split()
            if len(q) == 3:
                yield q, 7, m
                continue
            best = None
            for a, b, c, d in (q, q[1:] + q[:1]):
                t = [a, b, c], [a, c, d]
                u, v = n(t[0]), n(t[1])
                w = u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
                if best is None or w > best[0]:
                    best = w, t
            yield best[1][0], 3, m
            yield best[1][1], 6, m


def orient(T, V):
    """all triangles look to the same side of the shell"""
    E = {}
    for t, f in enumerate(T):
        for k in range(3):
            E.setdefault(frozenset((f[k], f[(k + 1) % 3])), []).append(t)
    left = set(range(len(T)))
    while left:
        go = [left.pop()]
        while go:
            t = go.pop()
            f = T[t]
            for k in range(3):
                a, b = f[k], f[(k + 1) % 3]
                for o in E[frozenset((a, b))]:
                    if o in left:
                        g = T[o]
                        if any(g[i] == a and g[(i + 1) % 3] == b for i in range(3)):
                            T[o] = [g[0], g[2], g[1]]
                            v = V[o]
                            V[o] = (4 if v & 1 else 0) | (v & 2) | (1 if v & 4 else 0)
                        left.discard(o)
                        go.append(o)
