"""Depth: a color is never only paint on one smooth surface.

Eyes lie inside the head and the surface around them slopes in to them. Hair, beards and helmets
stand in front of the skin with a real ledge: two exits at one height, one behind the other. Brows,
lips and the rims of a mask stand out a little. Nothing moves up or down, so every row stays one line."""
import numpy as np

LEDGE, BEARD = 9.0, 7.0          # cm at a height of 223, like the crown and beard of a hand-made head
FACE_EYE, EYE, HOLE = 3.0, 8.0, 6.0  # how far behind their surroundings (a face has its brow in front as well)
CHEEK, HOLLOW, CHIN, LOCK = 5.0, 4.0, 5.0, 3.5
BROW, LIP, RIM = 4.0, 4.0, 5.0   # how far in front


def _edges(T):
    d = {}
    for t, f in enumerate(T):
        for k in range(3):
            d.setdefault(frozenset((f[k], f[(k + 1) % 3])), []).append((t, k))
    return d


def patches(T, M, kinds):
    """connected groups of triangles with one of these materials"""
    left = {t for t in range(len(T)) if M[t] in kinds}
    near = {}
    for u in _edges(T).values():
        if len(u) == 2:
            a, b = u[0][0], u[1][0]
            near.setdefault(a, []).append(b)
            near.setdefault(b, []).append(a)
    out = []
    while left:
        go, got = [left.pop()], []
        while go:
            t = go.pop()
            got.append(t)
            for o in near.get(t, []):
                if o in left:
                    left.discard(o)
                    go.append(o)
        out.append(got)
    return out


def nodes(T, ts):
    return {i for t in ts for i in T[t]}


def _ring(T, inside):
    """points one line away from these points"""
    return {i for f in T if inside & set(f) for i in f} - inside


def sink(P, T, ts, depth):
    """push a patch back until it lies this far behind the points around it"""
    v = nodes(T, ts)
    r = _ring(T, v)
    if not r:
        return
    now = np.mean([P[i][1] for i in v]) - np.mean([P[i][1] for i in r])
    more = np.clip(depth - now, 0, depth)
    for i in v:
        P[i][1] += more


def ledge(P, T, V, M, ts, step, stay=()):
    """lift a patch off the surface. In front its border becomes a ledge, on the sides it swells."""
    ts = set(ts)
    v = nodes(T, ts)
    n = {i: np.zeros(3) for i in v}
    for t in ts:
        a, b, c = P[T[t]]
        w = np.cross(b - a, c - a)
        for i in T[t]:
            n[i] += w
    border = {}
    for u in _edges(T).values():
        if len(u) == 2 and (u[0][0] in ts) != (u[1][0] in ts):
            t, k = u[0] if u[0][0] in ts else u[1]
            border[T[t][k], T[t][(k + 1) % 3]] = M[t]
    rim = {i for e in border for i in e}
    low = P[:, 2].min()
    P = P.copy()
    new, extra = {}, []
    for i in v:
        d = n[i] * [1, 1, 0]
        d = d / (np.linalg.norm(d) + 1e-9)
        front = np.clip((-d[1] - 0.35) / 0.3, 0, 1)
        if i in rim:
            if i in stay or front < 1 or P[i][2] == low:
                continue
            new[i] = len(P) + len(extra)
            extra.append(P[i] - [0, step, 0])
        elif P[i][2] > low:
            m = step * (front * np.array([0, -1, 0]) + (1 - front) * 0.6 * d)
            P[i] = P[i] + (m if P[i][0] > 0 else m * [0, 1, 0])
    if extra:
        P = np.vstack([P, extra])
    for t in ts:
        T[t] = [new.get(i, i) for i in T[t]]
    for (a, b), m in border.items():
        c, d = new.get(a), new.get(b)
        add = [([a, b, d], 3), ([a, d, c], 6)] if c and d else [([a, b, d], 7)] if d else [([a, b, c], 7)] if c else []
        for f, q in add:
            T.append(f)
            V.append(q)
            M.append(m)
    return P


def sculpt(P, T, M, name, k):
    """a living face is not a smooth egg: cheekbones stand out, the cheeks beside the mouth and the
    dip under the lip go in, the chin comes forward"""
    get = lambda *q: P[list(nodes(T, [t for t in range(len(T)) if name[M[t]] in q]))]
    e, m = get("eye", "iris"), get("mouth", "lip")
    if not len(e) or not len(m):
        return
    ex, ez, mx, mz = (e[:, 0].min() + e[:, 0].max()) / 2, e[:, 2].mean(), m[:, 0].max(), m[:, 2].mean()
    keep = nodes(T, [t for t in range(len(T)) if name[M[t]] in ("eye", "iris", "mouth", "lip", "brow")])
    side = e[:, 1].mean() + 45 * k
    for i in set(range(len(P))) - keep:
        x, y, z = P[i]
        if y > side or z < 1:
            continue
        for x0, z0, wx, wz, d in ((ex + 8 * k, ez - 20 * k, 11, 8, -CHEEK), (mx + 13 * k, mz + 2 * k, 9, 11, HOLLOW),
                                  (0, mz - 28 * k, 15, 9, -CHIN), (0, mz - 14 * k, 12, 4, 2.0)):
            P[i][1] += d * k * np.exp(-((x - x0) / (wx * k)) ** 2 / 2 - ((z - z0) / (wz * k)) ** 2 / 2)


def locks(P, T, ts, k):
    """hair is not a helmet: in front every second point stands out, so it falls into locks"""
    v = nodes(T, ts)
    ts = set(ts)
    front = {i for i in v if P[i][1] < P[list(v), 1].min() + 45 * k and P[i][2] < P[:, 2].max() - 8 * k}
    edge = [P[i][2] for i in front if any(i in f and t not in ts for t, f in enumerate(T))]
    if len(edge) < 3 or np.ptp(edge) < 8 * k:  # a straight edge all along: a cap or a helmet
        return
    for n, z in enumerate(sorted({P[i][2] for i in front})):
        for m, i in enumerate(sorted((i for i in front if P[i][2] == z), key=lambda i: P[i][0])):
            P[i][1] += (LOCK if m % 2 else -LOCK * (1 + n % 2 / 2)) * k


def _face(P, T, V, M, name, k):
    sculpt(P, T, M, name, k)
    get = lambda *q: {i for i, n in enumerate(name) if n in q}
    eyes, lips = get("eye", "iris"), get("mouth", "lip")
    eye_v = nodes(T, [t for t in range(len(T)) if M[t] in eyes])
    lip_v = nodes(T, [t for t in range(len(T)) if M[t] in lips])
    for p in patches(T, M, eyes):
        sink(P, T, p, FACE_EYE * k)
    for i in nodes(T, [t for t in range(len(T)) if M[t] in get("brow")]) - eye_v:
        P[i][1] -= BROW * k
    up, lo = (nodes(T, [t for t in range(len(T)) if M[t] in get(q)]) for q in ("mouth", "lip"))
    for i in lip_v:  # full lips, the line between them stays inside
        P[i][1] += k if i in up and i in lo else -LIP * k
    brow_v = nodes(T, [t for t in range(len(T)) if M[t] in get("brow")])
    H = P[:, 2].max()
    for p in patches(T, M, get("hair")):
        if len(p) > 3:
            top = max(P[i][2] for i in nodes(T, p))
            if top > 0.7 * H:
                locks(P, T, p, k)
            P = ledge(P, T, V, M, p, (LEDGE if top > 0.7 * H else BEARD) * k, lip_v | brow_v)
    return P


def _mask(P, T, V, M, name, k):
    get = lambda *q: {i for i, n in enumerate(name) if n in q}
    if "eye" in name:  # no colors of its own: eyes and holes were found as hollows
        for p in patches(T, M, get("eye")):
            sink(P, T, p, EYE * k)
        for p in patches(T, M, get("hollow")):
            sink(P, T, p, HOLE * k)
        return P
    # colored: small patches in front, away from the middle, are the eyes
    area = np.array([np.linalg.norm(np.cross(P[b] - P[a], P[c] - P[a])) for a, b, c in T])
    H, mid = P[:, 2].max(), P[:, 1].mean()
    small = []
    for m in set(M):
        for p in patches(T, M, {m}):
            q = P[list(nodes(T, p))]
            if area[p].sum() < 0.12 * area.sum() and q[:, 0].min() > 2 and q[:, 1].mean() < mid and 0.25 * H < q[:, 2].mean() < 0.8 * H:
                small.append(p)
    for p in small:
        v = nodes(T, p)
        around = {t for t, f in enumerate(T) if v & set(f)} - set(p)
        host = [q for q in small if q is not p and len(around & set(q)) > 0.6 * len(around)]
        if host:  # a lens in its rim: the rim stands out, the lens lies inside
            for i in nodes(T, host[0]) - v:
                P[i][1] -= RIM * k
            sink(P, T, p, EYE * k)
        elif not any(len(({t for t, f in enumerate(T) if nodes(T, q) & set(f)} - set(q)) & set(p)) > 0.6 * len(q) for q in small if q is not p):
            sink(P, T, p, EYE * k)
    return P


def carve(P, T, V, M, name, kind):
    """returns the points; T, V and M are changed in place"""
    k = P[:, 2].max() / 223.0
    old = P.copy(), [list(f) for f in T], list(V), list(M)
    P = (_face if kind == "human" else _mask)(P.copy(), T, V, M, name, k)
    if any(len(u) != 2 and not all(abs(P[i][0]) < 1e-6 for i in e) for e, u in _edges(T).items()):
        T[:], V[:], M[:] = old[1:]
        return old[0]
    return P
