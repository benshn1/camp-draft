"""Load a reference model (USDZ / USD, or GLB / OBJ / STL / PLY) as one triangle mesh.

Output coordinates follow the camp-sketchup-figures skill:
  real centimetres, Z up, the front (face) toward -y,
  x = 0 is the middle plane, y = 0 at the front, z = 0 at the bottom.
"""
import io
import os
import numpy as np
import trimesh
from PIL import Image

USD_EXT = {".usdz", ".usd", ".usda", ".usdc"}


class Skin:
    """Colors of the model: one flat color per triangle, or a texture + uv."""

    def __init__(self):
        self.rgb, self.uv, self.tex, self.images = [], [], [], []

    def add(self, n, rgb=None, uv=None, image=None):
        self.rgb.append(np.tile(np.asarray(rgb if rgb is not None else (0.75, 0.75, 0.75), float)[:3], (n, 1)))
        if image is not None and uv is not None:
            self.images.append(image)
            self.uv.append(uv); self.tex.append(np.full(n, len(self.images) - 1))
        else:
            self.uv.append(np.zeros((n, 3, 2))); self.tex.append(np.full(n, -1))

    def done(self):
        self.rgb = np.concatenate(self.rgb); self.uv = np.concatenate(self.uv); self.tex = np.concatenate(self.tex)
        return self

    def sample(self, f, bary):
        """sRGB 0..255 of points given by triangle index + barycentric weights."""
        c = self.rgb[f] * 255.0
        uv = (self.uv[f] * bary[:, :, None]).sum(1)
        for i, im in enumerate(self.images):
            m = self.tex[f] == i
            if m.any():
                h, w = im.shape[:2]
                u, v = uv[m, 0] % 1.0, 1.0 - uv[m, 1] % 1.0
                c[m] = im[np.minimum((v * h).astype(int), h - 1), np.minimum((u * w).astype(int), w - 1)]
        return c


def _image(data):
    im = Image.open(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data).convert("RGB")
    im.thumbnail((1024, 1024))
    return np.asarray(im, dtype=np.float64)


def _srgb(c):
    c = np.clip(np.asarray(c, float)[:3], 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def _usd_look(prim, cache):
    """(flat rgb or None, texture array or None) of the material bound to a mesh."""
    from pxr import Ar, UsdShade
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not mat:
        return None, None
    key = str(mat.GetPath())
    if key in cache:
        return cache[key]
    rgb = img = None
    try:
        surf = mat.ComputeSurfaceSource()[0]
        inp = surf.GetInput("diffuseColor") if surf else None
        if inp:
            src = inp.GetConnectedSource()
            if src:
                a = UsdShade.Shader(src[0].GetPrim()).GetInput("file").Get()
                asset = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(a.resolvedPath))
                img = _image(bytes(asset.GetBuffer()))
            elif inp.Get() is not None:
                rgb = _srgb(inp.Get())
    except Exception:
        rgb = img = None  # colors are a bonus: never fail because of them
    cache[key] = (rgb, img)
    return cache[key]


def _usd_uv(prim, corners, faces_v):
    """uv of every triangle corner. corners: index into faceVertexIndices, faces_v: vertex ids."""
    from pxr import UsdGeom
    for pv in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
        if str(pv.GetTypeName()) not in ("texCoord2f[]", "float2[]", "texCoord2d[]", "texCoord2h[]"):
            continue
        val = pv.ComputeFlattened()
        if val is None or not len(val):
            continue
        val = np.asarray(val, float)
        ids = corners if pv.GetInterpolation() == UsdGeom.Tokens.faceVarying else faces_v
        if ids.max() < len(val):
            return val[ids]
    return None


def _fan(counts, indices):
    """Triangulate polygons (fan) given USD faceVertexCounts / faceVertexIndices.
    Returns (vertex ids, corner ids)."""
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ok = counts >= 3
    counts, starts = counts[ok], starts[ok]
    ntri = counts - 2
    face_start = np.repeat(starts, ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri) + 1
    tri = np.stack([face_start, face_start + k, face_start + k + 1], axis=1)
    return indices[tri], tri


def _load_usd(path):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(path)
    if stage is None:
        raise ValueError("Could not open the USD file.")
    up = UsdGeom.GetStageUpAxis(stage)
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 0.01
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    verts, faces, off = [], [], 0
    skin, looks = Skin(), {}
    rng = Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
    for prim in rng:
        if not prim.IsA(UsdGeom.Mesh):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if img.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or not idx:
            continue
        P = np.asarray(pts, dtype=np.float64)
        M = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        P = (np.c_[P, np.ones(len(P))] @ M)[:, :3]  # USD uses row vectors
        T, C = _fan(counts, idx)
        ok = (T < len(P)).all(axis=1)
        T, C = T[ok], C[ok]
        if not len(T):
            continue
        rgb, img = _usd_look(prim, looks)
        if rgb is None and img is None:
            dc = mesh.GetDisplayColorAttr().Get()
            rgb = _srgb(dc[0]) if dc and len(dc) else None
        skin.add(len(T), rgb, _usd_uv(prim, C, T) if img is not None else None, img)
        verts.append(P)
        faces.append(T + off)
        off += len(P)
    if not verts:
        raise ValueError("No meshes found in the USD file.")
    V = np.concatenate(verts) * mpu * 100.0  # -> cm
    F = np.concatenate(faces)
    return V, F, str(up).upper(), skin.done()


def _load_other(path):
    scene = trimesh.load(path, force="scene")
    parts = scene.dump(concatenate=False) if hasattr(scene, "dump") else [scene]
    skin, verts, faces, off = Skin(), [], [], 0
    for m in parts:
        if not isinstance(m, trimesh.Trimesh) or not len(m.faces):
            continue
        rgb = uv = img = None
        try:
            vis = m.visual
            mat = getattr(vis, "material", None)
            if mat is not None:
                im = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
                if im is not None and getattr(vis, "uv", None) is not None:
                    im = im.convert("RGB"); im.thumbnail((1024, 1024))
                    img, uv = np.asarray(im, float), np.asarray(vis.uv, float)[m.faces]
                else:
                    c = getattr(mat, "baseColorFactor", None)
                    c = c if c is not None else getattr(mat, "diffuse", None)
                    if c is not None:
                        c = np.asarray(c, float)[:3]
                        rgb = c / 255.0 if c.max() > 1.0 else c
            elif vis.kind in ("vertex", "face"):
                fc = np.asarray(vis.face_colors, float)[:, :3] / 255.0
                skin.add(len(m.faces)); skin.rgb[-1] = fc
        except Exception:
            rgb = uv = img = None
        if len(skin.rgb) == len(faces):
            skin.add(len(m.faces), rgb, uv, img)
        verts.append(np.asarray(m.vertices, float)); faces.append(np.asarray(m.faces, np.int64) + off)
        off += len(m.vertices)
    if not verts:
        raise ValueError("The file has no surfaces.")
    # glTF / OBJ / most exports: Y up, metres (OBJ/STL often arbitrary - height is rescaled anyway)
    return np.concatenate(verts) * 100.0, np.concatenate(faces), "Y", skin.done()


# ---------------------------------------------------------------- orientation
def surface_samples(V, F, n, seed=0):
    """(points, triangle ids, barycentric weights), even over the surface."""
    T = V[F]
    a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    c = np.cumsum(a)
    rng = np.random.default_rng(seed)
    f = np.minimum(np.searchsorted(c, rng.random(n) * c[-1]), len(F) - 1)
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    b = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    return (T[f] * b[:, :, None]).sum(1), f, b


def _asymmetry(P, axis, shift):
    """0 = perfect mirror about the plane axis=shift. Compared on a coarse voxel grid."""
    g = np.ptp(P[:, 2]) / 26.0
    Q = P.copy(); Q[:, axis] -= shift
    a = np.floor(Q / g).astype(int)
    Q[:, axis] *= -1
    b = np.floor(Q / g).astype(int)
    lo = np.minimum(a.min(0), b.min(0)); dim = np.maximum(a.max(0), b.max(0)) - lo + 1
    k = lambda i: np.unique(np.ravel_multi_index((i - lo).T, dim))
    A, B = k(a), k(b)
    return 1 - len(np.intersect1d(A, B)) / len(np.union1d(A, B))


def _middle(P, axis):
    lo, hi = P[:, axis].min(), P[:, axis].max()
    c, w = (lo + hi) / 2, (hi - lo)
    best = min(((_asymmetry(P, axis, c + d * w), abs(d), c + d * w) for d in np.linspace(-0.12, 0.12, 25)))
    return best[0], best[2]


def load_model(path, target_height_cm=223.0, up_axis="auto", turn_deg="auto", mid_shift_cm=0.0,
               head_only=True, cut_pct=None, notes=None):
    """(V, F, skin): cm, Z up, face toward -y, x=0 in the middle, y=0 front, z=0 bottom.

    up_axis: "auto" (from the file), "Y" or "Z".
    turn_deg: 0/90/180/270, or "auto": turned a quarter when the model is only
              symmetric the other way (its face looks sideways).
    head_only: cut a body off under the chin.
    cut_pct: where to cut, in % of the model's height (None = find the neck).
    """
    notes = notes if notes is not None else []
    ext = os.path.splitext(path)[1].lower()
    V, F, file_up, skin = _load_usd(path) if ext in USD_EXT else _load_other(path)
    if (file_up if up_axis == "auto" else up_axis) == "Y":
        V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], axis=1)  # Y up, front +z -> Z up, front -y
    if np.ptp(V[:, 2]) <= 0:
        raise ValueError("The model has no height.")

    def turned(V, deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        return np.stack([c * V[:, 0] - s * V[:, 1], s * V[:, 0] + c * V[:, 1], V[:, 2]], axis=1)

    P = surface_samples(V, F, 60000)[0]
    if turn_deg == "auto":
        ax, _ = _middle(P, 0)
        ay, my = _middle(P, 1)
        turn_deg = 0
        if ay < 0.8 * ax:
            # the face looks along x: turn it to -y. The front is the side with more relief.
            turn_deg = -90 if _front_is_plus_x(P, my) else 90
            notes.append("The face looked sideways, so the model was turned a quarter turn.")
    V = turned(V, float(turn_deg)); P = turned(P, float(turn_deg))
    V[:, 0] -= _middle(P, 0)[1]

    if head_only:
        z = _neck(V, F) if cut_pct is None else V[:, 2].min() + cut_pct / 100.0 * np.ptp(V[:, 2])
        if z is not None:
            T = V[F]
            wide = 1.12 * np.abs(T[T[:, :, 2].min(1) > z + 0.35 * (V[:, 2].max() - z)][:, :, 0]).max()
            keep = (T[:, :, 2].max(1) > z) & (np.abs(T[:, :, 0]).max(1) < wide)  # without shoulders
            V = V * 1.0
            V[:, 2] = np.maximum(V[:, 2], z)
            F = F[keep]
            skin.rgb, skin.uv, skin.tex = skin.rgb[keep], skin.uv[keep], skin.tex[keep]
            if cut_pct is None:
                notes.append("Everything under the chin (neck, shoulders, body) was cut off; only the head was built.")
    used = np.unique(F)
    remap = np.zeros(len(V), int); remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    if len(remap) != len(used):
        V[:, 0] -= _middle(surface_samples(V, F, 60000)[0], 0)[1]
    lo, hi = V.min(0), V.max(0)
    V = (V - [0, lo[1], lo[2]]) * (target_height_cm / (hi[2] - lo[2]))
    V[:, 0] -= mid_shift_cm
    return V, F, skin


def _front_is_plus_x(P, my):
    """Which end has more relief (nose, eyes, mouth) in the middle strip of the head?"""
    z0, h = P[:, 2].min(), np.ptp(P[:, 2]); w = np.ptp(P[:, 1])
    m = (np.abs(P[:, 1] - my) < 0.05 * w) & (P[:, 2] > z0 + .3 * h) & (P[:, 2] < z0 + .95 * h)
    Q = P[m]; b = ((Q[:, 2] - z0) / h * 60).astype(int); rough = []
    for s in (1, -1):
        e = np.array([(Q[b == k, 0] * s).max() for k in np.unique(b)])
        rough.append(np.abs(np.diff(e, 2)).sum())
    return rough[0] > rough[1]


def _neck(V, F):
    """Height of the chin line if the model continues into shoulders / a body, else None."""
    P = surface_samples(V, F, 160000, 1)[0]
    n = 100
    z0, h = P[:, 2].min(), np.ptp(P[:, 2])
    b = np.minimum(((P[:, 2] - z0) / h * n).astype(int), n - 1)
    w = np.zeros(n)
    np.maximum.at(w, b, np.abs(P[:, 0]))
    ks = None
    for k in range(n - 11, 2, -1):  # shoulders: a sudden widening after the head stopped growing
        if w[k + 4] < 1.2 * w[k + 9] and w[k] > 1.28 * w[k + 4] and w[k] > 1.1 * w[k + 4:].max() and w[:k + 1].max() > 1.35 * w[k + 4:].max():
            ks = k + 3
            break
    bare = ks is None  # no shoulders: maybe a head on a neck
    if bare:
        ks = 0
    # chin: in the middle strip the front steps back into the throat just above the shoulders
    top, strip = n - 1, np.abs(P[:, 0]) < 0.2 * w[ks:].max()
    f = np.full(n, np.inf)
    np.minimum.at(f, b[strip], P[strip, 1])
    # walk down the face; the chin is where the front suddenly steps back into the throat.
    # (broad shoulder muscles can hide the jaw from the front, so look below them too)
    wide = 2 * np.percentile(w[ks + 3:], 90) / h * n
    cut, first = None if bare else ks, None
    for k in range(int(top - 0.45 * wide), max(int(top - 2.0 * wide), 1), -1):
        if not np.isfinite(f[k]):
            continue
        first = f[k] if first is None else min(first, f[k])
        if f[k] - first > 0.17 * wide / n * h:
            cut = k
            break
    if cut is None or bare and (cut > 35 or cut < 4 or w[max(cut - 3, 0)] < 0.35 * wide / 2 / n * h):
        return None
    return z0 + (cut + 1) / n * h


def load_reference(path, target_height_cm=223, up_axis="auto", turn_deg=0, mid_shift_cm=0):
    V, F, _ = load_model(path, target_height_cm, up_axis, turn_deg, mid_shift_cm, head_only=False)
    return V, F
