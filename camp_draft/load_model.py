"""Load a reference model (USDZ / USD, or GLB / OBJ / STL / PLY) as one triangle mesh.

Output coordinates follow the camp-sketchup-figures skill:
  real centimetres, Z up, the front (face) toward -y,
  x = 0 is the middle plane, y = 0 at the front, z = 0 at the bottom.
"""
import os
import numpy as np
import trimesh

USD_EXT = {".usdz", ".usd", ".usda", ".usdc"}


def _fan(counts, indices):
    """Triangulate polygons (fan) given USD faceVertexCounts / faceVertexIndices."""
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ok = counts >= 3
    counts, starts = counts[ok], starts[ok]
    ntri = counts - 2
    face_start = np.repeat(starts, ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri) + 1
    tri = np.stack([face_start, face_start + k, face_start + k + 1], axis=1)
    return indices[tri]


def _load_usd(path):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(path)
    if stage is None:
        raise ValueError("Could not open the USD file.")
    up = UsdGeom.GetStageUpAxis(stage)
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 0.01
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    verts, faces, off = [], [], 0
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
        T = _fan(counts, idx)
        T = T[(T < len(P)).all(axis=1)]
        verts.append(P)
        faces.append(T + off)
        off += len(P)
    if not verts:
        raise ValueError("No meshes found in the USD file.")
    V = np.concatenate(verts) * mpu * 100.0  # -> cm
    F = np.concatenate(faces)
    return V, F, str(up).upper()


def _load_other(path):
    scene = trimesh.load(path, force="scene")
    mesh = scene.dump(concatenate=True) if hasattr(scene, "dump") else scene
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    # glTF / OBJ / most exports: Y up, metres (OBJ/STL often arbitrary – height is rescaled anyway)
    return V * 100.0, F, "Y"


def load_reference(path, target_height_cm=223.0, up_axis="auto", turn_deg=0,
                   mid_shift_cm=0.0):
    """Return (vertices Nx3 cm, faces Mx3) oriented for the camp method.

    up_axis: "auto" (from the file), "Y" or "Z".
    turn_deg: extra turn about the vertical axis (0/90/180/270) if the face does
              not end up facing -y.
    mid_shift_cm: moves the middle plane sideways (after scaling).
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in USD_EXT:
        V, F, file_up = _load_usd(path)
    else:
        V, F, file_up = _load_other(path)
    up = file_up if up_axis == "auto" else up_axis
    if up == "Y":
        # Y up, front +z  ->  Z up, front -y
        V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], axis=1)
    a = np.radians(float(turn_deg))
    if a:
        c, s = np.cos(a), np.sin(a)
        V = np.stack([c * V[:, 0] - s * V[:, 1], s * V[:, 0] + c * V[:, 1], V[:, 2]], axis=1)

    mesh = trimesh.Trimesh(V, F, process=False)
    mesh.remove_unreferenced_vertices()
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    lo, hi = V.min(0), V.max(0)
    h = hi[2] - lo[2]
    if h <= 0:
        raise ValueError("The model has no height.")
    V = (V - [(lo[0] + hi[0]) / 2, lo[1], lo[2]]) * (target_height_cm / h)
    V[:, 0] -= mid_shift_cm
    return V, F
