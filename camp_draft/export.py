"""Outputs of one run: 3DS files, SketchUp payload + builder, shell.json, GLB preview,
images (4 views + exits map, reference check) and a zip with everything."""
import json
import os
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString
from shapely.ops import polygonize

from .write3ds import VIS_AB, VIS_BC, VIS_CA, write_3ds

REF_RGB = (170, 170, 175)
HERE = os.path.dirname(os.path.abspath(__file__))


def full_shell(d):
    """Both halves: (points, triangles, visible edges)."""
    P = d.pts
    M = P * [-1, 1, 1]
    T = np.array([t[:3] for t in d.tris])
    n = len(P)
    pts = np.vstack([P, M])
    tris = np.vstack([T, T[:, [0, 2, 1]] + n])
    vis = []  # (i, j, triangle index)
    nt = len(T)
    for t, (a, b, c, v) in enumerate(d.tris):
        for bit, (i, j) in enumerate([(a, b), (b, c), (c, a)]):
            if v >> bit & 1:
                vis += [(i, j, t), (i + n, j + n, t + nt)]
    return pts, tris, vis


# ---------------------------------------------------------------- files
def write_shell_3ds(path, d):
    write_3ds(path, _shell_objects(d), _materials(d))


def write_combined_3ds(path, V, F, d):
    """ONE file to import: the model (see-through, no edge lines) + the draft shell."""
    Vr, Fr = lighten(V, F)
    objs = [dict(name="MODEL", V=Vr, F=Fr, flags=np.zeros(len(Fr), int), mat="Model")] + _shell_objects(d)
    write_3ds(path, objs, dict({"Model": tuple(REF_RGB[:3]) + (60,)}, **_materials(d)))


def _materials(d):
    return {n: c for n, c in d.palette}


def _shell_objects(d):
    """one object per half; the material of every triangle comes from its cell"""
    T = np.array([t[:3] for t in d.tris])
    fl = np.array([(VIS_AB if t[3] & 1 else 0) | (VIS_BC if t[3] & 2 else 0) | (VIS_CA if t[3] & 4 else 0) for t in d.tris])
    names = [d.palette[m][0] for m in d.mats]
    back = np.array([(f & VIS_BC) | (VIS_AB if f & VIS_CA else 0) | (VIS_CA if f & VIS_AB else 0) for f in fl])
    return [dict(name="HEAD_R", V=d.pts, F=T, flags=fl, mat=names),
            dict(name="HEAD_L", V=d.pts * [-1, 1, 1], F=T[:, [0, 2, 1]], flags=back, mat=names)]


def write_base_3ds(path, d):
    """what is built first: the flat profile (its lines are the borders of flat faces) and
    the exits, as 1 cm wide strips straight out to both sides"""
    g = shapely.unary_union([LineString([(a, b), (c, e)]) for a, b, c, e in d.profile])
    V, F, fl, ids = [], [], [], {}

    def vid(p):
        k = (0.0, round(p[0], 1), round(p[1], 1))
        if k not in ids:
            ids[k] = len(V); V.append(k)
        return ids[k]
    for c in polygonize(g):
        ring = {frozenset((vid(a), vid(b))) for a, b in zip(c.exterior.coords[:-1], c.exterior.coords[1:])}
        for t in shapely.constrained_delaunay_triangles(c).geoms:
            a, b, e = [vid(p) for p in t.exterior.coords[:-1]]
            F.append((a, b, e))
            fl.append(sum(bit for bit, q in ((VIS_AB, (a, b)), (VIS_BC, (b, e)), (VIS_CA, (e, a))) if frozenset(q) in ring))
    objs = [dict(name="PROFILE", V=np.array(V), F=np.array(F), flags=np.array(fl), mat="Profile")]
    EV, EF, ef = [], [], []
    for y, z, x in d.exits:
        n = len(EV)
        EV += [(-x, y, z - .5), (x, y, z - .5), (x, y, z + .5), (-x, y, z + .5)]
        EF += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
        ef += [VIS_AB | VIS_BC, VIS_BC | VIS_CA]
    objs.append(dict(name="EXITS", V=np.array(EV, float), F=np.array(EF), flags=np.array(ef), mat="Exits"))
    write_3ds(path, objs, {"Profile": (222, 196, 150), "Exits": (47, 125, 74)})


def write_payload(path, d):
    pts = ";".join("%d,%d,%d" % tuple(int(round(c)) for c in p) for p in d.pts)
    tris = ";".join("%d,%d,%d,%d,%d" % (*t[:3], m, t[3]) for t, m in zip(d.tris, d.mats))
    lines = [(0, y1, z1, 0, y2, z2) for y1, z1, y2, z2 in d.profile]
    lines += [(0, y, z, x, y, z) for y, z, x in d.exits]
    ls = ";".join(",".join("%g" % v for v in l) for l in lines)
    with open(path, "w") as fh:
        fh.write("Camp draft half~1~%s~%s~%s~%s" % (pts, tris, ls, ";".join("%s,%d,%d,%d" % (n, *c) for n, c in d.palette)))


def write_shell_json(path, d):
    vis = sorted({tuple(sorted((t[i], t[(i + 1) % 3]))) for t in d.tris for i in range(3) if t[3] >> i & 1})
    data = {
        "info": "Draft half made by Camp Draft. Real cm, x=0 middle plane, x>0 the half, "
                "front toward -y (y=0 front), z=0 bottom. Mirror with scale(-1,1,1).",
        "pts": [[float(c) for c in p] for p in d.pts],
        "faces": [[list(map(int, r)), m] for r, m in d.cells],
        "vis": [list(map(int, v)) for v in vis],
        "exits": [[y, z, x, "shell"] for y, z, x in d.exits],
        "profile": [list(p) for p in d.profile],
        "colors": [[n, list(c)] for n, c in d.palette],
    }
    with open(path, "w") as fh:
        json.dump(data, fh)


def tri_rgb(d):
    return np.array([d.palette[m][1] for m in d.mats] * 2, float)


def write_glb(path, d):
    """flat colored cells with their lines, for the preview on the page"""
    pts, tris, vis = full_shell(d)
    g = np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], axis=1) / 100.0  # Z-up cm -> glTF Y-up m
    c = tri_rgb(d)
    sc = trimesh.Scene()
    for k in np.unique(c, axis=0):
        t = tris[(c == k).all(1)]
        mat = trimesh.visual.material.PBRMaterial(baseColorFactor=[int(255 * (v / 255) ** 2.2) for v in k] + [255],
                                                  metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True)
        sc.add_geometry(trimesh.Trimesh(g[t].reshape(-1, 3), np.arange(3 * len(t)).reshape(-1, 3), process=False,
                                        visual=trimesh.visual.TextureVisuals(material=mat)))
    a = g[[v[0] for v in vis]]; b = g[[v[1] for v in vis]]  # lines as thin 3-sided bars
    u = b - a; u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
    w = np.cross(u, np.where(np.abs(u[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]]))
    w /= np.linalg.norm(w, axis=1, keepdims=True) + 1e-9
    q = np.cross(u, w); r = 0.0045
    k3 = [w * np.cos(x) * r + q * np.sin(x) * r for x in (0, 2.094, 4.189)]
    B = np.stack([a + k3[0], a + k3[1], a + k3[2], b + k3[0], b + k3[1], b + k3[2]], 1).reshape(-1, 3)
    f = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]])
    f = (f[None] + 6 * np.arange(len(a))[:, None, None]).reshape(-1, 3)
    mat = trimesh.visual.material.PBRMaterial(baseColorFactor=[25, 25, 25, 255], metallicFactor=0.0, roughnessFactor=1.0, doubleSided=True)
    sc.add_geometry(trimesh.Trimesh(B, f, process=False, visual=trimesh.visual.TextureVisuals(material=mat)))
    sc.export(path)


# ---------------------------------------------------------------- images
def _shade(pts, tris, rgb):
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    light = np.array([-0.4, -0.7, 0.6]); light /= np.linalg.norm(light)
    k = 0.45 + 0.55 * np.abs(n @ light)
    return np.clip(k[:, None] * np.asarray(rgb, float) / 255.0, 0, 1)


def picture(d, az, el=4.0, size=620, back=(255, 255, 255)):
    """small exact renderer (depth buffer), so nothing hidden ever shows through"""
    pts, tris, vis = full_shell(d)
    a, b = np.radians(az), np.radians(el)
    p = pts - (pts.min(0) + pts.max(0)) / 2
    x = p[:, 0] * np.cos(a) + p[:, 1] * np.sin(a)
    y = -p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a)
    q = np.stack([x, y * np.cos(b) + p[:, 2] * -np.sin(b), p[:, 2] * np.cos(b) + y * np.sin(b)], 1)
    s = 2  # supersampling
    n = size * s
    k = 0.92 * n / np.linalg.norm(np.ptp(pts, axis=0)[[0, 2]] if False else np.array([np.ptp(q[:, 0]), np.ptp(q[:, 2])]).max())
    X, Y, D = q[:, 0] * k + n / 2, n / 2 - q[:, 2] * k, q[:, 1] * k
    col = _shade(q, tris, tri_rgb(d)) * 255
    img = np.tile(np.array(back, float), (n, n, 1)); zb = np.full((n, n), np.inf)
    for t, (i, j, l) in enumerate(tris):
        x0, x1 = int(max(min(X[i], X[j], X[l]), 0)), int(min(max(X[i], X[j], X[l]) + 2, n))
        y0, y1 = int(max(min(Y[i], Y[j], Y[l]), 0)), int(min(max(Y[i], Y[j], Y[l]) + 2, n))
        d2 = (X[j] - X[i]) * (Y[l] - Y[i]) - (Y[j] - Y[i]) * (X[l] - X[i])
        if abs(d2) < 1e-6 or x1 <= x0 or y1 <= y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        u = ((X[j] - gx) * (Y[l] - gy) - (Y[j] - gy) * (X[l] - gx)) / d2
        v = ((X[l] - gx) * (Y[i] - gy) - (Y[l] - gy) * (X[i] - gx)) / d2
        w = 1 - u - v
        z = u * D[i] + v * D[j] + w * D[l]
        m = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6) & (z < zb[y0:y1, x0:x1])
        zb[y0:y1, x0:x1][m] = z[m]
        img[y0:y1, x0:x1][m] = col[t]
    for i, j, _ in vis:
        c = max(int(np.hypot(X[i] - X[j], Y[i] - Y[j]) * 1.3), 2)
        t = np.linspace(0, 1, c)
        px, py, pz = X[i] + (X[j] - X[i]) * t, Y[i] + (Y[j] - Y[i]) * t, D[i] + (D[j] - D[i]) * t
        for ox in (0, 1):
            for oy in (0, 1):
                u, v = np.clip(px + ox, 0, n - 1).astype(int), np.clip(py + oy, 0, n - 1).astype(int)
                m = pz < zb[v, u] + 2.0 * k
                img[v[m], u[m]] = 20
    return img.reshape(size, s, size, s, 3).mean((1, 3)).astype(np.uint8)


def views_and_exits(path, d):
    fig = plt.figure(figsize=(17, 9), dpi=110)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.5])
    for k, (a, el, t) in enumerate([(0, 4, "Front"), (90, 4, "Side"), (40, 8, "3/4"), (180, 4, "Back")]):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        ax.imshow(picture(d, a, el)); ax.set_axis_off(); ax.set_title(t, fontsize=11)
    ax = fig.add_subplot(gs[:, 2])
    raw = d.raw_section
    ax.add_collection(LineCollection(raw, colors="#bbbbbb", linewidths=0.6))
    P = d.pts
    seg = [[(y1, z1), (y2, z2)] for y1, z1, y2, z2 in d.profile]
    ax.add_collection(LineCollection(seg[d.contour:], colors="k", linewidths=0.9))
    ax.add_collection(LineCollection(seg[:d.contour], colors="k", linewidths=2.2))
    if d.exits:
        E = np.array(d.exits, dtype=float)
        sc = ax.scatter(E[:, 0], E[:, 1], c=E[:, 2], cmap="viridis", s=18, zorder=3)
        for y, z, x in d.exits:
            ax.annotate(str(x), (y, z), fontsize=6, xytext=(2, 2), textcoords="offset points")
        fig.colorbar(sc, ax=ax, fraction=0.03, label="exit length (cm)")
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set_title("Profile + exits (side, face on the left)\n%d exits, %d cells, %d triangles per half"
                 % (len(d.exits), len(d.cells), len(d.tris)), fontsize=11)
    ax.set_xlabel("y (cm from front)"); ax.set_ylabel("z (cm)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def reference_check(path, V, F):
    S, _ = trimesh.sample.sample_surface(trimesh.Trimesh(V, F, process=False), 30000, seed=0)
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.5), dpi=100)
    axs[0].scatter(S[:, 0], S[:, 2], s=0.3, c="#555")
    axs[0].axvline(0, color="tab:red", lw=1)
    axs[0].set_title("Reference from the FRONT\nshould show the face; red = middle plane")
    axs[1].scatter(S[:, 1], S[:, 2], s=0.3, c="#555")
    axs[1].set_title("Reference from the SIDE\nface should point LEFT")
    for a in axs:
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


COMBINED = "IMPORT_THIS_model_and_draft.3ds"

HOWTO = """Camp Draft - what is in this folder
===================================
head.3ds              THE RESULT: the finished simplified head, colored, closed, in
                      real size. In SketchUp: File > Import, click Options, set Units
                      to Centimeters, and import.
base.3ds              What you build first: the profile (contour + only horizontal and
                      vertical lines) and the exits. Same place and size as the head.
IMPORT_THIS_model_and_draft.3ds
                      The same head together with the see-through model.
views_and_exits.png   Front, side, 3/4, back + the exits map (exit lengths in cm).
reference_check.png   Check the orientation: face in front, middle plane in the middle.
reference_model.3ds   The model itself (only the head) as 3DS.
shell.json            The half in the camp-sketchup-figures skill format, so Claude can
                      keep working on it with the skill.

Optional, camp-method build with the profile + exit lines and a mirrored half
component: Window > Ruby Console, then
  load 'C:/full/path/to/build_draft.rb'      (forward slashes)
build_draft.rb needs draft_payload.txt and reference_mesh.txt next to it.
"""


REF_MAX_TRIS = 40000  # keeps the SketchUp build quick


def lighten(V, F, max_tris=REF_MAX_TRIS):
    """Vertex clustering: snap points to a grid that grows until the mesh is small enough."""
    V, F = np.asarray(V, float), np.asarray(F)
    cell = 0.5
    while len(F) > max_tris:
        key = np.round(V / cell).astype(np.int64)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        Vn = np.zeros((len(uniq), 3)); np.add.at(Vn, inv, V)
        Vn /= np.bincount(inv, minlength=len(uniq))[:, None]
        Fn = _keep(inv[F])  # drop collapsed and duplicate triangles
        if len(Fn) <= max_tris:
            return Vn, Fn
        cell *= 1.4
    return V, F


def _keep(Fn):
    Fn = Fn[(Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 0] != Fn[:, 2])]
    _, first = np.unique(np.sort(Fn, axis=1), axis=0, return_index=True)
    return Fn[np.sort(first)]


def write_reference_mesh(path, V, F):
    """Model for build_draft.rb: 'x,y,z;...~a,b,c;...' (cm, 1 decimal, 0-based ids)."""
    V, F = lighten(V, F)
    used = np.unique(F)
    remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    pts = ";".join("%.1f,%.1f,%.1f" % tuple(p) for p in V[used])
    tris = ";".join("%d,%d,%d" % tuple(t) for t in remap[F])
    with open(path, "w", encoding="ascii") as fh:
        fh.write(pts + "~" + tris)
    return len(F)


def export_all(out_dir, V, F, d):
    os.makedirs(out_dir, exist_ok=True)
    p = lambda n: os.path.join(out_dir, n)
    write_3ds(p("reference_model.3ds"), [dict(name="REF", V=V, F=F, mat="Reference")],
              {"Reference": REF_RGB})
    write_shell_3ds(p("head.3ds"), d)
    write_base_3ds(p("base.3ds"), d)
    write_combined_3ds(p(COMBINED), V, F, d)
    write_payload(p("draft_payload.txt"), d)
    write_reference_mesh(p("reference_mesh.txt"), V, F)
    shutil.copy(os.path.join(HERE, "build_draft.rb"), p("build_draft.rb"))
    write_shell_json(p("shell.json"), d)
    views_and_exits(p("views_and_exits.png"), d)
    reference_check(p("reference_check.png"), V, F)
    with open(p("HOW_TO_USE.txt"), "w", encoding="utf-8") as fh:
        fh.write(HOWTO)
    glb = os.path.join(out_dir, "..", os.path.basename(out_dir) + "_preview.glb")
    write_glb(glb, d)
    zpath = out_dir.rstrip("/\\") + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for n in sorted(os.listdir(out_dir)):
            z.write(p(n), n)
    return dict(zip=zpath, combined=p(COMBINED), base=p("base.3ds"), shell=p("head.3ds"), glb=os.path.abspath(glb), views=p("views_and_exits.png"),
                check=p("reference_check.png"))
