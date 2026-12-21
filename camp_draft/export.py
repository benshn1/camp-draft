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
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np
import trimesh

from .write3ds import VIS_AB, VIS_BC, VIS_CA, write_3ds

SHELL_RGB = (226, 150, 96)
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
    write_3ds(path, _shell_objects(d), {"Shell": SHELL_RGB})


def write_combined_3ds(path, V, F, d):
    """ONE file to import: the model (see-through, no edge lines) + the draft shell."""
    Vr, Fr = lighten(V, F)
    objs = [dict(name="MODEL", V=Vr, F=Fr, flags=np.zeros(len(Fr), int), mat="Model")] + _shell_objects(d)
    write_3ds(path, objs, {"Model": tuple(REF_RGB[:3]) + (60,), "Shell": SHELL_RGB})


def _shell_objects(d):
    T = np.array([t[:3] for t in d.tris])
    fl = []
    for a, b, c, v in d.tris:  # payload bits: ab=1, bc=2, ca=4 -> 3ds bits
        fl.append((VIS_AB if v & 1 else 0) | (VIS_BC if v & 2 else 0) | (VIS_CA if v & 4 else 0))
    fl = np.array(fl)
    objs = [dict(name="SHELL_R", V=d.pts, F=T, flags=fl, mat="Shell"),
            dict(name="SHELL_L", V=d.pts * [-1, 1, 1], F=T[:, [0, 2, 1]],
                 flags=np.array([(f & VIS_BC) | (VIS_AB if f & VIS_CA else 0) | (VIS_CA if f & VIS_AB else 0) for f in fl]),
                 mat="Shell")]
    return objs


def write_payload(path, d):
    pts = ";".join("%d,%d,%d" % tuple(int(round(c)) for c in p) for p in d.pts)
    tris = ";".join("%d,%d,%d,0,%d" % t for t in d.tris)
    lines = [(0, y1, z1, 0, y2, z2) for y1, z1, y2, z2 in d.profile]
    lines += [(0, y, z, x, y, z) for y, z, x in d.exits]
    ls = ";".join(",".join(str(int(v)) for v in l) for l in lines)
    with open(path, "w") as fh:
        fh.write("Camp draft half~1~%s~%s~%s" % (pts, tris, ls))


def write_shell_json(path, d):
    vis = sorted({tuple(sorted((t[i], t[(i + 1) % 3]))) for t in d.tris for i in range(3) if t[3] >> i & 1})
    data = {
        "info": "Draft half made by Camp Draft. Real cm, x=0 middle plane, x>0 the half, "
                "front toward -y (y=0 front), z=0 bottom. Mirror with scale(-1,1,1).",
        "pts": [[float(c) for c in p] for p in d.pts],
        "faces": [[list(map(int, r)), 0] for r in d.cells],
        "vis": [list(map(int, v)) for v in vis],
        "exits": [[y, z, x, "shell"] for y, z, x in d.exits],
        "profile": [list(p) for p in d.profile],
        "colors": [["Shell", list(SHELL_RGB)]],
    }
    with open(path, "w") as fh:
        json.dump(data, fh)


def write_glb(path, d):
    pts, tris, _ = full_shell(d)
    g = np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], axis=1) / 100.0  # Z-up cm -> glTF Y-up m
    mat = trimesh.visual.material.PBRMaterial(baseColorFactor=list(SHELL_RGB) + [255],
                                              metallicFactor=0.0, roughnessFactor=0.9,
                                              doubleSided=True)
    m = trimesh.Trimesh(g, tris, process=False,
                        visual=trimesh.visual.TextureVisuals(material=mat))
    m.export(path)


# ---------------------------------------------------------------- images
def _shade(pts, tris, rgb):
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    light = np.array([-0.4, -0.7, 0.6]); light /= np.linalg.norm(light)
    k = 0.45 + 0.55 * np.abs(n @ light)
    return np.clip(np.outer(k, np.array(rgb) / 255.0), 0, 1)


def _view(ax, d, elev, azim, title):
    pts, tris, vis = full_shell(d)
    ax.add_collection3d(Poly3DCollection(pts[tris], facecolors=_shade(pts, tris, SHELL_RGB),
                                         edgecolors="none"))
    e, a = np.radians(elev), np.radians(azim)
    cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    A, B, C = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    facing = np.cross(B - A, C - A) @ cam > 0
    ax.add_collection3d(Line3DCollection([(pts[i], pts[j]) for i, j, t in vis if facing[t]],
                                         colors="k", linewidths=0.4))
    lo, hi = pts.min(0), pts.max(0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo + 1)
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, fontsize=11)


def views_and_exits(path, d):
    fig = plt.figure(figsize=(17, 9), dpi=110)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.5])
    for k, (e, a, t) in enumerate([(0, -90, "Front"), (0, 0, "Side"), (18, -55, "3/4"), (0, 90, "Back")]):
        _view(fig.add_subplot(gs[k // 2, k % 2], projection="3d"), d, e, a, t)
    ax = fig.add_subplot(gs[:, 2])
    raw = d.raw_section
    ax.add_collection(LineCollection(raw, colors="#bbbbbb", linewidths=0.6))
    P = d.pts
    ax.add_collection(LineCollection([[(y1, z1), (y2, z2)] for y1, z1, y2, z2 in d.profile],
                                     colors="k", linewidths=0.8))
    if d.exits:
        E = np.array(d.exits, dtype=float)
        sc = ax.scatter(E[:, 0], E[:, 1], c=E[:, 2], cmap="viridis", s=18, zorder=3)
        for y, z, x in d.exits:
            ax.annotate(str(x), (y, z), fontsize=6, xytext=(2, 2), textcoords="offset points")
        fig.colorbar(sc, ax=ax, fraction=0.03, label="exit length (cm)")
    ax.axvline(d.face_y, color="tab:red", lw=0.6, ls="--")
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
EASIEST: in SketchUp choose File > Import, pick IMPORT_THIS_model_and_draft.3ds,
click Options, set Units to Centimeters, and import. You get the model (grey,
see-through) and the draft (orange) together, in the right place and size.

CAMP-METHOD BUILD (adds the profile + exit lines and a mirrored half component):
open Window > Ruby Console in SketchUp and type
  load 'C:/full/path/to/build_draft.rb'
(use forward slashes). It builds BOTH the model (group "Reference model", on the
layer "Camp reference", see-through) and the draft (group "Camp draft head").
All sizes are real centimetres.

build_draft.rb        The builder. Needs draft_payload.txt and reference_mesh.txt
                      next to it. The draft is built the camp way: a half component +
                      mirrored copy, hidden helper diagonals, and a group
                      "Profiles + exits" with the profile and exit lines.
reference_mesh.txt    The model for the builder (lightened if it was very detailed).
draft_payload.txt     The draft for the builder.
reference_model.3ds   The full model as 3DS, only if you want to import it by hand:
                      File > Import, Options > Units = Centimeters. The face points
                      to -y (toward the front, green axis negative), middle on red = 0.
draft_shell.3ds       Draft shell as plain 3DS, same place as the model.
shell.json            The half in the camp-sketchup-figures skill format, so Claude can
                      keep working on it with the skill.
views_and_exits.png   Front, side, 3/4, back + the exits map.
reference_check.png   Check the orientation: face in front, middle plane in the middle.

This is a FIRST DRAFT made by rules only. Eyes, nose, brows, jaw, mouth, horns,
crests and the final "flow" still need hand work (or Claude with the skill).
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
    write_shell_3ds(p("draft_shell.3ds"), d)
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
    return dict(zip=zpath, combined=p(COMBINED), shell=p("draft_shell.3ds"), glb=os.path.abspath(glb), views=p("views_and_exits.png"),
                check=p("reference_check.png"))
