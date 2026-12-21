"""Minimal .3ds writer (Autodesk 3D Studio chunk format) – enough for SketchUp's 3DS importer.

Limits of the format handled here: at most 65535 vertices / faces per object
(bigger meshes are split), names up to 10 characters.
"""
import struct
import numpy as np

# face flag bits (lib3ds): edge visibility
VIS_CA, VIS_BC, VIS_AB = 0x1, 0x2, 0x4


def _chunk(cid, payload=b""):
    return struct.pack("<HI", cid, 6 + len(payload)) + payload


def _cstr(s, n=10):
    return s.encode("ascii", "replace")[:n] + b"\0"


def _color(rgb):
    return _chunk(0x0011, bytes(int(c) & 255 for c in rgb))


def _material(name, rgb):
    """rgb = (r, g, b) or (r, g, b, transparency %)"""
    body = (_chunk(0xA000, _cstr(name, 16)) + _chunk(0xA010, _color(rgb[:3]))
            + _chunk(0xA020, _color(rgb[:3])) + _chunk(0xA030, _color((40, 40, 40))))
    if len(rgb) > 3:
        body += _chunk(0xA050, _chunk(0x0030, struct.pack("<H", int(rgb[3]))))
    return _chunk(0xAFFF, body)


def _object(name, V, F, flags, mat):
    vl = struct.pack("<H", len(V)) + np.asarray(V, "<f4").tobytes()
    axis = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], "<f4").tobytes()
    fd = np.zeros((len(F), 4), "<u2")
    fd[:, :3] = F
    fd[:, 3] = flags
    faces = struct.pack("<H", len(F)) + fd.tobytes()
    names = np.array([mat] * len(F) if isinstance(mat, str) else list(mat))
    for m in dict.fromkeys(names.tolist()):
        i = np.where(names == m)[0]
        faces += _chunk(0x4130, _cstr(m, 16) + struct.pack("<H", len(i)) + i.astype("<u2").tobytes())
    tri = _chunk(0x4110, vl) + _chunk(0x4160, axis) + _chunk(0x4120, faces)
    return _chunk(0x4000, _cstr(name) + _chunk(0x4100, tri))


def _split(V, F, flags, maxv=65000):
    """Yield (V, F, flags) pieces with < 65536 vertices and faces each."""
    F = np.asarray(F)
    if len(V) <= maxv and len(F) <= maxv:
        yield np.asarray(V), F, flags
        return
    step = maxv // 3
    for s in range(0, len(F), step):
        f = F[s:s + step]
        used, inv = np.unique(f.ravel(), return_inverse=True)
        yield np.asarray(V)[used], inv.reshape(-1, 3), flags[s:s + step]


def write_3ds(path, objects, materials):
    """objects: list of dicts {name, V (Nx3), F (Mx3), flags (M,) optional, mat}
    mat: one material name, or (objects that are not split) one name per triangle
    materials: dict name -> (r, g, b)"""
    body = _chunk(0x3D3E, struct.pack("<I", 3))
    for name, rgb in materials.items():
        body += _material(name, rgb)
    for ob in objects:
        F = np.asarray(ob["F"])
        flags = ob.get("flags")
        if flags is None:
            flags = np.full(len(F), VIS_AB | VIS_BC | VIS_CA)
        for i, (v, f, fl) in enumerate(_split(ob["V"], F, np.asarray(flags))):
            nm = ob["name"] if i == 0 else "%s%d" % (ob["name"][:7], i)
            body += _object(nm, v, f, fl, ob["mat"])
    data = _chunk(0x4D4D, _chunk(0x0002, struct.pack("<I", 3)) + _chunk(0x3D3D, body))
    with open(path, "wb") as fh:
        fh.write(data)
