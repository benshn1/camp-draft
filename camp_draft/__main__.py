"""Command line: python -m camp_draft model.usdz -o out_folder [options]"""
import argparse

from . import Settings, run


def main():
    ap = argparse.ArgumentParser(prog="camp_draft", description=__doc__)
    ap.add_argument("model")
    ap.add_argument("-o", "--out", default="camp_draft_out")
    ap.add_argument("--height", type=float, default=223.0, help="head height in cm")
    ap.add_argument("--up", default="auto", choices=["auto", "Y", "Z"])
    ap.add_argument("--turn", type=int, default=0, choices=[0, 90, 180, 270])
    ap.add_argument("--mid-shift", type=float, default=0.0)
    ap.add_argument("--face-zone", type=float, default=0.30)
    ap.add_argument("--face-step", type=float, default=10.0)
    ap.add_argument("--back-step", type=float, default=25.0)
    ap.add_argument("--row-step", type=float, default=14.0)
    ap.add_argument("--simplify", type=float, default=3.0)
    ap.add_argument("--left", action="store_true", help="take exits on the -x half")
    a = ap.parse_args()
    st = Settings(face_zone=a.face_zone, face_step=a.face_step, back_step=a.back_step,
                  row_step=a.row_step, simplify=a.simplify, side=-1 if a.left else 1)
    d, files = run(a.model, a.out, a.height, a.up, a.turn, a.mid_shift, st)
    print("exits %d, cells %d, triangles per half %d" % (len(d.exits), len(d.cells), len(d.tris)))
    for n in d.notes:
        print("note:", n)
    print("zip:", files["zip"])


if __name__ == "__main__":
    main()
