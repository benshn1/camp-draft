"""Command line: python -m camp_draft model.usdz -o out_folder [options]"""
import argparse

from . import Settings, check, run


def main():
    ap = argparse.ArgumentParser(prog="camp_draft", description=__doc__)
    ap.add_argument("model")
    ap.add_argument("-o", "--out", default="camp_draft_out")
    ap.add_argument("--height", type=float, default=223.0, help="head height in cm")
    ap.add_argument("--kind", default="auto", choices=["auto", "human", "other"])
    ap.add_argument("--cell", type=float, default=11.0, help="cell size at the face in cm")
    ap.add_argument("--up", default="auto", choices=["auto", "Y", "Z"])
    ap.add_argument("--turn", default="auto", choices=["auto", "0", "90", "180", "270"])
    ap.add_argument("--mid-shift", type=float, default=0.0)
    ap.add_argument("--whole", action="store_true", help="do not cut a body off")
    ap.add_argument("--cut", type=float, default=None, help="cut height in %% of the model")
    ap.add_argument("--left", action="store_true", help="copy the -x half")
    a = ap.parse_args()
    st = Settings(kind=a.kind, cell=a.cell, side=-1 if a.left else 1)
    d, files = run(a.model, a.out, a.height, a.up, a.turn, a.mid_shift, st, not a.whole, a.cut)
    print(d.kind, check(d))
    for n in d.notes:
        print("note:", n)
    print("zip:", files["zip"])


if __name__ == "__main__":
    main()
