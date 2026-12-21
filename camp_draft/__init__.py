"""Camp Draft: reference model (USDZ...) -> simplified camp-construction head
(profile, verticals/horizontals, exits, closed colored shell), following the
camp-sketchup-figures method."""
from .load_model import load_model
from .shell import Settings, build_draft, check
from .export import export_all


def run(path, out_dir, target_height=223.0, up_axis="auto", turn_deg="auto", mid_shift=0.0,
        settings=None, head_only=True, cut_pct=None):
    notes = []
    V, F, skin = load_model(path, target_height, up_axis, turn_deg, mid_shift, head_only, cut_pct, notes)
    d = build_draft(V, F, settings or Settings(), skin, notes)
    files = export_all(out_dir, V, F, d)
    return d, files
