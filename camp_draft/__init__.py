"""Camp Draft: reference model (USDZ...) -> 3DS + first-draft camp-construction shell
(profile, verticals/horizontals, exits, shell) following the camp-sketchup-figures method."""
from .load_model import load_reference
from .shell import Settings, build_draft
from .export import export_all


def run(path, out_dir, target_height=223.0, up_axis="auto", turn_deg=0, mid_shift=0.0,
        settings=None):
    V, F = load_reference(path, target_height, up_axis, turn_deg, mid_shift)
    d = build_draft(V, F, settings or Settings())
    files = export_all(out_dir, V, F, d)
    return d, files
