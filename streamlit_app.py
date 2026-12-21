"""Camp Draft – web page (Streamlit). Run locally with `streamlit run streamlit_app.py`,
or host free on Streamlit Community Cloud (see README.md)."""
import base64
import os
import re
import tempfile
import time
import traceback

import streamlit as st
import streamlit.components.v1 as components

from camp_draft import Settings, run

EXTS = ["usdz", "usd", "usda", "usdc", "glb", "gltf", "obj", "stl", "ply"]

st.set_page_config(page_title="Camp Draft", page_icon="⛺", layout="wide")
st.title("Camp Draft – בניה מחנאית")
st.markdown("""
Upload a reference model (**.usdz**, also .glb / .obj / .stl). You get:
- the model converted to **.3ds**, scaled to the head height you choose, with the face toward the front
- a **first-draft shell** made with the presentation's method: middle profile → verticals and horizontals (≥ 6 cm apart) → exits to the model surface → shell of cells with hidden diagonals
- files to build the draft in **SketchUp** with the profile and exit lines, plus a picture of the 4 views and the exits map

This is a starting point made by rules. Eyes, brows, nose, jaw, horns and the final flow still need hand work.
""")

left, right = st.columns([1, 2], gap="large")
with left:
    up_file = st.file_uploader("Reference model", type=EXTS)
    height = st.number_input("Head height (cm)", 50.0, 2000.0, 223.0, 1.0,
                             help="The Viking head is 223 cm")
    with st.expander("Orientation"):
        up = st.radio("Up axis", ["auto", "Y", "Z"], horizontal=True,
                      help="auto = as written in the file")
        turn = st.radio("Turn (degrees)", [0, 90, 180, 270], horizontal=True,
                        help="if the face does not point to the front")
        shift = st.slider("Move middle plane (cm)", -30.0, 30.0, 0.0, 0.5)
        side = st.radio("Half to take exits from", ["Right (+x)", "Left (-x)"], horizontal=True)
    with st.expander("Grid"):
        face_zone = st.slider("Face zone (% of depth)", 10, 60, 30)
        face_step = st.slider("Verticals in the face zone (cm)", 6, 30, 10)
        back_step = st.slider("Verticals behind the face (cm)", 10, 60, 25)
        row_step = st.slider("Horizontals (cm)", 6, 40, 14,
                             help="every 2nd one stops at the face zone")
        simplify = st.slider("Profile simplification (cm)", 0.5, 15.0, 3.0, 0.5)
    go = st.button("Make draft", type="primary", use_container_width=True)

if go:
    if up_file is None:
        left.error("Upload a model first.")
    else:
        base = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(up_file.name)[0])[:40] or "model"
        work = tempfile.mkdtemp(prefix="campdraft_")
        src = os.path.join(work, "input" + os.path.splitext(up_file.name)[1].lower())
        with open(src, "wb") as fh:
            fh.write(up_file.getbuffer())
        out = os.path.join(work, "%s_camp_draft" % base)
        sett = Settings(face_zone=face_zone / 100.0, face_step=face_step, back_step=back_step,
                        row_step=row_step, simplify=simplify,
                        side=1 if side.startswith("Right") else -1)
        t0 = time.time()
        try:
            with st.spinner("Making the draft…"):
                d, files = run(src, out, height, up, int(turn), shift, sett)
            read = lambda p: open(p, "rb").read()
            st.session_state.result = dict(
                name=os.path.basename(files["zip"]), zip=read(files["zip"]),
                views=read(files["views"]), check=read(files["check"]), glb=read(files["glb"]),
                info="**%d exits, %d cells, %d triangles per half** (made in %.1f s)"
                     % (len(d.exits), len(d.cells), len(d.tris), time.time() - t0),
                notes=d.notes)
        except ValueError as e:
            st.session_state.pop("result", None)
            left.error(str(e))
        except Exception:
            traceback.print_exc()
            st.session_state.pop("result", None)
            left.error("Something went wrong with this model. Try another file type, "
                       "a different 'Up axis' or 'Turn' setting.")

res = st.session_state.get("result")
with right:
    if res:
        st.markdown(res["info"])
        for n in res["notes"]:
            st.markdown("- " + n)
        st.download_button("⬇ Download everything (.zip)", res["zip"], file_name=res["name"],
                           mime="application/zip", type="primary")
        st.image(res["views"], caption="4 views + exits map", use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            b64 = base64.b64encode(res["glb"]).decode()
            components.html(
                '<script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.0.0/model-viewer.min.js"></script>'
                '<model-viewer src="data:model/gltf-binary;base64,%s" camera-controls auto-rotate '
                'shadow-intensity="1" exposure="1.1" style="width:100%%;height:380px;background:#fff">'
                '</model-viewer><div style="font:12px sans-serif;color:#666">Draft shell – drag to turn</div>' % b64,
                height=410)
        with c2:
            st.image(res["check"], caption="Orientation check", use_container_width=True)
    else:
        st.info("Upload a model and press **Make draft**.")
