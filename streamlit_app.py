"""Camp Draft – web page (Streamlit, Hebrew). Run locally with `streamlit run streamlit_app.py`,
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

HERE = os.path.dirname(os.path.abspath(__file__))
EXTS = ["usdz", "usd", "usda", "usdc", "glb", "gltf", "obj", "stl", "ply"]
LOGO = next((os.path.join(HERE, n) for n in ("logo.png", "logo.jpg", "logo.jpeg", "logo.svg", "logo.webp")
             if os.path.exists(os.path.join(HERE, n))), None)

st.set_page_config(page_title="בניה מחנאית", page_icon=LOGO or "⛺", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Heebo:wght@400;500;700;800&family=Bona+Nova:wght@700&display=swap');
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp li, .stApp input,
.stApp small, .hero, .steps, .note { font-family: 'Heebo', sans-serif !important; }
.block-container { padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1180px; }
/* right-to-left text; widgets keep their own direction so sliders still work */
.stMarkdown, .stAlert, [data-testid="stWidgetLabel"], [data-testid="stExpander"] summary,
[data-testid="stCaptionContainer"], .stRadio label, [data-testid="stFileUploaderDropzoneInstructions"] {
  direction: rtl; text-align: right; }
[data-testid="stImageCaption"] { direction: rtl; }
/* calm forest background, white cards on top */
.stApp { background: linear-gradient(180deg, #22402F 0%, #1A3325 100%) fixed; }
[data-testid="stHeader"] { background: transparent; }
.hero, .step, .card {
  background: #FFFFFF; border: none !important; border-radius: 18px;
  box-shadow: 0 8px 28px rgba(0, 0, 0, .22); }
/* the two bordered boxes (settings, results): Streamlit 1.5x and older markup */
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"],
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF; border: none !important; border-radius: 18px;
  box-shadow: 0 8px 28px rgba(0, 0, 0, .22); padding: 30px 34px; }
/* buttons and fields that would take the dark page color: keep them white */
[data-testid="stBaseButton-secondary"], [data-testid="stFileUploader"] button {
  background: #FFFFFF !important; color: #1F2937 !important; border: 1px solid #D3DED7 !important; }
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stFileUploader"] button:hover {
  border-color: #2F7D4A !important; color: #2F7D4A !important; }
[data-testid="stExpander"] details, [data-testid="stExpander"] summary { background: #FFFFFF; }
[data-testid="stAlert"], [data-testid="stAlert"] > div, [data-testid="stAlertContainer"] {
  background: #EEF6F0 !important; color: #1F2937 !important; border-radius: 12px; }
[data-testid="stAlert"] p, [data-testid="stAlert"] svg { color: #1F2937 !important; fill: #2F7D4A; }
[data-testid="stFileChip"], [data-testid="stFileUploaderFile"] {
  background: #FFFFFF !important; border: 1px solid #D3DED7; border-radius: 10px; }
[data-testid="stFileChip"] *, [data-testid="stFileUploaderFile"] * { color: #1F2937 !important; }
.topline { direction: rtl; display: flex; justify-content: center; align-items: baseline; gap: 22px;
  flex-wrap: wrap; margin: 0 0 22px; }
.byline { direction: ltr; color: #FFFFFF; font-size: 1.05rem; font-family: 'Heebo', sans-serif;
  text-shadow: 0 2px 10px rgba(0, 0, 0, .25); }
.tagline { direction: rtl; text-align: center; color: #FFFFFF; font-family: 'Bona Nova', serif !important;
  font-weight: 700; font-size: 2.3rem; line-height: 1.2; margin: 44px 0 8px; letter-spacing: .5px;
  text-shadow: 0 2px 10px rgba(0, 0, 0, .25); }
.credits { direction: ltr; text-align: right; color: rgba(255, 255, 255, .72); font-size: .8rem;
  line-height: 1.55; margin: 12px 6px 0; font-family: 'Heebo', sans-serif; }
.hero { direction: rtl; text-align: right; display: flex; align-items: center; gap: 22px;
  padding: 30px 36px; margin-bottom: 34px; }
.hero img { width: 96px; height: 96px; object-fit: cover; border-radius: 16px; box-shadow: 0 2px 10px rgba(0,0,0,.12); }
.hero h1 { font-size: 2.3rem; font-weight: 800; margin: 0; padding: 0; color: #111827; }
.hero p { margin: 6px 0 0; color: #4B5563; font-size: 1.05rem; }
.steps { direction: rtl; display: flex; flex-direction: column; gap: 20px; }
.step { display: flex; align-items: flex-start; gap: 18px; padding: 26px 30px; text-align: right; }
.step .num { flex: 0 0 auto; width: 42px; height: 42px; border-radius: 50%; background: #2F7D4A;
  color: #fff; font-weight: 800; font-size: 1.15rem; display: flex; align-items: center; justify-content: center; }
.step b { display: block; color: #111827; font-size: 1.15rem; font-weight: 700; margin-bottom: 6px; }
.step span { color: #4B5563; font-size: 1rem; line-height: 1.6; }
.row-gap { height: 18px; }
.note { direction: rtl; text-align: right; color: #6B7280; font-size: .88rem; margin-top: 8px; }
.stat { direction: rtl; text-align: right; font-size: 1.05rem; }
.stButton button, .stDownloadButton button { border-radius: 10px; font-weight: 600; height: 46px; }
[data-testid="stExpander"] { border-radius: 12px; }
@media (max-width: 800px) { .hero h1 { font-size: 1.7rem; } .step { padding: 20px 22px; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

logo_html = ""
if LOGO:
    mime = "image/svg+xml" if LOGO.endswith(".svg") else "image/" + LOGO.rsplit(".", 1)[1].replace("jpg", "jpeg")
    logo_html = '<img src="data:%s;base64,%s"/>' % (mime, base64.b64encode(open(LOGO, "rb").read()).decode())
st.markdown("""
<div class="topline"><div class="byline">By Nadav Frige, Ben Shneiderman, Adam Vardi</div></div>
<div class="hero">%s<div>
  <h1>בניה מחנאית</h1>
  <p>מעלים מודל, ומקבלים טיוטה ראשונה של ראש לבניה מחנאית: פרופיל, יציאות ומעטפת – מוכנים ל־SketchUp.</p>
</div></div>
""" % logo_html, unsafe_allow_html=True)

STEPS_HTML = """
<div class="steps">
  <div class="step"><div class="num">1</div><div><b>המרה</b><span>המודל מומר ל־‎.3ds‎, בגובה שבחרתם, כשהפנים קדימה.</span></div></div>
  <div class="step"><div class="num">2</div><div><b>טיוטה</b><span>לפי שיטת המצגת: פרופיל אמצעי, אנכיים ואופקיים (לפחות 6 ס״מ ביניהם), יציאות אל פני המודל, ומעטפת עם אלכסונים מוסתרים.</span></div></div>
  <div class="step"><div class="num">3</div><div><b>ל־SketchUp</b><span>קבצים לבנייה ב־SketchUp עם קווי הפרופיל והיציאות, ותמונה של 4 מבטים ומפת היציאות.</span></div></div>
</div>
"""

# --- photo gallery on the empty sides (wide screens only): 1, 4, 6 left; 2, 3, 5 right ---
GALLERY_CSS = """
<style>
.gallery { position: fixed; top: 0; bottom: 0; z-index: 0; pointer-events: none; display: none;
  width: calc((100vw - 1180px) / 2); flex-direction: column; justify-content: space-evenly; align-items: center;
  padding: 26px 0; }
.gallery.left { left: 0; } .gallery.right { right: 0; }
@media (min-width: 1560px) { .gallery { display: flex; } }
.print { position: relative; pointer-events: auto; border-radius: 3px; overflow: hidden; width: min(calc((100vw - 1180px) / 2 - 70px), calc((100vh - 170px) / 3 * 1.45), 380px);
  box-shadow: 0 16px 34px rgba(0, 0, 0, .5), 0 2px 4px rgba(0, 0, 0, .3);
  transition: transform .35s ease, box-shadow .35s ease; }
.print img { display: block; width: 100%; aspect-ratio: 3 / 2; object-fit: cover;
  filter: sepia(.5) grayscale(.35) contrast(1.08) brightness(.93); transition: filter .5s ease; }
.print::after { content: ""; position: absolute; inset: 0; pointer-events: none;
  box-shadow: inset 0 0 38px rgba(40, 25, 5, .55); }
.print:hover { transform: scale(1.06) !important; box-shadow: 0 22px 44px rgba(0, 0, 0, .6); z-index: 2; }
.print:hover img { filter: none; }
.gallery.left .print:nth-child(1) { transform: translateX(-14px); }
.gallery.left .print:nth-child(2) { transform: translateX(22px); }
.gallery.left .print:nth-child(3) { transform: translateX(-6px); }
.gallery.right .print:nth-child(1) { transform: translateX(14px); }
.gallery.right .print:nth-child(2) { transform: translateX(-22px); }
.gallery.right .print:nth-child(3) { transform: translateX(8px); }
.block-container { position: relative; z-index: 1; }
</style>
"""


@st.cache_data
def gallery_html():
    def img(n):
        p = os.path.join(HERE, "gallery", "photo%d.jpg" % n)
        if not os.path.exists(p):
            return ""
        return '<div class="print"><img src="data:image/jpeg;base64,%s"/></div>' % base64.b64encode(
            open(p, "rb").read()).decode()
    return ('<div class="gallery left">%s</div><div class="gallery right">%s</div>'
            % ("".join(img(n) for n in (1, 4, 6)), "".join(img(n) for n in (2, 3, 5))))


st.markdown(GALLERY_CSS + gallery_html(), unsafe_allow_html=True)

HE_MSG = [
    (r"The middle cut was open \(open neck or gaps\); (\d+) gap\(s\) were closed with straight lines, the longest (\d+) cm\.",
     r"החתך האמצעי היה פתוח (צוואר פתוח או חורים): נסגרו \1 פערים בקווים ישרים, הארוך ביותר \2 ס״מ."),
    (r"The middle cut has (\d+) separate pieces – only the biggest one is used\.",
     r"בחתך האמצעי יש \1 חלקים נפרדים – נעשה שימוש רק בגדול ביותר."),
    (r"(\d+) exits found no surface; they were filled from their neighbours\.",
     r"\1 יציאות לא פגשו את פני המודל, והאורך שלהן הושלם מהשכנות."),
    (r"The middle plane x=0 does not cut the model.*",
     "המישור האמצעי לא חותך את המודל. נסו לשנות את 'כיוון' או להזיז את המישור האמצעי."),
    (r"No exit reached the model surface.*",
     "אף יציאה לא הגיעה לפני המודל. בדקו את הכיוון ואת הצד שנבחר."),
    (r"Parts of the model do not cross the middle plane.*",
     "חלקים מהמודל לא חוצים את המישור האמצעי (למשל לסת נפרדת), לכן הפרופיל הוא קו המתאר של כל המודל מהצד."),
    (r"No meshes found in the USD file\.","לא נמצאו משטחים בקובץ ה־USD."),
    (r"Could not open the USD file\.", "לא הצלחתי לפתוח את קובץ ה־USD."),
    (r"Could not make a closed profile from the middle cut\.", "לא הצלחתי לבנות פרופיל סגור מהחתך האמצעי."),
    (r"The model has no height\.", "למודל אין גובה – בדקו את ציר ה'למעלה'."),
]


def he(msg):
    for pat, rep in HE_MSG:
        if re.fullmatch(pat, msg):
            return re.sub(pat, rep, msg)
    return msg


steps_col, settings = st.columns([1, 1], gap="large")  # steps on the left, model box on the right
steps_col.markdown(STEPS_HTML, unsafe_allow_html=True)
with settings.container(border=True):
    st.markdown("#### המודל שלכם")
    up_file = st.file_uploader("קובץ מודל (‎.usdz‎, ‎.glb‎, ‎.obj‎, ‎.stl‎)", type=EXTS)
    height = st.number_input("גובה הראש (ס״מ)", 50.0, 2000.0, 223.0, 1.0,
                             help="ראש הוויקינג של תורן 2026 הוא 223 ס״מ")
    with st.expander("כיוון"):
        up = st.radio("איזה ציר למעלה", ["auto", "Y", "Z"], horizontal=True,
                      format_func=lambda v: "אוטומטי" if v == "auto" else v,
                      help="אוטומטי = כמו שכתוב בקובץ")
        turn = st.radio("סיבוב (מעלות)", [0, 90, 180, 270], horizontal=True,
                        help="אם הפנים לא מסתכלות קדימה")
        shift = st.slider("הזזת המישור האמצעי (ס״מ)", -30.0, 30.0, 0.0, 0.5)
        side = st.radio("מאיזה צד לקחת יציאות", ["right", "left"], horizontal=True,
                        format_func=lambda v: "ימין (‎+x‎)" if v == "right" else "שמאל (‎-x‎)")
    with st.expander("רשת"):
        face_zone = st.slider("אזור הפנים (% מהעומק)", 10, 60, 30)
        face_step = st.slider("מרווח אנכיים באזור הפנים (ס״מ)", 6, 30, 10)
        back_step = st.slider("מרווח אנכיים מאחורי הפנים (ס״מ)", 10, 60, 25)
        row_step = st.slider("מרווח אופקיים (ס״מ)", 6, 40, 14,
                             help="כל אופקי שני נעצר בסוף אזור הפנים – לבנים גדולות מאחור")
        simplify = st.slider("פישוט הפרופיל (ס״מ)", 0.5, 15.0, 3.0, 0.5)
    go = st.button("יצירת טיוטה", type="primary", use_container_width=True)
    st.markdown('<div class="note">זו נקודת התחלה שנבנתה לפי כללים. עיניים, גבות, אף, לסת, קרניים '
                'וה"זרימה" הסופית עדיין דורשים עבודת יד.</div>', unsafe_allow_html=True)
settings.markdown('<div class="credits">MF19 Product</div>',
                  unsafe_allow_html=True)

if go:
    if up_file is None:
        settings.error("קודם צריך להעלות מודל.")
    else:
        base = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(up_file.name)[0])[:40] or "model"
        work = tempfile.mkdtemp(prefix="campdraft_")
        src = os.path.join(work, "input" + os.path.splitext(up_file.name)[1].lower())
        with open(src, "wb") as fh:
            fh.write(up_file.getbuffer())
        out = os.path.join(work, "%s_camp_draft" % base)
        sett = Settings(face_zone=face_zone / 100.0, face_step=face_step, back_step=back_step,
                        row_step=row_step, simplify=simplify, side=1 if side == "right" else -1)
        t0 = time.time()
        try:
            with st.spinner("מכין את הטיוטה…"):
                d, files = run(src, out, height, up, int(turn), shift, sett)
            read = lambda p: open(p, "rb").read()
            st.session_state.result = dict(
                name=os.path.basename(files["zip"]), zip=read(files["zip"]), combined=read(files["combined"]),
                views=read(files["views"]), check=read(files["check"]), glb=read(files["glb"]),
                stats=(len(d.exits), len(d.cells), len(d.tris), time.time() - t0),
                notes=[he(n) for n in d.notes])
        except ValueError as e:
            st.session_state.pop("result", None)
            settings.error(he(str(e)))
        except Exception:
            traceback.print_exc()
            st.session_state.pop("result", None)
            settings.error("משהו השתבש עם המודל הזה. נסו סוג קובץ אחר, או שנו את 'איזה ציר למעלה' / 'סיבוב'.")

res = st.session_state.get("result")
st.markdown('<div class="row-gap"></div>', unsafe_allow_html=True)
_, results, _ = st.columns([1, 10, 1])  # results: wide, centred under everything
with results.container(border=True):
    if res:
        ex, ce, tr, sec = res["stats"]
        m3, m2, m1 = st.columns(3)  # right to left: exits first
        m1.metric("יציאות", ex)
        m2.metric("תאים", ce)
        m3.metric("משולשים בחצי", tr)
        for n in res["notes"]:
            st.info(n)
        if res.get("combined"):
            st.download_button("⬇ הורדת קובץ אחד לייבוא – המודל והטיוטה יחד", res["combined"],
                               file_name=res["name"].replace(".zip", ".3ds"), mime="application/octet-stream",
                               type="primary", use_container_width=True)
            st.markdown('<div class="note">ב־<bdi>SketchUp</bdi> בוחרים <bdi dir="ltr">File &gt; Import</bdi>, '
                        'בוחרים את הקובץ, לוחצים <bdi>Options</bdi> ומגדירים '
                        '<bdi dir="ltr">Units = Centimeters</bdi>. המודל יופיע באפור שקוף והטיוטה בכתום.</div>',
                        unsafe_allow_html=True)
        st.download_button("⬇ הורדת כל הקבצים (‎.zip‎)", res["zip"], file_name=res["name"],
                           mime="application/zip", use_container_width=True)
        st.image(res["views"], caption="4 מבטים (קדימה, צד, 3/4, אחורה) ומפת היציאות",
                 use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            b64 = base64.b64encode(res["glb"]).decode()
            components.html(
                '<script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.0.0/model-viewer.min.js"></script>'
                '<model-viewer src="data:model/gltf-binary;base64,%s" camera-controls auto-rotate '
                'camera-orbit="-30deg 75deg auto" shadow-intensity="1" exposure="1.1" '
                'style="width:100%%;height:360px;background:#F2F6F3;border-radius:14px"></model-viewer>'
                '<div style="font:13px Heebo,sans-serif;color:#6B7280;direction:rtl;text-align:center;margin-top:6px">'
                'המעטפת בתלת־ממד – גררו כדי לסובב</div>' % b64, height=395)
        with c2:
            st.image(res["check"], caption="בדיקת כיוון: הפנים מקדימה, המישור האמצעי באמצע",
                     use_container_width=True)
    else:
        st.markdown("""
<div style="direction:rtl;text-align:right;border:2px dashed #CFE0D4;border-radius:18px;
padding:60px 30px;color:#6B7280;background:#FAFDFA">
<div style="font-size:2.4rem">⛺</div>
<div style="font-size:1.2rem;font-weight:700;color:#374151;margin:8px 0 4px">התוצאות יופיעו כאן</div>
העלו מודל בצד ימין ולחצו <b>יצירת טיוטה</b>.
</div>""", unsafe_allow_html=True)

st.markdown('<div class="tagline">אין מקום אחר</div>', unsafe_allow_html=True)
