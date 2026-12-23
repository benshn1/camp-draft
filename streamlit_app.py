"""Camp Draft – web page (Streamlit, Hebrew). Run locally with `streamlit run streamlit_app.py`,
or host free on Streamlit Community Cloud (see README.md)."""
import base64
import importlib
import os
import re
import sys
import tempfile
import time
import traceback

import streamlit as st
import streamlit.components.v1 as components



def fresh_engine():
    """The server keeps the engine in memory after an update: when its files change, load them again."""
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camp_draft")
    stamp = sorted((e.name, e.stat().st_mtime_ns, e.stat().st_size) for e in os.scandir(d)
                   if e.name.endswith((".py", ".json", ".rb")))
    if getattr(sys.modules.get("camp_draft"), "stamp", None) != stamp:
        for m in [m for m in sys.modules if m.split(".")[0] == "camp_draft"]:
            sys.modules.pop(m, None)
        importlib.invalidate_caches()
    import camp_draft
    camp_draft.stamp = stamp
    return camp_draft


engine = fresh_engine()
Settings, run = engine.Settings, engine.run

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
/* shown right under the button while the head is being built */
.status { direction: rtl; text-align: right; display: flex; align-items: center; gap: 14px; margin-top: 4px;
  background: #EEF6F0; color: #1F2937; border-radius: 12px; padding: 14px 18px; font-family: 'Heebo', sans-serif;
  font-weight: 500; }
.status img { flex: 0 0 auto; width: 92px; height: 92px; animation: turn 6s linear infinite; }
@keyframes turn { to { transform: rotate(360deg); } }
.stat { direction: rtl; text-align: right; font-size: 1.05rem; }
.stButton button, .stDownloadButton button { border-radius: 10px; font-weight: 600; height: 46px; }
[data-testid="stExpander"] { border-radius: 12px; }
/* choices that are not selected: empty circles */
[data-testid="stRadioOption"]:has(input:not(:checked)) > div > div:first-child {
  background: #FFFFFF !important; border: 2px solid #9DB3A5 !important; }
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
  <p>מעלים מודל, ומקבלים ראש מפושט וצבוע לבניה מחנאית – קובץ אחד שמייבאים ל־SketchUp.</p>
</div></div>
""" % logo_html, unsafe_allow_html=True)

# --- the tab at the top left: a click slides a page down, another click (tab, X or outside) closes it ---
HOW_HTML = """
<style>
[data-testid="stHeader"] { pointer-events: none; }
[data-testid="stHeader"] button, [data-testid="stHeader"] a { pointer-events: auto; }
.how { position: relative; z-index: 1000; font-family: 'Heebo', sans-serif; }
.how summary { list-style: none; }
.how summary::-webkit-details-marker { display: none; }
.how .tab { position: fixed; top: 0; left: 22px; z-index: 3; cursor: pointer; direction: rtl; display: flex; gap: 10px;
  align-items: center; background: #FFFFFF; color: #1F2937; font-weight: 700; font-size: .98rem; line-height: 1.3;
  padding: 11px 18px 12px; border-radius: 0 0 14px 14px; box-shadow: 0 6px 20px rgba(0, 0, 0, .28); }
.how .tab:hover { color: #2F7D4A; }
.how summary:focus-visible .tab { outline: 3px solid #8FC7A3; }
.how .tab i { font-style: normal; color: #2F7D4A; font-size: .9rem; }
.how .tab .x { display: none; }
.how details[open] .tab { background: #2F7D4A; color: #FFFFFF; }
.how details[open] .tab .x { display: inline; color: #FFFFFF; }
.how details[open] .tab .v { display: none; }
.how details[open] summary::before { content: ""; position: fixed; inset: 0; z-index: 1; background: rgba(10, 25, 17, .55); }
.how .sheet { position: fixed; top: 0; left: 0; right: 0; z-index: 2; margin: 0 auto; width: min(860px, 100%);
  max-height: 88vh; overflow-y: auto; box-sizing: border-box; direction: rtl; text-align: right; background: #FFFFFF;
  border-radius: 0 0 22px 22px; padding: 78px 46px 40px; box-shadow: 0 18px 50px rgba(0, 0, 0, .45);
  animation: slidedown .45s cubic-bezier(.2, .8, .25, 1); }
@keyframes slidedown { from { transform: translateY(-100%); } to { transform: none; } }
.how .sheet .t { color: #111827; font-size: 1.9rem; font-weight: 800; line-height: 1.25; }
.how .sheet .s { color: #2F7D4A; font-size: 1.3rem; font-weight: 700; margin: 26px 0 8px; }
.how .sheet .p { color: #374151; font-size: 1.06rem; line-height: 1.75; margin: 0 0 12px; }
.how .sheet b { color: #111827; font-weight: 700; }
@media (max-width: 900px) { .block-container { padding-top: 4rem; } }
@media (max-width: 600px) { .how .tab { left: 12px; font-size: .92rem; } .how .sheet { padding: 66px 22px 28px; }
  .how .sheet .t { font-size: 1.5rem; } }
@media (prefers-reduced-motion: reduce) { .how .sheet { animation: none; } }
</style>
<div class="how"><details>
<summary><span class="tab"><span>איך האתר עובד + בעיות</span><i class="v">▼</i><i class="x">✕</i></span></summary>
<div class="sheet">
<div class="t">איך האתר עובד + בעיות</div>
<div class="s">איך האתר עובד</div>
<div class="p">מטרת האתר היא לקבל קובץ <bdi>USDZ</bdi>, להמיר אותו ל־<bdi>3ds</bdi> ובסוף לפשט אותו בסקצ'אפ לפי הצורך במפעלים (ליצור פרופיל, יציאות, מעטפת וכו').</div>
<div class="p">אימנו את ה־<bdi>AI</bdi> לבנות פרופיל תקין, מפת יציאות, ומעטפת בעזרת המצגת משנה שעברה והמון מבנים מוכנים שנשלחו אליו שיקח כדוגמה. לאחר שלמד המרתי את כל מה שהוא למד לקוד או מין הוראות הפעלה בעזרת <bdi>Claude code</bdi>. האתר לא משתמש ב־<bdi>AI</bdi> ומסתמך אך ורק על ההוראות שכתובות בקוד שלו ולכן כרגע מתקשה בסוגים מסויימים של ראשים.</div>
<div class="p">ככל שהזמן יעבור ככה אמשיך לעדכן ולשפר אותו כמה שיותר.</div>
<div class="s">דגשים להפעלה</div>
<div class="p"><b>המודל שמורידים הוא ללא פרופיל ויציאות.</b> לאחר יצירת ראש האופציה הראשונה תהיה להוריד את הראש הסופי - מעטפת חלולה. האופציה השניה תוריד בנוסף אליה פרופיל ומפת יציאות ונכון לעכשיו הם לא חלק מהמודל.</div>
<div class="p">את גובה הראש אפשר לשנות בעזרת <bdi dir="ltr">+-</bdi> או לכתוב את המספר בתיבה. האופציות לכיוון וחיתוך וגודל התאים לא רלוונטיות.</div>
</div>
</details></div>
"""
st.markdown(HOW_HTML, unsafe_allow_html=True)

STEPS_HTML = """
<div class="steps">
  <div class="step"><div class="num">1</div><div><b>הכנה</b><span>המודל מסתובב כשהפנים קדימה, הגוף נחתך מתחת לסנטר, והראש מקבל את הגובה שבחרתם.</span></div></div>
  <div class="step"><div class="num">2</div><div><b>פישוט</b><span>לפי שיטת המצגת: שורות ועמודות ישרות, תאים קטנים בפנים וגדולים בגולגולת, לפי הצורה והצבעים של המודל. פנים אנושיות מקבלות עיניים, גבות, אף, שפתיים ולסת.</span></div></div>
  <div class="step"><div class="num">3</div><div><b>ל־SketchUp</b><span>מורידים קובץ ‎.3ds‎ אחד: ראש סגור, צבוע ובגודל אמיתי. קובץ נוסף מכיל את הבסיס: פרופיל מקווים אופקיים ואנכיים בלבד, עם היציאות.</span></div></div>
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
    (r"The face looked sideways.*", "הפנים במודל הסתכלו הצידה, אז המודל סובב ברבע סיבוב. אם זה לא נכון – בחרו סיבוב ב'כיוון וחיתוך'."),
    (r"Everything under the chin.*", "כל מה שמתחת לסנטר (צוואר, כתפיים, גוף) נחתך, ונבנה רק הראש. אפשר לשנות ב'כיוון וחיתוך'."),
    (r"This model is not one compact head.*",
     "המודל הזה הוא לא ראש אחד סגור (רגליים, חלקים פתוחים או כמה דמויות), ולכן חלקים ממנו מפושטים מאוד. התוצאה הטובה ביותר מתקבלת ממודל של ראש בלבד."),
    (r"No clear nose was found.*", "לא נמצא במודל אף ברור, אז תווי הפנים הונחו בגבהים הרגילים."),
    (r"That half of the model is empty\.", "החצי שנבחר ריק. נסו את הצד השני."),
    (r"The file has no surfaces\.", "לא נמצאו משטחים בקובץ."),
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


def start():
    """the button: from here until the head is ready it stays locked, so a second click can't start over"""
    st.session_state.busy = True
    st.session_state.pop("msg", None)


steps_col, settings = st.columns([1, 1], gap="large")  # steps on the left, model box on the right
steps_col.markdown(STEPS_HTML, unsafe_allow_html=True)
with settings.container(border=True):
    st.markdown("#### המודל שלכם")
    up_file = st.file_uploader("קובץ מודל (‎.usdz‎, ‎.glb‎, ‎.obj‎, ‎.stl‎)", type=EXTS)
    height = st.number_input("גובה הראש (ס״מ)", 50.0, 2000.0, 223.0, 1.0,
                             help="ראש הוויקינג של תורן 2026 הוא 223 ס״מ")
    kind = st.radio("סוג הראש", ["auto", "human", "other"], horizontal=True,
                    format_func={"auto": "אוטומטי", "human": "פנים אנושיות", "other": "מסכה / גולגולת / חיה"}.get,
                    help="פנים אנושיות: מתחילים מראש מוכח עם עיניים, גבות, אף ושפתיים, ומתאימים אותו למודל. "
                         "אחר: בונים שורות ועמודות סביב המודל עצמו")
    with st.expander("כיוון וחיתוך"):
        turn = st.radio("סיבוב (מעלות)", ["auto", 0, 90, 180, 270], horizontal=True,
                        format_func=lambda v: "אוטומטי" if v == "auto" else str(v), help="אם הפנים לא מסתכלות קדימה")
        up = st.radio("איזה ציר למעלה", ["auto", "Y", "Z"], horizontal=True,
                      format_func=lambda v: "אוטומטי" if v == "auto" else v,
                      help="אוטומטי = כמו שכתוב בקובץ")
        cut = st.radio("חיתוך הגוף", ["auto", "no", "pick"], horizontal=True,
                       format_func={"auto": "אוטומטי, מתחת לסנטר", "no": "בלי חיתוך", "pick": "בגובה שאבחר"}.get)
        cut_pct = st.slider("גובה החיתוך (% מגובה המודל)", 1, 95, 50, disabled=cut != "pick")
        side = st.radio("איזה חצי משוכפל", ["right", "left"], horizontal=True,
                        format_func=lambda v: "ימין (‎+x‎)" if v == "right" else "שמאל (‎-x‎)")
        shift = st.slider("הזזת המישור האמצעי (ס״מ)", -30.0, 30.0, 0.0, 0.5)
    with st.expander("גודל התאים"):
        cell = st.slider("תאים באזור הפנים (ס״מ)", 7, 20, 11,
                         help="גדול יותר = פחות קורות. משפיע על מסכות, גולגולות וחיות; בפנים אנושיות התאים קבועים")
    busy = st.session_state.get("busy", False)
    st.button("בונה את הראש…" if busy else "יצירת ראש", type="primary", use_container_width=True, key="go",
              on_click=start, disabled=busy)
    status = st.empty()
    if busy:
        shield = base64.b64encode(open(os.path.join(HERE, "shield.png"), "rb").read()).decode()
        status.markdown('<div class="status"><img src="data:image/png;base64,' + shield + '"/><span>בונה את הראש, זה לוקח עד כדקה. לא צריך ללחוץ שוב.</span></div>',
                        unsafe_allow_html=True)
    elif st.session_state.get("msg"):
        ok, text = st.session_state.msg
        (status.success if ok else status.error)(text)
    st.markdown('<div class="note">לוקח עד כדקה. כדאי לעבור על התוצאה ב־<bdi>SketchUp</bdi>: קרניים, כתרים, '
                'אוזניים גדולות ואביזרים עדיין דורשים עבודת יד.</div>', unsafe_allow_html=True)
settings.markdown('<div class="credits">MF19 Product</div>',
                  unsafe_allow_html=True)

if busy:
    if up_file is None:
        st.session_state.msg = (False, "קודם צריך להעלות מודל. אם כבר בחרתם קובץ, חכו שההעלאה תסתיים ולחצו שוב.")
    else:
        base = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(up_file.name)[0])[:40] or "model"
        work = tempfile.mkdtemp(prefix="campdraft_")
        src = os.path.join(work, "input" + os.path.splitext(up_file.name)[1].lower())
        with open(src, "wb") as fh:
            fh.write(up_file.getbuffer())
        out = os.path.join(work, "%s_camp_draft" % base)
        sett = Settings(kind=kind, cell=float(cell), side=1 if side == "right" else -1)
        t0 = time.time()
        try:
            d, files = run(src, out, height, up, turn, shift, sett, cut != "no",
                           float(cut_pct) if cut == "pick" else None)
            read = lambda p: open(p, "rb").read()
            st.session_state.result = dict(
                name=os.path.basename(files["zip"]), zip=read(files["zip"]), head=read(files["shell"]), base=read(files["base"]),
                views=read(files["views"]), check=read(files["check"]), glb=read(files["glb"]),
                stats=(len(d.exits), len(d.cells), len(d.tris), time.time() - t0),
                notes=[he(n) for n in d.notes])
            st.session_state.msg = (True, "הראש מוכן! גללו למטה כדי להוריד אותו.")
        except ValueError as e:
            st.session_state.pop("result", None)
            st.session_state.msg = (False, he(str(e)))
        except Exception:
            traceback.print_exc()
            st.session_state.pop("result", None)
            st.session_state.msg = (False, "משהו השתבש עם המודל הזה. נסו סוג קובץ אחר, או שנו את 'איזה ציר למעלה' / 'סיבוב'.")
    st.session_state.busy = False
    st.rerun()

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
        if res.get("head"):
            st.download_button("⬇ הורדת הראש המפושט – קובץ אחד לייבוא", res["head"],
                               file_name=res["name"].replace("_camp_draft.zip", "_head.3ds"),
                               mime="application/octet-stream", type="primary", use_container_width=True)
            st.markdown('<div class="note">ב־<bdi>SketchUp</bdi> בוחרים <bdi dir="ltr">File &gt; Import</bdi>, '
                        'בוחרים את הקובץ, לוחצים <bdi>Options</bdi> ומגדירים '
                        '<bdi dir="ltr">Units = Centimeters</bdi>. מקבלים רק את הראש המפושט, צבוע ובגודל האמיתי.</div>',
                        unsafe_allow_html=True)
        if res.get("base"):
            st.download_button("⬇ הורדת הבסיס – פרופיל ויציאות", res["base"],
                               file_name=res["name"].replace("_camp_draft.zip", "_base.3ds"),
                               mime="application/octet-stream", use_container_width=True)
            st.markdown('<div class="note">הבסיס: קו מתאר, ובתוכו רק קווים אופקיים ואנכיים, וכל יציאה יושבת על קו. קצות היציאות מתחברים זה לזה למעלה, למטה ולצדדים. '
                        'מייבאים אותו באותה צורה, והוא נופל בדיוק במקום של הראש.</div>', unsafe_allow_html=True)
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
העלו מודל בצד ימין ולחצו <b>יצירת ראש</b>.
</div>""", unsafe_allow_html=True)

st.markdown('<div class="tagline">אין מקום אחר</div>', unsafe_allow_html=True)
