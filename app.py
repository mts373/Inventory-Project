from pathlib import Path
import tempfile
import cv2
import numpy as np
import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

from detector import ShelfDetector
from analysis import analyze_shelf
from database import init_db, save_scan, get_recent_scans, get_summary
from viz import draw_results
from forecasting.forecast import prepare_sales, forecast_product, evaluate_holdout
from inventory.reorder import calculate_reorder

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"
DB_PATH = BASE_DIR / "data" / "retail_shelf.db"

st.set_page_config(page_title="Restock Lens | Smart Inventory", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
init_db(DB_PATH)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
  --plum-900:#2A1A3D; --plum-700:#3D2456; --plum-600:#5F3475; --magenta:#893172;
  --cream:#ECDFD2; --navy:#081849; --text-soft:#6F6A78;
  --glass:rgba(255,255,255,0.58); --glass-border:rgba(61,36,86,0.12);
  --shadow-md:0 10px 26px rgba(42,26,61,0.08);
  --grad:linear-gradient(135deg,#3D2456 0%,#5F3475 55%,#893172 100%);
}

html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:radial-gradient(1200px 600px at 85% -10%, #F5ECE3 0%, transparent 60%),
                   linear-gradient(160deg,#ECDFD2 0%,#E6D5C5 60%,#F1E6DC 100%); color:var(--navy);}
.block-container {padding-top:1.4rem; padding-bottom:3rem; max-width:1480px;}

/* Top bar */
header[data-testid="stHeader"] {background:transparent !important; border-bottom:none !important;}
[data-testid="stAppDeployButton"], .stDeployButton {display:none !important;}

/* Sidebar */
[data-testid="stSidebar"] {background:linear-gradient(180deg,#3D2456 0%,#2A1A3D 100%); border-right:0;}
[data-testid="stSidebar"] * {color:#ECDFD2 !important;}
[data-testid="stSidebar"] h2 {font-family:Manrope,sans-serif; font-weight:800;}
[data-testid="stSidebar"] h3 {font-family:Manrope,sans-serif; font-size:13px !important; text-transform:uppercase; letter-spacing:1.4px; opacity:.85;}
[data-testid="stSidebar"] hr {border-color:rgba(236,223,210,.14) !important; margin:1.1rem 0;}
[data-testid="stSidebar"] [data-testid="stNumberInput"] div[data-baseweb="input"],
[data-testid="stSidebar"] [data-testid="stNumberInput"] div[data-baseweb="base-input"] {
  background:rgba(255,255,255,.08) !important; border:1px solid rgba(236,223,210,.22) !important; border-radius:12px !important;
}
[data-testid="stSidebar"] [data-testid="stNumberInput"] input {
  background:transparent !important; color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; box-shadow:none !important;
}
[data-testid="stSidebar"] input:focus, [data-testid="stSidebar"] input:active {background:transparent !important; box-shadow:none !important; outline:none !important;}
[data-testid="stSidebar"] input::selection {background:rgba(137,49,114,.6) !important;}
[data-testid="stSidebar"] [data-testid="stNumberInput"] button {color:#ECDFD2 !important; background:transparent !important;}
[data-testid="stSlider"] [role="slider"] {background-color:#893172 !important; border-color:#893172 !important; box-shadow:0 0 0 4px rgba(137,49,114,.25) !important;}

/* Hero */
.hero {position:relative; overflow:hidden; padding:30px 34px; border-radius:26px; color:white;
       background:linear-gradient(115deg,#2A1A3D 0%,#5F3475 55%,#893172 100%);
       box-shadow:0 22px 50px rgba(42,26,61,.28); margin-bottom:24px;}
.hero::after {content:""; position:absolute; right:-60px; top:-60px; width:260px; height:260px; border-radius:50%;
              background:radial-gradient(circle, rgba(236,223,210,.22) 0%, transparent 70%);}
.hero-kicker {font-size:12px; letter-spacing:2.2px; text-transform:uppercase; opacity:.8; font-weight:700;}
.hero h1 {font-family:Manrope,sans-serif; font-size:32px; line-height:1.18; margin:10px 0 8px; color:white; font-weight:800;}
.hero p {margin:0; opacity:.86; font-size:15px;}

/* Section headings */
.section-title {font-family:Manrope,sans-serif; font-weight:800; font-size:22px; color:var(--navy); margin:14px 0 4px; letter-spacing:-.2px;}
.section-sub {color:var(--plum-600); font-size:14px; margin-bottom:18px;}
.sub-title {font-family:Manrope,sans-serif; font-weight:800; font-size:17px; color:var(--navy); margin:18px 0 10px;}

/* Glass surfaces */
.panel {background:var(--glass); backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
        border:1px solid var(--glass-border); border-radius:22px; box-shadow:var(--shadow-md); padding:22px 24px;}

/* KPI cards: one consistent style for every card */
.metric-card {position:relative; overflow:hidden; padding:22px 24px 20px; min-height:132px; border-radius:22px;
              background:var(--grad); box-shadow:0 18px 40px rgba(61,36,86,.26); color:#fff;}
.metric-card::after {content:""; position:absolute; right:-30px; bottom:-40px; width:140px; height:140px; border-radius:50%;
                     background:radial-gradient(circle, rgba(236,223,210,.18) 0%, transparent 70%);}
.metric-label {font-size:11.5px; color:rgba(236,223,210,.88); font-weight:800; text-transform:uppercase; letter-spacing:1px;}
.metric-value {font-family:Manrope,sans-serif; font-size:36px; color:#FFFFFF; font-weight:800; margin-top:8px; letter-spacing:-.5px; line-height:1.1;}
.metric-note {font-size:13px; color:rgba(236,223,210,.82); margin-top:6px;}

/* Module chips */
.chip-wrap {display:flex; flex-wrap:wrap; gap:8px; margin-top:6px;}
.chip {padding:7px 14px; border-radius:999px; background:rgba(95,52,117,.10); color:var(--plum-600); font-weight:700; font-size:13px; border:1px solid rgba(95,52,117,.14);}

/* Scan mode selector as a pill group */
div[data-testid="stRadio"] [role="radiogroup"] {background:rgba(255,255,255,.6); border:1px solid var(--glass-border);
  padding:5px; border-radius:999px; display:inline-flex; gap:4px; box-shadow:var(--shadow-md);}
div[data-testid="stRadio"] [role="radiogroup"] > label {padding:9px 18px; border-radius:999px; margin:0; transition:all .2s ease;}
div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {background:var(--grad);}
div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) p {color:#FFFFFF !important;}
div[data-testid="stRadio"] [data-baseweb="radio"] > div:first-child {display:none !important;}
div[data-testid="stRadio"] label p {font-weight:700; color:var(--plum-600);}

/* Tabs */
div[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:6px; border-bottom:1px solid rgba(61,36,86,.12);}
div[data-testid="stTabs"] button[role="tab"] {font-weight:700; padding:12px 18px; border-radius:12px 12px 0 0; color:var(--plum-600) !important;}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {color:var(--magenta) !important;}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background:linear-gradient(90deg,var(--plum-600),var(--magenta)) !important; height:3px !important;}

/* Buttons */
.stButton button[kind="primary"] {background:linear-gradient(100deg,#5F3475 0%,#893172 100%); border:0; color:#fff;
    border-radius:14px; padding:.75rem 1.6rem; font-weight:700; letter-spacing:.2px; font-size:15px;
    box-shadow:0 12px 26px rgba(137,49,114,.28); transition:transform .15s ease, box-shadow .15s ease;}
.stButton button[kind="primary"]:hover {transform:translateY(-1px); box-shadow:0 16px 32px rgba(137,49,114,.36); color:#fff;}
.stButton button {border-radius:12px;}

/* Uploads and camera */
[data-testid="stFileUploader"] {background:rgba(255,255,255,.45); border:1.5px dashed rgba(137,49,114,.40); border-radius:20px; padding:14px;}
[data-testid="stFileUploaderDropzone"] {background:transparent !important; border:none !important;}
[data-testid="stFileUploaderDropzone"] button {background:linear-gradient(100deg,#5F3475,#893172) !important; color:#fff !important; border:0 !important; border-radius:10px !important;}
[data-testid="stCameraInput"] {background:rgba(255,255,255,.45); border-radius:20px; padding:10px;}

/* Inputs in main area */
div[data-testid="stNumberInput"] input, div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {background:rgba(255,255,255,.7) !important; border-radius:12px !important;}

/* Images */
[data-testid="stImage"] img {border-radius:20px; box-shadow:0 14px 34px rgba(42,26,61,.14); border:1px solid rgba(255,255,255,.7);}
[data-testid="stImageCaption"] {color:var(--plum-600) !important; font-weight:600; font-size:13px;}

/* Tables and alerts */
div[data-testid="stDataFrame"] {border-radius:18px; overflow:hidden; border:1px solid var(--glass-border); box-shadow:var(--shadow-md); background:rgba(255,255,255,.6);}
div[data-testid="stAlert"] {border-radius:16px; border:1px solid rgba(137,49,114,.14); background:rgba(255,255,255,.65); box-shadow:var(--shadow-md);}
hr {border-color:rgba(61,36,86,.12);}
.small-muted {color:var(--text-soft); font-size:13px;}
.footer {text-align:center; color:var(--plum-600); font-size:11px; letter-spacing:1.4px; padding:28px 0 6px; opacity:.8;}

/* Sidebar threshold field: dark glass, readable value */
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {background:rgba(255,255,255,.08) !important; border:1px solid rgba(236,223,210,.22) !important; border-radius:12px !important;}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] * {background-color:transparent !important; border:none !important; box-shadow:none !important;}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] input {color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important;}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button {color:#ECDFD2 !important;}

/* Forecast chart card */
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {background:rgba(255,255,255,.55); border:1px solid var(--glass-border); border-radius:22px; padding:18px 14px 8px; box-shadow:var(--shadow-md);}

/* ---------- v5: larger type, KPI cards and buttons ---------- */
.stMarkdown p, .stMarkdown li, label p, [data-testid="stWidgetLabel"] p {font-size:17px !important;}
[data-testid="stCaptionContainer"] p, .stCaption {font-size:15px !important;}
div[data-testid="stTabs"] button[role="tab"] {font-size:18px !important; padding:14px 22px !important;}
.section-title {font-size:31px !important; letter-spacing:-.4px !important;}
.section-sub {font-size:18px !important; margin-bottom:22px !important;}
.sub-title {font-size:23px !important; margin:24px 0 12px !important;}
.small-muted {font-size:16px !important;}

.metric-card {min-height:160px !important; padding:28px 30px 26px !important; border-radius:24px !important;
              transition:transform .2s ease, box-shadow .2s ease;}
.metric-card:hover {transform:translateY(-3px); box-shadow:0 28px 56px rgba(61,36,86,.34) !important;}
.metric-label {font-size:14px !important; letter-spacing:1.3px !important;}
.metric-value {font-size:48px !important; letter-spacing:-1px !important; margin-top:10px !important;}
.metric-note {font-size:16px !important; margin-top:8px !important;}

.stButton button[kind="primary"] {font-size:18px !important; padding:.9rem 2.2rem !important; border-radius:16px !important;}
.stButton button:not([kind="primary"]) {font-size:16px !important; padding:.7rem 1.4rem !important; border-radius:14px !important;}
[data-testid="stFileUploaderDropzone"] button {font-size:16px !important; padding:.6rem 1.2rem !important;}

/* Styled tables for Overview and Scan History */
.tbl-wrap {overflow-x:auto; border-radius:22px; background:rgba(255,255,255,.62); border:1px solid rgba(61,36,86,.12);
           box-shadow:0 10px 26px rgba(42,26,61,.08); padding:8px;}
.tbl {width:100%; border-collapse:separate; border-spacing:0; font-size:17px; color:#081849;}
.tbl th {text-align:left; background:rgba(95,52,117,.09); color:#5F3475; font-weight:800; text-transform:uppercase;
         letter-spacing:.8px; font-size:14px; padding:16px 18px; white-space:nowrap;}
.tbl td {padding:16px 18px; border-top:1px solid rgba(61,36,86,.08); font-weight:500; white-space:nowrap;}
.tbl tbody tr:hover td {background:rgba(137,49,114,.06);}
.tbl th:first-child {border-top-left-radius:14px;}
.tbl th:last-child {border-top-right-radius:14px;}

/* ---------- v6: navigation tabs only (Overview, Shelf Scanner, Scan History, Sales Forecast, Reorder Planner) ---------- */
div[data-testid="stTabs"] [data-baseweb="tab-list"] {
  display:flex; gap:6px; padding:6px; width:fit-content; max-width:100%; overflow-x:auto;
  background:rgba(255,255,255,.55); border:1px solid rgba(61,36,86,.12); border-radius:20px;
  box-shadow:0 10px 26px rgba(42,26,61,.08); margin-bottom:26px; border-bottom:none !important;
}
div[data-testid="stTabs"] button[role="tab"] {
  font-size:17px !important; font-weight:700 !important; padding:12px 22px !important; border-radius:14px !important;
  color:#5F3475 !important; background:transparent !important; white-space:nowrap; transition:background .2s ease, color .2s ease;
}
div[data-testid="stTabs"] button[role="tab"]:hover {background:rgba(95,52,117,.08) !important; color:#893172 !important;}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  background:linear-gradient(100deg,#5F3475 0%,#893172 100%) !important; color:#FFFFFF !important;
  box-shadow:0 8px 18px rgba(137,49,114,.28);
}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"], div[data-testid="stTabs"] [data-baseweb="tab-border"] {display:none !important;}
</style>
""", unsafe_allow_html=True)

def forecast_chart(df):
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    base = alt.Chart(data).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%a %d", labelColor="#5F3475", domainColor="#CCCACC", tickColor="#CCCACC", labelFontSize=12)),
        y=alt.Y("predicted_units:Q", title=None, axis=alt.Axis(labelColor="#5F3475", gridColor="#E6DDEB", domain=False, tickColor="#CCCACC", labelFontSize=12)),
        tooltip=[alt.Tooltip("date:T", format="%a %d %b %Y", title="Date"), alt.Tooltip("predicted_units:Q", format=".1f", title="Units")],
    )
    area = base.mark_area(color="#893172", opacity=0.18, line=False)
    line = base.mark_line(color="#5F3475", strokeWidth=3, interpolate="monotone")
    points = base.mark_circle(size=90, color="#893172", stroke="#FFFFFF", strokeWidth=2)
    return (area + line + points).properties(height=320).configure_view(strokeWidth=0, fill="transparent")

def styled_table(df):
    table = df.to_html(index=False, classes="tbl", border=0, escape=True)
    flat = "".join(line.strip() for line in table.splitlines())
    st.markdown(f'<div class="tbl-wrap">{flat}</div>', unsafe_allow_html=True)

def metric_card(label, value, note=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Restock Lens")
    st.caption("SMART INVENTORY PLATFORM")
    st.divider()
    st.markdown("### Scan controls")
    confidence = st.slider("Detection confidence", 0.05, 0.95, 0.35, 0.05)
    low_stock_threshold = st.number_input(
        "Low-stock threshold (objects)", min_value=0, max_value=5000,
        value=5, step=1, format="%d", key="low_stock_threshold"
    )
    gap_factor = st.slider("Gap sensitivity", 1.2, 4.0, 2.0, 0.1)
    st.divider()
    

st.markdown("""
<div class="hero">
  <div class="hero-kicker">Retail intelligence workspace</div>
  <h1>AI-Based Smart Inventory Management</h1>
  <p>See your shelves clearly. Track inventory confidently. Plan replenishment ahead.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.markdown('<div class="panel"><div class="section-title">Model setup</div><p class="section-sub">Place your trained <b>best.pt</b> file inside the <code>models</code> folder to enable shelf scanning.</p></div>', unsafe_allow_html=True)
    st.stop()

@st.cache_resource
def load_detector(path):
    return ShelfDetector(path)

try:
    detector = load_detector(str(MODEL_PATH))
except Exception:
    st.markdown('<div class="panel"><div class="section-title">Model could not be loaded</div><p class="section-sub">Check that <code>models/best.pt</code> is a valid Ultralytics model and that the project dependencies are installed.</p></div>', unsafe_allow_html=True)
    st.stop()

tab_scan, tab_overview, tab_history, tab_forecast, tab_reorder = st.tabs([
    "◉  Shelf Scanner", "⌂  Overview", "▤  Scan History", "↗  Sales Forecast", "▣  Reorder Planner"
])

with tab_overview:
    st.markdown('<div class="section-title">Your inventory at a glance</div><div class="section-sub">A clean overview of recent shelf activity and monitoring status.</div>', unsafe_allow_html=True)
    summary = get_summary(DB_PATH)
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card("Total scans", summary["total_scans"], "Saved scan records")
    with c2: metric_card("Low-stock scans", summary["low_stock_scans"], "Scans needing attention")
    with c3: metric_card("Average objects", f'{summary["average_objects"]:.1f}', "Per recorded scan")
    with c4: metric_card("Detection model", "YOLOv8", "Trained shelf-object model")
    st.write("")
    recent = get_recent_scans(DB_PATH, limit=8)
    st.markdown('<div class="sub-title">Recent activity</div>', unsafe_allow_html=True)
    if recent is not None and not recent.empty:
        styled_table(recent)
    else:
        st.markdown('<div class="panel"><span class="small-muted">Your recent scans will appear here after the first shelf analysis.</span></div>', unsafe_allow_html=True)

with tab_scan:
    st.markdown('<div class="section-title">Shelf scanner</div><div class="section-sub">Upload a shelf image, use your webcam, or upload a video. This scanner opens first so you can test immediately.</div>', unsafe_allow_html=True)
    mode = st.radio("Input source", ["Upload image", "Webcam capture", "Upload video"], horizontal=True, label_visibility="collapsed")
    uploaded = None
    if mode == "Upload image":
        uploaded = st.file_uploader("Drop a shelf image here", type=["jpg","jpeg","png","webp"], key="image_upload")
    elif mode == "Webcam capture":
        uploaded = st.camera_input("Capture shelf")
    else:
        uploaded = st.file_uploader("Drop a video here", type=["mp4","mov","avi","mkv"], key="video_upload")
    if uploaded is not None and mode != "Upload video":
        image = Image.open(uploaded).convert("RGB")
        frame = np.array(image)
        st.image(frame, caption="Selected shelf image", use_container_width=True)
        if st.button("Run shelf analysis", type="primary"):
            with st.spinner("Analyzing shelf layout..."):
                detections = detector.predict(frame, confidence)
                analysis = analyze_shelf(detections, frame.shape, gap_factor=gap_factor)
                rendered = draw_results(frame, detections, analysis)
                status = "LOW STOCK" if analysis["object_count"] <= low_stock_threshold else "STOCK OK"
                save_scan(DB_PATH, input_type=mode, object_count=analysis["object_count"], gap_count=analysis["gap_count"], status=status, confidence=confidence)
            st.markdown('<div class="sub-title">Scan overview</div>', unsafe_allow_html=True)
            a,b,c = st.columns(3)
            with a: metric_card("Detected objects", analysis["object_count"], "Model detections")
            with b: metric_card("Estimated shelf gaps", analysis["gap_count"], "Detected spacing regions")
            with c: metric_card("Stock status", status, "Based on configured threshold")
            if status == "LOW STOCK":
                st.warning("Low stock detected. Review this shelf and plan replenishment.")
            st.write("")
            original, result = st.columns(2)
            with original:
                st.markdown("**Original image**")
                st.image(frame, use_container_width=True)
            with result:
                st.markdown("**AI analysis**")
                st.image(rendered, use_container_width=True)
    elif uploaded is not None:
        if st.button("Analyze video", type="primary"):
            suffix = Path(uploaded.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer()); video_path = tmp.name
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            step = max(1, total_frames // 12)
            frames_out, counts, gaps = [], [], []
            progress = st.progress(0); idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok: break
                if idx % step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    det = detector.predict(rgb, confidence)
                    ana = analyze_shelf(det, rgb.shape, gap_factor=gap_factor)
                    frames_out.append(draw_results(rgb, det, ana)); counts.append(ana["object_count"]); gaps.append(ana["gap_count"])
                idx += 1
                if idx % 10 == 0: progress.progress(min(1.0, idx / total_frames))
            cap.release(); progress.progress(1.0)
            Path(video_path).unlink(missing_ok=True)
            if frames_out:
                pick = st.slider("Analyzed frame", 0, len(frames_out)-1, 0)
                st.image(frames_out[pick], use_container_width=True)
                avg_count = int(round(float(np.mean(counts))))
                avg_gaps = int(round(float(np.mean(gaps))))
                status = "LOW STOCK" if avg_count <= low_stock_threshold else "STOCK OK"
                save_scan(DB_PATH, input_type="Video", object_count=avg_count, gap_count=avg_gaps, status=status, confidence=confidence)
                a,b,c = st.columns(3)
                with a: metric_card("Average objects", avg_count)
                with b: metric_card("Average gaps", avg_gaps)
                with c: metric_card("Stock status", status)
                if status == "LOW STOCK": st.warning("Low stock detected in the analyzed video. Review the shelf and plan replenishment.")

with tab_history:
    st.markdown('<div class="section-title">Scan history</div><div class="section-sub">Review previously analyzed shelf scans.</div>', unsafe_allow_html=True)
    rows = get_recent_scans(DB_PATH, limit=200)
    if rows is not None and not rows.empty: styled_table(rows)
    else: st.markdown('<div class="panel"><span class="small-muted">No scan records yet. Your saved activity will appear here.</span></div>', unsafe_allow_html=True)

with tab_forecast:
    st.markdown('<div class="section-title">Sales forecasting</div><div class="section-sub">Upload daily product sales and estimate demand for the coming days.</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel"><div class="sub-title" style="margin:0 0 6px;">CSV format</div><p class="small-muted" style="margin:0;">Required columns: <b>date</b>, <b>product_id</b>, <b>units_sold</b>. Use one row per product per sales date.</p></div>', unsafe_allow_html=True)
    st.write("")
    sales_file = st.file_uploader("Upload sales history CSV", type=["csv"], key="sales_csv")
    if sales_file:
        try:
            daily = prepare_sales(pd.read_csv(sales_file))
            ids = sorted(daily["product_id"].astype(str).unique().tolist())
            c_sel, c_hor = st.columns([2, 1])
            with c_sel:
                selected_id = st.selectbox("Product", ids)
            with c_hor:
                horizon = st.slider("Forecast horizon (days)", 1, 30, 7)
            forecast = forecast_product(daily, selected_id, horizon)
            total = float(forecast["predicted_units"].sum())
            average = total / len(forecast)
            peak_row = forecast.loc[forecast["predicted_units"].idxmax()]
            peak_day = pd.to_datetime(peak_row["date"]).strftime("%a %d %b")
            evaluation = evaluate_holdout(daily, selected_id)
            a, b, c = st.columns(3)
            with a: metric_card("Forecast demand", f"{total:,.0f} units", f"Total for the next {horizon} days")
            with b: metric_card("Daily average", f"{average:,.1f} units", f"Peak expected on {peak_day}")
            with c: metric_card("Holdout MAE", f'{evaluation["MAE"]:.2f}' if evaluation else "Not available", "Historical test estimate")
            st.markdown('<div class="sub-title">Demand curve</div>', unsafe_allow_html=True)
            st.altair_chart(forecast_chart(forecast), use_container_width=True)
            st.markdown('<div class="sub-title">Daily breakdown</div>', unsafe_allow_html=True)
            st.dataframe(
                forecast,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "date": st.column_config.DateColumn("Date", format="ddd, MMM D, YYYY"),
                    "predicted_units": st.column_config.ProgressColumn(
                        "Predicted units",
                        format="%.1f",
                        min_value=0.0,
                        max_value=float(forecast["predicted_units"].max()) * 1.15,
                    ),
                },
            )
        except Exception:
            st.markdown('<div class="panel"><b>Sales file needs attention</b><p class="small-muted">Please check the CSV columns and ensure the selected product has sufficient daily history.</p></div>', unsafe_allow_html=True)

with tab_reorder:
    st.markdown('<div class="section-title">Reorder planner</div><div class="section-sub">Calculate a replenishment recommendation using current stock and forecast demand.</div>', unsafe_allow_html=True)
    left,right = st.columns([1,1.15])
    with left:
        with st.container(border=True):
            st.markdown("**Inventory inputs**")
            current = st.number_input("Current stock (units)", min_value=0, value=30)
            daily = st.number_input("Forecast daily demand (units)", min_value=0.0, value=8.0, step=0.5)
            lead = st.number_input("Supplier lead time (days)", min_value=0, value=5)
            safety = st.number_input("Safety stock (units)", min_value=0.0, value=10.0)
            on_order = st.number_input("Already on order (units)", min_value=0.0, value=0.0)
    result = calculate_reorder(current, daily, lead, safety, on_order)
    with right:
        metric_card("Reorder point", f'{result["reorder_point"]:.0f} units', "Demand during lead time + safety stock")
        st.write("")
        metric_card("Suggested reorder", f'{result["reorder_quantity"]} units', "Recommended replenishment quantity")
        st.write("")
        if result["status"] == "REORDER":
            st.warning("Reorder required. Inventory position is at or below the reorder point.")
        else:
            metric_card("Inventory position", f'{result["inventory_position"]:.0f} units', "Current stock plus incoming stock")

