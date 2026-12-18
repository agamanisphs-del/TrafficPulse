import base64
import os
import tempfile
import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="TrafficPulse", layout="wide")


def _get_bg_data_uri() -> str | None:
    """Use a static image if present, otherwise grab a frame from assets/traffic_jambg_mp4.mp4."""
    for candidate in ("assets/traffic_bg.jpg", "assets/traffic_bg.png", "assets/traffic_bg.gif"):
        if os.path.exists(candidate):
            ext = os.path.splitext(candidate)[1].lower().lstrip(".")
            mime = "image/gif" if ext == "gif" else f"image/{'jpeg' if ext == 'jpg' else ext}"
            with open(candidate, "rb") as f:
                return f"data:{mime};base64,{base64.b64encode(f.read()).decode('ascii')}"

    mp4_path = "assets/traffic_jambg_mp4.mp4"
    if os.path.exists(mp4_path):
        cap = cv2.VideoCapture(mp4_path)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            frame = cv2.resize(frame, (1280, 720))
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok_enc:
                b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                return f"data:image/jpeg;base64,{b64}"
    return None


bg_uri = _get_bg_data_uri()
photo_layer = (
    f'linear-gradient(180deg, rgba(5, 9, 18, 0.80), rgba(7, 13, 26, 0.93)), url("{bg_uri}"),'
    if bg_uri
    else "linear-gradient(180deg, rgba(5, 9, 18, 0.92), rgba(7, 13, 26, 0.97)),"
)

st.markdown(
    f"""
    <style>
    @keyframes laneScroll {{
        0% {{ background-position: center, 0 0, 0 0; }}
        100% {{ background-position: center, 0 240px, 240px 0; }}
    }}

    .stApp {{
        background-image:
            {photo_layer}
            repeating-linear-gradient(0deg, rgba(0, 245, 212, 0.08) 0 2px, transparent 2px 48px),
            repeating-linear-gradient(90deg, rgba(255, 190, 11, 0.06) 0 2px, transparent 2px 120px);
        background-size: cover, 100% 240px, 240px 100%;
        background-repeat: no-repeat, repeat, repeat;
        background-attachment: fixed;
        animation: laneScroll 16s linear infinite;
    }}

    [data-testid="stSidebar"] {{
        background: rgba(9, 15, 28, 0.90) !important;
        border-right: 1px solid rgba(0, 245, 212, 0.30);
        box-shadow: 4px 0 24px rgba(0, 245, 212, 0.08);
    }}

    .tp-title {{
        font-size: 2.35rem;
        font-weight: 800;
        color: #f2fbff;
        text-shadow: 0 0 18px rgba(0, 245, 212, 0.45);
        margin-bottom: 0.15rem;
        letter-spacing: 0.4px;
    }}
    .tp-sub {{
        color: #9bb4d0;
        font-size: 0.98rem;
        margin-bottom: 1.25rem;
    }}

    [data-testid="stFileUploaderDropzone"] {{
        background: rgba(12, 21, 39, 0.82) !important;
        border: 1px dashed rgba(0, 245, 212, 0.55) !important;
        border-radius: 14px !important;
    }}

    .stButton > button {{
        background: linear-gradient(90deg, #00f5d4 0%, #00bbf9 100%) !important;
        color: #040914 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.55rem 1.3rem !important;
        box-shadow: 0 0 16px rgba(0, 245, 212, 0.42);
    }}

    .hud-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
        gap: 10px;
        margin-top: 10px;
    }}
    .hud-card {{
        background: rgba(10, 17, 33, 0.88);
        border: 1px solid rgba(0, 245, 212, 0.25);
        border-radius: 12px;
        padding: 10px 12px;
    }}
    .hud-label {{
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #8ea9c7;
    }}
    .hud-value {{
        font-size: 1.35rem;
        font-weight: 700;
        color: #e9f7ff;
        margin-top: 2px;
    }}
    .hud-low {{ border-color: rgba(0, 245, 212, 0.65); color: #00f5d4; }}
    .hud-mod {{ border-color: rgba(255, 190, 11, 0.7); color: #ffbe0b; }}
    .hud-heavy {{ border-color: rgba(255, 42, 133, 0.75); color: #ff4d94; }}
    </style>
    <div class="tp-title">TrafficPulse — Live Traffic Monitoring</div>
    <div class="tp-sub">YOLOv8 + OpenCV vehicle detection, tracking, line counting, and congestion alerts</div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


model = load_model()

st.sidebar.markdown("### Telemetry Controls")
conf_thresh = st.sidebar.slider("Confidence Threshold", 0.1, 0.9, 0.25, 0.05)
heavy_thresh = st.sidebar.slider("Heavy Congestion Vehicle Threshold", 2, 20, 6, 1)
moderate_thresh = st.sidebar.slider("Moderate Congestion Vehicle Threshold", 1, 15, 3, 1)
line_y = st.sidebar.slider("Counting Line Y Position (540p)", 50, 500, 340, 10)
frame_skip = st.sidebar.selectbox("Frame Stride (Cloud CPU)", [1, 2, 3], index=1)

uploaded_video = st.file_uploader("Upload a traffic video (.mp4)", type=["mp4", "avi", "mov"])
use_sample = st.checkbox("Use sample video (`video/traffic.mp4`) if available", value=True)

video_path = None
if uploaded_video is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_video.read())
    video_path = tfile.name
elif use_sample and os.path.exists("video/traffic.mp4"):
    video_path = "video/traffic.mp4"

start_btn = st.button("Start Processing")

frame_slot = st.empty()
stats_slot = st.empty()

if start_btn:
    if not video_path:
        st.error("Please upload a video or place a sample at `video/traffic.mp4`.")
    else:
        cap = cv2.VideoCapture(video_path)
        counted_ids = set()
        keep_ids = {0, 2, 3, 5, 7}
        vehicle_ids = {2, 3, 5, 7}
        frame_idx = 0

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            if frame_skip > 1 and (frame_idx % frame_skip != 0):
                continue

            frame = cv2.resize(frame, (960, 540))
            results = model.track(frame, persist=True, conf=conf_thresh, verbose=False)

            active_vehicles = 0
            type_counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "person": 0}

            cv2.line(frame, (0, line_y), (960, line_y), (255, 245, 0), 2)

            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id not in keep_ids:
                        continue

                    label = model.names[cls_id]
                    type_counts[label] += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    obj_id = int(box.id[0]) if box.id is not None else -1

                    if cls_id in vehicle_ids:
                        active_vehicles += 1
                        center_y = (y1 + y2) // 2
                        if obj_id != -1 and center_y >= line_y and obj_id not in counted_ids:
                            counted_ids.add(obj_id)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (212, 245, 0), 2)
                    cv2.putText(
                        frame,
                        f"{label} #{obj_id}",
                        (x1, max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (212, 245, 0),
                        2,
                    )

            if active_vehicles >= heavy_thresh:
                congestion = "Heavy"
                badge_class = "hud-heavy"
            elif active_vehicles >= moderate_thresh:
                congestion = "Moderate"
                badge_class = "hud-mod"
            else:
                congestion = "Low"
                badge_class = "hud-low"

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_slot.image(rgb_frame, channels="RGB", width="stretch")

            stats_slot.markdown(
                f"""
                <div class="hud-grid">
                    <div class="hud-card {badge_class}"><div class="hud-label">Congestion</div><div class="hud-value">{congestion}</div></div>
                    <div class="hud-card"><div class="hud-label">Active Vehicles</div><div class="hud-value">{active_vehicles}</div></div>
                    <div class="hud-card"><div class="hud-label">Line Crossed</div><div class="hud-value">{len(counted_ids)}</div></div>
                    <div class="hud-card"><div class="hud-label">Cars</div><div class="hud-value">{type_counts['car']}</div></div>
                    <div class="hud-card"><div class="hud-label">Bikes</div><div class="hud-value">{type_counts['motorcycle']}</div></div>
                    <div class="hud-card"><div class="hud-label">Buses</div><div class="hud-value">{type_counts['bus']}</div></div>
                    <div class="hud-card"><div class="hud-label">Trucks</div><div class="hud-value">{type_counts['truck']}</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        cap.release()
        st.success(f"Done! Total unique vehicles crossing line: {len(counted_ids)}")
