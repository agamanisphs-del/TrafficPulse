import base64
import csv
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolov8n.pt"
ALERTS_DIR = BASE_DIR / "alerts"
LOG_CSV_PATH = BASE_DIR / "traffic_log.csv"
BG_IMAGE_PATH = BASE_DIR / "assets" / "traffic.png"

SAMPLE_VIDEOS = {
    "video/traffic.mp4": BASE_DIR / "video" / "traffic.mp4",
    "assets/traffic_jambg.mp4": BASE_DIR / "assets" / "traffic_jambg.mp4",
}

COCO_VEHICLE_MAP = {
    2: "Cars",
    3: "Bikes",
    5: "Buses",
    7: "Trucks",
}

st.set_page_config(page_title="Traffic Telemetry", layout="wide")


@st.cache_data(show_spinner=False)
def load_bg_image_base64(image_path_str: str, mtime: float) -> str:
    _ = mtime
    return base64.b64encode(Path(image_path_str).read_bytes()).decode("utf-8")


def apply_image_background(image_path: Path, enable_bg_image: bool = True) -> None:
    if not enable_bg_image or not image_path.exists():
        st.markdown(
            """
            <style>
            .stApp {
                background: radial-gradient(circle at top, #0d1b2a 0%, #050911 70%);
            }
            [data-testid="stMetric"] {
                background: rgba(12, 24, 42, 0.85);
                border: 1px solid rgba(0, 212, 255, 0.25);
                border-radius: 12px;
                padding: 12px 16px;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        return

    encoded = load_bg_image_base64(str(image_path), image_path.stat().st_mtime)
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image:
                linear-gradient(180deg, rgba(5, 9, 17, 0.72) 0%, rgba(5, 9, 17, 0.86) 100%),
                url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        [data-testid="stHeader"] {{
            background: transparent !important;
        }}
        [data-testid="stSidebar"] > div:first-child {{
            background: rgba(8, 16, 30, 0.86);
            backdrop-filter: blur(8px);
        }}
        [data-testid="stMetric"] {{
            background: rgba(12, 24, 42, 0.85);
            border: 1px solid rgba(0, 212, 255, 0.25);
            border-radius: 12px;
            padding: 12px 16px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)


def classify_congestion(active_count: int, heavy_thresh: int, mod_thresh: int) -> str:
    if active_count >= heavy_thresh:
        return "Heavy"
    if active_count >= mod_thresh:
        return "Moderate"
    return "Low"


def append_traffic_log(row: dict) -> None:
    file_exists = LOG_CSV_PATH.exists()
    fieldnames = [
        "timestamp",
        "source",
        "congestion",
        "active_vehicles",
        "line_crossed",
        "cars",
        "bikes",
        "buses",
        "trucks",
        "frames_written",
    ]
    with LOG_CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def convert_to_web_mp4(raw_path: Path, web_path: Path) -> tuple[bool, str]:
    if shutil.which("ffmpeg") is None:
        return False, "ffmpeg not found. Add 'ffmpeg' to packages.txt and reboot the app."

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(web_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not web_path.exists() or web_path.stat().st_size == 0:
        return False, proc.stderr[-400:] if proc.stderr else "ffmpeg conversion failed."
    return True, ""


def process_video(
    model: YOLO,
    input_path: Path,
    source_label: str,
    conf_thresh: float,
    heavy_thresh: int,
    mod_thresh: int,
    line_y_540p: int,
    stride: int,
    max_frames: int,
    save_alerts: bool,
    progress_bar,
    status_text,
) -> dict:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_fps = max(1.0, src_fps / max(1, stride))

    target_w, target_h = 960, 540
    line_y = int(np.clip(line_y_540p, 10, target_h - 10))

    tmp_dir = Path(tempfile.mkdtemp(prefix="traffic_out_"))
    raw_path = tmp_dir / "raw_tracked.mp4"
    web_path = tmp_dir / "web_tracked.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_path), fourcc, out_fps, (target_w, target_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("OpenCV VideoWriter failed to open.")

    ALERTS_DIR.mkdir(parents=True, exist_ok=True)

    track_prev_y: dict[int, float] = {}
    crossed_ids: set[int] = set()
    class_totals = {"Cars": 0, "Bikes": 0, "Buses": 0, "Trucks": 0}

    frame_idx = 0
    written = 0
    last_active = 0
    last_congestion = "Low"
    last_frame_rgb = None
    last_alert_time = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % max(1, stride) == 0:
                resized = cv2.resize(frame, (target_w, target_h))
                results = model.track(
                    resized,
                    persist=True,
                    conf=conf_thresh,
                    classes=list(COCO_VEHICLE_MAP.keys()),
                    verbose=False,
                )

                annotated = resized.copy()
                cv2.line(annotated, (0, line_y), (target_w, line_y), (255, 255, 0), 2)

                active_ids = set()

                if results and results[0].boxes is not None:
                    boxes = results[0].boxes
                    xyxy = boxes.xyxy.cpu().numpy()
                    cls_ids = boxes.cls.cpu().numpy().astype(int)
                    track_ids = (
                        boxes.id.cpu().numpy().astype(int)
                        if boxes.id is not None
                        else np.arange(len(xyxy))
                    )

                    for (x1, y1, x2, y2), c_id, t_id in zip(xyxy, cls_ids, track_ids):
                        label = COCO_VEHICLE_MAP.get(c_id)
                        if not label:
                            continue

                        active_ids.add(int(t_id))
                        cy = (y1 + y2) / 2.0
                        prev_y = track_prev_y.get(int(t_id))
                        if prev_y is not None and int(t_id) not in crossed_ids:
                            if (prev_y < line_y <= cy) or (prev_y > line_y >= cy):
                                crossed_ids.add(int(t_id))
                                class_totals[label] += 1
                        track_prev_y[int(t_id)] = cy

                        cv2.rectangle(
                            annotated,
                            (int(x1), int(y1)),
                            (int(x2), int(y2)),
                            (255, 255, 0),
                            2,
                        )
                        cv2.putText(
                            annotated,
                            f"{label[:-1].lower()} #{t_id}",
                            (int(x1), max(18, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 0),
                            2,
                        )

                last_active = len(active_ids)
                last_congestion = classify_congestion(last_active, heavy_thresh, mod_thresh)

                writer.write(annotated)
                last_frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                written += 1

                now = time.time()
                if save_alerts and last_congestion == "Heavy" and (now - last_alert_time) >= 5.0:
                    cv2.imwrite(str(ALERTS_DIR / f"congestion_{int(now)}.jpg"), annotated)
                    last_alert_time = now

                if total_frames > 0:
                    progress_bar.progress(min(1.0, frame_idx / total_frames))
                status_text.text(f"Processed {written} frames | Congestion: {last_congestion}")

                if max_frames > 0 and written >= max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    if written == 0:
        raise RuntimeError("No frames were processed.")

    status_text.text("Encoding browser-playable H.264 MP4...")
    web_ok, ffmpeg_err = convert_to_web_mp4(raw_path, web_path)
    out_file = web_path if web_ok else raw_path
    video_bytes = out_file.read_bytes()

    append_traffic_log(
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": source_label,
            "congestion": last_congestion,
            "active_vehicles": last_active,
            "line_crossed": len(crossed_ids),
            "cars": class_totals["Cars"],
            "bikes": class_totals["Bikes"],
            "buses": class_totals["Buses"],
            "trucks": class_totals["Trucks"],
            "frames_written": written,
        }
    )

    return {
        "web_ok": web_ok,
        "video_bytes": video_bytes,
        "ffmpeg_err": ffmpeg_err,
        "frames_written": written,
        "congestion": last_congestion,
        "active_vehicles": last_active,
        "line_crossed": len(crossed_ids),
        "class_totals": class_totals,
        "last_frame_rgb": last_frame_rgb,
    }


# --- Sidebar Controls ---
st.sidebar.title("Telemetry Controls")
enable_bg_image = st.sidebar.checkbox("Background Image", value=True)
apply_image_background(BG_IMAGE_PATH, enable_bg_image=enable_bg_image)

conf_thresh = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.40, 0.05)
heavy_thresh = st.sidebar.slider("Heavy Congestion Vehicle Threshold", 1, 20, 6, 1)
mod_thresh = st.sidebar.slider("Moderate Congestion Vehicle Threshold", 1, 15, 3, 1)
line_y_540p = st.sidebar.slider("Counting Line Y Position (540p)", 50, 500, 340, 10)
stride = st.sidebar.selectbox("Frame Stride (Cloud CPU)", [1, 2, 3, 4, 5], index=2)
max_frames = st.sidebar.slider("Max Frames to Render (0 = full video)", 0, 1200, 150, 50)
save_alerts = st.sidebar.checkbox("Save Heavy-congestion snapshots to alerts/", value=True)

# --- Main UI ---
st.title("Traffic Congestion & Line-Crossing Telemetry")

if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "last_source" not in st.session_state:
    st.session_state["last_source"] = ""

uploaded = st.file_uploader("Upload MP4 video", type=["mp4", "mov", "avi"])
available_samples = [k for k, p in SAMPLE_VIDEOS.items() if p.exists()]
use_sample = st.checkbox(
    f"Use sample video ({available_samples[0]}) if available" if available_samples else "Use sample video",
    value=bool(available_samples) and uploaded is None,
)

if st.button("Start Processing", type="primary"):
    if not MODEL_PATH.exists():
        st.error(f"Missing model weights: {MODEL_PATH}")
        st.stop()

    if uploaded is not None:
        tmp_in = Path(tempfile.mkdtemp(prefix="traffic_in_")) / uploaded.name
        tmp_in.write_bytes(uploaded.getbuffer())
        input_path = tmp_in
        source_label = uploaded.name
    elif use_sample and available_samples:
        input_path = SAMPLE_VIDEOS[available_samples[0]]
        source_label = available_samples[0]
    else:
        st.warning("Upload an MP4 or check the sample video option first.")
        st.stop()

    progress_bar = st.progress(0.0)
    status_text = st.empty()

    try:
        with st.spinner("Loading YOLOv8 & tracking vehicles..."):
            model = load_model(str(MODEL_PATH))
            res = process_video(
                model=model,
                input_path=input_path,
                source_label=source_label,
                conf_thresh=conf_thresh,
                heavy_thresh=heavy_thresh,
                mod_thresh=mod_thresh,
                line_y_540p=line_y_540p,
                stride=stride,
                max_frames=max_frames,
                save_alerts=save_alerts,
                progress_bar=progress_bar,
                status_text=status_text,
            )
        st.session_state["last_result"] = res
        st.session_state["last_source"] = source_label
        progress_bar.progress(1.0)
    except Exception as exc:
        st.error(f"Processing failed: {exc}")

result = st.session_state["last_result"]
if result is not None:
    st.success(
        f"Done! Processed {result['frames_written']} frames | "
        f"Total unique vehicles crossing line: {result['line_crossed']}"
    )

    if result["web_ok"]:
        st.video(result["video_bytes"], format="video/mp4")
    else:
        st.warning(f"Browser H.264 playback unavailable: {result['ffmpeg_err']}")
        if result["last_frame_rgb"] is not None:
            st.image(
                result["last_frame_rgb"],
                caption="Last processed snapshot",
                use_container_width=True,
            )

    st.download_button(
        "Download processed MP4",
        data=result["video_bytes"],
        file_name=f"tracked_{Path(st.session_state['last_source'] or 'video').stem}.mp4",
        mime="video/mp4",
    )

    cols = st.columns(7)
    cols[0].metric("Congestion", result["congestion"])
    cols[1].metric("Active Vehicles", result["active_vehicles"])
    cols[2].metric("Line Crossed", result["line_crossed"])
    cols[3].metric("Cars", result["class_totals"]["Cars"])
    cols[4].metric("Bikes", result["class_totals"]["Bikes"])
    cols[5].metric("Buses", result["class_totals"]["Buses"])
    cols[6].metric("Trucks", result["class_totals"]["Trucks"])
