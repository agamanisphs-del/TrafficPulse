import os
import time
import tempfile
import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="TrafficPulse", layout="wide")
st.title("TrafficPulse — Live Traffic Monitoring")
st.caption("YOLOv8 + OpenCV vehicle detection, tracking, line counting, and congestion alerts")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

conf_thresh = st.sidebar.slider("Confidence Threshold", 0.1, 0.9, 0.25, 0.05)
heavy_thresh = st.sidebar.slider("Heavy Congestion Vehicle Threshold", 2, 20, 6, 1)
moderate_thresh = st.sidebar.slider("Moderate Congestion Vehicle Threshold", 1, 15, 3, 1)
line_y = st.sidebar.slider("Counting Line Y Position (540p)", 50, 500, 340, 10)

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

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.resize(frame, (960, 540))
            results = model.track(frame, persist=True, conf=conf_thresh, verbose=False)

            active_vehicles = 0
            type_counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "person": 0}

            cv2.line(frame, (0, line_y), (960, line_y), (255, 255, 0), 2)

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

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 120), 2)
                    cv2.putText(
                        frame,
                        f"{label} #{obj_id}",
                        (x1, max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 220, 120),
                        2,
                    )

            if active_vehicles >= heavy_thresh:
                congestion = "Heavy"
            elif active_vehicles >= moderate_thresh:
                congestion = "Moderate"
            else:
                congestion = "Low"

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_slot.image(rgb_frame, channels="RGB", use_container_width=True)

            stats_slot.markdown(
                f"**Congestion:** `{congestion}` | "
                f"**Active Vehicles:** `{active_vehicles}` | "
                f"**Line Crossed:** `{len(counted_ids)}` | "
                f"**Cars:** `{type_counts['car']}` | "
                f"**Bikes:** `{type_counts['motorcycle']}` | "
                f"**Buses:** `{type_counts['bus']}` | "
                f"**Trucks:** `{type_counts['truck']}`"
            )

        cap.release()
        st.success(f"Done! Total unique vehicles crossing line: {len(counted_ids)}")
