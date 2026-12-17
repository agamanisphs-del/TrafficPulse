# Intelligent Traffic Management System

A computer vision traffic monitoring pipeline built with **Ultralytics YOLOv8** and **OpenCV** in Python.

## Features
- **Step 1 (`step1_detect.py`):** Vehicle and person detection on `video/traffic.mp4`.
- **Step 2 (`step2_track.py`):** Persistent object ID tracking across frames.
- **Step 3 (`step3_alerts.py`):** Virtual line crossing counter, live congestion status (`Low`, `Moderate`, `Heavy`), snapshot alerts saved to `alerts/`, and timestamped logging to `traffic_log.csv`.

## Setup & Run
Install dependencies:
```bash
pip install ultralytics opencv-python lap
## Live Demo
Try **TrafficPulse** directly in your browser on Streamlit Community Cloud:  
👉 **[trafficpulse-app.streamlit.app](https://trafficpulse-app.streamlit.app/)**
