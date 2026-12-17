import csv
from datetime import datetime
import os
import time
import cv2
from ultralytics import YOLO

os.makedirs("alerts", exist_ok=True)
log_path = "traffic_log.csv"

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("video/traffic.mp4")

if not cap.isOpened():
  print("Error: Could not open video/traffic.mp4")
  raise SystemExit

# COCO class IDs: 0=person, 2=car, 3=motorcycle, 5=bus, 7=truck
keep_ids = {0, 2, 3, 5, 7}
vehicle_ids = {2, 3, 5, 7}

counted_ids = set()
line_y = 340
last_alert_time = 0
alert_cooldown = 5
last_log_time = 0
log_interval = 1.0  # Write a CSV row once every 1 second

# Create CSV file and write header if it does not exist yet
file_exists = os.path.exists(log_path)
csv_file = open(log_path, mode="a", newline="", encoding="utf-8")
csv_writer = csv.writer(csv_file)

if not file_exists:
  csv_writer.writerow([
      "timestamp",
      "congestion",
      "active_vehicles",
      "line_crossed",
      "cars",
      "motorcycles",
      "buses",
      "trucks",
      "persons",
  ])

try:
  while True:
    ok, frame = cap.read()
    if not ok:
      break

    frame = cv2.resize(frame, (960, 540))
    results = model.track(frame, persist=True, conf=0.25, verbose=False)

    active_vehicles = 0
    type_counts = {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
        "person": 0,
    }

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

    if active_vehicles >= 6:
      congestion = "Heavy"
      now = time.time()
      if now - last_alert_time >= alert_cooldown:
        alert_file = os.path.join("alerts", f"congestion_{int(now)}.jpg")
        cv2.imwrite(alert_file, frame)
        last_alert_time = now
        print(f"[ALERT] Saved heavy congestion snapshot: {alert_file}")
    elif active_vehicles >= 3:
      congestion = "Moderate"
    else:
      congestion = "Low"

    now = time.time()
    if now - last_log_time >= log_interval:
      csv_writer.writerow([
          datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
          congestion,
          active_vehicles,
          len(counted_ids),
          type_counts["car"],
          type_counts["motorcycle"],
          type_counts["bus"],
          type_counts["truck"],
          type_counts["person"],
      ])
      csv_file.flush()
      last_log_time = now

    hud_line_1 = (
        f"Congestion: {congestion} | Active Vehicles: {active_vehicles} | "
        f"Line Crossed: {len(counted_ids)}"
    )
    hud_line_2 = (
        f"Cars: {type_counts['car']} | Bikes: {type_counts['motorcycle']} | "
        f"Buses: {type_counts['bus']} | Trucks: {type_counts['truck']}"
    )

    cv2.putText(
        frame,
        hud_line_1,
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 220, 255),
        2,
    )
    cv2.putText(
        frame,
        hud_line_2,
        (15, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )

    cv2.imshow("Step 3 - Line Counter & Alerts", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
      break
finally:
  cap.release()
  cv2.destroyAllWindows()
  csv_file.close()

print(f"Total unique vehicles crossing line: {len(counted_ids)}")
print(f"Traffic log saved to: {os.path.abspath(log_path)}")
