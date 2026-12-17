import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("video/traffic.mp4")

keep_ids = {0, 2, 3, 5, 7}  # person, car, motorcycle, bus, truck

while cap.isOpened():
  ok, frame = cap.read()
  if not ok:
    break

  frame = cv2.resize(frame, (960, 540))
  results = model.track(frame, persist=True, conf=0.4, verbose=False)

  vehicle_count = 0
  type_counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "person": 0}

  for r in results:
    if r.boxes is None:
      continue
    for box in r.boxes:
      cls_id = int(box.cls[0])
      if cls_id not in keep_ids:
        continue

      label = model.names[cls_id]
      type_counts[label] += 1
      if label != "person":
        vehicle_count += 1

      x1, y1, x2, y2 = map(int, box.xyxy[0])
      obj_id = int(box.id[0]) if box.id is not None else -1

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

  if vehicle_count >= 18:
    congestion = "Heavy"
  elif vehicle_count >= 8:
    congestion = "Moderate"
  else:
    congestion = "Low"

  summary = (
      f"Congestion: {congestion} | Vehicles: {vehicle_count} | "
      f"Cars: {type_counts['car']} | Bikes: {type_counts['motorcycle']} | "
      f"Buses: {type_counts['bus']}"
  )
  cv2.putText(
      frame, summary, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2
  )

  cv2.imshow("Step 2 - Tracking & Congestion", frame)
  if cv2.waitKey(1) & 0xFF == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()
