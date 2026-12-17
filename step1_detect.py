import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("video/traffic.mp4")

# Classes we care about: person, car, motorcycle, bus, truck
keep_ids = {0, 2, 3, 5, 7}

while cap.isOpened():
  ok, frame = cap.read()
  if not ok:
    break

  # Resize so it runs smoothly
  frame = cv2.resize(frame, (960, 540))

  results = model(frame, conf=0.4, verbose=False)

  for r in results:
    for box in r.boxes:
      cls_id = int(box.cls[0])
      if cls_id not in keep_ids:
        continue

      x1, y1, x2, y2 = map(int, box.xyxy[0])
      label = model.names[cls_id]

      cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 120), 2)
      cv2.putText(
          frame,
          label,
          (x1, max(y1 - 8, 20)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.6,
          (0, 255, 120),
          2,
      )

  cv2.imshow("Step 1 - Traffic Detection", frame)

  if cv2.waitKey(1) & 0xFF == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()

