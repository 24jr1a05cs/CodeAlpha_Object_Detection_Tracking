from ultralytics import YOLO
import cv2
import time
from datetime import datetime
import random

# Load YOLOv8 Model
model = YOLO("yolov8n.pt")

# Open Webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("✅ Webcam opened successfully.")
print("Press 'S' to save screenshot.")
print("Press 'Q' to quit.")

prev_time = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time else 0
    prev_time = current_time

    # Object Detection + Tracking
    results = model.track(
        frame,
        persist=True,
        verbose=False
    )

    object_count = 0
    person_count = 0
    class_counts = {}

    if results[0].boxes is not None:

        boxes = results[0].boxes
        object_count = len(boxes)

        for box in boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls]

            class_counts[label] = class_counts.get(label, 0) + 1

            if label == "person":
                person_count += 1

            if box.id is not None:
                track_id = int(box.id[0])
            else:
                track_id = 0

            color = (
                random.randint(50, 255),
                random.randint(50, 255),
                random.randint(50, 255)
            )

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            cv2.putText(
                frame,
                f"ID:{track_id} {label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    # Information Panel
    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Objects : {object_count}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Persons : {person_count}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Show class counts
    y = 150

    for name, count in class_counts.items():
        cv2.putText(
            frame,
            f"{name}: {count}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
        y += 25

    # Display frame
    cv2.imshow("YOLOv8 Object Detection & Tracking", frame)

    # Keyboard controls
    key = cv2.waitKey(1) & 0xFF

    # Save Screenshot
    if key == ord("s"):
        filename = f"screenshot_{int(time.time())}.jpg"
        cv2.imwrite(filename, frame)
        print(f"✅ Screenshot saved as {filename}")

    # Quit
    if key == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()