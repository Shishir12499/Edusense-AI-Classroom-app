from ultralytics import YOLO
import cv2
import pandas as pd
import os
from datetime import datetime

MODEL_PATH = "yolov8n.pt"
ALERT_FILE = "Database/Alerts.csv"

model = None


def get_model():
    global model

    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"{MODEL_PATH} is missing. Run: python download_models.py"
            )
        model = YOLO(MODEL_PATH)

    return model


def save_alert(alert_type, description):
    now = datetime.now()

    new_alert = pd.DataFrame([{
        "alert_type": alert_type,
        "description": description,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S")
    }])

    if os.path.exists(ALERT_FILE):
        old = pd.read_csv(ALERT_FILE)
        final = pd.concat([old, new_alert], ignore_index=True)
    else:
        final = new_alert

    final.to_csv(ALERT_FILE, index=False)


def detect_frame(frame):
    model = get_model()
    results = model(frame, verbose=False)

    phone_detected = False
    person_count = 0
    laptop_detected = False

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])

            if conf < 0.45:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label == "person":
                person_count += 1

            if label == "cell phone":
                phone_detected = True
                save_alert("Mobile Phone", "Mobile phone detected in classroom")

            if label == "laptop":
                laptop_detected = True
                save_alert("Laptop", "Laptop detected in classroom")

            color = (0, 255, 0)

            if label == "cell phone":
                color = (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    return frame, person_count, phone_detected, laptop_detected
