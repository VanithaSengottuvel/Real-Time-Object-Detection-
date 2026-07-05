import cv2
import pandas as pd
from datetime import datetime
import os

# ensure outputs folder exists (project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_PATH, exist_ok=True)

LOG_FILE = os.path.join(OUTPUT_PATH, "detection_log.csv")

def draw_boxes(frame, results):
    for det in results.boxes:
        x1, y1, x2, y2 = map(int, det.xyxy[0])
        conf = float(det.conf[0])
        cls = int(det.cls[0])

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, f'{cls} {conf:.2f}', (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
    return frame


def save_log(results):
    logs = []

    for det in results.boxes:
        logs.append({
            "class": int(det.cls[0]),
            "confidence": float(det.conf[0]),
            "time": datetime.now()
        })

    if logs:
        df = pd.DataFrame(logs)

        try:
            old = pd.read_csv(LOG_FILE)
            df = pd.concat([old, df], ignore_index=True)
        except:
            pass

        df.to_csv(LOG_FILE, index=False)


def check_alert(results):
    for det in results.boxes:
        cls = int(det.cls[0])
        conf = float(det.conf[0])

        if cls == 0:
            print(f"[ALERT] Person detected ({conf:.2f})")