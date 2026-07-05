from flask import Flask, render_template, Response, jsonify
from ultralytics import YOLO
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import winsound
import os
from datetime import datetime

app = Flask(__name__)

# paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_PATH, exist_ok=True)

LOG_FILE = os.path.join(OUTPUT_PATH, "detection_log.csv")

model = YOLO("yolov5s.pt")

# camera
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

# video writer (FIXED)
video_path = os.path.join(OUTPUT_PATH, "dashboard_detection.avi")
fourcc = cv2.VideoWriter_fourcc(*'XVID')  # try MJPG if issue
out = cv2.VideoWriter(video_path, fourcc, 20.0, (frame_width, frame_height))

object_count = {}

latest_alert = "No Alerts"

def generate_frames():
    global latest_alert

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model(frame)[0]

        logs = []

        for det in results.boxes:
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            conf = float(det.conf[0])
            cls = int(det.cls[0])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f'{cls} {conf:.2f}', (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

            if cls == 0:
                winsound.Beep(1000, 150)
                latest_alert = f"🚨 Intruder Detected ({conf:.2f})"

            object_count[cls] = object_count.get(cls, 0) + 1

            logs.append({
                "class": cls,
                "confidence": conf,
                "time": datetime.now()
            })

        # save CSV
        if logs:
            df = pd.DataFrame(logs)
            try:
                old = pd.read_csv(LOG_FILE)
                df = pd.concat([old, df], ignore_index=True)
            except:
                pass
            df.to_csv(LOG_FILE, index=False)

        # FIX: resize before write
        frame = cv2.resize(frame, (frame_width, frame_height))
        out.write(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/alert')
def alert():
    return jsonify({"alert": latest_alert})

@app.route('/graph')
def graph():
    if object_count:
        df = pd.DataFrame(list(object_count.items()), columns=['class','count'])
        df.plot(kind='bar', x='class', y='count', legend=False)
        plt.savefig(os.path.join(OUTPUT_PATH, "dashboard_object_count.png"))
        plt.close()
    return "Graph generated!"

if __name__ == "__main__":
    app.run(debug=True)