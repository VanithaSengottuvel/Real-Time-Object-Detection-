import cv2
from ultralytics import YOLO
from utils import draw_boxes, save_log, check_alert
import pandas as pd
import matplotlib.pyplot as plt
import winsound
import os

# paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_PATH, exist_ok=True)

model = YOLO("yolov5s.pt")

# camera
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

# video writer (FIXED)
video_path = os.path.join(OUTPUT_PATH, "detection_output.avi")
fourcc = cv2.VideoWriter_fourcc(*'XVID')  # if not work use MJPG
out = cv2.VideoWriter(video_path, fourcc, 20.0, (frame_width, frame_height))

object_count = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]

    frame = draw_boxes(frame, results)
    save_log(results)
    check_alert(results)

    for det in results.boxes:
        cls = int(det.cls[0])

        # alert
        if cls == 0:
            winsound.Beep(1000, 200)

        object_count[cls] = object_count.get(cls, 0) + 1

    # FIX: ensure correct size
    frame = cv2.resize(frame, (frame_width, frame_height))
    out.write(frame)

    cv2.imshow("Fog Node Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

# graph
if object_count:
    df = pd.DataFrame(list(object_count.items()), columns=['class','count'])
    df.plot(kind='bar', x='class', y='count', legend=False)
    plt.savefig(os.path.join(OUTPUT_PATH, "object_count_graph.png"))
    plt.show()