import cv2
from ultralytics import YOLO

model = YOLO("runs/classify/quantumx_model/weights/best.pt")

THRESHOLD = 0.75

def detect_waste():

    cap = cv2.VideoCapture(0)

    ret, frame = cap.read()

    cap.release()

    results = model(frame)

    probs = results[0].probs

    class_id = probs.top1
    confidence = probs.top1conf.item()

    class_name = results[0].names[class_id]

    if confidence < THRESHOLD:
        class_name = "Reject"

    return class_name, confidence