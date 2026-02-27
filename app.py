"""
QuantumX Smart Waste Segregator — Flask Backend
================================================
YOLO classification model trained on:
  plastic waste | paper waste | metal waste | organic waste | E-waste

Confidence threshold: 0.75 → below this = reject bin

HOW TO RUN:
  python app.py
  then open http://127.0.0.1:5000
"""

from flask import Flask, jsonify, render_template, Response
from ultralytics import YOLO
import cv2
import time
import threading
from collections import Counter
import os
import sys

app = Flask(__name__)

# ─────────────────────────────────────────────
# CONFIG — edit these paths if needed
# ─────────────────────────────────────────────
CONF_THRESHOLD = 0.75
NUM_FRAMES     = 5          # frames to vote over per detection
FRAME_DELAY    = 0.25       # seconds between frames

# Model path: tries multiple locations automatically
MODEL_PATHS = [
    "runs/classify/quantumx_model/weights/best.pt",
    "runs/classify/train/weights/best.pt",
    "best.pt",
    "model/best.pt",
    "weights/best.pt",
]

# Waste classes expected from the model
# These must match exactly what your model was trained on
VALID_CLASSES = {
    "plastic waste",
    "paper waste",
    "metal waste",
    "organic waste",
    "E-waste",
}

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
model = None
model_path_used = None

for path in MODEL_PATHS:
    if os.path.exists(path):
        try:
            print(f"[MODEL] Loading from: {path}")
            model = YOLO(path)
            model_path_used = path
            print(f"[MODEL] ✓ Loaded successfully")
            print(f"[MODEL] Classes: {list(model.names.values())}")
            break
        except Exception as e:
            print(f"[MODEL] ✗ Failed to load {path}: {e}")

if model is None:
    print("[MODEL] ✗ No model found! Tried:")
    for p in MODEL_PATHS:
        print(f"         {p}")
    print("[MODEL] Running in DEMO MODE — detections will be simulated")

# ─────────────────────────────────────────────
# CAMERA INIT — tries multiple backends
# ─────────────────────────────────────────────
camera = None

def init_camera():
    global camera
    backends = [
        (0, cv2.CAP_MSMF,  "MSMF backend"),
        (0, cv2.CAP_DSHOW, "DirectShow backend"),
        (0, cv2.CAP_ANY,   "Any backend index 0"),
        (1, cv2.CAP_ANY,   "Any backend index 1"),
    ]
    for idx, backend, name in backends:
        try:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                # warm-up read
                ret, _ = cap.read()
                if ret:
                    print(f"[CAM] ✓ Camera opened via {name}")
                    camera = cap
                    return
                cap.release()
        except Exception as e:
            print(f"[CAM] ✗ {name} failed: {e}")

    print("[CAM] ✗ No camera found — stream will show placeholder")

init_camera()

lock = threading.Lock()

# ─────────────────────────────────────────────
# GLOBAL STATE
# ─────────────────────────────────────────────
last_detected    = "Waiting..."
confidence_value = 0.0
system_busy      = False
detection_count  = 0

stats = {
    "plastic waste": 0,
    "paper waste":   0,
    "metal waste":   0,
    "organic waste": 0,
    "E-waste":       0,
    "reject":        0,
}

# ─────────────────────────────────────────────
# NORMALIZE MODEL OUTPUT → KNOWN CLASS
# ─────────────────────────────────────────────
def normalize_class(raw_label: str) -> str:
    """
    Maps raw model output to one of the known QuantumX classes.
    Handles case variation and partial matches gracefully.
    """
    label = raw_label.strip().lower()

    # Direct match (case-insensitive)
    for valid in VALID_CLASSES:
        if label == valid.lower():
            return valid

    # Partial / keyword match
    kw_map = {
        'plastic': 'plastic waste',
        'paper':   'paper waste',
        'metal':   'metal waste',
        'organic': 'organic waste',
        'e-waste': 'E-waste',
        'ewaste':  'E-waste',
        'electronic': 'E-waste',
    }
    for kw, mapped in kw_map.items():
        if kw in label:
            return mapped

    # Unknown → reject
    return 'reject'

# ─────────────────────────────────────────────
# DEMO MODE — simulates detections when no model
# ─────────────────────────────────────────────
import random

DEMO_CLASSES = list(VALID_CLASSES) + ['reject']

def demo_detect():
    """Returns a random class + confidence for demo/presentation mode."""
    cls  = random.choice(DEMO_CLASSES)
    conf = random.uniform(0.55, 0.99) if cls != 'reject' else random.uniform(0.40, 0.74)
    return cls, conf

# ─────────────────────────────────────────────
# VIDEO STREAM GENERATOR
# ─────────────────────────────────────────────
def generate_frames():
    """Yields MJPEG frames from webcam, or a placeholder if no camera."""
    while True:
        if camera is None or not camera.isOpened():
            # Generate a black frame with text
            import numpy as np
            frame = np.zeros((480, 640, 3), dtype='uint8')
            cv2.putText(frame, "NO CAMERA", (200, 230),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 225), 2)
            cv2.putText(frame, "Connect camera and restart", (140, 280),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
            ret, buf = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            time.sleep(0.1)
            continue

        with lock:
            success, frame = camera.read()

        if not success:
            time.sleep(0.05)
            continue

        ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ret:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

# ─────────────────────────────────────────────
# MULTI-FRAME VOTING DETECTION
# ─────────────────────────────────────────────
def detect_multi_frame():
    global last_detected, confidence_value, system_busy, detection_count

    system_busy  = True
    predictions  = []
    confidences  = []

    for i in range(NUM_FRAMES):
        try:
            # ── Model inference ──
            if model is not None and camera is not None and camera.isOpened():
                with lock:
                    success, frame = camera.read()

                if not success:
                    continue

                results = model(frame, verbose=False)

                # YOLO classification output
                top1_idx  = results[0].probs.top1
                raw_label = results[0].names[top1_idx]
                conf      = float(results[0].probs.top1conf)

                label = normalize_class(raw_label)

            else:
                # Demo / no model
                label, conf = demo_detect()

            predictions.append(label)
            confidences.append(conf)
            print(f"[DETECT] Frame {i+1}/{NUM_FRAMES}: {label} ({conf:.2%})")

        except Exception as e:
            print(f"[DETECT] Frame {i+1} error: {e}")

        time.sleep(FRAME_DELAY)

    # ── Voting ──
    if not predictions:
        print("[DETECT] No predictions — defaulting to reject")
        last_detected    = "reject"
        confidence_value = 0.0
        stats["reject"] += 1
        system_busy      = False
        return

    majority  = Counter(predictions).most_common(1)[0][0]
    avg_conf  = sum(confidences) / len(confidences)

    # Below threshold → reject
    if avg_conf < CONF_THRESHOLD:
        majority = "reject"

    last_detected    = majority
    confidence_value = avg_conf
    stats[majority] += 1
    detection_count += 1

    print(f"[DETECT] ✓ Result: {majority} ({avg_conf:.2%}) | Total: {detection_count}")
    system_busy = False

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/detect', methods=['POST'])
def detect():
    global system_busy
    if not system_busy:
        t = threading.Thread(target=detect_multi_frame, daemon=True)
        t.start()
        return jsonify({"status": "detecting", "mode": "model" if model else "demo"})
    return jsonify({"status": "busy"})


@app.route('/status')
def status():
    return jsonify({
        "class":      last_detected,
        "confidence": round(confidence_value * 100, 2),
        "stats":      stats,
        "busy":       system_busy,
        "total":      detection_count,
        "model":      model_path_used or "DEMO",
    })


@app.route('/reset', methods=['POST'])
def reset():
    """Resets stats counters."""
    global last_detected, confidence_value, detection_count
    last_detected    = "Waiting..."
    confidence_value = 0.0
    detection_count  = 0
    for k in stats:
        stats[k] = 0
    return jsonify({"status": "reset"})


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*50)
    print("  QuantumX Smart Waste Segregator")
    print("="*50)
    print(f"  Model  : {model_path_used or 'DEMO MODE (no model found)'}")
    print(f"  Camera : {'Connected' if camera else 'Not found (placeholder)'}")
    print(f"  Thresh : {CONF_THRESHOLD}")
    print(f"  Frames : {NUM_FRAMES} per detection")
    print("="*50 + "\n")
    app.run(debug=False, threaded=True, host='0.0.0.0', port=5000)