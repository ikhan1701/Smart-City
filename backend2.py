import os
import cv2
import hmac
import threading
import time
import base64
from functools import wraps
from flask import Flask, jsonify, request
from flask_cors import CORS
from ultralytics import YOLO
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

app = Flask(__name__)

# Restrict CORS to explicitly allowed origins (comma-separated), instead of
# allowing every origin on the internet. Defaults to the local dev dashboard.
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if o.strip()
]
CORS(app, origins=ALLOWED_ORIGINS)

# API key used to authenticate requests. Must be provided via the environment;
# when unset, protected endpoints fail closed so the feed is never exposed
# unauthenticated by accident.
API_KEY = os.environ.get("API_KEY")


def require_api_key(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not API_KEY:
            return jsonify({"error": "server missing API_KEY configuration"}), 503
        provided = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(provided, API_KEY):
            return jsonify({"error": "unauthorized"}), 401
        return view(*args, **kwargs)

    return wrapper


# Models
yolo = YOLO("yolov8n.pt")

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
vlm = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

device = "cuda" if torch.cuda.is_available() else "cpu"
vlm.to(device)

# Camera source is environment-configurable so internal network addresses are
# not hardcoded into source control.
CAMERA_URL = os.environ.get("CAMERA_URL", "0")
cap = cv2.VideoCapture(int(CAMERA_URL) if CAMERA_URL.isdigit() else CAMERA_URL)

latest_result = {
    "timestamp": None,
    "objects": [],
    "image": None
}

CONF_THRESHOLD = 0.4

# -------------------------
# Encode image
# -------------------------
def encode_frame(frame):
    _, buffer = cv2.imencode('.jpg', frame)
    return base64.b64encode(buffer).decode('utf-8')

# -------------------------
# VLM caption (REAL)
# -------------------------
def generate_caption(crop):
    try:
        image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        inputs = processor(image, return_tensors="pt").to(device)

        with torch.no_grad():
            out = vlm.generate(**inputs, max_new_tokens=20)

        caption = processor.decode(out[0], skip_special_tokens=True)
        return caption
    except:
        return "No description available"

# -------------------------
# Vision loop
# -------------------------
def vision_loop():
    global latest_result

    last_vlm_time = 0
    VLM_INTERVAL = 3  # seconds

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results = yolo(frame, verbose=False)[0]

        objects = []

        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < CONF_THRESHOLD:
                continue

            cls_id = int(box.cls[0])
            label = yolo.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            crop = frame[y1:y2, x1:x2]

            # 🔥 Only run VLM occasionally
            description = ""
            if time.time() - last_vlm_time > VLM_INTERVAL and crop.size > 0:
                description = generate_caption(crop)
                last_vlm_time = time.time()

            # Draw
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{label} ({conf:.2f})",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

            objects.append({
                "label": label,
                "confidence": round(conf, 2),
                "box": [x1, y1, x2, y2],
                "description": description
            })

        latest_result = {
            "timestamp": time.time(),
            "objects": objects,
            "image": encode_frame(frame)
        }

        time.sleep(0.1)

# -------------------------
# API
# -------------------------
@app.route("/latest")
@require_api_key
def latest():
    return jsonify(latest_result)

# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    threading.Thread(target=vision_loop, daemon=True).start()
    # Bind to loopback by default; set HOST=0.0.0.0 explicitly to expose it.
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port)