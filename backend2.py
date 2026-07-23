import cv2
import time
from flask import jsonify
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

from vision_common import (
    create_app,
    encode_frame,
    iter_detections,
    load_model,
    open_stream,
    run_server,
)

app = create_app()

# Models
yolo = load_model("yolov8n.pt")

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
vlm = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

device = "cuda" if torch.cuda.is_available() else "cpu"
vlm.to(device)

cap = open_stream("http://172.16.3.198:8080/video")

latest_result = {
    "timestamp": None,
    "objects": [],
    "image": None
}

CONF_THRESHOLD = 0.4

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

        for label, conf, (x1, y1, x2, y2) in iter_detections(results, yolo, CONF_THRESHOLD):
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
def latest():
    return jsonify(latest_result)

# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    run_server(app, vision_loop)