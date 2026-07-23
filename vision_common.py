"""Shared utilities for the Smart-City vision backends.

Both ``backend.py`` and ``backend2.py`` run the same pipeline shape: a Flask
app with CORS, a YOLO model, an OpenCV video stream, and a background thread
that reads frames and runs object detection. These helpers capture that shared
setup so each backend only has to express what is unique to it.
"""

import base64
import threading

import cv2
from flask import Flask
from flask_cors import CORS
from ultralytics import YOLO


def create_app():
    """Create a Flask app with CORS enabled."""
    app = Flask(__name__)
    CORS(app)
    return app


def load_model(weights):
    """Load a YOLO model from a weights file."""
    return YOLO(weights)


def open_stream(url):
    """Open an OpenCV video capture for the given source URL."""
    return cv2.VideoCapture(url)


def clamp_box(x1, y1, x2, y2, width, height):
    """Clamp a bounding box to the bounds of a ``width`` x ``height`` frame."""
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    return x1, y1, x2, y2


def iter_detections(results, model, conf_threshold):
    """Yield ``(label, confidence, box)`` for detections above the threshold.

    ``confidence`` is the raw float score and ``box`` is an integer
    ``(x1, y1, x2, y2)`` tuple in the original frame's coordinates.
    """
    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue

        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        yield label, conf, (x1, y1, x2, y2)


def encode_frame(frame):
    """Encode a BGR frame as a base64 JPEG string."""
    _, buffer = cv2.imencode(".jpg", frame)
    return base64.b64encode(buffer).decode("utf-8")


def run_server(app, loop, host="0.0.0.0", port=5000):
    """Start the vision ``loop`` in a daemon thread and run the Flask app."""
    threading.Thread(target=loop, daemon=True).start()
    app.run(host=host, port=port)
