"""Body measurement API: POST /upload_images with a front photo, an optional
left-side photo and the person's height. See measure.py for the method.

GET / serves web/, a page that does the same measuring in the browser."""

from __future__ import annotations

import io
import os
import threading
import urllib.request
from pathlib import Path

import mediapipe as mp
import numpy as np
from flask import Flask, jsonify, request
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageOps

from measure import PoseError, View, measure

ROOT = Path(__file__).parent
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
)
MODEL_PATH = Path(os.environ.get("POSE_MODEL_PATH", ROOT / "models" / "pose_landmarker_heavy.task"))
DEFAULT_HEIGHT_CM = 152.0
MIN_HEIGHT_CM, MAX_HEIGHT_CM = 50.0, 250.0

app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="")

if not MODEL_PATH.exists():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading pose model to {MODEL_PATH}")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# IMAGE mode keeps no state between photos; the lock serialises access because
# a landmarker instance isn't safe to call from several threads at once.
_detector = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        output_segmentation_masks=True,
    )
)
_detector_lock = threading.Lock()


def detect(file_storage) -> View | None:
    """Pose landmarks and person mask for an uploaded photo (EXIF-upright)."""
    image = Image.open(io.BytesIO(file_storage.read()))
    ImageOps.exif_transpose(image, in_place=True)
    image = image.convert("RGB")
    pixels = np.asarray(image)
    with _detector_lock:
        result = _detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
    if not result.pose_landmarks or not result.segmentation_masks:
        return None
    landmarks = np.array([[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks[0]], dtype=np.float64)
    mask = result.segmentation_masks[0].numpy_view().squeeze() > 0.5
    return View(landmarks=landmarks, mask=mask)


def pose_error(message: str, pose: str = "front"):
    return jsonify({"error": message, "pose": pose, "code": "INVALID_POSE"}), 400


@app.get("/")
def measure_page():
    return app.send_static_file("index.html")


@app.route("/upload_images", methods=["POST"])
def upload_images():
    if "front" not in request.files:
        return jsonify({"error": "Missing front image for reference."}), 400

    try:
        height_cm = float(request.form.get("height_cm") or DEFAULT_HEIGHT_CM)
    except ValueError:
        height_cm = DEFAULT_HEIGHT_CM
    if not MIN_HEIGHT_CM <= height_cm <= MAX_HEIGHT_CM:
        return jsonify({"error": f"Height must be between {MIN_HEIGHT_CM:g} and {MAX_HEIGHT_CM:g} cm."}), 400

    try:
        front = detect(request.files["front"])
        side = detect(request.files["left_side"]) if "left_side" in request.files else None
    except (OSError, ValueError):
        return pose_error("You arent providing images correctly. Please try again.")
    if front is None:
        return pose_error("No person detected. Please make sure you're clearly visible in the frame.")

    try:
        measurements = measure(front, side, height_cm)
    except PoseError as error:
        return pose_error(str(error))

    return jsonify(
        {
            "measurements": measurements,
            "debug_info": {"user_height_cm": height_cm, "side_used": side is not None},
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8001")))
