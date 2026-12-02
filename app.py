"""QuakeSight API: explainable post-earthquake building damage classification.

A Flask service that wraps a fine-tuned ResNet-18 binary classifier
(Damaged / Undamaged building) and exposes Grad-CAM explanations.

Every endpoint is served twice: at the root (``/predict``) and under ``/api``
(``/api/predict``). The Vite dev server proxies ``/api`` here; in production
the same process also serves the built frontend from ``frontend/dist``.

Configuration (environment variables, all optional):
    QUAKESIGHT_MODEL_PATH    path to the .pth weights   (default: models/earthquake_resnet18_best.pth)
    QUAKESIGHT_HOST          bind host                  (default: 127.0.0.1)
    QUAKESIGHT_PORT          bind port                  (default: 5000)
    QUAKESIGHT_DEBUG         "1" to enable Flask debug  (default: off)
    QUAKESIGHT_MAX_BATCH     max images per batch call  (default: 50)
    QUAKESIGHT_MAX_MB        max request size in MB     (default: 50)
    QUAKESIGHT_CORS_ORIGINS  comma-separated origins    (default: http://localhost:5173,http://127.0.0.1:5173)
"""

from __future__ import annotations

import base64
import io
import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from flask import Blueprint, Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

APP_NAME = "QuakeSight"
APP_VERSION = "1.2.0"

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(
    os.environ.get("QUAKESIGHT_MODEL_PATH", BASE_DIR / "models" / "earthquake_resnet18_best.pth")
)
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
CLASS_NAMES = ["Damaged Building", "Undamaged Building"]
IMG_SIZE = (224, 224)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_BATCH = int(os.environ.get("QUAKESIGHT_MAX_BATCH", "50"))
MAX_MB = int(os.environ.get("QUAKESIGHT_MAX_MB", "50"))
MAX_PIXELS = 50_000_000  # ~7000 x 7000; larger images are rejected before decoding
CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "QUAKESIGHT_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if o.strip()
]

# Metrics measured on the held-out validation split (548 images) in
# notebooks/3_Model_Training.ipynb. Update them when the model is retrained.
VALIDATION_METRICS = {
    "accuracy": 98.18,
    "samples": 548,
    "source": "notebooks/3_Model_Training.ipynb",
}

# Our own check in prepare_image rejects at MAX_PIXELS; Pillow's guard stays as a backstop.
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("quakesight")


class BadImageError(ValueError):
    """Raised when an upload is missing, has a disallowed type or cannot be decoded."""


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path: Path) -> nn.Module:
    if not path.exists():
        raise FileNotFoundError(
            f"Model weights not found at {path}. Train the model with "
            "notebooks/3_Model_Training.ipynb or set QUAKESIGHT_MODEL_PATH."
        )
    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(CLASS_NAMES))
    state_dict = torch.load(path, map_location=device, weights_only=True)
    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()
    log.info("Loaded %s on %s", path.name, device)
    return net


model = load_model(MODEL_PATH)

# Grad-CAM attaches hooks to the shared model and runs a backward pass. Any other
# forward pass while those hooks are attached (another Grad-CAM, or a /predict on a
# different thread) would overwrite the captured activations, so every use of the
# model takes this lock.
model_lock = threading.Lock()

transform = transforms.Compose(
    [
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def to_data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64,{base64.b64encode(image_bytes).decode('utf-8')}"


def pil_to_jpeg_bytes(pil_image: Image.Image, max_side: int | None = None) -> bytes:
    if max_side:
        pil_image = pil_image.copy()
        pil_image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def prepare_image(uploaded_file) -> Image.Image:
    """Validate an uploaded file and decode it into an upright RGB PIL image."""
    if uploaded_file is None or not uploaded_file.filename:
        raise BadImageError("No file selected.")
    ext = Path(uploaded_file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise BadImageError(
            f"Unsupported file type '{ext or 'none'}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )
    try:
        pil_image = Image.open(io.BytesIO(uploaded_file.read()))
        width, height = pil_image.size  # read from the header; nothing decoded yet
        if width * height > MAX_PIXELS:
            raise Image.DecompressionBombError(f"{width * height} pixels")
        pil_image.load()
    except Image.DecompressionBombError as exc:
        raise BadImageError(
            f"'{uploaded_file.filename}' is too large to process (over {MAX_PIXELS // 1_000_000} megapixels)."
        ) from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise BadImageError(f"'{uploaded_file.filename}' is not a readable image.") from exc
    # Phone photos store rotation in EXIF; apply it so the model sees the upright scene.
    pil_image = ImageOps.exif_transpose(pil_image)
    return pil_image.convert("RGB")


def probs_to_payload(probs: np.ndarray) -> dict:
    pred_idx = int(np.argmax(probs))
    damaged_prob = float(probs[0] * 100.0)
    undamaged_prob = float(probs[1] * 100.0)
    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": round(max(damaged_prob, undamaged_prob), 2),
        "damaged_prob": round(damaged_prob, 2),
        "undamaged_prob": round(undamaged_prob, 2),
    }


def infer_probs(pil_images: list[Image.Image]) -> np.ndarray:
    """Run one batched forward pass; returns an (N, 2) probability array."""
    batch = torch.stack([transform(img) for img in pil_images]).to(device)
    with model_lock, torch.inference_mode():
        logits = model(batch)
        return torch.softmax(logits, dim=1).cpu().numpy()


def compute_gradcam_overlay(pil_image: Image.Image):
    """Grad-CAM on ResNet-18's last conv block (layer4) for the predicted class.

    Returns (probs, original_resized, overlay) where both images are IMG_SIZE.
    """
    activations, gradients = {}, {}

    def forward_hook(_, __, output):
        activations["value"] = output

    def backward_hook(_, __, grad_output):
        gradients["value"] = grad_output[0]

    with model_lock:
        handle_fwd = model.layer4.register_forward_hook(forward_hook)
        handle_bwd = model.layer4.register_full_backward_hook(backward_hook)
        try:
            tensor = transform(pil_image).unsqueeze(0).to(device)
            model.zero_grad(set_to_none=True)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
            pred_idx = int(np.argmax(probs))
            logits[0, pred_idx].backward()

            feature_maps = activations["value"][0]                 # (C, H, W)
            weights = gradients["value"][0].mean(dim=(1, 2))       # (C,)
            cam = torch.relu((weights[:, None, None] * feature_maps).sum(dim=0))
            cam = cam.detach().cpu().numpy()
        finally:
            handle_fwd.remove()
            handle_bwd.remove()
            model.zero_grad(set_to_none=True)

    cam -= cam.min()
    cam /= cam.max() + 1e-8
    cam_resized = cv2.resize(cam, IMG_SIZE, interpolation=cv2.INTER_LINEAR)

    heatmap_color = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    original_resized = pil_image.resize(IMG_SIZE)
    original_bgr = cv2.cvtColor(np.array(original_resized), cv2.COLOR_RGB2BGR)
    blended_bgr = cv2.addWeighted(original_bgr, 0.5, heatmap_color, 0.5, 0)
    blended_pil = Image.fromarray(cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB))
    return probs, original_resized, blended_pil


def error(message: str, status: int):
    return jsonify({"error": message}), status


# --------------------------------------------------------------------------- #
# API routes
# --------------------------------------------------------------------------- #
api = Blueprint("api", __name__)


@api.get("/health")
def health():
    return jsonify({"status": "ok", "device": str(device), "version": APP_VERSION})


@api.get("/model-info")
def model_info():
    return jsonify(
        {
            "name": APP_NAME,
            "version": APP_VERSION,
            "architecture": "ResNet-18 (ImageNet-pretrained, fine-tuned)",
            "classes": CLASS_NAMES,
            "input_size": list(IMG_SIZE),
            "explainability": "Grad-CAM on layer4",
            "validation_accuracy": VALIDATION_METRICS["accuracy"],
            "validation_samples": VALIDATION_METRICS["samples"],
            "device": str(device),
            "max_batch": MAX_BATCH,
            "max_upload_mb": MAX_MB,
            "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
        }
    )


@api.post("/predict")
def predict():
    start = time.perf_counter()
    pil_image = prepare_image(request.files.get("file"))
    payload = probs_to_payload(infer_probs([pil_image])[0])
    payload["inference_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return jsonify(payload)


@api.post("/predict_batch")
def predict_batch():
    uploaded_files = [f for f in request.files.getlist("files") if f.filename]
    if not uploaded_files:
        raise BadImageError("No files provided. Send images under the form key 'files'.")
    if len(uploaded_files) > MAX_BATCH:
        raise BadImageError(f"Too many files ({len(uploaded_files)}). Maximum per batch is {MAX_BATCH}.")

    start = time.perf_counter()
    images, names, results, skipped = [], [], [], []
    for uploaded_file in uploaded_files:
        try:
            images.append(prepare_image(uploaded_file))
            names.append(uploaded_file.filename)
        except BadImageError as exc:
            skipped.append({"filename": uploaded_file.filename, "error": str(exc)})

    if images:
        for name, img, probs in zip(names, images, infer_probs(images)):
            item = {"filename": name, **probs_to_payload(probs)}
            item["image_data"] = to_data_url(pil_to_jpeg_bytes(img, max_side=256))
            results.append(item)

    damaged = sum(1 for r in results if r["prediction"] == CLASS_NAMES[0])
    return jsonify(
        {
            "results": results,
            "skipped": skipped,
            "summary": {
                "total": len(results),
                "damaged": damaged,
                "undamaged": len(results) - damaged,
                "skipped": len(skipped),
                "inference_ms": round((time.perf_counter() - start) * 1000, 1),
            },
        }
    )


@api.post("/gradcam")
def gradcam():
    start = time.perf_counter()
    pil_image = prepare_image(request.files.get("file"))
    probs, original_pil, gradcam_pil = compute_gradcam_overlay(pil_image)
    return jsonify(
        {
            **probs_to_payload(probs),
            "original_image": to_data_url(pil_to_jpeg_bytes(original_pil)),
            "gradcam_image": to_data_url(pil_to_jpeg_bytes(gradcam_pil)),
            "inference_ms": round((time.perf_counter() - start) * 1000, 1),
        }
    )


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def create_app() -> Flask:
    flask_app = Flask(__name__, static_folder=None)
    flask_app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
    CORS(flask_app, origins=CORS_ORIGINS)

    flask_app.register_blueprint(api)
    flask_app.register_blueprint(api, url_prefix="/api", name="api_prefixed")

    @flask_app.errorhandler(BadImageError)
    def handle_bad_image(exc):
        return error(str(exc), 400)

    @flask_app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_):
        return error(f"Upload too large. Limit is {MAX_MB} MB per request.", 413)

    @flask_app.errorhandler(HTTPException)
    def handle_http(exc):
        return error(exc.description, exc.code)

    @flask_app.errorhandler(Exception)
    def handle_unexpected(_):
        log.exception("Unhandled error")
        return error("Internal server error while processing the image.", 500)

    # Serve the built frontend (npm run build) when it exists, so one process runs everything.
    @flask_app.get("/")
    @flask_app.get("/<path:path>")
    def frontend(path: str = ""):
        if path.startswith("api/"):
            return error(f"Unknown API endpoint '/{path}'.", 404)
        if not FRONTEND_DIST.exists():
            return error("Frontend not built. Run `npm run build` in frontend/, or use `npm run dev`.", 404)
        target = FRONTEND_DIST / path
        if path and target.is_file():
            return send_from_directory(FRONTEND_DIST, path)
        return send_from_directory(FRONTEND_DIST, "index.html")

    return flask_app


app = create_app()


if __name__ == "__main__":
    app.run(
        host=os.environ.get("QUAKESIGHT_HOST", "127.0.0.1"),
        port=int(os.environ.get("QUAKESIGHT_PORT", "5000")),
        debug=os.environ.get("QUAKESIGHT_DEBUG") == "1",
        threaded=True,
    )
