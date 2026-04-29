import base64
import io
from pathlib import Path

import cv2
from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Dataset" / "earthquake_resnet18_best.pth"
CLASS_NAMES = ["Damaged Building", "Undamaged Building"]
IMG_SIZE = (224, 224)


app = Flask(__name__)
CORS(app)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")

state_dict = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

transform = transforms.Compose(
    [
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def to_data_url(image_bytes):
    return f"data:image/jpeg;base64,{base64.b64encode(image_bytes).decode('utf-8')}"


def pil_to_jpeg_bytes(pil_image):
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def prepare_image(uploaded_file):
    image_bytes = uploaded_file.read()
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return pil_image, image_bytes


def infer_probs(pil_image):
    tensor = transform(pil_image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    return probs


def build_prediction_payload(pil_image, image_bytes, filename):
    probs = infer_probs(pil_image)
    pred_idx = int(np.argmax(probs))
    damaged_prob = float(probs[0] * 100.0)
    undamaged_prob = float(probs[1] * 100.0)
    confidence = max(damaged_prob, undamaged_prob)

    return {
        "filename": filename,
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": round(confidence, 2),
        "damaged_prob": round(damaged_prob, 2),
        "undamaged_prob": round(undamaged_prob, 2),
        "image_data": to_data_url(image_bytes),
    }


def compute_gradcam_overlay(pil_image):
    activations = {}
    gradients = {}

    def forward_hook(_, __, output):
        activations["value"] = output

    def backward_hook(_, __, grad_output):
        gradients["value"] = grad_output[0]

    handle_fwd = model.layer4.register_forward_hook(forward_hook)
    handle_bwd = model.layer4.register_full_backward_hook(backward_hook)

    try:
        tensor = transform(pil_image).unsqueeze(0).to(device)
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        score = logits[0, pred_idx]
        score.backward()

        feature_maps = activations["value"][0]
        grads = gradients["value"][0]
        pooled_grads = torch.mean(grads, dim=(1, 2))

        cam = torch.zeros(feature_maps.shape[1:], device=feature_maps.device)
        for channel_index, weight in enumerate(pooled_grads):
            cam += weight * feature_maps[channel_index]

        cam = torch.relu(cam)
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)
        cam_np = cam.detach().cpu().numpy()
        cam_resized = cv2.resize(cam_np, IMG_SIZE, interpolation=cv2.INTER_LINEAR)

        heatmap = np.uint8(255 * cam_resized)
        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        original_resized = pil_image.resize(IMG_SIZE)
        original_bgr = cv2.cvtColor(np.array(original_resized), cv2.COLOR_RGB2BGR)
        blended_bgr = cv2.addWeighted(original_bgr, 0.5, heatmap_color, 0.5, 0)
        blended_rgb = cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB)
        blended_pil = Image.fromarray(blended_rgb)

        return pred_idx, probs, original_resized, blended_pil
    finally:
        handle_fwd.remove()
        handle_bwd.remove()


@app.get("/health")
def health():
    return jsonify({"status": "ok", "device": str(device)})


@app.post("/predict")
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    uploaded_file = request.files["file"]
    if uploaded_file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    try:
        pil_image, image_bytes = prepare_image(uploaded_file)
        payload = build_prediction_payload(pil_image, image_bytes, uploaded_file.filename)
        payload.pop("filename", None)
        return jsonify(payload)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/predict_batch")
def predict_batch():
    uploaded_files = request.files.getlist("files")
    if not uploaded_files:
        return jsonify({"error": "No files provided. Use key 'files'."}), 400

    try:
        results = []
        damaged_count = 0
        undamaged_count = 0

        for uploaded_file in uploaded_files:
            if uploaded_file.filename == "":
                continue
            pil_image, image_bytes = prepare_image(uploaded_file)
            payload = build_prediction_payload(pil_image, image_bytes, uploaded_file.filename)
            results.append(payload)
            if payload["prediction"].startswith("Damaged"):
                damaged_count += 1
            else:
                undamaged_count += 1

        return jsonify(
            {
                "results": results,
                "summary": {
                    "total": len(results),
                    "damaged": damaged_count,
                    "undamaged": undamaged_count,
                },
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/gradcam")
def gradcam():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    uploaded_file = request.files["file"]
    if uploaded_file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    try:
        pil_image, _ = prepare_image(uploaded_file)
        pred_idx, probs, original_pil, gradcam_pil = compute_gradcam_overlay(pil_image)

        damaged_prob = float(probs[0] * 100.0)
        undamaged_prob = float(probs[1] * 100.0)
        confidence = max(damaged_prob, undamaged_prob)

        return jsonify(
            {
                "prediction": CLASS_NAMES[pred_idx],
                "confidence": round(confidence, 2),
                "damaged_prob": round(damaged_prob, 2),
                "undamaged_prob": round(undamaged_prob, 2),
                "original_image": to_data_url(pil_to_jpeg_bytes(original_pil)),
                "gradcam_image": to_data_url(pil_to_jpeg_bytes(gradcam_pil)),
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
