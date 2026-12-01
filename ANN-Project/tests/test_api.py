"""API tests for the QuakeSight Flask backend.

They load the real ResNet-18 weights, so they need Dataset/earthquake_resnet18_best.pth.
Run from the project root:  python -m pytest -q
"""

import io
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

import app as quakesight


@pytest.fixture(scope="module")
def client():
    quakesight.app.config["TESTING"] = True
    with quakesight.app.test_client() as test_client:
        yield test_client


def image_bytes(size=(320, 240), color=(120, 110, 100), fmt="JPEG", exif_rotate=False) -> io.BytesIO:
    img = Image.new("RGB", size, color)
    buffer = io.BytesIO()
    if exif_rotate:
        exif = Image.Exif()
        exif[0x0112] = 6  # orientation: rotate 90 CW
        img.save(buffer, format=fmt, exif=exif)
    else:
        img.save(buffer, format=fmt)
    buffer.seek(0)
    return buffer


def upload(name="building.jpg", **kwargs):
    return (image_bytes(**kwargs), name)


@pytest.mark.parametrize("prefix", ["", "/api"])
def test_health(client, prefix):
    res = client.get(f"{prefix}/health")
    assert res.status_code == 200
    assert res.get_json()["status"] == "ok"


def test_model_info_reports_classes_and_limits(client):
    data = client.get("/api/model-info").get_json()
    assert data["classes"] == ["Damaged Building", "Undamaged Building"]
    assert data["input_size"] == [224, 224]
    assert data["max_batch"] == quakesight.MAX_BATCH
    assert ".jpg" in data["allowed_extensions"]


def test_predict_returns_probabilities_that_sum_to_100(client):
    res = client.post("/api/predict", data={"file": upload()}, content_type="multipart/form-data")
    assert res.status_code == 200
    data = res.get_json()
    assert data["prediction"] in quakesight.CLASS_NAMES
    assert data["damaged_prob"] + data["undamaged_prob"] == pytest.approx(100, abs=0.05)
    assert data["confidence"] == max(data["damaged_prob"], data["undamaged_prob"])
    assert data["inference_ms"] >= 0


def test_predict_without_file_is_400(client):
    res = client.post("/api/predict", data={}, content_type="multipart/form-data")
    assert res.status_code == 400
    assert "No file" in res.get_json()["error"]


def test_predict_rejects_disallowed_extension(client):
    res = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    assert "Unsupported file type" in res.get_json()["error"]


def test_predict_rejects_corrupt_image(client):
    res = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(b"not really a jpeg"), "broken.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    assert "not a readable image" in res.get_json()["error"]


def test_exif_orientation_is_applied():
    class Upload:
        filename = "phone.jpg"

        def __init__(self, buffer):
            self.buffer = buffer

        def read(self):
            return self.buffer.read()

    img = quakesight.prepare_image(Upload(image_bytes(size=(320, 240), exif_rotate=True)))
    assert img.size == (240, 320)


def test_batch_reports_results_and_skipped_files(client):
    files = [
        upload("a.jpg"),
        upload("b.png", fmt="PNG"),
        (io.BytesIO(b"garbage"), "c.jpg"),
        (io.BytesIO(b"text"), "d.txt"),
    ]
    res = client.post("/api/predict_batch", data={"files": files}, content_type="multipart/form-data")
    assert res.status_code == 200
    data = res.get_json()
    assert [r["filename"] for r in data["results"]] == ["a.jpg", "b.png"]
    assert {s["filename"] for s in data["skipped"]} == {"c.jpg", "d.txt"}
    summary = data["summary"]
    assert summary["total"] == 2
    assert summary["skipped"] == 2
    assert summary["damaged"] + summary["undamaged"] == 2
    assert all(r["image_data"].startswith("data:image/jpeg;base64,") for r in data["results"])


def test_batch_over_limit_is_400(client, monkeypatch):
    monkeypatch.setattr(quakesight, "MAX_BATCH", 2)
    files = [upload(f"{i}.jpg") for i in range(3)]
    res = client.post("/api/predict_batch", data={"files": files}, content_type="multipart/form-data")
    assert res.status_code == 400
    assert "Too many files" in res.get_json()["error"]


def test_gradcam_returns_images_and_agrees_with_predict(client):
    pred = client.post("/api/predict", data={"file": upload()}, content_type="multipart/form-data").get_json()
    res = client.post("/api/gradcam", data={"file": upload()}, content_type="multipart/form-data")
    assert res.status_code == 200
    data = res.get_json()
    assert data["original_image"].startswith("data:image/jpeg;base64,")
    assert data["gradcam_image"].startswith("data:image/jpeg;base64,")
    assert data["prediction"] == pred["prediction"]
    assert data["damaged_prob"] == pytest.approx(pred["damaged_prob"], abs=0.05)


def test_concurrent_gradcam_requests_succeed():
    def call(i):
        with quakesight.app.test_client() as c:
            color = (40 * i % 255, 90, 160)
            return c.post(
                "/api/gradcam",
                data={"file": upload(color=color)},
                content_type="multipart/form-data",
            ).status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(call, range(8))) == [200] * 8


def test_unknown_api_route_is_json_404(client):
    res = client.get("/api/does-not-exist")
    assert res.status_code == 404
    assert "error" in res.get_json()


def test_image_over_pixel_limit_is_rejected_before_decoding(client, monkeypatch):
    monkeypatch.setattr(quakesight, "MAX_PIXELS", 320 * 240 - 1)
    res = client.post("/api/predict", data={"file": upload()}, content_type="multipart/form-data")
    assert res.status_code == 400
    assert "too large" in res.get_json()["error"]


def test_gradcam_is_correct_while_predicts_run_concurrently():
    """A /predict on another thread must not corrupt a Grad-CAM's captured activations."""
    with quakesight.app.test_client() as c:
        expected = c.post("/api/gradcam", data={"file": upload()}, content_type="multipart/form-data").get_json()

    def call(i):
        with quakesight.app.test_client() as c:
            if i % 2:
                return c.post(
                    "/api/predict", data={"file": upload(color=(250, 20, 20))}, content_type="multipart/form-data"
                ).get_json()
            return c.post("/api/gradcam", data={"file": upload()}, content_type="multipart/form-data").get_json()

    with ThreadPoolExecutor(max_workers=6) as pool:
        outputs = list(pool.map(call, range(12)))
    for out in outputs[::2]:
        assert out["gradcam_image"] == expected["gradcam_image"]
