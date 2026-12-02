# QuakeSight

QuakeSight sorts overhead photos of buildings taken after an earthquake into
two classes, **Damaged Building** and **Undamaged Building**. It also
highlights the image regions that most influenced each prediction. It has
three parts:

- a ResNet-18 image classifier (an 18-layer convolutional neural network,
  pretrained on the ImageNet photo collection) trained in the notebooks under
  `notebooks/`
- a Flask API (`app.py`) that runs the classifier and draws Grad-CAM heatmaps
- a React web app (`frontend/`) for uploading one photo or a batch

Grad-CAM (Gradient-weighted Class Activation Mapping) produces a heatmap of the
regions that most influenced the predicted class. Red marks the highest
influence and blue the lowest.

> QuakeSight is a decision aid, not a structural survey. Have a qualified
> engineer inspect any building before anyone goes back inside.

## Quick Start

You need Python 3.9 or newer and Node.js 18 or newer with npm. Run every
command from the project root (the folder that holds `app.py` and
`requirements.txt`) unless a step says `cd frontend`.

The trained weights, `models/earthquake_resnet18_best.pth`, are in the
repository, so you do not have to train anything first. The dataset images
are not; you only need them to re-run the notebooks (see
[data/README.md](./data/README.md)).

### 1. Install and start the backend

Optional: `requirements.txt` installs the default PyTorch build, which on Linux
includes CUDA (NVIDIA GPU) libraries and is a large download. Without an
NVIDIA GPU, install the smaller CPU-only build first, inside the virtual
environment, before the `pip install -r` step:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

If PowerShell says that running scripts is disabled, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command
Prompt and run `.venv\Scripts\activate.bat` instead. If `python` opens the
Microsoft Store, use `py -m venv .venv`.

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

`python app.py` starts the API on `http://127.0.0.1:5000`. The terminal logs
`Loaded earthquake_resnet18_best.pth on cpu` (or `cuda`) and then keeps
running. Leave it open.

### 2. Start the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The top bar shows "Model online on cpu" or
"Model online on cuda". "Checking backend…" means the page is still
connecting. "Backend offline" means the Flask process from step 1 is not
running, or it crashed; check that terminal for errors.

### 3. Optional: serve the built frontend from one process

```bash
cd frontend
npm run build
```

Then open <http://127.0.0.1:5000>. Flask looks for `frontend/dist` on every
request, so a server that is already running picks up the build without a
restart. If it is not running, start it again from the project root with
`python app.py`. Without a build, every non-API page returns a 404 JSON error
that tells you to build the frontend.

This still uses Flask's built-in development server. It is meant for local use,
not for public deployment.

### 4. Run the tests

With the virtual environment active, from the project root:

```bash
python -m pytest -q
```

Expect `15 passed`. See [System Verification](#system-verification).

## Limitations

- A prediction is not a safety assessment.
- The model is a binary classifier. It cannot report degrees of damage, and it
  returns "Damaged Building" or "Undamaged Building" even for photos that show
  no building.
- It was trained on one dataset of overhead images. Notebook 1's chart titles
  call it the "Kaggle Turkiye Earthquake Dataset" and "Turkiye Earthquake
  2023". Photos from other cameras,
  angles, regions, or building types may score worse than the figures below.
- The 98.18% figure is measured on the validation split. That same split was
  used to pick the best epoch, and there is no separate test set, so treat the
  figure as optimistic. Training runs are not seeded: the same settings
  reached 97.99% in `5_Hyperparameter_Tuning.ipynb`.
- A Grad-CAM heatmap shows where the network looked. It does not show that the
  network's reasoning was correct.

## System Overview

```text
 browser
    |
    |  dev:    http://localhost:5173   (Vite dev server, frontend/)
    |          /api/*  --proxy, strips /api-->  http://127.0.0.1:5000/*
    |
    |  built:  http://127.0.0.1:5000   (Flask serves frontend/dist and the API)
    v
 app.py (Flask)
    |-- /health, /model-info, /predict, /predict_batch, /gradcam
    |   (each route also answers under /api, for example /api/predict)
    v
 ResNet-18 weights: models/earthquake_resnet18_best.pth
```

- **Backend.** `app.py` loads the weights once, when the module is imported. It
  runs on CUDA if PyTorch finds an NVIDIA GPU and on CPU otherwise. The API
  routes are one Flask blueprint (a group of routes) registered twice: at the
  root and under `/api`.
- **Frontend in development.** Vite is the frontend build tool and dev server.
  It listens on port 5173 and acts as a proxy: it forwards every `/api/...`
  request to `http://127.0.0.1:5000` and strips the `/api` prefix on the way
  (`frontend/vite.config.js`).
- **Frontend after a build.** After `npm run build`, Flask serves
  `frontend/dist` itself. Any GET path that is not an API route and not a file
  in `dist` returns `index.html`.

## Local Interface: The HTTP API

`app.py` exposes every route below at two paths, for example `/predict` and
`/api/predict`. Uploads are `multipart/form-data`. The numbers in the example
responses are illustrative.

Rules shared by all upload routes:

- Accepted extensions (`ALLOWED_EXTENSIONS`): `.bmp`, `.jpeg`, `.jpg`, `.png`,
  `.tif`, `.tiff`, `.webp`. The server checks the extension, then decodes the
  file with Pillow.
- Images over 50,000,000 pixels (`MAX_PIXELS`) are rejected with a 400. The
  size is read from the file header, so an oversized image is never decoded.
- The server applies the EXIF orientation tag that phones write into photos,
  so they reach the model upright.
- Every image is resized to 224 x 224 and normalised with the ImageNet mean and
  standard deviation before inference.
- All probabilities are percentages rounded to two decimal places.
  `confidence` is the larger of `damaged_prob` and `undamaged_prob`.
- `inference_ms` is the total server-side time for the request: decoding,
  inference, and (where applicable) Grad-CAM, image encoding, and waiting for
  the model lock.

### `GET /health`

```json
{ "status": "ok", "device": "cpu", "version": "1.2.0" }
```

### `GET /model-info`

Returns static facts about the loaded model and the server limits:

| Field | Value or meaning |
| --- | --- |
| `name` | `"QuakeSight"` |
| `version` | `"1.2.0"` (`APP_VERSION`) |
| `architecture` | `"ResNet-18 (ImageNet-pretrained, fine-tuned)"` |
| `classes` | `["Damaged Building", "Undamaged Building"]` |
| `input_size` | `[224, 224]` |
| `explainability` | `"Grad-CAM on layer4"` |
| `validation_accuracy` | `98.18` |
| `validation_samples` | `548` |
| `device` | `"cuda"` or `"cpu"` |
| `max_batch` | `QUAKESIGHT_MAX_BATCH` (default `50`) |
| `max_upload_mb` | `QUAKESIGHT_MAX_MB` (default `50`) |
| `allowed_extensions` | The sorted list of accepted extensions |

The two `validation_*` values are constants (`VALIDATION_METRICS` in `app.py`).
They are copied from the training notebook, not measured when the server
starts.

### `POST /predict`

Classifies one image. Send it under the form key `file`.

```bash
curl -F "file=@building.jpg" http://127.0.0.1:5000/predict
```

```json
{
  "prediction": "Damaged Building",
  "confidence": 97.41,
  "damaged_prob": 97.41,
  "undamaged_prob": 2.59,
  "inference_ms": 31.2
}
```

### `POST /predict_batch`

Classifies several images in one forward pass. Send each one under the form
key `files`. A request may hold at most `QUAKESIGHT_MAX_BATCH` files (default
`50`). Files that fail validation are listed in `skipped`, and the rest of the
batch still runs.

```bash
curl -F "files=@a.jpg" -F "files=@b.png" http://127.0.0.1:5000/predict_batch
```

```json
{
  "results": [
    {
      "filename": "a.jpg",
      "prediction": "Undamaged Building",
      "confidence": 99.1,
      "damaged_prob": 0.9,
      "undamaged_prob": 99.1,
      "image_data": "data:image/jpeg;base64,..."
    }
  ],
  "skipped": [
    { "filename": "notes.txt", "error": "Unsupported file type '.txt'. Allowed: ..." }
  ],
  "summary": {
    "total": 1,
    "damaged": 0,
    "undamaged": 1,
    "skipped": 1,
    "inference_ms": 48.0
  }
}
```

`image_data` is a JPEG thumbnail, at most 256 px on its longest side.
`summary.total` counts only classified images, not skipped ones.

### `POST /gradcam`

Classifies one image (form key `file`) and returns a Grad-CAM heatmap for the
predicted class. The heatmap comes from the last convolutional block of
ResNet-18 (`layer4`).

```json
{
  "prediction": "Damaged Building",
  "confidence": 97.41,
  "damaged_prob": 97.41,
  "undamaged_prob": 2.59,
  "original_image": "data:image/jpeg;base64,...",
  "gradcam_image": "data:image/jpeg;base64,...",
  "inference_ms": 85.4
}
```

Both images are 224 x 224 JPEGs. `gradcam_image` blends the photo and an
OpenCV jet colormap heatmap at 50% each.

### Errors

Every error is JSON of the form `{"error": "<message>"}`.

| Status | When |
| --- | --- |
| 400 | No file, a disallowed extension, an unreadable image, an image over 50,000,000 pixels, or too many files in a batch |
| 404 | A GET to an unknown `/api/...` path (including `GET /api/predict`), or any GET page request when `frontend/dist` has not been built |
| 405 | A POST to a path that has no POST route, such as `/api/unknown` |
| 413 | The request body is larger than `QUAKESIGHT_MAX_MB` |
| 500 | An unexpected server error (the traceback is logged, not returned) |

A GET to a POST-only route without the prefix, such as `GET /predict`, falls
through to the frontend route and returns `index.html` (or the 404 above).

## Environment Variables

All are optional. They are read once, when `app.py` is imported.

| Variable | Default | Effect |
| --- | --- | --- |
| `QUAKESIGHT_MODEL_PATH` | `models/earthquake_resnet18_best.pth` next to `app.py` | Path to the `.pth` weights. A relative value is resolved against the current directory. |
| `QUAKESIGHT_HOST` | `127.0.0.1` | Bind host, used only by `python app.py` |
| `QUAKESIGHT_PORT` | `5000` | Bind port, used only by `python app.py` |
| `QUAKESIGHT_DEBUG` | unset | Set to `1` to turn on Flask debug mode. Its reloader imports `app.py` twice, so the weights load twice. |
| `QUAKESIGHT_MAX_BATCH` | `50` | Maximum images per `/predict_batch` call. Must be an integer. |
| `QUAKESIGHT_MAX_MB` | `50` | Maximum request size in MB. Must be an integer. |
| `QUAKESIGHT_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated origins allowed by CORS |

CORS (Cross-Origin Resource Sharing) is the browser rule that stops a page on
one origin (scheme, host, and port) from calling an API on another. Neither
setup above needs it: the Vite proxy and the built frontend both keep the page
and the API on one origin. `QUAKESIGHT_CORS_ORIGINS` matters only when a page
on another origin calls Flask directly.

The Vite proxy target is hard-coded to port 5000. If you change
`QUAKESIGHT_PORT`, also change `target` in `frontend/vite.config.js`.

## The Model

The facts below come from the saved outputs of
`notebooks/3_Model_Training.ipynb`. Training details and the full
classification report are in [notebooks/README.md](./notebooks/README.md).

- **Network.** ResNet-18 with ImageNet weights. The pretrained layers (the
  "backbone") are frozen: they get no gradient updates. Only a new two-output
  final layer, `fc`, is trained. Their BatchNorm running statistics still
  update during training.
- **Training.** 10 epochs, Adam at learning rate 0.001, batch size 32, with
  random flips and small rotations as augmentation.
- **Data.** 2,189 training images and 548 validation images (an 80/20 split per
  class).
- **Best validation accuracy.** 98.18%. Precision is 0.98 for both classes;
  recall is 0.97 for Damaged Building and 0.99 for Undamaged Building.

The saved training log probably comes from a second run of the training cell
on an already-trained layer, not a single run from scratch (see
[notebooks/README.md](./notebooks/README.md#3-3_model_trainingipynb)).

## Notebook Pipeline

The notebooks live in `notebooks/` and use paths relative to that folder. They
read images from `data/`, so first download the dataset as described in
[data/README.md](./data/README.md). Then run them in order:

1. `1_EDA_and_Visualization.ipynb`: counts the images per class and plots the
   class balance and six sample photos.
2. `2_Train_Test_Split.ipynb`: copies the images into `data/dataset_split/train`
   and `data/dataset_split/val`, 80/20 per class. Despite its name, it makes no
   test set.
3. `3_Model_Training.ipynb`: trains the model, saves
   `models/earthquake_resnet18_best.pth`, and prints the metrics.
4. `4_Test_Saved_Model.ipynb`: loads the saved weights and classifies one
   sample image, `notebooks/assets/test1.png`.
5. `5_Hyperparameter_Tuning.ipynb`: compares three learning-rate and
   batch-size settings and saves two comparison charts to `notebooks/assets/`.

`requirements.txt` covers only the API and the tests. To run the notebooks,
with the same virtual environment active:

```bash
pip install pandas matplotlib seaborn scikit-learn tqdm jupyter
cd notebooks
jupyter notebook
```

## Subdirectories & System Boundaries

- `models/`: the trained weights that `app.py` loads.
- `notebooks/`: [notebooks/README.md](./notebooks/README.md). The five
  notebooks, the sample image, and the tuning charts.
- `data/`: [data/README.md](./data/README.md). Where to put the dataset
  images. Only the README is tracked.
- `frontend/`: [frontend/README.md](./frontend/README.md). The React and Vite
  web app. It talks to the API only through `/api/...` URLs.
- `tests/`: `tests/test_api.py`. API tests that run against the real model.

## Project Layout

```text
Quakesight/
|-- README.md
|-- app.py                     Flask API, Grad-CAM, and built-frontend hosting
|-- requirements.txt           Backend and test dependencies
|-- pytest.ini                 Points pytest at tests/ and puts the root on sys.path
|-- models/
|   `-- earthquake_resnet18_best.pth      Trained weights loaded by app.py
|-- notebooks/
|   |-- README.md
|   |-- 1_EDA_and_Visualization.ipynb
|   |-- 2_Train_Test_Split.ipynb
|   |-- 3_Model_Training.ipynb
|   |-- 4_Test_Saved_Model.ipynb
|   |-- 5_Hyperparameter_Tuning.ipynb
|   `-- assets/
|       |-- test1.png                     Sample image used by notebook 4
|       |-- hyperparameter_comparison_bar.png
|       `-- hyperparameter_comparison_curves.png
|-- data/
|   `-- README.md              How to get the dataset (images are not tracked)
|-- tests/
|   `-- test_api.py            15 API tests
`-- frontend/
    |-- README.md
    |-- index.html
    |-- package.json
    |-- vite.config.js         Dev server on 5173, proxies /api to port 5000
    `-- src/
        |-- main.jsx
        |-- App.jsx
        |-- app.css
        |-- base.css
        `-- tokens.css
```

## Global Invariants

- `CLASS_NAMES` order is `["Damaged Building", "Undamaged Building"]`. It must
  match the label order used in training: `torchvision.datasets.ImageFolder`
  numbers classes by sorted folder name. `damaged_prob` is output index 0.
- The weights file must hold a `state_dict` (PyTorch's saved mapping of layer
  names to weights) for `torchvision.models.resnet18` with a two-output `fc`
  layer. `app.py` refuses to start if the file is missing.
- Inference in `app.py` uses the notebooks' validation transform: resize to
  224 x 224, then ImageNet normalisation. `app.py` also applies EXIF
  orientation, which the training loader did not.
- `model_lock` serialises every use of the shared model. Grad-CAM attaches
  hooks to the model, and any other forward pass while they are attached
  (another Grad-CAM, or a `/predict` on another thread) would overwrite the
  captured activations. `/predict`, `/predict_batch` and `/gradcam` all take
  the lock, and a test runs Grad-CAM and predict requests side by side.
- Every API route answers at both `/<route>` and `/api/<route>`. The frontend
  only ever calls `/api/<route>`.

## Global Side Effects

- Importing `app.py` loads the weights from disk, so importing it fails when
  the weights are missing. This also applies to the tests.
- The API writes nothing to disk. Uploaded images are processed in memory and
  never stored.
- The API logs to standard error with Python `logging` at INFO level.
- Running `3_Model_Training.ipynb` overwrites `models/earthquake_resnet18_best.pth`.
  It does not update `VALIDATION_METRICS` in `app.py`, so update that constant
  by hand after retraining.

## System Verification

From the project root, with the virtual environment active:

```bash
python -m pytest -q
```

This runs 15 tests in `tests/test_api.py` (14 test functions; `test_health`
runs once at `/health` and once at `/api/health`). Importing `app.py` loads the
real weights, so `models/earthquake_resnet18_best.pth` must exist. The tests
check:

- both URL prefixes and the response fields
- rejected uploads (including the pixel limit) and EXIF rotation
- batch skipping and the batch limit
- Grad-CAM agreeing with `/predict`, eight concurrent Grad-CAM requests, and
  Grad-CAM heatmaps staying correct while predict requests run alongside
- JSON 404s
