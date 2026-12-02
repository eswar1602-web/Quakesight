# QuakeSight Frontend

## Overview

This folder holds the QuakeSight web app, built with React 18 and Vite 5. It
uploads building photos to the Flask API in `../app.py` and shows the
predictions and Grad-CAM heatmaps that come back. It has no backend logic of
its own. For the API and the model, see the [project README](../README.md).

## Run and Build

You need Node.js 18 or newer and npm. Start the backend first, in its own
terminal, from the project root (see the
[project README's Quick Start](../README.md#quick-start) for the virtual
environment and `pip install`). Then, in a second terminal, from this
`frontend/` folder:

```bash
npm install
npm run dev        # dev server on http://localhost:5173 (npm start does the same)
```

Open <http://localhost:5173>.

To build for production:

```bash
npm run build      # writes the static site to dist/
```

Then open <http://127.0.0.1:5000>, starting `python app.py` from the project
root if it is not already running. Flask serves `dist/` and the API from one
process, so no proxy is involved.

## How the Dev Proxy Works

The app sends every request to a relative URL under `/api`, for example
`/api/predict` (`API_BASE` in `src/App.jsx`). In development,
`vite.config.js` forwards those requests to the backend:

| Setting | Value | Effect |
| --- | --- | --- |
| `server.port` | `5173` | Dev server port |
| `server.host` | `0.0.0.0` | The dev server also listens on your local network, so other devices on it can open the app and reach the API through the proxy |
| `server.proxy["/api"].target` | `http://127.0.0.1:5000` | Where API requests go |
| `rewrite` | Strips the leading `/api` | `/api/predict` reaches Flask as `/predict` |
| `changeOrigin` | `true` | Sets the `Host` header to the target |

Because the browser sees one origin, CORS is not involved in development. In
production Flask answers `/api/predict` directly, since every API route is
also registered under `/api`. The same frontend code works in both setups.

The proxy target is hard-coded to port 5000. If you run the backend on
another port, change `target` to match.

## Features

All features live in `src/App.jsx`.

- **Backend status.** On load the app calls `/api/health` and
  `/api/model-info`. The top bar shows "Checking backend…", then "Model online
  on cpu" or "Model online on cuda". If either call fails it shows "Backend
  offline". **Run analysis** and **Analyse all** call `/api/health` again
  first; if the backend is down, the app says how to start it. Grad-CAM
  requests do not re-check.
- **Single image.** Drop a photo on the upload area, or click it (or press
  Enter or Space). Then choose **Run analysis**. If several files are dropped,
  only the first is used. The result shows the predicted class, the
  confidence, a damaged and an undamaged probability bar, and the server
  processing time. Uses `POST /api/predict`.
- **Grad-CAM for a single image.** **Show Grad-CAM** calls `POST /api/gradcam`
  once and shows the 224 x 224 photo next to its heatmap. **Hide Grad-CAM**
  hides the heatmap without a new request.
- **Batch analysis.** Switch to **Batch analysis**, select or drop several
  photos, and choose **Analyse all**. A new selection replaces the current one
  rather than adding to it. One `POST /api/predict_batch` request sends all
  the photos under the form key `files`. The result shows counts for analysed,
  damaged, undamaged, and skipped images, and a table with a thumbnail and the
  percentages for each image.
- **Skipped files.** Files that fail server validation (an unsupported
  extension or an unreadable image) appear under "Skipped files", each with
  the server's reason.
- **Explain one row.** **Explain** on a table row sends that row's original
  file to `POST /api/gradcam` and opens the heatmap below the row. Only one row
  is open at a time.
- **CSV download.** **Download CSV** saves the batch results as
  `quakesight-batch-<timestamp>.csv`, where the timestamp is UTC in the form
  `YYYY-MM-DD-HH-MM-SS`. Its columns are `filename`, `prediction`,
  `confidence_pct`, `damaged_pct`, and `undamaged_pct`. The file is built in
  the browser, with no extra request.
- **Model facts.** When `/api/model-info` answers, a panel under the upload
  area lists the architecture, the input size, the explanation method, and the
  validation accuracy, worded as "98.18% on 548 validation images". That
  split was also used to pick the best epoch, so the figure is optimistic
  (see the [project README's Limitations](../README.md#limitations)).
- **Checks before upload.** The app drops files whose MIME type is not
  `image/*`. In batch mode, once `/api/model-info` has loaded, it refuses a
  selection larger than the server's `max_batch`. The server still checks
  every file.
- **Disclaimer.** The footer states that the tool is a decision aid, not a
  structural survey.

Switching between single and batch mode clears all inputs and results.

## Styling System

The visual theme is "Blueprint", generated with the Hallmark design skill and
recorded in the comment block at the top of `src/app.css`. You do not need
Hallmark to build or edit the app. The theme has four traits:

- **Type.** Chakra Petch 600 for headings and big counts, IBM Plex Sans for
  body text, and IBM Plex Mono for measurements: the confidence, the
  probability values, filenames, and the numeric table columns. `index.html`
  loads all three from Google Fonts.
- **Colour.** A Prussian-blue sheet (`--color-paper`, with darker
  `--color-paper-2` and `--color-paper-3`) under near-white line ink
  (`--color-ink`).
- **Two signals.** The white line (`--color-accent`, the same as the ink) fills
  the primary button and draws the focus ring. Amber (`--color-damaged`,
  declared in `app.css`) marks only the damaged state: the verdict band, the
  damaged probability bar, the damaged count, and the edge and label of
  damaged table rows.
- **Shape.** Square corners and keylines instead of shadows: the verdict sheet
  has a double keyline, and the upload area sits on a drafting grid.

The CSS comes in three layers. `src/App.jsx` imports only `app.css`, which
imports the other two:

| File | Purpose |
| --- | --- |
| `src/tokens.css` | Design tokens as CSS custom properties on `:root`: spacing, type scale, motion, colours, fonts, radii, rules, shadows, and z-index |
| `src/base.css` | Reset and element defaults built on the tokens: body, headings, focus ring, images, a `.visually-hidden` helper, responsive gutters, and reduced-motion handling |
| `src/app.css` | App components: top bar, mode switch, upload area, buttons, verdict sheet, probability bars, stats, results table, Grad-CAM pair, and small-screen layouts |

To restyle the app, change values in `tokens.css` first.

## File Map

| Path | Purpose |
| --- | --- |
| `index.html` | HTML shell, page title and description, Google Fonts links |
| `src/main.jsx` | Mounts `<App />` in `React.StrictMode` |
| `src/App.jsx` | The whole UI: state, API calls (`postForm`), CSV export (`toCsv`), and the components `SingleResult`, `BatchResult`, `GradcamPair`, `Bar`, `UploadHint`, `Placeholder`, and `LoadingPlate` |
| `src/app.css`, `src/base.css`, `src/tokens.css` | Styles (see above) |
| `vite.config.js` | Dev server port and `/api` proxy |
| `package.json` | Scripts `dev`, `start`, `build`, `preview`; dependencies `react` and `react-dom`; dev dependency `vite` |

There is no `@vitejs/plugin-react`. Vite's built-in esbuild compiles the JSX,
which is why `App.jsx` and `main.jsx` import React explicitly. Without React
Fast Refresh, edits trigger a full page reload.

## Interface

- **Consumes.** `GET /api/health`, `GET /api/model-info`, `POST /api/predict`
  (form key `file`), `POST /api/predict_batch` (form key `files`), and
  `POST /api/gradcam` (form key `file`).
- **Exports.** No public interface. `src/App.jsx` default-exports `App` for
  use by `src/main.jsx` only.

## Invariants

- Every API call goes through `API_BASE = "/api"`. Do not hard-code
  `http://localhost:5000`. That would break the built setup, where Flask
  serves the app and the API from one origin.
- The app reads the JSON field names that `app.py` returns (`prediction`,
  `confidence`, `damaged_prob`, `undamaged_prob`, `image_data`,
  `original_image`, `gradcam_image`, `results`, `skipped`, `summary`). If you
  rename a field in `app.py`, update `src/App.jsx` to match.
- A prediction counts as damaged when its label starts with "damaged",
  ignoring case (`isDamagedLabel`).
- Amber (`--color-damaged`) marks only the damaged state, and the white fill
  only the primary action. Do not use either for decoration.
- Every object URL made for an image preview is revoked when it is replaced,
  on reset, and when the app unmounts.

## Side Effects

- The app's own code sends requests only to `/api/*`. Uploaded images go only
  to the QuakeSight backend. The app has no analytics.
- `index.html` loads fonts from `fonts.googleapis.com` and `fonts.gstatic.com`.
- **Download CSV** creates a file through a temporary link.

## Verification

The frontend has no automated tests. `npm run build` confirms that the app
compiles:

```bash
npm run build
```

Then start the backend and run through the features above in a browser. The
API tests run from the project root with `python -m pytest -q`.
