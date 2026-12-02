import React, { useCallback, useEffect, useRef, useState } from "react";
import "./app.css";

const API_BASE = "/api";
const ACCEPT = ".jpg,.jpeg,.png,.bmp,.webp,.tif,.tiff,image/*";
const OFFLINE_MESSAGE = "The backend is not reachable. Start it with `python app.py` (it listens on port 5000).";

const isDamagedLabel = (prediction = "") => prediction.toLowerCase().startsWith("damaged");
const pct = (value) => `${Number(value ?? 0).toFixed(2)}%`;

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** POST a form to the API and return its JSON, throwing the server's own error message. */
async function postForm(path, formData) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, { method: "POST", body: formData });
  } catch {
    throw new Error(OFFLINE_MESSAGE);
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `The request failed (HTTP ${response.status}).`);
  }
  return data;
}

function toCsv(rows) {
  const header = ["filename", "prediction", "confidence_pct", "damaged_pct", "undamaged_pct"];
  const escape = (value) => `"${String(value).replace(/"/g, '""')}"`;
  const lines = rows.map((r) =>
    [r.filename, r.prediction, r.confidence, r.damaged_prob, r.undamaged_prob].map(escape).join(",")
  );
  return [header.join(","), ...lines].join("\r\n");
}

export default function App() {
  const fileInputRef = useRef(null);
  const [mode, setMode] = useState("single");
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [batchFiles, setBatchFiles] = useState([]);
  const [batchResults, setBatchResults] = useState([]);
  const [batchSkipped, setBatchSkipped] = useState([]);
  const [batchSummary, setBatchSummary] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const [backend, setBackend] = useState({ state: "checking", device: "" });
  const [modelInfo, setModelInfo] = useState(null);
  const [result, setResult] = useState(null);
  const [showGradcam, setShowGradcam] = useState(false);
  const [gradcamData, setGradcamData] = useState(null);
  const [gradcamLoading, setGradcamLoading] = useState(false);
  const [explainRow, setExplainRow] = useState(null); // { index, loading, data, error }

  // Object URLs are revoked when they are replaced and when the app unmounts.
  const urlsRef = useRef({ preview: "", batch: [] });
  useEffect(() => {
    urlsRef.current.preview = previewUrl;
  }, [previewUrl]);
  useEffect(() => {
    urlsRef.current.batch = batchFiles.map((item) => item.preview);
  }, [batchFiles]);
  useEffect(
    () => () => {
      if (urlsRef.current.preview) URL.revokeObjectURL(urlsRef.current.preview);
      urlsRef.current.batch.forEach((url) => URL.revokeObjectURL(url));
    },
    []
  );

  const clearBatchUrls = useCallback(() => {
    batchFiles.forEach((item) => URL.revokeObjectURL(item.preview));
  }, [batchFiles]);

  const checkHealth = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/health`);
      if (!response.ok) throw new Error("Health check failed");
      const data = await response.json();
      setBackend({ state: "online", device: data.device || "" });
      return true;
    } catch {
      setBackend({ state: "offline", device: "" });
      setError(OFFLINE_MESSAGE);
      return false;
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [healthRes, infoRes] = await Promise.all([
          fetch(`${API_BASE}/health`),
          fetch(`${API_BASE}/model-info`),
        ]);
        if (!healthRes.ok || !infoRes.ok) throw new Error("offline");
        const [healthData, infoData] = await Promise.all([healthRes.json(), infoRes.json()]);
        if (cancelled) return;
        setBackend({ state: "online", device: healthData.device || "" });
        setModelInfo(infoData);
      } catch {
        if (!cancelled) setBackend({ state: "offline", device: "" });
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const processSingleFile = useCallback(
    (file) => {
      if (!file) return;
      if (!file.type.startsWith("image/")) {
        setError(`"${file.name}" is not an image. Upload a JPG, PNG, BMP, WEBP or TIFF file.`);
        return;
      }
      setError("");
      setResult(null);
      setGradcamData(null);
      setShowGradcam(false);
      setSelectedFile(file);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(URL.createObjectURL(file));
    },
    [previewUrl]
  );

  const processBatchFiles = useCallback(
    (files) => {
      if (!files?.length) return;
      const imageFiles = files.filter((file) => file.type.startsWith("image/"));
      if (!imageFiles.length) {
        setError("None of those files are images. Upload JPG, PNG, BMP, WEBP or TIFF files.");
        return;
      }
      const limit = modelInfo?.max_batch;
      if (limit && imageFiles.length > limit) {
        setError(`That is ${imageFiles.length} images; one batch takes at most ${limit}.`);
        return;
      }
      clearBatchUrls();
      const mapped = imageFiles.map((file, index) => ({
        id: `${Date.now()}-${index}-${file.name}`,
        file,
        name: file.name,
        preview: URL.createObjectURL(file),
      }));
      const ignored = files.length - imageFiles.length;
      setError(ignored ? `${ignored} file${ignored === 1 ? " was" : "s were"} not an image and left out.` : "");
      setBatchResults([]);
      setBatchSkipped([]);
      setBatchSummary(null);
      setExplainRow(null);
      setBatchFiles(mapped);
    },
    [clearBatchUrls, modelInfo]
  );

  const onBrowseClick = () => {
    if (isLoading) return;
    fileInputRef.current?.click();
  };

  const onWellKeyDown = (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onBrowseClick();
    }
  };

  const onFileChange = (event) => {
    const files = Array.from(event.target.files || []);
    if (mode === "single") processSingleFile(files[0]);
    else processBatchFiles(files);
    event.target.value = "";
  };

  const onDragOver = (event) => {
    event.preventDefault();
    setIsDragging(true);
  };

  const onDragLeave = (event) => {
    event.preventDefault();
    setIsDragging(false);
  };

  const onDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    if (isLoading) return;
    const files = Array.from(event.dataTransfer.files || []);
    if (mode === "single") processSingleFile(files[0]);
    else processBatchFiles(files);
  };

  const runSingleAnalysis = async () => {
    if (!selectedFile) {
      setError("Upload an image first.");
      return;
    }
    setError("");
    setIsLoading(true);
    setResult(null);
    setGradcamData(null);
    setShowGradcam(false);

    if (!(await checkHealth())) {
      setIsLoading(false);
      return;
    }
    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      setResult(await postForm("/predict", formData));
    } catch (err) {
      setError(err.message);
    } finally {
      setIsLoading(false);
    }
  };

  const runBatchAnalysis = async () => {
    if (!batchFiles.length) {
      setError("Upload one or more images for batch analysis.");
      return;
    }
    setError("");
    setIsLoading(true);
    setBatchResults([]);
    setBatchSkipped([]);
    setBatchSummary(null);
    setExplainRow(null);

    if (!(await checkHealth())) {
      setIsLoading(false);
      return;
    }
    try {
      const formData = new FormData();
      batchFiles.forEach((item) => formData.append("files", item.file));
      const data = await postForm("/predict_batch", formData);
      setBatchResults(data.results || []);
      setBatchSkipped(data.skipped || []);
      setBatchSummary(data.summary || null);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsLoading(false);
    }
  };

  const loadGradcam = async () => {
    if (!selectedFile) return;
    setGradcamLoading(true);
    setError("");
    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      setGradcamData(await postForm("/gradcam", formData));
    } catch (err) {
      setError(`Grad-CAM failed: ${err.message}`);
      setShowGradcam(false);
    } finally {
      setGradcamLoading(false);
    }
  };

  const toggleGradcam = async () => {
    if (showGradcam) {
      setShowGradcam(false);
      return;
    }
    setShowGradcam(true);
    if (!gradcamData) await loadGradcam();
  };

  // Batch rows: explain one result with Grad-CAM, using the file the user uploaded.
  const fileForResult = (index) => {
    const name = batchResults[index]?.filename;
    const sameNameBefore = batchResults.slice(0, index).filter((r) => r.filename === name).length;
    return batchFiles.filter((item) => item.name === name)[sameNameBefore]?.file;
  };

  const toggleExplainRow = async (index) => {
    if (explainRow?.index === index) {
      setExplainRow(null);
      return;
    }
    const file = fileForResult(index);
    if (!file) return;
    setExplainRow({ index, loading: true, data: null, error: "" });
    try {
      const formData = new FormData();
      formData.append("file", file);
      const data = await postForm("/gradcam", formData);
      setExplainRow((prev) => (prev?.index === index ? { index, loading: false, data, error: "" } : prev));
    } catch (err) {
      setExplainRow((prev) => (prev?.index === index ? { index, loading: false, data: null, error: err.message } : prev));
    }
  };

  const downloadCsv = () => {
    const blob = new Blob([toCsv(batchResults)], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `quakesight-batch-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const resetAll = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    clearBatchUrls();
    setSelectedFile(null);
    setPreviewUrl("");
    setBatchFiles([]);
    setBatchResults([]);
    setBatchSkipped([]);
    setBatchSummary(null);
    setExplainRow(null);
    setResult(null);
    setGradcamData(null);
    setShowGradcam(false);
    setGradcamLoading(false);
    setError("");
    setIsLoading(false);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const switchMode = (nextMode) => {
    if (nextMode === mode || isLoading) return;
    resetAll();
    setMode(nextMode);
  };

  const hasInput = mode === "single" ? Boolean(selectedFile) : batchFiles.length > 0;
  const statusText =
    backend.state === "online"
      ? `Model online on ${backend.device || "server"}`
      : backend.state === "offline"
        ? "Backend offline"
        : "Checking backend…";

  return (
    <div className="page">
      <header className="topbar">
        <div className="wrap topbar__row">
          <div className="brand">
            <h1>Building Damage Detection</h1>
            <span className="brand__sub">QuakeSight, a ResNet-18 CNN binary classifier</span>
          </div>
          <p className="status" data-state={backend.state} role="status">
            {statusText}
          </p>
        </div>
      </header>

      <main className="wrap">
        <div className="toolbar">
          <div className="seg" role="group" aria-label="Analysis mode">
            <button
              type="button"
              className="seg__btn"
              aria-pressed={mode === "single"}
              onClick={() => switchMode("single")}
              disabled={isLoading && mode !== "single"}
            >
              Single image
            </button>
            <button
              type="button"
              className="seg__btn"
              aria-pressed={mode === "batch"}
              onClick={() => switchMode("batch")}
              disabled={isLoading && mode !== "batch"}
            >
              Batch analysis
            </button>
          </div>
          {modelInfo && (
            <p className="label">
              {mode === "single"
                ? "One photo, with a Grad-CAM explanation"
                : `Up to ${modelInfo.max_batch} photos, ${modelInfo.max_upload_mb} MB in all`}
            </p>
          )}
        </div>

        <div className="workspace">
          {/* ---------- input ---------- */}
          <section className="col" aria-labelledby="upload-heading">
            <h2 id="upload-heading">{mode === "single" ? "Image upload" : "Batch upload"}</h2>
            <div
              className="well"
              role="button"
              tabIndex={0}
              aria-label={mode === "single" ? "Choose an image to analyse" : "Choose images to analyse"}
              aria-disabled={isLoading || undefined}
              data-dragging={isDragging}
              onDragOver={onDragOver}
              onDragLeave={onDragLeave}
              onDrop={onDrop}
              onClick={onBrowseClick}
              onKeyDown={onWellKeyDown}
            >
              {mode === "single" ? (
                previewUrl ? (
                  <img src={previewUrl} alt="The uploaded building photo" className="well__preview" />
                ) : (
                  <UploadHint text="Drop an image here" />
                )
              ) : batchFiles.length ? (
                <ul className="thumbs">
                  {batchFiles.map((item) => (
                    <li key={item.id}>
                      <img src={item.preview} alt="" width="104" height="78" />
                      <span title={item.name}>{item.name}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <UploadHint text="Drop several images here" />
              )}
            </div>
            <input
              ref={fileInputRef}
              type="file"
              name="images"
              accept={ACCEPT}
              multiple={mode === "batch"}
              hidden
              onChange={onFileChange}
            />

            <div className="actions">
              <button
                type="button"
                className="btn btn--primary"
                onClick={mode === "single" ? runSingleAnalysis : runBatchAnalysis}
                disabled={!hasInput || isLoading}
                aria-busy={isLoading || undefined}
              >
                {isLoading
                  ? "Processing…"
                  : mode === "single"
                    ? "Run analysis"
                    : `Analyse all ${batchFiles.length || ""}`.trim()}
              </button>
              <button type="button" className="btn btn--secondary" onClick={resetAll} disabled={isLoading}>
                Reset
              </button>
            </div>

            {mode === "single" && selectedFile && (
              <p className="meta">
                {selectedFile.name}, {formatBytes(selectedFile.size)}
              </p>
            )}
            {mode === "batch" && batchFiles.length > 0 && (
              <p className="meta">
                {batchFiles.length} image{batchFiles.length === 1 ? "" : "s"} loaded
              </p>
            )}
            {error && (
              <p className="alert" role="alert">
                {error}
              </p>
            )}

            {modelInfo && (
              <dl className="facts" aria-label="Model">
                <dt>Model</dt>
                <dd>{modelInfo.architecture}</dd>
                <dt>Input</dt>
                <dd>
                  {modelInfo.input_size?.[0]} × {modelInfo.input_size?.[1]} px
                </dd>
                <dt>Explanation</dt>
                <dd>{modelInfo.explainability}</dd>
                {modelInfo.validation_accuracy != null && (
                  <>
                    <dt>Validation accuracy</dt>
                    <dd>
                      {modelInfo.validation_accuracy}%
                      {modelInfo.validation_samples ? ` on ${modelInfo.validation_samples} validation images` : ""}
                    </dd>
                  </>
                )}
              </dl>
            )}
          </section>

          {/* ---------- results ---------- */}
          <section className="col" aria-labelledby="results-heading" aria-live="polite" aria-busy={isLoading}>
            <h2 id="results-heading">Analysis results</h2>
            {isLoading ? (
              <LoadingPlate
                text={
                  mode === "batch"
                    ? `Analysing ${batchFiles.length} image${batchFiles.length === 1 ? "" : "s"}…`
                    : "Running model inference…"
                }
              />
            ) : mode === "single" ? (
              result ? (
                <SingleResult
                  result={result}
                  showGradcam={showGradcam}
                  gradcamLoading={gradcamLoading}
                  gradcamData={gradcamData}
                  toggleGradcam={toggleGradcam}
                />
              ) : (
                <Placeholder offline={backend.state === "offline"} />
              )
            ) : batchSummary ? (
              <BatchResult
                summary={batchSummary}
                results={batchResults}
                skipped={batchSkipped}
                explainRow={explainRow}
                onExplain={toggleExplainRow}
                onDownload={downloadCsv}
              />
            ) : (
              <Placeholder offline={backend.state === "offline"} />
            )}
          </section>
        </div>
      </main>

      <footer className="foot">
        <div className="wrap">
          A decision aid, not a structural survey: have a qualified engineer inspect any building before it is
          re-entered.
        </div>
      </footer>
    </div>
  );
}

function UploadHint({ text }) {
  return (
    <div className="well__hint">
      <strong>{text}</strong>
      <span>or click to browse your files</span>
      <small>JPG, PNG, BMP, WEBP or TIFF</small>
    </div>
  );
}

function Placeholder({ offline }) {
  return (
    <div className="empty">
      <h3>No analysis yet</h3>
      <p>
        {offline
          ? "Start the backend, then upload images and run inference to view results."
          : "Upload images and run inference to view results."}
      </p>
    </div>
  );
}

function LoadingPlate({ text }) {
  return (
    <div className="plate">
      <div className="skeleton" aria-hidden="true">
        <div className="skeleton__block skeleton__block--head pulse" />
        <div className="skeleton__block skeleton__block--figure pulse" />
        <div className="skeleton__block pulse" />
        <div className="skeleton__block pulse" />
      </div>
      <p className="caption">{text}</p>
    </div>
  );
}

function SingleResult({ result, showGradcam, gradcamLoading, gradcamData, toggleGradcam }) {
  const damaged = isDamagedLabel(result.prediction);
  return (
    <article className="plate verdict" data-verdict={damaged ? "damaged" : "undamaged"}>
      <div className="verdict__band" aria-hidden="true" />
      <div className="verdict__body">
        <p className="label">Prediction</p>
        <p className="verdict__class">{result.prediction}</p>
        <p className="verdict__figure">
          <strong>{pct(result.confidence)}</strong>
          <span className="label">confidence</span>
        </p>

        <dl className="bars">
          <Bar label="Damaged probability" value={result.damaged_prob} kind="damaged" />
          <Bar label="Undamaged probability" value={result.undamaged_prob} kind="undamaged" />
        </dl>

        {result.inference_ms != null && <p className="caption">Inference took {result.inference_ms} ms.</p>}

        <div>
          <button
            type="button"
            className="btn btn--secondary"
            onClick={toggleGradcam}
            aria-expanded={showGradcam}
            aria-controls="gradcam-panel"
            aria-busy={gradcamLoading || undefined}
          >
            {showGradcam ? "Hide Grad-CAM" : "Show Grad-CAM"}
          </button>
        </div>

        {showGradcam && (
          <div className="explain" id="gradcam-panel">
            {gradcamLoading ? (
              <p className="caption">Computing Grad-CAM…</p>
            ) : gradcamData ? (
              <GradcamPair data={gradcamData} />
            ) : null}
          </div>
        )}
      </div>
    </article>
  );
}

function GradcamPair({ data }) {
  return (
    <>
      <div className="cam">
        <figure>
          <img src={data.original_image} alt="The photo as the model sees it, 224 by 224 pixels" width="224" height="224" />
          <figcaption>Original image</figcaption>
        </figure>
        <figure>
          <img src={data.gradcam_image} alt="Grad-CAM heatmap laid over the photo" width="224" height="224" />
          <figcaption>Grad-CAM heatmap</figcaption>
        </figure>
      </div>
      <p className="caption">Red zones are where the network looked hardest for this prediction; blue zones mattered least.</p>
    </>
  );
}

function Bar({ label, value, kind }) {
  const safeValue = Math.min(100, Math.max(0, Number(value || 0)));
  return (
    <div>
      <div className="bar__head">
        <dt>{label}</dt>
        <dd>{safeValue.toFixed(2)}%</dd>
      </div>
      <div
        className="bar__track"
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Number(safeValue.toFixed(2))}
      >
        <div className="bar__fill" data-kind={kind} style={{ transform: `scaleX(${safeValue / 100})` }} />
      </div>
    </div>
  );
}

function BatchResult({ summary, results, skipped, explainRow, onExplain, onDownload }) {
  return (
    <>
      <dl className="stats">
        <div>
          <dt>Analysed</dt>
          <dd>{summary.total}</dd>
        </div>
        <div data-kind="damaged">
          <dt>Damaged</dt>
          <dd>{summary.damaged}</dd>
        </div>
        <div>
          <dt>Undamaged</dt>
          <dd>{summary.undamaged}</dd>
        </div>
        <div>
          <dt>Skipped</dt>
          <dd>{summary.skipped ?? skipped.length}</dd>
        </div>
      </dl>

      {results.length > 0 && (
        <>
          <div className="table-head">
            <p className="caption">
              {summary.inference_ms != null ? `Finished in ${summary.inference_ms} ms.` : ""} Damaged rows carry the amber edge.
            </p>
            <button type="button" className="link-btn" onClick={onDownload}>
              Download CSV
            </button>
          </div>
          <div className="table-wrap">
            <table className="results">
              <thead>
                <tr>
                  <th scope="col">Image</th>
                  <th scope="col">Filename</th>
                  <th scope="col">Prediction</th>
                  <th scope="col" className="num">Confidence</th>
                  <th scope="col" className="num">Damaged</th>
                  <th scope="col" className="num">Undamaged</th>
                  <th scope="col">
                    <span className="visually-hidden">Explain</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {results.map((item, idx) => {
                  const damaged = isDamagedLabel(item.prediction);
                  const open = explainRow?.index === idx;
                  return (
                    <React.Fragment key={`${item.filename}-${idx}`}>
                      <tr data-verdict={damaged ? "damaged" : "undamaged"}>
                        <td>
                          <img src={item.image_data} alt="" className="thumb" width="64" height="48" />
                        </td>
                        <td className="name" title={item.filename}>{item.filename}</td>
                        <td className="verdict-cell" data-label="Prediction">
                          {item.prediction}
                        </td>
                        <td className="num" data-label="Confidence">
                          {pct(item.confidence)}
                        </td>
                        <td className="num" data-label="Damaged">
                          {pct(item.damaged_prob)}
                        </td>
                        <td className="num" data-label="Undamaged">
                          {pct(item.undamaged_prob)}
                        </td>
                        <td>
                          <button
                            type="button"
                            className="link-btn"
                            onClick={() => onExplain(idx)}
                            aria-expanded={open}
                            aria-label={`${open ? "Hide" : "Show"} Grad-CAM for ${item.filename}`}
                          >
                            {open ? "Hide" : "Explain"}
                          </button>
                        </td>
                      </tr>
                      {open && (
                        <tr className="expand">
                          <td colSpan={7}>
                            {explainRow.loading ? (
                              <p className="caption">Computing Grad-CAM…</p>
                            ) : explainRow.error ? (
                              <p className="alert" role="alert">
                                Grad-CAM failed: {explainRow.error}
                              </p>
                            ) : explainRow.data ? (
                              <GradcamPair data={explainRow.data} />
                            ) : null}
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}

      {skipped.length > 0 && (
        <div className="col">
          <h3>Skipped files</h3>
          <ul className="skipped">
            {skipped.map((item, idx) => (
              <li key={`${item.filename}-${idx}`}>
                <b>{item.filename}</b>: {item.error}
              </li>
            ))}
          </ul>
        </div>
      )}
    </>
  );
}
