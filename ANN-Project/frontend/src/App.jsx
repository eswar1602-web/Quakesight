import React, { useCallback, useEffect, useRef, useState } from "react";

const API_BASE = "/api";
const COLOR_DAMAGED = "#ff4c1f";
const COLOR_UNDAMAGED = "#4caf76";
const COLOR_GRADCAM = "#f5c518";
const PANEL_BG = "#11131a";
const PANEL_BORDER = "#2a2f3e";

export default function App() {
  const fileInputRef = useRef(null);
  const [mode, setMode] = useState("single");
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [batchFiles, setBatchFiles] = useState([]);
  const [batchResults, setBatchResults] = useState([]);
  const [batchSummary, setBatchSummary] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const [health, setHealth] = useState("");
  const [result, setResult] = useState(null);
  const [displayConfidence, setDisplayConfidence] = useState(0);
  const [showGradcam, setShowGradcam] = useState(false);
  const [gradcamData, setGradcamData] = useState(null);
  const [gradcamLoading, setGradcamLoading] = useState(false);
  const [batchProgress, setBatchProgress] = useState({ current: 0, total: 0 });

  const clearBatchUrls = useCallback(() => {
    batchFiles.forEach((item) => URL.revokeObjectURL(item.preview));
  }, [batchFiles]);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
      clearBatchUrls();
    };
  }, [previewUrl, clearBatchUrls]);

  const checkHealth = async () => {
    try {
      const response = await fetch(`${API_BASE}/health`);
      if (!response.ok) {
        throw new Error("Health check failed");
      }
      const data = await response.json();
      setHealth(data.device ? `Backend: ${data.status} (${data.device})` : "Backend: ok");
      return true;
    } catch (err) {
      setHealth("");
      setError("Flask backend is not reachable. Start server at http://127.0.0.1:5000.");
      return false;
    }
  };

  const processSingleFile = useCallback(
    (file) => {
      if (!file) return;
      if (!file.type.startsWith("image/")) {
        setError("Invalid file type. Please upload an image file.");
        return;
      }

      setError("");
      setResult(null);
      setGradcamData(null);
      setShowGradcam(false);
      setSelectedFile(file);
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
      setPreviewUrl(URL.createObjectURL(file));
    },
    [previewUrl]
  );

  const processBatchFiles = useCallback(
    (files) => {
      if (!files?.length) return;
      const imageFiles = files.filter((file) => file.type.startsWith("image/"));
      if (!imageFiles.length) {
        setError("No image files found. Please upload image/* files only.");
        return;
      }

      clearBatchUrls();
      const mapped = imageFiles.map((file, index) => ({
        id: `${Date.now()}-${index}-${file.name}`,
        file,
        name: file.name,
        preview: URL.createObjectURL(file),
      }));

      setError("");
      setBatchResults([]);
      setBatchSummary(null);
      setBatchFiles(mapped);
    },
    [clearBatchUrls]
  );

  const onBrowseClick = () => {
    if (fileInputRef.current) {
      fileInputRef.current.click();
    }
  };

  const onFileChange = (event) => {
    const files = Array.from(event.target.files || []);
    if (mode === "single") {
      processSingleFile(files[0]);
    } else {
      processBatchFiles(files);
    }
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
    const files = Array.from(event.dataTransfer.files || []);
    if (mode === "single") {
      processSingleFile(files[0]);
    } else {
      processBatchFiles(files);
    }
  };

  const runSingleAnalysis = async () => {
    if (!selectedFile) {
      setError("Please upload an image first.");
      return;
    }

    setError("");
    setIsLoading(true);
    setResult(null);
    setGradcamData(null);
    setShowGradcam(false);

    const isHealthy = await checkHealth();
    if (!isHealthy) {
      setIsLoading(false);
      return;
    }

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      const response = await fetch(`${API_BASE}/predict`, { method: "POST", body: formData });
      if (!response.ok) {
        throw new Error("Prediction request failed");
      }
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError("Analysis failed. Ensure Flask API is running and try again.");
    } finally {
      setIsLoading(false);
    }
  };

  const runBatchAnalysis = async () => {
    if (!batchFiles.length) {
      setError("Please upload one or more images for batch analysis.");
      return;
    }

    setError("");
    setIsLoading(true);
    setBatchResults([]);
    setBatchSummary(null);
    setBatchProgress({ current: 0, total: batchFiles.length });

    const isHealthy = await checkHealth();
    if (!isHealthy) {
      setIsLoading(false);
      return;
    }

    let timerId = 0;
    try {
      const total = batchFiles.length;
      timerId = window.setInterval(() => {
        setBatchProgress((prev) => ({
          total,
          current: Math.min(total - 1, prev.current + 1),
        }));
      }, 350);

      const formData = new FormData();
      batchFiles.forEach((item) => formData.append("files", item.file));
      const response = await fetch(`${API_BASE}/predict_batch`, {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        throw new Error("Batch prediction request failed");
      }
      const data = await response.json();
      setBatchResults(data.results || []);
      setBatchSummary(data.summary || null);
      setBatchProgress({ current: total, total });
    } catch (err) {
      setError("Batch analysis failed. Ensure Flask API is running and try again.");
    } finally {
      if (timerId) window.clearInterval(timerId);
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
      const response = await fetch(`${API_BASE}/gradcam`, { method: "POST", body: formData });
      if (!response.ok) {
        throw new Error("Grad-CAM request failed");
      }
      const data = await response.json();
      setGradcamData(data);
    } catch (err) {
      setError("Grad-CAM failed. Verify backend and try again.");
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
    if (!gradcamData) {
      await loadGradcam();
    }
  };

  const resetAll = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    clearBatchUrls();
    setSelectedFile(null);
    setPreviewUrl("");
    setBatchFiles([]);
    setBatchResults([]);
    setBatchSummary(null);
    setBatchProgress({ current: 0, total: 0 });
    setResult(null);
    setGradcamData(null);
    setShowGradcam(false);
    setGradcamLoading(false);
    setError("");
    setIsLoading(false);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const switchMode = (nextMode) => {
    if (nextMode === mode) return;
    resetAll();
    setMode(nextMode);
  };

  useEffect(() => {
    if (!result) {
      setDisplayConfidence(0);
      return;
    }
    const target = Number(result.confidence ?? 0);
    let rafId = 0;
    let start = 0;
    const duration = 800;
    const tick = (time) => {
      if (!start) start = time;
      const progress = Math.min((time - start) / duration, 1);
      setDisplayConfidence(target * progress);
      if (progress < 1) rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [result]);

  const prediction = result?.prediction || "";
  const isDamaged = prediction.toLowerCase().startsWith("damaged");
  const headlineColor = isDamaged ? COLOR_DAMAGED : COLOR_UNDAMAGED;
  const loadingText =
    mode === "batch" && batchProgress.total
      ? `ANALYSING ${batchProgress.current} OF ${batchProgress.total}...`
      : "RUNNING MODEL INFERENCE...";

  return (
    <div style={styles.page}>
      <style>{spinnerCss}</style>
      <div style={styles.gridOverlay} />
      <div style={styles.container}>
        <header style={styles.header}>
          <p style={styles.kicker}>EARTHQUAKE VISION SYSTEM</p>
          <h1 style={styles.title}>Building Damage Detection</h1>
          <p style={styles.subtitle}>ResNet-18 CNN Binary Classifier</p>
          <div style={styles.modeToggle}>
            <button
              type="button"
              style={{ ...styles.modeButton, ...(mode === "single" ? styles.modeActive : {}) }}
              onClick={() => switchMode("single")}
            >
              SINGLE IMAGE
            </button>
            <button
              type="button"
              style={{ ...styles.modeButton, ...(mode === "batch" ? styles.modeActive : {}) }}
              onClick={() => switchMode("batch")}
            >
              BATCH ANALYSIS
            </button>
          </div>
        </header>

        <div style={styles.layout}>
          <section style={styles.panel}>
            <p style={styles.sectionLabel}>{mode === "single" ? "Image Upload" : "Batch Upload"}</p>
            <div
              style={{ ...styles.uploadZone, ...(isDragging ? styles.uploadZoneDragging : {}) }}
              onDragOver={onDragOver}
              onDragLeave={onDragLeave}
              onDrop={onDrop}
              onClick={onBrowseClick}
            >
              <div style={{ ...styles.corner, ...styles.cornerTopLeft }} />
              <div style={{ ...styles.corner, ...styles.cornerTopRight }} />
              <div style={{ ...styles.corner, ...styles.cornerBottomLeft }} />
              <div style={{ ...styles.corner, ...styles.cornerBottomRight }} />

              {mode === "single" ? (
                previewUrl ? (
                  <img src={previewUrl} alt="Uploaded preview" style={styles.previewImage} />
                ) : (
                  <UploadHint text="DROP IMAGE HERE" subText="or click to browse files" />
                )
              ) : batchFiles.length ? (
                <div style={styles.batchThumbGrid}>
                  {batchFiles.map((item) => (
                    <div key={item.id} style={styles.batchThumbCard}>
                      <img src={item.preview} alt={item.name} style={styles.batchThumbImage} />
                      <p style={styles.batchThumbName}>{item.name}</p>
                    </div>
                  ))}
                </div>
              ) : (
                <UploadHint text="DROP MULTIPLE IMAGES" subText="or click to browse files" />
              )}
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple={mode === "batch"}
              style={styles.hiddenInput}
              onChange={onFileChange}
            />

            <div style={styles.buttonRow}>
              <button
                type="button"
                style={{
                  ...styles.button,
                  ...((mode === "single" ? selectedFile : batchFiles.length) && !isLoading
                    ? styles.buttonPrimary
                    : styles.buttonDisabled),
                }}
                onClick={mode === "single" ? runSingleAnalysis : runBatchAnalysis}
                disabled={mode === "single" ? !selectedFile || isLoading : !batchFiles.length || isLoading}
              >
                {isLoading ? "PROCESSING..." : mode === "single" ? "RUN ANALYSIS" : "ANALYSE ALL"}
              </button>
              <button type="button" style={styles.buttonSecondary} onClick={resetAll}>
                RESET
              </button>
            </div>

            {mode === "single" && selectedFile && <p style={styles.fileName}>FILE: {selectedFile.name}</p>}
            {mode === "batch" && batchFiles.length > 0 && (
              <p style={styles.fileName}>FILES LOADED: {batchFiles.length}</p>
            )}
            {health && <p style={styles.health}>{health.toUpperCase()}</p>}
            {error && <p style={styles.error}>{error}</p>}
          </section>

          <section style={styles.panel}>
            <p style={styles.sectionLabel}>Analysis Results</p>
            <div style={styles.resultBox}>
              {isLoading ? (
                <div style={styles.loaderWrap}>
                  <div className="spin" style={styles.spinner} />
                  <p style={styles.loaderText}>{loadingText}</p>
                </div>
              ) : mode === "single" ? (
                result ? (
                  <div className="result-enter" style={styles.resultContent}>
                    <p style={{ ...styles.prediction, color: headlineColor }}>{result.prediction?.toUpperCase()}</p>
                    <p style={styles.confidenceLabel}>CONFIDENCE SCORE</p>
                    <p style={styles.confidenceValue}>{displayConfidence.toFixed(2)}%</p>
                    <div style={styles.barGroup}>
                      <Bar label="Damaged Probability" value={result.damaged_prob} color={COLOR_DAMAGED} />
                      <Bar label="Undamaged Probability" value={result.undamaged_prob} color={COLOR_UNDAMAGED} />
                    </div>
                    <button type="button" style={styles.gradcamButton} onClick={toggleGradcam}>
                      {showGradcam ? "HIDE GRAD-CAM" : "SHOW GRAD-CAM"}
                    </button>

                    {showGradcam && (
                      <div style={styles.gradcamWrap}>
                        {gradcamLoading ? (
                          <div style={styles.gradcamLoading}>
                            <div className="spin" style={{ ...styles.spinner, width: 30, height: 30 }} />
                            <p style={styles.loaderText}>COMPUTING GRAD-CAM...</p>
                          </div>
                        ) : gradcamData ? (
                          <>
                            <div style={styles.gradcamGrid}>
                              <div style={styles.gradcamCard}>
                                <p style={styles.gradcamCardLabel}>ORIGINAL IMAGE</p>
                                <img
                                  src={gradcamData.original_image}
                                  alt="Original"
                                  style={styles.gradcamImage}
                                />
                              </div>
                              <div style={styles.gradcamCard}>
                                <p style={styles.gradcamCardLabel}>GRAD-CAM HEATMAP</p>
                                <img
                                  src={gradcamData.gradcam_image}
                                  alt="GradCAM"
                                  style={styles.gradcamImage}
                                />
                              </div>
                            </div>
                            <p style={styles.gradcamCaption}>
                              CNN ATTENTION MAP - RED ZONES = HIGH ACTIVATION
                            </p>
                          </>
                        ) : null}
                      </div>
                    )}
                  </div>
                ) : (
                  <Placeholder />
                )
              ) : batchResults.length ? (
                <div style={styles.batchResultsWrap}>
                  {batchSummary && (
                    <div style={styles.summaryBanner}>
                      <span>TOTAL: {batchSummary.total}</span>
                      <span style={{ color: COLOR_DAMAGED }}>DAMAGED: {batchSummary.damaged}</span>
                      <span style={{ color: COLOR_UNDAMAGED }}>UNDAMAGED: {batchSummary.undamaged}</span>
                    </div>
                  )}
                  <div style={styles.tableWrap}>
                    <table style={styles.table}>
                      <thead>
                        <tr>
                          <th style={styles.th}>IMAGE</th>
                          <th style={styles.th}>FILENAME</th>
                          <th style={styles.th}>PREDICTION</th>
                          <th style={styles.th}>CONF.</th>
                          <th style={styles.th}>DAMAGED %</th>
                          <th style={styles.th}>UNDAMAGED %</th>
                        </tr>
                      </thead>
                      <tbody>
                        {batchResults.map((item, idx) => {
                          const rowDamaged = item.prediction?.toLowerCase().startsWith("damaged");
                          return (
                            <tr
                              key={`${item.filename}-${idx}`}
                              style={{
                                background: rowDamaged ? "rgba(255,76,31,0.08)" : "rgba(76,175,118,0.08)",
                              }}
                            >
                              <td style={styles.td}>
                                <img src={item.image_data} alt={item.filename} style={styles.tableThumb} />
                              </td>
                              <td style={styles.td}>{item.filename}</td>
                              <td
                                style={{
                                  ...styles.td,
                                  color: rowDamaged ? COLOR_DAMAGED : COLOR_UNDAMAGED,
                                  fontWeight: 500,
                                }}
                              >
                                {item.prediction}
                              </td>
                              <td style={styles.td}>{Number(item.confidence).toFixed(2)}%</td>
                              <td style={styles.td}>{Number(item.damaged_prob).toFixed(2)}%</td>
                              <td style={styles.td}>{Number(item.undamaged_prob).toFixed(2)}%</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : (
                <Placeholder />
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}

function UploadHint({ text, subText }) {
  return (
    <div style={styles.uploadTextWrap}>
      <p style={styles.uploadMain}>{text}</p>
      <p style={styles.uploadSub}>{subText}</p>
      <p style={styles.uploadHint}>Accepted: image/*</p>
    </div>
  );
}

function Placeholder() {
  return (
    <div style={styles.placeholderWrap}>
      <p style={styles.placeholderTitle}>NO ANALYSIS YET</p>
      <p style={styles.placeholderText}>Upload images and run inference to view results.</p>
    </div>
  );
}

function Bar({ label, value, color }) {
  const safeValue = Math.min(100, Math.max(0, Number(value || 0)));
  return (
    <div style={styles.barRow}>
      <div style={styles.barHeader}>
        <span>{label.toUpperCase()}</span>
        <span>{safeValue.toFixed(2)}%</span>
      </div>
      <div style={styles.barTrack}>
        <div
          style={{
            ...styles.barFill,
            width: `${safeValue}%`,
            background: color,
            boxShadow: `0 0 16px ${color}55`,
          }}
        />
      </div>
    </div>
  );
}

const spinnerCss = `
  .spin {
    animation: spin 1s linear infinite;
  }
  .result-enter {
    animation: resultEnter 0.4s ease-out;
  }
  @keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
  }
  @keyframes resultEnter {
    0% { opacity: 0; transform: translateY(8px); }
    100% { opacity: 1; transform: translateY(0); }
  }
`;

const styles = {
  page: {
    minHeight: "100vh",
    background: "#0a0a0f",
    color: "#f6f7fb",
    fontFamily: "'DM Mono', monospace",
    position: "relative",
    overflow: "hidden",
  },
  gridOverlay: {
    position: "absolute",
    inset: 0,
    backgroundImage:
      "linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px)",
    backgroundSize: "36px 36px",
    pointerEvents: "none",
  },
  container: {
    position: "relative",
    zIndex: 1,
    maxWidth: "1240px",
    margin: "0 auto",
    padding: "28px 20px 32px",
  },
  header: {
    border: `1px solid ${PANEL_BORDER}`,
    background: "rgba(20,22,31,0.8)",
    padding: "18px 20px",
    borderRadius: "4px",
    marginBottom: "16px",
  },
  kicker: { margin: 0, fontSize: "12px", letterSpacing: "0.2em", color: "#9aa4bf" },
  title: {
    margin: "10px 0 4px",
    fontSize: "clamp(24px, 3vw, 36px)",
    letterSpacing: "0.04em",
    textTransform: "uppercase",
    lineHeight: 1.2,
  },
  subtitle: { margin: 0, fontSize: "13px", color: "#c2c9dd", letterSpacing: "0.08em", textTransform: "uppercase" },
  modeToggle: { marginTop: "14px", display: "inline-flex", border: "1px solid #3a4359", borderRadius: "4px", overflow: "hidden" },
  modeButton: {
    border: 0,
    background: "#171b27",
    color: "#9ba7c9",
    fontFamily: "inherit",
    letterSpacing: "0.08em",
    fontSize: "12px",
    padding: "10px 14px",
    cursor: "pointer",
    textTransform: "uppercase",
  },
  modeActive: { background: "#262d40", color: "#ffffff" },
  layout: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(360px, 1fr))", gap: "16px" },
  panel: {
    border: `1px solid ${PANEL_BORDER}`,
    background: PANEL_BG,
    borderRadius: "4px",
    padding: "16px",
    minHeight: "620px",
    display: "flex",
    flexDirection: "column",
  },
  sectionLabel: { margin: "0 0 12px", textTransform: "uppercase", letterSpacing: "0.2em", fontSize: "12px", color: "#93a0c3" },
  uploadZone: {
    position: "relative",
    border: "1px dashed #3c445c",
    borderRadius: "4px",
    background: "rgba(8,10,16,0.9)",
    minHeight: "360px",
    cursor: "pointer",
    transition: "all 0.25s ease",
    overflow: "hidden",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
  },
  uploadZoneDragging: { borderColor: "#6e7eb0", background: "rgba(18,22,36,0.95)" },
  corner: { position: "absolute", width: "20px", height: "20px", borderColor: "#6b7596", borderStyle: "solid", opacity: 0.9 },
  cornerTopLeft: { top: "8px", left: "8px", borderWidth: "2px 0 0 2px" },
  cornerTopRight: { top: "8px", right: "8px", borderWidth: "2px 2px 0 0" },
  cornerBottomLeft: { bottom: "8px", left: "8px", borderWidth: "0 0 2px 2px" },
  cornerBottomRight: { bottom: "8px", right: "8px", borderWidth: "0 2px 2px 0" },
  uploadTextWrap: { textAlign: "center", padding: "12px" },
  uploadMain: { margin: 0, fontSize: "18px", letterSpacing: "0.08em", textTransform: "uppercase" },
  uploadSub: { margin: "10px 0 0", color: "#c2c9dd", fontSize: "14px" },
  uploadHint: { margin: "8px 0 0", color: "#8f9ab8", fontSize: "12px", letterSpacing: "0.08em", textTransform: "uppercase" },
  previewImage: { width: "100%", height: "100%", objectFit: "cover" },
  batchThumbGrid: { width: "100%", display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(120px, 1fr))", gap: "10px", padding: "10px", maxHeight: "360px", overflowY: "auto" },
  batchThumbCard: { border: "1px solid #353d53", borderRadius: "4px", overflow: "hidden", background: "#0f1320" },
  batchThumbImage: { width: "100%", height: "90px", objectFit: "cover", display: "block" },
  batchThumbName: { margin: 0, padding: "6px", fontSize: "10px", color: "#b8c3e4", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" },
  hiddenInput: { display: "none" },
  buttonRow: { marginTop: "14px", display: "flex", gap: "10px" },
  button: {
    flex: 1,
    height: "42px",
    borderRadius: "4px",
    border: "1px solid transparent",
    fontFamily: "inherit",
    fontSize: "13px",
    letterSpacing: "0.08em",
    textTransform: "uppercase",
    cursor: "pointer",
  },
  buttonPrimary: { background: COLOR_DAMAGED, color: "#fff", borderColor: COLOR_DAMAGED },
  buttonDisabled: { background: "#2b2f3f", color: "#7f879f", borderColor: "#3d4357", cursor: "not-allowed" },
  buttonSecondary: {
    width: "120px",
    borderRadius: "4px",
    border: "1px solid #4a526b",
    background: "transparent",
    color: "#dbe1f3",
    fontFamily: "inherit",
    fontSize: "13px",
    letterSpacing: "0.08em",
    textTransform: "uppercase",
    cursor: "pointer",
  },
  fileName: { margin: "10px 0 0", fontSize: "12px", color: "#aeb8d5", textTransform: "uppercase", letterSpacing: "0.06em" },
  health: { margin: "8px 0 0", color: "#96ddb4", fontSize: "12px", letterSpacing: "0.06em" },
  error: { margin: "8px 0 0", color: "#ff8a73", fontSize: "12px", letterSpacing: "0.04em" },
  resultBox: { flex: 1, border: "1px solid #2f3548", borderRadius: "4px", background: "rgba(9,10,15,0.9)", padding: "16px", display: "flex" },
  loaderWrap: { margin: "auto", textAlign: "center" },
  spinner: { width: "44px", height: "44px", border: "3px solid #2d3347", borderTop: `3px solid ${COLOR_DAMAGED}`, borderRadius: "50%", margin: "0 auto 12px" },
  loaderText: { margin: 0, fontSize: "12px", letterSpacing: "0.12em", textTransform: "uppercase", color: "#cad1e8" },
  placeholderWrap: { margin: "auto", textAlign: "center", maxWidth: "320px" },
  placeholderTitle: { margin: 0, textTransform: "uppercase", letterSpacing: "0.12em", color: "#bac2dc" },
  placeholderText: { margin: "10px 0 0", color: "#909aba", fontSize: "14px", lineHeight: 1.5 },
  resultContent: { width: "100%", display: "flex", flexDirection: "column" },
  prediction: { margin: 0, fontSize: "24px", textTransform: "uppercase", letterSpacing: "0.08em" },
  confidenceLabel: { margin: "12px 0 0", fontSize: "12px", letterSpacing: "0.16em", color: "#9ca7c9", textTransform: "uppercase" },
  confidenceValue: { margin: "6px 0 0", fontSize: "44px", fontWeight: 500, lineHeight: 1 },
  barGroup: { marginTop: "20px", display: "flex", flexDirection: "column", gap: "16px" },
  barRow: { display: "flex", flexDirection: "column", gap: "6px" },
  barHeader: { display: "flex", justifyContent: "space-between", fontSize: "12px", letterSpacing: "0.08em", color: "#b4bede" },
  barTrack: { width: "100%", height: "12px", borderRadius: "4px", border: "1px solid #2d3448", background: "#121723", overflow: "hidden" },
  barFill: { height: "100%", borderRadius: "2px", transition: "width 0.9s ease" },
  gradcamButton: {
    marginTop: "18px",
    border: `1px solid ${COLOR_GRADCAM}`,
    background: "transparent",
    color: COLOR_GRADCAM,
    borderRadius: "4px",
    padding: "10px 12px",
    fontFamily: "inherit",
    letterSpacing: "0.08em",
    fontSize: "12px",
    textTransform: "uppercase",
    cursor: "pointer",
    alignSelf: "flex-start",
  },
  gradcamWrap: { marginTop: "12px", borderTop: "1px solid #2c3244", paddingTop: "12px" },
  gradcamLoading: { textAlign: "center", padding: "12px 0" },
  gradcamGrid: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: "10px" },
  gradcamCard: { border: "1px solid #363f57", borderRadius: "4px", background: "#0f1320", padding: "8px" },
  gradcamCardLabel: { margin: "0 0 8px", color: "#b8c3e4", fontSize: "11px", letterSpacing: "0.08em", textTransform: "uppercase" },
  gradcamImage: { width: "100%", borderRadius: "2px", display: "block" },
  gradcamCaption: { margin: "10px 0 0", color: COLOR_GRADCAM, fontSize: "12px", letterSpacing: "0.05em", textTransform: "uppercase" },
  batchResultsWrap: { width: "100%", display: "flex", flexDirection: "column", gap: "10px" },
  summaryBanner: {
    border: "1px solid #3a4258",
    borderRadius: "4px",
    background: "#0f1320",
    padding: "10px",
    display: "flex",
    gap: "16px",
    fontSize: "12px",
    letterSpacing: "0.06em",
    textTransform: "uppercase",
  },
  tableWrap: { overflowX: "auto", border: "1px solid #333a50", borderRadius: "4px" },
  table: { width: "100%", borderCollapse: "collapse", minWidth: "760px" },
  th: { textAlign: "left", fontSize: "11px", color: "#9ba8cd", background: "#121827", padding: "10px", borderBottom: "1px solid #333a50", letterSpacing: "0.08em" },
  td: { padding: "10px", borderBottom: "1px solid #2e3448", fontSize: "12px", color: "#d8def2" },
  tableThumb: { width: "58px", height: "42px", objectFit: "cover", borderRadius: "2px", border: "1px solid #3b445e" },
};
