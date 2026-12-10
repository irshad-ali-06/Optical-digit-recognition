"use strict";

/**
 * Frontend controller for the Visual Intelligence-Based Handwritten Character
 * Classification System (Upload-only OCR & Document Processing dashboard).
 */
document.addEventListener("DOMContentLoaded", () => {
  const ALLOWED_EXTENSIONS = [".png", ".jpg", ".jpeg"];
  const ALLOWED_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/jpg"]);
  const MAX_FILE_BYTES = 10 * 1024 * 1024; // 10 MB

  // Header & Model Status Elements
  const modelStatusBadge = document.getElementById("modelStatusBadge");
  const modelStatusDot = document.getElementById("modelStatusDot");
  const modelStatusText = document.getElementById("modelStatusText");
  const reloadModelBtn = document.getElementById("reloadModelBtn");
  const reloadModelIcon = document.getElementById("reloadModelIcon");
  const missingModelBanner = document.getElementById("missingModelBanner");

  // Upload Controls
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const browseFileBtn = document.getElementById("browseFileBtn");
  const noFilePlaceholder = document.getElementById("noFilePlaceholder");
  const filePreviewDetails = document.getElementById("filePreviewDetails");
  const uploadPreviewImg = document.getElementById("uploadPreviewImg");
  const fileNameText = document.getElementById("fileNameText");
  const fileSizeText = document.getElementById("fileSizeText");
  const fileDimensionsText = document.getElementById("fileDimensionsText");
  const classifyBtn = document.getElementById("classifyBtn");
  const classifySpinner = document.getElementById("classifySpinner");
  const classifyBtnText = document.getElementById("classifyBtnText");
  const resetBtn = document.getElementById("resetBtn");

  // Error Alert
  const errorAlert = document.getElementById("errorAlert");
  const errorAlertMessage = document.getElementById("errorAlertMessage");
  const dismissErrorBtn = document.getElementById("dismissErrorBtn");

  // Visual Inspector & Prediction Output
  const inspectorOriginalImg = document.getElementById("inspectorOriginalImg");
  const inspectorOriginalPlaceholder = document.getElementById("inspectorOriginalPlaceholder");
  const inspectorOriginalMeta = document.getElementById("inspectorOriginalMeta");
  const inspectorProcessedImg = document.getElementById("inspectorProcessedImg");
  const inspectorProcessedPlaceholder = document.getElementById("inspectorProcessedPlaceholder");
  const primaryResultCard = document.getElementById("primaryResultCard");
  const predictedDigitDisplay = document.getElementById("predictedDigitDisplay");
  const predictionSummaryText = document.getElementById("predictionSummaryText");
  const confidenceBadge = document.getElementById("confidenceBadge");
  const latencyBadge = document.getElementById("latencyBadge");
  const resultFilenameBadge = document.getElementById("resultFilenameBadge");
  const probabilityBarsContainer = document.getElementById("probabilityBarsContainer");

  // Document Processing Log
  const logCountBadge = document.getElementById("logCountBadge");
  const exportCsvBtn = document.getElementById("exportCsvBtn");
  const clearLogBtn = document.getElementById("clearLogBtn");
  const logTableBody = document.getElementById("logTableBody");
  const emptyLogRow = document.getElementById("emptyLogRow");

  // Application State
  let selectedFile = null;
  let activePreviewUrl = null;
  let isPredicting = false;
  let sessionLogs = [];
  let probabilityRowRefs = [];

  // ---------------------------------------------------------------------------
  // Utility Helpers
  // ---------------------------------------------------------------------------

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function hasAllowedExtension(filename) {
    const lower = filename.toLowerCase();
    return ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext));
  }

  function formatTimestamp(date) {
    const pad = (n) => String(n).padStart(2, "0");
    return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(
      date.getHours()
    )}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
  }

  function showError(message) {
    errorAlertMessage.textContent = message;
    errorAlert.classList.remove("hidden");
  }

  function clearError() {
    errorAlertMessage.textContent = "";
    errorAlert.classList.add("hidden");
  }

  function revokeActivePreviewUrl() {
    if (activePreviewUrl) {
      URL.revokeObjectURL(activePreviewUrl);
      activePreviewUrl = null;
    }
  }

  // ---------------------------------------------------------------------------
  // Model Status Management
  // ---------------------------------------------------------------------------

  function updateModelStatusUI(isLoaded) {
    if (isLoaded) {
      modelStatusBadge.className =
        "inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold border bg-emerald-50 text-emerald-800 border-emerald-200";
      modelStatusDot.className = "h-2 w-2 rounded-full bg-emerald-500";
      modelStatusText.textContent = "Model Loaded";
      missingModelBanner.classList.add("hidden");
    } else {
      modelStatusBadge.className =
        "inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold border bg-amber-50 text-amber-800 border-amber-200";
      modelStatusDot.className = "h-2 w-2 rounded-full bg-amber-500";
      modelStatusText.textContent = "Model Missing • Waiting for mnist_model.keras";
      missingModelBanner.classList.remove("hidden");
    }
  }

  async function fetchModelStatus() {
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) return;
      const data = await response.json();
      updateModelStatusUI(Boolean(data.model_loaded));
    } catch (_err) {
      // Keep non-intrusive standby badge if server status cannot be reached
      updateModelStatusUI(false);
    }
  }

  async function reloadModel() {
    reloadModelBtn.disabled = true;
    reloadModelIcon.classList.add("animate-spin");
    clearError();

    try {
      const response = await fetch("/api/reload-model", {
        method: "POST",
        headers: { Accept: "application/json" },
      });
      const data = await response.json();
      const loaded = Boolean(data.model_loaded);
      updateModelStatusUI(loaded);

      if (!loaded && data.message) {
        showError(data.message);
      }
    } catch (_err) {
      showError("Unable to reach server while attempting to reload the model.");
    } finally {
      reloadModelBtn.disabled = false;
      reloadModelIcon.classList.remove("animate-spin");
    }
  }

  // ---------------------------------------------------------------------------
  // Probability Distribution Bars (0-9)
  // ---------------------------------------------------------------------------

  function initProbabilityBars() {
    probabilityBarsContainer.innerHTML = "";
    probabilityRowRefs = [];

    for (let digit = 0; digit <= 9; digit += 1) {
      const row = document.createElement("div");
      row.className =
        "flex items-center gap-3 px-2.5 py-1.5 rounded-lg border border-transparent transition-colors";

      const labelWrap = document.createElement("div");
      labelWrap.className = "w-14 shrink-0 flex items-center gap-1.5";

      const digitSpan = document.createElement("span");
      digitSpan.className =
        "w-5 h-5 rounded-md bg-slate-100 text-slate-700 text-xs font-bold flex items-center justify-center tabular-nums";
      digitSpan.textContent = String(digit);

      const winnerTag = document.createElement("span");
      winnerTag.className =
        "hidden text-[10px] font-bold uppercase tracking-wide text-indigo-700";
      winnerTag.textContent = "Top";

      labelWrap.appendChild(digitSpan);
      labelWrap.appendChild(winnerTag);

      const track = document.createElement("div");
      track.className =
        "flex-1 h-2.5 rounded-full bg-slate-100 overflow-hidden";
      track.setAttribute("role", "progressbar");
      track.setAttribute("aria-label", `Digit ${digit} probability`);
      track.setAttribute("aria-valuemin", "0");
      track.setAttribute("aria-valuemax", "100");
      track.setAttribute("aria-valuenow", "0");

      const fill = document.createElement("div");
      fill.className = "prob-bar-fill h-full rounded-full bg-slate-300";
      fill.style.width = "0%";
      track.appendChild(fill);

      const pctSpan = document.createElement("span");
      pctSpan.className =
        "w-16 shrink-0 text-right text-xs font-mono-code tabular-nums text-slate-500";
      pctSpan.textContent = "0.00%";

      row.appendChild(labelWrap);
      row.appendChild(track);
      row.appendChild(pctSpan);
      probabilityBarsContainer.appendChild(row);

      probabilityRowRefs.push({
        row,
        digitSpan,
        winnerTag,
        track,
        fill,
        pctSpan,
      });
    }
  }

  function updateProbabilityBars(probabilities, predictedDigit) {
    for (let digit = 0; digit <= 9; digit += 1) {
      const ref = probabilityRowRefs[digit];
      const rawPct = Array.isArray(probabilities) ? Number(probabilities[digit] ?? 0) : 0;
      const pct = Math.max(0, Math.min(100, rawPct));
      const isWinner = digit === predictedDigit;

      ref.fill.style.width = `${pct.toFixed(2)}%`;
      ref.track.setAttribute("aria-valuenow", pct.toFixed(2));
      ref.pctSpan.textContent = `${pct.toFixed(2)}%`;

      if (isWinner) {
        ref.row.className =
          "flex items-center gap-3 px-2.5 py-1.5 rounded-lg border border-indigo-200 bg-indigo-50/70 transition-colors";
        ref.digitSpan.className =
          "w-5 h-5 rounded-md bg-indigo-600 text-white text-xs font-bold flex items-center justify-center tabular-nums";
        ref.winnerTag.classList.remove("hidden");
        ref.fill.className = "prob-bar-fill h-full rounded-full bg-indigo-600";
        ref.pctSpan.className =
          "w-16 shrink-0 text-right text-xs font-mono-code font-bold tabular-nums text-indigo-700";
      } else {
        ref.row.className =
          "flex items-center gap-3 px-2.5 py-1.5 rounded-lg border border-transparent transition-colors";
        ref.digitSpan.className =
          "w-5 h-5 rounded-md bg-slate-100 text-slate-700 text-xs font-bold flex items-center justify-center tabular-nums";
        ref.winnerTag.classList.add("hidden");
        ref.fill.className =
          pct >= 5
            ? "prob-bar-fill h-full rounded-full bg-slate-400"
            : "prob-bar-fill h-full rounded-full bg-slate-300";
        ref.pctSpan.className =
          "w-16 shrink-0 text-right text-xs font-mono-code tabular-nums text-slate-500";
      }
    }
  }

  function resetProbabilityBars() {
    updateProbabilityBars(new Array(10).fill(0), -1);
  }

  // ---------------------------------------------------------------------------
  // File Selection & Previews
  // ---------------------------------------------------------------------------

  function clearClassificationOutput() {
    inspectorProcessedImg.removeAttribute("src");
    inspectorProcessedImg.classList.add("hidden");
    inspectorProcessedPlaceholder.classList.remove("hidden");

    predictedDigitDisplay.textContent = "—";
    predictedDigitDisplay.className =
      "text-5xl font-extrabold tracking-tight tabular-nums text-slate-300";
    predictionSummaryText.textContent = selectedFile
      ? "Ready to classify selected digit image"
      : "Upload an image and click Classify";

    confidenceBadge.textContent = "Confidence: —";
    confidenceBadge.className =
      "inline-flex items-center px-3 py-1 rounded-full text-xs font-bold bg-slate-200 text-slate-600 tabular-nums";
    latencyBadge.textContent = "Time: —";
    resultFilenameBadge.textContent = "";
    resultFilenameBadge.classList.add("hidden");

    resetProbabilityBars();
  }

  function handleSelectedFile(file) {
    clearError();

    if (!file) return;

    if (!hasAllowedExtension(file.name)) {
      showError(
        `Unsupported file "${file.name}". Please select a .png, .jpg, or .jpeg image.`
      );
      return;
    }

    if (file.type && !ALLOWED_MIME_TYPES.has(file.type.toLowerCase())) {
      showError(
        `Unsupported file type (${file.type}). Please select a PNG or JPEG image.`
      );
      return;
    }

    if (file.size <= 0) {
      showError("The selected file is empty. Please choose a valid image.");
      return;
    }

    if (file.size > MAX_FILE_BYTES) {
      showError(
        `File size (${formatBytes(file.size)}) exceeds the 10 MB upload limit.`
      );
      return;
    }

    revokeActivePreviewUrl();
    selectedFile = file;
    activePreviewUrl = URL.createObjectURL(file);

    fileNameText.textContent = file.name;
    fileNameText.title = file.name;
    fileSizeText.textContent = formatBytes(file.size);
    fileDimensionsText.textContent = "Reading dimensions...";

    uploadPreviewImg.onload = () => {
      const dims = `${uploadPreviewImg.naturalWidth} × ${uploadPreviewImg.naturalHeight} px`;
      fileDimensionsText.textContent = dims;
      inspectorOriginalMeta.textContent = dims;
    };
    uploadPreviewImg.onerror = () => {
      showError("Could not render image preview. Please check that the file is a valid image.");
      resetWorkspace();
    };
    uploadPreviewImg.src = activePreviewUrl;

    noFilePlaceholder.classList.add("hidden");
    filePreviewDetails.classList.remove("hidden");

    // Populate left side of Visual Preprocessing Inspector immediately
    inspectorOriginalImg.src = activePreviewUrl;
    inspectorOriginalImg.classList.remove("hidden");
    inspectorOriginalPlaceholder.classList.add("hidden");

    classifyBtn.disabled = false;
    clearClassificationOutput();
  }

  function resetWorkspace() {
    clearError();
    revokeActivePreviewUrl();
    selectedFile = null;
    fileInput.value = "";

    uploadPreviewImg.removeAttribute("src");
    filePreviewDetails.classList.add("hidden");
    noFilePlaceholder.classList.remove("hidden");

    inspectorOriginalImg.removeAttribute("src");
    inspectorOriginalImg.classList.add("hidden");
    inspectorOriginalPlaceholder.classList.remove("hidden");
    inspectorOriginalMeta.textContent = "Raw input";

    classifyBtn.disabled = true;
    clearClassificationOutput();
  }

  // ---------------------------------------------------------------------------
  // Prediction Request
  // ---------------------------------------------------------------------------

  function setPredictingState(loading) {
    isPredicting = loading;
    classifyBtn.disabled = loading || !selectedFile;
    resetBtn.disabled = loading;

    if (loading) {
      classifySpinner.classList.remove("hidden");
      classifyBtnText.textContent = "Classifying...";
    } else {
      classifySpinner.classList.add("hidden");
      classifyBtnText.textContent = "Classify Handwritten Digit";
    }
  }

  function renderPredictionResult(data) {
    // Show 28x28 processed MNIST image
    inspectorProcessedImg.src = data.processed_image;
    inspectorProcessedImg.classList.remove("hidden");
    inspectorProcessedPlaceholder.classList.add("hidden");

    // Trigger subtle entrance animation on primary card
    primaryResultCard.classList.remove("result-animate");
    void primaryResultCard.offsetWidth;
    primaryResultCard.classList.add("result-animate");

    const digit = Number(data.predicted_digit);
    const confidence = Number(data.confidence);
    const elapsedMs = Number(data.processing_time_ms);

    predictedDigitDisplay.textContent = String(digit);
    predictedDigitDisplay.className =
      "text-5xl font-extrabold tracking-tight tabular-nums text-indigo-600";
    predictionSummaryText.textContent = `Classified as handwritten digit "${digit}"`;

    if (confidence >= 90) {
      confidenceBadge.className =
        "inline-flex items-center px-3 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-800 border border-emerald-200 tabular-nums";
    } else if (confidence >= 70) {
      confidenceBadge.className =
        "inline-flex items-center px-3 py-1 rounded-full text-xs font-bold bg-indigo-100 text-indigo-800 border border-indigo-200 tabular-nums";
    } else {
      confidenceBadge.className =
        "inline-flex items-center px-3 py-1 rounded-full text-xs font-bold bg-amber-100 text-amber-800 border border-amber-200 tabular-nums";
    }
    confidenceBadge.textContent = `${confidence.toFixed(2)}% Confidence`;
    latencyBadge.textContent = `Time: ${elapsedMs} ms`;

    resultFilenameBadge.textContent = data.filename || "uploaded_digit";
    resultFilenameBadge.classList.remove("hidden");

    updateProbabilityBars(data.probabilities, digit);
  }

  async function classifyDigit() {
    if (!selectedFile || isPredicting) return;

    clearError();
    setPredictingState(true);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      const payload = await response.json();

      if (!response.ok) {
        if (response.status === 503) {
          updateModelStatusUI(false);
        }
        showError(payload.error || "Classification failed. Please try again.");
        return;
      }

      renderPredictionResult(payload);
      appendLogRecord(payload);
    } catch (_err) {
      showError(
        "Network error while contacting the classification server. Ensure Flask is running."
      );
    } finally {
      setPredictingState(false);
    }
  }

  // ---------------------------------------------------------------------------
  // Document Processing Log & CSV Export
  // ---------------------------------------------------------------------------

  function updateLogControls() {
    const count = sessionLogs.length;
    logCountBadge.textContent = `${count} ${count === 1 ? "record" : "records"}`;
    exportCsvBtn.disabled = count === 0;
    clearLogBtn.disabled = count === 0;
  }

  function appendLogRecord(predictionData) {
    const record = {
      id: sessionLogs.length + 1,
      timestamp: formatTimestamp(new Date()),
      filename: predictionData.filename || selectedFile?.name || "digit.png",
      predictedDigit: Number(predictionData.predicted_digit),
      confidence: Number(predictionData.confidence).toFixed(2),
      processingTimeMs: Number(predictionData.processing_time_ms),
    };

    sessionLogs.push(record);
    emptyLogRow.classList.add("hidden");

    const tr = document.createElement("tr");
    tr.className = "hover:bg-slate-50/80 transition-colors";

    const tdId = document.createElement("td");
    tdId.className = "px-5 py-3 text-xs font-mono-code text-slate-500 tabular-nums";
    tdId.textContent = String(record.id);

    const tdTime = document.createElement("td");
    tdTime.className = "px-5 py-3 text-xs font-mono-code text-slate-600 whitespace-nowrap";
    tdTime.textContent = record.timestamp;

    const tdFile = document.createElement("td");
    tdFile.className = "px-5 py-3 text-xs font-medium text-slate-800 max-w-[240px] truncate";
    tdFile.textContent = record.filename;
    tdFile.title = record.filename;

    const tdDigit = document.createElement("td");
    tdDigit.className = "px-5 py-3";
    const digitPill = document.createElement("span");
    digitPill.className =
      "inline-flex items-center justify-center h-6 w-6 rounded-md bg-indigo-50 text-indigo-700 border border-indigo-200 text-xs font-bold tabular-nums";
    digitPill.textContent = String(record.predictedDigit);
    tdDigit.appendChild(digitPill);

    const tdConf = document.createElement("td");
    tdConf.className = "px-5 py-3 text-xs font-mono-code font-semibold text-slate-700 tabular-nums";
    tdConf.textContent = `${record.confidence}%`;

    const tdLatency = document.createElement("td");
    tdLatency.className = "px-5 py-3 text-xs font-mono-code text-slate-500 tabular-nums";
    tdLatency.textContent = `${record.processingTimeMs} ms`;

    tr.appendChild(tdId);
    tr.appendChild(tdTime);
    tr.appendChild(tdFile);
    tr.appendChild(tdDigit);
    tr.appendChild(tdConf);
    tr.appendChild(tdLatency);

    // Prepend newest classification at top of table while keeping chronological # IDs
    logTableBody.insertBefore(tr, logTableBody.firstChild);
    updateLogControls();
  }

  function clearSessionLog() {
    sessionLogs = [];
    while (logTableBody.firstChild) {
      logTableBody.removeChild(logTableBody.firstChild);
    }
    emptyLogRow.classList.remove("hidden");
    logTableBody.appendChild(emptyLogRow);
    updateLogControls();
  }

  function escapeCsvCell(value) {
    const str = String(value ?? "");
    // Guard spreadsheet formula triggers and RFC-4180 quote special characters
    const safe = /^[=+\-@\t\r]/.test(str) ? `'${str}` : str;
    if (/[",\n\r]/.test(safe)) {
      return `"${safe.replace(/"/g, '""')}"`;
    }
    return safe;
  }

  function exportLogToCsv() {
    if (sessionLogs.length === 0) return;

    const headers = [
      "#",
      "Timestamp",
      "File Name",
      "Predicted Digit",
      "Confidence (%)",
      "Processing Time (ms)",
    ];

    const rows = sessionLogs.map((entry) =>
      [
        entry.id,
        entry.timestamp,
        entry.filename,
        entry.predictedDigit,
        entry.confidence,
        entry.processingTimeMs,
      ]
        .map(escapeCsvCell)
        .join(",")
    );

    const csvContent = [headers.join(","), ...rows].join("\r\n");
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const downloadUrl = URL.createObjectURL(blob);

    const link = document.createElement("a");
    link.href = downloadUrl;
    link.download = "ocr_digit_results.csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(downloadUrl);
  }

  // ---------------------------------------------------------------------------
  // Event Listeners
  // ---------------------------------------------------------------------------

  reloadModelBtn.addEventListener("click", reloadModel);
  dismissErrorBtn.addEventListener("click", clearError);

  browseFileBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    fileInput.click();
  });

  dropZone.addEventListener("click", () => {
    fileInput.click();
  });

  dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (file) {
      handleSelectedFile(file);
    }
    fileInput.value = "";
  });

  dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    event.stopPropagation();
    dropZone.classList.add("drag-active");
  });

  dropZone.addEventListener("dragleave", (event) => {
    event.preventDefault();
    event.stopPropagation();
    if (!dropZone.contains(event.relatedTarget)) {
      dropZone.classList.remove("drag-active");
    }
  });

  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    event.stopPropagation();
    dropZone.classList.remove("drag-active");
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      handleSelectedFile(file);
    }
  });

  classifyBtn.addEventListener("click", classifyDigit);
  resetBtn.addEventListener("click", resetWorkspace);
  exportCsvBtn.addEventListener("click", exportLogToCsv);
  clearLogBtn.addEventListener("click", clearSessionLog);

  // Initialize UI on load
  initProbabilityBars();
  updateLogControls();
  fetchModelStatus();
});
