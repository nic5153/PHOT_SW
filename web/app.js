const state = { frames: [], poller: null, result: null, calibrationResult: null, jobMode: null, liveWcsCount: null, reviewLocked: false, candidates: [] };
const $ = (id) => document.getElementById(id);
const artifactUrl = (path) => path ? `/api/artifact?path=${encodeURIComponent(path)}` : "";
const SCIENCE_PRESETS = {
  exoplanet_transit: {
    label: "Exoplanet transit",
    job: "Exoplanet transit photometry active",
    calibrationJob: "Exoplanet transit calibration active",
    quicklook: "DIFFERENTIAL TRANSIT CURVE",
    photometryButton: "Run Transit Photometry",
    product: "Transit photometry preset",
    finalize: "APPLY REVIEW & REBUILD TRANSIT STACK",
    aperture: [6, 10, 16],
    diagnostics: true,
    batchName: "neon-exoplanet-transit",
  },
  dso: {
    label: "DSO color",
    job: "DSO color calibration active",
    calibrationJob: "DSO color calibration active",
    quicklook: "DSO COLOR PREVIEW",
    photometryButton: "Photometry Disabled for DSO",
    product: "Awaiting reviewed filter stacks",
    finalize: "APPLY REVIEW & BUILD COLOR",
    aperture: [5, 8, 12],
    diagnostics: false,
    batchName: "neon-dso-color",
  },
  variable_star: {
    label: "Variable star photometry",
    job: "Variable star photometry active",
    calibrationJob: "Variable star calibration active",
    quicklook: "DIFFERENTIAL LIGHT CURVE",
    photometryButton: "Run Variable Star Photometry",
    product: "Variable-star photometry preset",
    finalize: "APPLY REVIEW & REBUILD LIGHT-CURVE STACK",
    aperture: [5, 8, 12],
    diagnostics: true,
    batchName: "neon-variable-star",
  },
};

function normalizePreset(value) {
  const aliases = { science: "variable_star", imaging: "dso", exoplanet: "exoplanet_transit", variable: "variable_star" };
  const preset = aliases[value] || value;
  return SCIENCE_PRESETS[preset] ? preset : "variable_star";
}

function setPreviewImage(id, path) {
  if (!path) return;
  const preview = $(id);
  const nextUrl = artifactUrl(path);
  if (preview.getAttribute("src") !== nextUrl) preview.src = nextUrl;
}

async function request(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `Request failed: ${response.status}`);
  return payload;
}

function setChip(id, text, tone = "normal") {
  const chip = $(id);
  chip.textContent = text;
  chip.style.color = tone === "error" ? "var(--danger)" : "var(--teal)";
}

function isArchiveResult(result) {
  return result && Number.isFinite(result.copied_files) && Boolean(result.archive_dir);
}

function classify(type) {
  return state.frames.filter((frame) => frame.frame_type === type);
}

function rememberPaths() {
  localStorage.setItem("neon-root-path", $("root-path").value.trim());
  localStorage.setItem("neon-output-path", $("output-path").value.trim());
  localStorage.setItem("neon-workflow-mode", $("workflow-mode").value);
  localStorage.setItem("neon-detrend-method", $("detrend-method").value);
  localStorage.setItem("neon-detrend-degree", $("detrend-degree").value);
  localStorage.setItem("neon-archive-path", $("archive-path").value.trim());
  localStorage.setItem("neon-archive-on-complete", $("archive-on-complete").checked ? "1" : "0");
}

function currentPreset() {
  const preset = normalizePreset($("workflow-mode").value);
  $("workflow-mode").value = preset;
  return preset;
}

function updateWorkflowMode(applyDefaults = false) {
  const preset = currentPreset();
  const settings = SCIENCE_PRESETS[preset];
  const isDso = preset === "dso";
  document.querySelectorAll(".preset-button").forEach((button) => {
    button.classList.toggle("active", button.dataset.preset === preset);
  });
  $("finalize-review").textContent = settings.finalize;
  if (!state.calibrationResult) $("product-imaging").textContent = settings.product;
  $("photometry-button").textContent = settings.photometryButton;
  $("photometry-button").disabled = isDso;
  $("photometry-button").classList.toggle("disabled", isDso);
  $("batch-export").disabled = isDso;
  $("batch-submit").disabled = isDso;
  $("batch-export").classList.toggle("disabled", isDso);
  $("batch-submit").classList.toggle("disabled", isDso);
  $("scout-panel").classList.toggle("preset-disabled", isDso);
  $("science-source-panel").classList.toggle("preset-disabled", isDso);
  $("measurement-panel").classList.toggle("preset-disabled", isDso);
  $("detrend-method-field").classList.toggle("preset-disabled", preset !== "exoplanet_transit");
  $("detrend-degree-field").classList.toggle("preset-disabled", preset !== "exoplanet_transit");
  $("detrend-method").disabled = isDso;
  $("detrend-degree").disabled = isDso;
  if (isDso) $("product-rms").textContent = "Disabled for DSO color preset";
  if (applyDefaults) {
    $("aperture").value = settings.aperture[0];
    $("annulus-inner").value = settings.aperture[1];
    $("annulus-outer").value = settings.aperture[2];
    $("diagnostics").checked = settings.diagnostics;
    $("batch-name").value = settings.batchName;
  }
  drawQuicklook(state.result?.measurements || []);
}

function renderManifest() {
  const body = $("manifest-body");
  body.innerHTML = "";
  if (!state.frames.length) {
    body.innerHTML = `<tr><td colspan="6" class="empty">No FITS files discovered.</td></tr>`;
    return;
  }
  for (const frame of state.frames) {
    const row = document.createElement("tr");
    const filename = frame.path.split(/[\\/]/).pop();
    row.innerHTML = `
      <td><span class="badge ${frame.frame_type}">${frame.frame_type.toUpperCase()}</span></td>
      <td>${filename}</td>
      <td>${frame.exposure ?? "--"} s</td>
      <td>${frame.filter_name ?? "--"}</td>
      <td>${frame.shape ? `${frame.shape[1]} x ${frame.shape[0]}` : "--"}</td>
      <td>${frame.has_wcs ? "LOCKED" : "PENDING"}</td>`;
    body.appendChild(row);
  }
  $("manifest-total").textContent = `${state.frames.length} frames discovered`;
  $("dark-count").textContent = classify("dark").length;
  $("flat-count").textContent = classify("flat").length;
  $("light-count").textContent = classify("light").length;
  $("wcs-count").textContent = state.frames.filter((frame) => frame.has_wcs).length;
}

function updateWorkflow(logs = []) {
  const latest = [...logs].reverse().find((line) => line.startsWith("Stage ")) || "";
  const match = latest.match(/^Stage 0?(\d)\/05:/);
  const activeStage = match ? Number(match[1]) : 0;
  document.querySelectorAll(".workflow-node").forEach((node) => {
    const stage = Number(node.dataset.stage);
    node.classList.toggle("done", activeStage > stage);
    node.classList.toggle("active", activeStage === stage);
  });
}

async function updateLiveProducts() {
  const outputDir = $("output-path").value.trim();
  if (!outputDir) return;
  const includeManifest = state.calibrationResult ? "0" : "1";
  const live = await request(`/api/live-products?output_dir=${encodeURIComponent(outputDir)}&include_manifest=${includeManifest}`);
  if (live.master_dark) $("product-dark").textContent = live.master_dark;
  if (live.master_flat) $("product-flat").textContent = live.master_flat;
  if (live.calibrated_dir) $("product-calibrated").textContent = `${live.calibrated_dir} // ${live.calibrated_count} WRITTEN`;
  if (live.aligned_dir) $("product-aligned").textContent = `${live.aligned_dir} // ${live.aligned_count} WRITTEN`;
  setPreviewImage("stack-preview", live.aligned_stack_preview);
  setPreviewImage("rms-preview", live.variability_rms_preview);
  if (live.manifest && !state.calibrationResult && state.jobMode !== "calibration") {
    renderCalibrationResult(live.manifest);
  }
  const lights = classify("light");
  if (lights.length && state.liveWcsCount !== live.wcs_ready_count) {
    lights.forEach((frame, index) => frame.has_wcs = index < live.wcs_ready_count);
    state.liveWcsCount = live.wcs_ready_count;
    renderManifest();
  }
}

async function scan() {
  const root = $("root-path").value.trim();
  if (!root) return alert("Enter a FITS root directory first.");
  rememberPaths();
  setChip("scan-state", "Scanning...");
  try {
    const payload = await request("/api/scan", { method: "POST", body: JSON.stringify({ root }) });
    state.frames = payload.frames;
    renderManifest();
    setChip("scan-state", "Manifest ready");
    if (!$("output-path").value.trim()) $("output-path").value = `${root}\\output`;
  } catch (error) {
    setChip("scan-state", "Scan failed", "error");
    alert(error.message);
  }
}

function parseTargets() {
  return $("targets").value
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line, index) => {
      const [label, x, y] = line.split(",").map((value) => value.trim());
      if (!x || !y) throw new Error(`Target line ${index + 1} must use: label, x, y`);
      return { label: label || `TARGET-${index + 1}`, x: Number(x), y: Number(y) };
    });
}

function parseComparisons() {
  return $("comparisons").value
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line, index) => {
      const [label, x, y] = line.split(",").map((value) => value.trim());
      if (!x || !y) throw new Error(`Comparison line ${index + 1} must use: label, x, y`);
      return { label: label || `COMP-${index + 1}`, x: Number(x), y: Number(y) };
    });
}

function appendSelection(textareaId, label, x, y) {
  const textarea = $(textareaId);
  const line = `${label}, ${Number(x).toFixed(2)}, ${Number(y).toFixed(2)}`;
  const existing = textarea.value
    .split("\n")
    .map((item) => item.trim())
    .filter(Boolean);
  const duplicate = existing.some((item) => item === line);
  if (!duplicate) {
    textarea.value = [line, ...existing].join("\n");
  }
}

function findNearestCandidate(x, y) {
  const maxDistance = 25;
  let best = null;
  let bestDistance = Infinity;
  for (const candidate of state.candidates) {
    if (!Number.isFinite(candidate.x) || !Number.isFinite(candidate.y)) continue;
    const dx = x - candidate.x;
    const dy = y - candidate.y;
    const distance = Math.hypot(dx, dy);
    if (distance < bestDistance && distance <= maxDistance) {
      bestDistance = distance;
      best = candidate;
    }
  }
  return best;
}

function setSelectionStatus(message) {
  const status = $("selection-status");
  if (status) status.textContent = message;
}

function pipelinePayload() {
  const targets = parseTargets();
  return {
    darks: classify("dark").map((frame) => frame.path),
    flats: classify("flat").map((frame) => frame.path),
    lights: classify("light").map((frame) => frame.path),
    output_dir: $("output-path").value.trim(),
    targets: targets,
    comparisons: parseComparisons(),
    aperture_radius: Number($("aperture").value),
    annulus_inner: Number($("annulus-inner").value),
    annulus_outer: Number($("annulus-outer").value),
    solve_wcs: $("solve-wcs").checked,
    solve_field_executable: $("solver").value.trim(),
    align_frames: $("align").checked,
    generate_diagnostics: $("diagnostics").checked,
    workflow_mode: currentPreset(),
    detrend_method: $("detrend-method").value,
    detrend_polynomial_degree: Number($("detrend-degree").value),
    save_intermediates: true,
    staging_root: $("root-path").value.trim(),
    archive_dir: $("archive-path").value.trim(),
    archive_on_complete: $("archive-on-complete").checked,
  };
}

function calibrationPayload() {
  return {
    root_path: $("root-path").value.trim(),
    darks: classify("dark").map((frame) => frame.path),
    flats: classify("flat").map((frame) => frame.path),
    lights: classify("light").map((frame) => frame.path),
    output_dir: $("output-path").value.trim(),
    solve_wcs: $("solve-wcs").checked,
    solve_field_executable: $("solver").value.trim(),
    align_frames: $("align").checked,
    workflow_mode: currentPreset(),
    staging_root: $("root-path").value.trim(),
    archive_dir: $("archive-path").value.trim(),
    archive_on_complete: $("archive-on-complete").checked,
  };
}

function slurmPayload() {
  return {
    job_name: $("batch-name").value.trim(),
    time_limit: $("batch-time").value.trim(),
    memory: $("batch-memory").value.trim(),
    cpus: Number($("batch-cpus").value),
    partition: $("batch-partition").value.trim(),
  };
}

async function exportBatch(submit = false) {
  try {
    const config = pipelinePayload();
    if (config.workflow_mode === "dso") throw new Error("DSO color preset does not produce photometry or Slurm photometry jobs.");
    if (!config.darks.length || !config.flats.length || !config.lights.length) throw new Error("Scan a run containing darks, flats, and lights first.");
    if (!config.output_dir) throw new Error("Set an output directory.");
    rememberPaths();
    setChip("batch-chip", submit ? "SUBMITTING" : "EXPORTING");
    $("batch-status").textContent = submit ? "Submitting the generated job through WSL sbatch..." : "Generating WSL-compatible batch artifacts...";
    const path = submit ? "/api/batch/submit" : "/api/batch/export";
    const payload = await request(path, { method: "POST", body: JSON.stringify({ config, slurm: slurmPayload() }) });
    $("batch-preview").textContent = payload.script;
    if (submit) {
      setChip("batch-chip", "SUBMITTED");
      $("batch-status").textContent = `${payload.submission} // ${payload.linux_script_path}`;
    } else {
      setChip("batch-chip", "READY");
      $("batch-status").textContent = `Exported: ${payload.script_path}`;
    }
  } catch (error) {
    setChip("batch-chip", "BATCH ERROR", "error");
    $("batch-status").textContent = error.message;
  }
}

async function runPhotometry() {
  try {
    const config = pipelinePayload();
    if (config.workflow_mode === "dso") throw new Error("DSO color preset does not use photometry. Finalize review to build color products instead.");
    if (!state.calibrationResult) throw new Error("Execute calibration and select a target from the frame first.");
    config.darks = [];
    config.flats = [];
    config.lights = state.calibrationResult.frames.filter((frame) => frame.included !== false).map((frame) => frame.aligned);
    if (!config.lights.length) throw new Error("Keep at least one reviewed frame before running photometry.");
    if (!config.output_dir) throw new Error("Set an output directory.");
    rememberPaths();
    await request("/api/photometry", { method: "POST", body: JSON.stringify(config) });
    state.jobMode = "photometry";
    $("job-title").textContent = SCIENCE_PRESETS[config.workflow_mode].job;
    setChip("job-chip", "RUNNING");
    startPolling();
  } catch (error) {
    alert(error.message);
  }
}

function selectedPhotometryCsv() {
  const value = $("photometry-csv-select").value;
  if (!value) throw new Error("Run photometry and select a photometry CSV first.");
  return value;
}

async function runPeriodogram() {
  try {
    const csv = selectedPhotometryCsv();
    setChip("periodogram-chip", "PERIODOGRAM RUNNING");
    const result = await request("/api/periodogram", {
      method: "POST",
      body: JSON.stringify({
        csv,
        method: $("periodogram-method").value,
      }),
    });
    setPreviewImage("periodogram-image", result.plot);
    const peak = result.periodogram || {};
    $("periodogram-summary").textContent = `Method ${String(result.method).toUpperCase()} // peak period ${Number(peak.peak_period).toPrecision(5)} // peak frequency ${Number(peak.peak_frequency).toPrecision(5)} // DRW tau ${Number(result.drw?.tau).toPrecision(5)}`;
    setChip("periodogram-chip", "PERIODOGRAM READY");
  } catch (error) {
    setChip("periodogram-chip", "ANALYSIS ERROR", "error");
    alert(error.message);
  }
}

async function createAasPlot() {
  try {
    const csv = selectedPhotometryCsv();
    setChip("periodogram-chip", "AAS PLOT RUNNING");
    const result = await request("/api/aas-plot", {
      method: "POST",
      body: JSON.stringify({ csv }),
    });
    setPreviewImage("aas-plot-image", result.png);
    $("aas-plot-summary").textContent = `American Astronomical Society style plot ready // PNG ${result.png} // PDF ${result.pdf} // DRW tau ${Number(result.drw?.tau).toPrecision(5)}`;
    setChip("periodogram-chip", "AAS PLOT READY");
  } catch (error) {
    setChip("periodogram-chip", "AAS ERROR", "error");
    alert(error.message);
  }
}

async function runCalibration() {
  try {
    const config = calibrationPayload();
    if (!config.darks.length || !config.flats.length || !config.lights.length) throw new Error("Stage a run containing darks, flats, and lights first.");
    if (!config.output_dir) throw new Error("Set an output directory.");
    await request("/api/calibrate", { method: "POST", body: JSON.stringify(config) });
    state.jobMode = "calibration";
    state.calibrationResult = null;
    state.reviewLocked = true;
    resetFrameQuality("Calibration is processing. Frame review unlocks after the final quality pass.");
    $("job-title").textContent = SCIENCE_PRESETS[config.workflow_mode].calibrationJob;
    setChip("job-chip", "RUNNING");
    setChip("calibration-chip", "PROCESSING");
    startPolling();
  } catch (error) {
    alert(error.message);
  }
}

async function resumeProducts() {
  try {
    const outputDir = $("output-path").value.trim();
    if (!outputDir) throw new Error("Set the output directory containing the completed aligned products.");
    rememberPaths();
    const payload = calibrationPayload();
    payload.output_dir = outputDir;
    await request("/api/resume", { method: "POST", body: JSON.stringify(payload) });
    state.jobMode = "calibration";
    state.calibrationResult = null;
    state.reviewLocked = true;
    resetFrameQuality("Checkpoint recovery is processing. Frame review unlocks after products are rebuilt.");
    $("job-title").textContent = "Checkpoint recovery active";
    setChip("job-chip", "RUNNING");
    setChip("calibration-chip", "STACKING");
    startPolling();
  } catch (error) {
    alert(error.message);
  }
}

async function stopActiveJob() {
  try {
    const result = await request("/api/stop", { method: "POST", body: "{}" });
    if (!result.accepted) throw new Error("There is no active job to stop.");
    $("job-title").textContent = "Stopping at the next checkpoint";
    setChip("job-chip", "STOPPING");
    startPolling();
  } catch (error) {
    alert(error.message);
  }
}

async function syncArchive() {
  try {
    const sourceDir = $("root-path").value.trim() || $("output-path").value.trim();
    const archiveDir = $("archive-path").value.trim();
    if (!sourceDir) throw new Error("Set the C: staging root or output directory first.");
    if (!archiveDir) throw new Error("Set the D: archive destination first.");
    rememberPaths();
    await request("/api/archive", {
      method: "POST",
      body: JSON.stringify({ source_dir: sourceDir, archive_dir: archiveDir }),
    });
    state.jobMode = "archive";
    $("job-title").textContent = "Archive sync active";
    setChip("job-chip", "RUNNING");
    $("product-archive").textContent = `${sourceDir} -> ${archiveDir}`;
    startPolling();
  } catch (error) {
    alert(error.message);
  }
}

async function loadDemo() {
  setChip("scan-state", "Generating demo...");
  try {
    const demo = await request("/api/demo", { method: "POST", body: "{}" });
    $("root-path").value = demo.root;
    $("output-path").value = demo.output_dir;
    $("targets").value = [demo.target, ...(demo.targets || [])]
      .map((star, index) => `${star.label || `TARGET-${index + 1}`}, ${star.x}, ${star.y}`)
      .join("\n");
    $("comparisons").value = demo.comparisons
      .map((star) => `${star.label}, ${star.x}, ${star.y}`)
      .join("\n");
    await scan();
  } catch (error) {
    setChip("scan-state", "Demo failed", "error");
    alert(error.message);
  }
}

async function loadSampleTest(preset) {
  const settings = SCIENCE_PRESETS[preset];
  setChip("scan-state", `Generating ${settings.label} test...`);
  try {
    const sample = await request("/api/sample", {
      method: "POST",
      body: JSON.stringify({ preset }),
    });
    $("workflow-mode").value = normalizePreset(sample.workflow_mode || preset);
    updateWorkflowMode(true);
    $("root-path").value = sample.root;
    $("output-path").value = sample.output_dir;
    $("targets").value = sample.target
      ? `${sample.target.label || "TARGET-01"}, ${sample.target.x}, ${sample.target.y}`
      : "";
    $("comparisons").value = (sample.comparisons || [])
      .map((star) => `${star.label}, ${star.x}, ${star.y}`)
      .join("\n");
    state.result = null;
    state.calibrationResult = null;
    state.candidates = [];
    renderCandidates([]);
    rememberPaths();
    await scan();
    setChip("scan-state", `${settings.label} test ready`);
    $("job-title").textContent = `${settings.label} sample staged`;
  } catch (error) {
    setChip("scan-state", "Sample failed", "error");
    alert(error.message);
  }
}

async function scanOutputDirectory() {
  const outputDir = $("output-path").value.trim();
  if (!outputDir) return alert("Set the output directory first.");
  rememberPaths();
  setChip("scan-state", "Scanning output...");
  try {
    const live = await request(`/api/live-products?output_dir=${encodeURIComponent(outputDir)}&include_manifest=1`);
    if (live.master_dark) $("product-dark").textContent = live.master_dark;
    if (live.master_flat) $("product-flat").textContent = live.master_flat;
    if (live.calibrated_dir) $("product-calibrated").textContent = `${live.calibrated_dir} // ${live.calibrated_count} WRITTEN`;
    if (live.aligned_dir) $("product-aligned").textContent = `${live.aligned_dir} // ${live.aligned_count} WRITTEN`;
    setPreviewImage("stack-preview", live.aligned_stack_preview);
    setPreviewImage("rms-preview", live.variability_rms_preview);
    if (live.manifest) {
      renderCalibrationResult(live.manifest);
    }
    setChip("scan-state", "Output scan complete");
  } catch (error) {
    setChip("scan-state", "Output scan failed", "error");
    alert(error.message);
  }
}

function startPolling() {
  if (state.poller) clearInterval(state.poller);
  pollJob();
  state.poller = setInterval(pollJob, 650);
}

async function pollJob() {
  try {
    const job = await request("/api/job");
    const percent = Math.round(job.progress * 100);
    $("progress-fill").style.width = `${percent}%`;
    $("progress-label").textContent = `${percent}%`;
    $("logs").textContent = job.logs.join("\n") || "Console initialized. Awaiting dataset.";
    $("logs").scrollTop = $("logs").scrollHeight;
    updateWorkflow(job.logs);
    if (job.status === "running") await updateLiveProducts();
    setChip("job-chip", job.status.toUpperCase(), job.status === "error" ? "error" : "normal");
    if (job.status === "complete") {
      clearInterval(state.poller);
      state.poller = null;
      state.result = job.result;
      if (state.jobMode === "archive" || isArchiveResult(job.result)) {
        $("job-title").textContent = "Archive sync complete";
        renderArchiveResult(job.result);
      } else if (state.jobMode === "calibration" || job.result.aligned_stack) {
        $("job-title").textContent = "Calibration products generated";
        renderCalibrationResult(job.result);
      } else {
        $("job-title").textContent = "Photometry products generated";
        renderResult(job.result);
      }
    } else if (job.status === "error") {
      clearInterval(state.poller);
      state.poller = null;
      $("job-title").textContent = "Pipeline halted";
      alert(job.error);
    }
  } catch (error) {
    console.error(error);
  }
}

function renderCalibrationResult(result) {
  state.calibrationResult = result;
  state.reviewLocked = false;
  setChip("calibration-chip", "READY");
  $("product-dark").textContent = result.master_dark || "pending";
  $("product-flat").textContent = result.master_flat || "pending";
  $("product-calibrated").textContent = result.calibrated_dir || "pending";
  $("product-aligned").textContent = result.aligned_dir || "pending";
  $("product-stack").textContent = result.aligned_stack || "pending";
  const preset = normalizePreset(result.workflow_mode || result.science_preset || currentPreset());
  const isDso = preset === "dso";
  $("product-rms").textContent = isDso ? "Disabled for DSO color preset" : (result.variability_rms || "pending");
  if (result.color_products || result.imaging_products) {
    const imaging = result.color_products || result.imaging_products;
    $("product-imaging").textContent = imaging.lrgb_stack || Object.values(imaging.channel_stacks || {}).join(" // ");
    const imagingPreview = imaging.lrgb_preview || imaging.preview_image;
    if (imagingPreview) {
      setPreviewImage("imaging-preview", imagingPreview);
      $("imaging-preview-panel").classList.add("visible");
    }
  } else {
    $("product-imaging").textContent = isDso ? "Awaiting reviewed filter stacks" : SCIENCE_PRESETS[preset].product;
    $("imaging-preview-panel").classList.remove("visible");
  }
  if (result.archive_summary) renderArchiveResult(result.archive_summary);
  else $("product-archive").textContent = result.archive_dir || "Not configured";
  if (result.stack_method) $("stack-method").value = result.stack_method;
  setPreviewImage("stack-preview", result.aligned_stack_preview);
  setPreviewImage("rms-preview", result.variability_rms_preview);
  $("stack-preview").dataset.frameWidth = result.preview_frame_width || "";
  $("stack-preview").dataset.frameHeight = result.preview_frame_height || "";
  $("rms-preview").dataset.frameWidth = result.preview_frame_width || "";
  $("rms-preview").dataset.frameHeight = result.preview_frame_height || "";
  $("stack-method").disabled = state.reviewLocked || !result.frames?.length;
  renderFrameQuality(result);
  state.candidates = result.rms_candidates || [];
  renderCandidates(state.candidates);
  if (isDso) {
    $("vetting-summary").textContent = "DSO color preset does not run RMS candidate scouting or photometry.";
    setChip("scout-chip", "DSO COLOR");
  } else if (result.vetting_summary) {
    const summary = result.vetting_summary;
    $("vetting-summary").textContent = `STACK SOURCES ${summary.stack_sources} // LIKELY VARIABLE ${summary.likely_variables} // REVIEW ${summary.review_sources} // MEDIAN FWHM ${summary.median_fwhm.toFixed(2)} px // FWHM SPAN ${summary.fwhm_span.toFixed(2)} px // WCS IDENTITIES ${result.wcs_candidate_identities ? "LOCKED" : "UNAVAILABLE"}`;
    setChip("scout-chip", `${summary.likely_variables} LIKELY / ${summary.review_sources} REVIEW`);
  } else {
    $("vetting-summary").textContent = "Aligned stack has not been built yet. Finalize review to create the combined stack and RMS scout.";
    setChip("scout-chip", "AWAITING STACK");
  }
}

function renderArchiveResult(result) {
  if (!result) return;
  $("product-archive").textContent = `${result.copied_files ?? 0} copied // ${result.skipped_files ?? 0} current // ${result.archive_dir || "archive"}`;
}

function formatMetric(value, digits = 2) {
  return Number.isFinite(value) ? Number(value).toFixed(digits) : "--";
}

function frameFilename(frame) {
  return frame.aligned.split(/[\\/]/).pop();
}

function resetFrameQuality(message) {
  $("quality-body").innerHTML = `<tr><td colspan="8" class="empty">${message}</td></tr>`;
  $("quality-summary").textContent = message;
  $("quality-status").textContent = "Review controls are locked while preprocessing is active.";
  $("keep-flagged").disabled = true;
  $("reject-flagged").disabled = true;
  $("finalize-review").disabled = true;
  $("stack-method").disabled = true;
  setChip("quality-chip", "PROCESSING");
}

function renderFrameQuality(result) {
  const body = $("quality-body");
  const frames = result.frames || [];
  body.innerHTML = "";
  if (!frames.length) {
    body.innerHTML = `<tr><td colspan="8" class="empty">No aligned frames available for quality review.</td></tr>`;
    return;
  }
  for (const frame of frames) {
    const metrics = frame.quality_metrics || {};
    const flags = frame.quality_flags || [];
    const included = frame.included !== false;
    const decision = frame.review_decision || "";
    const row = document.createElement("tr");
    const preview = frame.review_preview
      ? `<a class="quality-preview" href="${artifactUrl(frame.review_preview)}" target="_blank">OPEN</a>`
      : "--";
    row.innerHTML = `
      <td>${frameFilename(frame)}</td>
      <td>${formatMetric(metrics.median_fwhm)} px</td>
      <td>${formatMetric(metrics.background_std)}</td>
      <td>${formatMetric(metrics.background_median)}</td>
      <td class="${flags.length ? "quality-flags" : ""}">${flags.length ? flags.join(", ") : "clear"}</td>
      <td class="quality-state ${included ? "" : "excluded"}">${included ? "INCLUDED" : "EXCLUDED"}</td>
      <td>${preview}</td>
      <td><div class="quality-decisions">
        <button class="quality-decision keep ${decision === "keep" ? "active" : ""}" ${state.reviewLocked ? "disabled" : ""}>KEEP</button>
        <button class="quality-decision reject ${decision === "exclude" ? "active" : ""}" ${state.reviewLocked ? "disabled" : ""}>REJECT</button>
      </div></td>`;
    const [keep, reject] = row.querySelectorAll(".quality-decision");
    keep.addEventListener("click", () => reviewFrame(frame.aligned, true));
    reject.addEventListener("click", () => reviewFrame(frame.aligned, false));
    body.appendChild(row);
  }
  const excluded = frames.filter((frame) => frame.included === false).length;
  const flaggedFrames = frames.filter((frame) => (frame.quality_flags || []).length);
  const flagged = flaggedFrames.length;
  const pending = result.review_pending_count || 0;
  $("quality-summary").textContent = `TOTAL ${frames.length} // INCLUDED ${frames.length - excluded} // EXCLUDED ${excluded} // FLAGGED ${flagged} // PENDING REVIEW ${pending}`;
  $("quality-status").textContent = pending
    ? `${pending} flagged frame(s) await an explicit keep or reject decision.`
    : "Review decisions are ready to apply to the stack.";
  $("keep-flagged").disabled = state.reviewLocked || !flagged;
  $("reject-flagged").disabled = state.reviewLocked || !flagged;
  $("finalize-review").disabled = state.reviewLocked || !frames.length;
  $("stack-method").disabled = state.reviewLocked || !frames.length;
  setChip("quality-chip", pending ? `${pending} PENDING` : `${excluded} EXCLUDED`);
}

async function reviewFrame(aligned, included) {
  try {
    if (state.reviewLocked) throw new Error("Wait for calibration to finish before reviewing frames.");
    const outputDir = $("output-path").value.trim();
    const result = await request("/api/frame-review", {
      method: "POST",
      body: JSON.stringify({ output_dir: outputDir, aligned, included }),
    });
    state.calibrationResult = result;
    renderFrameQuality(result);
  } catch (error) {
    alert(error.message);
  }
}

async function reviewFlagged(included) {
  try {
    if (state.reviewLocked) throw new Error("Wait for calibration to finish before reviewing frames.");
    const outputDir = $("output-path").value.trim();
    const frames = state.calibrationResult?.frames || [];
    const flagged = frames.filter((frame) => (frame.quality_flags || []).length);
    if (!flagged.length) {
      alert("No flagged frames are available for review.");
      return;
    }
    for (const frame of flagged) {
      const result = await request("/api/frame-review", {
        method: "POST",
        body: JSON.stringify({ output_dir: outputDir, aligned: frame.aligned, included }),
      });
      state.calibrationResult = result;
    }
    renderFrameQuality(state.calibrationResult);
  } catch (error) {
    alert(error.message);
  }
}

async function finalizeFrameReview() {
  try {
    if (state.reviewLocked) throw new Error("Wait for calibration to finish before rebuilding the reviewed stack.");
    const outputDir = $("output-path").value.trim();
    if (!outputDir) throw new Error("Set the output directory containing the calibrated products.");
    const stackMethod = $("stack-method").value || "median";
    await request("/api/review/finalize", {
      method: "POST",
      body: JSON.stringify({ output_dir: outputDir, stack_method: stackMethod }),
    });
    state.jobMode = "calibration";
    state.reviewLocked = true;
    $("job-title").textContent = "Reviewed stack rebuild active";
    setChip("job-chip", "RUNNING");
    setChip("quality-chip", "REBUILDING");
    startPolling();
  } catch (error) {
    alert(error.message);
  }
}

function selectTarget(x, y, label = "FRAME-TARGET", ra = null, dec = null) {
  appendSelection("targets", label, x, y);
  const sky = Number.isFinite(ra) && Number.isFinite(dec) ? ` // RA=${Number(ra).toFixed(6)} DEC=${Number(dec).toFixed(6)}` : "";
  setSelectionStatus(`SELECTED TARGET // ${label} // x=${Number(x).toFixed(2)} y=${Number(y).toFixed(2)}${sky}`);
}

function renderCandidates(candidates = []) {
  const list = $("candidate-list");
  list.innerHTML = "";
  if (!candidates.length) {
    list.innerHTML = "<p>No vetted variable candidates found. Click the aligned stack to select a source manually or inspect the quality metrics.</p>";
    return;
  }
  for (const candidate of candidates) {
    const button = document.createElement("button");
    button.className = `candidate-button ${candidate.status}`;
    const sky = Number.isFinite(candidate.ra_deg) ? `RA ${candidate.ra_deg.toFixed(6)} // DEC ${candidate.dec_deg.toFixed(6)}` : "WCS identity unavailable";
    const flags = candidate.flags.length ? candidate.flags.join(", ") : "quality checks passed";
    const status = candidate.status === "likely_variable" ? "LIKELY VARIABLE" : "REVIEW";
    button.innerHTML = `<span>${candidate.label} // x=${candidate.x.toFixed(1)} y=${candidate.y.toFixed(1)}<small>${sky}<br>${flags}</small></span><em>${status}<br>${candidate.variability_score.toFixed(1)} score</em>`;
    button.addEventListener("click", () => selectTarget(candidate.x, candidate.y, candidate.label, candidate.ra_deg, candidate.dec_deg));
    list.appendChild(button);
  }
}

function selectFromPreview(event) {
  if (event.button !== 0) return;
  const image = event.currentTarget;
  const bounds = image.getBoundingClientRect();
  const scale = Math.min(bounds.width / image.naturalWidth, bounds.height / image.naturalHeight);
  const renderedWidth = image.naturalWidth * scale;
  const renderedHeight = image.naturalHeight * scale;
  const left = bounds.left + (bounds.width - renderedWidth) / 2;
  const top = bounds.top + (bounds.height - renderedHeight) / 2;
  const imageX = event.clientX - left;
  const imageY = event.clientY - top;
  if (imageX < 0 || imageY < 0 || imageX > renderedWidth || imageY > renderedHeight) return;
  const frameWidth = Number(image.dataset.frameWidth) || image.naturalWidth;
  const frameHeight = Number(image.dataset.frameHeight) || image.naturalHeight;
  const x = imageX / renderedWidth * frameWidth;
  const y = frameHeight - imageY / renderedHeight * frameHeight;
  const isTarget = event.shiftKey;
  const candidate = findNearestCandidate(x, y);
  const label = candidate?.label || (isTarget ? `TARGET-${new Date().getTime()}` : `COMP-${new Date().getTime()}`);
  appendSelection(isTarget ? "targets" : "comparisons", label, x, y);
  if (candidate && Number.isFinite(candidate.ra_deg) && Number.isFinite(candidate.dec_deg)) {
    setSelectionStatus(
      `ADDED ${isTarget ? "TARGET" : "COMPARISON"} // ${label} // RA=${candidate.ra_deg.toFixed(6)} DEC=${candidate.dec_deg.toFixed(6)}`
    );
  } else {
    setSelectionStatus(
      `ADDED ${isTarget ? "TARGET" : "COMPARISON"} // x=${x.toFixed(2)} y=${y.toFixed(2)}`
    );
  }
}

function resultTargets(result = state.result) {
  if (!result) return [];
  return result.target_results?.length ? result.target_results : [result];
}

function renderRmsConfirmation(result) {
  if (!result?.rms_confirmation) return;
  const rms = result.rms_confirmation;
  const percentile = Number.isFinite(rms.target_field_percentile) ? rms.target_field_percentile.toFixed(1) : "--";
  const ratio = Number.isFinite(rms.comparison_rms_ratio) ? rms.comparison_rms_ratio.toFixed(2) : "--";
  const message = `RMS IMAGE ${String(rms.evidence_level || "unknown").toUpperCase()} // TARGET PERCENTILE ${percentile} // TARGET/COMPARISON ${ratio}x`;
  $("vetting-summary").textContent = `${message} // ${rms.interpretation || ""}`;
  setSelectionStatus(message);
  setChip("scout-chip", `RMS ${String(rms.evidence_level || "CHECK").toUpperCase()}`);
}

function renderTargetResult(targetResult) {
  if (!targetResult) {
    drawQuicklook([]);
    $("summary-image").removeAttribute("src");
    $("diagnostic-image").removeAttribute("src");
    $("report-select").innerHTML = '<option>No reports yet</option>';
    $("photometry-csv-select").innerHTML = '<option>No photometry CSV yet</option>';
    $("csv-link").removeAttribute("href");
    $("csv-link").classList.add("disabled");
    return;
  }
  drawQuicklook(targetResult.measurements || []);
  renderRmsConfirmation(targetResult);
  setPreviewImage("summary-image", targetResult.summary_plot);
  const select = $("report-select");
  select.innerHTML = "";
  const diagnosticImages = targetResult.diagnostic_images || [];
  if (diagnosticImages.length) {
    for (const [index, path] of diagnosticImages.entries()) {
      const option = document.createElement("option");
      option.value = path;
      option.textContent = `FRAME ${String(index + 1).padStart(3, "0")}`;
      select.appendChild(option);
    }
    setPreviewImage("diagnostic-image", diagnosticImages[0]);
  } else {
    const option = document.createElement("option");
    option.textContent = "No reports yet";
    select.appendChild(option);
    $("diagnostic-image").removeAttribute("src");
  }
  const csv = $("csv-link");
  if (targetResult.csv) {
    csv.href = artifactUrl(targetResult.csv);
    csv.classList.remove("disabled");
    const csvSelect = $("photometry-csv-select");
    csvSelect.innerHTML = "";
    const option = document.createElement("option");
    option.value = targetResult.csv;
    const targetLabel = targetResult.target?.label || "Selected target";
    const filters = targetResult.filter_names?.length ? ` // ${targetResult.filter_names.join(",")}` : "";
    option.textContent = `${targetLabel}${filters} // ${targetResult.detrended ? "detrended" : "raw"}`;
    csvSelect.appendChild(option);
    setChip("periodogram-chip", "CSV READY");
  } else {
    csv.removeAttribute("href");
    csv.classList.add("disabled");
    $("photometry-csv-select").innerHTML = '<option>No photometry CSV yet</option>';
    setChip("periodogram-chip", "AWAITING CSV");
  }
}

function renderResult(result) {
  if (result.archive_summary) renderArchiveResult(result.archive_summary);
  state.result = result;
  const targetSelect = $("target-result-select");
  targetSelect.innerHTML = "";
  const targetResults = resultTargets(result);
  for (const [index, targetResult] of targetResults.entries()) {
    const option = document.createElement("option");
    option.value = String(index);
    const label = targetResult.target?.label || `TARGET-${index + 1}`;
    const filters = targetResult.filter_names?.length ? ` // ${targetResult.filter_names.join(",")}` : "";
    option.textContent = `${label}${filters}`;
    targetSelect.appendChild(option);
  }
  targetSelect.value = "0";
  renderTargetResult(targetResults[0]);
}

function drawQuicklook(measurements = []) {
  const canvas = $("quicklook");
  const ctx = canvas.getContext("2d");
  const width = canvas.width, height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#071019"; ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "rgba(115,196,210,.16)"; ctx.lineWidth = 1;
  for (let x = 42; x < width; x += 58) { ctx.beginPath(); ctx.moveTo(x, 10); ctx.lineTo(x, height - 42); ctx.stroke(); }
  for (let y = 18; y < height - 18; y += 38) { ctx.beginPath(); ctx.moveTo(42, y); ctx.lineTo(width - 10, y); ctx.stroke(); }
  ctx.fillStyle = "#7f9ba1"; ctx.font = "11px Consolas"; ctx.fillText(SCIENCE_PRESETS[currentPreset()].quicklook, 43, 20);
  if (!measurements.length) { ctx.fillText("Awaiting photometry products...", 43, height / 2); return; }
  const times = measurements.map((item, index) => Number.isFinite(item.jd) ? item.jd : index + 1);
  const hasTime = measurements.every((item) => Number.isFinite(item.jd));
  const xLabel = hasTime ? "Time [JD]" : "Frame index";
  const aperture = measurements.map((item) => Number.isFinite(item.relative_aperture_flux) ? item.relative_aperture_flux : NaN);
  const detrended = measurements.map((item) => Number.isFinite(item.relative_aperture_detrended_flux) ? item.relative_aperture_detrended_flux : NaN);
  const magnitude = measurements.map((item) => Number.isFinite(item.relative_aperture_flux) && item.relative_aperture_flux > 0 ? -2.5 * Math.log10(item.relative_aperture_flux) : NaN);
  const useDetrended = currentPreset() === "exoplanet_transit" && detrended.some((value) => Number.isFinite(value));
  const values = [...(useDetrended ? detrended : aperture), ...magnitude].filter((value) => Number.isFinite(value));
  if (!values.length) return;
  const xMin = Math.min(...times);
  const xMax = Math.max(...times);
  const yMin = Math.min(...values);
  const yMax = Math.max(...values);
  const xRange = xMax === xMin ? 1 : xMax - xMin;
  const yRange = Math.max(yMax - yMin, 1e-3);
  const plot = { x0: 48, y0: 22, x1: width - 26, y1: height - 34 };
  ctx.strokeStyle = "#1b3941"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(plot.x0, plot.y1); ctx.lineTo(plot.x1, plot.y1); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(plot.x0, plot.y0); ctx.lineTo(plot.x0, plot.y1); ctx.stroke();
  const series = [
    { label: useDetrended ? "DETRENDED" : "APERTURE", data: useDetrended ? detrended : aperture, color: "#64f5d2" },
    { label: "MAG [mag]", data: magnitude, color: "#ff4fd8" },
  ];
  series.forEach((serie, seriesIndex) => {
    ctx.strokeStyle = serie.color;
    ctx.fillStyle = serie.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    let first = true;
    serie.data.forEach((value, index) => {
      if (!Number.isFinite(value)) return;
      const x = plot.x0 + ((times[index] - xMin) / xRange) * (plot.x1 - plot.x0);
      const y = plot.y1 - ((value - yMin) / yRange) * (plot.y1 - plot.y0);
      if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y);
    });
    ctx.stroke();
    serie.data.forEach((value, index) => {
      if (!Number.isFinite(value)) return;
      const x = plot.x0 + ((times[index] - xMin) / xRange) * (plot.x1 - plot.x0);
      const y = plot.y1 - ((value - yMin) / yRange) * (plot.y1 - plot.y0);
      ctx.beginPath(); ctx.arc(x, y, 3.5, 0, Math.PI * 2); ctx.fill();
    });
    ctx.fillStyle = serie.color;
    ctx.fillText(serie.label, plot.x0 + seriesIndex * 120, plot.y0 - 6);
  });
  const filters = [...new Set(measurements.map((item) => item.filter_name).filter(Boolean))];
  ctx.fillStyle = "#7f9ba1";
  ctx.fillText(xLabel, plot.x0, plot.y1 + 22);
  ctx.fillText(`${xMin.toFixed(3)} -> ${xMax.toFixed(3)}`, plot.x1 - 170, plot.y1 + 22);
  ctx.fillText(filters.length > 1 ? `Relative flux / magnitude // filters: ${filters.join(", ")}` : "Relative flux / magnitude", plot.x0, plot.y0 - 18);
}

$("demo-button").addEventListener("click", loadDemo);
document.querySelectorAll(".sample-test-button").forEach((button) => {
  button.addEventListener("click", () => loadSampleTest(button.dataset.samplePreset));
});
$("scan-button").addEventListener("click", scan);
$("scan-output-button").addEventListener("click", scanOutputDirectory);
$("resume-button").addEventListener("click", resumeProducts);
$("stop-button").addEventListener("click", stopActiveJob);
$("archive-button").addEventListener("click", syncArchive);
$("calibrate-button").addEventListener("click", runCalibration);
$("keep-flagged").addEventListener("click", () => reviewFlagged(true));
$("reject-flagged").addEventListener("click", () => reviewFlagged(false));
$("finalize-review").addEventListener("click", finalizeFrameReview);
$("photometry-button").addEventListener("click", runPhotometry);
$("periodogram-button").addEventListener("click", runPeriodogram);
$("aas-plot-button").addEventListener("click", createAasPlot);
$("batch-export").addEventListener("click", () => exportBatch(false));
$("batch-submit").addEventListener("click", () => exportBatch(true));
$("report-select").addEventListener("change", (event) => $("diagnostic-image").src = artifactUrl(event.target.value));
$("target-result-select").addEventListener("change", (event) => {
  const targets = resultTargets();
  const selected = targets[Number(event.target.value)];
  renderTargetResult(selected);
});
$("stack-preview").addEventListener("click", selectFromPreview);
$("rms-preview").addEventListener("click", selectFromPreview);
$("workflow-mode").addEventListener("change", () => {
  updateWorkflowMode(true);
  rememberPaths();
});
$("detrend-method").addEventListener("change", rememberPaths);
$("detrend-degree").addEventListener("change", rememberPaths);
document.querySelectorAll(".preset-button").forEach((button) => {
  button.addEventListener("click", () => {
    $("workflow-mode").value = button.dataset.preset;
    updateWorkflowMode(true);
    rememberPaths();
  });
});

async function boot() {
  drawQuicklook();
  try {
    $("root-path").value = localStorage.getItem("neon-root-path") || $("root-path").value;
    $("output-path").value = localStorage.getItem("neon-output-path") || $("output-path").value;
    $("workflow-mode").value = normalizePreset(localStorage.getItem("neon-workflow-mode") || $("workflow-mode").value);
    $("detrend-method").value = localStorage.getItem("neon-detrend-method") || $("detrend-method").value;
    $("detrend-degree").value = localStorage.getItem("neon-detrend-degree") || $("detrend-degree").value;
    $("archive-path").value = localStorage.getItem("neon-archive-path") || $("archive-path").value;
    $("archive-on-complete").checked = localStorage.getItem("neon-archive-on-complete") === "1";
    updateWorkflowMode();
    const status = await request("/api/status");
    $("version").textContent = `v${status.version}`;
    $("engine-label").textContent = status.native_acceleration ? "C++ ACCELERATOR" : "PYTHON CORE";
    if (status.job.status === "running") {
      const logs = status.job.logs || [];
      const preprocessing = logs.some((line) => /^(Calibration|Recovery|Review rebuild) job queued/.test(line));
      const archiving = logs.some((line) => /^Archive sync job queued/.test(line));
      state.reviewLocked = true;
      if (preprocessing) {
        state.jobMode = "calibration";
        resetFrameQuality("Preprocessing is active. Frame review unlocks after the final quality pass.");
      } else if (archiving) {
        state.jobMode = "archive";
      }
    }
    await updateLiveProducts();
    if (status.job.status !== "idle") startPolling();
  } catch (error) {
    $("engine-label").textContent = "OFFLINE";
  }
}
boot();
