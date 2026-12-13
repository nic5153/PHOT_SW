const state = { frames: [], poller: null, result: null, calibrationResult: null, jobMode: null, liveWcsCount: null, reviewLocked: false, candidates: [], jobStatus: "unknown", jobLabel: "Preparation", submitting: false, pollBusy: false, scoutTimer: null };
state.log = { jobId: null, next: 0, count: 0, stage: 0 };
state.warnings = [];
const $ = (id) => document.getElementById(id);
const artifactUrl = (path) => path ? `/api/artifact?path=${encodeURIComponent(path)}` : "";
const storage = {
  get(key, fallback = null) { try { const value = localStorage.getItem(key); return value === null ? fallback : value; } catch (_) { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch (_) { /* private mode: settings are per-visit only */ } },
};
state.plotTimeAxis = storage.get('neon-plot-time-axis') === 'jd' ? 'jd' : 'elapsed';
state.plotViewRequest = 0;
const LOG_DOM_LIMIT = 6000;
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function selectedResult() { return resultTargets()[Number($("target-result-select").value) || 0]; }
function timeAxis() { return state.plotTimeAxis; }
function duration(seconds) {
  const hours = Math.floor(seconds/3600), minutes = Math.floor((seconds%3600)/60), sec = seconds%60;
  return `${hours}h ${minutes}m ${Number(sec.toFixed(2))}s`;
}
function fillRow(row, values) {
  for (const value of values) { const td = document.createElement('td'); td.textContent = String(value); row.append(td); }
  return row;
}
/* DSO image processing: processed image vs the plain stacked colour build. */
const PROCESS_FIELDS = { crop: "proc-crop", background: "proc-background", color: "proc-color", ha_strength: "proc-ha",
  deconvolution: "proc-deconv", deconv_iterations: "proc-deconv-iter",
  lrgb_weight: "proc-lrgb", noise_reduction: "proc-noise", colour_noise: "proc-colour-noise", sharpen: "proc-sharpen", star_reduction: "proc-stars", scnr: "proc-scnr",
  starless: "proc-starless", halo_reduction: "proc-halo", star_saturation: "proc-star-colour" };
function showImagingPreview(imaging) {
  const processed = imaging.processed?.preview;
  $("imaging-view-field").hidden = !processed;
  const path = processed && $("imaging-view").value === "processed" ? processed : (imaging.lrgb_preview || imaging.preview_image);
  if (path) {
    setPreviewImage("imaging-preview", path);
    $("imaging-preview-panel").classList.add("visible");
  }
}
function processOptions() {
  const options = {};
  for (const [key, id] of Object.entries(PROCESS_FIELDS)) {
    const value = $(id).value;
    if (key === "crop" || key === "starless") options[key] = value === "1";
    else if (key === "background" || key === "color") options[key] = value;
    else if (key === "ha_strength") options.ha_strength = value === "" ? null : Number(value);
    else options[key] = Number(value);
  }
  return options;
}
function applyProcessOptions(options) {
  if (!options) return;
  for (const [key, id] of Object.entries(PROCESS_FIELDS)) {
    if (!(key in options)) continue;
    const value = options[key];
    $(id).value = key === "crop" || key === "starless" ? (value ? "1" : "0") : value ?? "";
  }
  document.querySelectorAll(".process-grid output[data-for]").forEach(out => { out.textContent = Number($(out.dataset.for).value).toFixed(2); });
}
async function runDsoProcessing() {
  const outputDir = $("output-path").value.trim();
  const imaging = state.calibrationResult?.color_products || state.calibrationResult?.imaging_products;
  if (!outputDir || !imaging) { $("proc-status").textContent = "Build the colour image first (Apply review & build color)."; return; }
  $("proc-run").disabled = true;
  $("proc-status").textContent = "Processing… (gradient, colour, noise and star steps on the full-resolution stacks)";
  try {
    const result = await request("/api/dso-process", { method: "POST", body: JSON.stringify({ output_dir: outputDir, options: processOptions() }) });
    imaging.processed = result;
    $("imaging-view").value = "processed";
    showImagingPreview(imaging);
    $("proc-status").textContent = (result.log || []).map(line => line.replace(/^DSO processing: /, "")).join(" · ");
  } catch (error) {
    $("proc-status").textContent = error.message;
  } finally {
    $("proc-run").disabled = false;
  }
}
function renderIntegration(summary) {
  if (!summary) return;
  const t = summary.total;
  $("integration-total").textContent = `${t.lights} lights · ${duration(t.seconds)}${t.missing_exposures ? ` known total (${t.missing_exposures} missing exposures)` : ''}` + (summary.reviewed ? ` · accepted: ${t.accepted_lights} lights, ${duration(t.accepted_seconds)}` : '');
  const body = $("integration-body"); body.replaceChildren();
  for (const group of summary.filters) {
    // Several exposure lengths in one filter (e.g. short frames for star cores) are HDR-merged when stacked.
    const lengths = (group.exposures || []).length > 1 ? ` (${group.exposures.map(e => `${e.lights} × ${e.exposure} s`).join(" + ")}, HDR)` : "";
    body.append(fillRow(document.createElement('tr'), [group.filter_name + lengths, group.lights, duration(group.seconds)+(group.missing_exposures ? ` + ${group.missing_exposures} unknown` : ''), summary.reviewed ? `${group.accepted_lights} lights · ${duration(group.accepted_seconds)}`+(group.accepted_missing_exposures ? ` + ${group.accepted_missing_exposures} unknown` : '') : 'Awaiting review']));
  }
  if (!summary.filters.length) body.innerHTML = '<tr><td colspan="4" class="empty">No light frames loaded.</td></tr>';
}
async function updatePlotViews(diagnosticOnly=false) {
  const target = selectedResult(), requestId = ++state.plotViewRequest;
  if (!target?.csv) return;
  const payload = {csv:target.csv, time_axis:timeAxis(), workflow_mode:target.workflow_mode || currentPreset()};
  const source = $("report-select").value;
  const tasks = [];
  if (!diagnosticOnly) tasks.push(['summary-image', {...payload, kind:'summary'}]);
  if (source && source.endsWith('.png')) tasks.push(['diagnostic-image', {...payload, kind:'diagnostic', source}]);
  $("plot-view-status").textContent = 'Updating plot axes and labels…';
  try {
    const rendered = await Promise.all(tasks.map(async ([id, body]) => [id, await request('/api/plot-view', {method:'POST', body:JSON.stringify(body)})]));
    if (requestId !== state.plotViewRequest) return;
    for (const [id, result] of rendered) setPreviewImage(id, result.plot);
    $("plot-view-status").textContent = `${rendered[0]?.[1].time_label || ''} · Display updated; measurements unchanged. Click a plot to enlarge it.`;
  } catch (error) { if (requestId === state.plotViewRequest) $("plot-view-status").textContent = error.message; }
}
const SCIENCE_PRESETS = {
  exoplanet_transit: {
    label: "Exoplanet transit",
    job: "Exoplanet transit photometry active",
    calibrationJob: "Exoplanet transit calibration active",
    quicklook: "Differential transit curve",
    photometryButton: "Measure transit light curves",
    product: "Transit photometry preset",
    finalize: "Prepare reference field",
    aperture: [6, 10, 16],
    diagnostics: true,
    batchName: "neon-exoplanet-transit",
  },
  dso: {
    label: "DSO color",
    job: "DSO color calibration active",
    calibrationJob: "DSO color calibration active",
    quicklook: "DSO color preview",
    photometryButton: "Photometry disabled for DSO",
    product: "Awaiting reviewed filter stacks",
    finalize: "Apply review & build color",
    aperture: [5, 8, 12],
    diagnostics: false,
    batchName: "neon-dso-color",
  },
  variable_star: {
    label: "Variable star photometry",
    job: "Variable star photometry active",
    calibrationJob: "Variable star calibration active",
    quicklook: "Differential light curve",
    photometryButton: "Measure light curves",
    product: "Variable-star photometry preset",
    finalize: "Prepare reference field",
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

function setPreviewImage(id, path, refresh=false) {
  if (window.stretchPreview && window.stretchPreview(id, path)) return;
  const preview = $(id);
  if (!path) { preview.removeAttribute("src"); return; }
  const nextUrl = artifactUrl(path) + (refresh ? `&v=${Date.now()}` : '');
  if (preview.getAttribute("src") !== nextUrl) preview.src = nextUrl;
}

async function request(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const payload = await response.json();
  if (!response.ok) {
    const error = new Error(payload.error || (response.status === 409 ? "Another operation is still running. Your selections are retained." : `Request failed: ${response.status}`));
    error.status = response.status;
    throw error;
  }
  return payload;
}

// Tone is derived from the text unless given: errors, running jobs, completions.
function setChip(id, text, tone = "auto") {
  const chip = $(id);
  if (!chip) return;
  chip.textContent = text;
  if (tone === "auto" || tone === "normal") {
    const upper = String(text).toUpperCase();
    tone = /ERROR|FAILED|HALTED/.test(upper) ? "error"
      : /RUNNING|PROCESSING|SCANNING|GENERATING|SEARCHING|REBUILDING|PREPARING|EXPORTING|SUBMITTING|STOPPING|CHECKING/.test(upper) ? "running"
      : /COMPLETE|READY|SUBMITTED|LOADED|PASSED/.test(upper) ? "good"
      : /PENDING|STOPPED|REVIEW/.test(upper) ? "warn" : "";
  }
  if (tone) chip.dataset.tone = tone; else delete chip.dataset.tone;
}

function isArchiveResult(result) {
  return result && Number.isFinite(result.copied_files) && Boolean(result.archive_dir);
}

function classify(type) {
  return state.frames.filter((frame) => frame.frame_type === type);
}

function rememberPaths() {
  storage.set("neon-root-path", $("root-path").value.trim());
  storage.set("neon-output-path", $("output-path").value.trim());
  storage.set("neon-workflow-mode", $("workflow-mode").value);
  storage.set("neon-detrend-method", $("detrend-method").value);
  storage.set("neon-detrend-degree", $("detrend-degree").value);
  storage.set("neon-archive-path", $("archive-path").value.trim());
  storage.set("neon-archive-on-complete", $("archive-on-complete").checked ? "1" : "0");
  storage.set("neon-verbose-log", $("verbose-log").checked ? "1" : "0");
  storage.set("neon-use-biases", $("use-biases").checked ? "1" : "0");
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
    button.setAttribute("aria-pressed", String(button.dataset.preset === preset));
  });
  $("finalize-review").textContent = settings.finalize;
  if (!state.calibrationResult) $("product-imaging").textContent = settings.product;
  $("photometry-button").textContent = settings.photometryButton;
  $("reference-method-label").textContent = isDso ? "Stack method" : "Reference image method";
  document.querySelectorAll(".dso-stack-option").forEach(label => { label.hidden = !isDso; });
  if (isDso && applyDefaults && $("stack-method").value === "median") $("stack-method").value = "winsorized";
  $("reference-product-label").textContent = isDso ? "Image stack" : "Reference field · selection only";
  $("reference-stage-label").textContent = isDso ? "Image" : "Reference";
  $("imaging-product-label").textContent = isDso ? "Color / filter stacks" : "Science workflow";
  $("workflow-help").textContent = isDso ? "Prepare exposures, review quality, then build and stretch your color or monochrome image." : "Each accepted exposure supplies a separate light-curve measurement. The reference field combines exposures only to locate stars; it never replaces the time series.";
  $("batch-export").disabled = isDso;
  $("batch-submit").disabled = isDso;
  $("batch-export").classList.toggle("disabled", isDso);
  $("batch-submit").classList.toggle("disabled", isDso);
  $("catalog-panel").classList.toggle("preset-disabled", isDso);
  $("aavso-panel").classList.toggle("preset-disabled", preset !== "variable_star");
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
  drawQuicklook(selectedResult()?.measurements || []);
  updateReadiness();
}

function updateReadiness() {
  const busy = state.jobStatus === "running" || state.jobStatus === "unknown" || state.submitting;
  state.reviewLocked = busy;
  const ready = Boolean(state.calibrationResult?.aligned_stack);
  let targets = [], comparisons = [], parseError = "";
  try { targets = parseTargets(); comparisons = parseComparisons(); } catch (error) { parseError = error.message; }
  const isDso = currentPreset() === "dso";
  const reason = isDso ? "DSO mode creates images; photometry is disabled."
    : busy ? `${state.jobLabel || "Preparation"} is running. Star selections are retained.`
    : !ready ? "Review exposures, then select Prepare reference field."
    : parseError || (!targets.length ? "Select a science target in the reference field." : !comparisons.length ? "Select at least one comparison star." : "");
  $("photometry-button").disabled = Boolean(reason);
  $("photometry-button").classList.toggle("disabled", Boolean(reason));
  const accepted = state.calibrationResult?.frames?.filter(f => f.included !== false).length || 0;
  $("photometry-readiness").textContent = reason || `Ready: ${targets.length} target(s), ${comparisons.length} comparison(s), ${accepted} individual exposures. The optional candidate search does not block measurement.`;
  $("workflow-next").textContent = !state.calibrationResult ? (busy ? reason : (classify("light").length ? "Inputs staged. Next: Prepare exposures." : "Read input files, then prepare exposures.")) : reason || "Ready to measure light curves from individual exposures.";
  ["calibrate-button", "resume-button", "archive-button"].forEach(id => $(id).disabled = busy);
  $("stop-button").disabled = state.jobStatus !== "running";
  ["finalize-review", "stack-method"].forEach(id => $(id).disabled = busy || !state.calibrationResult?.frames?.length);
  document.querySelectorAll(".quality-decision").forEach(button => { if (!button.dataset.unreliable) button.disabled = busy; });
  $("noise-map-button").disabled = busy || !ready || isDso;
  $("quality-ai-train").disabled = busy || !state.calibrationResult?.frames?.length;
  $("scout-button").disabled = busy || !ready || isDso || state.scoutStatus === "running";
  window.NeonReview?.setLocked(busy);
  renderStepper(targets, comparisons);
}

/* Workflow stepper: Stage -> Calibrate -> Review -> Reference -> Measure. */
function renderStepper(targets = [], comparisons = []) {
  const result = state.calibrationResult;
  const frames = result?.frames || [];
  const lights = classify("light").length;
  const running = state.jobStatus === "running";
  const label = String(state.jobLabel || "");
  const isDso = currentPreset() === "dso";
  const included = frames.filter(f => f.included !== false).length;
  const pending = result?.review_pending_count || 0;
  const hasReference = Boolean(result?.aligned_stack);
  const measured = resultTargets().some(t => t?.csv || t?.measurements?.length);
  const calibrating = running && /calibration|recovery/i.test(label);
  const percent = Math.round((state.jobProgress || 0) * 100);
  const steps = [
    ["stage", lights > 0 || frames.length > 0, false, false,
      lights ? `${lights} lights staged` : frames.length ? "Loaded from saved results" : "Read input files"],
    ["calibrate", frames.length > 0 && !calibrating, calibrating, false,
      calibrating ? `Running · ${percent}%` : frames.length ? `${frames.length} frames aligned` : "Darks, flats, alignment"],
    ["review", hasReference, false, pending > 0,
      frames.length ? (pending ? `${pending} awaiting decision` : `${included}/${frames.length} included`) : "Keep or exclude frames"],
    ["reference", hasReference && !(running && /reference/i.test(label)), running && /reference/i.test(label), false,
      hasReference ? (isDso ? "Image built" : `${targets.length} target · ${comparisons.length} comp`) : (isDso ? "Build image" : "Select stars")],
    ["measure", measured, running && /photometry/i.test(label), false,
      isDso ? "Not used for DSO" : measured ? "Light curves ready" : "Light curves"],
  ];
  let currentFound = false;
  for (const [name, done, active, attention, status] of steps) {
    const item = document.querySelector(`#workflow-stepper li[data-step="${name}"]`);
    if (!item) continue;
    let stepState = done ? "done" : "upcoming";
    if (active) stepState = "running";
    else if (!done && !currentFound) { stepState = attention ? "attention" : "current"; currentFound = true; }
    else if (attention && !done) stepState = "attention";
    if (active) currentFound = true;
    item.dataset.state = stepState;
    const link = item.querySelector("a");
    if (stepState === "current" || stepState === "running") link.setAttribute("aria-current", "step"); else link.removeAttribute("aria-current");
    item.querySelector("[data-step-status]").textContent = status;
  }
}

function renderVariabilityPreview(products) {
  const normalized = $("variability-view").value === "normalized";
  const path = normalized ? products.variability_noise_preview : products.variability_rms_preview;
  setPreviewImage("rms-preview", path);
  $("variability-map-title").textContent = normalized
    ? (path ? "Noise-normalized RMS · local sky = 1" : "Update variability map to enable this view")
    : "Raw RMS · ADU · includes resampling noise";
}

function monitorScout(status) {
  state.scoutStatus = status?.status;
  if (status?.status === "running") {
    $("vetting-summary").textContent = `Optional candidate search: ${Math.round((status.progress || 0)*100)}%. You can measure your selected stars now.`;
    setChip("scout-chip", "SEARCHING · OPTIONAL");
    if (!state.scoutTimer) state.scoutTimer = setInterval(refreshScout, 3000);
  } else if (state.scoutTimer) {
    clearInterval(state.scoutTimer); state.scoutTimer = null;
    if (status?.status === "error") $("vetting-summary").textContent = `Optional search failed: ${status.error}. Selected-star photometry is still available.`;
  }
  updateReadiness();
}

async function refreshScout() {
  if (state.scoutPollBusy) return;
  state.scoutPollBusy = true;
  const outputDir = $("output-path").value.trim();
  try {
    const live = await request(`/api/live-products?output_dir=${encodeURIComponent(outputDir)}&include_manifest=1`);
    if ($("output-path").value.trim() !== outputDir) return;
    monitorScout(live.scout_status);
    if (live.scout_status?.status === "complete" && live.manifest) renderCalibrationResult(live.manifest);
  } catch (error) { console.error(error); }
  finally { state.scoutPollBusy = false; }
}

function renderManifest() {
  const body = $("manifest-body");
  body.replaceChildren();
  if (!state.frames.length) {
    body.innerHTML = `<tr><td colspan="6" class="empty">No FITS files discovered.</td></tr>`;
  }
  for (const frame of state.frames) {
    const row = document.createElement("tr");
    const badge = document.createElement("span");
    badge.className = `badge ${frame.frame_type}`;
    badge.textContent = frame.frame_type.replace("_", " ");
    const typeCell = document.createElement("td"); typeCell.append(badge); row.append(typeCell);
    fillRow(row, [frame.path.split(/[\\/]/).pop(), `${frame.exposure ?? "--"} s`, frame.filter_name ?? "--",
      frame.shape ? `${frame.shape[1]} × ${frame.shape[0]}` : "--", frame.has_wcs ? "Solved" : "Pending"]);
    row.children[1].title = frame.path;
    body.appendChild(row);
  }
  $("manifest-total").textContent = `${state.frames.length} frames discovered`;
  $("dark-count").textContent = classify("dark").length;
  $("flat-count").textContent = classify("flat").length;
  $("dark-flat-count").textContent = classify("dark_flat").length;
  $("bias-count").textContent = classify("bias").length;
  $("light-count").textContent = classify("light").length;
  $("wcs-count").textContent = state.frames.filter((frame) => frame.has_wcs).length;
  updateCorrectionStatus();
}

function updateWorkflowStage(activeStage) {
  document.querySelectorAll(".workflow-node").forEach((node) => {
    const stage = Number(node.dataset.stage);
    node.classList.toggle("done", activeStage > stage);
    node.classList.toggle("active", activeStage === stage);
  });
}

function showLogFiles(files) {
  const link = $("log-file-link");
  if (files?.length) {
    link.href = `${artifactUrl(files[0])}&download=1`;
    link.title = files[0];
    link.hidden = false;
  } else {
    link.hidden = true;
  }
}

async function updateLiveProducts() {
  const outputDir = $("output-path").value.trim();
  if (!outputDir) return;
  const includeManifest = state.calibrationResult ? "0" : "1";
  const live = await request(`/api/live-products?output_dir=${encodeURIComponent(outputDir)}&include_manifest=${includeManifest}`);
  if ($("output-path").value.trim() !== outputDir) return;
  if (live.master_dark) $("product-dark").textContent = live.master_dark;
  if (live.master_flat) $("product-flat").textContent = live.master_flat;
  if (live.calibrated_dir) $("product-calibrated").textContent = `${live.calibrated_dir} · ${live.calibrated_count} written`;
  if (live.aligned_dir) $("product-aligned").textContent = `${live.aligned_dir} · ${live.aligned_count} written`;
  setPreviewImage("stack-preview", live.aligned_stack_preview);
  renderVariabilityPreview(live);
  monitorScout(live.scout_status);
  showLogFiles(live.log_files);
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
    const payload = await request("/api/scan", { method: "POST", body: JSON.stringify({ root, output_dir:$("output-path").value.trim() }) });
    state.frames = payload.frames;
    renderIntegration(payload.integration);
    renderManifest();
    setChip("scan-state", "Manifest ready");
    if (!$("output-path").value.trim()) { $("output-path").value = `${root}\\output`; checkOutputPath(); }
    updateReadiness();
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
  updateReadiness();
  saveSelections();
}

function saveSelections() {
  const reference = state.calibrationResult?.alignment_reference;
  if (!reference) return;
  storage.set(`neon-selections:${$("output-path").value.trim()}`, JSON.stringify({reference, targets: $("targets").value, comparisons: $("comparisons").value}));
}

function restoreSelections(result) {
  if (!result.alignment_reference || $("targets").value.trim() || $("comparisons").value.trim()) return;
  try {
    const saved = JSON.parse(storage.get(`neon-selections:${$("output-path").value.trim()}`) || "null");
    if (saved?.reference === result.alignment_reference) {
      $("targets").value = saved.targets || ""; $("comparisons").value = saved.comparisons || "";
    }
  } catch (error) { console.error(error); }
}

function findNearestCandidate(x, y) {
  const maxDistance = 25;
  let best = null;
  let bestDistance = Infinity;
  for (const candidate of state.candidates) {
    if (!Number.isFinite(candidate.x) || !Number.isFinite(candidate.y)) continue;
    const distance = Math.hypot(x - candidate.x, y - candidate.y);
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

function calibrationFramePaths() {
  return {
    darks: $("use-darks").checked ? classify("dark").map((frame) => frame.path) : [],
    flats: $("use-flats").checked ? classify("flat").map((frame) => frame.path) : [],
    dark_flats: $("use-flats").checked && $("use-dark-flats").checked ? classify("dark_flat").map((frame) => frame.path) : [],
    biases: $("use-biases").checked ? classify("bias").map((frame) => frame.path) : [],
    lights: classify("light").map((frame) => frame.path),
  };
}

function pipelinePayload() {
  const targets = parseTargets();
  return {
    ...calibrationFramePaths(),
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
    verbose: $("verbose-log").checked,
    ...mismatchOptions(),
  };
}

function mismatchOptions() {
  const cosmetic = $("cosmetic-correction")?.value || "auto";
  return {
    dark_offset_shift: Boolean($("dark-offset-shift")?.checked),
    dark_optimization: Boolean($("dark-optimization")?.checked),
    dark_scaling: Boolean($("dark-scaling")?.checked),
    cosmetic_correction: cosmetic === "auto" ? null : cosmetic === "on",
    flat_filter_map: $("flat-filter-map")?.value || "labelled",
    flat_map_from: $("flat-map-from")?.value || null,
    flat_map_until: $("flat-map-until")?.value || null,
  };
}

function calibrationPayload() {
  return {
    root_path: $("root-path").value.trim(),
    ...calibrationFramePaths(),
    output_dir: $("output-path").value.trim(),
    solve_wcs: $("solve-wcs").checked,
    solve_field_executable: $("solver").value.trim(),
    align_frames: $("align").checked,
    workflow_mode: currentPreset(),
    staging_root: $("root-path").value.trim(),
    archive_dir: $("archive-path").value.trim(),
    archive_on_complete: $("archive-on-complete").checked,
    verbose: $("verbose-log").checked,
    ...mismatchOptions(),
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
    if (!config.lights.length) throw new Error("Scan a run containing lights first.");
    if (!config.output_dir) throw new Error("Set an output directory.");
    rememberPaths();
    setChip("batch-chip", submit ? "SUBMITTING" : "EXPORTING");
    $("batch-status").textContent = submit ? "Submitting the generated job with sbatch..." : "Generating Slurm batch artifacts...";
    const path = submit ? "/api/batch/submit" : "/api/batch/export";
    const payload = await request(path, { method: "POST", body: JSON.stringify({ config, slurm: slurmPayload() }) });
    $("batch-preview").textContent = payload.script;
    if (submit) {
      setChip("batch-chip", "SUBMITTED");
      $("batch-status").textContent = `${payload.submission} · ${payload.linux_script_path}`;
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
  if (state.submitting) return;
  state.submitting = true;
  updateReadiness();
  try {
    const job = await request("/api/job");
    state.jobStatus = job.status; state.jobLabel = job.label;
    if (job.status === "running") { updateReadiness(); startPolling(); return; }
    const config = pipelinePayload();
    if (config.workflow_mode === "dso") throw new Error("DSO color preset does not use photometry. Finalize review to build color products instead.");
    if (!state.calibrationResult) throw new Error("Execute calibration and select a target from the frame first.");
    config.darks = [];
    config.flats = [];
    config.dark_flats = [];
    config.biases = [];
    config.lights = state.calibrationResult.frames.filter((frame) => frame.included !== false).map((frame) => frame.aligned);
    if (!config.lights.length) throw new Error("Keep at least one reviewed frame before running photometry.");
    if (!config.output_dir) throw new Error("Set an output directory.");
    if (!config.targets.length || !config.comparisons.length) throw new Error("Select a science target and at least one comparison star.");
    rememberPaths();
    state.submitting = true; updateReadiness();
    await request("/api/photometry", { method: "POST", body: JSON.stringify(config) });
    state.jobMode = "photometry";
    $("job-title").textContent = SCIENCE_PRESETS[config.workflow_mode].job;
    setChip("job-chip", "RUNNING");
    startPolling();
  } catch (error) {
    if (error.status === 409) startPolling();
    alert(error.message);
  } finally {
    state.submitting = false; updateReadiness();
  }
}

function selectedPhotometryCsv() {
  const value = $("photometry-csv-select").value;
  if (!value) throw new Error("Run photometry and select a photometry CSV first.");
  return value;
}

async function runPeriodogram() {
  const selection = analysisSelectionKey(), requestId = state.periodogramRequest = (state.periodogramRequest || 0) + 1;
  const current = () => requestId === state.periodogramRequest && selection === analysisSelectionKey();
  try {
    const csv = selectedPhotometryCsv();
    const method = $("periodogram-method").value;
    setChip("periodogram-chip", method === "period_search" ? "PERIOD SEARCH RUNNING" : "PERIODOGRAM RUNNING");
    const body = {
      csv,
      flux_method: $("analysis-flux").value,
      filter_name: $("analysis-filter").value || null,
      method,
      time_axis: timeAxis(),
    };
    if (method === "period_search") Object.assign(body, periodSearchOptions());
    if (method === "transit_fit") Object.assign(body, transitOptions());
    const result = await request("/api/periodogram", { method: "POST", body: JSON.stringify(body) });
    if (!current()) return;
    setPreviewImage("periodogram-image", result.plot, true);
    renderSubmission(null);
    renderPackage(null);
    if (result.method === "period_search") {
      renderPeriodSearch(result);
      setChip("periodogram-chip", "PERIOD SEARCH READY");
      return;
    }
    if (result.method === "transit_fit") {
      renderTransitFit(result);
      setChip("periodogram-chip", "TRANSIT FIT READY");
      return;
    }
    $("period-verdict").replaceChildren();
    $("period-links").replaceChildren();
    const peak = result.periodogram || {};
    $("periodogram-summary").textContent = `Method ${String(result.method).toUpperCase()} · peak period ${Number(peak.peak_period).toPrecision(5)} ${result.time_unit} · peak frequency ${Number(peak.peak_frequency).toPrecision(5)} cycles/${result.time_unit} · ${result.time_label}`;
    setChip("periodogram-chip", "PERIODOGRAM READY");
  } catch (error) {
    if (!current()) return;
    setChip("periodogram-chip", "ANALYSIS ERROR", "error");
    alert(error.message);
  }
}

function periodSearchOptions() {
  const fMin = Number($("period-fmin").value), fMax = Number($("period-fmax").value);
  if (!(fMin > 0) || !(fMax > fMin)) throw new Error("Set a maximum frequency above the minimum (cycles/day).");
  // The server uses the other targets of the same photometry run as check stars (not every light
  // curve on screen: a reopened folder can also hold the same star from an earlier run).
  return {
    f_min: fMin, f_max: fMax,
    harmonics: Number($("period-harmonics").value),
    detrend: $("period-detrend").value,
    night_selection: $("period-nights").value,
    decorrelate: $("period-decorrelate").checked ? ["fwhm", "sky", "shift_x", "shift_y"] : [],
    exclude_flags: $("period-exclude-sky").checked ? ["cloud", "patchy cloud", "low altitude"] : [],
    max_airmass: $("period-max-airmass").value ? Number($("period-max-airmass").value) : null,
  };
}

function renderPeriodSearch(result) {
  const best = result.best || {};
  const fmt = (value, digits) => Number.isFinite(value) ? value.toFixed(digits) : "--";
  $("periodogram-summary").textContent =
    `P = ${fmt(best.period_d, 5)} ± ${fmt(best.period_err_d, 5)} d (${fmt(best.period_min, 1)} ± ${fmt(best.period_err_min, 1)} min) · ` +
    `f = ${fmt(best.frequency_c_per_d, 4)} ± ${fmt(best.frequency_err, 4)} c/d · full amplitude ${fmt(best.full_amplitude_mag * 1000, 0)} ± ` +
    `${fmt(best.full_amplitude_err * 1000, 0)} mmag · ${result.frames?.used ?? "--"} points (${result.flux_column}, ${result.time_label})`;
  const list = $("period-verdict");
  list.replaceChildren();
  for (const line of result.verdict || []) {
    const item = document.createElement("li");
    item.textContent = line;
    if (/WARNING|FAILS|not resolved|marginal/.test(line)) item.classList.add("warn");
    list.append(item);
  }
  const links = $("period-links");
  links.replaceChildren();
  for (const [label, path] of [["Summary JSON", result.json], ["Detrended CSV", result.detrended_csv], ["Times of maxima CSV", result.maxima_csv]]) {
    if (!path) continue;
    const link = document.createElement("a");
    link.href = artifactUrl(path);
    link.textContent = label;
    link.target = "_blank";
    links.append(link, document.createTextNode("  "));
  }
}

const TRANSIT_FIELDS = ["transit-planet", "transit-period", "transit-t0", "transit-t14", "transit-depth", "transit-ars",
  "transit-b", "transit-rstar", "transit-u1", "transit-u2", "transit-baseline", "transit-airmass"];

function transitOptions() {
  const number = id => $(id).value.trim() === "" ? null : Number($(id).value);
  // Check stars: chosen by the server from the same photometry run (see periodSearchOptions).
  return {
    planet: $("transit-planet").value.trim() || null,
    period: number("transit-period"), t0: number("transit-t0"), t14_hours: number("transit-t14"),
    expected_depth_ppt: number("transit-depth"), a_rs: number("transit-ars"), impact: number("transit-b"),
    stellar_radius: number("transit-rstar"), u1: number("transit-u1"), u2: number("transit-u2"),
    period_err: state.transitLookup?.period_err ?? null, t0_err: state.transitLookup?.t0_err ?? null,
    baseline: $("transit-baseline").value, airmass: $("transit-airmass").value,
    decorrelate: $("transit-decorrelate").checked ? ["fwhm", "sky", "shift_x", "shift_y"] : [],
    exclude_flags: $("transit-exclude-sky").checked ? ["cloud", "patchy cloud", "low altitude"] : [],
    obscode: rememberObscode(),
    aavso_filter: $("transit-aavso-filter").value.trim() || null,
    cmos: $("transit-cmos").checked,
  };
}

async function generatePackage() {
  const selection = analysisSelectionKey(), requestId = state.packageRequest = (state.packageRequest || 0) + 1;
  const current = () => requestId === state.packageRequest && selection === analysisSelectionKey();
  const button = $("package-button");
  try {
    const csv = selectedPhotometryCsv();
    button.disabled = true;
    setChip("periodogram-chip", "BUILDING PACKAGE");
    renderPackage(null, "Fitting the transit and writing the package...");
    const result = await request("/api/submission-package", {
      method: "POST",
      body: JSON.stringify({
        csv, flux_method: $("analysis-flux").value, filter_name: $("analysis-filter").value || null,
        database: $("package-database").value, comparisons: parseComparisons(), ...transitOptions(),
      }),
    });
    if (!current()) return;
    setPreviewImage("periodogram-image", result.fit.plot, true);
    renderTransitFit(result.fit);
    renderPackage(result);
    setChip("periodogram-chip", "PACKAGE READY");
  } catch (error) {
    if (!current()) return;
    renderPackage(null, `Package failed: ${error.message}`);
    setChip("periodogram-chip", "PACKAGE FAILED");
  } finally {
    button.disabled = !$("photometry-csv-select").value;
  }
}

function renderPackage(result, message = "") {
  const box = $("submission-package");
  box.replaceChildren();
  box.hidden = !result && !message;
  if (!result) {
    if (message) box.textContent = message;
    return;
  }
  for (const pack of result.packages || []) {
    const heading = document.createElement("h4");
    heading.textContent = `${pack.title} package`;
    const status = document.createElement("span");
    status.className = `status ${pack.status}`;
    status.textContent = { not_ready: "NOT READY", review: "REVIEW", ready: "READY" }[pack.status] || pack.status;
    const folder = document.createElement("p");
    folder.className = "analysis-summary";
    folder.textContent = `Saved in ${pack.folder}`;
    box.append(heading, status, folder);
    if (pack.problems?.length) {
      const list = document.createElement("ul");
      for (const text of pack.problems) {
        const item = document.createElement("li");
        item.className = "blocker";
        item.textContent = text;
        list.append(item);
      }
      box.append(list);
    }
    const files = document.createElement("ul");
    for (const file of pack.files || []) {
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = artifactUrl(file.path);
      link.target = "_blank";
      link.textContent = file.name;
      item.append(link, document.createTextNode(` · ${file.role} · ${(file.bytes / 1e6).toFixed(2)} MB`));
      files.append(item);
    }
    box.append(files);
    if (pack.image_bytes != null) {
      const note = document.createElement("p");
      note.className = "analysis-summary";
      note.textContent = `Images ${(pack.image_bytes / 1e6).toFixed(2)} MB of the 2 MB the AAVSO form allows. README.txt lists what goes in each form field; nothing is uploaded.`;
      box.append(note);
    }
  }
}

const OBSCODE_KEY = "neon-aavso-obscode";
function rememberObscode() {
  const code = $("transit-obscode").value.trim().toUpperCase();
  try { code ? localStorage.setItem(OBSCODE_KEY, code) : localStorage.removeItem(OBSCODE_KEY); } catch { /* private mode */ }
  return code || null;
}
try { $("transit-obscode").value = localStorage.getItem(OBSCODE_KEY) || ""; } catch { /* private mode */ }

function renderSubmission(submission) {
  const box = $("transit-submission");
  box.replaceChildren();
  box.hidden = !submission;
  if (!submission) return;
  const heading = document.createElement("h4");
  heading.textContent = "Database submission files";
  const status = document.createElement("span");
  status.className = `status ${submission.status}`;
  status.textContent = submission.status_text;
  box.append(heading, status);
  for (const [title, items, kind] of [["Must fix before submitting", submission.blockers, "blocker"],
    ["Look at before submitting", submission.review, "warn"],
    ["Check yourself (cannot be checked from the data)", submission.manual, ""]]) {
    if (!items?.length) continue;
    const label = document.createElement("div");
    label.textContent = title;
    const list = document.createElement("ul");
    for (const text of items) {
      const item = document.createElement("li");
      item.textContent = text;
      if (kind) item.classList.add(kind);
      list.append(item);
    }
    box.append(label, list);
  }
  const links = document.createElement("p");
  links.className = "analysis-summary";
  for (const [label, path] of [["VarAstro / ETD file", submission.files?.varastro], ["AAVSO file", submission.files?.aavso],
    ["Readiness report (with the VarAstro form values)", submission.report]]) {
    if (!path) continue;
    const link = document.createElement("a");
    link.href = artifactUrl(path);
    link.textContent = label;
    link.target = "_blank";
    links.append(link, document.createTextNode("  "));
  }
  links.append(document.createTextNode("Nothing is uploaded; these files are for you to check and submit."));
  box.append(links);
}

async function lookupPlanet() {
  const name = $("transit-planet").value.trim();
  if (!name) return alert("Enter a planet name, e.g. HAT-P-32 b");
  $("transit-lookup-status").textContent = `Looking up ${name} in the NASA Exoplanet Archive...`;
  try {
    const planet = await request(`/api/exoplanet-lookup?name=${encodeURIComponent(name)}`);
    if (planet.error) throw new Error(planet.error);
    state.transitLookup = planet;
    const fill = (id, value, digits) => { $(id).value = Number.isFinite(value) ? String(+value.toFixed(digits)) : ""; };
    fill("transit-period", planet.period, 8); fill("transit-t0", planet.t0, 6); fill("transit-t14", planet.t14_hours, 3);
    fill("transit-depth", planet.expected_depth_ppt, 2); fill("transit-ars", planet.a_rs, 3); fill("transit-b", planet.impact, 3);
    fill("transit-rstar", planet.stellar_radius, 3);
    $("transit-lookup-status").textContent = `${planet.planet}: P = ${planet.period} d, T14 = ${planet.t14_hours ?? "?"} h, depth ${planet.expected_depth_ppt?.toFixed?.(1) ?? "?"} ppt` +
      (planet.a_rs && planet.impact != null ? "; a/R* and b set, so the transit shape will be fixed" : "") + ` (${planet.source})`;
  } catch (error) {
    $("transit-lookup-status").textContent = `Lookup failed: ${error.message}. Enter the ephemeris by hand, or leave it blank to fit everything.`;
  }
}

function renderTransitFit(result) {
  const s = result.summary || {};
  const fmt = (value, digits) => Number.isFinite(value) ? value.toFixed(digits) : "--";
  $("periodogram-summary").textContent =
    `Depth ${fmt(s.depth_ppt, 2)} ± ${fmt(s.depth_err_ppt, 2)} ppt (${fmt(s.depth_mmag, 1)} mmag) · Rp/R* ${fmt(s.rp_rs, 4)} ± ${fmt(s.rp_rs_err, 4)}` +
    (Number.isFinite(s.rp_rjup) ? ` · Rp ${fmt(s.rp_rjup, 2)} ± ${fmt(s.rp_rjup_err, 2)} RJup` : "") +
    ` · Tc ${fmt(s.tc, 5)} ± ${fmt(s.tc_err * 1440, 1)} min · T14 ${fmt(s.t14_hours, 2)} h` +
    (Number.isFinite(s.o_minus_c_min) ? ` · O−C ${fmt(s.o_minus_c_min, 1)} ± ${fmt(s.o_minus_c_err_min, 1)} min` : "") +
    ` · ${s.points} points (${result.flux_column})`;
  const list = $("period-verdict");
  list.replaceChildren();
  for (const line of result.verdict || []) {
    const item = document.createElement("li");
    item.textContent = line;
    if (/WARNING|FAILS|shallower|deeper/.test(line)) item.classList.add("warn");
    list.append(item);
  }
  const links = $("period-links");
  links.replaceChildren();
  for (const [label, path] of [["Fit summary JSON", result.json], ["Detrended light curve CSV", result.detrended_csv]]) {
    if (!path) continue;
    const link = document.createElement("a");
    link.href = artifactUrl(path);
    link.textContent = label;
    link.target = "_blank";
    links.append(link, document.createTextNode("  "));
  }
  renderSubmission(result.submission);
}

function updatePeriodOptions() {
  const method = $("periodogram-method").value;
  $("period-search-options").hidden = method !== "period_search";
  $("transit-options").hidden = method !== "transit_fit";
  $("periodogram-button").textContent = { period_search: "Run period search", transit_fit: "Run transit fit" }[method] || "Run periodogram";
}

async function createAasPlot() {
  const selection = analysisSelectionKey(), requestId = state.aasRequest = (state.aasRequest || 0) + 1;
  const current = () => requestId === state.aasRequest && selection === analysisSelectionKey();
  try {
    const csv = selectedPhotometryCsv();
    setChip("periodogram-chip", "AAS PLOT RUNNING");
    const result = await request("/api/aas-plot", {
      method: "POST",
      body: JSON.stringify({ csv, flux_method: $("analysis-flux").value, filter_name: $("analysis-filter").value || null, time_axis:timeAxis() }),
    });
    if (!current()) return;
    setPreviewImage("aas-plot-image", result.png, true);
    $("aas-plot-summary").textContent = `AAS plot ready · ${result.time_label} · flux ratio [dimensionless] · PNG ${result.png} · PDF ${result.pdf}`;
    setChip("periodogram-chip", "AAS PLOT READY");
  } catch (error) {
    if (!current()) return;
    setChip("periodogram-chip", "AAS ERROR", "error");
    alert(error.message);
  }
}

function analysisSelectionKey() {
  return JSON.stringify([$("photometry-csv-select").value, $("analysis-flux").value,
    $("analysis-filter").value, $("periodogram-method").value, timeAxis(),
    ...["period-fmin", "period-fmax", "period-harmonics", "period-detrend", "period-nights", "period-max-airmass"].map(id => $(id).value),
    $("period-decorrelate").checked, $("period-exclude-sky").checked,
    ...TRANSIT_FIELDS.map(id => $(id).value), $("transit-decorrelate").checked, $("transit-exclude-sky").checked]);
}

async function runCalibration() {
  try {
    const config = calibrationPayload();
    if (!config.lights.length) throw new Error("Stage a run containing lights first.");
    if (!config.output_dir) throw new Error("Set an output directory.");
    await request("/api/calibrate", { method: "POST", body: JSON.stringify(config) });
    state.hadCalibrationBefore = Boolean(state.calibrationResult);
    state.referenceBeforeCalibration = state.calibrationResult?.alignment_reference;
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
    setChip("calibration-chip", "PREPARING");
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
    $("product-archive").textContent = `${sourceDir} → ${archiveDir}`;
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
    checkOutputPath();
    await scan();
  } catch (error) {
    setChip("scan-state", "Demo failed", "error");
    alert(error.message);
  }
}

async function loadSampleTest(preset) {
  const settings = SCIENCE_PRESETS[preset];
  setChip("scan-state", `Generating ${settings.label} test...`, "running");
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
    checkOutputPath();
    await scan();
    setChip("scan-state", `${settings.label} test ready`, "good");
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
    if ($("output-path").value.trim() !== outputDir) return;
    if (live.master_dark) $("product-dark").textContent = live.master_dark;
    if (live.master_flat) $("product-flat").textContent = live.master_flat;
    if (live.calibrated_dir) $("product-calibrated").textContent = `${live.calibrated_dir} · ${live.calibrated_count} written`;
    if (live.aligned_dir) $("product-aligned").textContent = `${live.aligned_dir} · ${live.aligned_count} written`;
    setPreviewImage("stack-preview", live.aligned_stack_preview);
    renderVariabilityPreview(live);
    monitorScout(live.scout_status);
    showLogFiles(live.log_files);
    if (live.manifest) {
      renderCalibrationResult(live.manifest);
    }
    if (live.photometry) renderResult(live.photometry);
    renderIntegration(live.integration);
    setChip("scan-state", live.manifest ? "Results loaded" : "No saved results", live.manifest ? "good" : "warn");
  } catch (error) {
    setChip("scan-state", "Output scan failed", "error");
    alert(error.message);
  }
}

/* ---------------- job polling, log streaming and warnings ---------------- */
function startPolling() {
  state.jobStatus = "running";
  updateReadiness();
  if (state.poller) clearInterval(state.poller);
  pollJob();
  state.poller = setInterval(pollJob, 650);
}

function logLineClass(line) {
  const text = line.trimStart();
  if (line.includes("[verbose]")) return "verbose";
  if (text.startsWith("WARNING:")) return "warning";
  if (/^(Traceback|ERROR\b)|Error: /.test(text)) return "error";
  if (/^Stage \d/.test(text)) return "stage";
  return "";
}

function appendLog(payload) {
  const pre = $("logs");
  if (payload.reset || payload.job_id !== state.log.jobId) {
    pre.replaceChildren();
    state.log.count = 0;
    state.log.stage = 0;
    state.log.started = false;
    updateWorkflowStage(0);
  }
  state.log.jobId = payload.job_id;
  state.log.next = payload.next;
  const lines = payload.lines || [];
  if (!lines.length) {
    if (!state.log.count && !pre.textContent) pre.textContent = "Console initialized. Awaiting dataset.";
    return;
  }
  if (!state.log.started) { pre.replaceChildren(); state.log.started = true; }
  const follow = $("log-follow").checked;
  const fragment = document.createDocumentFragment();
  let tail = "";
  for (const line of lines) {
    const span = document.createElement("span");
    const kind = logLineClass(line);
    span.className = kind ? `log-line ${kind}` : "log-line";
    span.textContent = line + "\n";
    fragment.append(span);
    const stage = line.match(/^Stage 0?(\d)\/05:/);
    if (stage) state.log.stage = Number(stage[1]);
    if (kind !== "verbose") tail = line;
  }
  pre.append(fragment);
  state.log.count += lines.length;
  while (pre.childElementCount > LOG_DOM_LIMIT) pre.firstElementChild.remove();
  $("log-count").textContent = `${state.log.count.toLocaleString()} lines${payload.trimmed ? ` · first ${payload.trimmed.toLocaleString()} trimmed` : ""}`;
  if (tail) $("log-tail").textContent = tail.split("\n")[0];
  updateWorkflowStage(state.log.stage);
  if (follow) { state.log.autoScrolling = true; pre.scrollTop = pre.scrollHeight; }
}

const WARNING_KINDS = [
  [/flats? from|using flats from/i, "Flats from another night"],
  [/temperature|more than 1 C|°C/i, "Temperature mismatch"],
  [/no celestial WCS|WCS was solved|plate solv/i, "No WCS solved"],
  [/without dark\/bias|without dark|bias subtraction/i, "Flat calibration incomplete"],
  [/\bgain\b|read noise|CCD-equation|sky-noise/i, "Noise model assumption"],
  [/SITELAT|SITELONG|BJD|airmass/i, "Site & timing metadata"],
];
function warningTitle(text) {
  for (const [pattern, title] of WARNING_KINDS) if (pattern.test(text)) return title;
  return "Pipeline warning";
}
function dismissedWarnings() {
  try { return new Set(JSON.parse(sessionStorage.getItem("neon-dismissed-warnings") || "[]")); } catch (_) { return new Set(); }
}
function renderWarnings(list = state.warnings) {
  state.warnings = list || [];
  const dismissed = dismissedWarnings();
  const visible = state.warnings.filter(text => !dismissed.has(text));
  const banner = $("warnings-banner");
  banner.hidden = !visible.length;
  $("warnings-count").textContent = visible.length;
  const listEl = $("warnings-list");
  listEl.replaceChildren();
  for (const text of visible) {
    const item = document.createElement("li");
    const title = document.createElement("b"); title.textContent = warningTitle(text);
    const detail = document.createElement("span"); detail.textContent = text.replace(/^WARNING:\s*/, "");
    item.append(title, detail);
    listEl.append(item);
  }
}
$("warnings-dismiss").addEventListener("click", () => {
  const dismissed = dismissedWarnings();
  state.warnings.forEach(text => dismissed.add(text));
  try { sessionStorage.setItem("neon-dismissed-warnings", JSON.stringify([...dismissed])); } catch (_) { /* in-memory only */ }
  renderWarnings();
});

function renderProgress(job) {
  const percent = Math.round((job.progress || 0) * 100);
  state.jobProgress = job.progress || 0;
  $("progress-fill").style.width = `${percent}%`;
  $("progress-label").textContent = `${percent}%`;
  $("topbar-progress-fill").style.width = `${percent}%`;
  const running = job.status === "running";
  $("topbar-job").classList.toggle("running", running);
  $("topbar-job-label").textContent = job.status === "idle" ? "Idle"
    : `${job.label} · ${running ? `${percent}%` : job.status}`;
}

async function pollJob() {
  if (state.pollBusy) return;
  state.pollBusy = true;
  try {
    const job = await request(`/api/job?since=${state.log.next}&job=${state.log.jobId ?? ""}`);
    state.jobStatus = job.status; state.jobLabel = job.label;
    appendLog(job);
    renderWarnings(job.warnings);
    renderProgress(job);
    updateReadiness();
    if (job.status === "running") await updateLiveProducts();
    setChip("job-chip", job.status.toUpperCase(), job.status === "error" ? "error" : "auto");
    if (job.status === "complete") {
      clearInterval(state.poller);
      state.poller = null;
      const result = job.result || {};
      if (state.jobMode === "calibration") refreshScout();
      if (result.kind === 'survey' || result.kind === 'survey_reference') {
        $("job-title").textContent = result.kind === 'survey_reference' ? 'Survey reference prepared' : 'Survey candidates ready for review';
        window.dispatchEvent(new CustomEvent('neon-survey-result', {detail:result}));
        return;
      }
      if (result.kind === 'epoch_survey' || result.kind === 'epoch_survey_archive') {
        $("job-title").textContent = result.kind === 'epoch_survey' ? 'Survey visits processed' : (result.written ? 'Epoch archive written' : 'Epoch archive plan ready');
        window.dispatchEvent(new CustomEvent('neon-job-finished', {detail:result}));
        return;
      }
      if (result.kind === 'calibration_inspection') {
        $("job-title").textContent = "Calibration frames inspected";
        window.dispatchEvent(new CustomEvent('neon-calibration-inspection', {detail: result}));
        return;
      }
      if (result.aavso_validation) {
        $("job-title").textContent = result.status === "blocked" ? "AAVSO validation needs review" : "AAVSO report ready for review";
        $("aavso-status").textContent = result.status === "blocked" ? result.issues.join("; ") : `${result.accepted} observations prepared; ${result.rejected_count} rejected. Review the validation file before submitting.`;
        $("aavso-links").replaceChildren();
        for (const [key, label] of [["aavso_report", "Extended report"], ["aavso_validation", "Validation details"]]) {
          if (!result[key]) continue;
          const link = document.createElement("a"); link.className = "button ghost"; link.textContent = label;
          link.href = `/api/artifact?path=${encodeURIComponent(result[key])}`; link.target = "_blank"; link.rel = "noopener";
          $("aavso-links").appendChild(link);
        }
        $("aavso-export").disabled = false;
        return;
      }
      if (!job.result) return;
      state.result = result;
      if (state.jobMode === "archive" || isArchiveResult(result)) {
        $("job-title").textContent = "Archive sync complete";
        renderArchiveResult(result);
      } else if (state.jobMode === "calibration" || result.aligned_stack || Array.isArray(result.frames)) {
        $("job-title").textContent = result.aligned_stack ? "Reference field ready · select stars" : "Exposures prepared · review quality";
        state.result = null;
        renderCalibrationResult(result);
      } else {
        $("job-title").textContent = "Photometry products generated";
        renderResult(result);
      }
    } else if (job.status === "error" || job.status === "stopped") {
      clearInterval(state.poller);
      state.poller = null;
      $("job-title").textContent = job.status === "stopped" ? "Stopped at a resumable checkpoint" : "Pipeline halted";
      $("aavso-export").disabled = false;
      if (state.jobMode === "aavso") $("aavso-status").textContent = job.error;
      if (state.jobMode === "inspection") window.dispatchEvent(new CustomEvent('neon-calibration-inspection', {detail: {error: job.error || job.status}}));
      if (job.error) alert(job.error);
      await scanOutputDirectory();
    } else if (job.status === "idle" && state.poller) {
      clearInterval(state.poller);
      state.poller = null;
    }
  } catch (error) {
    console.error(error);
  } finally {
    state.pollBusy = false; updateReadiness();
  }
}

$("logs").addEventListener("scroll", () => {
  const pre = $("logs");
  if (state.log.autoScrolling) { state.log.autoScrolling = false; return; }
  $("log-follow").checked = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 24;
});
$("log-follow").addEventListener("change", () => { if ($("log-follow").checked) $("logs").scrollTop = $("logs").scrollHeight; });
$("log-hide-verbose").addEventListener("change", () => {
  $("logs").classList.toggle("hide-verbose", $("log-hide-verbose").checked);
  storage.set("neon-log-hide-verbose", $("log-hide-verbose").checked ? "1" : "0");
});

function renderCalibrationResult(result) {
  if (state.hadCalibrationBefore && result.alignment_reference
      && state.referenceBeforeCalibration !== result.alignment_reference) {
    $("targets").value = "";
    $("comparisons").value = "";
    $("aavso-confirm").checked = false;
    $("catalog-links").replaceChildren();
    setSelectionStatus("Alignment reference changed. Select target and comparison stars again in the rebuilt preview.");
  }
  state.hadCalibrationBefore = false;
  state.calibrationResult = result;
  if (result.frames?.length) {
    request(`/api/live-products?output_dir=${encodeURIComponent($("output-path").value.trim())}`).then(live => { renderIntegration(live.integration); showLogFiles(live.log_files); }).catch(console.error);
  }
  restoreSelections(result);
  state.reviewLocked = state.jobStatus === "running";
  setChip("calibration-chip", "READY");
  $("product-dark").textContent = result.dark_correction === false ? "Skipped (zero correction)" : result.master_dark || "pending";
  $("product-flat").textContent = result.flat_correction === false ? "Skipped (unity correction)" : result.master_flat || "pending";
  $("product-calibrated").textContent = result.calibrated_dir || "pending";
  $("product-aligned").textContent = result.aligned_dir || "pending";
  $("product-stack").textContent = result.aligned_stack || "pending";
  const preset = normalizePreset(result.workflow_mode || result.science_preset || currentPreset());
  $("workflow-mode").value = preset;
  updateWorkflowMode();
  const isDso = preset === "dso";
  $("product-rms").textContent = isDso ? "Disabled for DSO color preset" : (result.variability_noise_ratio || "Select Update variability map for the noise-normalized view");
  if (result.color_products || result.imaging_products) {
    const imaging = result.color_products || result.imaging_products;
    const previewOnlyColor = imaging.color_note && imaging.color_mode !== "true";
    const ha = imaging.ha_blend;
    const haNote = ha
      ? `Hα ${ha.continuum_ratio != null ? `continuum-subtracted with ${ha.continuum} (${ha.matched_stars} stars)` : "not continuum-subtracted"}`
        + (ha.masked_stars ? `, ${ha.masked_stars} stars masked` : "")
        + ` and added to red${ha.blue_scale ? `, with its Hβ share (${ha.balmer}) to blue,` : ""}${ha.luminance_scale != null ? " and to luminance" : ""} at strength ${Number(ha.strength).toFixed(2)}.`
        + " Adjust it live with the Hα strength slider below; 0 shows plain RGB."
      : "";
    const hdrNote = Object.entries(imaging.hdr || {}).map(([filter, item]) =>
      `${filter} HDR: ${item.groups.map(g => `${g.frames} × ${g.exposure} s`).join(" + ")}, `
      + item.steps.map(s => `${s.short_exposure} s scaled ×${Number(s.scale).toFixed(2)} (${s.scale_method === "stars" ? `${s.matched_stars} stars` : s.scale_method}), ${s.replaced_pixels} core pixels replaced`).join("; ")
      + ".").join(" ");
    $("product-imaging").textContent = (previewOnlyColor ? `${imaging.color_note} · ` : "") + (ha ? "Hα blended · " : "")
      + (imaging.hdr ? "HDR · " : "") + (imaging.lrgb_stack || Object.values(imaging.channel_stacks || {}).join(" · "));
    $("imaging-color-note").hidden = !previewOnlyColor && !haNote && !hdrNote;
    $("imaging-color-note").textContent = [previewOnlyColor ? `${imaging.color_note}. Capture R frames for true color.` : "", haNote, hdrNote]
      .filter(Boolean).join(" ");
    showImagingPreview(imaging);
    $("dso-process-panel").classList.add("visible");
    if (imaging.processed) applyProcessOptions(imaging.processed.options);
  } else {
    $("product-imaging").textContent = isDso ? "Awaiting reviewed filter stacks" : SCIENCE_PRESETS[preset].product;
    $("imaging-preview-panel").classList.remove("visible");
    $("dso-process-panel").classList.remove("visible");
  }
  if (result.archive_summary) renderArchiveResult(result.archive_summary);
  else $("product-archive").textContent = result.archive_dir || "Not configured";
  if (result.stack_method) $("stack-method").value = result.stack_method;
  setPreviewImage("stack-preview", result.aligned_stack_preview);
  renderVariabilityPreview(result);
  $("stack-preview").dataset.frameWidth = result.preview_frame_width || "";
  $("stack-preview").dataset.frameHeight = result.preview_frame_height || "";
  $("rms-preview").dataset.frameWidth = result.preview_frame_width || "";
  $("rms-preview").dataset.frameHeight = result.preview_frame_height || "";
  $("stack-method").disabled = state.reviewLocked || !result.frames?.length;
  renderFrameQuality(result);
  const training = result.quality_ai;
  const keeps = (result.frames || []).filter(f => f.review_decision === "keep").length;
  const rejects = (result.frames || []).filter(f => f.review_decision === "exclude").length;
  const accuracy = training?.validation?.balanced_accuracy;
  $("quality-ai-status").textContent = `Explicit training labels: ${keeps} Keep / ${rejects} Reject. ` +
    (training?.message || "Review at least 10 of each class, 30 exposures total, then train locally.") +
    (Number.isFinite(accuracy) ? ` Held-out balanced accuracy: ${(accuracy*100).toFixed(1)}% on this sequence only.` : "");
  state.candidates = result.rms_candidates || [];
  renderCandidates(state.candidates);
  if (isDso) {
    $("vetting-summary").textContent = "DSO color preset does not run RMS candidate scouting or photometry.";
    setChip("scout-chip", "DSO COLOR", "neutral");
  } else if (result.vetting_summary) {
    const summary = result.vetting_summary;
    $("vetting-summary").textContent = `Reference sources ${summary.stack_sources} · likely variable ${summary.likely_variables} · review ${summary.review_sources} · median FWHM ${formatMetric(summary.median_fwhm)} px · FWHM span ${formatMetric(summary.fwhm_span)} px · WCS identities ${result.wcs_candidate_identities ? "locked" : "unavailable"}`;
    setChip("scout-chip", `${summary.likely_variables} LIKELY / ${summary.review_sources} REVIEW`, "neutral");
  } else {
    $("vetting-summary").textContent = result.aligned_stack ? "Reference field ready. Select stars and measure light curves; the candidate search is optional." : "Review exposures, then prepare the reference field for star selection.";
    setChip("scout-chip", result.aligned_stack ? "READY TO SELECT" : "AWAITING REFERENCE", result.aligned_stack ? "good" : "neutral");
  }
  updateReadiness();
}

function renderArchiveResult(result) {
  if (!result) return;
  $("product-archive").textContent = `${result.copied_files ?? 0} copied · ${result.skipped_files ?? 0} current · ${result.archive_dir || "archive"}`;
}

function formatMetric(value, digits = 2) {
  return Number.isFinite(value) ? Number(value).toFixed(digits) : "--";
}

function frameFilename(frame) {
  return frame.aligned.split(/[\\/]/).pop();
}

// Frame review lives in review.js; these wrappers keep the original entry points.
function resetFrameQuality(message) {
  if (window.NeonReview) window.NeonReview.reset(message);
  else $("quality-summary").textContent = message;
}

function renderFrameQuality(result) {
  if (window.NeonReview) window.NeonReview.render(result);
}

async function finalizeFrameReview() {
  try {
    if (state.reviewLocked) throw new Error("Wait for the active operation to finish before preparing the reference field.");
    const outputDir = $("output-path").value.trim();
    if (!outputDir) throw new Error("Set the output directory containing the calibrated products.");
    const stackMethod = $("stack-method").value || "median";
    const stackOptions = currentPreset() === "dso"
      ? { drizzle: Number($("stack-drizzle").value), drizzle_pixfrac: Number($("stack-pixfrac").value),
          channel_map: $("stack-channel-map").value } : undefined;
    await request("/api/review/finalize", {
      method: "POST",
      body: JSON.stringify({ output_dir: outputDir, stack_method: stackMethod, stack_options: stackOptions }),
    });
    state.jobMode = "calibration";
    state.reviewLocked = true;
    $("job-title").textContent = "Preparing reference field for star selection";
    setChip("job-chip", "RUNNING");
    setChip("quality-chip", "REBUILDING");
    startPolling();
  } catch (error) {
    alert(error.message);
  }
}

function selectTarget(x, y, label = "FRAME-TARGET", ra = null, dec = null) {
  appendSelection("targets", label, x, y);
  const sky = Number.isFinite(ra) && Number.isFinite(dec) ? ` · RA=${Number(ra).toFixed(6)} Dec=${Number(dec).toFixed(6)}` : "";
  setSelectionStatus(`Selected target · ${label} · x=${Number(x).toFixed(2)} y=${Number(y).toFixed(2)}${sky}`);
}

function renderCandidates(candidates = []) {
  const list = $("candidate-list");
  list.replaceChildren();
  if (!candidates.length) {
    list.innerHTML = "<p>No vetted variable candidates found. Click the reference field to select a source manually or inspect the quality metrics.</p>";
    return;
  }
  for (const candidate of candidates) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `candidate-button ${candidate.status}`;
    const sky = Number.isFinite(candidate.ra_deg) ? `RA ${candidate.ra_deg.toFixed(6)} · Dec ${candidate.dec_deg.toFixed(6)}` : "WCS identity unavailable";
    const flags = candidate.flags.length ? candidate.flags.join(", ") : "quality checks passed";
    const status = candidate.status === "likely_variable" ? "Likely variable" : "Review";
    const text = document.createElement("span");
    text.textContent = `${candidate.label} · x=${candidate.x.toFixed(1)} y=${candidate.y.toFixed(1)}`;
    const small = document.createElement("small"); small.textContent = `${sky} · ${flags}`; text.append(small);
    const badge = document.createElement("em"); badge.textContent = `${status} · ${candidate.variability_score.toFixed(1)}`;
    button.append(text, badge);
    button.addEventListener("click", () => {
      const preview = $("stack-preview");
      if (preview.dataset.wcsReady !== "true") { setSelectionStatus("Plate solving must succeed before star selection."); return; }
      showSelectedStar(preview.dataset.previewPath, candidate.x, candidate.y);
      selectTarget(candidate.x, candidate.y, candidate.label, candidate.ra_deg, candidate.dec_deg);
    });
    list.appendChild(button);
  }
}

function selectFromPreview(event) {
  if (event.button !== 0) return;
  if (event.currentTarget.dataset.wcsReady !== "true") { setSelectionStatus("Plate solving must succeed before star selection."); return; }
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
  const x = Math.max(0, Math.min(frameWidth - 1, imageX / renderedWidth * frameWidth));
  const y = Math.max(0, Math.min(frameHeight - 1, frameHeight - 1 - imageY / renderedHeight * frameHeight));
  // The zoom follows every click; in "zoom first" mode the star is placed there instead.
  if (window.NeonZoom) window.NeonZoom.show(x, y);
  if ($("click-mode")?.value === "zoom" && !event.shiftKey) {
    setSelectionStatus("Zoomed in. Click the star in the zoom view, then add it as a target or comparison.");
    return;
  }
  showSelectedStar(image.dataset.previewPath, x, y);
  const isTarget = event.shiftKey || $("selection-role").value === "target";
  const candidate = findNearestCandidate(x, y);
  const label = candidate?.label || (isTarget ? `TARGET-${new Date().getTime()}` : `COMP-${new Date().getTime()}`);
  appendSelection(isTarget ? "targets" : "comparisons", label, x, y);
  if (candidate && Number.isFinite(candidate.ra_deg) && Number.isFinite(candidate.dec_deg)) {
    setSelectionStatus(`Added ${isTarget ? "target" : "comparison"} · ${label} · RA=${candidate.ra_deg.toFixed(6)} Dec=${candidate.dec_deg.toFixed(6)}`);
  } else {
    setSelectionStatus(`Added ${isTarget ? "target" : "comparison"} · x=${x.toFixed(2)} y=${y.toFixed(2)}`);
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
  const message = `RMS diagnostic only · target percentile ${percentile} · target/comparison ${ratio}×`;
  $("vetting-summary").textContent = `${message} · ${rms.interpretation || ""}`;
  setSelectionStatus(message);
  setChip("scout-chip", `RMS ${String(rms.evidence_level || "CHECK").toUpperCase()}`, "neutral");
}

function finderSummary(finder) {
  if (!finder) return "";
  const parts = [];
  if (finder.vsx_match) parts.push(`VSX ${finder.vsx_match.name} ${finder.vsx_match.offset_arcsec.toFixed(2)}″ away`);
  if (finder.gaia_match) parts.push(`Gaia DR3 ${finder.gaia_match.id} (G ${finder.gaia_match.g.toFixed(2)}${finder.gaia_match.variable ? ", variable" : ""}) ${finder.gaia_match.offset_arcsec.toFixed(2)}″ away`);
  if (Number.isFinite(finder.change_vs_field_mag)) parts.push(`changed ${finder.change_vs_field_mag >= 0 ? "+" : ""}${finder.change_vs_field_mag.toFixed(2)} mag between nights relative to field stars`);
  return parts.join(" · ");
}

function renderTargetResult(targetResult) {
  $("periodogram-button").disabled = !targetResult?.csv;
  $("aas-plot-button").disabled = !targetResult?.csv;
  $("package-button").disabled = !targetResult?.csv;
  $("meridian-note").textContent = targetResult?.meridian_flip?.transitions?.length
    ? targetResult.meridian_flip.note : "";
  if (!targetResult) {
    drawQuicklook([]);
    $("summary-image").removeAttribute("src");
    $("diagnostic-image").removeAttribute("src");
    $("finder-image").removeAttribute("src");
    $("finder-summary").textContent = "";
    $("report-select").innerHTML = '<option>No reports yet</option>';
    $("photometry-csv-select").innerHTML = '<option value="">No photometry CSV yet</option>';
    $("csv-link").removeAttribute("href");
    $("csv-link").classList.add("disabled");
    return;
  }
  drawQuicklook(targetResult.measurements || []);
  const noise = targetResult.noise_diagnostics;
  $("noise-floor-summary").textContent = noise?.groups?.length
    ? noise.groups.map(group => `${group.filter_name || "Single filter"}, segment ${group.meridian_segment+1}: comparison scatter ≈ ${group.approx_mmag.toFixed(1)} mmag (${group.exposures} exposures). ${group.note}` +
        (group.time_bins?.length ? ` Time-bin β: ${group.time_bins.map(bin => `${bin.exposures_per_bin} exposures → ${bin.median_beta.toFixed(2)}`).join(", ")} (values above 1 suggest correlated noise).` : "") +
        (group.status === "review_comparisons" ? " Review comparison-star scatter outliers." : "")).join("\n") + "\n" + noise.interpretation
    : noise?.reason || "Comparison noise diagnostics unavailable.";
  const aiMeasured = (targetResult.measurements || []).filter(m => Number.isFinite(m.ai_reject_score));
  const aiFlagged = aiMeasured.filter(m => m.ai_quality_suggestion === "review").length;
  $("lightcurve-ai-summary").textContent = aiMeasured.length
    ? `Local quality AI: ${aiFlagged} of ${aiMeasured.length} measured exposures suggested for review. No points were removed or adjusted; scores are included in the CSV.`
    : "Local quality AI: no trained model applied. Scientific measurements are available independently.";
  renderRmsConfirmation(targetResult);
  setPreviewImage("summary-image", targetResult.summary_plot);
  if (targetResult.finder_chart) setPreviewImage("finder-image", targetResult.finder_chart);
  else $("finder-image").removeAttribute("src");
  $("finder-summary").textContent = finderSummary(targetResult.finder);
  const select = $("report-select");
  select.replaceChildren();
  const diagnosticImages = targetResult.diagnostic_images || [];
  if (diagnosticImages.length) {
    for (const [index, path] of diagnosticImages.entries()) {
      const option = document.createElement("option");
      option.value = path;
      option.textContent = `Frame ${String(index + 1).padStart(3, "0")}`;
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
    // Every light curve of the run (or of a reopened output folder) is offered; choosing one selects that target.
    const csvSelect = $("photometry-csv-select");
    csvSelect.replaceChildren();
    for (const [index, item] of resultTargets().entries()) {
      if (!item.csv) continue;
      const option = document.createElement("option");
      option.value = item.csv;
      option.dataset.target = String(index);
      const filters = item.filter_names?.length ? ` · ${item.filter_names.join(",")}` : "";
      option.textContent = `${item.target?.label || `TARGET-${index + 1}`}${filters} · ${item.detrended ? "detrended" : "raw"}`;
      csvSelect.appendChild(option);
    }
    csvSelect.value = targetResult.csv;
    const filterSelect = $("analysis-filter");
    filterSelect.replaceChildren();
    for (const name of (targetResult.filter_names?.length ? targetResult.filter_names : [""])) {
      const filterOption = document.createElement("option");
      filterOption.value = name; filterOption.textContent = name || "Single available filter";
      filterSelect.append(filterOption);
    }
    setChip("periodogram-chip", "CSV READY");
  } else {
    csv.removeAttribute("href");
    csv.classList.add("disabled");
    $("photometry-csv-select").innerHTML = '<option value="">No photometry CSV yet</option>';
    setChip("periodogram-chip", "AWAITING CSV", "neutral");
  }
  updatePlotViews();
}

function renderResult(result) {
  if (result.archive_summary) renderArchiveResult(result.archive_summary);
  state.result = result;
  const targetSelect = $("target-result-select");
  targetSelect.replaceChildren();
  const targetResults = resultTargets(result);
  for (const [index, targetResult] of targetResults.entries()) {
    const option = document.createElement("option");
    option.value = String(index);
    const label = targetResult.target?.label || `TARGET-${index + 1}`;
    const filters = targetResult.filter_names?.length ? ` · ${targetResult.filter_names.join(",")}` : "";
    option.textContent = `${label}${filters}`;
    targetSelect.appendChild(option);
  }
  targetSelect.value = "0";
  renderTargetResult(targetResults[0]);
  updateReadiness();
}

function drawQuicklook(measurements = []) {
  const canvas = $("quicklook");
  const ctx = canvas.getContext("2d");
  const width = canvas.width, height = canvas.height;
  const ink = cssVar("--text") || "#0b0b0b", muted = cssVar("--text-2") || "#52514e";
  const grid = cssVar("--grid") || "#e1e0d9", axis = cssVar("--baseline") || "#c3c2b7";
  const surface = cssVar("--chart-surface") || "#fcfcfb", series = cssVar("--series-1") || "#2a78d6";
  const font = cssVar("--font-sans") || "system-ui";
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = surface; ctx.fillRect(0, 0, width, height);
  ctx.font = `17px ${font}`;
  if (!measurements.length) { ctx.fillStyle = muted; ctx.fillText(`${SCIENCE_PRESETS[currentPreset()].quicklook}: awaiting photometry products…`, 100, height / 2); return; }
  const hasTime = measurements.every((item) => Number.isFinite(item.jd));
  const origin = hasTime ? Math.min(...measurements.map(m=>m.jd)) : 0;
  const times = measurements.map((item,index) => hasTime ? item.jd-(timeAxis()==='elapsed'?origin:0) : index+1);
  const xLabel = hasTime ? (timeAxis()==='jd' ? 'Julian Date [UTC days]' : 'Time since start [days]') : 'Frame index [timestamps unavailable]';
  const aperture = measurements.map((item) => Number.isFinite(item.relative_aperture_flux) ? item.relative_aperture_flux : NaN);
  const detrended = measurements.map((item) => Number.isFinite(item.relative_aperture_detrended_flux) ? item.relative_aperture_detrended_flux : NaN);
  const magnitude = measurements.map((item) => Number.isFinite(item.relative_aperture_flux) && item.relative_aperture_flux > 0 ? -2.5 * Math.log10(item.relative_aperture_flux) : NaN);
  const useDetrended = currentPreset() === "exoplanet_transit" && detrended.some((value) => Number.isFinite(value));
  const showMagnitude = $("quicklook-quantity").value === 'magnitude';
  const displayed = showMagnitude ? magnitude : (useDetrended ? detrended : aperture);
  const values = displayed.filter(Number.isFinite);
  if (!values.length) return;
  // Errors for whiskers (flux, or magnitude via 1.0857 * err / flux).
  const fluxErrors = measurements.map(item => useDetrended ? item.relative_aperture_detrended_flux_err : item.relative_aperture_flux_err);
  const errors = displayed.map((value, i) => {
    const e = Number(fluxErrors[i]);
    if (!Number.isFinite(e) || e <= 0 || !Number.isFinite(value)) return NaN;
    return showMagnitude ? 1.0857 * e / Math.max(aperture[i], 1e-12) : e;
  });
  // Robust y range: 0.5-99.5 percentiles, so a few outliers cannot flatten the curve.
  const sorted = [...values].sort((a, b) => a - b);
  const pick = (q) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))];
  let yLow = sorted.length > 40 ? pick(0.005) : sorted[0], yHigh = sorted.length > 40 ? pick(0.995) : sorted[sorted.length - 1];
  if (yHigh <= yLow) { const pad = Math.max(Math.abs(yLow) * 0.01, 1e-4); yLow -= pad; yHigh += pad; }
  const ySpan = yHigh - yLow; yLow -= 0.1 * ySpan; yHigh += 0.1 * ySpan;
  // Large x values (Julian Dates) are shown as an offset.
  const finiteTimes = times.filter(Number.isFinite);
  const offset = Math.min(...finiteTimes.map(Math.abs)) >= 1e4 ? Math.floor(Math.min(...finiteTimes)) : 0;
  const shifted = times.map(t => t - offset);
  const axisLabel = offset ? xLabel.replace(' [', ` − ${offset} [`) : xLabel;
  // One panel per night: split the axis at gaps (>0.2 day, >12% of span, >20 samplings).
  const order = shifted.map((t, i) => [t, i]).filter(([t]) => Number.isFinite(t)).sort((a, b) => a[0] - b[0]);
  const diffs = order.slice(1).map(([t], k) => t - order[k][0]);
  const positive = diffs.filter(d => d > 0).sort((a, b) => a - b);
  const median = positive.length ? positive[Math.floor(positive.length / 2)] : 0;
  const span = order.length ? order[order.length - 1][0] - order[0][0] : 0;
  const threshold = Math.max(20 * median, 0.12 * span, hasTime ? 0.2 : 0);
  const ranges = [];
  let start = order.length ? order[0][0] : 0;
  diffs.forEach((d, k) => { if (span > 0 && d > threshold) { ranges.push([start, order[k][0]]); start = order[k + 1][0]; } });
  ranges.push([start, order.length ? order[order.length - 1][0] : 1]);
  const plot = { x0: 96, y0: 70, x1: width - 30, y1: height - 70 };
  const gap = 16, total = ranges.reduce((s, [a, b]) => s + (b - a), 0) || 1;
  const widths = ranges.map(([a, b]) => Math.max(b - a, 0.15 * total));
  const usable = plot.x1 - plot.x0 - gap * (ranges.length - 1), sum = widths.reduce((s, w) => s + w, 0);
  let cursor = plot.x0;
  const segments = ranges.map(([a, b], k) => {
    const pad = b > a ? 0.03 * (b - a) : 0.5;
    const seg = { lo: a - pad, hi: b + pad, p0: cursor, p1: cursor + widths[k] / sum * usable };
    cursor = seg.p1 + gap; return seg;
  });
  const px = (t) => { for (const s of segments) if (t >= s.lo && t <= s.hi) return s.p0 + (t - s.lo) * (s.p1 - s.p0) / (s.hi - s.lo); return null; };
  const py = (v) => { const f = (v - yLow) / (yHigh - yLow); return showMagnitude ? plot.y0 + f * (plot.y1 - plot.y0) : plot.y1 - f * (plot.y1 - plot.y0); };
  const niceTicks = (lo, hi, count) => {
    // The round step whose tick count is closest to the request (ties: coarser), as in plot_axes.nice_ticks.
    const raw = (hi - lo) / Math.max(count - 1, 1), mag = Math.pow(10, Math.floor(Math.log10(raw)));
    let best = null;
    const steps = [...new Set([1, 2, 2.5, 5].flatMap(f => [mag / 10, mag, mag * 10].map(m => f * m)))].sort((a, b) => a - b);
    for (const step of steps) {
      const ticks = []; for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + step * 1e-6; t += step) ticks.push(t);
      if (!ticks.length) continue;
      const score = Math.abs(ticks.length - count);
      if (!best || score <= best.score) best = { score, ticks, step };
    }
    if (!best) return [];
    const step = best.step, exponent = Math.floor(Math.log10(step) + 1e-9), unit = Math.pow(10, exponent);
    const decimals = Math.max(0, -exponent + (Math.abs(step / unit - 2.5) < 1e-6 ? 1 : 0));
    return best.ticks.map(t => [t, Math.abs(t) < step * 1e-6 ? '0' : t.toFixed(Math.min(decimals, 8))]);
  };
  ctx.font = `15px ${font}`;
  ctx.lineWidth = 1;
  for (const [tick, label] of niceTicks(yLow, yHigh, 5)) {
    const y = py(tick);
    ctx.strokeStyle = grid;
    for (const s of segments) { ctx.beginPath(); ctx.moveTo(s.p0, y); ctx.lineTo(s.p1, y); ctx.stroke(); }
    ctx.fillStyle = muted; ctx.textAlign = "right"; ctx.fillText(label, plot.x0 - 10, y + 5); ctx.textAlign = "left";
  }
  segments.forEach((s, k) => {
    ctx.strokeStyle = axis;
    ctx.beginPath(); ctx.moveTo(s.p0, plot.y1); ctx.lineTo(s.p1, plot.y1); ctx.stroke();
    ctx.fillStyle = muted; ctx.textAlign = "center";
    for (const [tick, label] of niceTicks(s.lo, s.hi, Math.max(2, Math.floor((s.p1 - s.p0) / 120)) + 1)) {
      const x = s.p0 + (tick - s.lo) * (s.p1 - s.p0) / (s.hi - s.lo);
      ctx.beginPath(); ctx.moveTo(x, plot.y1); ctx.lineTo(x, plot.y1 + 5); ctx.stroke();
      ctx.fillText(label, Math.min(Math.max(x, s.p0 + 18), s.p1 - 18), plot.y1 + 22);
    }
    ctx.textAlign = "left";
    if (k) { const x = s.p0 - gap / 2; ctx.strokeStyle = muted; for (const dx of [-4, 4]) { ctx.beginPath(); ctx.moveTo(x + dx - 4, plot.y1 + 6); ctx.lineTo(x + dx + 4, plot.y1 - 6); ctx.stroke(); } }
  });
  // One series per filter (fixed slot order); dense nights get binned medians on top.
  const filters = [...new Set(measurements.map(item => item.filter_name || "Unfiltered"))];
  const colorFor = (name) => { const slot = filters.indexOf(name); return slot < 3 ? (cssVar(`--series-${slot + 1}`) || series) : cssVar("--series-other"); };
  for (const name of filters) {
    const indices = displayed.map((_, index) => index).filter(index => (measurements[index].filter_name || "Unfiltered") === name && Number.isFinite(displayed[index]))
      .sort((a, b) => shifted[a] - shifted[b]);
    const color = colorFor(name), radius = indices.length > 250 ? 2 : 3.5;
    ctx.globalAlpha = indices.length > 250 ? 0.55 : 1;
    for (const index of indices) {
      const x = px(shifted[index]); if (x === null) continue;
      const y = py(displayed[index]);
      if (y < plot.y0 || y > plot.y1) {
        const edge = y < plot.y0 ? plot.y0 : plot.y1, dir = y < plot.y0 ? 1 : -1;
        ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(x - 4, edge + dir * 7); ctx.lineTo(x + 4, edge + dir * 7); ctx.lineTo(x, edge); ctx.fill(); continue;
      }
      if (Number.isFinite(errors[index])) {
        const half = Math.abs(errors[index] * (plot.y1 - plot.y0) / (yHigh - yLow));
        ctx.strokeStyle = color; ctx.beginPath(); ctx.moveTo(x, Math.max(plot.y0, y - half)); ctx.lineTo(x, Math.min(plot.y1, y + half)); ctx.stroke();
      }
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1;
    for (const s of segments) {
      const inside = indices.filter(i => shifted[i] >= s.lo && shifted[i] <= s.hi);
      if (inside.length < 60) continue;
      const size = Math.max(5, Math.floor(inside.length / 30));
      for (let k = 0; k + size / 2 < inside.length; k += size) {
        const chunk = inside.slice(k, k + size); if (chunk.length < 3) continue;
        const med = (arr) => { const a = [...arr].sort((p, q) => p - q); return a[Math.floor(a.length / 2)]; };
        const x = px(med(chunk.map(i => shifted[i]))), y = py(med(chunk.map(i => displayed[i])));
        if (x === null || y < plot.y0 || y > plot.y1) continue;
        ctx.beginPath(); ctx.arc(x, y, 5.5, 0, Math.PI * 2); ctx.fillStyle = surface; ctx.fill();
        ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fillStyle = ink; ctx.fill();
      }
    }
  }
  ctx.font = `16px ${font}`;
  ctx.fillStyle = muted;
  ctx.fillText(showMagnitude ? 'Relative magnitude (brighter up)' : useDetrended ? 'Detrended aperture flux' : 'Aperture flux ratio', plot.x0, plot.y0 - 30);
  // Legend: colored key beside text-colored labels, plus the binned-median key.
  let lx = plot.x1;
  ctx.textAlign = "right";
  const keys = [...filters.map(name => [name, colorFor(name), 4]), ["Binned median", ink, 5]];
  for (const [name, color, r] of [...keys].reverse()) {
    ctx.fillStyle = ink; ctx.fillText(name, lx, plot.y0 - 30);
    const labelWidth = ctx.measureText(name).width;
    ctx.beginPath(); ctx.arc(lx - labelWidth - 12, plot.y0 - 36, r, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
    lx -= labelWidth + 34;
  }
  ctx.textAlign = "left";
  ctx.fillStyle = muted;
  ctx.fillText(axisLabel + (segments.length > 1 ? '  (one panel per night)' : ''), plot.x0, height - 16);
  ctx.save(); ctx.translate(22, (plot.y0+plot.y1)/2); ctx.rotate(-Math.PI/2); ctx.textAlign='center';
  ctx.fillText(showMagnitude ? 'Relative magnitude [mag]' : 'Flux ratio [dimensionless]', 0, 0); ctx.restore();
}

/* ---------------- theme ---------------- */
const THEME_MODES = ["auto", "light", "dark"];
const THEME_ICONS = {
  auto: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path class="fill" d="M12 3a9 9 0 0 1 0 18z"/></svg>',
  light: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
  dark: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/></svg>',
};
function applyTheme(mode) {
  if (mode === "light" || mode === "dark") document.documentElement.dataset.theme = mode;
  else { delete document.documentElement.dataset.theme; mode = "auto"; }
  storage.set("neon-theme", mode);
  const button = $("theme-toggle");
  const label = mode === "auto" ? "Color theme: follow system" : `Color theme: ${mode}`;
  button.innerHTML = THEME_ICONS[mode];
  button.dataset.mode = mode;
  button.setAttribute("aria-label", `${label} (click to change)`);
  button.title = label;
  window.dispatchEvent(new Event("neon-theme"));
}
$("theme-toggle").addEventListener("click", () => {
  const current = THEME_MODES.indexOf($("theme-toggle").dataset.mode || "auto");
  applyTheme(THEME_MODES[(current + 1) % THEME_MODES.length]);
});
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => window.dispatchEvent(new Event("neon-theme")));
window.addEventListener("neon-theme", () => drawQuicklook(selectedResult()?.measurements || []));

/* ---------------- startup diagnostics and output-folder checks ---------------- */
function diagnosticRow(status, label, value, detail = "") {
  const row = document.createElement("div");
  const icon = document.createElement("span");
  icon.className = `status-icon ${status}`;
  icon.textContent = { good: "✓", warn: "!", critical: "×", info: "i" }[status];
  icon.setAttribute("aria-label", { good: "OK", warn: "Warning", critical: "Problem", info: "Info" }[status]);
  const dt = document.createElement("dt"); dt.textContent = label;
  const dd = document.createElement("dd"); dd.textContent = value;
  if (detail) { const small = document.createElement("small"); small.textContent = detail; dd.append(small); }
  row.append(icon, dt, dd);
  return row;
}

function outputFolderStatus(output) {
  if (!output?.path) return ["info", "Output folder", "Not set yet", "Choose a local folder with room for ~40 GB of intermediates on full runs."];
  if (output.cloud_provider) return ["warn", "Output folder", `Inside ${output.cloud_provider}`, "Full runs write about 40 GB of calibrated and aligned intermediates; the sync client will try to upload all of it. Use a local folder outside synced storage."];
  if (Number.isFinite(output.free_gb) && output.free_gb < 50) return ["warn", "Output folder", `${output.free_gb} GB free`, "Full runs can write about 40 GB of intermediates."];
  return ["good", "Output folder", "Local folder", Number.isFinite(output.free_gb) ? `${output.free_gb} GB free on this drive` : ""];
}

async function loadDiagnostics(refresh = false) {
  setChip("diagnostics-chip", "Checking…", "running");
  try {
    const report = await request(`/api/diagnostics?${refresh ? "refresh=1&" : ""}output_dir=${encodeURIComponent($("output-path").value.trim())}`);
    const rows = [];
    const missing = Object.entries(report.packages).filter(([, version]) => !version).map(([name]) => name);
    rows.push(diagnosticRow("good", "Python", `${report.python.version} (${report.python.implementation})`, report.python.executable));
    rows.push(diagnosticRow(missing.length ? "critical" : "good", "Scientific packages",
      Object.entries(report.packages).map(([name, version]) => `${name} ${version || "missing"}`).join(" · "),
      missing.length ? `Install ${missing.join(", ")} (see environment.yml).` : ""));
    rows.push(diagnosticRow(report.native.accelerated ? "good" : "info", "C++ accelerator",
      report.native.accelerated ? "Loaded" : "Not loaded",
      report.native.accelerated ? "" : "Using the Python/numpy core: same results, slower. Build it with scripts\\build_native.cmd."));
    const solver = report.plate_solver;
    rows.push(diagnosticRow(solver.found ? "good" : "warn", "Plate solver",
      solver.found ? `${solver.kind === "astap" ? "ASTAP" : solver.kind}` : "Not found",
      solver.found ? solver.executable : "WCS solving will fail. Install ASTAP (with a star database) or astrometry.net solve-field."));
    if (solver.kind === "astap") {
      const db = solver.astap_database || {};
      rows.push(diagnosticRow(db.found ? "good" : "warn", "ASTAP star database",
        db.found ? `${db.files} file(s) · ${db.families.join(", ").toUpperCase()}` : "No *.1476 / *.290 files",
        db.found ? db.folder : `Install a star database (e.g. D50 or D05) next to ASTAP in ${db.folder}.`));
    }
    rows.push(diagnosticRow("info", "Environment", report.platform.wsl ? "WSL (Linux under Windows)" : `${report.platform.system} ${report.platform.release}`,
      report.platform.wsl ? "Windows ASTAP installs are found under /mnt/c." : ""));
    rows.push(diagnosticRow(...outputFolderStatus(report.output)));
    $("diagnostics-body").replaceChildren(...rows);
    const issues = rows.filter(row => row.querySelector(".status-icon.warn, .status-icon.critical")).length;
    setChip("diagnostics-chip", issues ? `${issues} to review` : "All checks passed", issues ? "warn" : "good");
    $("diagnostics-summary").textContent = issues
      ? "Some checks need attention before a full run. Details below."
      : "Python, dependencies, plate solver and output folder look ready.";
    $("engine-label").textContent = report.native.accelerated ? "C++ accelerator" : "Python core";
  } catch (error) {
    setChip("diagnostics-chip", "Check failed", "error");
    $("diagnostics-summary").textContent = `Diagnostics unavailable: ${error.message}`;
  }
}
$("diagnostics-refresh").addEventListener("click", () => loadDiagnostics(true));

let pathCheckRequest = 0;
async function checkOutputPath() {
  const path = $("output-path").value.trim();
  const current = ++pathCheckRequest;
  const warning = $("output-path-warning");
  if (!path) { warning.hidden = true; return; }
  try {
    const report = await request(`/api/path-check?path=${encodeURIComponent(path)}`);
    if (current !== pathCheckRequest) return;
    const [status, , value, detail] = outputFolderStatus(report);
    warning.hidden = status !== "warn";
    warning.textContent = status === "warn" ? `${value}: ${detail}` : "";
  } catch (error) { warning.hidden = true; }
}

/* ---------------- section navigation highlight ---------------- */
function watchSections() {
  const links = new Map([...document.querySelectorAll(".side-nav a[data-section]")].map(link => [link.dataset.section, link]));
  const visible = new Map();
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) visible.set(entry.target.id, entry.isIntersecting ? entry.boundingClientRect.top : null);
    const current = [...visible.entries()].filter(([, top]) => top !== null).sort((a, b) => Math.abs(a[1] - 90) - Math.abs(b[1] - 90))[0];
    if (!current) return;
    links.forEach((link, id) => link.classList.toggle("active", id === current[0]));
  }, { rootMargin: "-80px 0px -55% 0px" });
  links.forEach((_, id) => { const section = $(id); if (section) observer.observe(section); });
}

document.querySelectorAll('.plot-time-axis').forEach(el => el.addEventListener('change', async event => {
  state.plotTimeAxis = event.target.value;
  storage.set('neon-plot-time-axis', timeAxis());
  document.querySelectorAll('.plot-time-axis').forEach(select => select.value=timeAxis());
  drawQuicklook(selectedResult()?.measurements || []);
  const updates = [updatePlotViews()];
  if ($('periodogram-image').getAttribute('src')) updates.push(runPeriodogram());
  if ($('aas-plot-image').getAttribute('src')) updates.push(createAasPlot());
  await Promise.all(updates);
}));
$('quicklook-quantity').addEventListener('change', () => drawQuicklook(selectedResult()?.measurements || []));
const plotDialog = document.createElement('dialog'); plotDialog.className='plot-enlarged';
plotDialog.innerHTML='<form method="dialog"><button class="button">Close enlarged plot</button></form><label class="field"><span>Zoom</span><input type="range" min="75" max="250" value="100" step="25"></label><div style="overflow:auto;max-height:78vh"><img alt="Enlarged scientific plot"></div>';
document.body.append(plotDialog);
plotDialog.querySelector('input').addEventListener('input', event => plotDialog.querySelector('img').style.width=`${event.target.value}%`);
document.querySelectorAll('.report-grid img, .analysis-output-grid img').forEach(img => {
  img.tabIndex=0; img.title='Click to enlarge and zoom';
  const open=()=>{ if(!img.getAttribute('src'))return; plotDialog.querySelector('img').src=img.src; plotDialog.showModal(); };
  img.addEventListener('click', open); img.addEventListener('keydown', event=>{if(event.key==='Enter')open();});
});
$("demo-button").addEventListener("click", loadDemo);
document.querySelectorAll(".sample-test-button[data-sample-preset]").forEach((button) => {
  button.addEventListener("click", () => loadSampleTest(button.dataset.samplePreset));
});
$("scan-button").addEventListener("click", scan);
$("root-path").addEventListener("keydown", (event) => { if (event.key === "Enter") scan(); });
$("scan-output-button").addEventListener("click", scanOutputDirectory);
$("resume-button").addEventListener("click", resumeProducts);
$("stop-button").addEventListener("click", stopActiveJob);
$("archive-button").addEventListener("click", syncArchive);
$("calibrate-button").addEventListener("click", runCalibration);
$("finalize-review").addEventListener("click", finalizeFrameReview);
$("proc-run").addEventListener("click", runDsoProcessing);
$("imaging-view").addEventListener("change", () => {
  const imaging = state.calibrationResult?.color_products || state.calibrationResult?.imaging_products;
  if (imaging) showImagingPreview(imaging);
});
document.querySelectorAll(".process-grid input[type=range]").forEach(input => input.addEventListener("input", () => {
  const out = document.querySelector(`.process-grid output[data-for="${input.id}"]`);
  if (out) out.textContent = Number(input.value).toFixed(2);
}));
$("photometry-button").addEventListener("click", runPhotometry);
$("periodogram-button").addEventListener("click", runPeriodogram);
$("package-button").addEventListener("click", generatePackage);
$("periodogram-method").addEventListener("change", updatePeriodOptions);
$("transit-lookup").addEventListener("click", lookupPlanet);
$("transit-planet").addEventListener("keydown", event => { if (event.key === "Enter") lookupPlanet(); });
$("transit-planet").addEventListener("input", () => {
  if (state.transitLookup && state.transitLookup.planet !== $("transit-planet").value.trim()) state.transitLookup = null;
});
updatePeriodOptions();
$("aas-plot-button").addEventListener("click", createAasPlot);
$("batch-export").addEventListener("click", () => exportBatch(false));
$("batch-submit").addEventListener("click", () => exportBatch(true));
$("report-select").addEventListener("change", () => updatePlotViews(true));
$("target-result-select").addEventListener("change", (event) => {
  const targets = resultTargets();
  const selected = targets[Number(event.target.value)];
  renderTargetResult(selected);
});
$("photometry-csv-select").addEventListener("change", (event) => {
  const index = event.target.selectedOptions[0]?.dataset.target;
  if (index === undefined) return;
  $("target-result-select").value = index;
  renderTargetResult(resultTargets()[Number(index)]);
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

["targets", "comparisons"].forEach(id => $(id).addEventListener("input", () => { updateReadiness(); saveSelections(); }));
$("clear-selections").addEventListener("click", () => {
  $("targets").value = ""; $("comparisons").value = "";
  saveSelections(); updateReadiness(); setSelectionStatus("Selections cleared. Choose what a click adds, then select stars.");
});
$("quality-ai-train").addEventListener("click", async () => {
  if (state.submitting) return;
  state.submitting = true; updateReadiness();
  try {
    await request("/api/quality/train", {method: "POST",body: JSON.stringify({output_dir: $("output-path").value.trim()})});
    state.jobMode = "calibration"; state.jobLabel = "Local quality model training";
    $("job-title").textContent = "Training local quality model"; startPolling();
  } catch (error) { alert(error.message); }
  finally { state.submitting = false; updateReadiness(); }
});
$("variability-view").addEventListener("change", () => renderVariabilityPreview(state.calibrationResult || {}));
$("noise-map-button").addEventListener("click", async () => {
  if (state.submitting) return;
  state.submitting = true; updateReadiness();
  try {
    await request("/api/variability-map", {method: "POST", body: JSON.stringify({output_dir: $("output-path").value.trim()})});
    state.jobMode = "calibration"; state.jobLabel = "Variability map update";
    $("job-title").textContent = "Updating noise-normalized RMS";
    startPolling();
  } catch (error) { alert(error.message); }
  finally { state.submitting = false; updateReadiness(); }
});
$("scout-button").addEventListener("click", async () => {
  try {
    const result = await request("/api/scout", {method: "POST", body: JSON.stringify({output_dir: $("output-path").value.trim()})});
    renderCalibrationResult(result.manifest); monitorScout(result.scout_status);
  } catch (error) { alert(error.message); }
});

async function boot() {
  applyTheme(storage.get("neon-theme", "auto"));
  document.querySelectorAll('.plot-time-axis').forEach(el => el.value = timeAxis());
  drawQuicklook();
  watchSections();
  $("root-path").value = storage.get("neon-root-path") || $("root-path").value;
  $("output-path").value = storage.get("neon-output-path") || $("output-path").value;
  $("workflow-mode").value = normalizePreset(storage.get("neon-workflow-mode") || $("workflow-mode").value);
  $("detrend-method").value = storage.get("neon-detrend-method") || $("detrend-method").value;
  $("detrend-degree").value = storage.get("neon-detrend-degree") || $("detrend-degree").value;
  $("archive-path").value = storage.get("neon-archive-path") || $("archive-path").value;
  $("archive-on-complete").checked = storage.get("neon-archive-on-complete") === "1";
  $("verbose-log").checked = storage.get("neon-verbose-log") === "1";
  $("use-biases").checked = storage.get("neon-use-biases", "1") === "1";
  $("log-hide-verbose").checked = storage.get("neon-log-hide-verbose") === "1";
  $("logs").classList.toggle("hide-verbose", $("log-hide-verbose").checked);
  updateWorkflowMode();
  updateCorrectionStatus();
  checkOutputPath();
  loadDiagnostics();
  try {
    const status = await request("/api/status");
    state.jobStatus = status.job.status; state.jobLabel = status.job.label;
    $("version").textContent = `v${status.version}`;
    $("engine-label").textContent = status.native_acceleration ? "C++ accelerator" : "Python core";
    if (status.job.status === "running") {
      const logs = status.job.logs || [];
      const preprocessing = logs.some((line) => /^(Calibration|Recovery|Resume calibration|Reference preparation|Variability map update) job queued/.test(line));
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
    if (status.job.status === "running") startPolling();
    else {
      // Show the most recent job's log and warnings without re-rendering its result.
      const job = await request(`/api/job?since=0`);
      state.jobStatus = job.status;
      appendLog(job); renderWarnings(job.warnings); renderProgress(job);
      setChip("job-chip", job.status.toUpperCase(), job.status === "error" ? "error" : "auto");
      updateReadiness();
    }
  } catch (error) {
    $("engine-label").textContent = "Offline";
    document.querySelector(".engine-state")?.classList.add("offline");
  }
}

function updateCorrectionStatus() {
  const darks = $("use-darks").checked ? classify("dark").length : 0;
  const flats = $("use-flats").checked ? classify("flat").length : 0;
  const darkFlats = flats && $("use-dark-flats").checked ? classify("dark_flat").length : 0;
  const biases = $("use-biases").checked ? classify("bias").length : 0;
  const part = (name, count) => `${name} <b>${count ? `on (${count})` : "skipped"}</b>`;
  const flatMap = $("flat-filter-map")?.value || "labelled";
  const swap = flats && flatMap !== "labelled"
    ? ` · flat filters <b>${$("flat-filter-map").selectedOptions[0].textContent.replace(/^Swap /, "swapped ")}`
      + `${$("flat-map-from").value || $("flat-map-until").value ? ` (nights ${$("flat-map-from").value || "…"} to ${$("flat-map-until").value || "…"})` : ""}</b>`
    : "";
  $("correction-status").innerHTML = `Next calibration: ${[part("dark", darks), part("flat", flats), part("dark flat", darkFlats), part("bias", biases)].join(" · ")}${swap}`;
}
["use-darks", "use-flats", "use-dark-flats", "use-biases"].forEach(id => $(id).addEventListener("change", () => { updateCorrectionStatus(); rememberPaths(); }));
["flat-filter-map", "flat-map-from", "flat-map-until"].forEach(id => $(id).addEventListener("change", updateCorrectionStatus));
$("verbose-log").addEventListener("change", () => storage.set("neon-verbose-log", $("verbose-log").checked ? "1" : "0"));

let catalogRequest = 0;
async function showSelectedStar(path,x,y) {
  const current=++catalogRequest;
  $("catalog-position").textContent='Resolving selected pixel through WCS…';
  $("catalog-links").replaceChildren();
  try {
    const result=await request('/api/star-position',{method:'POST',body:JSON.stringify({path,x,y})});
    if(current!==catalogRequest)return;
    $("catalog-position").textContent=`ICRS RA ${result.ra.toFixed(7)}° Dec ${result.dec.toFixed(7)}° | x ${x.toFixed(2)}, y ${y.toFixed(2)}`;
    for(const [key,label] of [['aladin','Open in Aladin'],['vsx','Check VSX variability'],['apass','APASS magnitudes'],['vsp','AAVSO comparison sequence']]) {
      const link=document.createElement('a');link.href=result[key];link.textContent=label;link.target='_blank';link.rel='noopener noreferrer';link.className='button ghost';$('catalog-links').append(link);
    }
  } catch(error) {if(current===catalogRequest)$('catalog-position').textContent=error.message;}
}

$("aavso-export").addEventListener("click", async () => {
  try {
    const targets = parseTargets();
    if (!targets.length) throw new Error("Select a target in the solved preview first.");
    const parseCatalog = (text) => text.split("\n").map(s => s.trim()).filter(Boolean).map(line => {
      const columns = line.split(",").map(s => s.trim());
      if (columns.length !== 5 || columns.some(s => !s)) throw new Error("Use ID, x, y, magnitude, uncertainty for every catalog star.");
      const [label, ...values] = columns;
      if (values.some(v => !Number.isFinite(Number(v)))) throw new Error("Catalog coordinates, magnitude and uncertainty must be numbers.");
      const [x,y,mag,mag_error] = values.map(Number); return {label,x,y,mag,mag_error};
    });
    const checks = parseCatalog($("aavso-check").value);
    if (checks.length !== 1) throw new Error("Enter one independent check star.");
    const payload = {
      output_dir: $("output-path").value.trim(), observer_code: $("aavso-observer").value.trim(), target_name: $("aavso-target").value.trim(),
      chart: $("aavso-chart").value.trim(), input_filter: $("aavso-input-filter").value.trim(), report_filter: $("aavso-filter").value,
      gain: Number($("aavso-gain").value), linearity_limit: Number($("aavso-limit").value), max_check_scatter: Number($("aavso-scatter").value),
      bandpass_confirmed: $("aavso-confirm").checked, target: targets[0], comparisons: parseCatalog($("aavso-comparisons").value), check_star: checks[0],
      aperture_radius: Number($("aperture").value), annulus_inner: Number($("annulus-inner").value), annulus_outer: Number($("annulus-outer").value)
    };
    await request("/api/aavso", {method:"POST", body:JSON.stringify(payload)});
    state.jobMode = "aavso"; $("aavso-export").disabled = true; $("aavso-links").replaceChildren();
    $("aavso-status").textContent = "Measuring reviewed frames and validating the independent check star..."; startPolling();
  } catch(error) { $("aavso-status").textContent = error.message; $("aavso-export").disabled = false; }
});

$("output-path").addEventListener("change", () => {
  if (state.scoutTimer) clearInterval(state.scoutTimer);
  state.scoutTimer = null; state.scoutStatus = null;
  rememberPaths(); state.calibrationResult = null; state.result = null; state.candidates = [];
  ["stack-preview", "rms-preview", "imaging-preview"].forEach(id => setPreviewImage(id, null));
  $("imaging-preview-panel").classList.remove("visible");
  $("dso-process-panel").classList.remove("visible"); $("proc-status").textContent = "";
  $("targets").value = ""; $("comparisons").value = ""; $("catalog-links").replaceChildren();
  $("aavso-comparisons").value = ""; $("aavso-check").value = ""; $("aavso-confirm").checked = false;
  $("aavso-links").replaceChildren();
  $("catalog-position").textContent = "Click a star in the new solved preview.";
  resetFrameQuality("Open existing results or prepare exposures for this output directory.");
  checkOutputPath();
  updateReadiness();
  updateLiveProducts().catch(error => { $("log-tail").textContent = error.message; });
});

// Shared with review.js and survey.js (classic scripts loaded after this one).
window.neonApp = { state, request, startPolling, renderCalibrationResult, setChip, artifactUrl, formatMetric, cssVar, updateReadiness };
document.addEventListener("DOMContentLoaded", boot);
