/* Frame review: registration-aware table, per-night quality charts, bulk
   threshold exclusion and a blink / star-overlay inspector against the
   alignment reference. Depends on app.js (window.neonApp). */
(() => {
  const app = window.neonApp;
  const { state, request, setChip, artifactUrl, cssVar } = app;
  const $ = (id) => document.getElementById(id);
  const review = {
    result: null, headers: {}, headersKey: "", reference: null, rows: [], visible: [],
    sort: { key: "time", dir: 1 }, selected: null, locked: true,
    view: "blink", region: "center", center: null, frameSize: null, cropSeq: 0,
    blinkTimer: null, blinking: true, showRef: false, locator: null, locatorKey: "",
    lastBulk: null, chartHits: [], filterOrder: [],
  };
  const COLUMN_COUNT = 16;
  const fmt = (value, digits = 2) => (Number.isFinite(value) ? Number(value).toFixed(digits) : "—");
  const outputDir = () => $("output-path").value.trim();
  const basename = (path) => String(path || "").split(/[\\/]/).pop();

  /* ---------------- model ---------------- */
  function aiPrediction(frame) {
    return review.result?.quality_ai?.predictions?.[frame.aligned] || null;
  }
  function referencePath(result) {
    const reference = String(result?.alignment_reference || "");
    const frames = result?.frames || [];
    const name = basename(reference);
    return frames.find(f => f.source && f.source === reference)?.aligned
      || frames.find(f => basename(f.aligned) === name)?.aligned || null;
  }
  function buildRows() {
    const frames = review.result?.frames || [];
    const counts = {};
    review.rows = frames.map((frame, index) => {
      const header = review.headers[frame.aligned] || {};
      const metrics = frame.quality_metrics || {};
      const flags = frame.quality_flags || [];
      const rotation = Number.isFinite(frame.rotation_deg) ? frame.rotation_deg : header.rotation_deg;
      const flipped = Boolean(frame.meridian_flipped ?? header.meridian_flipped);
      const prediction = aiPrediction(frame);
      const filter = frame.filter_name || "Unspecified";
      counts[filter] = (counts[filter] || 0) + 1;
      return {
        frame, index, aligned: frame.aligned, name: basename(frame.aligned),
        night: frame.observing_night || "", filter,
        angle: Number.isFinite(rotation) ? rotation + (flipped ? 180 : 0) : null, flipped,
        matches: Number.isFinite(header.matches) ? header.matches : null,
        residual: Number.isFinite(header.residual_px) ? header.residual_px : null,
        fwhm: metrics.median_fwhm, stars: metrics.detected_sources, sky: metrics.background_median, skyStd: metrics.background_std,
        weight: frame.stack_weight, offset: frame.background_offset, scale: frame.scale,
        flags, included: frame.included !== false, decision: frame.review_decision || "",
        pending: flags.length > 0 && !frame.review_decision,
        reliable: frame.alignment_reliable !== false,
        jd: Number.isFinite(header.jd) ? header.jd : null, flatNight: header.flat_night,
        ai: prediction ? prediction.reject_score : null, aiLabel: prediction ? prediction.suggestion.replaceAll("_", " ") : "",
        isReference: frame.aligned === review.reference,
      };
    });
    // Filter colors follow the filter (most frames first), never the current view.
    review.filterOrder = Object.entries(counts).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([name]) => name);
  }
  function filterColor(filter) {
    const slot = review.filterOrder.indexOf(filter);
    return slot >= 0 && slot < 3 ? cssVar(`--series-${slot + 1}`) : cssVar("--series-other");
  }
  function matchesScope(row, ignoreState = false) {
    const night = $("review-night").value, filter = $("review-filter").value, show = ignoreState ? "" : $("review-state").value;
    if (night && row.night !== night) return false;
    if (filter && row.filter !== filter) return false;
    if (show === "included") return row.included;
    if (show === "excluded") return !row.included;
    if (show === "flagged") return row.flags.length > 0;
    if (show === "pending") return row.pending;
    if (show === "unreliable") return !row.reliable;
    return true;
  }
  const SORT_VALUES = {
    name: r => r.name, night: r => r.night, filter: r => r.filter, angle: r => r.angle, matches: r => r.matches,
    residual: r => (r.reliable ? r.residual : 1e9), fwhm: r => r.fwhm, stars: r => r.stars, sky: r => r.sky, weight: r => r.weight,
    offset: r => r.offset, scale: r => r.scale, ai: r => r.ai, state: r => (r.included ? 1 : 0) + (r.pending ? 0.5 : 0),
    time: r => (Number.isFinite(r.jd) ? r.jd : r.index),
  };
  function sortRows(rows) {
    const get = SORT_VALUES[review.sort.key] || SORT_VALUES.time;
    const dir = review.sort.dir;
    return rows.slice().sort((a, b) => {
      const va = get(a), vb = get(b);
      const missingA = va === null || va === undefined || va === "" || (typeof va === "number" && !Number.isFinite(va));
      const missingB = vb === null || vb === undefined || vb === "" || (typeof vb === "number" && !Number.isFinite(vb));
      if (missingA || missingB) return missingA === missingB ? a.index - b.index : missingA ? 1 : -1;
      if (typeof va === "string") return dir * va.localeCompare(vb, undefined, { numeric: true }) || a.index - b.index;
      return dir * (va - vb) || a.index - b.index;
    });
  }

  /* ---------------- filters and summary ---------------- */
  function fillSelect(select, values, allLabel, describe = (v) => v) {
    const current = select.value;
    select.replaceChildren(new Option(allLabel, ""));
    for (const value of values) select.append(new Option(describe(value), value));
    select.value = values.includes(current) ? current : "";
  }
  function renderFilters() {
    const nights = [...new Set(review.rows.map(r => r.night).filter(Boolean))].sort();
    const nightCounts = {};
    review.rows.forEach(r => { if (r.night) nightCounts[r.night] = (nightCounts[r.night] || 0) + 1; });
    fillSelect($("review-night"), nights, "All nights", n => `${n} (${nightCounts[n]})`);
    fillSelect($("review-filter"), review.filterOrder, "All filters");
  }
  function metric(label, value, extraClass = "") {
    const span = document.createElement("span");
    span.className = `metric ${extraClass}`;
    const b = document.createElement("b"); b.textContent = value;
    span.append(b, document.createTextNode(` ${label}`));
    return span;
  }
  function renderSummary() {
    const rows = review.rows, result = review.result;
    const excluded = rows.filter(r => !r.included).length;
    const flagged = rows.filter(r => r.flags.length).length;
    const pending = result.review_pending_count || 0;
    const unreliable = rows.filter(r => !r.reliable).length;
    const flipped = rows.filter(r => r.flipped).length;
    const residuals = rows.map(r => r.residual).filter(Number.isFinite).sort((a, b) => a - b);
    const median = residuals.length ? residuals[Math.floor(residuals.length / 2)] : null;
    const summary = $("quality-summary");
    summary.replaceChildren(
      metric("frames", rows.length), metric("included", rows.length - excluded), metric("excluded", excluded),
      metric("flagged", flagged), metric("awaiting decision", pending, pending ? "metric-warn" : ""),
      metric("failed registration", unreliable, unreliable ? "metric-bad" : ""), metric("flip corrected", flipped),
      metric("median fit residual", median === null ? "—" : `${median.toFixed(2)} px`));
    $("quality-status").textContent = pending
      ? `${pending} flagged frame(s) await an explicit keep or reject decision.`
      : (result.aligned_stack ? "Reference field ready; each accepted exposure remains separate for photometry." : "Review decisions are ready. Prepare the reference field next.");
    setChip("quality-chip", pending ? `${pending} PENDING` : `${excluded} EXCLUDED`, pending ? "warn" : "neutral");
    $("keep-flagged").disabled = review.locked || !flagged;
    $("reject-flagged").disabled = review.locked || !flagged;
    $("finalize-review").disabled = review.locked || !rows.length;
    $("stack-method").disabled = review.locked || !rows.length;
  }

  /* ---------------- table ---------------- */
  function cell(row, text, className = "", title = "") {
    const td = document.createElement("td");
    td.textContent = text;
    if (className) td.className = className;
    if (title) td.title = title;
    row.append(td);
    return td;
  }
  function residualClass(r) {
    if (!r.reliable) return "metric-bad";
    if (Number.isFinite(r.residual) && r.residual > 1.5) return "metric-bad";
    if (Number.isFinite(r.residual) && r.residual > 0.8) return "metric-warn";
    return "";
  }
  function renderTable() {
    const table = $("review-table");
    const body = $("quality-body");
    table.classList.toggle("has-weight", review.rows.some(r => Number.isFinite(r.weight)));
    table.classList.toggle("has-offset", review.rows.some(r => Number.isFinite(r.offset)));
    table.classList.toggle("has-scale", review.rows.some(r => Number.isFinite(r.scale)));
    table.classList.toggle("has-ai", review.rows.some(r => r.aiLabel));
    table.querySelectorAll("th").forEach(th => {
      const key = th.querySelector("button")?.dataset.sort;
      if (key && key === review.sort.key) th.setAttribute("aria-sort", review.sort.dir > 0 ? "ascending" : "descending");
      else th.removeAttribute("aria-sort");
    });
    review.visible = sortRows(review.rows.filter(r => matchesScope(r)));
    $("review-count").textContent = `Showing ${review.visible.length} of ${review.rows.length}`;
    if (!review.visible.length) {
      body.innerHTML = `<tr><td colspan="${COLUMN_COUNT}" class="empty">${review.rows.length ? "No frames match the current filters." : "No aligned frames available for quality review."}</td></tr>`;
      return;
    }
    const fragment = document.createDocumentFragment();
    for (const r of review.visible) {
      const tr = document.createElement("tr");
      tr.dataset.aligned = r.aligned;
      tr.classList.toggle("selected", r.aligned === review.selected);
      tr.classList.toggle("is-excluded", !r.included);
      const nameCell = cell(tr, r.name, "frame-name", r.aligned);
      if (r.isReference) { const badge = document.createElement("span"); badge.className = "ref-badge"; badge.textContent = "REF"; nameCell.append(badge); }
      cell(tr, r.night || "—");
      cell(tr, r.filter);
      cell(tr, Number.isFinite(r.angle) ? `${r.angle.toFixed(1)}°` : "—", "num", r.flipped ? "Meridian flip corrected (+180°)" : "Reference side");
      cell(tr, Number.isFinite(r.matches) ? String(r.matches) : "—", `num ${Number.isFinite(r.matches) && r.matches < 8 ? "metric-warn" : ""}`);
      cell(tr, !r.reliable ? "failed" : Number.isFinite(r.residual) ? r.residual.toFixed(2) : "—", `num ${residualClass(r)}`,
        r.reliable ? "" : "Star-pattern registration failed: aligned pixels do not line up with the reference");
      cell(tr, fmt(r.fwhm), "num");
      cell(tr, Number.isFinite(r.stars) ? String(r.stars) : "—", "num");
      cell(tr, fmt(r.sky, 1), "num", Number.isFinite(r.skyStd) ? `σ ${r.skyStd.toFixed(2)} ADU` : "");
      cell(tr, fmt(r.weight, 3), "num col-weight");
      cell(tr, fmt(r.offset, 1), "num col-offset");
      cell(tr, fmt(r.scale, 3), "num col-scale");
      const flagsCell = document.createElement("td");
      if (r.flags.length) {
        const list = document.createElement("span"); list.className = "flag-list";
        for (const flag of r.flags) {
          const chip = document.createElement("span");
          chip.className = `flag ${/alignment|registration/.test(flag) ? "bad" : ""}`;
          chip.textContent = flag.replaceAll("_", " ");
          list.append(chip);
        }
        flagsCell.append(list);
      } else { flagsCell.innerHTML = '<span class="flag-clear">clear</span>'; }
      tr.append(flagsCell);
      cell(tr, r.aiLabel ? `${r.aiLabel} · ${r.ai.toFixed(2)}` : "untrained", "col-ai");
      const stateCell = cell(tr, r.included ? (r.decision === "keep" ? "Kept" : "Included") : (r.decision === "exclude" ? "Rejected" : "Excluded"),
        `quality-state ${r.included ? "" : "excluded"} ${r.pending ? "pending" : ""}`);
      if (r.pending) stateCell.textContent += " · decide";
      const decisionCell = document.createElement("td");
      const wrap = document.createElement("div"); wrap.className = "quality-decisions";
      const keep = document.createElement("button");
      keep.type = "button"; keep.className = `quality-decision keep ${r.decision === "keep" ? "active" : ""}`; keep.textContent = "Keep";
      keep.dataset.action = "keep";
      if (!r.reliable) {
        keep.disabled = true; keep.dataset.unreliable = "1";
        keep.title = "Registration failed: this frame's aligned pixels do not line up with the reference, so it cannot be stacked or measured. Re-run calibration (alignment handles any camera rotation) or leave it excluded.";
      } else keep.disabled = review.locked;
      const reject = document.createElement("button");
      reject.type = "button"; reject.className = `quality-decision reject ${r.decision === "exclude" ? "active" : ""}`; reject.textContent = "Reject";
      reject.dataset.action = "reject"; reject.disabled = review.locked;
      wrap.append(keep, reject); decisionCell.append(wrap); tr.append(decisionCell);
      fragment.append(tr);
    }
    body.replaceChildren(fragment);
  }

  /* ---------------- decisions ---------------- */
  async function decide(aligned, included, { advance = false } = {}) {
    try {
      if (review.locked) throw new Error("Wait for the active job to finish before reviewing frames.");
      const row = review.rows.find(r => r.aligned === aligned);
      if (included && row && !row.reliable) throw new Error(`${row.name} failed star-pattern registration and cannot be kept. Re-run calibration or leave it excluded.`);
      const result = await request("/api/frame-review", { method: "POST", body: JSON.stringify({ output_dir: outputDir(), aligned, included }) });
      app.renderCalibrationResult(result);
      if (advance) step(1);
      else updateInspector();
    } catch (error) { alert(error.message); }
  }
  async function batch(decisions, describe) {
    if (review.locked) throw new Error("Wait for the active job to finish before reviewing frames.");
    const result = await request("/api/frame-review/batch", { method: "POST", body: JSON.stringify({ output_dir: outputDir(), decisions }) });
    app.renderCalibrationResult(result);
    const skipped = result.batch?.skipped || [];
    $("quality-status").textContent = `${describe}: ${result.batch?.applied ?? 0} frame(s) updated` +
      (skipped.length ? `; ${skipped.length} not changed (failed registration cannot be kept).` : ".");
    return result;
  }
  async function reviewFlagged(included) {
    try {
      const flagged = review.rows.filter(r => r.flags.length);
      if (!flagged.length) { alert("No flagged frames are available for review."); return; }
      await batch(flagged.map(r => ({ aligned: r.aligned, included })), included ? "Keep all flagged" : "Reject all flagged");
    } catch (error) { alert(error.message); }
  }

  /* ---------------- bulk exclude by threshold ---------------- */
  const BULK_VALUE = { residual_px: r => r.residual, matches: r => r.matches, fwhm: r => r.fwhm, stars: r => r.stars, sky: r => r.sky };
  function bulkCandidates() {
    const metricName = $("bulk-metric").value;
    const scope = review.rows.filter(r => r.included && matchesScope(r, true));
    if (metricName === "unreliable") return scope.filter(r => !r.reliable);
    const threshold = Number($("bulk-value").value);
    if ($("bulk-value").value === "" || !Number.isFinite(threshold)) return null;
    const above = $("bulk-op").value === "gt";
    const get = BULK_VALUE[metricName];
    return scope.filter(r => { const v = get(r); return Number.isFinite(v) && (above ? v > threshold : v < threshold); });
  }
  function updateBulkPreview() {
    const unreliable = $("bulk-metric").value === "unreliable";
    $("bulk-op").disabled = unreliable; $("bulk-value").disabled = unreliable;
    const candidates = bulkCandidates();
    const button = $("bulk-apply");
    if (!candidates) {
      button.disabled = true; button.textContent = "Exclude 0 frames";
      $("bulk-preview").textContent = "Choose a metric and threshold to preview which frames would be excluded.";
      return;
    }
    button.disabled = review.locked || !candidates.length;
    button.textContent = `Exclude ${candidates.length} frame${candidates.length === 1 ? "" : "s"}`;
    const scope = [$("review-night").value || "all nights", $("review-filter").value || "all filters"].join(", ");
    $("bulk-preview").textContent = candidates.length
      ? `${candidates.length} included frame(s) in ${scope} match: ${candidates.slice(0, 6).map(r => r.name).join(", ")}${candidates.length > 6 ? ", …" : ""}`
      : `No included frames in ${scope} match this threshold.`;
  }
  async function applyBulk() {
    const candidates = bulkCandidates();
    if (!candidates?.length) return;
    if (!confirm(`Exclude ${candidates.length} frame(s)? You can undo this from the bulk panel.`)) return;
    try {
      review.lastBulk = candidates.map(r => r.aligned);
      await batch(review.lastBulk.map(aligned => ({ aligned, included: false })), "Bulk exclude");
      $("bulk-undo").hidden = false;
      $("bulk-undo").title = `Re-include the ${review.lastBulk.length} frame(s) just excluded (recorded as Keep decisions).`;
    } catch (error) { alert(error.message); }
  }
  async function undoBulk() {
    if (!review.lastBulk?.length) return;
    try {
      await batch(review.lastBulk.map(aligned => ({ aligned, included: true })), "Undo bulk exclude");
      review.lastBulk = null; $("bulk-undo").hidden = true;
    } catch (error) { alert(error.message); }
  }

  /* ---------------- per-night charts ---------------- */
  const CHART_METRICS = [["fwhm", "FWHM [px]"], ["sky", "Sky median [ADU]"], ["stars", "Detected stars"]];
  function utcLabel(jd) {
    const date = new Date((jd - 2440587.5) * 86400000);
    return `${String(date.getUTCHours()).padStart(2, "0")}:${String(date.getUTCMinutes()).padStart(2, "0")}`;
  }
  function renderLegend() {
    const legend = $("night-chart-legend");
    legend.replaceChildren();
    const shown = review.filterOrder.slice(0, 3);
    for (const name of shown) {
      const item = document.createElement("span");
      const swatch = document.createElement("i"); swatch.style.background = filterColor(name);
      item.append(swatch, document.createTextNode(name)); legend.append(item);
    }
    if (review.filterOrder.length > 3) {
      const item = document.createElement("span"); const swatch = document.createElement("i"); swatch.style.background = cssVar("--series-other");
      item.append(swatch, document.createTextNode(`Other (${review.filterOrder.slice(3).join(", ")})`)); legend.append(item);
    }
    const excluded = document.createElement("span"); const mark = document.createElement("i"); mark.className = "excluded";
    excluded.append(mark, document.createTextNode("Excluded frame")); legend.append(excluded);
  }
  function renderCharts() {
    const container = $("night-charts");
    if (!review.rows.length) { container.innerHTML = '<p class="scout-note">Charts appear after calibration.</p>'; $("night-chart-legend").replaceChildren(); return; }
    renderLegend();
    const scoped = review.rows.filter(r => matchesScope(r, true));
    const groups = new Map();
    for (const r of scoped) { const key = r.night || "Unknown night"; if (!groups.has(key)) groups.set(key, []); groups.get(key).push(r); }
    const nights = [...groups.keys()].sort();
    container.replaceChildren();
    review.chartHits = [];
    for (const night of nights) {
      const rows = groups.get(night).slice().sort((a, b) => (SORT_VALUES.time(a) - SORT_VALUES.time(b)));
      const section = document.createElement("section"); section.className = "night-row";
      const header = document.createElement("header");
      const title = document.createElement("strong"); title.textContent = night === "Unknown night" ? night : `Night of ${night}`;
      const counts = document.createElement("span");
      const excluded = rows.filter(r => !r.included).length;
      const timed = rows.filter(r => Number.isFinite(r.jd));
      counts.textContent = `${rows.length} frames · ${excluded} excluded` + (timed.length ? ` · ${utcLabel(timed[0].jd)}–${utcLabel(timed[timed.length - 1].jd)} UTC` : "");
      header.append(title, counts);
      const charts = document.createElement("div"); charts.className = "charts";
      for (const [key, label] of CHART_METRICS) {
        const figure = document.createElement("div"); figure.className = "night-chart";
        const caption = document.createElement("p"); caption.textContent = label;
        const canvas = document.createElement("canvas");
        canvas.setAttribute("role", "img");
        canvas.setAttribute("aria-label", `${label} versus time for night ${night}; ${rows.length} frames, ${excluded} excluded. Values are listed in the frame table.`);
        figure.append(caption, canvas); charts.append(figure);
        canvas._chart = { rows, key, label };
      }
      section.append(header, charts);
      container.append(section);
    }
    requestAnimationFrame(drawAllCharts);
  }
  function drawAllCharts() {
    review.chartHits = [];
    document.querySelectorAll("#night-charts canvas").forEach(drawChart);
  }
  function drawChart(canvas) {
    const { rows, key } = canvas._chart || {};
    if (!rows) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 300, height = canvas.clientHeight || 132;
    canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const surface = cssVar("--chart-surface"), grid = cssVar("--grid"), axis = cssVar("--baseline"), muted = cssVar("--axis"), font = cssVar("--font-sans");
    ctx.fillStyle = surface; ctx.fillRect(0, 0, width, height);
    const plot = { x0: 44, x1: width - 8, y0: 8, y1: height - 22 };
    const useTime = rows.every(r => Number.isFinite(r.jd));
    const xs = rows.map((r, i) => (useTime ? r.jd : i));
    const values = rows.map(r => r[key]);
    const finite = values.filter(Number.isFinite);
    ctx.font = `11px ${font}`; ctx.fillStyle = muted;
    if (!finite.length) { ctx.fillText("No values", plot.x0, (plot.y0 + plot.y1) / 2); return; }
    let yMin = Math.min(...finite), yMax = Math.max(...finite);
    if (yMax === yMin) { yMin -= 1; yMax += 1; }
    const pad = (yMax - yMin) * 0.08; yMin -= pad; yMax += pad;
    const xMin = Math.min(...xs), xMax = Math.max(...xs), xRange = xMax - xMin || 1;
    const px = (x) => plot.x0 + (x - xMin) / xRange * (plot.x1 - plot.x0);
    const py = (y) => plot.y1 - (y - yMin) / (yMax - yMin) * (plot.y1 - plot.y0);
    ctx.strokeStyle = grid; ctx.lineWidth = 1;
    for (let i = 0; i <= 2; i++) { const y = Math.round(plot.y0 + i * (plot.y1 - plot.y0) / 2) + 0.5; ctx.beginPath(); ctx.moveTo(plot.x0, y); ctx.lineTo(plot.x1, y); ctx.stroke(); }
    ctx.strokeStyle = axis; ctx.beginPath(); ctx.moveTo(plot.x0, plot.y1 + 0.5); ctx.lineTo(plot.x1, plot.y1 + 0.5); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    // Enough decimals that the top and bottom ticks never print the same value.
    const span = (yMax - yMin) - 2 * pad;
    const decimals = span >= 10 ? 0 : span >= 1 ? 1 : span >= 0.1 ? 2 : 3;
    const tick = (v) => v.toLocaleString(undefined, { maximumFractionDigits: decimals, minimumFractionDigits: Math.abs(v) >= 100 ? 0 : Math.min(decimals, 1) });
    ctx.fillText(tick(yMax - pad), plot.x0 - 6, py(yMax - pad)); ctx.fillText(tick(yMin + pad), plot.x0 - 6, py(yMin + pad));
    ctx.textBaseline = "alphabetic";
    if (useTime) {
      ctx.textAlign = "left"; ctx.fillText(utcLabel(xMin), plot.x0, height - 6);
      ctx.textAlign = "right"; ctx.fillText(`${utcLabel(xMax)} UTC`, plot.x1, height - 6);
    } else {
      ctx.textAlign = "left"; ctx.fillText("frame order (no timestamps)", plot.x0, height - 6);
    }
    ctx.textAlign = "left";
    rows.forEach((r, i) => {
      const v = values[i];
      if (!Number.isFinite(v)) return;
      const x = px(xs[i]), y = py(v), color = filterColor(r.filter);
      if (r.included) {
        ctx.beginPath(); ctx.arc(x, y, 5.5, 0, Math.PI * 2); ctx.fillStyle = surface; ctx.fill();
        ctx.beginPath(); ctx.arc(x, y, 3.5, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
      } else {
        ctx.strokeStyle = surface; ctx.lineWidth = 4.5; drawCross(ctx, x, y, 4);
        ctx.strokeStyle = color; ctx.lineWidth = 2; drawCross(ctx, x, y, 4);
      }
      if (r.aligned === review.selected) {
        ctx.strokeStyle = cssVar("--text"); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(x, y, 7.5, 0, Math.PI * 2); ctx.stroke();
      }
      review.chartHits.push({ canvas, x, y, row: r, value: v, key });
    });
  }
  function drawCross(ctx, x, y, size) {
    ctx.lineCap = "round"; ctx.beginPath();
    ctx.moveTo(x - size, y - size); ctx.lineTo(x + size, y + size); ctx.moveTo(x + size, y - size); ctx.lineTo(x - size, y + size); ctx.stroke();
  }
  function nearestHit(canvas, event) {
    const bounds = canvas.getBoundingClientRect();
    const x = event.clientX - bounds.left, y = event.clientY - bounds.top;
    let best = null, bestDistance = 14;
    for (const hit of review.chartHits) {
      if (hit.canvas !== canvas) continue;
      const distance = Math.hypot(hit.x - x, hit.y - y);
      if (distance < bestDistance) { bestDistance = distance; best = hit; }
    }
    return best;
  }
  function showTooltip(hit, event) {
    const tip = $("chart-tooltip");
    if (!hit) { tip.hidden = true; return; }
    const r = hit.row;
    const label = { fwhm: ["FWHM", `${fmt(hit.value)} px`], sky: ["Sky median", `${fmt(hit.value, 1)} ADU`], stars: ["Detected stars", String(hit.value)] }[hit.key];
    tip.innerHTML = "";
    const name = document.createElement("b"); name.textContent = r.name; tip.append(name);
    for (const [k, v] of [label, ["Filter", r.filter], ["Time", Number.isFinite(r.jd) ? `${utcLabel(r.jd)} UTC` : "—"],
      ["Residual", Number.isFinite(r.residual) ? `${r.residual.toFixed(2)} px` : r.reliable ? "—" : "failed"], ["State", r.included ? "Included" : "Excluded"]]) {
      const row = document.createElement("div"); row.className = "tt-row";
      const a = document.createElement("span"); a.textContent = k; const b = document.createElement("span"); b.textContent = v;
      row.append(a, b); tip.append(row);
    }
    tip.hidden = false;
    const left = Math.min(window.innerWidth - tip.offsetWidth - 8, event.clientX + 14);
    const top = Math.min(window.innerHeight - tip.offsetHeight - 8, event.clientY + 14);
    tip.style.left = `${Math.max(8, left)}px`; tip.style.top = `${Math.max(8, top)}px`;
  }
  $("night-charts").addEventListener("mousemove", (event) => {
    if (event.target.tagName !== "CANVAS") { $("chart-tooltip").hidden = true; return; }
    const hit = nearestHit(event.target, event);
    event.target.style.cursor = hit ? "pointer" : "crosshair";
    showTooltip(hit, event);
  });
  $("night-charts").addEventListener("mouseleave", () => { $("chart-tooltip").hidden = true; });
  $("night-charts").addEventListener("click", (event) => {
    if (event.target.tagName !== "CANVAS") return;
    const hit = nearestHit(event.target, event);
    if (hit) selectFrame(hit.row.aligned, { scrollRow: true });
  });

  /* ---------------- inspector ---------------- */
  function selectedRow() { return review.rows.find(r => r.aligned === review.selected) || null; }
  function selectFrame(aligned, { scrollRow = false } = {}) {
    review.selected = aligned;
    document.querySelectorAll("#quality-body tr").forEach(tr => tr.classList.toggle("selected", tr.dataset.aligned === aligned));
    if (scrollRow) document.querySelector(`#quality-body tr[data-aligned="${CSS.escape(aligned)}"]`)?.scrollIntoView({ block: "nearest" });
    drawAllCharts();
    updateInspector();
    loadCrop();
  }
  function step(direction) {
    const list = review.visible.length ? review.visible : review.rows;
    if (!list.length) return;
    const index = list.findIndex(r => r.aligned === review.selected);
    const next = list[Math.max(0, Math.min(list.length - 1, index < 0 ? 0 : index + direction))];
    if (next) selectFrame(next.aligned, { scrollRow: true });
  }
  function fact(list, label, value) {
    const dt = document.createElement("dt"); dt.textContent = label;
    const dd = document.createElement("dd"); dd.textContent = value;
    list.append(dt, dd);
  }
  function updateInspector() {
    const r = selectedRow();
    const facts = $("inspector-facts");
    facts.replaceChildren();
    const list = review.visible.length ? review.visible : review.rows;
    const index = r ? list.findIndex(item => item.aligned === r.aligned) : -1;
    $("inspector-prev").disabled = !r || index <= 0;
    $("inspector-next").disabled = !r || index >= list.length - 1;
    $("inspector-keep").disabled = !r || review.locked || !r.reliable;
    $("inspector-reject").disabled = !r || review.locked;
    if (!r) {
      $("inspector-title").textContent = "No frame selected";
      $("inspector-note").textContent = review.rows.length ? "Click a table row or chart point to compare that frame with the reference." : "";
      $("inspector-preview").hidden = true;
      return;
    }
    $("inspector-title").textContent = r.name + (r.isReference ? " (reference)" : "");
    fact(facts, "Night / filter", `${r.night || "—"} · ${r.filter}`);
    fact(facts, "Time", Number.isFinite(r.jd) ? `${utcLabel(r.jd)} UTC · JD ${r.jd.toFixed(5)}` : "—");
    fact(facts, "Camera angle", Number.isFinite(r.angle) ? `${r.angle.toFixed(2)}°${r.flipped ? " (meridian flip corrected)" : ""}` : "—");
    fact(facts, "Registration", r.reliable ? `${Number.isFinite(r.matches) ? r.matches : "—"} matched stars · residual ${Number.isFinite(r.residual) ? `${r.residual.toFixed(2)} px` : "—"}` : "FAILED — cannot be stacked");
    fact(facts, "FWHM / stars", `${fmt(r.fwhm)} px · ${Number.isFinite(r.stars) ? r.stars : "—"} stars`);
    fact(facts, "Sky", `${fmt(r.sky, 1)} ADU${Number.isFinite(r.skyStd) ? ` (σ ${r.skyStd.toFixed(2)})` : ""}`);
    if ([r.weight, r.offset, r.scale].some(Number.isFinite)) fact(facts, "Stack weight / offset / scale", `${fmt(r.weight, 3)} / ${fmt(r.offset, 1)} / ${fmt(r.scale, 3)}`);
    if (r.flatNight) fact(facts, "Flat night", r.flatNight);
    fact(facts, "Flags", r.flags.length ? r.flags.map(f => f.replaceAll("_", " ")).join(", ") : "clear");
    fact(facts, "State", `${r.included ? "Included" : "Excluded"}${r.decision ? ` · decision: ${r.decision}` : r.pending ? " · awaiting decision" : ""}`);
    $("inspector-keep").title = r.reliable ? "Keep this frame (K)" : "Registration failed; this frame cannot be kept.";
    $("inspector-note").textContent = r.reliable ? "" : "Registration failed for this frame: its aligned pixels do not line up with the reference. The server refuses to keep it; re-run calibration or leave it excluded.";
    const preview = $("inspector-preview");
    preview.hidden = !r.frame.review_preview;
    if (r.frame.review_preview) preview.href = artifactUrl(r.frame.review_preview);
  }
  function regionCenter() {
    const size = Number($("crop-size").value);
    const dims = review.frameSize;
    if (review.region === "custom" && review.center) return review.center;
    if (!dims || review.region === "center") return null;
    const half = size / 2;
    // FITS pixel coordinates: y increases upward, so "north-west" is top-left on screen.
    const corner = {
      nw: [half, dims.height - half], ne: [dims.width - half, dims.height - half],
      sw: [half, half], se: [dims.width - half, half],
    }[review.region];
    return corner ? { x: corner[0], y: corner[1] } : null;
  }
  async function loadCrop() {
    const r = selectedRow();
    const viewer = $("crop-viewer");
    if (!r) { $("crop-empty").hidden = false; ["crop-frame-image", "crop-reference-image", "crop-reference-split"].forEach(id => $(id).removeAttribute("src")); return; }
    const seq = ++review.cropSeq;
    const params = new URLSearchParams({ output_dir: outputDir(), aligned: r.aligned, size: $("crop-size").value });
    const center = regionCenter();
    if (center) { params.set("cx", center.x.toFixed(1)); params.set("cy", center.y.toFixed(1)); }
    const locatorKey = `${outputDir()}|${review.reference}`;
    if (review.locatorKey !== locatorKey) params.set("locator", "1");
    $("crop-readout").textContent = "Rendering crops from the aligned FITS…";
    viewer.style.opacity = "0.6";
    try {
      const data = await request(`/api/frame-crop?${params}`);
      if (seq !== review.cropSeq) return;
      $("crop-empty").hidden = true;
      review.frameSize = { width: data.region.frame_width, height: data.region.frame_height };
      if (data.locator) { review.locator = data.locator; review.locatorKey = locatorKey; $("crop-locator-image").src = data.locator.image; }
      $("crop-frame-image").src = data.frame.image;
      $("crop-reference-image").src = data.reference.image;
      $("crop-reference-split").src = data.reference.image;
      drawOverlay($("crop-overlay"), data, true);
      drawOverlay($("crop-overlay-ref"), data, false);
      placeLocatorBox(data.region);
      renderReadout(data, r);
      updateBlinkLabel();
    } catch (error) {
      if (seq !== review.cropSeq) return;
      $("crop-readout").textContent = error.message;
    } finally {
      if (seq === review.cropSeq) viewer.style.opacity = "";
    }
  }
  function svgEl(name, attrs) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    return el;
  }
  function drawOverlay(svg, data, withFrameStars) {
    const size = data.region.size;
    svg.setAttribute("viewBox", `0 0 ${size} ${size}`);
    svg.replaceChildren();
    const radius = Math.max(4, size / 48);
    for (const [x, y] of data.reference.stars) svg.append(svgEl("circle", { cx: x, cy: y, r: radius * 1.4, class: "ref-star", "vector-effect": "non-scaling-stroke" }));
    if (!withFrameStars) return;
    for (const [x, y] of data.frame.stars) {
      svg.append(svgEl("path", { d: `M${x - radius} ${y - radius}L${x + radius} ${y + radius}M${x + radius} ${y - radius}L${x - radius} ${y + radius}`, class: "frame-star", "vector-effect": "non-scaling-stroke" }));
    }
  }
  function placeLocatorBox(region) {
    const box = $("crop-locator-box");
    const W = region.frame_width, H = region.frame_height;
    box.style.left = `${region.x0 / W * 100}%`;
    box.style.top = `${(H - region.y0 - region.size) / H * 100}%`;
    box.style.width = `${region.size / W * 100}%`;
    box.style.height = `${region.size / H * 100}%`;
  }
  function renderReadout(data, r) {
    const out = $("crop-readout");
    out.replaceChildren();
    const o = data.offsets;
    let status = "good", text;
    if (data.same_frame) { status = "info"; text = "This is the alignment reference itself; other frames are compared with it."; }
    else if (!o.compared) { status = "warn"; text = "No reference stars detected in this region; choose a region with stars."; }
    else if (!o.matched) { status = "critical"; text = `None of ${o.compared} reference stars has a counterpart nearby in this frame. The frame is misregistered, clouded out, or empty here.`; }
    else {
      const d = o.median_distance;
      const signed = (v) => { const value = Math.abs(v) < 0.005 ? 0 : v; return `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(2)}`; };
      status = d <= 1 ? "good" : d <= 2.5 ? "warn" : "critical";
      text = `Median star offset ${d.toFixed(2)} px (dx ${signed(o.median_dx)}, dy ${signed(o.median_dy)}) · ${o.within_2px}/${o.compared} reference stars within 2 px.`;
      if (status !== "good") text += status === "critical" ? " Stars do not line up: likely misregistered." : " Check the corners for rotation error.";
    }
    const icon = document.createElement("span");
    icon.className = `status-icon ${status}`;
    icon.textContent = { good: "✓", warn: "!", critical: "×", info: "i" }[status];
    icon.setAttribute("aria-label", { good: "Aligned", warn: "Check", critical: "Misaligned", info: "Info" }[status]);
    const span = document.createElement("span"); span.textContent = text;
    out.append(icon, span);
    if (!r.reliable && status === "good") span.textContent += " The registration fit itself was rejected; the server will not let this frame be kept.";
  }
  function setView(view) {
    review.view = view;
    const viewer = $("crop-viewer");
    viewer.classList.remove("view-blink", "view-overlay", "view-split", "show-ref");
    viewer.classList.add(`view-${view}`);
    document.querySelectorAll(".segmented button[data-view]").forEach(b => {
      b.classList.toggle("active", b.dataset.view === view); b.setAttribute("aria-pressed", String(b.dataset.view === view));
    });
    $("blink-toggle").hidden = view !== "blink";
    review.showRef = false;
    updateBlinkLabel();
    restartBlink();
  }
  function updateBlinkLabel() {
    const r = selectedRow();
    const label = $("crop-label");
    if (review.view === "blink") label.textContent = review.showRef ? "Reference" : (r ? "This frame" : "—");
    else label.textContent = review.view === "overlay" ? "This frame · reference stars ringed" : "This frame";
  }
  function restartBlink() {
    clearInterval(review.blinkTimer); review.blinkTimer = null;
    $("blink-toggle").textContent = review.blinking ? "Pause blink" : "Play blink";
    $("blink-toggle").setAttribute("aria-pressed", String(review.blinking));
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (review.view !== "blink" || !review.blinking || reduced) return;
    review.blinkTimer = setInterval(() => {
      review.showRef = !review.showRef;
      $("crop-viewer").classList.toggle("show-ref", review.showRef);
      updateBlinkLabel();
    }, 650);
  }
  document.querySelectorAll(".segmented button[data-view]").forEach(button => button.addEventListener("click", () => setView(button.dataset.view)));
  $("blink-toggle").addEventListener("click", () => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      review.showRef = !review.showRef; $("crop-viewer").classList.toggle("show-ref", review.showRef); updateBlinkLabel(); return;
    }
    review.blinking = !review.blinking; restartBlink();
  });
  document.querySelectorAll(".region-buttons button").forEach(button => button.addEventListener("click", () => {
    review.region = button.dataset.region; review.center = null;
    document.querySelectorAll(".region-buttons button").forEach(b => b.classList.toggle("active", b === button));
    loadCrop();
  }));
  $("crop-size").addEventListener("change", loadCrop);
  $("crop-locator").addEventListener("click", (event) => {
    const image = $("crop-locator-image");
    if (!review.locator || !image.getAttribute("src")) return;
    const bounds = image.getBoundingClientRect();
    const fx = (event.clientX - bounds.left) / bounds.width, fy = (event.clientY - bounds.top) / bounds.height;
    review.center = { x: fx * review.locator.width, y: (1 - fy) * review.locator.height };
    review.region = "custom";
    document.querySelectorAll(".region-buttons button").forEach(b => b.classList.remove("active"));
    loadCrop();
  });
  $("inspector-prev").addEventListener("click", () => step(-1));
  $("inspector-next").addEventListener("click", () => step(1));
  $("inspector-keep").addEventListener("click", () => review.selected && decide(review.selected, true));
  $("inspector-reject").addEventListener("click", () => review.selected && decide(review.selected, false));

  document.addEventListener("keydown", (event) => {
    if (!review.selected || event.ctrlKey || event.metaKey || event.altKey) return;
    const target = event.target instanceof Element ? event.target : null;
    if (target?.closest("input, textarea, select, [contenteditable]")) return;
    const panel = $("quality").getBoundingClientRect();
    if (panel.bottom < 80 || panel.top > window.innerHeight - 80) return;
    const key = event.key.toLowerCase();
    if (event.key === "ArrowRight") step(1);
    else if (event.key === "ArrowLeft") step(-1);
    else if (key === "k") { const r = selectedRow(); if (r?.reliable && !review.locked) decide(r.aligned, true, { advance: true }); }
    else if (key === "x") { if (!review.locked) decide(review.selected, false, { advance: true }); }
    else if (key === "b") $("blink-toggle").click();
    else return;
    event.preventDefault();
  });

  /* ---------------- table events ---------------- */
  $("quality-body").addEventListener("click", (event) => {
    const tr = event.target.closest("tr[data-aligned]");
    if (!tr) return;
    const button = event.target.closest("button.quality-decision");
    if (button) { decide(tr.dataset.aligned, button.dataset.action === "keep"); return; }
    selectFrame(tr.dataset.aligned);
  });
  document.querySelectorAll("#review-table th button[data-sort]").forEach(button => button.addEventListener("click", () => {
    const key = button.dataset.sort;
    review.sort = { key, dir: review.sort.key === key ? -review.sort.dir : 1 };
    renderTable();
  }));
  ["review-night", "review-filter", "review-state"].forEach(id => $(id).addEventListener("change", () => {
    renderTable(); renderCharts(); updateBulkPreview(); updateInspector();
  }));
  ["bulk-metric", "bulk-op", "bulk-value"].forEach(id => $(id).addEventListener("input", updateBulkPreview));
  $("bulk-metric").addEventListener("change", () => {
    const defaults = { residual_px: ["gt", 1.0], matches: ["lt", 10], fwhm: ["gt", ""], stars: ["lt", ""], sky: ["gt", ""] };
    const [op, value] = defaults[$("bulk-metric").value] || ["gt", ""];
    $("bulk-op").value = op; if (value !== "") $("bulk-value").value = value;
    updateBulkPreview();
  });
  $("bulk-apply").addEventListener("click", applyBulk);
  $("bulk-undo").addEventListener("click", undoBulk);
  $("keep-flagged").addEventListener("click", () => reviewFlagged(true));
  $("reject-flagged").addEventListener("click", () => reviewFlagged(false));
  new ResizeObserver(() => { if (review.rows.length) drawAllCharts(); }).observe($("night-charts"));
  window.addEventListener("neon-theme", () => { renderLegend(); drawAllCharts(); });

  /* ---------------- public API ---------------- */
  async function loadHeaders(force = false) {
    const frames = review.result?.frames || [];
    const key = `${outputDir()}|${frames.length}`;
    if (!frames.length || (!force && key === review.headersKey)) return;
    review.headersKey = key;
    try {
      const report = await request(`/api/frame-headers?output_dir=${encodeURIComponent(outputDir())}`);
      if (key !== `${outputDir()}|${(review.result?.frames || []).length}`) return;
      review.headers = report.frames || {};
      if (report.reference) review.reference = report.reference;
      refresh();
    } catch (error) {
      review.headersKey = "";
      console.error(error);
    }
  }
  function refresh() {
    buildRows();
    renderFilters();
    renderSummary();
    renderTable();
    renderCharts();
    updateBulkPreview();
    if (review.selected && !review.rows.some(r => r.aligned === review.selected)) review.selected = null;
    updateInspector();
  }
  function render(result) {
    const previousOutput = review.result ? review.outputDir : null;
    review.result = result;
    review.outputDir = outputDir();
    if (previousOutput !== review.outputDir) { review.headers = {}; review.headersKey = ""; review.selected = null; review.lastBulk = null; $("bulk-undo").hidden = true; }
    review.reference = referencePath(result) || review.reference;
    if (!(result.frames || []).length) {
      review.rows = []; review.visible = [];
      $("quality-body").innerHTML = `<tr><td colspan="${COLUMN_COUNT}" class="empty">No aligned frames available for quality review.</td></tr>`;
      renderCharts(); updateInspector();
      return;
    }
    refresh();
    loadHeaders();
    if (!review.selected) { $("crop-empty").hidden = false; }
  }
  function reset(message) {
    review.result = null; review.rows = []; review.visible = []; review.selected = null; review.headersKey = "";
    $("quality-body").innerHTML = `<tr><td colspan="${COLUMN_COUNT}" class="empty"></td></tr>`;
    $("quality-body").querySelector("td").textContent = message;
    $("quality-summary").textContent = message;
    $("quality-status").textContent = "Review controls are locked while preprocessing is active.";
    ["keep-flagged", "reject-flagged", "finalize-review", "stack-method", "bulk-apply"].forEach(id => { $(id).disabled = true; });
    $("review-count").textContent = "";
    setChip("quality-chip", "PROCESSING", "running");
    renderCharts();
    updateInspector();
    ["crop-frame-image", "crop-reference-image", "crop-reference-split"].forEach(id => $(id).removeAttribute("src"));
    $("crop-overlay").replaceChildren(); $("crop-overlay-ref").replaceChildren();
    $("crop-empty").hidden = false;
    $("crop-readout").textContent = "Rotation errors show most clearly in the corners.";
  }
  function setLocked(locked) {
    const flagged = review.rows.some(r => r.flags.length);
    $("keep-flagged").disabled = locked || !flagged;
    $("reject-flagged").disabled = locked || !flagged;
    if (review.locked === locked) return;
    review.locked = locked;
    document.querySelectorAll("#quality-body .quality-decision").forEach(button => {
      button.disabled = locked || Boolean(button.dataset.unreliable);
    });
    updateBulkPreview();
    updateInspector();
  }
  window.NeonReview = { render, reset, setLocked, loadHeaders, select: selectFrame };
  setView("blink");
  if (state.calibrationResult) render(state.calibrationResult);
})();
