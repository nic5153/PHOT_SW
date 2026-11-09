/* Survey & transient watch panel. Drives /api/survey/* (see server.py,
   survey_watch.py and survey.py for the request and response shapes).
   The watcher runs on the local server; this page only configures it,
   shows its state, and lists visits and candidates for human review. */
(() => {
  const app = window.neonApp;
  const $ = (id) => document.getElementById(id);
  const FIELDS = {
    input_dir: ["survey-input", "text"],
    output_dir: ["survey-output", "text"],
    expected_frames: ["survey-frames", "int"],
    group_gap_minutes: ["survey-gap", "number"],
    visit_quiet_seconds: ["survey-quiet", "number"],
    min_snr: ["survey-snr", "number"],
    solver: ["survey-solver", "text"],
    photometric_catalog: ["survey-catalog", "text"],
    reporting_band: ["survey-band", "text"],
    gain_e_per_adu: ["survey-gain", "optional"],
    astrometric_systematic_arcsec: ["survey-astrometry", "optional"],
    observer_code: ["survey-observer-code", "text"],
    auto_calibration: ["survey-calibration", "bool"],
    catalog_checks: ["survey-catalog-checks", "bool"],
    r2_enabled: ["survey-r2-enabled", "bool"],
    r2_endpoint: ["survey-r2-endpoint", "text"],
    r2_bucket: ["survey-r2-bucket", "text"],
    r2_prefix: ["survey-r2-prefix", "text"],
    settle_seconds: ["survey-settle", "number"],
    poll_seconds: ["survey-poll", "number"],
    reference_paths: ["survey-references", "lines"],
    equipment: ["survey-equipment", "json"],
  };
  const survey = { timer: null, filled: false, busy: false, snapshot: null };
  const lines = (text) => String(text || "").split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  const fmt = (value, digits = 2) => (Number.isFinite(value) ? Number(value).toFixed(digits) : "—");
  const basename = (path) => String(path || "").split(/[\\/]/).pop();

  function collectConfig() {
    const config = {};
    for (const [key, [id, kind]] of Object.entries(FIELDS)) {
      const el = $(id);
      if (kind === "bool") config[key] = el.checked;
      else if (kind === "int") config[key] = Math.round(Number(el.value));
      else if (kind === "number") config[key] = Number(el.value);
      else if (kind === "optional") config[key] = el.value.trim() === "" ? null : Number(el.value);
      else if (kind === "lines") config[key] = lines(el.value);
      else if (kind === "json") {
        try { config[key] = JSON.parse(el.value.trim() || "{}"); }
        catch (_) { throw new Error("Equipment metadata must be valid JSON, for example {\"telescope\": \"RedCat 51\"}."); }
        if (!config[key] || typeof config[key] !== "object" || Array.isArray(config[key])) throw new Error("Equipment metadata must be a JSON object.");
      } else config[key] = el.value.trim();
    }
    if (!config.input_dir || !config.output_dir) throw new Error("Choose the survey input and output directories.");
    return config;
  }

  function fillConfig(config) {
    if (!config || !config.input_dir) return;
    for (const [key, [id, kind]] of Object.entries(FIELDS)) {
      if (!(key in config)) continue;
      const el = $(id), value = config[key];
      if (kind === "bool") el.checked = Boolean(value);
      else if (kind === "lines") el.value = (value || []).join("\n");
      else if (kind === "json") el.value = JSON.stringify(value || {}, null, 2);
      else el.value = value ?? "";
    }
  }

  function setStatus(message, tone = "") {
    const el = $("survey-status");
    el.textContent = message;
    el.dataset.tone = tone;
  }

  async function call(route, body, describe) {
    if (survey.busy) return null;
    survey.busy = true;
    updateButtons();
    try {
      const options = body === undefined ? {} : { method: "POST", body: JSON.stringify(body) };
      const snapshot = await app.request(route, options);
      if (snapshot && "enabled" in snapshot) render(snapshot);
      if (describe) setStatus(describe(snapshot));
      return snapshot;
    } catch (error) {
      setStatus(error.message, "error");
      return null;
    } finally {
      survey.busy = false;
      updateButtons();
      schedule();
    }
  }

  function updateButtons() {
    const snap = survey.snapshot || {};
    const active = Boolean(snap.enabled), running = Boolean(snap.running_job);
    const locked = survey.busy || active || running;
    $("survey-start").disabled = survey.busy || active || running;
    $("survey-stop").disabled = survey.busy || !active;
    ["survey-save", "survey-scan", "survey-process", "survey-build-reference"].forEach(id => { $(id).disabled = locked; });
  }

  function renderState(snap) {
    const active = snap.enabled, running = snap.running_job;
    const text = running ? "PROCESSING" : active ? (snap.mode === "once" ? "CHECKING ONCE" : "WATCHING") : "STOPPED";
    app.setChip("survey-state", text, running ? "running" : active ? "good" : "neutral");
    const scanned = snap.last_scan ? ` Last check ${new Date(snap.last_scan * 1000).toLocaleTimeString()}.` : "";
    setStatus(`${snap.message || ""}${scanned}`);
  }

  function renderPending(pending) {
    const list = $("survey-pending");
    list.replaceChildren();
    if (!pending?.length) { list.innerHTML = "<li>No pending exposures.</li>"; return; }
    for (const item of pending.slice(0, 200)) {
      const li = document.createElement("li");
      const what = item.paths ? `${item.paths.length} × ${item.filter_name || "exposure"} (${item.paths.map(basename).slice(0, 3).join(", ")}${item.paths.length > 3 ? ", …" : ""})` : basename(item.path);
      li.textContent = `${what}: ${item.reason}`;
      li.title = item.paths ? item.paths.join("\n") : item.path;
      list.append(li);
    }
    if (pending.length > 200) { const li = document.createElement("li"); li.textContent = `…and ${pending.length - 200} more`; list.append(li); }
  }

  function renderCloud(cloud) {
    const el = $("survey-cloud-status");
    if (!$("survey-r2-enabled").checked) { el.textContent = "R2 reception is disabled."; return; }
    if (!cloud || !Object.keys(cloud).length) { el.textContent = "R2 reception is enabled; no pull has run yet. Pulls happen while the watcher runs."; return; }
    const errors = cloud.errors || [];
    el.textContent = `Last pull: ${cloud.downloaded ?? 0} downloaded, ${cloud.skipped ?? 0} already present` + (errors.length ? `. Errors: ${errors.slice(0, 3).join("; ")}` : ".");
  }

  function link(path, label) {
    const a = document.createElement("a");
    a.className = "button ghost small";
    a.href = app.artifactUrl(path);
    a.textContent = label || basename(path);
    a.target = "_blank"; a.rel = "noopener";
    a.title = path;
    return a;
  }

  function definition(list, term, value) {
    const wrap = document.createElement("div");
    const dt = document.createElement("dt"); dt.textContent = term;
    const dd = document.createElement("dd"); dd.textContent = value;
    wrap.append(dt, dd); list.append(wrap);
  }

  function renderCandidate(candidate) {
    const card = document.createElement("article");
    card.className = "survey-candidate";
    const header = document.createElement("header");
    const title = document.createElement("strong"); title.textContent = candidate.id;
    const status = document.createElement("span"); status.className = "chip"; status.dataset.tone = "warn";
    status.textContent = (candidate.readiness?.status || "review_required").replaceAll("_", " ");
    header.append(title, status);
    card.append(header);
    const discovery = candidate.discovery || {};
    const facts = document.createElement("dl");
    definition(facts, "Position (ICRS)", Number.isFinite(candidate.ra_deg) ? `RA ${candidate.ra_deg.toFixed(6)}° · Dec ${candidate.dec_deg.toFixed(6)}°` : "—");
    definition(facts, "Discovery (UTC)", discovery.utc || "—");
    definition(facts, "Filter", `${discovery.filter || "—"}${discovery.reporting_band ? ` → ${discovery.reporting_band}` : ""}`);
    definition(facts, "Visit S/N", fmt(discovery.snr, 1));
    definition(facts, "Difference flux", Number.isFinite(discovery.flux_adu) ? `${fmt(discovery.flux_adu, 0)} ± ${fmt(discovery.flux_error_adu, 0)} ADU` : "—");
    definition(facts, "Independent detections", String((candidate.confirmations || []).length));
    if (Number.isFinite(discovery.differential_magnitude)) definition(facts, "Instrumental differential mag", `${fmt(discovery.differential_magnitude)} ± ${fmt(discovery.differential_magnitude_error)}`);
    const astrometry = candidate.astrometry || {};
    definition(facts, "Centroid σ", Number.isFinite(astrometry.centroid_sigma_arcsec) ? `${fmt(astrometry.centroid_sigma_arcsec)}″` : "—");
    card.append(facts);
    const packet = candidate.packet || null;
    if (packet?.finding_chart) {
      const image = document.createElement("img");
      image.src = app.artifactUrl(packet.finding_chart); image.alt = `Finding chart for ${candidate.id}`; image.loading = "lazy";
      card.append(image);
    }
    const actions = document.createElement("div"); actions.className = "selection-actions";
    for (const [key, label] of [["difference", "Difference FITS"], ["discovery", "Discovery FITS"], ["reference", "Reference FITS"]]) {
      if (candidate.products?.[key]) actions.append(link(candidate.products[key], label));
    }
    if (packet?.report) actions.append(link(packet.report, "Review notes"));
    if (packet?.manifest) {
      actions.append(link(packet.manifest, "Packet JSON"));
      const check = document.createElement("button");
      check.type = "button"; check.className = "button secondary small"; check.textContent = "Refresh catalog checks";
      const output = document.createElement("pre"); output.className = "survey-checks"; output.hidden = true;
      check.addEventListener("click", async () => {
        check.disabled = true; output.hidden = false; output.textContent = "Querying catalogs (coordinates and times only)…";
        try {
          const result = await app.request("/api/survey/catalog-check", { method: "POST", body: JSON.stringify({ packet_path: packet.manifest }) });
          output.textContent = Object.entries(result.external_checks || {}).map(([name, value]) => `${name}: ${value.status}${value.note ? ` — ${value.note}` : ""}`).join("\n")
            + `\n\n${(result.blockers || []).length} review item(s) remain. Nothing was submitted.`;
        } catch (error) { output.textContent = error.message; }
        finally { check.disabled = false; }
      });
      actions.append(check);
      card.append(actions, output);
    } else {
      card.append(actions);
    }
    const blockers = candidate.readiness?.blockers || [];
    if (blockers.length) {
      const details = document.createElement("details");
      const summary = document.createElement("summary"); summary.textContent = `${blockers.length} review item(s) before any report`;
      const list = document.createElement("ul"); list.className = "survey-blockers";
      blockers.forEach(text => { const li = document.createElement("li"); li.textContent = text; list.append(li); });
      details.append(summary, list); card.append(details);
    }
    return card;
  }

  function renderResults(result) {
    const container = $("survey-results");
    container.replaceChildren();
    if (!result || result.kind !== "survey") { container.textContent = "No survey products yet."; return; }
    const visits = result.visits || [], candidates = result.candidates || [];
    const summary = document.createElement("p");
    summary.className = "vetting-summary";
    summary.textContent = `Status ${result.status} · ${visits.length} visit(s) · ${candidates.length} candidate(s) · ${(result.processed_paths || []).length} exposures processed` +
      ((result.failed_paths || []).length ? ` · ${result.failed_paths.length} failed` : "") + ((result.pending_paths || []).length ? ` · ${result.pending_paths.length} pending` : "");
    container.append(summary);
    if (visits.length) {
      const wrap = document.createElement("div"); wrap.className = "table-wrap survey-visit-table";
      const table = document.createElement("table");
      table.innerHTML = "<thead><tr><th>Visit midpoint (UTC)</th><th>Filter</th><th class=\"num\">Exposures</th><th class=\"num\">Integration</th><th class=\"num\">FWHM</th><th class=\"num\">Candidates</th><th>Products</th></tr></thead>";
      const body = document.createElement("tbody");
      for (const visit of visits.slice().reverse()) {
        const tr = document.createElement("tr");
        for (const [value, cls] of [[visit.utc || "—", ""], [visit.filter, ""], [String((visit.frames || []).length), "num"],
          [`${fmt(visit.exposure_seconds, 0)} s`, "num"], [`${fmt(visit.fwhm_pixels, 2)} px`, "num"], [String((visit.candidates || []).length), "num"]]) {
          const td = document.createElement("td"); td.textContent = value; if (cls) td.className = cls; tr.append(td);
        }
        const td = document.createElement("td");
        if (visit.products?.difference) td.append(link(visit.products.difference, "difference"));
        tr.append(td);
        body.append(tr);
      }
      table.append(body); wrap.append(table); container.append(wrap);
    }
    if (candidates.length) {
      const ordered = candidates.slice().sort((a, b) => (b.discovery?.snr || 0) - (a.discovery?.snr || 0));
      const note = document.createElement("p"); note.className = "scout-note";
      note.textContent = `Candidates are unclassified detections for human review, strongest first${ordered.length > 50 ? "; showing the first 50" : ""}. Catalog non-matches do not establish a new source.`;
      container.append(note);
      ordered.slice(0, 50).forEach(candidate => container.append(renderCandidate(candidate)));
    } else if (visits.length) {
      const none = document.createElement("p"); none.className = "scout-note";
      none.textContent = "No candidate met the three-exposure confirmation criteria in the processed visits.";
      container.append(none);
    }
    const rms = result.rms || [];
    if (rms.length) {
      const actions = document.createElement("div"); actions.className = "selection-actions";
      for (const product of rms) for (const [name, path] of Object.entries(product.products || {})) actions.append(link(path, `${product.filter} ${name.replaceAll("_", " ")}`));
      const label = document.createElement("p"); label.className = "scout-note"; label.textContent = "Temporal RMS across visits (exploratory; PSF variation can mimic variability):";
      container.append(label, actions);
    }
    const messages = result.messages || [];
    if (messages.length) {
      const details = document.createElement("details"); details.className = "survey-details";
      const summaryEl = document.createElement("summary"); summaryEl.textContent = `Run notes and limitations (${messages.length})`;
      const list = document.createElement("ul"); messages.forEach(text => { const li = document.createElement("li"); li.textContent = text; list.append(li); });
      details.append(summaryEl, list); container.append(details);
    }
  }

  function render(snap) {
    survey.snapshot = snap;
    if (!survey.filled) { fillConfig(snap.config); survey.filled = true; }
    renderState(snap);
    renderPending(snap.pending);
    renderCloud(snap.cloud);
    renderResults(snap.result);
    updateButtons();
  }

  function schedule() {
    const snap = survey.snapshot || {};
    const live = snap.enabled || snap.running_job;
    if (live && !survey.timer) survey.timer = setInterval(refresh, 5000);
    if (!live && survey.timer) { clearInterval(survey.timer); survey.timer = null; }
  }

  async function refresh() {
    try {
      render(await app.request("/api/survey/status"));
    } catch (error) {
      setStatus(`Survey status unavailable: ${error.message}`, "error");
    }
    schedule();
  }

  function withConfig(action) {
    return () => {
      let config;
      try { config = collectConfig(); } catch (error) { setStatus(error.message, "error"); return; }
      action(config);
    };
  }

  $("survey-save").addEventListener("click", withConfig(config =>
    call("/api/survey/config", config, () => "Settings saved on this computer. The watcher does not start until you choose Start.")));
  $("survey-scan").addEventListener("click", withConfig(config =>
    call("/api/survey/scan", config, snap => `${snap.pending?.length || 0} pending item(s) found. ${snap.message || ""}`)));
  $("survey-process").addEventListener("click", withConfig(config =>
    call("/api/survey/process", config, snap => snap.message || "Processing ready visits once.")));
  $("survey-start").addEventListener("click", withConfig(config =>
    call("/api/survey/start", config, snap => snap.message || "Watching for closed visits.")));
  $("survey-stop").addEventListener("click", () => call("/api/survey/stop", {}, snap => snap.message));
  ["survey-r2-enabled"].forEach(id => $(id).addEventListener("change", () => renderCloud(survey.snapshot?.cloud)));

  $("survey-build-reference").addEventListener("click", withConfig(async config => {
    const reviewed = lines($("survey-reviewed-paths").value);
    if (!reviewed.length) { setStatus("List earlier raw exposures (one full path per line) to build a reference from.", "error"); return; }
    if (!$("survey-reference-reviewed").checked) { setStatus("Confirm you reviewed these exposures for artifacts and candidate contamination first.", "error"); return; }
    try {
      await app.request("/api/survey/reference", { method: "POST", body: JSON.stringify({ ...config, reviewed_paths: reviewed, reference_reviewed: true }) });
      setStatus("Building the reviewed reference in the background; progress appears in the pipeline log.");
      document.getElementById("job-title").textContent = "Building survey reference";
      app.startPolling();
    } catch (error) { setStatus(error.message, "error"); }
  }));

  window.addEventListener("neon-survey-result", (event) => {
    const result = event.detail || {};
    if (result.kind === "survey_reference") {
      const existing = lines($("survey-references").value);
      $("survey-references").value = [...new Set([...existing, ...(result.reference_paths || [])])].join("\n");
      setStatus(`Reference built: ${(result.reference_paths || []).length} file(s) added to the reference list. Review them, then save settings or start watching.`);
    }
    refresh();
  });

  refresh();
})();
