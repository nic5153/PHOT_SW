/* Epoch survey panel. Drives /api/epoch-survey/* (server.py, epoch_survey.py,
   epoch_search.py). Runs go through the shared job console; the live watch is
   a separate server thread whose log is shown here. */
(() => {
  const app = window.neonApp;
  const $ = (id) => document.getElementById(id);
  const lines = (text) => String(text || "").split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  const num = (value, digits = 2) => (value === "" || value == null || !Number.isFinite(Number(value)) ? "—" : Number(value).toFixed(digits));
  const STORE = "neon-epoch-survey-root";
  const view = { snapshot: null, timer: null, busy: false };

  try { const saved = localStorage.getItem(STORE); if (saved) $("es-root").value = saved; } catch (_) { /* storage unavailable */ }

  function root() {
    const value = $("es-root").value.trim();
    if (!value) throw new Error("Choose the survey folder first.");
    try { localStorage.setItem(STORE, value); } catch (_) { /* ignore */ }
    return value;
  }

  function setStatus(message, tone = "") {
    const el = $("es-status");
    el.textContent = message;
    el.dataset.tone = tone;
  }

  function settings() {
    const objects = $("es-objects").value.split(",").map(s => s.trim()).filter(Boolean);
    const r2 = { enabled: $("es-r2").checked, endpoint: $("es-r2-endpoint").value.trim(), bucket: $("es-r2-bucket").value.trim(),
                 prefix: $("es-r2-prefix").value.trim() || "m31/", inbox: $("es-r2-inbox").value.trim() };
    return {
      root: root(), name: $("es-name").value.trim() || "survey", objects, sources: lines($("es-sources").value),
      exclude: lines($("es-exclude").value),
      calibration: { darks: lines($("es-darks").value), flats: lines($("es-flats").value), dark_flats: lines($("es-dark-flats").value) },
      frames_per_visit: Math.max(2, Math.round(Number($("es-frames").value) || 3)),
      visit_gap_minutes: Number($("es-gap").value) || 20, detection_sigma: Number($("es-sigma").value) || 5,
      frame_sigma: Number($("es-frame-sigma").value) || 2.5, observer_code: $("es-observer").value.trim(),
      injections_per_visit: Math.max(0, Math.round(Number($("es-inject").value) || 0)),
      photometric_catalog: $("es-gaia").checked ? "gaia" : "", catalog_checks: $("es-catalogs").checked, r2,
      alert_webhook: $("es-webhook").value.trim(),
    };
  }

  function fill(config) {
    if (!config) return;
    $("es-name").value = config.name || "";
    $("es-objects").value = (config.objects || []).join(", ");
    $("es-sources").value = (config.sources || []).join("\n");
    $("es-exclude").value = (config.exclude || []).join("\n");
    const calibration = config.calibration || {};
    $("es-darks").value = (calibration.darks || []).join("\n");
    $("es-flats").value = (calibration.flats || []).join("\n");
    $("es-dark-flats").value = (calibration.dark_flats || []).join("\n");
    $("es-frames").value = config.frames_per_visit ?? 3;
    $("es-gap").value = config.visit_gap_minutes ?? 20;
    $("es-sigma").value = config.detection_sigma ?? 5;
    $("es-frame-sigma").value = config.frame_sigma ?? 2.5;
    $("es-observer").value = config.observer_code || "";
    $("es-inject").value = config.injections_per_visit ?? 0;
    $("es-gaia").checked = (config.photometric_catalog || "") === "gaia";
    $("es-catalogs").checked = Boolean(config.catalog_checks);
    $("es-webhook").value = config.alert_webhook || "";
    const r2 = config.r2 || {};
    $("es-r2").checked = Boolean(r2.enabled);
    if (r2.endpoint) $("es-r2-endpoint").value = r2.endpoint;
    if (r2.bucket) $("es-r2-bucket").value = r2.bucket;
    if (r2.prefix) $("es-r2-prefix").value = r2.prefix;
    if (r2.inbox) $("es-r2-inbox").value = r2.inbox;
  }

  function chip(label, value, tone) {
    const span = document.createElement("span");
    span.className = "metric" + (tone ? ` metric-${tone}` : "");
    span.innerHTML = `<b></b> <span></span>`;
    span.querySelector("b").textContent = value;
    span.querySelector("span").textContent = label;
    return span;
  }

  function link(path, label) {
    const a = document.createElement("a");
    a.className = "button ghost small";
    a.href = app.artifactUrl(path);
    a.textContent = label;
    a.target = "_blank"; a.rel = "noopener"; a.title = path;
    return a;
  }

  function renderSummary(snap) {
    const box = $("es-summary");
    box.replaceChildren();
    const visits = snap.visits || {};
    const done = visits.done || 0;
    const pending = Object.entries(visits).filter(([k]) => k !== "done").reduce((s, [, v]) => s + v, 0);
    const candidates = snap.candidates_summary || {};
    box.append(chip("epochs", String((snap.epochs || []).length)), chip("visits processed", String(done)));
    if (pending) box.append(chip("visits not processed", String(pending), "warn"));
    const counts = {};
    for (const row of snap.candidates || []) counts[row.status] = (counts[row.status] || 0) + 1;
    if (counts.confirmed) box.append(chip("confirmed candidates", String(counts.confirmed), "warn"));
    if (counts.new) box.append(chip("new candidates", String(counts.new)));
    if (counts.variable) box.append(chip("variables", String(counts.variable)));
    if (counts.unconfirmed) box.append(chip("unconfirmed", String(counts.unconfirmed)));
    if (counts.rejected) box.append(chip("rejected", String(counts.rejected)));
    for (const [field, ref] of Object.entries(snap.references || {})) {
      box.append(chip(`${field} reference depth (5σ, G)`, num(ref.depth, 2)));
    }
  }

  function renderAlerts(alerts) {
    const list = $("es-alerts");
    list.replaceChildren();
    if (!alerts?.length) { list.innerHTML = "<li>No alerts yet.</li>"; return; }
    for (const alert of alerts.slice().reverse()) {
      const li = document.createElement("li");
      li.textContent = `${alert.utc}  ${alert.status.toUpperCase()}  ${alert.object} ${alert.name}  ${alert.ra_hms} ${alert.dec_dms}` +
        (alert.mag ? `  mag ${alert.mag}` : "") + `  (${alert.type})`;
      list.append(li);
    }
  }

  function renderCandidates(rows) {
    const box = $("es-candidates");
    box.replaceChildren();
    const shown = (rows || []).filter(r => r.status === "confirmed" || r.status === "new");
    const others = (rows || []).filter(r => r.status === "variable" || r.status === "unconfirmed");
    if (!shown.length) {
      box.textContent = (rows || []).length ? `No new or confirmed transient candidates. ${others.length} variable or marginal source(s) are listed below and in candidates_all.csv.` : "No candidates yet.";
    }
    if (others.length) {
      const details = document.createElement("details");
      details.className = "survey-details";
      const summary = document.createElement("summary");
      summary.textContent = `${others.filter(r => r.status === "variable").length} variable and ${others.filter(r => r.status === "unconfirmed").length} unconfirmed (marginal or other-angle-only) source(s)`;
      const wrap = document.createElement("div");
      wrap.className = "table-wrap compact-table";
      const table = document.createElement("table");
      table.innerHTML = "<thead><tr><th>Object</th><th>Status</th><th>RA Dec</th><th>First seen</th><th class='num'>Max S/N</th><th class='num'>Det/visits</th></tr></thead>";
      const body = document.createElement("tbody");
      for (const row of others.slice(0, 200)) {
        const tr = document.createElement("tr");
        for (const [value, cls] of [[row.object], [row.status], [`${row.ra_hms} ${row.dec_dms}`], [row.first_detection_utc || "—"],
                                     [num(row.max_snr, 1), "num"], [`${row.n_detections}/${row.n_visits_covered}`, "num"]]) {
          const td = document.createElement("td"); td.textContent = value; if (cls) td.className = cls; tr.append(td);
        }
        body.append(tr);
      }
      table.append(body); wrap.append(table); details.append(summary, wrap);
      queueMicrotask(() => box.append(details));
    }
    for (const row of shown.slice(0, 60)) {
      const card = document.createElement("article");
      card.className = "survey-candidate";
      const header = document.createElement("header");
      const title = document.createElement("strong");
      title.textContent = `${row.object}  ${row.name}`;
      const status = document.createElement("span");
      status.className = "chip";
      status.dataset.tone = row.status === "confirmed" ? "warn" : row.status === "new" ? "running" : "neutral";
      status.textContent = `${row.status.toUpperCase()} · ${row.type}`;
      header.append(title, status);
      const facts = document.createElement("dl");
      const fact = (label, value) => { const dt = document.createElement("dt"); dt.textContent = label; const dd = document.createElement("dd"); dd.textContent = value; facts.append(dt, dd); };
      fact("RA, Dec (J2000)", `${row.ra_hms}  ${row.dec_dms}`);
      fact("Position error", `${num(row.pos_err_arcsec)}″`);
      fact("First detection (UTC)", row.first_detection_utc || "—");
      fact("Discovery mag (G)", row.discovery_mag ? `${num(row.discovery_mag)} ± ${num(row.discovery_mag_err)}` : "—");
      fact("Last non-detection", row.last_nondetection_utc ? `${row.last_nondetection_utc} (> ${num(row.last_nondetection_limit)})` : "—");
      fact("Latest / peak mag", `${num(row.latest_mag)} / ${num(row.peak_mag)}`);
      fact("Detections / visits", `${row.n_detections} / ${row.n_visits_covered}`);
      fact("Nights detected", row.n_epochs_detected);
      fact("Same-night confirmation", row.same_night_confirmed === "True" ? "yes" : "no");
      if (row.galaxy_r) fact("Galaxy radius (R/R25)", num(row.galaxy_r));
      if (row.flags) fact("Flags", row.flags.replace(/;/g, ", "));
      card.append(header, facts);
      for (const image of [row.stamps, row.lc_plot]) {
        if (!image) continue;
        const img = document.createElement("img");
        img.loading = "lazy"; img.src = app.artifactUrl(image) + `&v=${Date.now()}`; img.alt = `${row.object} review image`;
        card.append(img);
      }
      const actions = document.createElement("div");
      actions.className = "selection-actions";
      if (row.report_path) actions.append(link(row.report_path, "Report draft"));
      if (row.lc_path) actions.append(link(row.lc_path, "Light curve CSV"));
      const copy = document.createElement("button");
      copy.className = "button ghost small"; copy.type = "button"; copy.textContent = "Copy coordinates";
      copy.addEventListener("click", () => navigator.clipboard?.writeText(`${row.ra_hms} ${row.dec_dms}`));
      actions.append(copy);
      card.append(actions);
      box.append(card);
    }
  }

  function renderEpochs(epochs, archive) {
    const body = $("es-epochs");
    body.replaceChildren();
    const archived = new Map((archive || []).map(e => [e.id, e]));
    const rows = epochs?.length ? epochs : (archive || []).map(e => ({ epoch: e.id, night: e.night, n_frames: e.frame_count, n_visits: e.visit_count }));
    if (!rows.length) { body.innerHTML = '<tr><td colspan="8" class="empty">No epochs yet. Run "Archive plan" or "Process new visits".</td></tr>'; return; }
    for (const row of rows) {
      const tr = document.createElement("tr");
      const entry = archived.get(row.epoch);
      const size = entry ? `${(entry.archive_bytes / 1e9).toFixed(2)} GB (${(entry.original_bytes / entry.archive_bytes).toFixed(2)}×)` : "no";
      for (const [value, cls] of [[row.epoch], [row.night], [row.n_frames, "num"], [row.n_visits, "num"], [row.visits_done ?? "—", "num"],
                                   [num(row.lim_mag_visit_median), "num"], [num(row.lim_mag_night_stack), "num"], [size]]) {
        const td = document.createElement("td");
        td.textContent = value ?? "—";
        if (cls) td.className = cls;
        tr.append(td);
      }
      body.append(tr);
    }
  }

  function renderReference(snap) {
    const parts = [];
    for (const [field, ref] of Object.entries(snap.references || {})) {
      parts.push(`${field}: reference ${ref.id} from ${ref.visits} visits on ${(ref.nights || []).join(", ")}; FWHM ${num(ref.fwhm_px)} px ` +
        `(${num((ref.fwhm_px || 0) * (ref.pixel_scale || 1))}″); G zero point ${num(ref.zp, 3)}; astrometry vs Gaia ${num(ref.astrometry_rms)}″ rms; 5σ depth ${num(ref.depth)}.`);
    }
    const calibration = snap.calibration || {};
    if (calibration.darks?.length) parts.push(`Darks: ${calibration.darks.map(d => `${d.count}×${d.exposure}s (gain ${d.gain})`).join(", ")}.`);
    if (calibration.flats?.length) parts.push(`Flats: ${calibration.flats.map(f => `${f.count}×${f.filter} (${(f.nights || []).join(", ")})`).join(", ")}.`);
    if (calibration.bad_pixels != null) parts.push(`${calibration.bad_pixels} bad pixels masked.`);
    for (const rejected of calibration.rejected_darks || []) {
      parts.push(`WARNING: ${rejected.count} × ${rejected.exposure}s darks in ${rejected.folder} are brighter (${Math.round(rejected.median)} ADU) than longer darks (${Math.round(rejected.reference_median)} ADU); they saw light and were excluded.`);
    }
    $("es-reference").textContent = parts.join(" ") || "No reference yet; the first run builds one from the sharpest visits over several nights.";
  }

  function renderTables(tables) {
    const box = $("es-tables");
    box.replaceChildren();
    for (const [name, path] of Object.entries(tables || {})) box.append(link(path, name));
    if (!box.children.length) box.textContent = "Tables appear after the first run.";
  }

  function renderWatch(watch) {
    const watching = Boolean(watch?.watching);
    const job = app.state?.job || {};
    app.setChip("es-state", watching ? "WATCHING" : view.snapshot?.configured ? "READY" : "NOT LOADED", watching ? "running" : view.snapshot?.configured ? "good" : "neutral");
    $("es-watch-log").textContent = (watch?.log || []).join("\n") || "Not watching.";
    $("es-watch").disabled = view.busy || watching;
    $("es-unwatch").disabled = view.busy || !watching;
    for (const id of ["es-run", "es-rebuild", "es-save", "es-archive-write"]) $(id).disabled = view.busy || watching;
  }

  function render(snap) {
    view.snapshot = snap;
    if (snap.configured) fill(snap.config);
    renderSummary(snap);
    renderAlerts(snap.alerts);
    renderCandidates(snap.candidates);
    renderEpochs(snap.epochs, snap.archive);
    renderReference(snap);
    renderTables(snap.tables);
    renderWatch(snap.watch);
  }

  async function load(quiet = false) {
    let path;
    try { path = root(); } catch (error) { if (!quiet) setStatus(error.message, "error"); return; }
    try {
      const snap = await app.request(`/api/epoch-survey/status?root=${encodeURIComponent(path)}`);
      render(snap);
      if (!quiet) setStatus(snap.configured ? `Loaded ${path}.` : `No survey.json in ${path}. Fill in the settings and press Save settings to create the survey.`,
                            snap.configured ? "" : "warn");
      if (!snap.configured) $("es-settings").open = true;
    } catch (error) {
      if (!quiet) setStatus(error.message, "error");
    }
  }

  async function post(route, body, message) {
    if (view.busy) return;
    view.busy = true;
    renderWatch(view.snapshot?.watch);
    try {
      const result = await app.request(route, { method: "POST", body: JSON.stringify(body) });
      if (result && result.accepted) {
        setStatus(message || "Started; follow progress in the job console.");
        app.startPolling?.();
      } else if (result && "configured" in result) {
        render(result);
        setStatus(message || "Saved.");
      } else if (result && "watching" in result) {
        setStatus(message || "Done.");
        await load(true);
      }
    } catch (error) {
      setStatus(error.message, "error");
    } finally {
      view.busy = false;
      renderWatch(view.snapshot?.watch);
    }
  }

  const guard = (fn) => () => { try { fn(); } catch (error) { setStatus(error.message, "error"); } };
  $("es-load").addEventListener("click", () => load());
  $("es-save").addEventListener("click", guard(() => post("/api/epoch-survey/config", settings(), "Survey settings saved to survey.json.")));
  $("es-archive-plan").addEventListener("click", guard(() => post("/api/epoch-survey/archive", { root: root(), write: false },
    "Archive plan running; the job console lists each epoch. Nothing is written.")));
  $("es-archive-write").addEventListener("click", guard(() => {
    if (!confirm("Write lossless epoch tarballs into the survey folder? Every frame is verified pixel-for-pixel. Original files are not changed or deleted.")) return;
    post("/api/epoch-survey/archive", { root: root(), write: true }, "Writing the epoch archive; originals are left untouched.");
  }));
  $("es-run").addEventListener("click", guard(() => post("/api/epoch-survey/run", { root: root(), inject: Math.max(0, Math.round(Number($("es-inject").value) || 0)) },
    "Processing every new visit; the job console shows each visit as it finishes.")));
  $("es-rebuild").addEventListener("click", guard(() => {
    if (!confirm("Rebuild the field reference from the sharpest visits and reprocess every visit against it?")) return;
    post("/api/epoch-survey/run", { root: root(), rebuild_reference: true }, "Rebuilding the reference, then reprocessing all visits.");
  }));
  $("es-watch").addEventListener("click", guard(() => post("/api/epoch-survey/watch", { root: root(), action: "start" },
    "Live watch started: each visit is processed as soon as its exposures arrive.")));
  $("es-unwatch").addEventListener("click", guard(() => post("/api/epoch-survey/watch", { root: root(), action: "stop" }, "Stopping the live watch.")));

  window.addEventListener("neon-job-finished", () => load(true));
  function schedule() {
    clearTimeout(view.timer);
    view.timer = setTimeout(async () => {
      const section = $("survey");
      if (section && !section.hidden && view.snapshot?.configured) await load(true);
      schedule();
    }, view.snapshot?.watch?.watching ? 15000 : 60000);
  }
  load(true).then(schedule);
})();
