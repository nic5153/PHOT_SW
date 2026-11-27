/* Calibration frame inspection: master darks, flats, biases and the raw frames behind them. */
(() => {
  const el = (id) => document.getElementById(id);
  const ICON = { ok: ["good", "✓", "OK"], info: ["info", "i", "Note"], warn: ["warn", "!", "Check"], bad: ["critical", "×", "Problem"] };
  const TONE = { ok: "good", info: "neutral", warn: "warn", bad: "error" };
  const LEVEL_RANK = { ok: 0, info: 1, warn: 2, bad: 3 };
  let report = null;
  let loadedFor = null;

  function make(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function icon(level) {
    const [cls, glyph, label] = ICON[level] || ICON.info;
    const node = make("span", `status-icon ${cls}`, glyph);
    node.setAttribute("role", "img");
    node.setAttribute("aria-label", label);
    return node;
  }

  function chip(text, level) {
    const node = make("span", "chip", text);
    node.dataset.tone = TONE[level] || "neutral";
    return node;
  }

  function outputDir() { return (el("output-path")?.value || "").trim(); }

  function setStatus(text) { el("calib-inspect-status").textContent = text || ""; }

  function imageUrl(path) {
    return `/api/artifact?path=${encodeURIComponent(path)}&v=${encodeURIComponent(report?.created || "")}`;
  }

  function number(value, digits = 4) {
    if (value == null || !Number.isFinite(Number(value))) return "–";
    const v = Number(value);
    return Math.abs(v) >= 10 ** digits ? Math.round(v).toLocaleString() : String(Number(v.toPrecision(digits)));
  }

  function percent(value, digits = 3) {
    return value == null || !Number.isFinite(Number(value)) ? "–" : `${Number((100 * value).toPrecision(digits))}%`;
  }

  function timeOf(date) {
    if (!date) return "–";
    const match = String(date).match(/^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}:\d{2}:\d{2})/);
    return match ? `${match[2]}-${match[3]} ${match[4]}` : String(date);
  }

  function checkList(checks) {
    const list = make("ul", "ci-checks");
    for (const check of checks || []) {
      const item = make("li");
      item.dataset.level = check.level;
      const body = make("div");
      body.append(make("b", null, check.title));
      if (check.text) body.append(make("span", null, check.text));
      item.append(icon(check.level), body);
      list.append(item);
    }
    return list;
  }

  function statsList(stats) {
    const list = make("dl", "ci-stats");
    for (const [label, value] of stats || []) {
      list.append(make("dt", null, label), make("dd", null, value));
    }
    return list;
  }

  /* ---------------- summary ---------------- */
  function renderSummary(container) {
    const summary = report.summary || {};
    const box = make("div", "ci-summary");
    const head = make("div", "ci-summary-head");
    const level = summary.level || "ok";
    head.append(chip({ ok: "All good", info: "Notes only", warn: "Check", bad: "Problems found" }[level] || level, level));
    const parts = [`${summary.masters || 0} master${summary.masters === 1 ? "" : "s"}`,
      `${summary.frames || 0} raw frame${summary.frames === 1 ? "" : "s"} in ${summary.groups || 0} group${summary.groups === 1 ? "" : "s"}`,
      `${summary.flagged_frames || 0} flagged`];
    head.append(make("span", "ci-summary-counts", parts.join(" · ")));
    const when = report.created ? new Date(report.created) : null;
    head.append(make("span", "panel-note",
      `${report.source === "run" ? "This run's calibration frames" : report.source === "selection" ? "Selected frames (no run yet)" : "Masters only"}`
      + (when && !Number.isNaN(when.getTime()) ? ` · inspected ${when.toLocaleString()}` : "")));
    box.append(head);
    const issues = summary.issues || [];
    if (issues.length) {
      const list = make("ul", "ci-issues");
      for (const issue of issues.slice(0, 10)) {
        const item = make("li");
        item.append(icon(issue.level), make("span", null, issue.text));
        list.append(item);
      }
      if (issues.length > 10) list.append(make("li", "panel-note", `… and ${issues.length - 10} more below.`));
      box.append(list);
    } else {
      box.append(make("p", "scout-note", "No problems found in the masters or the calibration frames."));
    }
    container.append(box);
  }

  /* ---------------- masters ---------------- */
  function masterCard(master) {
    const card = make("article", "ci-card");
    card.dataset.level = master.level;
    const head = make("header", "ci-card-head");
    head.append(make("h4", null, master.label), chip({ ok: "OK", info: "Note", warn: "Check", bad: "Problem" }[master.level], master.level));
    card.append(head);
    card.append(make("p", "ci-file", master.name));
    const images = master.images || {};
    if (images.preview || images.map) {
      const row = make("div", "ci-images");
      for (const [key, label] of [["preview", "Master, stretched"], ["map", master.kind === "flat" ? "Response map" : "Large-scale signal"]]) {
        if (!images[key]) continue;
        const figure = make("figure");
        const link = make("a");
        link.href = imageUrl(images[key]); link.target = "_blank"; link.rel = "noopener";
        link.title = "Open full size";
        const img = make("img");
        img.loading = "lazy"; img.alt = `${master.label}: ${label}`; img.src = imageUrl(images[key]);
        link.append(img);
        figure.append(link, make("figcaption", null, label));
        row.append(figure);
      }
      card.append(row);
      if (master.map_caption) card.append(make("p", "ci-caption", master.map_caption));
    }
    card.append(checkList(master.checks));
    if (master.stats?.length) {
      const details = make("details", "ci-stats-details");
      details.append(make("summary", null, "Statistics"), statsList(master.stats));
      card.append(details);
    }
    return card;
  }

  function renderMasters(container) {
    const masters = report.masters || [];
    const section = make("section", "ci-section");
    section.append(make("h3", null, "Master frames"));
    if (!masters.length) {
      section.append(make("p", "scout-note", "No masters in this output folder yet: run calibration (Step 2) to build them. The raw frames below can be checked before that."));
    } else {
      const grid = make("div", "ci-master-grid");
      masters.forEach((master) => grid.append(masterCard(master)));
      section.append(grid);
    }
    container.append(section);
  }

  /* ---------------- frame groups ---------------- */
  function frameValue(group, frame) {
    if (group.kind === "flat" && frame.level_fraction != null) return 100 * frame.level_fraction;
    return frame.level;
  }

  function chart(group) {
    const frames = group.frames.filter((frame) => Number.isFinite(frameValue(group, frame)));
    if (frames.length < 2) return null;
    const wrap = make("div", "ci-chart");
    const W = 640, H = 150, left = 58, right = 12, top = 12, bottom = 26;
    const values = frames.map((frame) => frameValue(group, frame));
    let low = Math.min(...values), high = Math.max(...values);
    if (high - low < 1e-9) { low -= 1; high += 1; }
    const pad = (high - low) * 0.12; low -= pad; high += pad;
    const x = (i) => left + (frames.length === 1 ? 0.5 : i / (frames.length - 1)) * (W - left - right);
    const y = (v) => top + (1 - (v - low) / (high - low)) * (H - top - bottom);
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("role", "img");
    const unit = group.kind === "flat" && frames[0].level_fraction != null ? "% of full scale" : "ADU";
    svg.setAttribute("aria-label", `${group.label}: level of each frame in time order (${unit}). The table below lists the values.`);
    const add = (tag, attrs, text) => {
      const node = document.createElementNS(ns, tag);
      for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
      if (text != null) node.textContent = text;
      svg.append(node);
      return node;
    };
    const ticks = [low + pad, (low + high) / 2, high - pad];
    for (const tick of ticks) {
      add("line", { x1: left, x2: W - right, y1: y(tick), y2: y(tick), class: "ci-grid" });
      add("text", { x: left - 6, y: y(tick) + 4, "text-anchor": "end", class: "ci-axis" }, number(tick, 4));
    }
    add("text", { x: left, y: H - 6, class: "ci-axis" }, "first frame");
    add("text", { x: W - right, y: H - 6, "text-anchor": "end", class: "ci-axis" }, `frame ${frames.length} · time order · level in ${unit}`);
    const tip = make("div", "ci-tip");
    tip.hidden = true;
    frames.forEach((frame, index) => {
      const cx = x(index), cy = y(frameValue(group, frame));
      const level = frame.level_flag || "ok";
      add("circle", { cx, cy, r: level === "ok" || level === "info" ? 4 : 5.5, class: `ci-dot ci-dot-${level}` });
      const hit = add("circle", { cx, cy, r: 10, class: "ci-hit", tabindex: "0" });
      const show = () => {
        tip.replaceChildren(make("b", null, frame.name),
          make("span", null, `${number(frameValue(group, frame), 5)} ${unit}${frame.temperature != null ? ` · ${frame.temperature.toFixed(1)} °C` : ""}`),
          ...frame.flags.filter((flag) => flag.level !== "info").map((flag) => make("span", `ci-tip-flag ${flag.level}`, flag.text)));
        tip.hidden = false;
        const box = svg.getBoundingClientRect();
        const scale = box.width / W;
        tip.style.left = `${Math.min(cx * scale, box.width - 240)}px`;
        tip.style.top = `${cy * scale + 12}px`;
      };
      hit.addEventListener("mouseenter", show);
      hit.addEventListener("focus", show);
      hit.addEventListener("mouseleave", () => { tip.hidden = true; });
      hit.addEventListener("blur", () => { tip.hidden = true; });
    });
    wrap.append(svg, tip);
    return wrap;
  }

  const COLUMNS = {
    dark: [
      ["#", (f) => String(f.index + 1), "num"], ["File", (f) => f.name], ["Time", (f) => timeOf(f.date)],
      ["Exp (s)", (f) => number(f.exposure), "num"], ["Temp (°C)", (f) => f.temperature == null ? "–" : f.temperature.toFixed(1), "num"],
      ["Level (ADU)", (f) => number(f.level, 6), "num"], ["Δ median", (f) => number(f.deviation, 3), "num"],
      ["Noise (ADU)", (f) => number(f.noise, 4), "num"], ["Uneven (ADU)", (f) => number(f.structure, 3), "num"],
    ],
    flat: [
      ["#", (f) => String(f.index + 1), "num"], ["File", (f) => f.name], ["Time", (f) => timeOf(f.date)],
      ["Filter", (f) => f.filter || "–"], ["Exp (s)", (f) => number(f.exposure), "num"],
      ["Level", (f) => f.level_fraction == null ? number(f.level, 5) : percent(f.level_fraction, 3), "num"],
      ["Δ median", (f) => percent(f.deviation, 2), "num"], ["Noise", (f) => percent(f.level ? f.noise / f.level : null, 2), "num"],
      ["Shape Δ", (f) => percent(f.structure, 2), "num"],
    ],
  };

  function frameTable(group, onlyFlagged) {
    const columns = COLUMNS[group.kind === "flat" ? "flat" : "dark"];
    const wrap = make("div", "table-wrap ci-table");
    const table = make("table");
    const head = make("tr");
    for (const [label, , cls] of columns) head.append(make("th", cls, label));
    head.append(make("th", null, "Findings"));
    const thead = make("thead");
    thead.append(head);
    table.append(thead);
    const body = make("tbody");
    for (const frame of group.frames) {
      const level = frame.level_flag || "ok";
      if (onlyFlagged && LEVEL_RANK[level] < 2) continue;
      const row = make("tr");
      row.dataset.level = level;
      for (const [, value, cls] of columns) {
        const cell = make("td", cls, frame.error ? "" : value(frame));
        if (cls !== "num") cell.title = cell.textContent;
        row.append(cell);
      }
      if (frame.error) row.children[1].textContent = frame.name;
      const findings = make("td", "ci-findings");
      for (const flag of frame.flags || []) {
        const line = make("div");
        line.append(icon(flag.level), make("span", null, flag.text));
        findings.append(line);
      }
      if (!frame.flags?.length) findings.textContent = "–";
      row.append(findings);
      body.append(row);
    }
    table.append(body);
    wrap.append(table);
    return wrap;
  }

  function groupBlock(group) {
    const details = make("details", "ci-group");
    details.dataset.level = group.level;
    details.open = LEVEL_RANK[group.level] >= 2;
    const summary = make("summary");
    summary.append(icon(group.level), make("span", "ci-group-label", group.label),
      make("span", "panel-note", `${group.count} frame${group.count === 1 ? "" : "s"}`));
    if (group.flagged) summary.append(chip(`${group.flagged} flagged`, group.frames.some((f) => f.level_flag === "bad") ? "bad" : "warn"));
    details.append(summary);
    const body = make("div", "ci-group-body");
    body.append(checkList(group.checks));
    if (group.stats?.length) body.append(statsList(group.stats));
    const plot = group.frames?.length ? chart(group) : null;
    if (plot) body.append(plot);
    if (group.frames?.length) {
      const holder = make("div");
      let onlyFlagged = group.flagged > 0 && group.frames.length > 30;
      const controls = make("div", "ci-table-controls");
      if (group.flagged > 0 && group.frames.length > 1) {
        const label = make("label", "inline-label");
        const box = make("input");
        box.type = "checkbox"; box.checked = onlyFlagged;
        box.addEventListener("change", () => { onlyFlagged = box.checked; holder.replaceChildren(frameTable(group, onlyFlagged)); });
        label.append(box, document.createTextNode(" Only flagged frames"));
        controls.append(label);
      }
      if (controls.childElementCount) body.append(controls);
      holder.append(frameTable(group, onlyFlagged));
      body.append(holder);
    }
    details.append(body);
    return details;
  }

  function renderGroups(container) {
    const groups = report.groups || [];
    const section = make("section", "ci-section");
    section.append(make("h3", null, "Raw calibration frames"));
    if (!groups.length) {
      section.append(make("p", "scout-note", "No raw darks, flats, dark flats or biases were found for this run or in the selection."));
    } else {
      section.append(make("p", "scout-note", "Each frame is compared with the others in its group (same exposure for darks, same filter for flats). Groups with flagged frames are open. A flagged frame is best removed from its folder (or retaken) before calibrating again into a new output folder."));
      groups.forEach((group) => section.append(groupBlock(group)));
    }
    container.append(section);
  }

  function render(next) {
    report = next;
    const container = el("calib-inspect-results");
    container.replaceChildren();
    if (!report) { const chipNode = el("calib-inspect-chip"); if (chipNode) chipNode.hidden = true; return; }
    renderSummary(container);
    renderMasters(container);
    renderGroups(container);
    const chipNode = el("calib-inspect-chip");
    if (chipNode) {
      const level = report.summary?.level || "ok";
      chipNode.hidden = false;
      chipNode.textContent = { ok: "All good", info: "Notes", warn: "Check", bad: "Problems" }[level];
      chipNode.dataset.tone = TONE[level];
    }
  }

  async function loadSaved(force = false) {
    const dir = outputDir();
    if (!dir || (!force && loadedFor === dir)) return;
    loadedFor = dir;
    try {
      const response = await fetch(`/api/calibration-inspect?output_dir=${encodeURIComponent(dir)}`);
      const payload = await response.json();
      if (outputDir() !== dir) return;
      render(payload.report || null);
      setStatus(payload.report ? `Showing the last inspection (${new Date(payload.report.created).toLocaleString()}). Inspect again after a new calibration run.` : "");
    } catch (error) {
      console.error(error);
    }
  }

  async function start() {
    const dir = outputDir();
    if (!dir) { setStatus("Choose the output folder first."); return; }
    const body = { output_dir: dir };
    try {
      if (typeof calibrationFramePaths === "function") {
        const selection = calibrationFramePaths();
        for (const key of ["darks", "flats", "dark_flats", "biases"]) body[key] = selection[key] || [];
      }
      if (typeof mismatchOptions === "function") {
        const options = mismatchOptions();
        for (const key of ["flat_filter_map", "flat_map_from", "flat_map_until"]) body[key] = options[key];
      }
    } catch (_) { /* the run's own manifest is used when there is one */ }
    el("calib-inspect-run").disabled = true;
    try {
      await request("/api/calibration-inspect", { method: "POST", body: JSON.stringify(body) });
      state.jobMode = "inspection";
      el("job-title").textContent = "Inspecting calibration frames";
      setChip("job-chip", "RUNNING");
      setStatus("Inspecting… progress is in the pipeline log. Reading every raw calibration frame takes a little while the first time; later runs reuse the measurements.");
      startPolling();
    } catch (error) {
      setStatus(error.message);
      el("calib-inspect-run").disabled = false;
    }
  }

  window.addEventListener("neon-calibration-inspection", (event) => {
    el("calib-inspect-run").disabled = false;
    const result = event.detail || {};
    if (result.error) { setStatus(`Inspection stopped: ${result.error}`); return; }
    loadedFor = outputDir();
    el("calib-inspect").open = true;
    render(result);
    const summary = result.summary || {};
    setStatus(`Inspected in ${result.elapsed ?? "?"} s: ${summary.flagged_frames || 0} of ${summary.frames || 0} raw frames flagged, `
      + `${(summary.issues || []).length} finding${(summary.issues || []).length === 1 ? "" : "s"} to check. Report: ${result.report || "calibration_qc/report.json"}`);
  });

  el("calib-inspect-run").addEventListener("click", start);
  el("calib-inspect").addEventListener("toggle", () => { if (el("calib-inspect").open) loadSaved(); });
  el("output-path")?.addEventListener("change", () => { loadedFor = null; loadSaved(true); });
  // The app fills the output folder from its saved settings after load; a saved report then
  // shows its status in the panel's summary line.
  setTimeout(() => loadSaved(), 1200);
})();
