/* Precise star selection: locate by RA/Dec and pick inside a full-resolution zoom.
   Uses /api/sky-position (RA/Dec -> pixel, optional snap to a star) and
   /api/zoom-crop (locally stretched cut-out plus a local sky mapping).
   Pixel coordinates follow the selection convention: FITS 0-based x, y with y up. */
(() => {
  const app = window.neonApp;
  const $ = (id) => document.getElementById(id);
  const view = { crop: null, marker: null, size: 96, contrast: "auto", busy: false, hover: null, image: null, request: 0 };
  const canvas = $("zoom-canvas"), ctx = canvas.getContext("2d");

  const previewPath = () => {
    const preview = $("stack-preview");
    if (!preview || preview.dataset.wcsReady !== "true" || !preview.dataset.previewPath) {
      throw new Error("Prepare the solved reference field first; RA/Dec selection needs its plate solution.");
    }
    return preview.dataset.previewPath;
  };
  const say = (text) => { $("zoom-position").textContent = text; };
  const pad = (value, width, digits = 0) => value.toFixed(digits).padStart(width + (digits ? digits + 1 : 0), "0");
  function sexagesimal(ra, dec) {
    let hours = ((ra % 360) + 360) % 360 / 15, h = Math.floor(hours), m = Math.floor((hours - h) * 60), s = ((hours - h) * 60 - m) * 60;
    if (s >= 59.995) { s = 0; m += 1; } if (m >= 60) { m = 0; h = (h + 1) % 24; }
    const sign = dec < 0 ? "-" : "+", a = Math.abs(dec);
    let d = Math.floor(a), dm = Math.floor((a - d) * 60), ds = ((a - d) * 60 - dm) * 60;
    if (ds >= 59.95) { ds = 0; dm += 1; } if (dm >= 60) { dm = 0; d += 1; }
    return `${pad(h, 2)}:${pad(m, 2)}:${pad(s, 2, 2)} ${sign}${pad(d, 2)}:${pad(dm, 2)}:${pad(ds, 2, 1)}`;
  }
  function skyAt(x, y) {
    const c = view.crop; if (!c) return null;
    const dx = x - c.centre.x, dy = y - c.centre.y, J = c.sky_per_pixel_arcsec;
    const east = J[0][0] * dx + J[0][1] * dy, north = J[1][0] * dx + J[1][1] * dy;
    const dec = c.centre.dec + north / 3600;
    return { ra: c.centre.ra + east / 3600 / Math.cos(c.centre.dec * Math.PI / 180), dec };
  }
  const scale = () => canvas.width / view.crop.size;
  const toCanvas = (x, y) => [(x - view.crop.x0 + 0.5) * scale(), (view.crop.size - (y - view.crop.y0) - 0.5) * scale()];
  const toPixel = (cx, cy) => [view.crop.x0 + cx / scale() - 0.5, view.crop.y0 + view.crop.size - cy / scale() - 0.5];

  function selections() {
    const parse = (id, role) => $(id).value.split("\n").map(s => s.trim()).filter(Boolean).map(line => {
      const [label, x, y] = line.split(",").map(s => s.trim()); return { label, x: Number(x), y: Number(y), role };
    }).filter(s => Number.isFinite(s.x) && Number.isFinite(s.y));
    return [...parse("targets", "target"), ...parse("comparisons", "comparison")];
  }
  const radii = () => ["aperture", "annulus-inner", "annulus-outer"].map(id => Number($(id)?.value)).map(v => Number.isFinite(v) && v > 0 ? v : null);

  function draw() {
    const c = view.crop; if (!c || !view.image) return;
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(view.image, 0, 0, canvas.width, canvas.height);
    const s = scale();
    const [aperture, inner, outer] = radii();
    const circle = (x, y, r, color, width = 1.5, dash = []) => { ctx.setLineDash(dash); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath(); ctx.arc(x, y, r * s, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]); };
    for (const item of selections()) {
      if (item.x < c.x0 - 20 || item.x > c.x0 + c.size + 20 || item.y < c.y0 - 20 || item.y > c.y0 + c.size + 20) continue;
      const [x, y] = toCanvas(item.x, item.y), color = item.role === "target" ? "#ff4fd8" : "#64f5d2";
      circle(x, y, aperture || 5, color, 2);
      ctx.fillStyle = color; ctx.font = "13px system-ui"; ctx.fillText(item.label, x + (aperture || 5) * s + 4, y - 4);
    }
    if (view.marker) {
      const [x, y] = toCanvas(view.marker.x, view.marker.y);
      if (aperture) circle(x, y, aperture, "#ffc857", 2);
      if (inner) circle(x, y, inner, "#ffc857", 1, [5, 4]);
      if (outer) circle(x, y, outer, "#ffc857", 1, [5, 4]);
      ctx.strokeStyle = "#ffc857"; ctx.lineWidth = 1.5;
      const gap = Math.max(6, (aperture || 3) * s * 0.4), arm = gap + 12;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.beginPath(); ctx.moveTo(x + dx * gap, y + dy * gap); ctx.lineTo(x + dx * arm, y + dy * arm); ctx.stroke(); }
    }
    // Compass from the local sky mapping: pixel directions of north and east.
    const J = c.sky_per_pixel_arcsec, det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
    if (Math.abs(det) > 0) {
      const inverse = [[J[1][1] / det, -J[0][1] / det], [-J[1][0] / det, J[0][0] / det]];
      const base = [canvas.width - 46, canvas.height - 46];
      for (const [label, sky] of [["N", [0, 1]], ["E", [1, 0]]]) {
        const px = inverse[0][0] * sky[0] + inverse[0][1] * sky[1], py = inverse[1][0] * sky[0] + inverse[1][1] * sky[1];
        const length = Math.hypot(px, py) || 1, ux = px / length, uy = -py / length;   // canvas y runs down
        ctx.strokeStyle = "#d9e6e8"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(base[0], base[1]); ctx.lineTo(base[0] + ux * 30, base[1] + uy * 30); ctx.stroke();
        ctx.fillStyle = "#d9e6e8"; ctx.font = "bold 13px system-ui"; ctx.fillText(label, base[0] + ux * 38 - 4, base[1] + uy * 38 + 5);
      }
    }
    const arcsec = Math.sqrt(Math.abs(det));
    ctx.fillStyle = "rgba(7,16,25,0.75)"; ctx.fillRect(8, canvas.height - 28, 210, 20);
    ctx.fillStyle = "#d9e6e8"; ctx.font = "12px system-ui";
    ctx.fillText(`${c.size} px field · ${(c.size * arcsec / 60).toFixed(1)}′ · ${arcsec.toFixed(2)}″/px`, 14, canvas.height - 14);
  }

  async function show(x, y, { keepMarker = false, size } = {}) {
    let path;
    try { path = previewPath(); } catch (error) { say(error.message); return; }
    if (size) view.size = size;
    const current = ++view.request;
    $("zoom-viewer").hidden = false;
    try {
      const crop = await app.request(`/api/zoom-crop?path=${encodeURIComponent(path)}&x=${x}&y=${y}&size=${view.size}&contrast=${view.contrast}`);
      if (current !== view.request) return;
      view.crop = crop;
      const image = new Image();
      image.onload = () => { if (current === view.request) { view.image = image; draw(); } };
      image.src = crop.image;
      if (!keepMarker || !view.marker) view.marker = { x, y };
      $("zoom-add-target").disabled = $("zoom-add-comparison").disabled = false;
      describe();
    } catch (error) { say(error.message); }
  }

  function describe(extra = "") {
    if (!view.marker) return;
    const sky = skyAt(view.marker.x, view.marker.y) || view.marker.sky;
    say(`Marker x ${view.marker.x.toFixed(2)}, y ${view.marker.y.toFixed(2)}` + (sky ? ` · ${sexagesimal(sky.ra, sky.dec)} (${sky.ra.toFixed(5)}°, ${sky.dec >= 0 ? "+" : ""}${sky.dec.toFixed(5)}°)` : "") + (extra ? ` · ${extra}` : ""));
  }

  async function locate() {
    let path;
    try { path = previewPath(); } catch (error) { setSelectionStatus(error.message); say(error.message); return; }
    const ra = $("locate-ra").value.trim(), dec = $("locate-dec").value.trim();
    if (!ra || !dec) { say("Enter RA and Dec (sexagesimal like 20:51:24.2 +44:20:12, or decimal degrees)."); return; }
    $("locate-button").disabled = true;
    try {
      const result = await app.request("/api/sky-position", { method: "POST", body: JSON.stringify({ path, ra, dec, snap: $("locate-snap").checked }) });
      view.marker = { x: result.x, y: result.y };
      await show(result.x, result.y, { keepMarker: true });
      const snap = result.snap;
      const note = snap ? (snap.snapped ? `snapped ${snap.offset_px.toFixed(2)} px to a ${snap.peak_sigma.toFixed(0)}σ star` : snap.reason) : "exact coordinate";
      describe(note);
      setSelectionStatus(`Located ${result.ra_hms} ${result.dec_dms} at x=${result.x.toFixed(2)} y=${result.y.toFixed(2)} (${note}). Check the zoom, then add it.`);
      showSelectedStar(path, result.x, result.y);
    } catch (error) { say(error.message); setSelectionStatus(error.message); }
    finally { $("locate-button").disabled = false; }
  }

  async function snapTo(x, y) {
    const sky = skyAt(x, y);
    if (!sky) return { x, y };
    const result = await app.request("/api/sky-position", { method: "POST", body: JSON.stringify({ path: previewPath(), ra: String(sky.ra), dec: String(sky.dec), snap: true, snap_radius: 3 }) });
    return { x: result.x, y: result.y, note: result.snap?.snapped ? `snapped ${result.snap.offset_px.toFixed(2)} px` : (result.snap?.reason || "") };
  }

  function add(role) {
    if (!view.marker) return;
    let path; try { path = previewPath(); } catch (error) { say(error.message); return; }
    const typed = $("locate-label").value.trim();
    const sky = skyAt(view.marker.x, view.marker.y);
    // IAU-style short name from the position, e.g. J205124+442012.
    const fallback = sky ? "J" + sexagesimal(sky.ra, sky.dec).split(" ").map(part => part.split(".")[0].replace(/:/g, "")).join("") : `${role.toUpperCase()}-${Date.now()}`;
    const label = (typed || (role === "target" ? fallback : `COMP-${fallback}`)).replace(/,/g, " ");
    appendSelection(role === "target" ? "targets" : "comparisons", label, view.marker.x, view.marker.y);
    setSelectionStatus(`Added ${role} ${label} at x=${view.marker.x.toFixed(2)} y=${view.marker.y.toFixed(2)}` + (sky ? ` · ${sexagesimal(sky.ra, sky.dec)}` : ""));
    if (typed) $("locate-label").value = "";
    showSelectedStar(path, view.marker.x, view.marker.y);
    draw();
  }

  canvas.addEventListener("mousemove", (event) => {
    if (!view.crop) return;
    const bounds = canvas.getBoundingClientRect();
    const [x, y] = toPixel((event.clientX - bounds.left) * canvas.width / bounds.width, (event.clientY - bounds.top) * canvas.height / bounds.height);
    const sky = skyAt(x, y);
    $("zoom-readout").textContent = `x ${x.toFixed(1)} y ${y.toFixed(1)}` + (sky ? ` · ${sexagesimal(sky.ra, sky.dec)}` : "");
  });
  canvas.addEventListener("mouseleave", () => { $("zoom-readout").textContent = ""; });
  canvas.addEventListener("click", async (event) => {
    if (!view.crop || view.busy) return;
    const bounds = canvas.getBoundingClientRect();
    let [x, y] = toPixel((event.clientX - bounds.left) * canvas.width / bounds.width, (event.clientY - bounds.top) * canvas.height / bounds.height);
    let note = "";
    if ($("zoom-snap").checked) {
      view.busy = true;
      try { ({ x, y, note } = await snapTo(x, y)); } catch (error) { note = error.message; } finally { view.busy = false; }
    }
    view.marker = { x, y };
    draw(); describe(note);
  });
  document.querySelectorAll(".zoom-sizes button").forEach(button => button.addEventListener("click", () => {
    document.querySelectorAll(".zoom-sizes button").forEach(b => b.classList.toggle("active", b === button));
    if (view.marker) show(view.marker.x, view.marker.y, { keepMarker: true, size: Number(button.dataset.size) });
    else view.size = Number(button.dataset.size);
  }));
  $("zoom-contrast").addEventListener("change", (event) => { view.contrast = event.target.value; if (view.marker) show(view.marker.x, view.marker.y, { keepMarker: true }); });
  $("locate-button").addEventListener("click", locate);
  for (const id of ["locate-ra", "locate-dec"]) $(id).addEventListener("keydown", (event) => { if (event.key === "Enter") locate(); });
  $("zoom-add-target").addEventListener("click", () => add("target"));
  $("zoom-add-comparison").addEventListener("click", () => add("comparison"));
  for (const id of ["targets", "comparisons", "aperture", "annulus-inner", "annulus-outer"]) $(id)?.addEventListener("input", draw);

  window.NeonZoom = { show, draw };
})();
