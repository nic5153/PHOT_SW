/* Display-only FITS stretches. Preserve the existing image element and sky/pixel selection. */
(() => {
  const views = new Map();
  // Transfer functions y = f(x), x = (value - black) / (white - black) in 0..1.
  // Same formulas as neon_photometry/stretch.py (full-resolution export).
  const FUNCTIONS = {
    linear: {label: 'Linear'},
    power: {label: 'Power (gamma)', param: [0.1, 10, 0.01], name: 'Gamma', show: p => p.toFixed(2)},
    sqrt: {label: 'Square root'},
    log: {label: 'Logarithmic', param: [0, 7, 0.01], name: 'Strength', show: p => `a = ${Math.pow(10, p).toPrecision(3)}`},
    asinh: {label: 'Asinh (arcsinh)', param: [0, 6, 0.01], name: 'Strength', show: p => `a = ${Math.pow(10, p).toPrecision(3)}`},
    // The midtones balance spans decades (HDR data needs m near 1e-5), so its slider is log10(m).
    mtf: {label: 'MTF (screen stretch)', param: [-6, -0.000001, 0.01], name: 'Midtones', show: p => `m = ${p.toPrecision(3)}`,
          toParam: s => Math.pow(10, s), fromParam: m => Math.log10(m)},
    histeq: {label: 'Histogram equalization'},
  };
  const CDF_BINS = 1024;
  function transfer(x, fn, p, cdf) {
    x = Math.max(0, Math.min(1, x));
    switch (fn) {
      case 'power': return Math.pow(x, 1 / p);
      case 'sqrt': return Math.sqrt(x);
      case 'log': { const a = Math.pow(10, p); return Math.log1p(a * x) / Math.log1p(a); }
      case 'asinh': { const a = Math.pow(10, p); return Math.asinh(a * x) / Math.asinh(a); }
      case 'mtf': return (p - 1) * x / ((2 * p - 1) * x - p);
      case 'histeq': { const t = x * CDF_BINS, i = Math.min(CDF_BINS - 1, Math.floor(t)); return cdf[i] + (cdf[i + 1] - cdf[i]) * (t - i); }
      default: return x;
    }
  }
  // Cumulative histogram of the displayed pixels at bin edges 0..1 (histogram equalization).
  function cumulative(values, black, white) {
    const counts = new Float64Array(CDF_BINS);
    let total = 0;
    for (let i = 0; i < values.length; i++) {
      const value = values[i];
      if (!Number.isFinite(value)) continue;
      const x = Math.max(0, Math.min(1, (value - black) / (white - black)));
      counts[Math.min(CDF_BINS - 1, Math.floor(x * CDF_BINS))]++; total++;
    }
    const cdf = new Float64Array(CDF_BINS + 1);
    for (let i = 0, sum = 0; i < CDF_BINS; i++) { sum += counts[i]; cdf[i + 1] = total ? sum / total : (i + 1) / CDF_BINS; }
    return cdf;
  }
  function storedFunction(id) {
    try { const value = localStorage.getItem(`neon-stretch-fn-${id}`); if (FUNCTIONS[value]) return value; } catch (error) { /* storage unavailable */ }
    return id === 'imaging-preview' ? 'mtf' : 'power';
  }
  function create(id) {
    const image = document.getElementById(id);
    const panel = document.createElement('div');
    panel.className = 'stretch-controls';
    panel.innerHTML = `<div class="histogram-caption"><span>Sample count (log scale)</span><span class="histogram-key">Stretch curve</span></div>
      <canvas aria-label="Histogram: sample count on log scale versus image intensity, with the black and white points and the stretch curve" role="img"></canvas>
      <div class="histogram-scale"><span data-histogram="minimum"></span><span data-histogram="units">Intensity</span><span data-histogram="maximum"></span></div><div class="stretch-fields">
        <label>Stretch <select data-level="function">${Object.entries(FUNCTIONS).map(([value, item]) => `<option value="${value}">${item.label}</option>`).join('')}</select></label>
        <label>Black <input type="number" step="any" data-level="black"></label>
        <label>White <input type="number" step="any" data-level="white"></label>
        <label data-param-field><span data-param-name>Gamma</span> <input type="range" min="0.1" max="10" step="0.01" value="1" data-level="param"><output data-param-value>1.00</output></label>
      </div><div class="stretch-actions"><button type="button" data-mode="auto" title="Black at the sky minus 2.8 sigma, sky at 25% brightness, for the chosen stretch">Auto stretch</button><button type="button" data-mode="linear">Linear reset</button></div>
      <p aria-live="polite">Display only · waiting for FITS image</p>`;
    (image.closest('.scout-image') || image.closest('.imaging-preview-panel')).append(panel);
    const view = {image, panel, id, path: '', version: '', checked: 0, busy: false, mode: 'auto', data: null};
    view.black = panel.querySelector('[data-level="black"]');
    view.white = panel.querySelector('[data-level="white"]');
    view.fn = panel.querySelector('[data-level="function"]');
    view.param = panel.querySelector('[data-level="param"]');
    view.fn.value = storedFunction(id);
    view.message = panel.querySelector('p');
    view.fn.addEventListener('change', () => {
      try { localStorage.setItem(`neon-stretch-fn-${id}`, view.fn.value); } catch (error) { /* storage unavailable */ }
      if (!view.data) return;
      view.mode = 'auto'; levels(view); render(view);
    });
    if (id === 'imaging-preview') {
      const color = document.createElement('div'); color.className = 'stretch-fields color-fields';
      color.innerHTML = ['Red','Green','Blue'].map((name,i)=>`<label>${name}<input data-gain="${i}" type="range" min="0.1" max="3" step="0.01" value="1"></label>`).join('') +
        '<label>Saturation<input data-color="saturation" type="range" min="0" max="2" step="0.01" value="1"></label><label>Luminance mix<input data-color="luminance" type="range" min="0" max="1" step="0.01" value="0.5"></label>' +
        '<label class="ha-field" hidden title="Continuum-subtracted Hα line (stars masked) added to red and luminance, with its Balmer Hβ share to blue. 0 = plain RGB; 1 adds the line once more to red, which already contains it.">Hα strength <span data-ha-value>1.00</span><input data-color="ha" type="range" min="0" max="5" step="0.05" value="1"></label>' +
        '<label class="check-field" title="Light pollution lifts each channel\'s sky by a different amount, and one shared black point turns that into a colour cast the gains cannot remove. This lines up the red, green and blue sky levels before the stretch. Gradients across the frame need Image processing (background extraction)."><input data-color="neutral" type="checkbox" checked> Neutral sky</label>' +
        '<div class="stretch-actions"><button type="button" data-color-auto>Auto color</button><button type="button" data-color-reset>Reset color</button></div>';
      panel.insertBefore(color, view.message);
      color.querySelector('[data-color="neutral"]').addEventListener('change', () => {
        view.base = null;
        if (view.mode !== 'manual') levels(view);
        autoColor(view);
        render(view);
      });
      // Starless processing writes a star layer: stars can be stretched on their own and screen-blended back.
      const starFields = document.createElement('div'); starFields.className = 'stretch-fields star-fields'; starFields.hidden = true;
      starFields.innerHTML = '<label title="Together: the processed image as is. Separate: the starless image with the main stretch, stars with their own gentle stretch, screen-blended on top, so the nebula can be stretched hard without bloating stars.">Stars <select data-star="mode"><option value="together">Together</option><option value="separate">Separate stretch (screen blend)</option><option value="starless">Starless only</option><option value="stars">Stars only</option></select></label>' +
        '<label>Star stretch <span data-star-value="stretch">2.00</span><input data-star="stretch" type="range" min="0" max="4" step="0.05" value="2"></label>' +
        '<label>Star brightness <span data-star-value="brightness">1.00</span><input data-star="brightness" type="range" min="0" max="2" step="0.05" value="1"></label>';
      panel.insertBefore(starFields, view.message);
      starFields.querySelector('[data-star="mode"]').addEventListener('change', () => {
        view.base = null;
        if (view.mode !== 'manual') levels(view);
        render(view);
      });
      color.querySelector('[data-color-auto]').addEventListener('click', () => { autoColor(view); render(view); });
      color.querySelector('[data-color-reset]').addEventListener('click', () => {
        color.querySelectorAll('[data-gain]').forEach(el => { el.value = 1; });
        color.querySelector('[data-color="saturation"]').value = 1;
        color.querySelector('[data-color="ha"]').value = view.data?.ha_strength ?? 1;
        render(view);
      });
      // Optional signature watermark: shown on the preview and drawn into the exported file (never into FITS).
      const watermark = document.createElement('div'); watermark.className = 'watermark-panel';
      watermark.innerHTML = '<div class="watermark-head"><label class="watermark-toggle" title="Adds your signature to saved PNG, TIFF and SVG files. The FITS data are never changed."><input type="checkbox" data-wm="on"> Watermark</label>' +
        '<label class="watermark-credit" title="Written into every saved file\'s details as author and copyright (© and the year you save), watermark or not. Also shown as a small line under the watermark.">Copyright © <input type="text" data-wm="credit" maxlength="40" spellcheck="false" placeholder="your name"></label></div>' +
        '<div class="stretch-fields watermark-fields" hidden>' +
        '<label class="watermark-text">Name <input type="text" data-wm="name" maxlength="40" spellcheck="false"></label>' +
        '<label class="watermark-text">Second line <input type="text" data-wm="subtitle" maxlength="40" spellcheck="false" placeholder="optional"></label>' +
        '<label>Emblem <select data-wm="emblem"><option value="coyote">Coyote howling at a star</option><option value="star">Star</option><option value="none">None</option></select></label>' +
        '<label>Typeface <select data-wm="font">' + WATERMARK_FONTS.map(([value, label]) => `<option value="${value}">${label}</option>`).join('') + '</select></label>' +
        '<label>Corner <select data-wm="corner"><option value="bottom-right">Bottom right</option><option value="bottom-left">Bottom left</option><option value="top-right">Top right</option><option value="top-left">Top left</option></select></label>' +
        '<label title="Letter height of the name, as a percentage of the image\'s short side">Size <span data-wm-value="size"></span><input type="range" data-wm="size" min="0.5" max="8" step="0.1"></label>' +
        '<label>Opacity <span data-wm-value="opacity"></span><input type="range" data-wm="opacity" min="0.1" max="1" step="0.05"></label>' +
        '<label class="check-field" title="Show the copyright line under the watermark"><input type="checkbox" data-wm="show_credit"> Copyright line</label>' +
        '</div>';
      panel.append(watermark);
      restoreWatermark(view);
      watermark.querySelectorAll('[data-wm]').forEach(field => field.addEventListener(
        field.tagName === 'SELECT' || field.type === 'checkbox' ? 'change' : 'input', () => {
          saveWatermark(view); loadWatermark(view);
        }));
      const exportRow = document.createElement('div'); exportRow.className = 'stretch-actions export-actions';
      exportRow.innerHTML = '<button type="button" class="button" data-format="png">Save full-resolution PNG</button>' +
        '<button type="button" class="button" data-format="tiff16" title="16 bits per channel, for finishing in other editors">Save 16-bit TIFF</button>' +
        '<button type="button" class="button" data-format="svg" title="The full-resolution photo stored losslessly, with the watermark as vector artwork that stays sharp at any zoom. Opens in any web browser, Inkscape or Illustrator.">Save SVG (sharp watermark)</button>';
      panel.append(exportRow);
      exportRow.querySelectorAll('button').forEach(save => save.addEventListener('click', async () => {
        exportRow.querySelectorAll('button').forEach(button => { button.disabled = true; });
        try {
          const response=await fetch('/api/render-image',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:view.path,black:view.black.valueAsNumber,white:view.white.valueAsNumber,...stretchSettings(view),...colors(view),...starSettings(view),neutral:Boolean(neutralOffsets(view)),lum_black:view.lumBlack,lum_white:view.lumWhite,watermark:watermarkSettings(view),copyright:watermarkField(view,'credit').value,format:save.dataset.format})});
          const result=await response.json(); if(!response.ok) throw new Error(result.error);
          const signed = (result.watermark ? ` · watermark in ${result.watermark.font}` : '') + (result.copyright ? ` · ${result.copyright} in the file details` : '');
          view.message.textContent=`Saved ${result.width} x ${result.height}: ${result.file || result.png}${signed}`;
        } catch(error) { view.message.textContent=error.message; } finally { exportRow.querySelectorAll('button').forEach(button => { button.disabled = false; }); }
      }));
    }
    panel.querySelectorAll('input,button,select').forEach(el => { el.disabled = true; });
    panel.querySelectorAll('input:not([type="checkbox"]):not([data-wm])').forEach(input => input.addEventListener('input', () => {
      view.mode = 'manual'; render(view);
    }));
    panel.querySelectorAll('button[data-mode]').forEach(button => button.addEventListener('click', () => {
      view.mode = button.dataset.mode; levels(view); render(view);
    }));
    // The histogram is drawn at its displayed size, so redraw it whenever that changes.
    if ('ResizeObserver' in window) {
      let frame = 0;
      new ResizeObserver(() => {
        if (frame) return;
        frame = requestAnimationFrame(() => { frame = 0; if (view.data) drawHistogram(view); });
      }).observe(panel.querySelector('canvas'));
    }
    return view;
  }
  // ---- signature watermark (neon_photometry/watermark.py draws the same artwork into exports) ----
  const WATERMARK_FONTS = [['perpetua', 'Perpetua Titling Light'], ['castellar', 'Castellar'],
    ['copperplate', 'Copperplate Gothic Light'], ['garamond', 'Garamond'], ['classic', 'Classic serif (STIX)']];
  const WATERMARK_DEFAULTS = {on: false, name: 'COYOTE SKY', subtitle: 'ASTROPHOTOGRAPHY', credit: 'Nicholas M.',
    show_credit: true, emblem: 'coyote', font: 'perpetua', corner: 'bottom-right', size: 2.2, opacity: 0.85};
  const WATERMARK_KEY = 'neon-watermark';
  function watermarkField(v, name) { return v.panel.querySelector(`[data-wm="${name}"]`); }
  function restoreWatermark(v) {
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem(WATERMARK_KEY) || '{}') || {}; } catch (error) { /* storage unavailable */ }
    const settings = {...WATERMARK_DEFAULTS, ...saved};
    Object.entries(settings).forEach(([name, value]) => {
      const field = watermarkField(v, name);
      if (!field) return;
      if (field.type === 'checkbox') field.checked = Boolean(value); else field.value = value;
      if (field.tagName === 'SELECT' && !field.value) field.value = WATERMARK_DEFAULTS[name];
    });
    showWatermarkFields(v);
    if (settings.on) loadWatermark(v);
  }
  function saveWatermark(v) {
    const settings = {on: watermarkField(v, 'on').checked};
    Object.keys(WATERMARK_DEFAULTS).filter(name => name !== 'on').forEach(name => {
      const field = watermarkField(v, name);
      settings[name] = field.type === 'range' ? field.valueAsNumber : field.type === 'checkbox' ? field.checked : field.value;
    });
    try { localStorage.setItem(WATERMARK_KEY, JSON.stringify(settings)); } catch (error) { /* storage unavailable */ }
    showWatermarkFields(v);
  }
  function showWatermarkFields(v) {
    const fields = v.panel.querySelector('.watermark-fields');
    if (fields) fields.hidden = !watermarkField(v, 'on').checked;
    v.panel.querySelectorAll('[data-wm-value]').forEach(label => {
      const value = watermarkField(v, label.dataset.wmValue).valueAsNumber;
      label.textContent = label.dataset.wmValue === 'size' ? `${value.toFixed(1)}%` : value.toFixed(2);
    });
  }
  // Settings sent with an export, or null when the watermark is off (or this view has no controls).
  function watermarkSettings(v) {
    if (!watermarkField(v, 'on')?.checked) return null;
    const text = name => watermarkField(v, name).value;
    return {name: text('name'), subtitle: text('subtitle'), credit: text('credit'), show_credit: watermarkField(v, 'show_credit').checked,
      emblem: text('emblem'), font: text('font'), corner: text('corner'),
      size: watermarkField(v, 'size').valueAsNumber, opacity: watermarkField(v, 'opacity').valueAsNumber};
  }
  const artworkKey = s => [s.name, s.subtitle, s.credit, s.show_credit, s.emblem, s.font].join('\u0000');
  // Fetch the artwork (RGBA, with its halo) when the text, emblem or typeface change; size,
  // corner and opacity only change where and how it is drawn.
  function loadWatermark(v) {
    const settings = watermarkSettings(v);
    clearTimeout(v.markTimer);
    if (!settings || v.mark?.key === artworkKey(settings)) { if (v.data) render(v); return; }
    const key = artworkKey(settings);
    v.markTimer = setTimeout(async () => {
      try {
        const response = await fetch('/api/watermark', {method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({watermark: settings})});
        const art = await response.json();
        if (!response.ok) throw new Error(art.error || 'Watermark unavailable');
        const image = new Image(); image.src = art.image; await image.decode();
        const now = watermarkSettings(v);
        if (!now || artworkKey(now) !== key) return;   // changed again while loading
        v.mark = {...art, key, image};
        if (v.data) render(v);
      } catch (error) { v.message.textContent = `Watermark: ${error.message}`; }
    }, 250);
  }
  // Same placement as the export (watermark.placement), scaled from the full frame to this preview.
  function drawWatermark(v, ctx, width, height) {
    const settings = watermarkSettings(v), mark = v.mark;
    if (!settings || !mark || mark.key !== artworkKey(settings)) return;
    const frameWidth = v.data.frameWidth || width, frameHeight = v.data.frameHeight || height;
    let cap = Math.max(4, settings.size / 100 * Math.min(frameWidth, frameHeight));
    cap = Math.min(cap, 0.98 * frameWidth / (mark.width + 2 * mark.inset), 0.98 * frameHeight / (mark.height + 2 * mark.inset));
    cap *= width / frameWidth;
    const w = mark.width * cap, h = mark.height * cap, inset = mark.inset * cap;
    const x = settings.corner.endsWith('left') ? inset : width - inset - w;
    const y = settings.corner.startsWith('top') ? inset : height - inset - h;
    ctx.save(); ctx.globalAlpha = settings.opacity; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(mark.image, x, y, w, h); ctx.restore();
  }
  function starSettings(v) {
    const field = name => v.panel.querySelector(`[data-star="${name}"]`);
    if (!v.stars || !field('mode')) return {star_mode: 'together'};
    return {star_mode: field('mode').value, star_stretch: field('stretch').valueAsNumber, star_brightness: field('brightness').valueAsNumber};
  }
  // Per-channel sky offsets (relative to green) when Neutral sky is on for a colour image, else null.
  function neutralOffsets(v) {
    const box = v.panel.querySelector('[data-color="neutral"]');
    return v.data?.sky_offsets && (v.data.channels || 1) === 3 && box?.checked ? v.data.sky_offsets : null;
  }
  // Values the main stretch works on: the processed image or the starless image
  // (processed - stars), with each channel's sky lined up when Neutral sky is on.
  function baseValues(v) {
    const starless = v.stars && starSettings(v).star_mode !== 'together';
    const offsets = neutralOffsets(v);
    if (!starless && !offsets) return v.values;
    if (!v.base) v.base = Float32Array.from(v.values, (value, i) =>
      value - (starless ? v.stars[i] : 0) - (offsets ? offsets[i % 3] : 0));
    return v.base;
  }
  function colors(v) {
    return {gains:[...v.panel.querySelectorAll('[data-gain]')].map(el=>el.valueAsNumber),
      saturation:v.panel.querySelector('[data-color="saturation"]')?.valueAsNumber ?? 1,
      luminance:v.luminance ? (v.panel.querySelector('[data-color="luminance"]')?.valueAsNumber ?? 0) : 0,
      ha:v.ha ? (v.panel.querySelector('[data-color="ha"]')?.valueAsNumber ?? 0) : 0};
  }
  // Auto color balance: equalize each channel's span from sky (median) to
  // bright signal (99.5th percentile) relative to green, within the stretch
  // levels, so the sky is neutral and bright stars/nebula are white-balanced.
  function autoColor(v) {
    const d = v.data;
    if (!d || (d.channels || 1) !== 3) return;
    const black = v.black.valueAsNumber, white = v.white.valueAsNumber;
    const n = d.width * d.height, stride = Math.max(1, Math.floor(n / 200000)), base = baseValues(v);
    const spans = [0, 1, 2].map(c => {
      const samples = [];
      for (let i = 0; i < n; i += stride) {
        const value = base[i * 3 + c];
        if (Number.isFinite(value)) samples.push(Math.max(0, Math.min(1, (value - black) / (white - black))));
      }
      samples.sort((a, b) => a - b);
      const at = q => samples[Math.min(samples.length - 1, Math.floor(q * samples.length))] ?? 0;
      return Math.max(at(0.995) - at(0.5), 1e-6);
    });
    v.panel.querySelectorAll('[data-gain]').forEach((el, c) => {
      el.value = Math.max(0.1, Math.min(3, spans[1] / spans[c])).toFixed(2);
    });
    const saturation = v.panel.querySelector('[data-color="saturation"]');
    if (saturation) saturation.value = 1;
    v.message.textContent = 'Auto color: channels balanced to green · display only';
  }
  // The function's parameter from the slider (some sliders are on a log scale).
  function paramOf(v) {
    const spec = FUNCTIONS[v.fn.value];
    if (!spec.param) return null;
    return spec.toParam ? spec.toParam(v.param.valueAsNumber) : v.param.valueAsNumber;
  }
  function stretchSettings(v) {
    return {function: v.fn.value, param: paramOf(v)};
  }
  // Show the parameter slider the chosen function uses, with its range; value is the parameter itself.
  function configureParam(v, value) {
    const spec = FUNCTIONS[v.fn.value], field = v.panel.querySelector('[data-param-field]');
    field.hidden = !spec.param;
    if (!spec.param) return;
    const [min, max, step] = spec.param;
    v.param.min = min; v.param.max = max; v.param.step = step;
    if (Number.isFinite(value) && value > (spec.fromParam ? 0 : -Infinity)) {
      const position = spec.fromParam ? spec.fromParam(value) : value;
      v.param.value = Math.max(min, Math.min(max, position));
    }
    v.panel.querySelector('[data-param-name]').textContent = spec.name;
  }
  function levels(v) {
    if (v.mode === 'manual') return;
    const d = v.data;
    if (v.mode === 'linear') v.fn.value = 'linear';
    const starless = v.stars && starSettings(v).star_mode !== 'together' && d.auto_starless;
    const fn = v.fn.value, auto = (starless ? d.auto_starless : neutralOffsets(v) && d.auto_neutral ? d.auto_neutral : d.auto)?.[fn];
    v.black.value = v.mode === 'auto' ? (auto?.black ?? d.black) : d.minimum;
    v.white.value = v.mode === 'auto' ? (auto?.white ?? d.white) : d.maximum;
    const b = Number(v.black.value).toPrecision(7), w = Number(v.white.value).toPrecision(7);
    if (Number(w) > Number(b)) { v.black.value = b; v.white.value = w; }
    configureParam(v, auto?.param ?? (fn === 'power' ? d.gamma : NaN));
    const lum = d.lum_auto?.[fn];
    v.lumBlack = lum?.black ?? d.lum_black; v.lumWhite = lum?.white ?? d.lum_white;
  }
  function render(v) {
    if (!v.data) return;
    const black = v.black.valueAsNumber, white = v.white.valueAsNumber;
    const fn = v.fn.value, spec = FUNCTIONS[fn], p = paramOf(v);
    if (![black, white].every(Number.isFinite) || white <= black || (spec.param && !Number.isFinite(p))) {
      v.message.textContent = 'White must be greater than black; enter finite values.'; return;
    }
    configureParam(v, NaN);
    if (spec.param) v.panel.querySelector('[data-param-value]').textContent = spec.show(p);
    const base = baseValues(v), star = starSettings(v);
    v.cdf = fn === 'histeq' ? cumulative(base, black, white) : null;
    const lumCdf = fn === 'histeq' && v.luminance ? cumulative(v.luminance, v.lumBlack, v.lumWhite) : null;
    const showStars = v.stars && (star.star_mode === 'separate' || star.star_mode === 'stars');
    v.panel.querySelectorAll('[data-star-value]').forEach(label => {
      const input = v.panel.querySelector(`[data-star="${label.dataset.starValue}"]`); label.textContent = input.valueAsNumber.toFixed(2);
    });
    const d = v.data, canvas = document.createElement('canvas');
    canvas.width = d.width; canvas.height = d.height;
    const ctx = canvas.getContext('2d'), pixels = ctx.createImageData(d.width, d.height);
    const color = colors(v), channels = d.channels || 1;
    // Hα blend: strength x line added to red and (x HALSCAL) to luminance,
    // matching the full-resolution export.
    const ha = channels === 3 && v.ha && color.ha > 0 ? v.ha : null, haLum = color.ha * (d.ha_lum_scale ?? 1);
    const haBlue = color.ha * (d.ha_blue_scale || 0);
    const haLabel = v.panel.querySelector('[data-ha-value]');
    if (haLabel) haLabel.textContent = (color.ha || 0).toFixed(2);
    for (let i = 0; i < d.width*d.height; i++) {
      // Edges covered by only some filters would show as pure green or
      // magenta; show black unless every channel has data.
      if (channels === 3 && (![0,1,2].every(c => Number.isFinite(v.values[i*3+c])) || (ha && !Number.isFinite(ha[i])))) {
        pixels.data.set([0,0,0,255], 4*i); continue;
      }
      let rgb = [0,1,2].map(c => {
        // Hα adds to red, and its Balmer companion Hβ (HABSCAL) to blue.
        const value=base[i*channels+(channels===3?c:0)] + (ha && c === 0 ? color.ha*ha[i] : ha && c === 2 ? haBlue*ha[i] : 0);
        return (Number.isFinite(value)?transfer((value-black)/(white-black),fn,p,v.cdf):0)*(channels===3?(color.gains[c]??1):1);
      });
      const gray=(rgb[0]+rgb[1]+rgb[2])/3;
      if(channels===3) {
        rgb=rgb.map(value=>gray+color.saturation*(value-gray));
        if(v.luminance && color.luminance) {
          const lumValue=v.luminance[i]+(ha ? haLum*ha[i] : 0);
          const lum=Number.isFinite(lumValue)?transfer((lumValue-v.lumBlack)/(v.lumWhite-v.lumBlack),fn,p,lumCdf):NaN;
          const factor=(1-color.luminance)+color.luminance*(Number.isFinite(lum)?lum:0)/Math.max(gray,1e-6);
          rgb=rgb.map(value=>value*factor);
        }
      }
      if (showStars) {
        // Stars: own asinh stretch, screen-blended over the starless image (same as the export).
        const shown = [0,1,2].map(c => {
          const s = v.stars[i*channels+(channels===3?c:0)];
          return (Number.isFinite(s) ? transfer(s / d.stars_white, 'asinh', star.star_stretch) : 0) * star.star_brightness
            * (channels===3 ? (color.gains[c] ?? 1) : 1);
        });
        rgb = star.star_mode === 'stars' ? shown
          : rgb.map((value, c) => 1 - (1 - Math.max(0, Math.min(1, value))) * (1 - Math.max(0, Math.min(1, shown[c]))));
      }
      pixels.data.set([...rgb.map(value=>Math.round(255*Math.max(0,Math.min(1,value)))),255],4*i);
    }
    ctx.putImageData(pixels, 0, 0);
    drawWatermark(v, ctx, d.width, d.height);
    v.image.src = canvas.toDataURL('image/png');
    v.image.dataset.wcsReady = 'true';
    v.image.style.display = 'block';
    v.image.dataset.frameWidth = d.frameWidth;
    v.image.dataset.frameHeight = d.frameHeight;
    drawHistogram(v);
    v.message.textContent = statusText(v);
  }
  function statusText(v) {
    return `${v.mode === 'auto' ? 'Auto stretch' : v.mode === 'linear' ? 'Linear reset' : 'Manual stretch'} · ${FUNCTIONS[v.fn.value].label} · display only; the FITS data are not changed`;
  }
  function themeColor(name, fallback) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  }
  function drawHistogram(v) {
    const d = v.data, black = v.black.valueAsNumber, white = v.white.valueAsNumber;
    const hist = v.panel.querySelector('canvas');
    const width = hist.clientWidth, height = hist.clientHeight;
    if (!d || !width || !height) return;   // not laid out (a collapsed panel): drawn when it is shown
    // The backing store matches the displayed size times the screen's pixel
    // ratio and is drawn in CSS pixels, so it is never stretched and stays
    // sharp at any width; the captions are HTML around it.
    const ratio = window.devicePixelRatio || 1;
    const pixelWidth = Math.round(width * ratio), pixelHeight = Math.round(height * ratio);
    if (hist.width !== pixelWidth || hist.height !== pixelHeight) { hist.width = pixelWidth; hist.height = pixelHeight; }
    const h = hist.getContext('2d');
    h.setTransform(ratio, 0, 0, ratio, 0, 0);
    h.fillStyle = themeColor('--chart-surface', '#fcfcfb'); h.fillRect(0, 0, width, height);
    const chart = {left: 2, right: width - 2, top: 6, bottom: height - 2};
    const span = chart.right - chart.left, tall = chart.bottom - chart.top;
    const peak = Math.log1p(Math.max(...d.histogram)), bin = span / d.histogram.length;
    // One filled outline rather than a bar per bin: no hairline seams between bins.
    h.fillStyle = themeColor('--series-1', '#2a78d6'); h.beginPath(); h.moveTo(chart.left, chart.bottom);
    d.histogram.forEach((n, i) => {
      const y = chart.bottom - (peak > 0 ? Math.log1p(n) / peak * tall : 0);
      h.lineTo(chart.left + i * bin, y); h.lineTo(chart.left + (i + 1) * bin, y);
    });
    h.lineTo(chart.right, chart.bottom); h.closePath(); h.fill();
    h.lineWidth = 2;
    [black, white].forEach((level, i) => {
      const x = Math.max(chart.left, Math.min(chart.right, chart.left + (level - d.minimum) / (d.maximum - d.minimum) * span));
      h.strokeStyle = i ? themeColor('--series-2', '#eb6834') : themeColor('--text-2', '#52514e');
      h.beginPath(); h.moveTo(x, chart.top); h.lineTo(x, chart.bottom); h.stroke();
    });
    // Display level (0 at the bottom, 1 at the top) of each intensity under the current stretch.
    const fn = v.fn.value, p = paramOf(v);
    if (fn !== 'histeq' || v.cdf) {
      h.strokeStyle = themeColor('--series-2', '#eb6834'); h.lineWidth = 1.5; h.beginPath();
      const steps = Math.max(2, Math.round(span * ratio));
      for (let k = 0; k <= steps; k++) {
        const value = d.minimum + k / steps * (d.maximum - d.minimum);
        const y = chart.bottom - transfer((value - black) / (white - black), fn, p, v.cdf) * tall;
        if (k === 0) h.moveTo(chart.left, y); else h.lineTo(chart.left + k / steps * span, y);
      }
      h.stroke();
    }
    const caption = name => v.panel.querySelector(`[data-histogram="${name}"]`);
    caption('minimum').textContent = d.minimum.toPrecision(5);
    caption('units').textContent = `Intensity [${d.units || 'ADU'}]`;
    caption('maximum').textContent = d.maximum.toPrecision(5);
  }
  // New colours when the theme changes (app.js announces it with neon-theme).
  window.addEventListener('neon-theme', () => views.forEach(view => { if (view.data) drawHistogram(view); }));
  window.stretchPreview = (id, path) => {
    if (!['stack-preview', 'rms-preview', 'imaging-preview'].includes(id)) return false;
    if (!path) {
      const old = views.get(id);
      if (old) {
        old.path = ''; old.version = ''; old.data = null;
        old.image.removeAttribute('src'); old.image.style.display = 'none'; old.image.dataset.wcsReady = 'false';
        old.message.textContent = 'Waiting for a solved FITS image';
        old.panel.querySelectorAll('input,button,select').forEach(el => { el.disabled = true; });
      }
      return true;
    }
    if (!views.has(id)) views.set(id, create(id));
    const v = views.get(id);
    if (v.path !== path) {
      v.path = path; v.version = ''; v.checked = 0; v.data = null; v.mode = 'auto';
      v.image.removeAttribute('src'); v.image.style.display='none'; v.image.dataset.wcsReady='false'; v.image.dataset.previewPath=path; v.luminance=null; v.ha=null; v.stars=null; v.base=null;
      v.message.textContent='Checking plate solution before showing preview…';
      v.panel.querySelectorAll('input,button,select').forEach(el => { el.disabled = true; });
    }
    if (v.busy || Date.now() - v.checked < 5000) return true;
    v.busy = true; v.checked = Date.now();
    const requestedPath = v.path;
    fetch(`/api/stretch?path=${encodeURIComponent(requestedPath)}&version=${encodeURIComponent(v.version)}`)
      .then(async response => {
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Preview unavailable');
        if (v.path !== requestedPath || data.unchanged) return;
        const bytes = Uint8Array.from(atob(data.pixels), c => c.charCodeAt(0));
        const buffer = new DataView(bytes.buffer);
        v.values = new Float32Array(data.width * data.height * (data.channels || 1));
        for (let i = 0; i < v.values.length; i++) v.values[i] = buffer.getFloat32(i * 4, true);
        v.luminance=null;
        if(data.luminance) {
          const lb=Uint8Array.from(atob(data.luminance),c=>c.charCodeAt(0)), lv=new DataView(lb.buffer);
          v.luminance=Float32Array.from({length:data.width*data.height},(_,i)=>lv.getFloat32(i*4,true));
        }
        v.ha=null;
        if(data.ha) {
          const hb=Uint8Array.from(atob(data.ha),c=>c.charCodeAt(0)), hv=new DataView(hb.buffer);
          v.ha=Float32Array.from({length:data.width*data.height},(_,i)=>hv.getFloat32(i*4,true));
        }
        v.stars=null; v.base=null;
        if(data.stars) {
          const sb=Uint8Array.from(atob(data.stars),c=>c.charCodeAt(0)), sv=new DataView(sb.buffer);
          v.stars=Float32Array.from({length:data.width*data.height*(data.channels||1)},(_,i)=>sv.getFloat32(i*4,true));
        }
        const starFields = v.panel.querySelector('.star-fields');
        if (starFields) starFields.hidden = !v.stars;
        const haField = v.panel.querySelector('.ha-field');
        if (haField) {
          haField.hidden = !v.ha;
          const haInput = haField.querySelector('input');
          haInput.max = data.ha_max ?? 5; haInput.value = data.ha_strength ?? 1;
        }
        v.data = data; v.version = data.version;
        v.panel.querySelectorAll('input,button,select').forEach(el => { el.disabled = false; });
        // Color controls only act on a 3-channel cube; say so instead of ignoring them.
        const colorFields = v.panel.querySelector('.color-fields');
        if (colorFields) {
          const mono = (data.channels || 1) !== 3;
          colorFields.querySelectorAll('input,button,select').forEach(el => { el.disabled = mono; });
          colorFields.title = mono ? 'Color controls need a color stack. Run Apply Review & Build Color (a missing R channel is synthesized as a labeled preview).' : '';
          colorFields.classList.toggle('color-fields-mono', mono);
          let hint = v.panel.querySelector('.color-hint');
          if (!hint) { hint = document.createElement('p'); hint.className = 'scout-note color-hint'; colorFields.after(hint); }
          hint.textContent = mono ? 'Showing a single-channel stack, so the color sliders are disabled. Run Apply Review & Build Color to get a color preview.' : '';
          hint.hidden = !mono;
        }
        levels(v);
        if ((data.channels || 1) === 3) autoColor(v);  // start color previews balanced
        render(v);
      }).catch(error => {
        v.version = "";
        if (v.path === requestedPath) {
          v.message.textContent = error.message; v.image.removeAttribute('src'); v.image.style.display='none'; v.image.dataset.wcsReady='false';
          v.panel.querySelectorAll('input,button,select').forEach(el=>{el.disabled=true;});
        }
      }).finally(() => { v.busy = false; });
    return true;
  };
})();
