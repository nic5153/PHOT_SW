/* Display-only FITS stretches. Preserve the existing image element and sky/pixel selection. */
(() => {
  const views = new Map();
  function create(id) {
    const image = document.getElementById(id);
    const panel = document.createElement('div');
    panel.className = 'stretch-controls';
    panel.innerHTML = `<canvas width="640" height="130" aria-label="Histogram: sample count on log scale versus image intensity" role="img"></canvas>
      <div class="histogram-scale"><span></span><span></span></div><div class="stretch-fields">
        <label>Black <input type="number" step="any" data-level="black"></label>
        <label>White <input type="number" step="any" data-level="white"></label>
        <label>Gamma <input type="range" min="0.1" max="10" step="0.01" value="1" data-level="gamma"><output>1.00</output></label>
      </div><div class="stretch-actions"><button type="button" data-mode="auto">Auto stretch</button><button type="button" data-mode="linear">Linear reset</button></div>
      <p aria-live="polite">Display only · waiting for FITS image</p>`;
    (image.closest('.scout-image') || image.closest('.imaging-preview-panel')).append(panel);
    const view = {image, panel, path: '', version: '', checked: 0, busy: false, mode: 'auto', data: null};
    view.black = panel.querySelector('[data-level="black"]');
    view.white = panel.querySelector('[data-level="white"]');
    view.gamma = panel.querySelector('[data-level="gamma"]');
    view.message = panel.querySelector('p');
    if (id === 'imaging-preview') {
      const color = document.createElement('div'); color.className = 'stretch-fields color-fields';
      color.innerHTML = ['Red','Green','Blue'].map((name,i)=>`<label>${name}<input data-gain="${i}" type="range" min="0.1" max="3" step="0.01" value="1"></label>`).join('') +
        '<label>Saturation<input data-color="saturation" type="range" min="0" max="2" step="0.01" value="1"></label><label>Luminance mix<input data-color="luminance" type="range" min="0" max="1" step="0.01" value="0.5"></label>' +
        '<div class="stretch-actions"><button type="button" data-color-auto>Auto color</button><button type="button" data-color-reset>Reset color</button></div>';
      panel.insertBefore(color, view.message);
      color.querySelector('[data-color-auto]').addEventListener('click', () => { autoColor(view); render(view); });
      color.querySelector('[data-color-reset]').addEventListener('click', () => {
        color.querySelectorAll('[data-gain]').forEach(el => { el.value = 1; });
        color.querySelector('[data-color="saturation"]').value = 1;
        render(view);
      });
      const save = document.createElement('button'); save.type='button'; save.className='button'; save.textContent='Save full-resolution PNG';
      panel.append(save);
      save.addEventListener('click', async () => {
        save.disabled=true;
        try {
          const response=await fetch('/api/render-image',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:view.path,black:view.black.valueAsNumber,white:view.white.valueAsNumber,gamma:view.gamma.valueAsNumber,...colors(view),lum_black:view.data.lum_black,lum_white:view.data.lum_white})});
          const result=await response.json(); if(!response.ok) throw new Error(result.error);
          view.message.textContent=`Saved ${result.width} x ${result.height}: ${result.png}`;
        } catch(error) { view.message.textContent=error.message; } finally {save.disabled=false;}
      });
    }
    panel.querySelectorAll('input,button').forEach(el => { el.disabled = true; });
    panel.querySelectorAll('input').forEach(input => input.addEventListener('input', () => {
      view.mode = 'manual'; render(view);
    }));
    panel.querySelectorAll('button[data-mode]').forEach(button => button.addEventListener('click', () => {
      view.mode = button.dataset.mode; levels(view); render(view);
    }));
    return view;
  }
  function colors(v) {
    return {gains:[...v.panel.querySelectorAll('[data-gain]')].map(el=>el.valueAsNumber),
      saturation:v.panel.querySelector('[data-color="saturation"]')?.valueAsNumber ?? 1,
      luminance:v.luminance ? (v.panel.querySelector('[data-color="luminance"]')?.valueAsNumber ?? 0) : 0};
  }
  // Auto color balance: equalize each channel's span from sky (median) to
  // bright signal (99.5th percentile) relative to green, within the stretch
  // levels, so the sky is neutral and bright stars/nebula are white-balanced.
  function autoColor(v) {
    const d = v.data;
    if (!d || (d.channels || 1) !== 3) return;
    const black = v.black.valueAsNumber, white = v.white.valueAsNumber;
    const n = d.width * d.height, stride = Math.max(1, Math.floor(n / 200000));
    const spans = [0, 1, 2].map(c => {
      const samples = [];
      for (let i = 0; i < n; i += stride) {
        const value = v.values[i * 3 + c];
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
  function levels(v) {
    if (v.mode === 'manual') return;
    const d = v.data;
    v.black.value = v.mode === 'auto' ? d.black : d.minimum;
    v.white.value = v.mode === 'auto' ? d.white : d.maximum;
    const b = Number(v.black.value).toPrecision(7), w = Number(v.white.value).toPrecision(7);
    if (Number(w) > Number(b)) { v.black.value = b; v.white.value = w; }
    v.gamma.value = v.mode === 'auto' ? d.gamma : 1;
  }
  function render(v) {
    if (!v.data) return;
    const black = v.black.valueAsNumber, white = v.white.valueAsNumber, gamma = v.gamma.valueAsNumber;
    if (![black, white, gamma].every(Number.isFinite) || white <= black || gamma <= 0) {
      v.message.textContent = 'White must be greater than black; enter finite values.'; return;
    }
    v.panel.querySelector('output').textContent = gamma.toFixed(2);
    const d = v.data, canvas = document.createElement('canvas');
    canvas.width = d.width; canvas.height = d.height;
    const ctx = canvas.getContext('2d'), pixels = ctx.createImageData(d.width, d.height);
    const color = colors(v), channels = d.channels || 1;
    for (let i = 0; i < d.width*d.height; i++) {
      // Edges covered by only some filters would show as pure green or
      // magenta; show black unless every channel has data.
      if (channels === 3 && ![0,1,2].every(c => Number.isFinite(v.values[i*3+c]))) {
        pixels.data.set([0,0,0,255], 4*i); continue;
      }
      let rgb = [0,1,2].map(c => {
        const value=v.values[i*channels+(channels===3?c:0)];
        return (Number.isFinite(value)?Math.pow(Math.max(0,Math.min(1,(value-black)/(white-black))),1/gamma):0)*(channels===3?(color.gains[c]??1):1);
      });
      const gray=(rgb[0]+rgb[1]+rgb[2])/3;
      if(channels===3) {
        rgb=rgb.map(value=>gray+color.saturation*(value-gray));
        if(v.luminance && color.luminance) {
          const lum=Math.pow(Math.max(0,Math.min(1,(v.luminance[i]-d.lum_black)/(d.lum_white-d.lum_black))),1/gamma);
          const factor=(1-color.luminance)+color.luminance*(Number.isFinite(lum)?lum:0)/Math.max(gray,1e-6);
          rgb=rgb.map(value=>value*factor);
        }
      }
      pixels.data.set([...rgb.map(value=>Math.round(255*Math.max(0,Math.min(1,value)))),255],4*i);
    }
    ctx.putImageData(pixels, 0, 0);
    v.image.src = canvas.toDataURL('image/png');
    v.image.dataset.wcsReady = 'true';
    v.image.style.display = 'block';
    v.image.dataset.frameWidth = d.frameWidth;
    v.image.dataset.frameHeight = d.frameHeight;
    drawHistogram(v);
    v.message.textContent = `${v.mode === 'auto' ? 'Auto stretch' : v.mode === 'linear' ? 'Linear' : 'Manual stretch'} · display only · histogram: log counts, FITS levels`;
  }
  function themeColor(name, fallback) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  }
  function drawHistogram(v) {
    const d = v.data, black = v.black.valueAsNumber, white = v.white.valueAsNumber;
    const hist = v.panel.querySelector('canvas'), h = hist.getContext('2d');
    h.fillStyle = themeColor('--chart-surface', '#fcfcfb'); h.fillRect(0, 0, hist.width, hist.height);
    const peak = Math.log1p(Math.max(...d.histogram));
    const chart = {left:20, right:hist.width-10, top:32, bottom:hist.height-34};
    h.fillStyle = themeColor('--series-1', '#2a78d6');
    d.histogram.forEach((n, i) => {
      const height = peak > 0 ? Math.log1p(n) / peak * (chart.bottom-chart.top) : 0;
      h.fillRect(chart.left+i*(chart.right-chart.left)/256, chart.bottom-height, (chart.right-chart.left)/256, height);
    });
    h.lineWidth = 2;
    [black, white].forEach((level, i) => {
      const x = Math.max(chart.left, Math.min(chart.right, chart.left+(level-d.minimum)/(d.maximum-d.minimum)*(chart.right-chart.left)));
      h.strokeStyle = i ? themeColor('--series-2', '#eb6834') : themeColor('--text-2', '#52514e'); h.beginPath(); h.moveTo(x, chart.top); h.lineTo(x, chart.bottom); h.stroke();
    });
    h.font = `16px ${themeColor('--font-sans', 'system-ui')}`; h.fillStyle = themeColor('--text-2', '#52514e');
    h.fillText('Sample count [samples; log1p scale]', chart.left, 22);
    h.fillText(`Intensity [${d.units || 'ADU'}]`, chart.left, hist.height-10);
    const scale = v.panel.querySelectorAll('.histogram-scale span');
    scale[0].textContent = d.minimum.toPrecision(5); scale[1].textContent = d.maximum.toPrecision(5);
    v.message.textContent = `${v.mode === 'auto' ? 'Auto stretch' : v.mode === 'linear' ? 'Linear' : 'Manual stretch'} · display only · histogram: log counts, FITS levels`;
  }
  window.stretchPreview = (id, path) => {
    if (!['stack-preview', 'rms-preview', 'imaging-preview'].includes(id)) return false;
    if (!path) {
      const old = views.get(id);
      if (old) {
        old.path = ''; old.version = ''; old.data = null;
        old.image.removeAttribute('src'); old.image.style.display = 'none'; old.image.dataset.wcsReady = 'false';
        old.message.textContent = 'Waiting for a solved FITS image';
        old.panel.querySelectorAll('input,button').forEach(el => { el.disabled = true; });
      }
      return true;
    }
    if (!views.has(id)) views.set(id, create(id));
    const v = views.get(id);
    if (v.path !== path) {
      v.path = path; v.version = ''; v.checked = 0; v.data = null; v.mode = 'auto';
      v.image.removeAttribute('src'); v.image.style.display='none'; v.image.dataset.wcsReady='false'; v.image.dataset.previewPath=path; v.luminance=null;
      v.message.textContent='Checking plate solution before showing preview…';
      v.panel.querySelectorAll('input,button').forEach(el => { el.disabled = true; });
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
        v.data = data; v.version = data.version;
        v.panel.querySelectorAll('input,button').forEach(el => { el.disabled = false; });
        // Color controls only act on a 3-channel cube; say so instead of ignoring them.
        const colorFields = v.panel.querySelector('.color-fields');
        if (colorFields) {
          const mono = (data.channels || 1) !== 3;
          colorFields.querySelectorAll('input,button').forEach(el => { el.disabled = mono; });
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
          v.panel.querySelectorAll('input,button').forEach(el=>{el.disabled=true;});
        }
      }).finally(() => { v.busy = false; });
    return true;
  };
})();
