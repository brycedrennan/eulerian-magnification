"""Single-page browser UI for live webcam magnification (zero external dependencies)."""

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Eulerian Magnification — Live</title>
<style>
  :root {
    --bg: #0c0e12;
    --panel: #151922;
    --panel-2: #1d2330;
    --border: #2a3244;
    --text: #e6ebf5;
    --muted: #8b95ab;
    --accent: #38bdf8;
    --accent-dim: rgba(56, 189, 248, 0.16);
    --danger: #f43f5e;
    --warn: #f59e0b;
    --ok: #22c55e;
    --radius: 10px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 18px;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
  }
  .brand { font-weight: 600; letter-spacing: -0.01em; display: flex; align-items: center; gap: 10px; }
  .pill {
    font: 12px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 4px 8px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .pill.live { color: var(--ok); border-color: rgba(34,197,94,0.35); }
  .pill.rec { color: #fff; background: var(--danger); border-color: var(--danger); animation: pulse 1.2s infinite; }
  @keyframes pulse { 50% { opacity: 0.65; } }
  .hud { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 330px;
    gap: 16px;
    padding: 16px;
    max-width: 1520px;
    width: 100%;
    margin: 0 auto;
    align-items: start;
  }
  @media (max-width: 900px) {
    main { grid-template-columns: 1fr; }
  }
  .stage-wrap {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .stage {
    position: relative;
    background: #050608;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 360px;
    user-select: none;
    cursor: crosshair;
  }
  #feed {
    display: block;
    width: 100%;
    height: auto;
    max-height: calc(100vh - 150px);
    object-fit: contain;
    pointer-events: none;
  }
  .roi-box {
    position: absolute;
    border: 2px solid var(--accent);
    background: rgba(56, 189, 248, 0.12);
    pointer-events: none;
    display: none;
  }
  .banner {
    display: none;
    padding: 8px 12px;
    border-radius: 8px;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.45);
    color: #fde68a;
    font-size: 13px;
  }
  .banner.show { display: block; }
  .hint {
    color: var(--muted);
    font-size: 12px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .section-title {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin: 0 0 6px 0;
  }
  .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }
  button {
    font: inherit;
    color: var(--text);
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 10px;
    cursor: pointer;
    transition: border-color 0.12s, background 0.12s;
  }
  button:hover { border-color: var(--accent); }
  button.active {
    background: var(--accent-dim);
    border-color: var(--accent);
    color: #fff;
  }
  button.primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #06131c;
    font-weight: 600;
  }
  button.danger { border-color: rgba(244,63,94,0.5); color: #fda4af; }
  button.danger.active, button.danger:hover {
    background: var(--danger);
    border-color: var(--danger);
    color: #fff;
  }
  .segmented {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }
  .field { display: flex; flex-direction: column; gap: 4px; }
  .field-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    font-size: 13px;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--muted); }
  .slider-row { display: grid; grid-template-columns: 1fr 68px; gap: 8px; align-items: center; }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  input[type="number"] {
    width: 100%;
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 6px;
    font: 12px ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .toggles { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .toggle-btn { display: flex; align-items: center; justify-content: center; gap: 6px; font-size: 13px; }
  .peaks { display: flex; flex-direction: column; gap: 5px; margin-top: 6px; }
  .peak-chip {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    padding: 5px 8px;
    text-align: left;
  }
  .peak-bar {
    height: 4px;
    background: var(--accent);
    border-radius: 2px;
    margin-left: 8px;
    min-width: 6px;
  }
  details {
    border-top: 1px solid var(--border);
    padding-top: 10px;
  }
  summary {
    cursor: pointer;
    font-size: 12px;
    color: var(--muted);
    user-select: none;
  }
  .adv { display: flex; flex-direction: column; gap: 10px; margin-top: 10px; }
  .overlay-closed {
    position: fixed;
    inset: 0;
    background: rgba(12, 14, 18, 0.88);
    display: none;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    z-index: 20;
  }
  .overlay-closed.show { display: flex; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Eulerian Magnification</span>
    <span class="pill live" id="fps-pill">-- fps</span>
    <span class="pill" id="band-pill">--</span>
    <span class="pill rec" id="rec-pill" style="display:none">REC</span>
  </div>
  <div class="hud">
    <button id="record-btn" class="danger">Record</button>
    <button id="quit-btn">Quit</button>
  </div>
</header>

<main>
  <div class="stage-wrap">
    <div id="banner" class="banner"></div>
    <div id="stage" class="stage">
      <img id="feed" src="/stream" alt="Live camera stream" draggable="false">
      <div id="roi-box" class="roi-box"></div>
      <div id="roi-box-2" class="roi-box"></div>
    </div>
    <div class="hint">
      <span id="roi-hint">Drag on video to magnify one region. Double-click or Esc to clear.</span>
      <span>Keys: Space pause · S side-by-side · R record</span>
    </div>
  </div>

  <aside class="panel">
    <div>
      <div class="section-title">Presets</div>
      <div class="btn-row" id="presets">
        <button data-preset="pulse">Pulse</button>
        <button data-preset="breathing">Breathing</button>
        <button data-preset="baby-breathing">Baby</button>
      </div>
    </div>

    <div>
      <div class="section-title">Mode</div>
      <div class="segmented">
        <button id="mode-motion" data-mode="motion">Motion</button>
        <button id="mode-color" data-mode="color">Color</button>
      </div>
    </div>

    <div class="field">
      <div class="field-head">
        <span>Low frequency (Hz)</span>
        <span class="mono" id="low-bpm"></span>
      </div>
      <div class="slider-row">
        <input id="freq-min" type="range" min="0.05" max="14" step="0.05">
        <input id="freq-min-num" type="number" min="0.05" max="14" step="0.05">
      </div>
    </div>

    <div class="field">
      <div class="field-head">
        <span>High frequency (Hz)</span>
        <span class="mono" id="high-bpm"></span>
      </div>
      <div class="slider-row">
        <input id="freq-max" type="range" min="0.1" max="14.5" step="0.05">
        <input id="freq-max-num" type="number" min="0.1" max="14.5" step="0.05">
      </div>
    </div>

    <div class="field">
      <div class="field-head">
        <span>Amplification</span>
        <span class="mono" id="amp-label"></span>
      </div>
      <div class="slider-row">
        <input id="amp" type="range" min="1" max="150" step="1">
        <input id="amp-num" type="number" min="0" max="500" step="1">
      </div>
    </div>

    <div>
      <div class="section-title">View</div>
      <div class="toggles">
        <button id="side-btn" class="toggle-btn">Side-by-side</button>
        <button id="stab-btn" class="toggle-btn">Stabilize</button>
        <button id="pause-btn" class="toggle-btn">Pause</button>
        <button id="clear-roi-btn" class="toggle-btn">Clear ROI</button>
      </div>
    </div>

    <div>
      <div class="section-title">Find rhythm (last ~5s)</div>
      <button id="detect-btn" style="width:100%">Detect frequencies</button>
      <div id="peaks" class="peaks"></div>
    </div>

    <details>
      <summary>Advanced</summary>
      <div class="adv">
        <div class="field" id="color-level-row">
          <div class="field-head"><span>Color blur level</span><span class="mono" id="level-val"></span></div>
          <input id="level" type="range" min="0" max="7" step="1">
        </div>
        <div class="field" id="color-chroma-row">
          <div class="field-head"><span>Chroma attenuation</span><span class="mono" id="chroma-val"></span></div>
          <input id="chroma" type="range" min="0" max="2" step="0.1">
        </div>
        <div class="field" id="motion-sigma-row">
          <div class="field-head"><span>Spatial smoothing (sigma)</span><span class="mono" id="sigma-val"></span></div>
          <input id="sigma" type="range" min="0.5" max="8" step="0.5">
        </div>
        <div class="field">
          <div class="field-head"><span>Filter order</span><span class="mono" id="order-val"></span></div>
          <input id="order" type="range" min="1" max="4" step="1">
        </div>
        <div class="field">
          <div class="field-head"><span>Camera index</span></div>
          <div class="slider-row">
            <input id="cam-idx" type="number" min="0" max="16" step="1">
            <button id="cam-apply">Switch</button>
          </div>
        </div>
      </div>
    </details>
  </aside>
</main>

<div id="closed" class="overlay-closed">Live session stopped. You can close this tab.</div>

<script>
const $ = (id) => document.getElementById(id);
let state = null;
let drag = null;
let sendTimer = null;

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}

function showBanner(msg) {
  const el = $("banner");
  if (msg) {
    el.textContent = msg;
    el.classList.add("show");
  } else {
    el.textContent = "";
    el.classList.remove("show");
  }
}

function render(s) {
  state = s;
  const nyq = s.fps ? Math.max(1, +(s.fps / 2 - 0.1).toFixed(2)) : 14.5;
  $("fps-pill").textContent = s.fps ? `${s.fps.toFixed(1)} fps` : "calibrating...";
  $("band-pill").textContent = `${s.mode} · ${s.freq[0].toFixed(2)}–${s.freq[1].toFixed(2)} Hz · ${s.amplification}×`;

  const recPill = $("rec-pill");
  const recBtn = $("record-btn");
  if (s.recording) {
    recPill.style.display = "";
    recPill.textContent = s.recording_path ? `REC · ${s.recording_path}` : "REC";
    recBtn.textContent = "Stop recording";
    recBtn.classList.add("active");
  } else {
    recPill.style.display = "none";
    recBtn.textContent = "Record";
    recBtn.classList.remove("active");
  }

  $("mode-motion").classList.toggle("active", s.mode === "motion");
  $("mode-color").classList.toggle("active", s.mode === "color");
  $("side-btn").classList.toggle("active", s.side_by_side);
  $("stab-btn").classList.toggle("active", s.stabilize);
  $("pause-btn").classList.toggle("active", s.paused);
  $("pause-btn").textContent = s.paused ? "Resume" : "Pause";

  $("freq-min").max = nyq;
  $("freq-max").max = nyq;
  if (document.activeElement !== $("freq-min-num")) $("freq-min-num").value = s.freq[0];
  if (document.activeElement !== $("freq-max-num")) $("freq-max-num").value = s.freq[1];
  $("freq-min").value = s.freq[0];
  $("freq-max").value = s.freq[1];
  $("low-bpm").textContent = `${Math.round(s.freq[0] * 60)}/min`;
  $("high-bpm").textContent = `${Math.round(s.freq[1] * 60)}/min`;

  $("amp").value = Math.min(150, s.amplification);
  if (document.activeElement !== $("amp-num")) $("amp-num").value = s.amplification;
  $("amp-label").textContent = `${s.amplification}×`;

  const isColor = s.mode === "color";
  $("color-level-row").style.display = isColor ? "" : "none";
  $("color-chroma-row").style.display = isColor ? "" : "none";
  $("motion-sigma-row").style.display = isColor ? "none" : "";
  $("level").value = s.level;
  $("level-val").textContent = s.level;
  $("chroma").value = s.chroma_attenuation;
  $("chroma-val").textContent = s.chroma_attenuation;
  $("sigma").value = s.sigma;
  $("sigma-val").textContent = s.sigma;
  $("order").value = s.order;
  $("order-val").textContent = s.order;
  if (document.activeElement !== $("cam-idx")) $("cam-idx").value = s.camera;

  $("roi-hint").textContent = s.region
    ? `ROI: x=${s.region[0]}, y=${s.region[1]}, ${s.region[2]}×${s.region[3]} — double-click or Esc to clear.`
    : "Drag on video to magnify one region. Double-click or Esc to clear.";

  showBanner(s.warning || s.error || "");
  drawRoiOverlay(drag || s.region);
}

function updateConfig(patch, immediate = false) {
  const send = async () => {
    try {
      render(await api("/api/config", patch));
    } catch (e) {
      showBanner(e.message);
    }
  };
  if (immediate) {
    clearTimeout(sendTimer);
    send();
  } else {
    clearTimeout(sendTimer);
    sendTimer = setTimeout(send, 60);
  }
}

function bindFreq() {
  const apply = (fromLow, immediate) => {
    let lo = parseFloat(fromLow ? $("freq-min").value : $("freq-min-num").value);
    let hi = parseFloat(fromLow ? $("freq-max").value : $("freq-max-num").value);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return;
    if (lo >= hi) {
      if (fromLow) hi = +(lo + 0.1).toFixed(2);
      else lo = Math.max(0.05, +(hi - 0.1).toFixed(2));
    }
    $("freq-min").value = $("freq-min-num").value = lo;
    $("freq-max").value = $("freq-max-num").value = hi;
    $("low-bpm").textContent = `${Math.round(lo * 60)}/min`;
    $("high-bpm").textContent = `${Math.round(hi * 60)}/min`;
    updateConfig({ freq: [lo, hi] }, immediate);
  };
  $("freq-min").addEventListener("input", () => apply(true, false));
  $("freq-max").addEventListener("input", () => apply(true, false));
  $("freq-min-num").addEventListener("change", () => apply(false, true));
  $("freq-max-num").addEventListener("change", () => apply(false, true));
}

function bindControls() {
  bindFreq();
  $("amp").addEventListener("input", () => {
    const v = parseFloat($("amp").value);
    $("amp-num").value = v;
    $("amp-label").textContent = `${v}×`;
    updateConfig({ amplification: v });
  });
  $("amp-num").addEventListener("change", () => {
    const v = parseFloat($("amp-num").value);
    if (Number.isFinite(v) && v >= 0) updateConfig({ amplification: v }, true);
  });
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        render(await api("/api/preset", { name: btn.dataset.preset }));
      } catch (e) {
        showBanner(e.message);
      }
    });
  });
  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => updateConfig({ mode: btn.dataset.mode }, true));
  });
  $("side-btn").addEventListener("click", () => state && updateConfig({ side_by_side: !state.side_by_side }, true));
  $("stab-btn").addEventListener("click", () => state && updateConfig({ stabilize: !state.stabilize }, true));
  $("pause-btn").addEventListener("click", () => state && updateConfig({ paused: !state.paused }, true));
  $("clear-roi-btn").addEventListener("click", () => updateConfig({ region: null }, true));

  $("level").addEventListener("input", () => {
    const v = parseInt($("level").value, 10);
    $("level-val").textContent = v;
    updateConfig({ level: v });
  });
  $("chroma").addEventListener("input", () => {
    const v = parseFloat($("chroma").value);
    $("chroma-val").textContent = v;
    updateConfig({ chroma_attenuation: v });
  });
  $("sigma").addEventListener("input", () => {
    const v = parseFloat($("sigma").value);
    $("sigma-val").textContent = v;
    updateConfig({ sigma: v });
  });
  $("order").addEventListener("input", () => {
    const v = parseInt($("order").value, 10);
    $("order-val").textContent = v;
    updateConfig({ order: v });
  });
  $("cam-apply").addEventListener("click", () => {
    const idx = parseInt($("cam-idx").value, 10);
    if (Number.isFinite(idx) && idx >= 0) updateConfig({ camera: idx }, true);
  });

  $("detect-btn").addEventListener("click", async () => {
    const box = $("peaks");
    box.innerHTML = '<span class="mono">Analyzing...</span>';
    try {
      const { peaks } = await api("/api/detect", {});
      if (!peaks.length) {
        box.innerHTML = '<span class="mono">No clear rhythm yet — hold still for a few seconds.</span>';
        return;
      }
      box.innerHTML = "";
      for (const p of peaks) {
        const b = document.createElement("button");
        b.className = "peak-chip";
        b.innerHTML = `<span>${p.hz.toFixed(2)} Hz · ${Math.round(p.hz * 60)}/min</span><span class="peak-bar" style="width:${Math.max(8, Math.round(p.strength * 70))}px"></span>`;
        b.addEventListener("click", () => {
          const half = Math.max(0.15, p.hz * 0.2);
          const nyq = state && state.fps ? state.fps / 2 - 0.1 : 14.5;
          const lo = Math.max(0.05, +(p.hz - half).toFixed(2));
          const hi = Math.min(nyq, +(p.hz + half).toFixed(2));
          if (lo < hi) updateConfig({ freq: [lo, hi] }, true);
        });
        box.appendChild(b);
      }
    } catch (e) {
      box.innerHTML = `<span class="mono">${e.message}</span>`;
    }
  });

  $("record-btn").addEventListener("click", async () => {
    if (!state) return;
    try {
      render(await api("/api/record", { recording: !state.recording }));
    } catch (e) {
      showBanner(e.message);
    }
  });

  $("quit-btn").addEventListener("click", async () => {
    try { await api("/api/stop", {}); } catch (_) {}
    $("closed").classList.add("show");
  });

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    if (e.code === "Space") { e.preventDefault(); $("pause-btn").click(); }
    else if (e.key === "s" || e.key === "S") $("side-btn").click();
    else if (e.key === "r" || e.key === "R") $("record-btn").click();
    else if (e.key === "Escape") $("clear-roi-btn").click();
  });
}

function imgRect() {
  const img = $("feed");
  const st = $("stage");
  const r = img.getBoundingClientRect();
  const sr = st.getBoundingClientRect();
  if (!r.width || !r.height || !state || !state.frame_size) return null;
  const [fw, fh] = state.frame_size;
  const dispW = state.side_by_side ? fw * 2 : fw;
  const scale = Math.min(r.width / dispW, r.height / fh);
  const drawW = dispW * scale;
  const drawH = fh * scale;
  const ox = r.left - sr.left + (r.width - drawW) / 2;
  const oy = r.top - sr.top + (r.height - drawH) / 2;
  return { ox, oy, drawW, drawH, fw, fh, scale, side: state.side_by_side };
}

function clientToFrame(ev) {
  const m = imgRect();
  if (!m) return null;
  const sr = $("stage").getBoundingClientRect();
  let x = (ev.clientX - sr.left - m.ox) / m.scale;
  let y = (ev.clientY - sr.top - m.oy) / m.scale;
  if (m.side && x >= m.fw) x -= m.fw;
  x = Math.max(0, Math.min(m.fw, x));
  y = Math.max(0, Math.min(m.fh, y));
  return [Math.round(x), Math.round(y)];
}

function drawRoiOverlay(region) {
  const b1 = $("roi-box");
  const b2 = $("roi-box-2");
  const m = imgRect();
  if (!region || !m) {
    b1.style.display = "none";
    b2.style.display = "none";
    return;
  }
  const [x, y, w, h] = region;
  const place = (el, offsetX) => {
    el.style.display = "block";
    el.style.left = `${m.ox + (x + offsetX) * m.scale}px`;
    el.style.top = `${m.oy + y * m.scale}px`;
    el.style.width = `${w * m.scale}px`;
    el.style.height = `${h * m.scale}px`;
  };
  place(b1, 0);
  if (m.side) place(b2, m.fw);
  else b2.style.display = "none";
}

function bindRoiDrag() {
  const stage = $("stage");
  let start = null;
  stage.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    start = clientToFrame(e);
    drag = null;
  });
  window.addEventListener("mousemove", (e) => {
    if (!start) return;
    const cur = clientToFrame(e);
    if (!cur) return;
    const x = Math.min(start[0], cur[0]);
    const y = Math.min(start[1], cur[1]);
    const w = Math.abs(cur[0] - start[0]);
    const h = Math.abs(cur[1] - start[1]);
    drag = w >= 8 && h >= 8 ? [x, y, w, h] : null;
    drawRoiOverlay(drag);
  });
  window.addEventListener("mouseup", () => {
    if (!start) return;
    start = null;
    if (drag) {
      const box = drag;
      drag = null;
      updateConfig({ region: box }, true);
    }
  });
  stage.addEventListener("dblclick", () => updateConfig({ region: null }, true));
  window.addEventListener("resize", () => state && drawRoiOverlay(drag || state.region));
}

async function poll() {
  try {
    render(await api("/api/state"));
  } catch (_) {
    $("closed").classList.add("show");
    return;
  }
  setTimeout(poll, 750);
}

bindControls();
bindRoiDrag();
poll();
</script>
</body>
</html>
"""
