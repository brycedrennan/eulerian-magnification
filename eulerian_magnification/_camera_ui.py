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
  .brand { font-weight: 600; letter-spacing: -0.01em; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .pill {
    font: 12px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 4px 8px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .pill.live { color: var(--ok); border-color: rgba(34,197,94,0.35); }
  .pill.lock { color: var(--accent); border-color: rgba(56,189,248,0.45); background: var(--accent-dim); }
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
    min-height: 320px;
    user-select: none;
    cursor: crosshair;
  }
  #feed {
    display: block;
    width: 100%;
    height: auto;
    max-height: calc(100vh - 430px);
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
  .spec-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .spec-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .spec-title {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }
  #wave {
    display: block;
    width: 100%;
    height: 112px;
    border-radius: 6px;
    background: #07080d;
    border: 1px solid var(--border);
  }
  .wave-legend {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    font: 11px ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--muted);
  }
  .wave-key { display: inline-flex; align-items: center; gap: 5px; }
  .wave-swatch { width: 10px; height: 3px; border-radius: 2px; display: inline-block; }
  #spec {
    display: block;
    width: 100%;
    height: 144px;
    border-radius: 6px;
    background: #07080d;
    border: 1px solid var(--border);
    cursor: ns-resize;
  }
  .peak-strip {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    align-items: center;
    min-height: 26px;
  }
  .peak-chip {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    padding: 3px 8px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .peak-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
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
    <span class="pill lock" id="lock-pill" style="display:none"></span>
    <span class="pill rec" id="rec-pill" style="display:none">REC</span>
  </div>
  <div class="hud">
    <label class="mono" style="display:flex;align-items:center;gap:6px">
      Camera
      <select id="cam-select" style="display:none;background:var(--panel-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 6px;font:12px inherit"></select>
      <input id="cam-idx" type="number" min="0" max="16" step="1" style="width:54px">
      <button id="cam-apply">Switch</button>
    </label>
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
      <span>Keys: Space pause · F face/skin · T flow track · S side-by-side · A auto-tune · D denoise · R record</span>
    </div>

    <div class="spec-card">
      <div class="spec-head">
        <span class="spec-title">Signal over time (filtered bands)</span>
        <div id="wave-legend" class="wave-legend"></div>
      </div>
      <canvas id="wave"></canvas>
    </div>

    <div class="spec-card">
      <div class="spec-head">
        <span class="spec-title">Live Spectrogram (click or drag to pick band)</span>
        <span class="mono" id="spec-status">collecting window...</span>
      </div>
      <canvas id="spec"></canvas>
      <div id="peaks" class="peak-strip">
        <span class="mono">Hold still ~3s to lock onto a rhythm</span>
      </div>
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

    <div>
      <div class="section-title">Smart processing</div>
      <div class="toggles">
        <button id="auto-btn" class="toggle-btn">Auto-tune Hz</button>
        <button id="denoise-btn" class="toggle-btn">Denoise</button>
      </div>
      <div class="field" style="margin-top:8px">
        <div class="field-head"><span>Max honed frequencies</span><span class="mono" id="max-bands-val"></span></div>
        <div class="btn-row" id="max-bands-btns">
          <button data-max-bands="1">1</button>
          <button data-max-bands="2">2</button>
          <button data-max-bands="3">3</button>
        </div>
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

    <div class="field" id="motion-levels-row">
      <div class="field-head">
        <span>Pyramid depth</span>
        <span class="mono" id="levels-val"></span>
      </div>
      <input id="levels" type="range" min="2" max="7" step="1">
    </div>

    <div class="field" id="color-level-row">
      <div class="field-head">
        <span>Pyramid blur level</span>
        <span class="mono" id="level-val"></span>
      </div>
      <input id="level" type="range" min="0" max="7" step="1">
    </div>

    <div>
      <div class="section-title">Face &amp; skin tracking</div>
      <div class="toggles">
        <button id="face-btn" class="toggle-btn">Face mask</button>
        <button id="skin-btn" class="toggle-btn">Skin only</button>
      </div>
      <div class="toggles" style="margin-top:6px">
        <button id="flow-btn" class="toggle-btn" title="Advect color filter along dense optical flow to undo face motion">Flow track</button>
        <button id="outline-btn" class="toggle-btn">Show outline</button>
      </div>
      <div class="mono" id="face-status" style="margin-top:5px"></div>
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

    <details>
      <summary>Advanced</summary>
      <div class="adv">
        <div class="field">
          <div class="field-head"><span>Resolution</span><span class="mono" id="res-val"></span></div>
          <div class="btn-row" id="res-btns">
            <button data-width="480">480p</button>
            <button data-width="640">640p</button>
            <button data-width="960">960p</button>
            <button data-width="1280">1280p</button>
          </div>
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

// Spectrogram and waveform ring state.
const SPEC_MAX_COLS = 120;
const WAVE_MAX_SAMPLES = 300;
const TRACE_COLORS = ["#38bdf8", "#22c55e", "#f59e0b", "#c084fc", "#f43f5e"];
let specSeq = 0;
let waveSeq = 0;
let specCols = [];
let waveSamples = [];
let specRange = [0.15, 8.0];
let specDrag = null;

// 256-entry inferno-like RGBA palette for crisp waterfall rendering.
const PALETTE = (() => {
  const stops = [
    [0.0, [7, 8, 16]],
    [0.25, [48, 18, 92]],
    [0.5, [156, 38, 108]],
    [0.75, [238, 118, 34]],
    [1.0, [252, 246, 164]],
  ];
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s = 0;
    while (s < stops.length - 2 && t > stops[s + 1][0]) s++;
    const [t0, c0] = stops[s];
    const [t1, c1] = stops[s + 1];
    const f = (t - t0) / (t1 - t0 || 1);
    lut[i * 3] = Math.round(c0[0] + f * (c1[0] - c0[0]));
    lut[i * 3 + 1] = Math.round(c0[1] + f * (c1[1] - c0[1]));
    lut[i * 3 + 2] = Math.round(c0[2] + f * (c1[2] - c0[2]));
  }
  return lut;
})();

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

function renderPeaks(peaks) {
  const box = $("peaks");
  if (!peaks || !peaks.length) {
    box.innerHTML = '<span class="mono">Hold still ~3s to lock onto rhythms</span>';
    return;
  }
  const activeBands = state && state.bands ? state.bands : [];
  box.innerHTML = "";
  for (const p of peaks) {
    const inside = activeBands.some(([lo, hi]) => p.hz >= lo && p.hz <= hi);
    const b = document.createElement("button");
    b.className = "peak-chip" + (inside ? " active" : "");
    b.title = inside ? "Click to remove this frequency band" : "Click to add this frequency band";
    b.innerHTML = `<span class="peak-dot" style="opacity:${Math.max(0.3, p.strength)}"></span>${p.hz.toFixed(2)} Hz · ${Math.round(p.hz * 60)}/min`;
    b.addEventListener("click", () => {
      const half = Math.max(0.12, p.hz * 0.18);
      const nyq = state && state.fps ? state.fps / 2 - 0.1 : 14.5;
      const lo = Math.max(0.05, +(p.hz - half).toFixed(2));
      const hi = Math.min(nyq, +(p.hz + half).toFixed(2));
      if (lo >= hi) return;
      let next = activeBands.map((x) => [x[0], x[1]]);
      if (inside && next.length > 1) {
        next = next.filter(([a, c]) => !(p.hz >= a && p.hz <= c));
      } else if (!inside) {
        next.push([lo, hi]);
      } else {
        next = [[lo, hi]];
      }
      updateConfig({ bands: next, auto_tune: false }, true);
    });
    box.appendChild(b);
  }
}

function render(s) {
  state = s;
  const nyq = s.fps ? Math.max(1, +(s.fps / 2 - 0.1).toFixed(2)) : 14.5;
  const bands = s.bands && s.bands.length ? s.bands : [s.freq];
  $("fps-pill").textContent = s.fps ? `${s.fps.toFixed(1)} fps` : "calibrating...";
  $("band-pill").textContent = bands.length > 1
    ? `${s.mode} · ${bands.length} bands · ${s.amplification}×`
    : `${s.mode} · ${s.freq[0].toFixed(2)}–${s.freq[1].toFixed(2)} Hz · ${s.amplification}×`;

  const lockPill = $("lock-pill");
  const locked = s.locked_peaks && s.locked_peaks.length ? s.locked_peaks : (s.locked_hz ? [s.locked_hz] : []);
  if (s.auto_tune && locked.length) {
    lockPill.style.display = "";
    lockPill.textContent = "LOCK " + locked.map((hz) => `${hz.toFixed(2)} Hz`).join(" + ");
  } else {
    lockPill.style.display = "none";
  }

  $("max-bands-val").textContent = `up to ${s.max_bands}`;
  document.querySelectorAll("[data-max-bands]").forEach((btn) => {
    btn.classList.toggle("active", parseInt(btn.dataset.maxBands, 10) === s.max_bands);
  });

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
  $("auto-btn").classList.toggle("active", s.auto_tune);
  $("denoise-btn").classList.toggle("active", s.denoise);
  $("face-btn").classList.toggle("active", s.face_mask);
  $("skin-btn").classList.toggle("active", s.face_mask && s.skin_only);
  $("flow-btn").classList.toggle("active", s.mode === "color" && s.track_motion);
  $("outline-btn").classList.toggle("active", s.face_mask && s.face_overlay);
  const parts = [];
  if (s.face_mask) parts.push(s.faces_detected ? `${s.faces_detected} face${s.faces_detected > 1 ? "s" : ""}` : "searching for face…");
  if (s.mode === "color" && s.track_motion) parts.push("optical-flow pixel tracking on");
  $("face-status").textContent = parts.length ? parts.join(" · ") : "Off";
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
  $("motion-levels-row").style.display = isColor ? "none" : "";
  $("color-level-row").style.display = isColor ? "" : "none";
  $("color-chroma-row").style.display = isColor ? "" : "none";
  $("motion-sigma-row").style.display = isColor ? "none" : "";

  const minDim = s.frame_size ? Math.min(s.frame_size[0], s.frame_size[1]) : 360;
  const autoLevels = Math.max(2, Math.floor(Math.log2(minDim / 16)) + 1);
  const effLevels = s.levels ?? autoLevels;
  const maxLevels = Math.max(2, Math.floor(Math.log2(minDim / 8)) + 1);
  $("levels").max = Math.min(8, maxLevels);
  $("levels").value = effLevels;
  const coarseMotionPx = Math.max(1, Math.round(minDim / (2 ** (effLevels - 1))));
  $("levels-val").textContent = `${effLevels} lvl (min ${coarseMotionPx}px)`;

  $("level").value = s.level;
  const coarseColorPx = Math.max(1, Math.round(minDim / (2 ** s.level)));
  $("level-val").textContent = `lvl ${s.level} (min ${coarseColorPx}px)`;

  $("res-val").textContent = s.frame_size ? `${s.frame_size[0]}×${s.frame_size[1]}` : `${s.max_width}px`;
  document.querySelectorAll("[data-width]").forEach((btn) => {
    btn.classList.toggle("active", parseInt(btn.dataset.width, 10) === s.max_width);
  });

  $("chroma").value = s.chroma_attenuation;
  $("chroma-val").textContent = s.chroma_attenuation;
  $("sigma").value = s.sigma;
  $("sigma-val").textContent = s.sigma;
  $("order").value = s.order;
  $("order-val").textContent = s.order;
  if (s.cameras && s.cameras.length) {
    const sel = $("cam-select");
    const key = s.cameras.map((c) => `${c.index}:${c.name}`).join("|");
    if (sel.dataset.key !== key) {
      sel.innerHTML = "";
      for (const c of s.cameras) {
        const opt = document.createElement("option");
        opt.value = c.index;
        opt.textContent = `[${c.index}] ${c.name}`;
        sel.appendChild(opt);
      }
      sel.dataset.key = key;
    }
    sel.style.display = "";
    sel.value = String(s.camera);
    $("cam-idx").style.display = "none";
    $("cam-apply").style.display = "none";
  } else {
    $("cam-select").style.display = "none";
    $("cam-idx").style.display = "";
    $("cam-apply").style.display = "";
    if (document.activeElement !== $("cam-idx")) $("cam-idx").value = s.camera;
  }

  $("roi-hint").textContent = s.face_mask
    ? (s.skin_only ? "Face + adaptive skin mask active (excluding eyes/mouth/background)." : "Face boundary mask active.")
    : (s.region
      ? `ROI: x=${s.region[0]}, y=${s.region[1]}, ${s.region[2]}×${s.region[3]} — double-click or Esc to clear.`
      : "Drag on video to magnify one region. Double-click or Esc to clear.");

  $("spec-status").textContent = locked.length
    ? `Auto-locked ${locked.map((hz) => `${hz.toFixed(2)} Hz`).join(" + ")} · SNR ${s.snr}×`
    : (s.auto_tune ? `Auto-tuning… SNR ${s.snr}×` : `Manual · ${bands.map(([a, b]) => `${a.toFixed(2)}–${b.toFixed(2)}`).join(", ")} Hz`);

  renderPeaks(s.peaks);
  showBanner(s.warning || s.error || "");
  drawRoiOverlay(drag || s.region);
  drawWaveform();
  drawSpectrogram();
}

function drawWaveform() {
  const canvas = $("wave");
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const dpr = window.devicePixelRatio || 1;
  const W = Math.round(rect.width * dpr);
  const H = Math.round(rect.height * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#07080d";
  ctx.fillRect(0, 0, W, H);

  const bands = state && state.bands && state.bands.length ? state.bands : (state ? [state.freq] : []);
  const locked = state && state.locked_peaks ? state.locked_peaks : [];
  const legend = $("wave-legend");
  legend.innerHTML = bands.map(([lo, hi], i) => {
    const color = TRACE_COLORS[i % TRACE_COLORS.length];
    const peak = locked[i];
    const label = peak
      ? `${peak.toFixed(2)} Hz (${Math.round(peak * 60)}/min)`
      : `${lo.toFixed(2)}–${hi.toFixed(2)} Hz`;
    return `<span class="wave-key"><span class="wave-swatch" style="background:${color}"></span>${label}</span>`;
  }).join("");

  // Subtle horizontal center line & vertical 1-second grid.
  const padY = Math.round(12 * dpr);
  const midY = H / 2;
  ctx.strokeStyle = "rgba(139, 149, 171, 0.22)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(W, midY);
  ctx.stroke();

  if (waveSamples.length < 2) return;
  const tEnd = waveSamples[waveSamples.length - 1].t;
  const windowSec = 10.0;
  const tStart = tEnd - windowSec;
  const tToX = (t) => ((t - tStart) / windowSec) * W;

  ctx.strokeStyle = "rgba(139, 149, 171, 0.12)";
  ctx.fillStyle = "#6b7280";
  ctx.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  for (let sec = Math.ceil(tStart); sec <= Math.floor(tEnd); sec += 2) {
    const x = tToX(sec);
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
    ctx.stroke();
    ctx.fillText(`-${Math.max(0, Math.round(tEnd - sec))}s`, x + 3 * dpr, H - 2 * dpr);
  }

  const numTraces = Math.max(1, ...waveSamples.slice(-10).map((s) => s.v.length));
  for (let ch = 0; ch < numTraces; ch++) {
    const pts = [];
    let peakAbs = 1e-6;
    for (const s of waveSamples) {
      if (s.t < tStart || ch >= s.v.length) continue;
      const val = s.v[ch];
      if (Math.abs(val) > peakAbs) peakAbs = Math.abs(val);
      pts.push([tToX(s.t), val]);
    }
    if (pts.length < 2) continue;
    const scale = (H / 2 - padY) / peakAbs;
    const color = TRACE_COLORS[ch % TRACE_COLORS.length];

    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(1.5, 1.8 * dpr);
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const x = pts[i][0];
      const y = midY - pts[i][1] * scale;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Mark local maxima (individual beats / cycles).
    ctx.fillStyle = color;
    for (let i = 1; i < pts.length - 1; i++) {
      const v = pts[i][1];
      if (v > peakAbs * 0.35 && v >= pts[i - 1][1] && v > pts[i + 1][1]) {
        ctx.beginPath();
        ctx.arc(pts[i][0], midY - v * scale, 2.5 * dpr, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}

function drawSpectrogram() {
  const canvas = $("spec");
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const dpr = window.devicePixelRatio || 1;
  const W = Math.round(rect.width * dpr);
  const H = Math.round(rect.height * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#07080d";
  ctx.fillRect(0, 0, W, H);

  const axisW = Math.round(48 * dpr);
  const barW = Math.round(56 * dpr);
  const plotX = axisW;
  const plotW = Math.max(20, W - axisW - barW - Math.round(6 * dpr));
  const [fMin, fMax] = specRange;
  const hzToY = (hz) => H * (1 - (hz - fMin) / (fMax - fMin || 1));

  // Waterfall heatmap.
  if (specCols.length) {
    const bins = specCols[0].length;
    const off = document.createElement("canvas");
    off.width = SPEC_MAX_COLS;
    off.height = bins;
    const octx = off.getContext("2d");
    const img = octx.createImageData(SPEC_MAX_COLS, bins);
    const px = img.data;
    const offset = SPEC_MAX_COLS - specCols.length;
    for (let c = 0; c < specCols.length; c++) {
      const col = specCols[c];
      const x = offset + c;
      for (let b = 0; b < bins; b++) {
        const y = bins - 1 - b;
        const v = col[b] & 255;
        const idx = (y * SPEC_MAX_COLS + x) * 4;
        px[idx] = PALETTE[v * 3];
        px[idx + 1] = PALETTE[v * 3 + 1];
        px[idx + 2] = PALETTE[v * 3 + 2];
        px[idx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, plotX, 0, plotW, H);

    // Instantaneous spectrum curve on the right strip.
    const latest = specCols[specCols.length - 1];
    const bx = plotX + plotW + Math.round(4 * dpr);
    ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = Math.max(1, dpr);
    ctx.beginPath();
    ctx.moveTo(bx, H);
    for (let b = 0; b < bins; b++) {
      const y = H * (1 - b / (bins - 1 || 1));
      const x = bx + (latest[b] / 255) * (barW - 4 * dpr);
      ctx.lineTo(x, y);
    }
    ctx.lineTo(bx, 0);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  // Active passband overlays (supports multiple simultaneous bands).
  const bandsToDraw = specDrag
    ? [specDrag]
    : (state && state.bands && state.bands.length ? state.bands : (state ? [state.freq] : []));
  for (const band of bandsToDraw) {
    const yHi = Math.max(0, Math.min(H, hzToY(band[1])));
    const yLo = Math.max(0, Math.min(H, hzToY(band[0])));
    ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
    ctx.fillRect(plotX, yHi, plotW, Math.max(2, yLo - yHi));
    ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
    ctx.lineWidth = Math.max(1, 1.5 * dpr);
    ctx.setLineDash([4 * dpr, 4 * dpr]);
    ctx.beginPath();
    ctx.moveTo(plotX, yHi); ctx.lineTo(plotX + plotW, yHi);
    ctx.moveTo(plotX, yLo); ctx.lineTo(plotX + plotW, yLo);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Locked frequency markers.
  const lockedLines = state && state.locked_peaks && state.locked_peaks.length
    ? state.locked_peaks
    : (state && state.locked_hz ? [state.locked_hz] : []);
  for (const hz of lockedLines) {
    const yL = hzToY(hz);
    if (yL >= 0 && yL <= H) {
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = Math.max(1, 1.5 * dpr);
      ctx.beginPath();
      ctx.moveTo(plotX, yL);
      ctx.lineTo(plotX + plotW, yL);
      ctx.stroke();
    }
  }

  // Frequency axis ticks.
  ctx.fillStyle = "#8b95ab";
  ctx.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const step = fMax - fMin > 6 ? 2 : 1;
  for (let hz = Math.ceil(fMin); hz <= Math.floor(fMax); hz += step) {
    const y = hzToY(hz);
    ctx.fillText(`${hz}Hz`, axisW - 6 * dpr, y);
    ctx.strokeStyle = "rgba(139, 149, 171, 0.18)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(plotX, y);
    ctx.lineTo(plotX + plotW, y);
    ctx.stroke();
  }
}

function bindSpectrogram() {
  const canvas = $("spec");
  const yToHz = (ev) => {
    const r = canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, 1 - (ev.clientY - r.top) / (r.height || 1)));
    return +(specRange[0] + frac * (specRange[1] - specRange[0])).toFixed(2);
  };
  let startHz = null;
  canvas.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    startHz = yToHz(e);
    specDrag = null;
  });
  window.addEventListener("mousemove", (e) => {
    if (startHz === null) return;
    const cur = yToHz(e);
    const lo = Math.min(startHz, cur);
    const hi = Math.max(startHz, cur);
    if (hi - lo >= 0.1) {
      specDrag = [lo, hi];
      drawSpectrogram();
    }
  });
  window.addEventListener("mouseup", () => {
    if (startHz === null) return;
    const s = startHz;
    startHz = null;
    if (specDrag) {
      const band = specDrag;
      specDrag = null;
      updateConfig({ freq: band, auto_tune: false }, true);
    } else {
      const half = Math.max(0.15, s * 0.2);
      const nyq = state && state.fps ? state.fps / 2 - 0.1 : 14.5;
      const lo = Math.max(0.05, +(s - half).toFixed(2));
      const hi = Math.min(nyq, +(s + half).toFixed(2));
      if (lo < hi) updateConfig({ freq: [lo, hi], auto_tune: false }, true);
    }
  });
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
    updateConfig({ freq: [lo, hi], auto_tune: false }, immediate);
  };
  $("freq-min").addEventListener("input", () => apply(true, false));
  $("freq-max").addEventListener("input", () => apply(true, false));
  $("freq-min-num").addEventListener("change", () => apply(false, true));
  $("freq-max-num").addEventListener("change", () => apply(false, true));
}

function bindControls() {
  bindFreq();
  bindSpectrogram();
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
  $("auto-btn").addEventListener("click", () => state && updateConfig({ auto_tune: !state.auto_tune }, true));
  $("denoise-btn").addEventListener("click", () => state && updateConfig({ denoise: !state.denoise }, true));
  document.querySelectorAll("[data-max-bands]").forEach((btn) => {
    btn.addEventListener("click", () => {
      updateConfig({ max_bands: parseInt(btn.dataset.maxBands, 10) }, true);
    });
  });
  $("face-btn").addEventListener("click", () => {
    if (!state) return;
    specCols = [];
    specSeq = 0;
    waveSamples = [];
    waveSeq = 0;
    updateConfig({ face_mask: !state.face_mask }, true);
  });
  $("skin-btn").addEventListener("click", () => {
    if (!state) return;
    specCols = [];
    specSeq = 0;
    waveSamples = [];
    waveSeq = 0;
    updateConfig({ face_mask: true, skin_only: !state.skin_only }, true);
  });
  $("flow-btn").addEventListener("click", () => {
    if (!state) return;
    const enable = !(state.mode === "color" && state.track_motion);
    updateConfig(enable ? { mode: "color", track_motion: true } : { track_motion: false }, true);
  });
  $("outline-btn").addEventListener("click", () => {
    if (!state) return;
    updateConfig({ face_mask: true, face_overlay: !state.face_overlay }, true);
  });
  $("side-btn").addEventListener("click", () => state && updateConfig({ side_by_side: !state.side_by_side }, true));
  $("stab-btn").addEventListener("click", () => state && updateConfig({ stabilize: !state.stabilize }, true));
  $("pause-btn").addEventListener("click", () => state && updateConfig({ paused: !state.paused }, true));
  $("clear-roi-btn").addEventListener("click", () => updateConfig({ region: null }, true));

  $("levels").addEventListener("input", () => {
    const v = parseInt($("levels").value, 10);
    $("levels-val").textContent = `${v} lvl`;
    updateConfig({ levels: v });
  });
  $("level").addEventListener("input", () => {
    const v = parseInt($("level").value, 10);
    $("level-val").textContent = `lvl ${v}`;
    updateConfig({ level: v });
  });
  document.querySelectorAll("[data-width]").forEach((btn) => {
    btn.addEventListener("click", () => {
      updateConfig({ max_width: parseInt(btn.dataset.width, 10), region: null }, true);
    });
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
  $("cam-select").addEventListener("change", () => {
    const idx = parseInt($("cam-select").value, 10);
    if (Number.isFinite(idx) && idx >= 0) {
      specCols = [];
      specSeq = 0;
      updateConfig({ camera: idx }, true);
    }
  });
  $("cam-apply").addEventListener("click", () => {
    const idx = parseInt($("cam-idx").value, 10);
    if (Number.isFinite(idx) && idx >= 0) {
      specCols = [];
      specSeq = 0;
      updateConfig({ camera: idx }, true);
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
    else if (e.key === "f" || e.key === "F") $("face-btn").click();
    else if (e.key === "t" || e.key === "T") $("flow-btn").click();
    else if (e.key === "s" || e.key === "S") $("side-btn").click();
    else if (e.key === "a" || e.key === "A") $("auto-btn").click();
    else if (e.key === "d" || e.key === "D") $("denoise-btn").click();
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
      specCols = [];
      specSeq = 0;
      updateConfig({ region: box, face_mask: false }, true);
    }
  });
  stage.addEventListener("dblclick", () => {
    specCols = [];
    specSeq = 0;
    updateConfig({ region: null }, true);
  });
  window.addEventListener("resize", () => {
    if (state) drawRoiOverlay(drag || state.region);
    drawWaveform();
    drawSpectrogram();
  });
}

async function poll() {
  try {
    const [st, sp] = await Promise.all([
      api("/api/state"),
      api(`/api/spectrum?since=${specSeq}&wave_since=${waveSeq}`),
    ]);
    specRange = [sp.freq_min, sp.freq_max];
    if (sp.columns && sp.columns.length) {
      for (const col of sp.columns) specCols.push(col);
      if (specCols.length > SPEC_MAX_COLS) {
        specCols = specCols.slice(specCols.length - SPEC_MAX_COLS);
      }
      specSeq = sp.seq;
    }
    if (sp.waveform && sp.waveform.length) {
      for (const sample of sp.waveform) waveSamples.push(sample);
      if (waveSamples.length > WAVE_MAX_SAMPLES) {
        waveSamples = waveSamples.slice(waveSamples.length - WAVE_MAX_SAMPLES);
      }
      waveSeq = sp.wave_seq;
    }
    render(st);
  } catch (_) {
    $("closed").classList.add("show");
    return;
  }
  setTimeout(poll, 160);
}

bindControls();
bindRoiDrag();
poll();
</script>
</body>
</html>
"""
