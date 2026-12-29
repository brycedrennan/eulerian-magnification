"""Single-page browser UI for live webcam magnification (zero external dependencies)."""

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Eulerian Magnification — Live</title>
<style>
  :root {
    --bg: #0b0d12;
    --panel: #141821;
    --panel-2: #1c2230;
    --border: #283144;
    --text: #e8edf7;
    --muted: #8b95ab;
    --accent: #38bdf8;
    --accent-dim: rgba(56, 189, 248, 0.16);
    --pulse: #fb7185;
    --breath: #34d399;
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
  .pill.rec { color: #fff; background: var(--danger); border-color: var(--danger); animation: pulse 1.2s infinite; }
  @keyframes pulse { 50% { opacity: 0.65; } }
  .hud { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 316px;
    gap: 16px;
    padding: 14px 16px 18px;
    max-width: 1520px;
    width: 100%;
    margin: 0 auto;
    align-items: start;
  }
  @media (max-width: 920px) {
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
    max-height: calc(100vh - 380px);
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
  /* Hero live readout HUD */
  .hero-hud {
    position: absolute;
    top: 12px;
    left: 12px;
    padding: 10px 14px;
    border-radius: 10px;
    background: rgba(11, 13, 18, 0.72);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    pointer-events: none;
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 148px;
  }
  .hero-metrics {
    display: flex;
    align-items: baseline;
    gap: 16px;
  }
  .hero-metric {
    display: flex;
    align-items: baseline;
    gap: 6px;
  }
  .hero-val {
    font: 700 32px/1 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.03em;
    color: #fff;
  }
  .hero-val.pulse { color: var(--pulse); }
  .hero-val.breath { color: var(--breath); }
  .hero-unit {
    font: 600 11px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .beat-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--accent);
    align-self: center;
    opacity: 0.45;
    transform: scale(0.88);
    transition: transform 0.12s ease-out, opacity 0.12s ease-out, box-shadow 0.12s ease-out;
  }
  .beat-dot.pulse { background: var(--pulse); }
  .beat-dot.breath { background: var(--breath); }
  .beat-dot.flash {
    opacity: 1;
    transform: scale(1.38);
    box-shadow: 0 0 12px currentColor;
  }
  .hero-sub {
    display: flex;
    align-items: center;
    gap: 7px;
    font: 11px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--muted);
  }
  .hero-sub.warn { color: #fbbf24; }
  .hero-sub.ok { color: #86efac; }
  .snr-bars {
    display: inline-flex;
    align-items: flex-end;
    gap: 2px;
    height: 10px;
  }
  .snr-bars span {
    width: 3px;
    border-radius: 1px;
    background: rgba(139, 149, 171, 0.28);
  }
  .snr-bars span:nth-child(1) { height: 4px; }
  .snr-bars span:nth-child(2) { height: 7px; }
  .snr-bars span:nth-child(3) { height: 10px; }
  .snr-bars.s1 span:nth-child(1) { background: var(--warn); }
  .snr-bars.s2 span:nth-child(1), .snr-bars.s2 span:nth-child(2) { background: var(--warn); }
  .snr-bars.s3 span { background: var(--ok); }
  /* Draggable split-screen wipe curtain */
  .split-line {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: rgba(255, 255, 255, 0.9);
    box-shadow: 0 0 8px rgba(0, 0, 0, 0.8);
    display: none;
    pointer-events: none;
    z-index: 5;
  }
  .split-handle {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: rgba(15, 19, 28, 0.9);
    border: 2px solid #fff;
    color: #fff;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
    letter-spacing: -1px;
    cursor: ew-resize;
    pointer-events: auto;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.65);
  }
  .split-tag {
    position: absolute;
    bottom: 10px;
    padding: 3px 7px;
    border-radius: 5px;
    background: rgba(11, 13, 18, 0.72);
    font: 600 10px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
    letter-spacing: 0.08em;
    color: #e2e8f0;
    pointer-events: none;
    display: none;
    z-index: 4;
  }
  .split-tag.left { left: 10px; }
  .split-tag.right { right: 10px; }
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
    height: 118px;
    border-radius: 6px;
    background: #07080d;
    border: 1px solid var(--border);
  }
  .wave-legend {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    font: 11px ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--muted);
  }
  .wave-key { display: inline-flex; align-items: center; gap: 5px; }
  .wave-swatch { width: 10px; height: 3px; border-radius: 2px; display: inline-block; }
  #spec {
    display: block;
    width: 100%;
    height: 132px;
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
  .mode-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }
  .mode-btn {
    padding: 8px 10px;
    text-align: left;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .mode-btn strong { font-size: 13px; font-weight: 600; }
  .mode-btn small { font-size: 11px; color: var(--muted); }
  .mode-btn.active small { color: rgba(255, 255, 255, 0.78); }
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
  .slider-row { display: grid; grid-template-columns: 1fr 64px; gap: 8px; align-items: center; }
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
    font-weight: 500;
    color: var(--muted);
    user-select: none;
  }
  summary:hover { color: var(--text); }
  .adv { display: flex; flex-direction: column; gap: 11px; margin-top: 12px; }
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
  /* Idle camera & Reolink source picker */
  .picker {
    width: 100%;
    max-width: 720px;
    padding: 22px 24px;
    display: flex;
    flex-direction: column;
    gap: 16px;
    cursor: default;
    user-select: text;
  }
  .picker h2 {
    margin: 0;
    font-size: 17px;
    font-weight: 600;
    letter-spacing: -0.01em;
  }
  .picker-sub { margin: 2px 0 0; font-size: 12px; color: var(--muted); }
  .picker-group {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .picker-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    align-items: center;
  }
  .picker-input {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 9px;
    font: 13px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    flex: 1 1 140px;
    min-width: 110px;
  }
  .picker-input.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
  .cam-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 8px;
  }
  .cam-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    text-align: left;
  }
  .cam-card.clickable { cursor: pointer; transition: border-color 0.12s, background 0.12s; }
  .cam-card.clickable:hover { border-color: var(--accent); background: rgba(56, 189, 248, 0.08); }
  .cam-card.offline { opacity: 0.45; }
  .cam-card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-weight: 600;
    font-size: 13px;
  }
  .cam-meta {
    font: 11px ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--muted);
  }
  .cam-actions { display: flex; gap: 6px; margin-top: 2px; }
  .cam-actions button { padding: 4px 8px; font-size: 12px; }
  .dot-online { width: 7px; height: 7px; border-radius: 50%; background: var(--ok); display: inline-block; }
  .dot-offline { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); display: inline-block; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Eulerian Magnification</span>
    <span class="pill live" id="fps-pill">idle</span>
    <span class="pill" id="band-pill">--</span>
    <span class="pill rec" id="rec-pill" style="display:none">REC</span>
  </div>
  <div class="hud">
    <label class="mono" style="display:flex;align-items:center;gap:6px">
      Camera
      <select id="cam-select" style="display:none;background:var(--panel-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 6px;font:12px inherit"></select>
      <input id="cam-idx" type="number" min="0" max="16" step="1" style="width:54px">
      <button id="cam-apply">Switch</button>
    </label>
    <button id="stop-cam-btn" style="display:none" title="Disconnect camera and return to source picker">Stop camera</button>
    <button id="stream-toggle" title="Connect to an RTSP / Reolink IP camera URL">RTSP…</button>
    <span id="stream-box" style="display:none;align-items:center;gap:6px">
      <input id="stream-url" type="text" placeholder="rtsp://admin:pass@192.168.1.x:554/h264Preview_01_main" style="width:290px;background:var(--panel-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 8px;font:12px ui-monospace, SFMono-Regular, Menlo, monospace">
      <button id="stream-connect">Connect</button>
    </span>
    <button id="record-btn" class="danger">Record</button>
    <button id="quit-btn">Quit</button>
  </div>
</header>

<main>
  <div class="stage-wrap">
    <div id="banner" class="banner"></div>
    <div id="stage" class="stage">
      <div id="picker" class="picker" style="display:none">
        <div>
          <h2>Select a camera to start</h2>
          <p class="picker-sub">No camera is running yet. Pick a local webcam, discover your Reolink NVR cameras by name, or paste an RTSP URL.</p>
        </div>

        <div class="picker-group">
          <div class="section-title" style="margin:0">Reolink NVR / IP Camera</div>
          <div class="picker-row">
            <input id="reolink-host" class="picker-input mono" type="text" placeholder="NVR IP or URL (e.g. 192.168.61.23)">
            <input id="reolink-user" class="picker-input" type="text" value="admin" placeholder="Username" style="max-width:120px">
            <input id="reolink-pass" class="picker-input" type="password" placeholder="Password" style="max-width:150px">
            <button id="reolink-find">Find cameras</button>
          </div>
          <div id="reolink-status" class="mono"></div>
          <div id="reolink-list" class="cam-grid"></div>
        </div>

        <div class="picker-group">
          <div class="section-title" style="margin:0">Local Cameras</div>
          <div id="local-cam-list" class="cam-grid"></div>
        </div>

        <div class="picker-group">
          <div class="section-title" style="margin:0">Direct RTSP / Video Stream</div>
          <div class="picker-row">
            <input id="picker-rtsp" class="picker-input mono" type="text" placeholder="rtsp://admin:pass@192.168.1.x:554/h264Preview_01_main">
            <button id="picker-rtsp-go">Connect</button>
          </div>
        </div>
      </div>

      <img id="feed" src="" alt="Live camera stream" draggable="false" style="display:none">
      <div id="hero-hud" class="hero-hud" style="display:none">
        <div id="hero-metrics" class="hero-metrics">
          <div class="hero-metric">
            <span id="beat-dot" class="beat-dot"></span>
            <span id="hero-val" class="hero-val">--</span>
            <span id="hero-unit" class="hero-unit">Hz</span>
          </div>
          <div id="hero-metric-2" class="hero-metric" style="display:none">
            <span id="hero-val-2" class="hero-val breath">--</span>
            <span class="hero-unit">br/min</span>
          </div>
        </div>
        <div id="hero-sub" class="hero-sub">
          <span id="snr-bars" class="snr-bars"><span></span><span></span><span></span></span>
          <span id="hero-coach">Collecting signal…</span>
        </div>
      </div>
      <div id="split-line" class="split-line">
        <div id="split-handle" class="split-handle" title="Drag to compare raw vs magnified">◀▶</div>
      </div>
      <span id="split-tag-left" class="split-tag left">RAW</span>
      <span id="split-tag-right" class="split-tag right">MAGNIFIED</span>
      <div id="roi-box" class="roi-box"></div>
      <div id="roi-box-2" class="roi-box"></div>
    </div>
    <div class="hint">
      <span id="roi-hint">Drag on video to magnify one region. Double-click or Esc to clear.</span>
      <span>Keys: Space pause · X x-ray · W wipe · Z zoom · F face · B baby · T flow · R rec</span>
    </div>

    <div class="spec-card">
      <div class="spec-head">
        <span class="spec-title" id="wave-title">Signal over time</span>
        <div id="wave-legend" class="wave-legend"></div>
      </div>
      <canvas id="wave"></canvas>
    </div>

    <div class="spec-card">
      <div class="spec-head">
        <span class="spec-title">Live Spectrogram (click or drag to pick band)</span>
        <span class="mono" id="spec-status">collecting window…</span>
      </div>
      <canvas id="spec"></canvas>
      <div id="peaks" class="peak-strip">
        <span class="mono">Hold still ~3s to lock onto a rhythm</span>
      </div>
    </div>
  </div>

  <aside class="panel">
    <div>
      <div class="section-title">Mode</div>
      <div class="mode-grid" id="presets">
        <button class="mode-btn" data-preset="pulse"><strong>Pulse</strong><small>Face color + flow</small></button>
        <button class="mode-btn" data-preset="breathing"><strong>Breathing</strong><small>Chest motion</small></button>
        <button class="mode-btn" data-preset="vibration"><strong>Vibration</strong><small>0.8–8 Hz motion</small></button>
        <button class="mode-btn" data-preset="vitals"><strong>Vitals</strong><small>Pulse + breath</small></button>
        <button class="mode-btn" data-preset="baby-breathing" style="grid-column:1 / -1"><strong>Baby Monitor</strong><small>Crib detection + breathing lock + native zoom</small></button>
      </div>
    </div>

    <div>
      <div class="section-title">View</div>
      <div class="toggles">
        <button id="xray-btn" class="toggle-btn" title="Glow per-pixel rhythm energy">X-Ray</button>
        <button id="split-btn" class="toggle-btn" title="Draggable before/after wipe">Split wipe</button>
        <button id="zoom-btn" class="toggle-btn" title="Crop ROI/baby from native 4K/2K sensor resolution">Native zoom</button>
        <button id="side-btn" class="toggle-btn">Side-by-side</button>
        <button id="pause-btn" class="toggle-btn">Pause</button>
        <button id="clear-roi-btn" class="toggle-btn">Clear ROI</button>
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
      <div class="section-title">Tracking &amp; signal</div>
      <div class="toggles">
        <button id="auto-btn" class="toggle-btn">Auto-tune Hz</button>
        <button id="denoise-btn" class="toggle-btn">Denoise</button>
        <button id="face-btn" class="toggle-btn">Face mask</button>
        <button id="baby-btn" class="toggle-btn" title="Detect baby in crib + lock breathing chest spot">Baby detect</button>
        <button id="flow-btn" class="toggle-btn" title="Advect color filter along dense optical flow">Flow track</button>
        <button id="outline-btn" class="toggle-btn">Show outline</button>
      </div>
      <div class="mono" id="face-status" style="margin-top:6px"></div>
    </div>

    <details id="tune-drawer">
      <summary>Tune (frequencies, pyramid, resolution)</summary>
      <div class="adv">
        <div class="segmented">
          <button id="mode-motion" data-mode="motion">Motion</button>
          <button id="mode-color" data-mode="color">Color</button>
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
          <div class="field-head"><span>Max honed frequencies</span><span class="mono" id="max-bands-val"></span></div>
          <div class="btn-row" id="max-bands-btns">
            <button data-max-bands="1">1</button>
            <button data-max-bands="2">2</button>
            <button data-max-bands="3">3</button>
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

        <div class="toggles">
          <button id="skin-btn" class="toggle-btn">Skin only</button>
          <button id="stab-btn" class="toggle-btn">Stabilize</button>
        </div>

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
let splitDragPos = null;
let sendTimer = null;
let lastPeakTime = -1;
let beatTimer = null;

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

// 256-entry inferno-like RGB palette for waterfall rendering.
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

function flashBeat() {
  const dot = $("beat-dot");
  dot.classList.add("flash");
  clearTimeout(beatTimer);
  beatTimer = setTimeout(() => dot.classList.remove("flash"), 170);
}

function renderHero(s) {
  const valEl = $("hero-val");
  const unitEl = $("hero-unit");
  const dotEl = $("beat-dot");
  const m2 = $("hero-metric-2");
  const val2 = $("hero-val-2");
  const sub = $("hero-sub");
  const coach = $("hero-coach");
  const bars = $("snr-bars");

  const isPulse = s.vitals || s.active_preset === "pulse" || (s.mode === "color" && s.face_mask);
  const isBreath = !s.vitals && (s.active_preset === "breathing" || s.active_preset === "baby-breathing");
  const hz = s.locked_hz ?? (s.peaks && s.peaks.length ? s.peaks[0].hz : null);

  valEl.className = "hero-val" + (isPulse ? " pulse" : (isBreath ? " breath" : ""));
  dotEl.className = "beat-dot" + (dotEl.classList.contains("flash") ? " flash" : "")
    + (isPulse ? " pulse" : (isBreath ? " breath" : ""));

  if (s.vitals) {
    valEl.textContent = hz ? `${Math.round(hz * 60)}` : "--";
    unitEl.textContent = "BPM";
    m2.style.display = "";
    val2.textContent = s.breath_hz ? `${Math.round(s.breath_hz * 60)}` : "--";
  } else {
    m2.style.display = "none";
    if (isPulse) {
      valEl.textContent = hz ? `${Math.round(hz * 60)}` : "--";
      unitEl.textContent = "BPM";
    } else if (isBreath) {
      valEl.textContent = hz ? `${Math.round(hz * 60)}` : "--";
      unitEl.textContent = "br/min";
    } else {
      valEl.textContent = hz ? hz.toFixed(2) : "--";
      unitEl.textContent = "Hz";
    }
  }

  const snr = s.snr || 0;
  bars.className = "snr-bars" + (snr >= 7 ? " s3" : (snr >= 3.5 ? " s2" : (snr >= 1.8 ? " s1" : "")));

  let text = "";
  let cls = "hero-sub";
  if (s.motion_artifact) {
    text = "Hold still ~2s";
    cls = "hero-sub warn";
  } else if (s.face_mask && !s.faces_detected) {
    text = "Face the camera";
    cls = "hero-sub warn";
  } else if (s.baby_track && !s.baby_detected && !s.breathing_spot_locked) {
    text = "Scanning crib for baby / breathing…";
  } else if (s.warning && s.warning.toLowerCase().includes("dark")) {
    text = "More light helps";
    cls = "hero-sub warn";
  } else if (s.locked_hz) {
    const zTxt = s.zoom_factor && s.zoom_factor > 1.1 ? ` · ${s.zoom_factor}× zoom` : "";
    text = (snr >= 7 ? `Locked · SNR ${snr}×` : `Fair lock · SNR ${snr}×`) + zTxt;
    cls = snr >= 7 ? "hero-sub ok" : "hero-sub";
  } else if (s.auto_tune) {
    text = "Locking onto rhythm…";
  } else {
    text = `Manual · ${s.freq[0].toFixed(2)}–${s.freq[1].toFixed(2)} Hz`;
  }
  sub.className = cls;
  coach.textContent = text;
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

function connectCameraSource(source) {
  specCols = [];
  specSeq = 0;
  waveSamples = [];
  waveSeq = 0;
  updateConfig({ camera: source }, true);
}

function renderPicker(s) {
  const picker = $("picker");
  const feed = $("feed");
  const hud = $("hero-hud");
  const stopBtn = $("stop-cam-btn");
  const active = Boolean(s.camera_active);

  picker.style.display = active ? "none" : "flex";
  feed.style.display = active ? "block" : "none";
  hud.style.display = active ? "flex" : "none";
  stopBtn.style.display = active ? "" : "none";
  $("stage").style.cursor = active ? "crosshair" : "default";

  if (active && !feed.dataset.streaming) {
    feed.src = "/stream?t=" + Date.now();
    feed.dataset.streaming = "1";
  } else if (!active && feed.dataset.streaming) {
    feed.src = "";
    delete feed.dataset.streaming;
  }

  // Local camera buttons inside picker.
  const localBox = $("local-cam-list");
  const cams = s.cameras && s.cameras.length
    ? s.cameras
    : [{ index: 0, name: "Default camera (index 0)" }, { index: 1, name: "Camera 1" }];
  const lKey = cams.map((c) => `${c.index}:${c.name}`).join("|");
  if (localBox.dataset.key !== lKey) {
    localBox.innerHTML = "";
    for (const c of cams) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "cam-card clickable";
      const head = document.createElement("div");
      head.className = "cam-card-head";
      const title = document.createElement("span");
      title.textContent = String(c.name);
      const idx = document.createElement("span");
      idx.className = "cam-meta";
      idx.textContent = `#${c.index}`;
      head.append(title, idx);
      card.appendChild(head);
      card.addEventListener("click", () => connectCameraSource(c.index));
      localBox.appendChild(card);
    }
    localBox.dataset.key = lKey;
  }

  // Discovered Reolink cameras inside picker.
  const rBox = $("reolink-list");
  const rList = s.reolink_channels || [];
  const rKey = JSON.stringify(rList) + "|" + String(s.reolink_rtsp_enabled);
  if (rBox.dataset.key !== rKey) {
    rBox.innerHTML = "";
    for (const ch of rList) {
      const card = document.createElement("div");
      card.className = "cam-card" + (ch.online ? "" : " offline");
      const metaParts = [`Ch ${ch.channel_num}`];
      if (ch.model) metaParts.push(ch.model);
      if (ch.resolution) metaParts.push(ch.resolution);
      if (ch.fps) metaParts.push(`${ch.fps}fps`);
      if (ch.codec) metaParts.push(ch.codec.toUpperCase());

      const head = document.createElement("div");
      head.className = "cam-card-head";
      const title = document.createElement("span");
      title.textContent = ch.name;
      const dot = document.createElement("span");
      dot.className = ch.online ? "dot-online" : "dot-offline";
      dot.title = ch.online ? "Online" : "Offline";
      head.append(title, dot);

      const meta = document.createElement("div");
      meta.className = "cam-meta";
      meta.textContent = metaParts.join(" · ");

      card.append(head, meta);
      if (ch.online) {
        const actions = document.createElement("div");
        actions.className = "cam-actions";
        const mainBtn = document.createElement("button");
        mainBtn.type = "button";
        mainBtn.className = "active";
        mainBtn.textContent = "Connect (Main)";
        mainBtn.addEventListener("click", () => connectCameraSource(ch.main_id));
        const subBtn = document.createElement("button");
        subBtn.type = "button";
        subBtn.textContent = "Sub";
        subBtn.title = "Lower-resolution fluent stream";
        subBtn.addEventListener("click", () => connectCameraSource(ch.sub_id));
        actions.append(mainBtn, subBtn);
        card.append(actions);
      }
      rBox.appendChild(card);
    }
    rBox.dataset.key = rKey;
  }
}

function render(s) {
  state = s;
  const nyq = s.fps ? Math.max(1, +(s.fps / 2 - 0.1).toFixed(2)) : 14.5;
  const bands = s.bands && s.bands.length ? s.bands : [s.freq];
  $("fps-pill").textContent = !s.camera_active
    ? "idle"
    : (s.fps ? `${s.fps.toFixed(1)} fps` : "connecting…");
  $("band-pill").textContent = s.vitals
    ? `vitals · pulse + breath`
    : (bands.length > 1
      ? `${s.mode} · ${bands.length} bands · ${s.amplification}×`
      : `${s.mode} · ${s.freq[0].toFixed(2)}–${s.freq[1].toFixed(2)} Hz · ${s.amplification}×`);

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.preset === s.active_preset);
  });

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
  $("baby-btn").classList.toggle("active", s.baby_track);
  $("skin-btn").classList.toggle("active", s.face_mask && s.skin_only);
  $("flow-btn").classList.toggle("active", s.mode === "color" && s.track_motion);
  $("outline-btn").classList.toggle("active", (s.face_mask || s.baby_track) && s.face_overlay);
  $("xray-btn").classList.toggle("active", s.xray);
  $("split-btn").classList.toggle("active", s.split_pos !== null);
  $("zoom-btn").classList.toggle("active", s.zoom_roi);
  $("side-btn").classList.toggle("active", s.side_by_side);
  $("stab-btn").classList.toggle("active", s.stabilize);
  $("pause-btn").classList.toggle("active", s.paused);
  $("pause-btn").textContent = s.paused ? "Resume" : "Pause";

  const parts = [];
  if (s.face_mask) parts.push(s.faces_detected ? `${s.faces_detected} face${s.faces_detected > 1 ? "s" : ""}` : "searching for face…");
  if (s.baby_track) {
    if (s.baby_detected && s.breathing_spot_locked) parts.push("baby + chest locked");
    else if (s.breathing_spot_locked) parts.push("breathing spot locked");
    else if (s.baby_detected) parts.push("baby found · locking breath…");
    else parts.push("scanning crib…");
  }
  if (s.zoom_factor && s.zoom_factor > 1.1) parts.push(`${s.zoom_factor}× native zoom`);
  if (s.mode === "color" && s.track_motion) parts.push("POS + flow tracking");
  if (s.vitals) parts.push("dual pulse + breath");
  $("face-status").textContent = parts.length ? parts.join(" · ") : "Whole-frame tracking";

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

  const isStream = typeof s.camera === "string";
  $("stream-toggle").classList.toggle("active", isStream);
  $("stream-toggle").textContent = isStream ? (s.camera_label || "RTSP ●") : "RTSP…";
  if (isStream) $("stream-toggle").title = s.camera;

  const rOnline = (s.reolink_channels || []).filter((c) => c.online);
  if ((s.cameras && s.cameras.length) || rOnline.length) {
    const sel = $("cam-select");
    const key = (s.cameras || []).map((c) => `${c.index}:${c.name}`).join("|")
      + "|r:" + rOnline.map((c) => `${c.main_id}:${c.name}`).join("|")
      + (isStream ? `|stream:${s.camera}:${s.camera_id || ""}:${s.camera_label || ""}` : "")
      + (s.camera === null ? "|none" : "");
    if (sel.dataset.key !== key) {
      sel.innerHTML = "";
      const noneOpt = document.createElement("option");
      noneOpt.value = "__none__";
      noneOpt.textContent = "— Select camera —";
      sel.appendChild(noneOpt);
      for (const c of (s.cameras || [])) {
        const opt = document.createElement("option");
        opt.value = String(c.index);
        opt.textContent = `[${c.index}] ${c.name}`;
        sel.appendChild(opt);
      }
      for (const ch of rOnline) {
        const opt = document.createElement("option");
        opt.value = ch.main_id;
        opt.textContent = `Reolink Ch ${ch.channel_num} · ${ch.name}`;
        sel.appendChild(opt);
      }
      if (isStream && !rOnline.some((ch) => ch.main_id === s.camera_id)) {
        const opt = document.createElement("option");
        opt.value = "__stream__";
        opt.textContent = s.camera_label || (s.camera.length > 36 ? s.camera.slice(0, 35) + "…" : s.camera);
        sel.appendChild(opt);
      }
      sel.dataset.key = key;
    }
    sel.style.display = "";
    if (s.camera === null) {
      sel.value = "__none__";
    } else if (isStream) {
      const matched = rOnline.find((ch) => ch.main_id === s.camera_id);
      sel.value = matched ? matched.main_id : "__stream__";
    } else {
      sel.value = String(s.camera);
    }
    $("cam-idx").style.display = "none";
    $("cam-apply").style.display = "none";
  } else {
    $("cam-select").style.display = "none";
    $("cam-idx").style.display = "";
    $("cam-apply").style.display = "";
    if (!isStream && s.camera !== null && document.activeElement !== $("cam-idx")) $("cam-idx").value = s.camera;
  }

  renderPicker(s);

  $("roi-hint").textContent = s.split_pos !== null
    ? "Drag the center handle left/right to wipe between Raw and Magnified."
    : (s.face_mask
      ? (s.skin_only ? "Face + adaptive skin mask active (excluding eyes, mouth, background)." : "Face boundary mask active.")
      : (s.baby_track
        ? "Baby Monitor tracking active — drag on video to switch to a manual region, or press Esc to unzoom."
        : (s.region
          ? `ROI: x=${s.region[0]}, y=${s.region[1]}, ${s.region[2]}×${s.region[3]} — double-click or Esc to clear.`
          : "Drag on video to magnify one region. Double-click or Esc to clear.")));

  const locked = s.locked_peaks && s.locked_peaks.length ? s.locked_peaks : (s.locked_hz ? [s.locked_hz] : []);
  $("spec-status").textContent = locked.length
    ? `Locked ${locked.map((hz) => `${hz.toFixed(2)} Hz`).join(" + ")} · SNR ${s.snr}×`
    : (s.auto_tune ? `Auto-tuning… SNR ${s.snr}×` : `Manual · ${bands.map(([a, b]) => `${a.toFixed(2)}–${b.toFixed(2)}`).join(", ")} Hz`);

  renderHero(s);
  renderPeaks(s.peaks);
  showBanner(s.warning || s.error || "");
  drawRoiOverlay(drag || s.region);
  drawSplitOverlay();
  drawWaveform();
  drawSpectrogram();
}

function drawSplitOverlay() {
  const line = $("split-line");
  const tagL = $("split-tag-left");
  const tagR = $("split-tag-right");
  const m = imgRect();
  const pos = splitDragPos !== null ? splitDragPos : (state ? state.split_pos : null);
  if (pos === null || !m || (state && state.side_by_side)) {
    line.style.display = "none";
    tagL.style.display = "none";
    tagR.style.display = "none";
    return;
  }
  const x = m.ox + pos * m.drawW;
  line.style.display = "block";
  line.style.left = `${x}px`;
  line.style.top = `${m.oy}px`;
  line.style.height = `${m.drawH}px`;
  tagL.style.display = "block";
  tagR.style.display = "block";
  tagR.textContent = state && state.xray ? "X-RAY" : "MAGNIFIED";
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

  const isVitals = Boolean(state && state.vitals);
  const bands = state && state.bands && state.bands.length ? state.bands : (state ? [state.freq] : []);
  const locked = state && state.locked_peaks ? state.locked_peaks : [];
  $("wave-title").textContent = isVitals ? "Live Vitals (pulse + breathing)" : "Signal over time (filtered bands)";

  const legend = $("wave-legend");
  if (isVitals) {
    const pTxt = state.locked_hz ? `Pulse ${Math.round(state.locked_hz * 60)} BPM` : "Pulse";
    const bTxt = state.breath_hz ? `Breathing ${Math.round(state.breath_hz * 60)} br/min` : "Breathing";
    legend.innerHTML =
      `<span class="wave-key"><span class="wave-swatch" style="background:#fb7185"></span>${pTxt}</span>` +
      `<span class="wave-key"><span class="wave-swatch" style="background:#34d399"></span>${bTxt}</span>`;
  } else {
    legend.innerHTML = bands.map(([lo, hi], i) => {
      const color = (state && state.mode === "color" && state.face_mask && i === 0)
        ? "#fb7185"
        : TRACE_COLORS[i % TRACE_COLORS.length];
      const peak = locked[i];
      const label = peak
        ? `${peak.toFixed(2)} Hz (${Math.round(peak * 60)}/min)`
        : `${lo.toFixed(2)}–${hi.toFixed(2)} Hz`;
      return `<span class="wave-key"><span class="wave-swatch" style="background:${color}"></span>${label}</span>`;
    }).join("");
  }

  if (waveSamples.length < 2) return;
  const tEnd = waveSamples[waveSamples.length - 1].t;
  const windowSec = 10.0;
  const tStart = tEnd - windowSec;
  const tToX = (t) => ((t - tStart) / windowSec) * W;

  // Vertical 2-second grid.
  ctx.strokeStyle = "rgba(139, 149, 171, 0.12)";
  ctx.fillStyle = "#6b7280";
  ctx.lineWidth = 1;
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

  const numTraces = isVitals ? 2 : Math.max(1, ...waveSamples.slice(-10).map((s) => s.v.length));
  if (isVitals) {
    // Lane divider between pulse (top) and breathing (bottom).
    ctx.strokeStyle = "rgba(139, 149, 171, 0.25)";
    ctx.beginPath();
    ctx.moveTo(0, H / 2);
    ctx.lineTo(W, H / 2);
    ctx.stroke();
  } else {
    ctx.strokeStyle = "rgba(139, 149, 171, 0.2)";
    ctx.beginPath();
    ctx.moveTo(0, H / 2);
    ctx.lineTo(W, H / 2);
    ctx.stroke();
  }

  for (let ch = 0; ch < numTraces; ch++) {
    const pts = [];
    let cleanPeak = 0;
    let anyPeak = 1e-6;
    for (const s of waveSamples) {
      if (s.t < tStart || ch >= s.v.length) continue;
      const val = s.v[ch];
      const artifact = Boolean(s.m);
      if (Math.abs(val) > anyPeak) anyPeak = Math.abs(val);
      if (!artifact && Math.abs(val) > cleanPeak) cleanPeak = Math.abs(val);
      pts.push([tToX(s.t), val, artifact, s.t]);
    }
    if (pts.length < 2) continue;

    const peakAbs = cleanPeak > 1e-6 ? cleanPeak : anyPeak;
    const laneTop = isVitals ? (ch === 0 ? 0 : H / 2) : 0;
    const laneH = isVitals ? H / 2 : H;
    const padY = Math.round((isVitals ? 8 : 12) * dpr);
    const midY = laneTop + laneH / 2;
    const scale = (laneH / 2 - padY) / peakAbs;
    const color = isVitals
      ? (ch === 0 ? "#fb7185" : "#34d399")
      : ((state && state.mode === "color" && state.face_mask && ch === 0)
        ? "#fb7185"
        : TRACE_COLORS[ch % TRACE_COLORS.length]);

    ctx.lineWidth = Math.max(1.5, 1.8 * dpr);
    ctx.lineJoin = "round";
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1];
      const b = pts[i];
      const y1 = Math.max(laneTop + 2, Math.min(laneTop + laneH - 2, midY - a[1] * scale));
      const y2 = Math.max(laneTop + 2, Math.min(laneTop + laneH - 2, midY - b[1] * scale));
      ctx.strokeStyle = (a[2] || b[2]) ? "rgba(139, 149, 171, 0.32)" : color;
      ctx.beginPath();
      ctx.moveTo(a[0], y1);
      ctx.lineTo(b[0], y2);
      ctx.stroke();
    }

    // Mark clean local maxima (individual beats / breaths) and pulse the HUD beat dot.
    ctx.fillStyle = color;
    for (let i = 1; i < pts.length - 1; i++) {
      if (pts[i][2]) continue;
      const v = pts[i][1];
      if (v > peakAbs * 0.35 && v >= pts[i - 1][1] && v > pts[i + 1][1]) {
        const y = Math.max(laneTop + 3, Math.min(laneTop + laneH - 3, midY - v * scale));
        ctx.beginPath();
        ctx.arc(pts[i][0], y, 2.5 * dpr, 0, Math.PI * 2);
        ctx.fill();
        if (ch === 0 && pts[i][3] > lastPeakTime && tEnd - pts[i][3] < 0.45) {
          lastPeakTime = pts[i][3];
          flashBeat();
        }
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
    sendTimer = setTimeout(send, 45);
  }
}

function bindFreq() {
  const apply = (fromSlider, changedLow, immediate) => {
    let lo = parseFloat(fromSlider ? $("freq-min").value : $("freq-min-num").value);
    let hi = parseFloat(fromSlider ? $("freq-max").value : $("freq-max-num").value);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return;
    const nyq = state && state.fps ? Math.max(0.2, +(state.fps / 2 - 0.1).toFixed(2)) : 14.5;
    lo = Math.max(0.05, lo);
    hi = Math.min(nyq, Math.max(0.1, hi));
    if (lo >= hi) {
      if (changedLow) {
        hi = Math.min(nyq, +(lo + 0.1).toFixed(2));
        if (lo >= hi) lo = Math.max(0.05, +(hi - 0.05).toFixed(2));
      } else {
        lo = Math.max(0.05, +(hi - 0.1).toFixed(2));
        if (lo >= hi) hi = Math.min(nyq, +(lo + 0.05).toFixed(2));
      }
    }
    $("freq-min").value = $("freq-min-num").value = lo;
    $("freq-max").value = $("freq-max-num").value = hi;
    $("low-bpm").textContent = `${Math.round(lo * 60)}/min`;
    $("high-bpm").textContent = `${Math.round(hi * 60)}/min`;
    updateConfig({ freq: [lo, hi], auto_tune: false }, immediate);
  };
  $("freq-min").addEventListener("input", () => apply(true, true, false));
  $("freq-max").addEventListener("input", () => apply(true, false, false));
  $("freq-min-num").addEventListener("change", () => apply(false, true, true));
  $("freq-max-num").addEventListener("change", () => apply(false, false, true));
}

function bindSplitHandle() {
  const handle = $("split-handle");
  let dragging = false;
  handle.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    dragging = true;
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const m = imgRect();
    if (!m) return;
    const sr = $("stage").getBoundingClientRect();
    const frac = Math.max(0.05, Math.min(0.95, (e.clientX - sr.left - m.ox) / (m.drawW || 1)));
    splitDragPos = +frac.toFixed(3);
    drawSplitOverlay();
    updateConfig({ split_pos: splitDragPos });
  });
  window.addEventListener("mouseup", () => {
    if (!dragging) return;
    dragging = false;
    const finalPos = splitDragPos;
    splitDragPos = null;
    if (finalPos !== null) updateConfig({ split_pos: finalPos }, true);
  });
}

function bindControls() {
  bindFreq();
  bindSpectrogram();
  bindSplitHandle();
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
        specCols = [];
        specSeq = 0;
        waveSamples = [];
        waveSeq = 0;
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
  $("baby-btn").addEventListener("click", () => {
    if (!state) return;
    specCols = [];
    specSeq = 0;
    waveSamples = [];
    waveSeq = 0;
    const next = !state.baby_track;
    updateConfig(next ? { baby_track: true, face_mask: false, zoom_roi: true } : { baby_track: false }, true);
  });
  $("zoom-btn").addEventListener("click", () => {
    if (!state) return;
    updateConfig({ zoom_roi: !state.zoom_roi }, true);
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
    updateConfig({ face_overlay: !state.face_overlay }, true);
  });
  $("xray-btn").addEventListener("click", () => state && updateConfig({ xray: !state.xray }, true));
  $("split-btn").addEventListener("click", () => {
    if (!state) return;
    updateConfig({ split_pos: state.split_pos === null ? 0.5 : null, side_by_side: false }, true);
  });
  $("side-btn").addEventListener("click", () => {
    if (!state) return;
    updateConfig({ side_by_side: !state.side_by_side, split_pos: null }, true);
  });
  $("stab-btn").addEventListener("click", () => state && updateConfig({ stabilize: !state.stabilize }, true));
  $("pause-btn").addEventListener("click", () => state && updateConfig({ paused: !state.paused }, true));
  $("clear-roi-btn").addEventListener("click", () => {
    const patch = state && state.baby_track ? { region: null, zoom_roi: false } : { region: null };
    updateConfig(patch, true);
  });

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
    const raw = $("cam-select").value;
    if (raw === "__stream__") return;
    if (raw === "__none__") {
      connectCameraSource(null);
      return;
    }
    if (raw.startsWith("reolink:")) {
      connectCameraSource(raw);
      return;
    }
    const idx = parseInt(raw, 10);
    if (Number.isFinite(idx) && idx >= 0) connectCameraSource(idx);
  });
  $("cam-apply").addEventListener("click", () => {
    const idx = parseInt($("cam-idx").value, 10);
    if (Number.isFinite(idx) && idx >= 0) connectCameraSource(idx);
  });
  $("stop-cam-btn").addEventListener("click", () => connectCameraSource(null));
  $("stream-toggle").addEventListener("click", () => {
    const box = $("stream-box");
    const show = box.style.display === "none";
    box.style.display = show ? "inline-flex" : "none";
    if (show) $("stream-url").focus();
  });
  const connectStream = () => {
    const url = $("stream-url").value.trim();
    if (!url) return;
    $("stream-url").value = "";
    $("stream-box").style.display = "none";
    connectCameraSource(url);
  };
  $("stream-connect").addEventListener("click", connectStream);
  $("stream-url").addEventListener("keydown", (e) => {
    if (e.key === "Enter") connectStream();
    if (e.key === "Escape") $("stream-box").style.display = "none";
  });

  // Restore last Reolink host & username (never password) for convenience.
  try {
    const savedHost = localStorage.getItem("eulerian_reolink_host");
    const savedUser = localStorage.getItem("eulerian_reolink_user");
    if (savedHost) $("reolink-host").value = savedHost;
    if (savedUser) $("reolink-user").value = savedUser;
  } catch (_) {}

  const findReolink = async () => {
    const host = $("reolink-host").value.trim();
    const username = $("reolink-user").value.trim() || "admin";
    const password = $("reolink-pass").value;
    if (!host) {
      $("reolink-status").textContent = "Enter your Reolink NVR or camera IP address.";
      return;
    }
    try {
      localStorage.setItem("eulerian_reolink_host", host);
      localStorage.setItem("eulerian_reolink_user", username);
    } catch (_) {}
    const btn = $("reolink-find");
    btn.disabled = true;
    $("reolink-status").textContent = "Querying Reolink…";
    try {
      const res = await api("/api/reolink/discover", { host, username, password });
      const online = (res.channels || []).filter((c) => c.online).length;
      if (res.rtsp_enabled === false) {
        $("reolink-status").textContent =
          `Found ${res.channels.length} camera(s), but RTSP is disabled on this Reolink — enable it under Settings → Network → Advanced → Server Settings → RTSP.`;
      } else {
        $("reolink-status").textContent =
          `Found ${res.channels.length} camera(s) (${online} online). Click one below to start.`;
      }
      render(await api("/api/state"));
    } catch (e) {
      $("reolink-status").textContent = e.message;
    } finally {
      btn.disabled = false;
    }
  };
  $("reolink-find").addEventListener("click", findReolink);
  [$("reolink-host"), $("reolink-user"), $("reolink-pass")].forEach((el) => {
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter") findReolink();
    });
  });

  const connectPickerRtsp = () => {
    const url = $("picker-rtsp").value.trim();
    if (!url) return;
    $("picker-rtsp").value = "";
    connectCameraSource(url);
  };
  $("picker-rtsp-go").addEventListener("click", connectPickerRtsp);
  $("picker-rtsp").addEventListener("keydown", (e) => {
    if (e.key === "Enter") connectPickerRtsp();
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
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
    if (e.code === "Space") { e.preventDefault(); $("pause-btn").click(); }
    else if (e.key === "x" || e.key === "X") $("xray-btn").click();
    else if (e.key === "w" || e.key === "W") $("split-btn").click();
    else if (e.key === "z" || e.key === "Z") $("zoom-btn").click();
    else if (e.key === "b" || e.key === "B") $("baby-btn").click();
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
      waveSamples = [];
      waveSeq = 0;
      updateConfig({ region: box, face_mask: false, baby_track: false }, true);
    }
  });
  stage.addEventListener("dblclick", () => {
    specCols = [];
    specSeq = 0;
    waveSamples = [];
    waveSeq = 0;
    const patch = state && state.baby_track ? { region: null, zoom_roi: false } : { region: null };
    updateConfig(patch, true);
  });
  window.addEventListener("resize", () => {
    if (state) {
      drawRoiOverlay(drag || state.region);
      drawSplitOverlay();
    }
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
