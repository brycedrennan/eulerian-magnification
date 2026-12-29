import json
import math
import os
import threading
import time
import webbrowser
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np

from eulerian_magnification._camera_ui import HTML
from eulerian_magnification.api import (
    PRESETS,
    Magnifier,
    Mode,
    _detect_peaks,
    _validate_region,
)
from eulerian_magnification.io import _writer

_MAX_WIDTH = 640  # keeps up with a 30 fps camera on a laptop
_JPEG_QUALITY = 82
_HISTORY_FRAMES = 150
_HISTORY_MAX_SIDE = 160


@dataclass
class _LiveConfig:
    freq: tuple[float, float]
    amplification: float
    mode: Mode
    level: int = 4
    chroma_attenuation: float = 1.0
    levels: int | None = None
    sigma: float = 2.0
    order: int = 1
    stabilize: bool = False
    side_by_side: bool = False
    region: tuple[int, int, int, int] | None = None
    paused: bool = False
    camera: int = 0
    max_width: int = _MAX_WIDTH


class _LiveRecorder:
    """Streams live frames to a video file and commits atomically on close."""

    def __init__(self, path: Path, fps: float, shape: tuple[int, ...]) -> None:
        self.path = path.resolve()
        self.shape = shape
        self._tmp = (
            self.path.parent
            / f".eulerian-live-{os.getpid()}-{id(self)}{self.path.suffix}"
        )
        self._ctx: AbstractContextManager[Callable[[np.ndarray], object]] | None = None
        self._write: Callable[[np.ndarray], object] | None = None
        ctx = _writer(self._tmp, fps, (shape[1], shape[0]), None)
        self._write = ctx.__enter__()
        self._ctx = ctx

    def write(self, frame: np.ndarray) -> None:
        assert self._write is not None
        self._write(frame)

    def close(self) -> None:
        if self._ctx is None:
            return
        ctx, self._ctx, self._write = self._ctx, None, None
        try:
            ctx.__exit__(None, None, None)
            if self._tmp.exists():
                self._tmp.replace(self.path)
        finally:
            if self._tmp.exists():
                with suppress(OSError):
                    self._tmp.unlink()


class _CameraSession:
    """Owns the camera thread, live `Magnifier`, rolling frequency buffer, and optional recorder."""

    def __init__(
        self,
        capture: cv2.VideoCapture,
        config: _LiveConfig,
        output: Path | None = None,
    ) -> None:
        self._capture = capture
        self._config = config
        self._config_version = 1
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._stop_event = threading.Event()

        self._frame_seq = 0
        self._jpeg: bytes | None = None
        self._frames_shown = 0
        self._fps: float = 0.0
        self._frame_size: tuple[int, int] | None = None
        self._warning: str | None = None
        self._dark_hint: str | None = None
        self._error: str | None = None
        self._fatal: Exception | None = None

        # Rolling small grayscale frames for live "Detect frequencies".
        self._history: deque[np.ndarray] = deque(maxlen=_HISTORY_FRAMES)
        self._history_times: deque[float] = deque(maxlen=_HISTORY_FRAMES)

        self._default_output = output
        self._want_recording = output is not None
        self._recording_path: Path | None = output
        self._recorder: _LiveRecorder | None = None

        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=5.0)

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    @property
    def frames_shown(self) -> int:
        with self._lock:
            return self._frames_shown

    @property
    def fatal(self) -> Exception | None:
        return self._fatal

    def state(self) -> dict[str, Any]:
        with self._lock:
            c = self._config
            return {
                "freq": [c.freq[0], c.freq[1]],
                "amplification": c.amplification,
                "mode": c.mode,
                "level": c.level,
                "chroma_attenuation": c.chroma_attenuation,
                "sigma": c.sigma,
                "order": c.order,
                "stabilize": c.stabilize,
                "side_by_side": c.side_by_side,
                "region": list(c.region) if c.region is not None else None,
                "paused": c.paused,
                "camera": c.camera,
                "max_width": c.max_width,
                "fps": round(self._fps, 2) if self._fps > 0 else None,
                "frame_size": list(self._frame_size) if self._frame_size else None,
                "frames": self._frames_shown,
                "recording": self._want_recording,
                "recording_path": self._recording_path.name
                if self._want_recording and self._recording_path
                else None,
                "warning": self._warning or self._dark_hint,
                "error": self._error,
                "presets": list(PRESETS),
            }

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            c = self._config
            new_mode = patch.get("mode", c.mode)
            if new_mode not in ("motion", "color"):
                raise ValueError(f"mode must be 'motion' or 'color', got {new_mode!r}")

            new_freq = c.freq
            if "freq" in patch:
                raw = patch["freq"]
                if not isinstance(raw, list) or len(raw) != 2:
                    raise ValueError("freq must be [low, high]")
                lo, hi = float(raw[0]), float(raw[1])
                if not (0 < lo < hi < math.inf):
                    raise ValueError(f"need 0 < low < high, got {lo:g}-{hi:g} Hz")
                new_freq = (lo, hi)

            new_amp = float(patch.get("amplification", c.amplification))
            if not (0 <= new_amp < math.inf):
                raise ValueError(f"amplification must be non-negative, got {new_amp}")

            new_level = int(patch.get("level", c.level))
            if new_level < 0:
                raise ValueError(f"level must be non-negative, got {new_level}")

            new_chroma = float(patch.get("chroma_attenuation", c.chroma_attenuation))
            if not math.isfinite(new_chroma):
                raise ValueError("chroma_attenuation must be finite")

            new_sigma = float(patch.get("sigma", c.sigma))
            if not (0 < new_sigma < math.inf):
                raise ValueError(f"sigma must be positive, got {new_sigma}")

            new_order = int(patch.get("order", c.order))
            if new_order < 1:
                raise ValueError(f"order must be at least 1, got {new_order}")

            new_region = c.region
            if "region" in patch:
                raw_reg = patch["region"]
                if raw_reg is None:
                    new_region = None
                else:
                    if not isinstance(raw_reg, list) or len(raw_reg) != 4:
                        raise ValueError("region must be [x, y, width, height]")
                    box = (
                        int(raw_reg[0]),
                        int(raw_reg[1]),
                        int(raw_reg[2]),
                        int(raw_reg[3]),
                    )
                    shape = (
                        (self._frame_size[1], self._frame_size[0])
                        if self._frame_size
                        else None
                    )
                    new_region = _validate_region(box, shape)

            new_camera = int(patch.get("camera", c.camera))
            if new_camera < 0:
                raise ValueError("camera index must be non-negative")

            c.mode = new_mode
            c.freq = new_freq
            c.amplification = new_amp
            c.level = new_level
            c.chroma_attenuation = new_chroma
            c.sigma = new_sigma
            c.order = new_order
            c.stabilize = bool(patch.get("stabilize", c.stabilize))
            c.side_by_side = bool(patch.get("side_by_side", c.side_by_side))
            c.region = new_region
            c.paused = bool(patch.get("paused", c.paused))
            c.camera = new_camera
            self._error = None
            self._config_version += 1
        return self.state()

    def apply_preset(self, name: str) -> dict[str, Any]:
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}")
        cfg = PRESETS[name]
        return self.update_config(
            {
                "mode": cfg["mode"],
                "freq": list(cfg["freq"]),
                "amplification": cfg["amplification"],
            }
        )

    def set_recording(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            if enabled and not self._want_recording:
                if (
                    self._default_output is not None
                    and not self._default_output.exists()
                ):
                    target = self._default_output
                else:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    target = Path.cwd() / f"eulerian_live_{stamp}.mp4"
                self._recording_path = target
                self._want_recording = True
                self._error = None
            elif not enabled:
                self._want_recording = False
        return self.state()

    def detect_frequencies(self) -> list[dict[str, float]]:
        with self._lock:
            frames = list(self._history)
            times = list(self._history_times)
            region = self._config.region
            frame_size = self._frame_size
        if len(frames) < 10 or len(times) < 2:
            return []
        elapsed = times[-1] - times[0]
        if elapsed <= 0:
            return []
        fps = (len(times) - 1) / elapsed
        small = []
        for gray in frames:
            patch = gray
            if region is not None and frame_size is not None:
                fw, fh = frame_size
                gh, gw = gray.shape
                x1 = max(0, min(gw - 1, round(region[0] * gw / fw)))
                y1 = max(0, min(gh - 1, round(region[1] * gh / fh)))
                x2 = max(x1 + 1, min(gw, round((region[0] + region[2]) * gw / fw)))
                y2 = max(y1 + 1, min(gh, round((region[1] + region[3]) * gh / fh)))
                patch = gray[y1:y2, x1:x2]
            luma = patch.astype(np.float32)
            while max(luma.shape) > 64:
                luma = cv2.pyrDown(luma)
            small.append(luma)
        found = _detect_peaks(small, fps, min_freq=0.15, top=5)
        return [
            {"hz": hz, "bpm": hz * 60, "strength": strength} for hz, strength in found
        ]

    def next_jpeg(
        self, last_seq: int, timeout: float = 1.0
    ) -> tuple[int, bytes | None]:
        with self._frame_cond:
            self._frame_cond.wait_for(
                lambda: self._stop_event.is_set() or self._frame_seq != last_seq,
                timeout=timeout,
            )
            return self._frame_seq, self._jpeg

    def _publish(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
        if not ok:
            return
        data = buf.tobytes()
        with self._frame_cond:
            self._jpeg = data
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _build_magnifier(
        self, cfg: _LiveConfig, fps: float
    ) -> tuple[Magnifier | None, str | None]:
        if cfg.freq[1] >= fps / 2:
            return None, (
                f"High frequency ({cfg.freq[1]:g} Hz) must be below half the camera "
                f"rate ({fps / 2:.1f} Hz at {fps:.1f} fps)"
            )
        options: dict[str, Any] = {"order": cfg.order}
        if cfg.mode == "color":
            options["level"] = cfg.level
            options["chroma_attenuation"] = cfg.chroma_attenuation
        else:
            options["sigma"] = cfg.sigma
            if cfg.levels is not None:
                options["levels"] = cfg.levels
        try:
            mag = Magnifier(
                fps,
                cfg.freq,
                cfg.amplification,
                cfg.mode,
                stabilize=cfg.stabilize,
                side_by_side=cfg.side_by_side,
                region=cfg.region,
                **options,
            )
        except ValueError as error:
            return None, str(error)
        return mag, None

    def _record_frame(self, frame: np.ndarray, fps: float) -> None:
        with self._lock:
            want = self._want_recording
            target = self._recording_path
        if not want:
            if self._recorder is not None:
                self._recorder.close()
                self._recorder = None
            return
        if target is None or fps <= 0:
            return
        if self._recorder is not None and self._recorder.shape != frame.shape:
            self._recorder.close()
            self._recorder = None
            with self._lock:
                self._want_recording = False
                self._warning = "Recording stopped because frame size changed"
            return
        if self._recorder is None:
            try:
                self._recorder = _LiveRecorder(target, fps, frame.shape)
            except OSError as error:
                with self._lock:
                    self._want_recording = False
                    self._error = str(error)
                return
        try:
            self._recorder.write(frame)
        except OSError as error:
            self._recorder.close()
            self._recorder = None
            with self._lock:
                self._want_recording = False
                self._error = str(error)

    def _switch_camera(self, index: int) -> bool:
        new_cap = cv2.VideoCapture(index)
        if not new_cap.isOpened():
            new_cap.release()
            with self._lock:
                self._error = f"can't open camera {index}"
            return False
        self._capture.release()
        self._capture = new_cap
        return True

    def _run(self) -> None:
        active_camera = self._config.camera
        mag: Magnifier | None = None
        built_version = -1
        built_fps = 0.0
        timestamps: deque[float] = deque(maxlen=30)
        warmup = 0
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    paused = self._config.paused
                    target_cam = self._config.camera
                    max_width = self._config.max_width
                    version = self._config_version
                    cfg = _LiveConfig(**self._config.__dict__)

                if paused:
                    time.sleep(0.03)
                    continue

                if target_cam != active_camera:
                    if self._switch_camera(target_cam):
                        active_camera = target_cam
                        warmup = 0
                        timestamps.clear()
                        mag = None
                        with self._lock:
                            self._history.clear()
                            self._history_times.clear()
                    else:
                        with self._lock:
                            self._config.camera = active_camera

                ok, frame = self._capture.read()
                if not ok:
                    self._fatal = OSError("the camera stopped sending video")
                    self._stop_event.set()
                    break

                frame = _downscale(frame, max_width)
                now = time.perf_counter()
                h, w = frame.shape[:2]

                # Save a tiny grayscale copy for on-demand "Detect frequencies".
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hist_scale = _HISTORY_MAX_SIDE / max(w, h)
                if hist_scale < 1:
                    gray = cv2.resize(
                        gray,
                        (max(1, round(w * hist_scale)), max(1, round(h * hist_scale))),
                        interpolation=cv2.INTER_AREA,
                    )

                warmup += 1
                if warmup == 10:
                    _lock_exposure(self._capture)
                if warmup >= 15:
                    dark = float(gray.mean()) < 1.0
                    hint = (
                        f"Camera {active_camera} looks completely dark — try switching "
                        "cameras above (on macOS, index 0 is often iPhone Continuity Camera)."
                        if dark
                        else None
                    )
                    with self._lock:
                        self._dark_hint = hint

                timestamps.append(now)
                measured_fps = (
                    (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
                    if len(timestamps) >= 5 and timestamps[-1] > timestamps[0]
                    else 0.0
                )

                with self._lock:
                    self._frame_size = (w, h)
                    self._history.append(gray)
                    self._history_times.append(now)
                    if measured_fps > 0:
                        self._fps = measured_fps

                out = frame
                if warmup > 10 and measured_fps > 0:
                    fps_drifted = (
                        built_fps > 0
                        and abs(measured_fps - built_fps) / built_fps > 0.2
                    )
                    if version != built_version or mag is None or fps_drifted:
                        mag, warning = self._build_magnifier(cfg, measured_fps)
                        built_version = version
                        built_fps = measured_fps
                        with self._lock:
                            self._warning = warning
                    if mag is not None:
                        try:
                            out = mag(frame)
                        except ValueError as error:
                            mag = None
                            with self._lock:
                                self._warning = str(error)
                            out = frame
                    elif cfg.side_by_side:
                        out = np.hstack([frame, frame])

                self._publish(out)
                with self._lock:
                    self._frames_shown += 1
                if warmup > 10 and measured_fps > 0:
                    self._record_frame(out, measured_fps)
        finally:
            if self._recorder is not None:
                with suppress(OSError):
                    self._recorder.close()
                self._recorder = None
            self._capture.release()
            with self._frame_cond:
                self._frame_cond.notify_all()


def _is_local_origin(origin: str | None) -> bool:
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.hostname in {"127.0.0.1", "localhost", "::1"}


def _make_handler(session: _CameraSession) -> type[BaseHTTPRequestHandler]:
    html_bytes = HTML.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(
            self, payload: dict[str, Any], status: int = HTTPStatus.OK
        ) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise TypeError("expected a JSON object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif path == "/api/state":
                self._send_json(session.state())
            elif path == "/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = -1
                try:
                    while not session.stopped:
                        seq, jpeg = session.next_jpeg(seq, timeout=1.0)
                        if jpeg is None:
                            continue
                        header = (
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpeg)).encode("ascii")
                            + b"\r\n\r\n"
                        )
                        self.wfile.write(header + jpeg + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if not _is_local_origin(self.headers.get("Origin")):
                self._send_json({"error": "forbidden origin"}, HTTPStatus.FORBIDDEN)
                return
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/config":
                    self._send_json(session.update_config(body))
                elif path == "/api/preset":
                    self._send_json(session.apply_preset(str(body.get("name", ""))))
                elif path == "/api/detect":
                    self._send_json({"peaks": session.detect_frequencies()})
                elif path == "/api/record":
                    self._send_json(session.set_recording(bool(body.get("recording"))))
                elif path == "/api/stop":
                    self._send_json({"stopped": True})
                    threading.Thread(target=session.stop, daemon=True).start()
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                self._send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    return Handler


def magnify_camera(
    freq: tuple[float, float] = (0.4, 3.0),
    amplification: float | None = None,
    mode: Mode = "motion",
    *,
    camera: int = 0,
    output: str | Path | None = None,
    max_width: int = _MAX_WIDTH,
    port: int = 0,
    open_browser: bool = True,
    on_ready: Callable[[str], object] | None = None,
    **options,
) -> int:
    """Launch a real-time browser UI for live webcam magnification.

    Works on macOS, Windows, and Linux — including with `opencv-python-headless`.
    Adjust frequency band, amplification, mode, presets, stabilization, side-by-side,
    ROI box, live frequency detection, and recording in real time. Returns frames processed.
    """
    if not 0 < freq[0] < freq[1]:
        raise ValueError(
            f"need 0 < freq_min < freq_max, got {freq[0]:g}-{freq[1]:g} Hz"
        )
    if mode not in ("motion", "color"):
        raise ValueError(f"mode must be 'motion' or 'color', got {mode!r}")
    if max_width < 1:
        raise ValueError(f"max_width must be positive, got {max_width}")
    if not 0 <= port <= 65535:
        raise ValueError(f"port must be between 0 and 65535, got {port}")
    out_path: Path | None = None
    if output is not None:
        out_path = Path(output).resolve()
        if out_path.is_dir() or not out_path.parent.is_dir():
            raise OSError(f"can't write video: {out_path}")

    default_amp = 50.0 if mode == "color" else 20.0
    config = _LiveConfig(
        freq=freq,
        amplification=float(amplification)
        if amplification is not None
        else default_amp,
        mode=mode,
        level=int(options.get("level", 4)),
        chroma_attenuation=float(options.get("chroma_attenuation", 1.0)),
        levels=options.get("levels"),
        sigma=float(options.get("sigma", 2.0)),
        order=int(options.get("order", 1)),
        stabilize=bool(options.get("stabilize", False)),
        side_by_side=bool(options.get("side_by_side", False)),
        region=_validate_region(options["region"]) if options.get("region") else None,
        camera=camera,
        max_width=max_width,
    )

    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        capture.release()
        raise OSError(
            f"can't open camera {camera}: check that it is connected, not in use, "
            "and that this program is allowed to use it"
        )

    session = _CameraSession(capture, config, output=out_path)
    server = ThreadingHTTPServer(("127.0.0.1", port), _make_handler(session))
    server.daemon_threads = True
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    session.start()
    server_thread.start()
    try:
        if on_ready is not None:
            on_ready(url)
        if open_browser:
            webbrowser.open(url)
        while not session.stopped:
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        session.stop()
        server.shutdown()
        server.server_close()

    if session.fatal is not None:
        raise session.fatal
    return session.frames_shown


def _lock_exposure(capture: cv2.VideoCapture) -> None:
    """Best-effort lock of auto-exposure and white balance so brightness pumping isn't magnified."""
    with suppress(cv2.error, AttributeError):
        backend = capture.getBackendName().upper()
        manual = 1.0 if backend == "V4L2" else 0.25 if backend == "DSHOW" else 0.0
        capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
        capture.set(cv2.CAP_PROP_AUTO_WB, 0.0)


def _downscale(frame: np.ndarray, max_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = max_width / max(width, height)
    if scale < 1:
        size = round(width * scale), round(height * scale)
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return frame
