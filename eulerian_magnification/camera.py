import ctypes
import ctypes.util
import json
import math
import os
import sys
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
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from scipy.signal import find_peaks

from eulerian_magnification._camera_ui import HTML
from eulerian_magnification.api import (
    PRESETS,
    Magnifier,
    Mode,
    _blend,
    _detect_peaks,
    _peak_freq,
    _validate_region,
)
from eulerian_magnification.baby import (
    BabyTracker,
    BreathingSpot,
    PersonBox,
    build_baby_mask,
    draw_baby_overlay,
)
from eulerian_magnification.face import FaceTracker, draw_face_overlay
from eulerian_magnification.filters import Bandpass, merge_bands
from eulerian_magnification.io import _writer
from eulerian_magnification.reolink import discover_reolink_cameras
from eulerian_magnification.signal import (
    cancel_background_exposure,
    harmonic_rank_peaks,
    hotspot_power_spectrum,
    pos_pulse_signal,
    spatial_motion_score,
)

_MAX_WIDTH = 640  # keeps up with a 30 fps camera on a laptop
_JPEG_QUALITY = 82
_HISTORY_FRAMES = 150
_HISTORY_MAX_SIDE = 160
_SPECTRUM_BINS = 80
_SPECTRUM_COLUMNS = 120
_SPECTRUM_INTERVAL = 0.33
_WAVEFORM_SAMPLES = 300
_AUTO_SNR_MIN = 3.5

_PRESET_SEARCH_RANGES: dict[str, tuple[float, float]] = {
    "pulse": (0.65, 3.0),
    "breathing": (0.15, 0.8),
    "baby-breathing": (0.25, 1.15),
    "vibration": (0.5, 10.0),
    "vitals": (0.65, 2.8),
}

_BREATH_BAND: tuple[float, float] = (0.14, 0.58)
_RECONNECT_DELAYS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.0)

CameraSource = int | str


def _parse_camera_source(raw: int | str) -> CameraSource:
    if isinstance(raw, bool):
        raise TypeError("camera must be an index (0, 1, ...) or stream URL")
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError("camera index must be non-negative")
        return raw
    text = str(raw).strip()
    if not text:
        raise ValueError("camera source cannot be empty")
    if text.isdigit():
        return int(text)
    if text.startswith("-") and text[1:].isdigit():
        raise ValueError("camera index must be non-negative")
    return text


_SENSITIVE_QUERY_KEYS = frozenset(
    {"password", "pass", "pwd", "token", "user", "username", "auth"}
)


def _redact_source(source: CameraSource) -> str:
    """Hide any username/password/token embedded in an RTSP/HTTP camera URL without raising."""
    if isinstance(source, int):
        return str(source)
    text = str(source)
    if "://" not in text:
        return text
    scheme, rest = text.split("://", 1)
    slash_idx = rest.find("/")
    authority = rest if slash_idx == -1 else rest[:slash_idx]
    tail = "" if slash_idx == -1 else rest[slash_idx:]
    if "@" in authority:
        _, host_part = authority.rsplit("@", 1)
        authority = f"***@{host_part}"
    if not tail and "?" in authority:
        authority, q_rest = authority.split("?", 1)
        tail = f"?{q_rest}"
    if "?" in tail:
        path_part, q_and_frag = tail.split("?", 1)
        if "#" in q_and_frag:
            q_part, frag = q_and_frag.split("#", 1)
            frag_part = f"#{frag}"
        else:
            q_part, frag_part = q_and_frag, ""
        scrubbed = []
        for piece in q_part.split("&"):
            if "=" in piece:
                k, _ = piece.split("=", 1)
                if k.lower() in _SENSITIVE_QUERY_KEYS:
                    scrubbed.append(f"{k}=***")
                    continue
            scrubbed.append(piece)
        tail = f"{path_part}?{'&'.join(scrubbed)}{frag_part}"
    return f"{scheme}://{authority}{tail}"


def _is_network_stream(source: CameraSource | None) -> bool:
    return isinstance(source, str) and "://" in source


def _open_capture(source: CameraSource) -> cv2.VideoCapture:
    is_rtsp = isinstance(source, str) and source.lower().startswith(
        ("rtsp://", "rtsps://")
    )
    prev_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
    if is_rtsp and prev_opts is None:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    try:
        cap = cv2.VideoCapture(source)
    finally:
        if is_rtsp and prev_opts is None:
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
    if isinstance(source, str) and cap.isOpened():
        with suppress(cv2.error, AttributeError):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _stream_nominal_fps(
    cap: cv2.VideoCapture | None, source: CameraSource | None
) -> float | None:
    """Return nominal FPS reported by a network stream when sane, preventing TCP burst resets."""
    if cap is None or source is None or not _is_network_stream(source):
        return None
    with suppress(cv2.error, AttributeError, TypeError, ValueError):
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if 4.0 <= fps <= 65.0:
            return fps
    return None


def _crop_native_box(
    raw_frame: np.ndarray, box_norm: tuple[float, float, float, float]
) -> tuple[np.ndarray, tuple[float, float, float, float], float]:
    """Crop `raw_frame` at native resolution matching its aspect ratio around `box_norm`."""
    fh, fw = raw_frame.shape[:2]
    nx, ny, nw, nh = box_norm
    cx = min(1.0, max(0.0, nx + 0.5 * nw))
    cy = min(1.0, max(0.0, ny + 0.5 * nh))
    # Preserve frame aspect ratio while keeping at least 160px on the longest cropped side.
    min_frac = min(1.0, 160.0 / max(fw, 1))
    frac = min(1.0, max(nw, nh, min_frac))
    cw = max(8, min(fw, round(frac * fw)))
    ch = max(8, min(fh, round(frac * fh)))
    x1 = max(0, min(fw - cw, round(cx * fw - cw / 2)))
    y1 = max(0, min(fh - ch, round(cy * fh - ch / 2)))
    crop = raw_frame[y1 : y1 + ch, x1 : x1 + cw]
    actual = (x1 / fw, y1 / fh, cw / fw, ch / fh)
    zoom_factor = round(fw / max(cw, 1), 1)
    return crop, actual, zoom_factor


def _project_box(
    box: tuple[float, float, float, float],
    crop: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Project a normalized full-frame box into normalized crop coordinates."""
    bx, by, bw, bh = box
    cx, cy, cw, ch = crop
    return ((bx - cx) / cw, (by - cy) / ch, bw / cw, bh / ch)


@dataclass
class _LiveConfig:
    freq: tuple[float, float]
    amplification: float
    mode: Mode
    bands: list[tuple[float, float]] | None = None
    max_bands: int = 3
    level: int = 4
    chroma_attenuation: float = 1.0
    levels: int | None = None
    sigma: float = 2.0
    order: int = 1
    stabilize: bool = False
    side_by_side: bool = False
    xray: bool = False
    split_pos: float | None = None
    vitals: bool = False
    baby_track: bool = False
    zoom_roi: bool = False
    zoom_box: tuple[float, float, float, float] | None = None
    active_preset: str | None = None
    region: tuple[int, int, int, int] | None = None
    face_mask: bool = False
    skin_only: bool = True
    face_overlay: bool = True
    track_motion: bool = False
    paused: bool = False
    auto_tune: bool = True
    denoise: bool = True
    auto_range: tuple[float, float] = (0.15, 6.0)
    camera: CameraSource | None = 0
    max_width: int = _MAX_WIDTH

    def active_bands(self) -> list[tuple[float, float]]:
        return list(self.bands) if self.bands else [self.freq]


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
    """Owns the camera thread, live `Magnifier`, rolling spectrogram/auto-tuner, and recorder."""

    def __init__(
        self,
        capture: cv2.VideoCapture | None,
        config: _LiveConfig,
        output: Path | None = None,
    ) -> None:
        self._capture: cv2.VideoCapture | None = capture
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

        # Rolling small grayscale frames for live spectrogram and frequency honing.
        self._history: deque[np.ndarray] = deque(maxlen=_HISTORY_FRAMES)
        self._history_times: deque[float] = deque(maxlen=_HISTORY_FRAMES)
        self._faces_detected = 0
        self._latest_face_mask_small: np.ndarray | None = None
        # (timestamp, r_mean, g_mean, b_mean, bg_luma) inside tracked face skin.
        self._skin_rgb_series: deque[tuple[float, float, float, float, float]] = deque(
            maxlen=_HISTORY_FRAMES
        )
        self._hotspot_map: np.ndarray | None = None
        self._motion_artifact = False
        self._motion_hold_until = -1e9
        self._breath_hz: float | None = None
        self._breath_snr: float = 0.0
        self._xray_energy: np.ndarray | None = None
        self._xray_peak: float = 12.0
        self._baby_history: deque[np.ndarray] = deque(maxlen=_HISTORY_FRAMES)
        self._baby_detected = False
        self._breathing_spot_locked = False
        self._zoom_factor: float = 1.0
        self._active_crop: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)

        # Live spectrogram, waveform, & auto-tuning state.
        self._spec_seq = 0
        self._spec_columns: deque[tuple[int, list[int]]] = deque(
            maxlen=_SPECTRUM_COLUMNS
        )
        self._spec_range: tuple[float, float] = (0.15, 8.0)
        self._wave_seq = 0
        self._wave_samples: deque[tuple[int, float, list[float], bool]] = deque(
            maxlen=_WAVEFORM_SAMPLES
        )
        self._peaks: list[dict[str, float]] = []
        self._locked_hz: float | None = None
        self._locked_peaks: list[float] = []
        self._candidate_peaks: list[float] = []
        self._candidate_hits = 0
        self._weak_ticks = 0
        self._snr: float = 0.0
        self._last_spec_time: float = -1e9

        self._default_output = output
        self._cameras = _list_cameras()
        self._camera_label: str | None = None
        self._camera_id: str | None = None
        self._nominal_fps: float | None = None
        self._reolink_channels: list[dict[str, Any]] = []
        self._reolink_urls: dict[str, tuple[str, str]] = {}
        self._reolink_rtsp_enabled = True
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
            active = c.active_bands()
            return {
                "freq": [c.freq[0], c.freq[1]],
                "bands": [[lo, hi] for lo, hi in active],
                "max_bands": c.max_bands,
                "amplification": c.amplification,
                "mode": c.mode,
                "level": c.level,
                "levels": c.levels,
                "chroma_attenuation": c.chroma_attenuation,
                "sigma": c.sigma,
                "order": c.order,
                "stabilize": c.stabilize,
                "side_by_side": c.side_by_side,
                "xray": c.xray,
                "split_pos": round(c.split_pos, 3) if c.split_pos is not None else None,
                "vitals": c.vitals,
                "baby_track": c.baby_track,
                "zoom_roi": c.zoom_roi,
                "zoom_factor": self._zoom_factor,
                "baby_detected": self._baby_detected,
                "breathing_spot_locked": self._breathing_spot_locked,
                "active_preset": c.active_preset,
                "region": list(c.region) if c.region is not None else None,
                "face_mask": c.face_mask,
                "skin_only": c.skin_only,
                "face_overlay": c.face_overlay,
                "track_motion": c.track_motion,
                "faces_detected": self._faces_detected,
                "paused": c.paused,
                "auto_tune": c.auto_tune,
                "denoise": c.denoise,
                "locked_hz": round(self._locked_hz, 3)
                if self._locked_hz is not None
                else None,
                "locked_peaks": [round(hz, 3) for hz in self._locked_peaks],
                "breath_hz": round(self._breath_hz, 3)
                if self._breath_hz is not None
                else None,
                "breath_snr": round(self._breath_snr, 1),
                "snr": round(self._snr, 1),
                "motion_artifact": self._motion_artifact,
                "peaks": list(self._peaks),
                "camera": None
                if c.camera is None
                else (
                    c.camera if isinstance(c.camera, int) else _redact_source(c.camera)
                ),
                "camera_active": c.camera is not None,
                "camera_id": self._camera_id,
                "camera_label": self._camera_label,
                "cameras": self._cameras,
                "reolink_channels": list(self._reolink_channels),
                "reolink_rtsp_enabled": self._reolink_rtsp_enabled,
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

    def spectrum(self, since: int = 0, wave_since: int = 0) -> dict[str, Any]:
        with self._lock:
            cols = [col for seq, col in self._spec_columns if seq > since]
            wave = [
                {"t": round(t, 3), "v": vals, **({"m": 1} if motion else {})}
                for seq, t, vals, motion in self._wave_samples
                if seq > wave_since
            ]
            active = self._config.active_bands()
            return {
                "seq": self._spec_seq,
                "wave_seq": self._wave_seq,
                "freq_min": self._spec_range[0],
                "freq_max": self._spec_range[1],
                "bins": _SPECTRUM_BINS,
                "columns": cols,
                "waveform": wave,
                "peaks": list(self._peaks),
                "locked_hz": round(self._locked_hz, 3)
                if self._locked_hz is not None
                else None,
                "locked_peaks": [round(hz, 3) for hz in self._locked_peaks],
                "breath_hz": round(self._breath_hz, 3)
                if self._breath_hz is not None
                else None,
                "vitals": self._config.vitals,
                "snr": round(self._snr, 1),
                "band": [self._config.freq[0], self._config.freq[1]],
                "bands": [[lo, hi] for lo, hi in active],
                "auto_tune": self._config.auto_tune,
            }

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            c = self._config
            new_mode = patch.get("mode", c.mode)
            if new_mode not in ("motion", "color"):
                raise ValueError(f"mode must be 'motion' or 'color', got {new_mode!r}")

            new_freq = c.freq
            new_bands = c.bands
            manual_freq = "freq" in patch or "bands" in patch
            if "bands" in patch:
                raw_bands = patch["bands"]
                if not isinstance(raw_bands, list) or not raw_bands:
                    raise ValueError("bands must be a non-empty list of [low, high]")
                parsed = []
                for item in raw_bands:
                    if not isinstance(item, list) or len(item) != 2:
                        raise ValueError("each band must be [low, high]")
                    parsed.append((float(item[0]), float(item[1])))
                new_bands = merge_bands(parsed)
                new_freq = new_bands[0]
            elif "freq" in patch:
                raw = patch["freq"]
                if not isinstance(raw, list) or len(raw) != 2:
                    raise ValueError("freq must be [low, high]")
                lo, hi = float(raw[0]), float(raw[1])
                if not (0 < lo < hi < math.inf):
                    raise ValueError(f"need 0 < low < high, got {lo:g}-{hi:g} Hz")
                new_freq = (lo, hi)
                new_bands = [new_freq]

            new_max_bands = int(patch.get("max_bands", c.max_bands))
            if not 1 <= new_max_bands <= 5:
                raise ValueError(f"max_bands must be 1..5, got {new_max_bands}")

            new_amp = float(patch.get("amplification", c.amplification))
            if not (0 <= new_amp < math.inf):
                raise ValueError(f"amplification must be non-negative, got {new_amp}")

            new_level = int(patch.get("level", c.level))
            if new_level < 0:
                raise ValueError(f"level must be non-negative, got {new_level}")

            new_levels = c.levels
            if "levels" in patch:
                raw_levels = patch["levels"]
                if raw_levels is None:
                    new_levels = None
                else:
                    new_levels = int(raw_levels)
                    if new_levels < 2:
                        raise ValueError(f"levels must be at least 2, got {new_levels}")

            new_max_width = int(patch.get("max_width", c.max_width))
            if new_max_width < 64:
                raise ValueError(f"max_width must be at least 64, got {new_max_width}")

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
            region_changed = False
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
                region_changed = new_region != c.region

            new_camera = c.camera
            new_camera_label = self._camera_label
            new_camera_id = self._camera_id
            if "camera" in patch:
                raw_cam = patch["camera"]
                if raw_cam is None:
                    new_camera = None
                    new_camera_label = None
                    new_camera_id = None
                elif isinstance(raw_cam, str) and raw_cam in self._reolink_urls:
                    new_camera, new_camera_label = self._reolink_urls[raw_cam]
                    new_camera_id = raw_cam
                else:
                    new_camera = _parse_camera_source(raw_cam)
                    new_camera_label = None
                    new_camera_id = None
            camera_changed = new_camera != c.camera

            new_auto = (
                bool(patch["auto_tune"])
                if "auto_tune" in patch
                else (False if manual_freq else c.auto_tune)
            )
            new_denoise = bool(patch.get("denoise", c.denoise))

            new_auto_range = c.auto_range
            if "auto_range" in patch:
                ar = patch["auto_range"]
                if not isinstance(ar, list) or len(ar) != 2:
                    raise ValueError("auto_range must be [low, high]")
                ar_lo, ar_hi = float(ar[0]), float(ar[1])
                if not (0 < ar_lo < ar_hi < math.inf):
                    raise ValueError(
                        f"auto_range needs 0 < low < high, got {ar_lo:g}-{ar_hi:g} Hz"
                    )
                new_auto_range = (ar_lo, ar_hi)

            new_face_mask = bool(patch.get("face_mask", c.face_mask))
            new_skin_only = bool(patch.get("skin_only", c.skin_only))
            new_face_overlay = bool(patch.get("face_overlay", c.face_overlay))
            new_track_motion = bool(patch.get("track_motion", c.track_motion))
            new_baby_track = bool(patch.get("baby_track", c.baby_track))
            if (
                "region" in patch
                and new_region is not None
                and "baby_track" not in patch
            ):
                new_baby_track = False
            if new_face_mask and "baby_track" not in patch:
                new_baby_track = False
            if new_baby_track and "face_mask" not in patch:
                new_face_mask = False
            new_vitals = bool(patch.get("vitals", c.vitals))
            if "mode" in patch and patch["mode"] != "color" and "vitals" not in patch:
                new_vitals = False
            if not new_face_mask or new_baby_track:
                new_vitals = False
            new_zoom_roi = bool(patch.get("zoom_roi", c.zoom_roi))
            new_zoom_box = c.zoom_box
            if camera_changed:
                new_region = None
                new_zoom_box = None
                region_changed = True
            elif new_baby_track and not c.baby_track:
                new_zoom_box = None
            elif "region" in patch and new_region is None:
                new_zoom_box = None
            elif not new_zoom_roi:
                new_zoom_box = None
            elif (
                new_region is not None
                and self._frame_size is not None
                and not new_baby_track
            ):
                # Promote drawn ROI into a lossless native-resolution zoom box.
                fw, fh = self._frame_size
                acx, acy, acw, ach = self._active_crop
                rx, ry, rw, rh = new_region
                new_zoom_box = (
                    acx + (rx / fw) * acw,
                    acy + (ry / fh) * ach,
                    (rw / fw) * acw,
                    (rh / fh) * ach,
                )
                new_region = None
                region_changed = True

            new_xray = bool(patch.get("xray", c.xray))
            new_side = bool(patch.get("side_by_side", c.side_by_side))
            new_split = c.split_pos
            if "split_pos" in patch:
                raw_split = patch["split_pos"]
                if raw_split is None:
                    new_split = None
                else:
                    sval = float(raw_split)
                    if not 0.05 <= sval <= 0.95:
                        raise ValueError("split_pos must be between 0.05 and 0.95")
                    new_split = sval
                    new_side = False
            elif new_side:
                new_split = None

            width_changed = new_max_width != c.max_width
            face_changed = (
                new_face_mask != c.face_mask
                or new_skin_only != c.skin_only
                or new_vitals != c.vitals
                or new_baby_track != c.baby_track
                or new_zoom_box != c.zoom_box
            )

            c.mode = new_mode
            c.freq = new_freq
            c.bands = new_bands
            c.max_bands = new_max_bands
            c.amplification = new_amp
            c.level = new_level
            c.levels = new_levels
            c.max_width = new_max_width
            c.chroma_attenuation = new_chroma
            c.sigma = new_sigma
            c.order = new_order
            c.stabilize = bool(patch.get("stabilize", c.stabilize))
            c.side_by_side = new_side
            c.xray = new_xray
            c.split_pos = new_split
            c.vitals = new_vitals
            c.baby_track = new_baby_track
            c.zoom_roi = new_zoom_roi
            c.zoom_box = new_zoom_box
            c.auto_range = new_auto_range
            if "active_preset" in patch:
                c.active_preset = patch["active_preset"]
            elif manual_freq or "mode" in patch:
                c.active_preset = None
            c.region = None if (new_face_mask or new_baby_track) else new_region
            c.face_mask = new_face_mask
            c.skin_only = new_skin_only
            c.face_overlay = new_face_overlay
            c.track_motion = new_track_motion
            c.paused = False if camera_changed else bool(patch.get("paused", c.paused))
            c.auto_tune = new_auto
            c.denoise = new_denoise
            c.camera = new_camera
            self._camera_label = new_camera_label
            self._camera_id = new_camera_id
            if not new_face_mask:
                self._faces_detected = 0
                self._latest_face_mask_small = None
                self._skin_rgb_series.clear()
            if not new_baby_track:
                self._baby_detected = False
                self._breathing_spot_locked = False
                self._baby_history.clear()
            if not new_vitals:
                self._breath_hz = None
                self._breath_snr = 0.0
            if not new_auto or region_changed or face_changed or width_changed:
                self._locked_hz = None
                self._locked_peaks = []
                self._candidate_peaks = []
                self._candidate_hits = 0
            if region_changed or face_changed or width_changed or camera_changed:
                self._spec_columns.clear()
                self._wave_samples.clear()
                self._skin_rgb_series.clear()
                self._hotspot_map = None
            if width_changed or camera_changed:
                self._history.clear()
                self._history_times.clear()
                self._baby_history.clear()
            self._error = None
            self._config_version += 1
        return self.state()

    def apply_preset(self, name: str) -> dict[str, Any]:
        extra: dict[str, dict[str, Any]] = {
            "vibration": {
                "mode": "motion",
                "freq": [0.8, 8.0],
                "amplification": 25.0,
                "face_mask": False,
                "baby_track": False,
                "zoom_roi": False,
                "vitals": False,
            },
            "vitals": {
                "mode": "color",
                "freq": [0.8, 2.2],
                "amplification": 50.0,
                "face_mask": True,
                "skin_only": True,
                "track_motion": True,
                "baby_track": False,
                "zoom_roi": False,
                "vitals": True,
            },
        }
        if name not in PRESETS and name not in extra:
            raise ValueError(f"unknown preset {name!r}")
        with self._lock:
            keep_auto = self._config.auto_tune
            self._locked_hz = None
            self._locked_peaks = []
            self._candidate_peaks = []
            self._candidate_hits = 0
            self._breath_hz = None
            self._breath_snr = 0.0
        if name in extra:
            patch: dict[str, Any] = {
                **extra[name],
                "auto_tune": keep_auto,
                "auto_range": list(_PRESET_SEARCH_RANGES[name]),
                "active_preset": name,
            }
            return self.update_config(patch)
        cfg = PRESETS[name]
        patch = {
            "mode": cfg["mode"],
            "freq": list(cfg["freq"]),
            "amplification": cfg["amplification"],
            "auto_tune": keep_auto,
            "auto_range": list(_PRESET_SEARCH_RANGES.get(name, (0.15, 6.0))),
            "vitals": False,
            "active_preset": name,
        }
        if name == "pulse":
            patch["face_mask"] = True
            patch["skin_only"] = True
            patch["track_motion"] = True
            patch["baby_track"] = False
            patch["zoom_roi"] = False
        elif name == "baby-breathing":
            patch["face_mask"] = False
            patch["baby_track"] = True
            patch["zoom_roi"] = True
        else:
            patch["face_mask"] = False
            patch["baby_track"] = False
            patch["zoom_roi"] = False
        return self.update_config(patch)

    def discover_reolink(
        self, host: str, username: str = "admin", password: str = ""
    ) -> dict[str, Any]:
        """Query a Reolink NVR/camera and store its RTSP URLs server-side by opaque ID."""
        channels, rtsp_enabled = discover_reolink_cameras(host, username, password)
        urls: dict[str, tuple[str, str]] = {}
        public: list[dict[str, Any]] = []
        for ch in channels:
            urls[f"reolink:{ch.channel}:main"] = (ch.rtsp_main, f"{ch.name} (Main)")
            urls[f"reolink:{ch.channel}:sub"] = (ch.rtsp_sub, f"{ch.name} (Sub)")
            public.append(ch.public_dict(rtsp_enabled=rtsp_enabled))
        with self._lock:
            self._reolink_urls = urls
            self._reolink_channels = public
            self._reolink_rtsp_enabled = rtsp_enabled
        return {"channels": public, "rtsp_enabled": rtsp_enabled}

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

    def _history_luma(self) -> tuple[list[np.ndarray], float, int] | None:
        with self._lock:
            snap_version = self._config_version
            frames = list(self._history)
            times = list(self._history_times)
            region = self._config.region
            frame_size = self._frame_size
            face_on = self._config.face_mask
            faces_detected = self._faces_detected
            mode = self._config.mode
            face_mask_small = self._latest_face_mask_small
            skin_series = list(self._skin_rgb_series)
            nominal_fps = self._nominal_fps
        # In face+color mode, cancel background exposure drift and extract a specular-invariant POS pulse trace.
        if (
            face_on
            and mode == "color"
            and faces_detected > 0
            and len(skin_series) >= 15
        ):
            elapsed_s = skin_series[-1][0] - skin_series[0][0]
            fps_s = (
                nominal_fps
                if nominal_fps is not None
                else ((len(skin_series) - 1) / elapsed_s if elapsed_s > 0 else 0.0)
            )
            if fps_s > 0:
                arr = np.asarray(skin_series, dtype=np.float32)
                rgb = arr[:, 1:4]
                bg = arr[:, 4]
                if float(bg.mean()) > 1.0:
                    rgb = cancel_background_exposure(rgb, bg)
                pulse = pos_pulse_signal(rgb, fps_s)
                return (
                    [np.array([[float(val)]], dtype=np.float32) for val in pulse],
                    fps_s,
                    snap_version,
                )
        if len(frames) < 10 or len(times) < 2:
            return None
        elapsed = times[-1] - times[0]
        fps = (
            nominal_fps
            if nominal_fps is not None
            else ((len(times) - 1) / elapsed if elapsed > 0 else 0.0)
        )
        if fps <= 0:
            return None
        # If face masking is active and a face is tracked, isolate pixels inside the face mask.
        face_crop = None
        if face_on and face_mask_small is not None:
            ys, xs = np.nonzero(face_mask_small > 0.35)
            if len(xs) >= 8:
                y1, y2 = int(ys.min()), int(ys.max()) + 1
                x1, x2 = int(xs.min()), int(xs.max()) + 1
                face_crop = (x1, y1, x2, y2, face_mask_small[y1:y2, x1:x2])
        small = []
        for gray in frames:
            patch = gray
            if face_crop is not None:
                x1, y1, x2, y2, weight = face_crop
                if y2 <= gray.shape[0] and x2 <= gray.shape[1]:
                    luma = gray[y1:y2, x1:x2].astype(np.float32) * weight
                else:
                    luma = gray.astype(np.float32)
            else:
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
        return small, fps, snap_version

    def detect_frequencies(self) -> list[dict[str, float]]:
        data = self._history_luma()
        if data is None:
            return []
        small, fps, _ = data
        found = _detect_peaks(small, fps, min_freq=0.15, top=5)
        return [
            {"hz": hz, "bpm": hz * 60, "strength": strength} for hz, strength in found
        ]

    def _update_spectrum(
        self, now: float, baby_tracker: BabyTracker | None = None
    ) -> None:
        if now - self._last_spec_time < _SPECTRUM_INTERVAL:
            return
        data = self._history_luma()
        if data is None or len(data[0]) < 20:
            return
        self._last_spec_time = now
        small, fps, start_version = data
        nyquist = fps / 2
        with self._lock:
            if self._config_version != start_version:
                return
            active_max = max(hi for _, hi in self._config.active_bands())
            auto_tune = self._config.auto_tune
            auto_lo, auto_hi = self._config.auto_range
            max_bands = self._config.max_bands
            face_on = self._config.face_mask
            baby_on = self._config.baby_track
            active_preset = self._config.active_preset
            camera_src = self._config.camera
            mode = self._config.mode
            motion_artifact = self._motion_artifact
            baby_frames = list(self._baby_history) if baby_on else []

        search_hi = min(auto_hi, nyquist - 0.15)
        cancel_global = (
            _is_network_stream(camera_src)
            or baby_on
            or active_preset in ("breathing", "baby-breathing")
        )
        freqs, power, hotspot = hotspot_power_spectrum(
            small,
            fps,
            auto_lo,
            max(auto_lo + 0.1, search_hi),
            cancel_global_flicker=cancel_global,
        )
        if (
            baby_on
            and baby_tracker is not None
            and not motion_artifact
            and len(baby_frames) >= 20
        ):
            spot = baby_tracker.update_breathing(
                baby_frames,
                fps,
                f_lo=max(0.2, auto_lo),
                f_hi=min(1.25, max(auto_lo + 0.1, search_hi)),
            )
            with self._lock:
                if self._config_version == start_version and self._config.baby_track:
                    self._breathing_spot_locked = spot is not None
        if len(freqs) < 4:
            return

        f_lo = 0.15
        f_hi = min(nyquist, max(8.0, active_max + 1.0))
        if f_hi <= f_lo:
            return

        # Median noise floor across usable bins (skipping DC and bin 1 drift).
        usable = power[2:]
        pos = usable[usable > 0]
        noise_med = float(np.median(pos)) if len(pos) else 1.0

        grid = np.linspace(f_lo, f_hi, _SPECTRUM_BINS)
        binned = np.interp(grid, freqs, power)
        norm = np.clip(np.log1p(binned / max(noise_med, 1e-12)) / 3.5, 0.0, 1.0)
        column = [round(v * 255) for v in norm]

        df = float(freqs[1] - freqs[0])
        peaks_raw: list[tuple[int, float, float]] = []
        for idx in find_peaks(power)[0]:
            i = int(idx)
            if i < 2 or power[i] <= 0:
                continue
            hz = _peak_freq(power, i, df)
            if f_lo <= hz < nyquist:
                peaks_raw.append((i, hz, float(power[i])))
        peaks_raw.sort(key=lambda item: item[2], reverse=True)
        strongest = peaks_raw[0][2] if peaks_raw else 1.0
        top_peaks = [
            {"hz": hz, "bpm": hz * 60, "strength": pwr / strongest}
            for _, hz, pwr in peaks_raw[:5]
        ]

        # Harmonic-aware ranking locks fundamentals instead of double-frequency 2nd harmonics.
        in_range = harmonic_rank_peaks(
            freqs,
            power,
            auto_lo,
            search_hi,
            noise_med,
            suppress_harmonics=face_on and mode == "color",
        )
        denom = max(noise_med, 1e-12)
        snr = (in_range[0][1] / denom) if in_range else 0.0

        # Pick up to `max_bands` distinct strong peaks (skip peaks already covered by another).
        strong_peaks: list[float] = []
        for hz, pwr, _score in in_range:
            if pwr / denom < _AUTO_SNR_MIN:
                continue
            if any(abs(hz - p) < max(0.2, p * 0.25) for p in strong_peaks):
                continue
            strong_peaks.append(hz)
            if len(strong_peaks) >= max_bands:
                break
        strong_peaks.sort()

        with self._lock:
            if self._config_version != start_version:
                return
            self._spec_range = (f_lo, round(f_hi, 2))
            self._spec_seq += 1
            self._spec_columns.append((self._spec_seq, column))
            self._peaks = top_peaks
            self._snr = snr
            self._hotspot_map = hotspot
            vitals_on = self._config.vitals

        if vitals_on and not motion_artifact:
            self._update_breath_spectrum(start_version)

        with self._lock:
            # Discard stale auto-tune output if user changed config concurrently.
            if (
                self._config_version != start_version
                or not self._config.auto_tune
                or not auto_tune
                or not in_range
                or motion_artifact
            ):
                return
            if strong_peaks:
                self._weak_ticks = 0
                was_locked = bool(self._locked_peaks)
                if not was_locked:
                    self._locked_peaks = list(strong_peaks)
                elif len(strong_peaks) == len(self._locked_peaks) and all(
                    abs(a - b) / max(b, 0.2) < 0.35
                    for a, b in zip(strong_peaks, self._locked_peaks, strict=True)
                ):
                    self._locked_peaks = [
                        0.7 * old + 0.3 * new
                        for old, new in zip(
                            self._locked_peaks, strong_peaks, strict=True
                        )
                    ]
                    self._candidate_peaks = []
                    self._candidate_hits = 0
                else:
                    # Require two consecutive matching ticks before adding/switching bands.
                    same_cand = len(strong_peaks) == len(self._candidate_peaks) and all(
                        abs(a - b) / max(b, 0.2) < 0.2
                        for a, b in zip(
                            strong_peaks, self._candidate_peaks, strict=True
                        )
                    )
                    if same_cand:
                        self._candidate_hits += 1
                    else:
                        self._candidate_peaks = list(strong_peaks)
                        self._candidate_hits = 1
                    if self._candidate_hits >= 2:
                        self._locked_peaks = list(strong_peaks)
                        self._candidate_peaks = []
                        self._candidate_hits = 0

                self._locked_hz = self._locked_peaks[0]
                raw_bands: list[tuple[float, float]] = []
                for hz in self._locked_peaks:
                    half = max(0.12, hz * 0.18)
                    lo = round(max(0.10, hz - half), 2)
                    hi = round(min(nyquist - 0.15, hz + half), 2)
                    if lo < hi:
                        raw_bands.append((lo, hi))
                if raw_bands:
                    merged = merge_bands(raw_bands)
                    cur = self._config.active_bands()
                    moved = len(merged) != len(cur) or any(
                        abs(a[0] - b[0]) >= 0.08 or abs(a[1] - b[1]) >= 0.08
                        for a, b in zip(merged, cur, strict=True)
                    )
                    if not was_locked or moved:
                        self._config.bands = merged
                        self._config.freq = merged[0]
                        self._config_version += 1
            elif snr < 2.0 and self._locked_peaks:
                self._weak_ticks += 1
                if self._weak_ticks >= 4:
                    self._locked_hz = None
                    self._locked_peaks = []
                    self._weak_ticks = 0

    def _update_breath_spectrum(self, start_version: int) -> None:
        """Estimate simultaneous breathing rate from chest/body motion outside the face."""
        with self._lock:
            if self._config_version != start_version or not self._config.vitals:
                return
            frames = list(self._history)
            times = list(self._history_times)
            fmask_small = self._latest_face_mask_small
            nominal_fps = self._nominal_fps
        if len(frames) < 25 or len(times) < 2:
            return
        elapsed = times[-1] - times[0]
        fps = (
            nominal_fps
            if nominal_fps is not None
            else ((len(times) - 1) / elapsed if elapsed > 0 else 0.0)
        )
        if fps <= 0:
            return
        body_weight: np.ndarray | None = None
        if fmask_small is not None and fmask_small.shape == frames[-1].shape:
            body = 1.0 - fmask_small
            if float(body.mean()) > 0.25:
                body_weight = body
        small: list[np.ndarray] = []
        for gray in frames:
            luma = gray.astype(np.float32)
            if body_weight is not None:
                luma = luma * body_weight
            while max(luma.shape) > 64:
                luma = cv2.pyrDown(luma)
            small.append(luma)
        freqs, power, _ = hotspot_power_spectrum(small, fps, *_BREATH_BAND)
        if len(freqs) < 4:
            return
        usable = power[2:]
        pos = usable[usable > 0]
        noise_med = float(np.median(pos)) if len(pos) else 1.0
        ranked = harmonic_rank_peaks(
            freqs, power, _BREATH_BAND[0], _BREATH_BAND[1], noise_med
        )
        if not ranked:
            return
        hz, pwr, _ = ranked[0]
        snr = pwr / max(noise_med, 1e-12)
        with self._lock:
            if self._config_version != start_version or not self._config.vitals:
                return
            self._breath_snr = snr
            if snr >= 2.2:
                self._breath_hz = (
                    hz if self._breath_hz is None else 0.7 * self._breath_hz + 0.3 * hz
                )

    def _render_xray(self, raw: np.ndarray, magnified: np.ndarray) -> np.ndarray:
        """Overlay smoothed per-pixel band amplitude as a glowing thermal heatmap."""
        delta = np.linalg.norm(
            magnified.astype(np.float32) - raw.astype(np.float32), axis=2
        )
        inst = cv2.GaussianBlur(delta, (0, 0), 3.0)
        if self._xray_energy is None or self._xray_energy.shape != inst.shape:
            self._xray_energy = inst
            self._xray_peak = max(12.0, float(np.percentile(inst, 99)))
        else:
            self._xray_energy = 0.72 * self._xray_energy + 0.28 * inst
            p99 = max(12.0, float(np.percentile(self._xray_energy, 99)))
            self._xray_peak = 0.92 * self._xray_peak + 0.08 * p99
        norm = np.clip(self._xray_energy / max(self._xray_peak, 1e-3), 0.0, 1.0)
        heat = cv2.applyColorMap(
            np.clip(norm * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO
        )
        base = (raw.astype(np.float32) * 0.48).astype(np.uint8)
        alpha = (np.power(norm, 0.85) * 0.85)[..., None].astype(np.float32)
        return _blend(base, heat, alpha)

    def _sample_breath_signal(
        self, gray: np.ndarray, fmask_small: np.ndarray | None
    ) -> float:
        g = gray.astype(np.float32)
        if fmask_small is not None and fmask_small.shape == g.shape:
            body = 1.0 - fmask_small
            if float(body.mean()) > 0.25:
                g = g * body
        total = float(g.sum())
        if total <= 0:
            return 0.0
        yy, xx = np.mgrid[: g.shape[0], : g.shape[1]]
        return float(((xx + yy) * g).sum() / total)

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
        active = cfg.active_bands()
        hi_max = max(hi for _, hi in active)
        if hi_max >= fps / 2:
            return None, (
                f"High frequency ({hi_max:g} Hz) must be below half the camera "
                f"rate ({fps / 2:.1f} Hz at {fps:.1f} fps)"
            )
        options: dict[str, Any] = {"order": cfg.order, "bands": active}
        if cfg.mode == "color":
            options["level"] = cfg.level
            options["chroma_attenuation"] = cfg.chroma_attenuation
            options["track_motion"] = cfg.track_motion
        else:
            options["sigma"] = max(cfg.sigma, 3.0) if cfg.denoise else cfg.sigma
            options["noise_floor"] = 0.015 if cfg.denoise else 0.0
            if cfg.levels is not None:
                options["levels"] = cfg.levels
        try:
            mag = Magnifier(
                fps,
                active[0],
                cfg.amplification,
                cfg.mode,
                stabilize=cfg.stabilize,
                side_by_side=False,
                region=None if cfg.face_mask else cfg.region,
                **options,
            )
        except ValueError as error:
            return None, str(error)
        return mag, None

    def _close_recorder(self, *, record_error: bool = True) -> None:
        if self._recorder is None:
            return
        rec, self._recorder = self._recorder, None
        try:
            rec.close()
        except OSError as error:
            if record_error:
                with self._lock:
                    self._want_recording = False
                    self._error = str(error)

    def _record_frame(self, frame: np.ndarray, fps: float) -> None:
        with self._lock:
            want = self._want_recording
            target = self._recording_path
        if not want:
            self._close_recorder()
            return
        if target is None or fps <= 0:
            return
        if self._recorder is not None and self._recorder.shape != frame.shape:
            self._close_recorder()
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
            self._close_recorder(record_error=False)
            with self._lock:
                self._want_recording = False
                self._error = str(error)

    def _switch_camera(self, source: CameraSource) -> bool:
        new_cap = _open_capture(source)
        if not new_cap.isOpened():
            new_cap.release()
            with self._lock:
                self._error = f"can't open camera {_redact_source(source)}"
            return False
        if self._capture is not None:
            self._capture.release()
        self._capture = new_cap
        return True

    def _reconnect_stream(self, source: CameraSource) -> np.ndarray | None:
        """Retry opening a network stream after a transient Wi-Fi/RTSP hiccup."""
        label = _redact_source(source)
        with self._lock:
            self._warning = f"Stream interrupted ({label}) — reconnecting…"
        for delay in _RECONNECT_DELAYS:
            if self._stop_event.wait(delay):
                return None
            if self._capture is not None:
                self._capture.release()
                self._capture = None
            new_cap = _open_capture(source)
            if new_cap.isOpened():
                ok, frame = new_cap.read()
                if ok and frame is not None:
                    self._capture = new_cap
                    with self._lock:
                        self._warning = None
                    return frame
            new_cap.release()
        return None

    def _build_wave_filters(self, cfg: _LiveConfig, fps: float) -> list[Bandpass]:
        filters: list[Bandpass] = []
        for lo, hi in cfg.active_bands():
            if 0 < lo < hi < fps / 2:
                filters.append(Bandpass(fps, lo, hi, cfg.order))
        return filters

    def _sample_signal(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        cfg: _LiveConfig,
        fmask: np.ndarray | None,
        fps: float,
    ) -> float | None:
        """Extract one 1-D raw signal sample for the live time-series waveform."""
        if cfg.face_mask and fmask is not None:
            sel = fmask > 0.35
            if not sel.any():
                return None
            if cfg.mode == "color":
                with self._lock:
                    recent = list(self._skin_rgb_series)[-max(12, round(1.8 * fps)) :]
                if len(recent) >= 12:
                    arr = np.asarray(recent, dtype=np.float32)
                    rgb = arr[:, 1:4]
                    bg = arr[:, 4]
                    if float(bg.mean()) > 1.0:
                        rgb = cancel_background_exposure(rgb, bg)
                    pos = pos_pulse_signal(rgb, fps)
                    return float(pos[-1]) * 100.0
                return float(-frame[..., 1][sel].mean())
            ys, xs = np.nonzero(sel)
            vals = frame[..., 1][sel].astype(np.float32)
            total = float(vals.sum())
            return float(((xs + ys) * vals).sum() / total) if total > 0 else 0.0

        patch_bgr = frame
        patch_gray = gray
        if cfg.region is not None:
            x, y, w, h = cfg.region
            patch_bgr = frame[y : y + h, x : x + w]
            fh, fw = frame.shape[:2]
            gh, gw = gray.shape
            gx1 = max(0, min(gw - 1, round(x * gw / fw)))
            gy1 = max(0, min(gh - 1, round(y * gh / fh)))
            gx2 = max(gx1 + 1, min(gw, round((x + w) * gw / fw)))
            gy2 = max(gy1 + 1, min(gh, round((y + h) * gh / fh)))
            patch_gray = gray[gy1:gy2, gx1:gx2]
        if cfg.mode == "color":
            if patch_bgr.size == 0:
                return None
            val = float(-patch_bgr[..., 1].mean())
            return val if math.isfinite(val) else None
        if patch_gray.size == 0:
            return None
        g = patch_gray.astype(np.float32)
        with self._lock:
            hotspot = self._hotspot_map
        if hotspot is not None:
            hw = cv2.resize(
                hotspot, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR
            )
            g = g * hw
        total = float(g.sum())
        if total <= 0:
            return 0.0
        yy, xx = np.mgrid[: g.shape[0], : g.shape[1]]
        return float(((xx + yy) * g).sum() / total)

    def _run(self) -> None:
        active_camera = self._config.camera
        active_camera_label = self._camera_label
        active_camera_id = self._camera_id
        mag: Magnifier | None = None
        breath_mag: Magnifier | None = None
        breath_wave_filter: Bandpass | None = None
        wave_filters: list[Bandpass] = []
        face_tracker: FaceTracker | None = None
        baby_tracker: BabyTracker | None = None
        locked_baby_zoom: tuple[float, float, float, float] | None = None
        prev_crop: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        prev_frame_shape: tuple[int, int] | None = None
        built_version = -1
        built_fps = 0.0
        nominal_fps = _stream_nominal_fps(self._capture, active_camera)
        with self._lock:
            self._nominal_fps = nominal_fps
        timestamps: deque[float] = deque(
            maxlen=120
            if (active_camera is not None and _is_network_stream(active_camera))
            else 30
        )
        warmup = 0
        was_paused = False
        prev_gray: np.ndarray | None = None
        prev_face_center: tuple[float, float] | None = None
        start_time = time.perf_counter()
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    paused = self._config.paused
                    target_cam = self._config.camera
                    target_label = self._camera_label
                    target_id = self._camera_id
                    max_width = self._config.max_width
                    version = self._config_version
                    want_rec = self._want_recording
                    cfg = _LiveConfig(**self._config.__dict__)

                if target_cam is None:
                    if self._capture is not None:
                        self._capture.release()
                        self._capture = None
                    if active_camera is not None:
                        active_camera = None
                        active_camera_label = None
                        active_camera_id = None
                        nominal_fps = None
                        warmup = 0
                        was_paused = False
                        built_version = -1
                        prev_crop = (0.0, 0.0, 1.0, 1.0)
                        prev_frame_shape = None
                        timestamps.clear()
                        mag = None
                        breath_mag = None
                        prev_gray = None
                        prev_face_center = None
                        locked_baby_zoom = None
                        if face_tracker is not None:
                            face_tracker.reset()
                        if baby_tracker is not None:
                            baby_tracker.reset()
                        self._close_recorder(record_error=False)
                        with self._lock:
                            self._want_recording = False
                            self._config.paused = False
                            self._nominal_fps = None
                            self._fps = 0.0
                            self._frame_size = None
                            self._history.clear()
                            self._history_times.clear()
                            self._baby_history.clear()
                            self._spec_columns.clear()
                            self._wave_samples.clear()
                            self._skin_rgb_series.clear()
                            self._hotspot_map = None
                            self._locked_hz = None
                            self._locked_peaks = []
                            self._breath_hz = None
                            self._faces_detected = 0
                            self._baby_detected = False
                            self._breathing_spot_locked = False
                            self._zoom_factor = 1.0
                            self._dark_hint = None
                            self._warning = None
                        with self._frame_cond:
                            self._jpeg = None
                            self._frame_seq += 1
                            self._frame_cond.notify_all()
                    time.sleep(0.05)
                    continue

                if paused:
                    was_paused = True
                    if not want_rec:
                        self._close_recorder()
                    time.sleep(0.03)
                    continue

                if was_paused:
                    was_paused = False
                    timestamps.clear()
                    built_version = -1
                    mag = None
                    breath_mag = None
                    prev_gray = None
                    prev_face_center = None
                    with self._lock:
                        self._history.clear()
                        self._history_times.clear()
                        self._baby_history.clear()
                        self._skin_rgb_series.clear()
                        self._hotspot_map = None

                if target_cam != active_camera or self._capture is None:
                    self._close_recorder()
                    with self._lock:
                        if (
                            self._want_recording
                            and active_camera is not None
                            and target_cam != active_camera
                        ):
                            self._want_recording = False
                    if self._switch_camera(target_cam):
                        active_camera = target_cam
                        active_camera_label = target_label
                        active_camera_id = target_id
                        nominal_fps = _stream_nominal_fps(self._capture, active_camera)
                        warmup = 0
                        built_version = -1
                        prev_crop = (0.0, 0.0, 1.0, 1.0)
                        prev_frame_shape = None
                        timestamps = deque(
                            maxlen=120 if _is_network_stream(active_camera) else 30
                        )
                        mag = None
                        breath_mag = None
                        prev_gray = None
                        prev_face_center = None
                        locked_baby_zoom = None
                        if face_tracker is not None:
                            face_tracker.reset()
                        if baby_tracker is not None:
                            baby_tracker.reset()
                        with self._lock:
                            self._nominal_fps = nominal_fps
                            self._history.clear()
                            self._history_times.clear()
                            self._baby_history.clear()
                            self._spec_columns.clear()
                            self._wave_samples.clear()
                            self._skin_rgb_series.clear()
                            self._hotspot_map = None
                            self._locked_hz = None
                            self._locked_peaks = []
                            self._dark_hint = None
                    else:
                        with self._lock:
                            # Only revert if user has not already picked a different source.
                            if self._config.camera == target_cam:
                                self._config.camera = active_camera
                                self._camera_label = active_camera_label
                                self._camera_id = active_camera_id
                        if self._capture is None:
                            time.sleep(0.05)
                            continue

                assert self._capture is not None
                assert active_camera is not None
                ok, raw_frame = self._capture.read()
                if not ok:
                    if _is_network_stream(active_camera):
                        recovered = self._reconnect_stream(active_camera)
                        if recovered is not None:
                            raw_frame = recovered
                            nominal_fps = _stream_nominal_fps(
                                self._capture, active_camera
                            )
                            timestamps.clear()
                            built_version = -1
                            mag = None
                            breath_mag = None
                            prev_gray = None
                            prev_face_center = None
                            with self._lock:
                                self._nominal_fps = nominal_fps
                                self._history.clear()
                                self._history_times.clear()
                                self._baby_history.clear()
                                self._skin_rgb_series.clear()
                                self._hotspot_map = None
                        elif self._stop_event.is_set():
                            break
                        else:
                            self._fatal = OSError(
                                f"lost connection to {_redact_source(active_camera)}"
                            )
                            self._stop_event.set()
                            break
                    else:
                        self._fatal = OSError("the camera stopped sending video")
                        self._stop_event.set()
                        break

                now = time.perf_counter()

                # Baby detection runs on a full-frame preview so it tracks across the whole crib
                # even while digitally zoomed onto the baby at full native resolution.
                baby_person: PersonBox | None = None
                baby_spot: BreathingSpot | None = None
                if cfg.baby_track:
                    if baby_tracker is None:
                        baby_tracker = BabyTracker(detect_every=15)
                    preview = _downscale(raw_frame, min(max_width, 640))
                    _, baby_person, baby_spot = baby_tracker.update(preview)
                    b_gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY).astype(
                        np.float32
                    )
                    while max(b_gray.shape) > 64:
                        b_gray = cv2.pyrDown(b_gray)
                    with self._lock:
                        if (
                            self._baby_history
                            and self._baby_history[-1].shape != b_gray.shape
                        ):
                            self._baby_history.clear()
                        self._baby_history.append(b_gray)
                        self._baby_detected = baby_person is not None
                        self._breathing_spot_locked = baby_spot is not None
                    if cfg.zoom_roi and cfg.zoom_box is None:
                        zb = baby_tracker.zoom_box()
                        if zb is not None:
                            if locked_baby_zoom is None:
                                locked_baby_zoom = zb
                            else:
                                ox = locked_baby_zoom[0] + 0.5 * locked_baby_zoom[2]
                                oy = locked_baby_zoom[1] + 0.5 * locked_baby_zoom[3]
                                nx = zb[0] + 0.5 * zb[2]
                                ny = zb[1] + 0.5 * zb[3]
                                # Only re-frame if baby moved significantly so filter stays calm.
                                if (
                                    math.hypot(nx - ox, ny - oy) > 0.12
                                    or abs(zb[2] - locked_baby_zoom[2]) > 0.15
                                ):
                                    locked_baby_zoom = zb
                    else:
                        locked_baby_zoom = None
                else:
                    locked_baby_zoom = None
                    if baby_tracker is not None:
                        baby_tracker.reset()

                # Apply lossless native-resolution crop BEFORE downscaling when zooming.
                zoom_target = (
                    cfg.zoom_box
                    if cfg.zoom_box is not None
                    else (locked_baby_zoom if cfg.zoom_roi else None)
                )
                if zoom_target is not None:
                    cropped, active_crop, zoom_factor = _crop_native_box(
                        raw_frame, zoom_target
                    )
                    frame = _downscale(cropped, max_width)
                else:
                    active_crop = (0.0, 0.0, 1.0, 1.0)
                    zoom_factor = 1.0
                    frame = _downscale(raw_frame, max_width)

                h, w = frame.shape[:2]

                # Reset temporal state whenever the zoom crop or frame geometry changes
                # (prevents mixed-shape crashes and cross-cut filter ghosts).
                if active_crop != prev_crop or (
                    prev_frame_shape is not None and prev_frame_shape != (h, w)
                ):
                    built_version = -1
                    mag = None
                    breath_mag = None
                    prev_gray = None
                    prev_face_center = None
                    if face_tracker is not None:
                        face_tracker.reset()
                    with self._lock:
                        self._history.clear()
                        self._history_times.clear()
                        self._skin_rgb_series.clear()
                        self._hotspot_map = None
                prev_crop = active_crop
                prev_frame_shape = (h, w)

                # Project baby boxes into the active (possibly zoomed) viewport.
                view_person: PersonBox | None = None
                view_spot: BreathingSpot | None = None
                bmask: np.ndarray | None = None
                if cfg.baby_track and (
                    baby_person is not None or baby_spot is not None
                ):
                    if baby_person is not None:
                        view_person = PersonBox(
                            box=_project_box(baby_person.box, active_crop),
                            score=baby_person.score,
                        )
                    if baby_spot is not None:
                        pbox = _project_box(baby_spot.box, active_crop)
                        view_spot = BreathingSpot(
                            box=pbox,
                            center=(pbox[0] + 0.5 * pbox[2], pbox[1] + 0.5 * pbox[3]),
                            hz=baby_spot.hz,
                            snr=baby_spot.snr,
                        )
                    bmask = build_baby_mask((h, w), view_person, view_spot)

                # Save a tiny grayscale copy for live spectrogram and frequency honing.
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hist_scale = _HISTORY_MAX_SIDE / max(w, h)
                if hist_scale < 1:
                    gray = cv2.resize(
                        gray,
                        (
                            max(1, round(w * hist_scale)),
                            max(1, round(h * hist_scale)),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )

                warmup += 1
                if warmup == 10 and isinstance(active_camera, int):
                    _lock_exposure(self._capture)
                if warmup >= 15:
                    dark = float(gray.mean()) < 1.0
                    if dark:
                        hint = (
                            f"Stream {_redact_source(active_camera)} looks completely dark."
                            if isinstance(active_camera, str)
                            else (
                                f"Camera {active_camera} looks completely dark — try switching "
                                "cameras above (on macOS, index 0 is often iPhone Continuity Camera)."
                            )
                        )
                    else:
                        hint = None
                    with self._lock:
                        self._dark_hint = hint

                timestamps.append(now)
                measured_fps = (
                    (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
                    if len(timestamps) >= 5 and timestamps[-1] > timestamps[0]
                    else 0.0
                )
                effective_fps = nominal_fps if nominal_fps is not None else measured_fps

                fmask: np.ndarray | None = None
                face_motion = 0.0
                if cfg.face_mask:
                    if face_tracker is None:
                        face_tracker = FaceTracker(detect_every=3)
                    fmask, detected_faces = face_tracker.update(
                        frame, skin=cfg.skin_only
                    )
                    if detected_faces:
                        c0 = detected_faces[0].center
                        if prev_face_center is not None:
                            size = max(
                                detected_faces[0].box[2], detected_faces[0].box[3], 1.0
                            )
                            face_motion = (
                                math.hypot(
                                    c0[0] - prev_face_center[0],
                                    c0[1] - prev_face_center[1],
                                )
                                / size
                            )
                        prev_face_center = c0
                    else:
                        prev_face_center = None
                    small_fmask = (
                        cv2.resize(
                            fmask,
                            (gray.shape[1], gray.shape[0]),
                            interpolation=cv2.INTER_AREA,
                        )
                        if detected_faces
                        else None
                    )
                    skin_sample: tuple[float, float, float, float, float] | None = None
                    if detected_faces:
                        weights = fmask > 0.35
                        if weights.any():
                            bgr_mean = frame[weights].mean(axis=0)
                            bg_sel = fmask < 0.05
                            bg_luma = (
                                float(frame[bg_sel].mean()) if bg_sel.any() else 0.0
                            )
                            skin_sample = (
                                now,
                                float(bgr_mean[2]),
                                float(bgr_mean[1]),
                                float(bgr_mean[0]),
                                bg_luma,
                            )
                    with self._lock:
                        self._faces_detected = len(detected_faces)
                        self._latest_face_mask_small = small_fmask
                        if skin_sample is not None:
                            self._skin_rgb_series.append(skin_sample)
                        elif not detected_faces:
                            self._skin_rgb_series.clear()
                elif face_tracker is not None:
                    face_tracker.reset()
                    prev_face_center = None

                scene_motion = (
                    spatial_motion_score(prev_gray, gray)
                    if prev_gray is not None
                    else 0.0
                )
                prev_gray = gray
                if scene_motion > 0.035 or face_motion > 0.025:
                    self._motion_hold_until = now + 0.6
                motion_artifact = now < self._motion_hold_until

                with self._lock:
                    self._frame_size = (w, h)
                    self._active_crop = active_crop
                    self._zoom_factor = zoom_factor
                    if self._history and self._history[-1].shape != gray.shape:
                        self._history.clear()
                        self._history_times.clear()
                    self._history.append(gray)
                    self._history_times.append(now)
                    self._motion_artifact = motion_artifact
                    if effective_fps > 0:
                        self._fps = effective_fps

                if warmup > 10 and effective_fps > 0:
                    self._update_spectrum(now, baby_tracker=baby_tracker)
                    # Re-read version/cfg in case auto-tune honed the frequency band.
                    with self._lock:
                        version = self._config_version
                        cfg = _LiveConfig(**self._config.__dict__)

                out = frame
                if warmup > 10 and effective_fps > 0:
                    drift_tol = 0.35 if _is_network_stream(active_camera) else 0.2
                    fps_drifted = (
                        nominal_fps is None
                        and built_fps > 0
                        and abs(effective_fps - built_fps) / built_fps > drift_tol
                    )
                    if version != built_version or fps_drifted:
                        mag, warning = self._build_magnifier(cfg, effective_fps)
                        wave_filters = self._build_wave_filters(cfg, effective_fps)
                        if cfg.vitals and _BREATH_BAND[1] < effective_fps / 2:
                            breath_mag = Magnifier(
                                effective_fps,
                                _BREATH_BAND,
                                18.0,
                                "motion",
                                sigma=3.0,
                                noise_floor=0.015 if cfg.denoise else 0.0,
                            )
                            breath_wave_filter = Bandpass(
                                effective_fps, _BREATH_BAND[0], _BREATH_BAND[1], 1
                            )
                        else:
                            breath_mag = None
                            breath_wave_filter = None
                        built_version = version
                        built_fps = effective_fps
                        with self._lock:
                            self._warning = warning
                    if wave_filters:
                        raw_sig = self._sample_signal(
                            frame, gray, cfg, fmask, effective_fps
                        )
                        vals: list[float] | None = None
                        if cfg.vitals:
                            p_val = (
                                round(
                                    float(
                                        wave_filters[0](
                                            np.array([raw_sig], dtype=np.float32)
                                        )[0]
                                    ),
                                    4,
                                )
                                if raw_sig is not None
                                else 0.0
                            )
                            b_raw = self._sample_breath_signal(
                                gray, self._latest_face_mask_small
                            )
                            b_val = (
                                round(
                                    float(
                                        breath_wave_filter(
                                            np.array([b_raw], dtype=np.float32)
                                        )[0]
                                    ),
                                    4,
                                )
                                if breath_wave_filter is not None
                                else 0.0
                            )
                            vals = [p_val, b_val]
                        elif raw_sig is not None:
                            sample = np.array([raw_sig], dtype=np.float32)
                            vals = [round(float(f(sample)[0]), 4) for f in wave_filters]
                        if vals is not None and all(math.isfinite(v) for v in vals):
                            with self._lock:
                                self._wave_seq += 1
                                self._wave_samples.append(
                                    (
                                        self._wave_seq,
                                        now - start_time,
                                        vals,
                                        motion_artifact,
                                    )
                                )
                    if mag is not None:
                        feed = (
                            cv2.GaussianBlur(frame, (3, 3), 0.7)
                            if cfg.denoise
                            else frame
                        )
                        try:
                            out = mag(feed)
                        except ValueError as error:
                            mag = None
                            with self._lock:
                                self._warning = str(error)
                            out = frame
                        if cfg.vitals and breath_mag is not None:
                            try:
                                breath_out = breath_mag(feed)
                            except ValueError:
                                breath_out = frame
                            out = (
                                _blend(breath_out, out, fmask[..., None])
                                if fmask is not None
                                else out
                            )
                        elif cfg.face_mask and fmask is not None:
                            out = _blend(frame, out, fmask[..., None])
                        elif cfg.baby_track and bmask is not None:
                            out = _blend(frame, out, bmask[..., None])
                        if cfg.xray:
                            out = self._render_xray(frame, out)
                        else:
                            self._xray_energy = None
                        if cfg.face_mask and fmask is not None and cfg.face_overlay:
                            out = draw_face_overlay(out, fmask)
                        elif (
                            cfg.baby_track
                            and cfg.face_overlay
                            and (view_person is not None or view_spot is not None)
                        ):
                            out = draw_baby_overlay(out, view_person, view_spot)
                        if cfg.split_pos is not None and not cfg.side_by_side:
                            sx = max(1, min(w - 1, round(w * cfg.split_pos)))
                            out = np.hstack([frame[:, :sx], out[:, sx:]])
                        elif cfg.side_by_side:
                            out = np.hstack([frame, out])
                    elif cfg.side_by_side:
                        out = np.hstack([frame, frame])

                self._publish(out)
                with self._lock:
                    self._frames_shown += 1
                if warmup > 10 and effective_fps > 0:
                    self._record_frame(out, effective_fps)
        finally:
            if self._recorder is not None:
                with suppress(OSError):
                    self._recorder.close()
                self._recorder = None
            if self._capture is not None:
                self._capture.release()
                self._capture = None
            with self._frame_cond:
                self._frame_cond.notify_all()


_MAX_JSON_BODY = 65_536


def _is_valid_host(host: str | None, port: int) -> bool:
    """Reject DNS-rebinding requests whose Host header isn't this local server."""
    if not host:
        return True
    low = host.strip().lower()
    allowed = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
    if port == 80:
        allowed |= {"127.0.0.1", "localhost", "[::1]"}
    return low in allowed


def _is_local_origin(origin: str | None, port: int) -> bool:
    if not origin:
        return True
    parsed = urlparse(origin)
    try:
        origin_port = parsed.port if parsed.port is not None else 80
    except ValueError:
        return False
    return (
        parsed.scheme == "http"
        and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        and origin_port == port
    )


def _make_handler(session: _CameraSession) -> type[BaseHTTPRequestHandler]:
    html_bytes = HTML.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _server_port(self) -> int:
            return int(getattr(self.server, "server_port", 0))

        def _check_request_origin(self, *, require_origin: bool = False) -> bool:
            port = self._server_port()
            if not _is_valid_host(self.headers.get("Host"), port):
                self._send_json({"error": "forbidden host"}, HTTPStatus.FORBIDDEN)
                return False
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                self._send_json(
                    {"error": "forbidden cross-site request"}, HTTPStatus.FORBIDDEN
                )
                return False
            if require_origin and not _is_local_origin(
                self.headers.get("Origin"), port
            ):
                self._send_json({"error": "forbidden origin"}, HTTPStatus.FORBIDDEN)
                return False
            return True

        def _send_json(
            self, payload: dict[str, Any], status: int = HTTPStatus.OK
        ) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > _MAX_JSON_BODY:
                raise ValueError(f"request body too large (max {_MAX_JSON_BODY} bytes)")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise TypeError("expected a JSON object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_request_origin():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif path == "/api/state":
                self._send_json(session.state())
            elif path == "/api/spectrum":
                qs = parse_qs(parsed.query)
                try:
                    since = int(qs.get("since", ["0"])[0])
                    wave_since = int(qs.get("wave_since", ["0"])[0])
                except ValueError:
                    self._send_json(
                        {"error": "since and wave_since must be integers"},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                self._send_json(session.spectrum(since=since, wave_since=wave_since))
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
            if not self._check_request_origin(require_origin=True):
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
                elif path == "/api/reolink/discover":
                    raw_host = body.get("host")
                    raw_user = body.get("username")
                    raw_pass = body.get("password")
                    self._send_json(
                        session.discover_reolink(
                            raw_host if isinstance(raw_host, str) else "",
                            raw_user if isinstance(raw_user, str) else "admin",
                            raw_pass if isinstance(raw_pass, str) else "",
                        )
                    )
                elif path == "/api/record":
                    self._send_json(session.set_recording(bool(body.get("recording"))))
                elif path == "/api/stop":
                    self._send_json({"stopped": True})
                    threading.Thread(target=session.stop, daemon=True).start()
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except (
                ValueError,
                TypeError,
                KeyError,
                PermissionError,
                OSError,
                json.JSONDecodeError,
            ) as error:
                self._send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    return Handler


def _macos_cameras() -> list[tuple[int, str, str]]:
    """Return [(index, localized_name, device_type), ...] in OpenCV's AVFoundation order."""
    if sys.platform != "darwin":
        return []
    try:
        objc_path = ctypes.util.find_library("objc")
        if not objc_path:
            return []
        objc = ctypes.cdll.LoadLibrary(objc_path)
        avf = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/AVFoundation.framework/AVFoundation"
        )
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]

        def msg(obj, sel, *args, restype=ctypes.c_void_p, argtypes=()):
            fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(
                ("objc_msgSend", objc)
            )
            return fn(obj, objc.sel_registerName(sel.encode()), *args)

        def from_nsstr(ptr: int | None) -> str:
            if not ptr:
                return ""
            raw = msg(ptr, "UTF8String", restype=ctypes.c_char_p)
            return raw.decode("utf-8", errors="replace") if raw else ""

        av_cls = objc.objc_getClass(b"AVCaptureDevice")
        # Match OpenCV cap_avfoundation_mac.mm: video devices followed by muxed devices.
        devices: list[tuple[int, str, str]] = []
        for sym_name in ("AVMediaTypeVideo", "AVMediaTypeMuxed"):
            media_type = ctypes.c_void_p.in_dll(avf, sym_name).value
            arr = msg(
                av_cls,
                "devicesWithMediaType:",
                media_type,
                argtypes=(ctypes.c_void_p,),
            )
            if not arr:
                continue
            count = msg(arr, "count", restype=ctypes.c_ulong)
            for i in range(count):
                dev = msg(arr, "objectAtIndex:", i, argtypes=(ctypes.c_ulong,))
                name = from_nsstr(msg(dev, "localizedName"))
                dtype = from_nsstr(msg(dev, "deviceType"))
                devices.append((len(devices), name, dtype))
    except (OSError, AttributeError, ValueError):
        return []
    return devices


def _pick_default_camera(devices: list[tuple[int, str, str]]) -> int:
    """Prefer a built-in camera (avoiding iPhone Continuity / Desk View cameras) when available."""
    for idx, name, dtype in devices:
        low_name = name.lower()
        if "desk view" in low_name or "continuity" in dtype.lower():
            continue
        if "builtin" in dtype.lower():
            return idx
    for idx, name, dtype in devices:
        low_name = name.lower()
        if "iphone" not in low_name and "continuity" not in dtype.lower():
            return idx
    return 0


def default_camera() -> int:
    """Best default camera index (prefers built-in camera over iPhone Continuity on macOS)."""
    return _pick_default_camera(_macos_cameras())


def _list_cameras() -> list[dict[str, Any]]:
    return [{"index": idx, "name": name} for idx, name, _ in _macos_cameras()]


def magnify_camera(
    freq: tuple[float, float] = (0.4, 3.0),
    amplification: float | None = None,
    mode: Mode = "motion",
    *,
    camera: CameraSource | None = None,
    auto_start: bool = True,
    output: str | Path | None = None,
    max_width: int = _MAX_WIDTH,
    port: int = 0,
    open_browser: bool = True,
    on_ready: Callable[[str], object] | None = None,
    auto_tune: bool = True,
    denoise: bool = True,
    preset: str | None = None,
    **options,
) -> int:
    """Launch a real-time browser UI for live webcam or IP/RTSP camera magnification.

    Works on macOS, Windows, and Linux — including with `opencv-python-headless`.
    Pass a local camera index (`0`, `1`, ...) or a network stream URL such as a Reolink
    RTSP feed (`rtsp://user:pass@192.168.1.x:554/h264Preview_01_main`). Set
    `auto_start=False` (default in the CLI when `--camera` is omitted) to open the UI
    idle without turning on any camera until the user picks a local, Reolink, or RTSP
    source. Returns frames processed.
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

    resolved_camera: CameraSource | None
    if camera is None and not auto_start:
        resolved_camera = None
    else:
        resolved_camera = (
            default_camera() if camera is None else _parse_camera_source(camera)
        )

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
        auto_tune=auto_tune,
        denoise=denoise,
        auto_range=_PRESET_SEARCH_RANGES.get(preset, (0.15, 6.0))
        if preset
        else (0.15, 6.0),
        active_preset=preset,
        face_mask=preset in ("pulse", "vitals"),
        track_motion=preset in ("pulse", "vitals"),
        vitals=preset == "vitals",
        baby_track=preset == "baby-breathing",
        zoom_roi=preset == "baby-breathing",
        camera=resolved_camera,
        max_width=max_width,
    )

    capture: cv2.VideoCapture | None = None
    if resolved_camera is not None:
        capture = _open_capture(resolved_camera)
        if not capture.isOpened():
            capture.release()
            label = _redact_source(resolved_camera)
            if _is_network_stream(resolved_camera):
                raise OSError(
                    f"can't open stream {label}: check the URL, password, network reachability, "
                    "and that RTSP is enabled on the camera"
                )
            raise OSError(
                f"can't open camera {label}: check that it is connected, not in use, "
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
