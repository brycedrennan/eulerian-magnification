"""Real-time baby/crib detection combining NanoDet person detection and breathing-spot physics."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import scipy.fft
from scipy.signal import detrend

from eulerian_magnification.api import _peak_freq
from eulerian_magnification.signal import noise_floor_median

_NANODET_PATH = (
    Path(__file__).parent / "models" / "object_detection_nanodet_2022nov.onnx"
)
_INPUT_SIZE = 416
_MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32).reshape(1, 1, 3)
_STD = np.array([57.375, 57.12, 58.395], dtype=np.float32).reshape(1, 1, 3)
_PROJ = np.arange(8, dtype=np.float32)
_ANCHOR_STRIDES = {2704: 8, 676: 16, 169: 32, 49: 64}
_PERSON_CLASS_ID = 0


@dataclass(frozen=True)
class PersonBox:
    """Detected person bounding box in normalized [0, 1] frame coordinates."""

    box: tuple[float, float, float, float]  # x, y, w, h in [0, 1]
    score: float

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return (x + 0.5 * w, y + 0.5 * h)

    @property
    def area(self) -> float:
        return self.box[2] * self.box[3]


@dataclass(frozen=True)
class BreathingSpot:
    """Localized rhythmic breathing region in normalized [0, 1] frame coordinates."""

    box: tuple[float, float, float, float]  # x, y, w, h in [0, 1]
    center: tuple[float, float]
    hz: float
    snr: float


def _blend_box(
    old: tuple[float, float, float, float],
    new: tuple[float, float, float, float],
    alpha: float,
) -> tuple[float, float, float, float]:
    return (
        (1.0 - alpha) * old[0] + alpha * new[0],
        (1.0 - alpha) * old[1] + alpha * new[1],
        (1.0 - alpha) * old[2] + alpha * new[2],
        (1.0 - alpha) * old[3] + alpha * new[3],
    )


def _adaptive_alpha(base: float, disp: float) -> float:
    if base >= 1.0:
        return 1.0
    t = min(1.0, max(0.0, (disp - 0.006) / 0.04))
    return base * (0.15 + 0.85 * t)


class PersonDetector:
    """Lightweight OpenCV-DNN person detector using bundled NanoDet-Plus ONNX (Apache 2.0)."""

    def __init__(
        self,
        *,
        score_threshold: float = 0.28,
        iou_threshold: float = 0.55,
    ) -> None:
        if not 0 < score_threshold < 1:
            raise ValueError(
                f"score_threshold must be between 0 and 1, got {score_threshold}"
            )
        self._score_threshold = score_threshold
        self._iou_threshold = iou_threshold
        self._net: cv2.dnn.Net | None = None
        self._out_names: Sequence[str] = ()

    def _get_net(self) -> tuple[cv2.dnn.Net, Sequence[str]]:
        if self._net is None:
            if not _NANODET_PATH.is_file():
                raise FileNotFoundError(f"person model not found: {_NANODET_PATH}")
            self._net = cv2.dnn.readNetFromONNX(str(_NANODET_PATH))
            self._out_names = self._net.getUnconnectedOutLayersNames()
        return self._net, self._out_names

    def detect(self, frame: np.ndarray) -> list[PersonBox]:
        """Detect people in a uint8 BGR frame and return boxes in normalized `[0, 1]` coords."""
        h, w = frame.shape[:2]
        if h < 8 or w < 8:
            return []
        scale = min(_INPUT_SIZE / w, _INPUT_SIZE / h)
        nw = max(1, round(w * scale))
        nh = max(1, round(h * scale))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((_INPUT_SIZE, _INPUT_SIZE, 3), dtype=np.uint8)
        canvas[:nh, :nw] = resized

        norm = (canvas.astype(np.float32) - _MEAN) / _STD
        blob = cv2.dnn.blobFromImage(norm)
        net, out_names = self._get_net()
        net.setInput(blob)
        outs = net.forward(out_names)

        by_n: dict[int, dict[int, np.ndarray]] = {}
        for out in outs:
            arr = np.asarray(out, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr.squeeze(0)
            by_n.setdefault(arr.shape[0], {})[arr.shape[1]] = arr

        boxes_xywh: list[list[float]] = []
        scores: list[float] = []
        for n_anchors, pair in by_n.items():
            stride = _ANCHOR_STRIDES.get(n_anchors)
            if stride is None or 80 not in pair or 32 not in pair:
                continue
            cls_s = pair[80]
            box_p = pair[32]
            p_scores = cls_s[:, _PERSON_CLASS_ID]
            hits = np.nonzero(p_scores >= self._score_threshold)[0]
            if not len(hits):
                continue
            side = round(math.sqrt(n_anchors))
            for idx in hits:
                i = int(idx)
                row, col = divmod(i, side)
                cx = col * stride + 0.5 * (stride - 1)
                cy = row * stride + 0.5 * (stride - 1)
                bp = box_p[i].reshape(4, 8)
                bp = np.exp(bp - bp.max(axis=1, keepdims=True))
                dist = (bp / bp.sum(axis=1, keepdims=True)) @ _PROJ * stride
                x1 = max(0.0, min(float(w), (cx - float(dist[0])) / scale))
                y1 = max(0.0, min(float(h), (cy - float(dist[1])) / scale))
                x2 = max(0.0, min(float(w), (cx + float(dist[2])) / scale))
                y2 = max(0.0, min(float(h), (cy + float(dist[3])) / scale))
                bw, bh = x2 - x1, y2 - y1
                if bw >= 8.0 and bh >= 8.0:
                    boxes_xywh.append([x1, y1, bw, bh])
                    scores.append(float(p_scores[i]))

        if not boxes_xywh:
            return []
        keep = cv2.dnn.NMSBoxes(
            boxes_xywh, scores, self._score_threshold, self._iou_threshold
        )
        results: list[PersonBox] = []
        for k in np.asarray(keep).ravel().tolist():
            x1, y1, bw, bh = boxes_xywh[k]
            results.append(
                PersonBox(
                    box=(x1 / w, y1 / h, bw / w, bh / h),
                    score=scores[k],
                )
            )
        results.sort(key=lambda b: b.score * math.sqrt(max(b.area, 1e-4)), reverse=True)
        return results


def find_breathing_spot(
    frames: Sequence[np.ndarray] | np.ndarray,
    fps: float,
    *,
    f_lo: float = 0.25,
    f_hi: float = 1.05,
    search_box: tuple[float, float, float, float] | None = None,
    min_snr: float = 4.5,
) -> BreathingSpot | None:
    """Locate the single strongest localized breathing blob after cancelling I-frame flicker.

    Works in dark IR night vision and through swaddles/blankets without needing a visible
    face or person silhouette. Cancels full-frame H.264/H.265 keyframe pulses via
    per-frequency spatial median normalization before scoring narrow-band coherence.
    """
    stack = np.asarray(frames, dtype=np.float32)
    if stack.ndim != 3 or len(stack) < 20:
        return None
    n, h, w = stack.shape
    if h < 8 or w < 8 or fps <= 0 or f_hi >= fps / 2:
        return None

    # 1. Remove per-frame brightness shifts and compute per-pixel temporal spectrum.
    centered = stack - stack.mean(axis=(1, 2), keepdims=True)
    win = np.hanning(n).astype(np.float32)[:, None, None]
    detrended = detrend(centered - centered[0:1], axis=0, type="linear") * win
    freqs = scipy.fft.rfftfreq(n, d=1.0 / fps)
    spec_px = np.abs(scipy.fft.rfft(detrended, axis=0)) ** 2

    in_band = (freqs >= f_lo) & (freqs <= f_hi)
    band_indices = np.nonzero(in_band)[0]
    if len(band_indices) < 2:
        return None

    # 2. Per-frequency spatial median normalization kills frame-wide H.264 I-frame pulsing.
    bg_spec = np.median(spec_px, axis=(1, 2), keepdims=True)
    excess = np.maximum(0.0, spec_px - bg_spec)
    rel_band = excess[in_band] / (bg_spec[in_band] + 1e-6)

    # Peak relative SNR per pixel + narrow-band coherence (rejects flat broadband jitter).
    peak_snr = rel_band.max(axis=0)
    med_band = np.median(rel_band, axis=0) + 1e-3
    coherence = np.clip(peak_snr / med_band, 1.0, 12.0) / 4.0
    score_map = cv2.GaussianBlur((peak_snr * coherence).astype(np.float32), (0, 0), 1.6)

    if search_box is not None:
        sx, sy, sw, sh = search_box
        pad_x, pad_y = 0.15 * sw, 0.15 * sh
        x1 = max(0, math.floor((sx - pad_x) * w))
        y1 = max(0, math.floor((sy - pad_y) * h))
        x2 = min(w, math.ceil((sx + sw + pad_x) * w))
        y2 = min(h, math.ceil((sy + sh + pad_y) * h))
        if x2 > x1 + 2 and y2 > y1 + 2:
            mask = np.zeros((h, w), dtype=np.float32)
            mask[y1:y2, x1:x2] = 1.0
            score_map = score_map * mask

    max_score = float(score_map.max())
    if max_score < min_snr:
        return None

    # 3. Extract the single strongest compact breathing blob.
    binary = (score_map >= max(min_snr * 0.6, max_score * 0.45)).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    if num_labels <= 1:
        return None

    best_lbl = -1
    best_energy = 0.0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 3 or area > 0.65 * h * w:
            continue
        blob_energy = float(score_map[labels == lbl].sum())
        if blob_energy > best_energy:
            best_energy = blob_energy
            best_lbl = lbl
    if best_lbl == -1:
        return None

    blob_mask = labels == best_lbl
    # Measure exact breathing frequency & SNR directly on the winning blob.
    blob_spec = excess[:, blob_mask].mean(axis=1)
    bg_med = float(np.median(bg_spec[2:])) if len(bg_spec) > 2 else 0.0
    noise_med = max(float(np.median(blob_spec[2:])), bg_med)
    if noise_med <= 0.0:
        noise_med = noise_floor_median(blob_spec)
    band_slice = blob_spec[band_indices]
    local_idx = int(np.argmax(band_slice))
    peak_bin = int(band_indices[local_idx])
    snr = float(blob_spec[peak_bin] / max(noise_med, 1e-12))
    if snr < min_snr:
        return None

    df = float(freqs[1] - freqs[0])
    hz = _peak_freq(blob_spec, peak_bin, df)
    bw = max(0.08, float(stats[best_lbl, cv2.CC_STAT_WIDTH]) / w)
    bh = max(0.08, float(stats[best_lbl, cv2.CC_STAT_HEIGHT]) / h)
    cx = float(centroids[best_lbl][0]) / w
    cy = float(centroids[best_lbl][1]) / h
    bx = max(0.0, cx - 0.5 * bw)
    by = max(0.0, cy - 0.5 * bh)
    return BreathingSpot(
        box=(bx, by, min(1.0 - bx, bw), min(1.0 - by, bh)),
        center=(cx, cy),
        hz=hz,
        snr=snr,
    )


def build_baby_mask(
    shape: tuple[int, int],
    person: PersonBox | None,
    spot: BreathingSpot | None,
) -> np.ndarray:
    """Build a calm feathered `[0, 1]` float32 mask focused on the baby/breathing region."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    target = (
        spot.box if spot is not None else (person.box if person is not None else None)
    )
    if target is None:
        return mask
    bx, by, bw, bh = target
    cx = round((bx + 0.5 * bw) * w)
    cy = round((by + 0.5 * bh) * h)
    # Give breathing spot generous padding so chest/ribcage edges stay well inside the oval.
    pad = 1.35 if spot is not None else 1.05
    ax = max(12, round(0.5 * bw * w * pad))
    ay = max(12, round(0.5 * bh * h * pad))
    cv2.ellipse(mask, (cx, cy), (ax, ay), 0.0, 0, 360, (1.0,), -1)
    sigma = min(14.0, max(4.0, 0.08 * min(ax, ay)))
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    return np.clip(mask, 0.0, 1.0)


def draw_baby_overlay(
    frame: np.ndarray,
    person: PersonBox | None,
    spot: BreathingSpot | None,
) -> np.ndarray:
    """Draw a calm baby box (sky blue) and locked breathing-chest oval (emerald)."""
    out = frame.copy()
    h, w = out.shape[:2]
    if person is not None:
        x, y, bw, bh = person.box
        if x + bw > 0.0 and y + bh > 0.0 and x < 1.0 and y < 1.0:
            p1 = (max(0, round(x * w)), max(0, round(y * h)))
            p2 = (min(w - 1, round((x + bw) * w)), min(h - 1, round((y + bh) * h)))
            cv2.rectangle(out, p1, p2, (248, 189, 56), 1, lineType=cv2.LINE_AA)
    if spot is not None:
        bx, by, bw, bh = spot.box
        cx = round((bx + 0.5 * bw) * w)
        cy = round((by + 0.5 * bh) * h)
        ax = max(10, round(0.5 * bw * w * 1.25))
        ay = max(10, round(0.5 * bh * h * 1.25))
        cv2.ellipse(
            out,
            (cx, cy),
            (ax, ay),
            0.0,
            0,
            360,
            (153, 211, 52),
            2,
            lineType=cv2.LINE_AA,
        )
    return out


class BabyTracker:
    """Hybrid baby-monitor tracker: instant NanoDet person detection + breathing-spot lock."""

    def __init__(
        self,
        *,
        detect_every: int = 15,
        smooth: float = 0.35,
        hold_frames: int = 45,
        score_threshold: float = 0.28,
    ) -> None:
        self._detector = PersonDetector(score_threshold=score_threshold)
        self._detect_every = max(1, detect_every)
        self._smooth = smooth
        self._hold_frames = hold_frames
        self._person: PersonBox | None = None
        self._spot: BreathingSpot | None = None
        self._missed_person = 0
        self._missed_spot = 0
        self._frame_count = 0

    @property
    def person(self) -> PersonBox | None:
        return self._person

    @property
    def spot(self) -> BreathingSpot | None:
        return self._spot

    def zoom_box(self) -> tuple[float, float, float, float] | None:
        """Recommended normalized `[0, 1]` crop box for native-res digital zoom."""
        if self._person is not None:
            x, y, w, h = self._person.box
            pad = 0.18
            nx = max(0.0, x - pad * w)
            ny = max(0.0, y - pad * h)
            nw = min(1.0 - nx, w * (1.0 + 2 * pad))
            nh = min(1.0 - ny, h * (1.0 + 2 * pad))
            return (nx, ny, nw, nh)
        if self._spot is not None:
            cx, cy = self._spot.center
            bw = max(0.32, self._spot.box[2] * 2.4)
            bh = max(0.32, self._spot.box[3] * 2.4)
            nx = max(0.0, min(1.0 - bw, cx - 0.5 * bw))
            ny = max(0.0, min(1.0 - bh, cy - 0.5 * bh))
            return (nx, ny, min(1.0, bw), min(1.0, bh))
        return None

    def update(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, PersonBox | None, BreathingSpot | None]:
        """Run periodic person detection and return `(mask, person, breathing_spot)`."""
        if self._frame_count % self._detect_every == 0 or self._person is None:
            found = self._detector.detect(frame)
            if found:
                best = found[0]
                self._missed_person = 0
                if self._person is not None:
                    ox, oy = self._person.center
                    nx, ny = best.center
                    disp = math.hypot(nx - ox, ny - oy)
                    alpha = _adaptive_alpha(self._smooth, disp)
                    self._person = PersonBox(
                        box=_blend_box(self._person.box, best.box, alpha),
                        score=best.score,
                    )
                else:
                    self._person = best
            else:
                self._missed_person += 1
                if self._missed_person > max(
                    1, self._hold_frames // self._detect_every
                ):
                    self._person = None
        self._frame_count += 1
        mask = build_baby_mask(
            (frame.shape[0], frame.shape[1]), self._person, self._spot
        )
        return mask, self._person, self._spot

    def update_breathing(
        self,
        small_frames: Sequence[np.ndarray] | np.ndarray,
        fps: float,
        *,
        f_lo: float = 0.25,
        f_hi: float = 1.05,
    ) -> BreathingSpot | None:
        """Refine the breathing chest spot using physics (inside person box if detected)."""
        search = self._person.box if self._person is not None else None
        found = find_breathing_spot(
            small_frames, fps, f_lo=f_lo, f_hi=f_hi, search_box=search
        )
        # If person box missed a swaddled baby, fall back to whole-frame breathing search.
        if found is None and search is not None:
            found = find_breathing_spot(small_frames, fps, f_lo=f_lo, f_hi=f_hi)
        if found is not None:
            self._missed_spot = 0
            if self._spot is not None:
                alpha = 0.3
                box = _blend_box(self._spot.box, found.box, alpha)
                self._spot = BreathingSpot(
                    box=box,
                    center=(box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]),
                    hz=0.7 * self._spot.hz + 0.3 * found.hz,
                    snr=found.snr,
                )
            else:
                self._spot = found
        else:
            self._missed_spot += 1
            if self._missed_spot >= 6:
                self._spot = None
        return self._spot

    def reset(self) -> None:
        self._person = None
        self._spot = None
        self._missed_person = 0
        self._missed_spot = 0
        self._frame_count = 0
