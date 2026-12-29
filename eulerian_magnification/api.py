import math
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Literal, TypedDict

import cv2
import numpy as np
import scipy.fft
from scipy.signal import detrend, find_peaks

from eulerian_magnification.color import magnify_color
from eulerian_magnification.io import count_frames, read_video, write_video
from eulerian_magnification.motion import magnify_motion
from eulerian_magnification.pyramid import default_levels
from eulerian_magnification.stabilize import stabilize_frames

Mode = Literal["motion", "color"]
_MODES = {"motion": magnify_motion, "color": magnify_color}
_REGION_PAD = 16
_REGION_FEATHER = 8.0


class Preset(TypedDict):
    mode: Mode
    freq: tuple[float, float]
    amplification: float


PRESETS: dict[str, Preset] = {
    "pulse": {"mode": "color", "freq": (0.8, 2.0), "amplification": 50},
    "breathing": {"mode": "motion", "freq": (0.15, 0.5), "amplification": 20},
    "baby-breathing": {"mode": "motion", "freq": (0.4, 3.0), "amplification": 20},
}


def _validate_region(
    region: tuple[int, int, int, int], shape: tuple[int, ...] | None = None
) -> tuple[int, int, int, int]:
    x, y, w, h = region
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError(
            "region must have positive dimensions and start inside the frame"
        )
    if shape is not None and not (x < shape[1] and y < shape[0]):
        raise ValueError(
            "region must have positive dimensions and start inside the frame"
        )
    return x, y, w, h


def _validate_mask(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"mask must be a 2-D array, got shape {arr.shape}")
    if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
        raise ValueError("mask values must be between 0 and 1")
    return arr[..., None]


def _region_crop(
    region: tuple[int, int, int, int], shape: tuple[int, ...], mode: Mode
) -> tuple[int, int, int, int, np.ndarray]:
    """Padded crop bounds and feathered blend mask (1 inside `region`, 0 outside)."""
    height, width = shape[:2]
    x, y, w, h = _validate_region(region, shape)
    x1, y1 = x, y
    x2, y2 = min(width, x + w), min(height, y + h)
    px1, py1 = max(0, x1 - _REGION_PAD), max(0, y1 - _REGION_PAD)
    px2, py2 = min(width, x2 + _REGION_PAD), min(height, y2 + _REGION_PAD)
    if mode == "motion":
        # Expand tiny crops to at least 32 px when the frame allows so motion pyramids work.
        min_side = 32
        if px2 - px1 < min_side <= width:
            need = min_side - (px2 - px1)
            px1 = max(0, px1 - need // 2)
            px2 = min(width, px1 + min_side)
            px1 = max(0, px2 - min_side)
        if py2 - py1 < min_side <= height:
            need = min_side - (py2 - py1)
            py1 = max(0, py1 - need // 2)
            py2 = min(height, py1 + min_side)
            py1 = max(0, py2 - min_side)
    yy = np.arange(py1, py2, dtype=np.float32)[:, None]
    xx = np.arange(px1, px2, dtype=np.float32)[None, :]
    dy = np.maximum(0.0, np.maximum(y1 - yy, yy - (y2 - 1)))
    dx = np.maximum(0.0, np.maximum(x1 - xx, xx - (x2 - 1)))
    alpha = np.clip(1.0 - np.maximum(dx, dy) / (_REGION_FEATHER + 1.0), 0.0, 1.0)[
        ..., None
    ]
    return px1, py1, px2, py2, alpha


def _blend(base: np.ndarray, magnified: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    mixed = base + alpha * (magnified.astype(np.float32) - base)
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def magnify_frames(
    frames: Iterable[np.ndarray],
    fps: float,
    freq: tuple[float, float],
    amplification: float | None = None,
    mode: Mode = "motion",
    *,
    stabilize: bool = False,
    side_by_side: bool = False,
    region: tuple[int, int, int, int] | None = None,
    mask: np.ndarray | None = None,
    **options,
) -> Iterator[np.ndarray]:
    """Magnify changes between `freq[0]` and `freq[1]` Hz. uint8 BGR frames in and out, lazily.

    mode="motion" makes small movements bigger (default amplification 20; options:
    `levels`, `sigma`, `order`). mode="color" makes small color changes like a pulse
    visible (default amplification 50; options: `level`, `chroma_attenuation`, `order`).

    `stabilize` removes camera shake first, for handheld footage of a mostly still scene.
    `side_by_side` puts the untouched frame to the left of the magnified one.
    `region` is (x, y, width, height) to magnify only one area (fast, with feathered edges);
    `mask` is a 2-D float array in [0, 1] matching the frame size for arbitrary shapes.
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {list(_MODES)}, got {mode!r}")
    if region is not None and mask is not None:
        raise ValueError("pass either region or mask, not both")
    if region is not None:
        region = _validate_region(region)
    mask_3d = _validate_mask(mask) if mask is not None else None
    if amplification is not None:
        options["amplification"] = amplification

    originals: deque[np.ndarray] = deque()

    def source() -> Iterator[np.ndarray]:
        for frame in frames:
            originals.append(frame)
            yield frame

    inputs = source() if side_by_side else frames
    if stabilize:
        inputs = stabilize_frames(inputs)

    if region is not None:
        # Validate mode arguments eagerly before waiting for the first frame.
        _MODES[mode]((), fps, *freq, **options)
        region_box = region

        def composite_region() -> Iterator[np.ndarray]:
            it = iter(inputs)
            first = next(it, None)
            if first is None:
                return
            px1, py1, px2, py2, alpha = _region_crop(region_box, first.shape, mode)
            crop_options = dict(options)
            if mode == "motion" and "levels" not in crop_options:
                max_crop_levels = max(2, int(math.log2(min(py2 - py1, px2 - px1))) - 1)
                crop_options["levels"] = min(
                    default_levels(first.shape), max_crop_levels
                )
            base_frames: deque[np.ndarray] = deque()

            def cropped() -> Iterator[np.ndarray]:
                base_frames.append(first)
                yield first[py1:py2, px1:px2]
                for frame in it:
                    base_frames.append(frame)
                    yield frame[py1:py2, px1:px2]

            for mag_crop in _MODES[mode](cropped(), fps, *freq, **crop_options):
                base = base_frames.popleft()
                out = base.copy()
                out[py1:py2, px1:px2] = _blend(base[py1:py2, px1:px2], mag_crop, alpha)
                yield out

        magnified = composite_region()
    elif mask_3d is not None:
        base_frames = deque()
        checked = False

        def tracked() -> Iterator[np.ndarray]:
            nonlocal checked
            for frame in inputs:
                if not checked:
                    if frame.shape[:2] != mask_3d.shape[:2]:
                        raise ValueError(
                            f"mask shape {mask_3d.shape[:2]} does not match frame size {frame.shape[:2]}"
                        )
                    checked = True
                base_frames.append(frame)
                yield frame

        raw_mag = _MODES[mode](tracked(), fps, *freq, **options)
        magnified = (_blend(base_frames.popleft(), frame, mask_3d) for frame in raw_mag)
    else:
        magnified = _MODES[mode](inputs, fps, *freq, **options)

    if side_by_side:
        return (np.hstack([originals.popleft(), frame]) for frame in magnified)
    return magnified


class Magnifier:
    """Magnify frames one at a time, for live loops and callbacks.

    Takes the same parameters as `magnify_frames`. Call the instance (or `.process(frame)`)
    with each uint8 BGR frame to get the magnified frame back.
    """

    def __init__(
        self,
        fps: float,
        freq: tuple[float, float],
        amplification: float | None = None,
        mode: Mode = "motion",
        *,
        stabilize: bool = False,
        side_by_side: bool = False,
        region: tuple[int, int, int, int] | None = None,
        mask: np.ndarray | None = None,
        **options,
    ) -> None:
        self._inbox: deque[np.ndarray] = deque()

        def source() -> Iterator[np.ndarray]:
            while True:
                yield self._inbox.popleft()

        self._stream = magnify_frames(
            source(),
            fps,
            freq,
            amplification,
            mode,
            stabilize=stabilize,
            side_by_side=side_by_side,
            region=region,
            mask=mask,
            **options,
        )

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Process one uint8 BGR frame and return its magnified version."""
        self._inbox.append(frame)
        try:
            return next(self._stream)
        except BaseException:
            self._inbox.clear()
            raise

    __call__ = process


def magnify(
    src: str | Path,
    dst: str | Path,
    freq: tuple[float, float],
    amplification: float | None = None,
    mode: Mode = "motion",
    *,
    fps: float | None = None,
    start: float = 0.0,
    duration: float | None = None,
    progress: Callable[[Iterator[np.ndarray], int | None], Iterable[np.ndarray]]
    | None = None,
    **options,
) -> int:
    """Magnify video file `src` into `dst` (see `magnify_frames`). Returns frames written.

    Audio is kept if the `ffmpeg` program is installed (see `write_video`).
    Pass `fps` to specify the true recording frame rate (for slow-motion high-speed clips);
    `start` and `duration` (in seconds) slice the clip.
    `progress(frames, total)` can wrap the output frames to report progress, e.g.
    `progress=lambda frames, total: tqdm(frames, total=total)`. `total` is an estimate, or None.
    """
    if Path(dst).exists() and Path(src).samefile(dst):
        raise ValueError("source and destination must be different files")
    if not 0 < freq[0] < freq[1]:
        raise ValueError(
            f"need 0 < freq_min < freq_max, got {freq[0]:g}-{freq[1]:g} Hz"
        )
    if fps is not None and not 0 < fps < math.inf:
        raise ValueError(f"fps must be a positive number, got {fps}")
    if start or duration is not None or fps is not None:
        playback_fps, frames = read_video(
            src, start=start, duration=duration, fallback_fps=fps
        )
    else:
        playback_fps, frames = read_video(src)
    sample_fps = fps if fps is not None else playback_fps
    magnified = magnify_frames(frames, sample_fps, freq, amplification, mode, **options)
    if progress:
        total = (
            count_frames(src, playback_fps, start=start, duration=duration)
            if (start or duration is not None)
            else count_frames(src, playback_fps)
        )
        magnified = progress(magnified, total)
    if start:
        return write_video(
            dst, playback_fps, magnified, audio_from=src, audio_start=start
        )
    return write_video(dst, playback_fps, magnified, audio_from=src)


def _peak_freq(power: np.ndarray, i: int, df: float) -> float:
    """Sub-bin peak frequency via parabolic interpolation on log-power."""
    if 0 < i < len(power) - 1:
        left, mid, right = float(power[i - 1]), float(power[i]), float(power[i + 1])
        if left > 0 and mid > 0 and right > 0:
            lp, mp, rp = math.log(left), math.log(mid), math.log(right)
            denom = lp - 2 * mp + rp
            if denom < 0:
                delta = max(-0.5, min(0.5, 0.5 * (lp - rp) / denom))
                return (i + delta) * df
    return i * df


def _power_spectrum(
    small: list[np.ndarray],
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Detrended, Hann-windowed temporal power spectrum summed across all pixels."""
    if len(small) < 2:
        raise ValueError(f"need at least 2 frames, got {len(small)}")
    pixels = np.stack(small).reshape(len(small), -1)
    # Subtracting a constant only changes DC and makes static pixels exactly zero.
    pixels -= pixels[0].copy()
    pixels = detrend(pixels, axis=0, overwrite_data=True).astype(np.float32, copy=False)
    pixels *= np.hanning(len(pixels)).astype(np.float32)[:, None]
    power = (np.abs(scipy.fft.rfft(pixels, axis=0)) ** 2).sum(1)
    power[0] = 0
    freqs = scipy.fft.rfftfreq(len(pixels), 1 / fps)
    return freqs, power


def _detect_peaks(
    small: list[np.ndarray],
    fps: float,
    min_freq: float = 0.15,
    top: int = 5,
    max_freq: float | None = None,
) -> list[tuple[float, float]]:
    """Find strongest repeating frequencies from a sequence of downsampled float32 luma frames."""
    freqs, power = _power_spectrum(small, fps)
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else fps / len(small)
    ceiling = fps / 2 if max_freq is None else min(fps / 2, max_freq)

    # Bin 0 is DC and bin 1 is one cycle in the whole video (drift, not a rhythm).
    peaks = []
    for idx in find_peaks(power)[0]:
        i = int(idx)
        if i < 2 or power[i] <= 0:
            continue
        hz = _peak_freq(power, i, df)
        if min_freq <= hz < ceiling:
            peaks.append((i, hz))
    peaks.sort(key=lambda pair: power[pair[0]], reverse=True)
    if not peaks:
        return []
    strongest = power[peaks[0][0]]
    return [(float(hz), float(power[i] / strongest)) for i, hz in peaks[:top]]


def find_frequencies(
    src: str | Path,
    region: tuple[int, int, int, int] | None = None,
    min_freq: float = 0.15,
    top: int = 5,
    *,
    fps: float | None = None,
    start: float = 0.0,
    duration: float | None = None,
) -> list[tuple[float, float]]:
    """Strongest repeating changes in a video, as (hz, relative strength), strongest first.

    Use it to choose `freq` for `magnify`. `region` is (x, y, width, height) to look at
    one area. Pass `fps` for high-speed recordings stored in slow motion, and `start` /
    `duration` (in seconds) to inspect part of a clip. Slow drift is ignored: anything
    below `min_freq`, or that doesn't repeat. Returns an empty list when no peaks are found.
    """
    if region is not None:
        region = _validate_region(region)
    if fps is not None and not 0 < fps < math.inf:
        raise ValueError(f"fps must be a positive number, got {fps}")
    if start or duration is not None or fps is not None:
        playback_fps, frames = read_video(
            src, start=start, duration=duration, fallback_fps=fps
        )
    else:
        playback_fps, frames = read_video(src)
    sample_fps = fps if fps is not None else playback_fps
    small = []
    for frame in frames:
        if region is not None:
            x, y, w, h = _validate_region(region, frame.shape)
            frame = frame[y : y + h, x : x + w]
        luma = cv2.cvtColor(frame.astype(np.float32), cv2.COLOR_BGR2GRAY)
        while max(luma.shape) > 64:
            luma = cv2.pyrDown(luma)
        small.append(luma)
    return _detect_peaks(small, sample_fps, min_freq=min_freq, top=top)
