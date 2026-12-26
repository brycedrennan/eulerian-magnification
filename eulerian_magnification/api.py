from collections import deque
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import scipy.fft
from scipy.signal import detrend, find_peaks

from eulerian_magnification.color import magnify_color
from eulerian_magnification.io import count_frames, read_video, write_video
from eulerian_magnification.motion import magnify_motion
from eulerian_magnification.stabilize import stabilize_frames

Mode = Literal["motion", "color"]
_MODES = {"motion": magnify_motion, "color": magnify_color}


def magnify_frames(
    frames: Iterable[np.ndarray],
    fps: float,
    freq: tuple[float, float],
    amplification: float | None = None,
    mode: Mode = "motion",
    *,
    stabilize: bool = False,
    side_by_side: bool = False,
    **options,
) -> Iterator[np.ndarray]:
    """Magnify changes between `freq[0]` and `freq[1]` Hz. uint8 BGR frames in and out, lazily.

    mode="motion" makes small movements bigger (default amplification 20; options:
    `levels`, `sigma`, `order`). mode="color" makes small color changes like a pulse
    visible (default amplification 50; options: `level`, `chroma_attenuation`, `order`).

    `stabilize` removes camera shake first, for handheld footage of a mostly still scene.
    `side_by_side` puts the untouched frame to the left of the magnified one.
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {list(_MODES)}, got {mode!r}")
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
    magnified = _MODES[mode](inputs, fps, *freq, **options)
    if side_by_side:
        return (np.hstack([originals.popleft(), frame]) for frame in magnified)
    return magnified


def magnify(
    src: str | Path,
    dst: str | Path,
    freq: tuple[float, float],
    amplification: float | None = None,
    mode: Mode = "motion",
    *,
    progress: Callable[[Iterator[np.ndarray], int | None], Iterable[np.ndarray]]
    | None = None,
    **options,
) -> int:
    """Magnify video file `src` into `dst` (see `magnify_frames`). Returns frames written.

    Audio is kept if the `ffmpeg` program is installed (see `write_video`).
    `progress(frames, total)` can wrap the output frames to report progress, e.g.
    `progress=lambda frames, total: tqdm(frames, total=total)`. `total` is an estimate, or None.
    """
    if Path(dst).exists() and Path(src).samefile(dst):
        raise ValueError("source and destination must be different files")
    if not 0 < freq[0] < freq[1]:
        raise ValueError(
            f"need 0 < freq_min < freq_max, got {freq[0]:g}-{freq[1]:g} Hz"
        )
    fps, frames = read_video(src)
    magnified = magnify_frames(frames, fps, freq, amplification, mode, **options)
    if progress:
        magnified = progress(magnified, count_frames(src, fps))
    return write_video(dst, fps, magnified, audio_from=src)


def find_frequencies(
    src: str | Path,
    region: tuple[int, int, int, int] | None = None,
    min_freq: float = 0.15,
    top: int = 5,
) -> list[tuple[float, float]]:
    """Strongest repeating changes in a video, as (hz, relative strength), strongest first.

    Use it to choose `freq` for `magnify`. `region` is (x, y, width, height) to look at
    one area. Slow drift is ignored: anything below `min_freq`, or that doesn't repeat.
    Returns an empty list when no peaks are detected.
    """
    fps, frames = read_video(src)
    small = []
    for frame in frames:
        if region is not None:
            x, y, w, h = region
            if not (
                0 <= x < frame.shape[1] and 0 <= y < frame.shape[0] and w > 0 and h > 0
            ):
                raise ValueError(
                    "region must have positive dimensions and start inside the frame"
                )
            frame = frame[y : y + h, x : x + w]
        luma = cv2.cvtColor(frame.astype(np.float32), cv2.COLOR_BGR2GRAY)
        while max(luma.shape) > 64:
            luma = cv2.pyrDown(luma)
        small.append(luma)
    if len(small) < 2:
        raise ValueError(f"need at least 2 frames, got {len(small)}")

    # Power spectrum of every (downsampled) pixel over time, summed: catches motion at
    # edges as well as overall brightness changes.
    pixels = np.stack(small).reshape(len(small), -1)
    del small
    # Subtracting a constant only changes DC and makes static pixels exactly zero.
    pixels -= pixels[0].copy()
    pixels = detrend(pixels, axis=0, overwrite_data=True).astype(np.float32, copy=False)
    pixels *= np.hanning(len(pixels)).astype(np.float32)[:, None]
    power = (np.abs(scipy.fft.rfft(pixels, axis=0)) ** 2).sum(1)
    power[0] = 0
    freqs = scipy.fft.rfftfreq(len(pixels), 1 / fps)

    # Bin 0 is DC and bin 1 is one cycle in the whole video (drift, not a rhythm).
    peaks = [
        int(i)
        for i in find_peaks(power)[0]
        if i >= 2 and freqs[i] >= min_freq and power[i] > 0
    ]
    peaks.sort(key=lambda i: power[i], reverse=True)
    if not peaks:
        return []
    strongest = power[peaks[0]]
    return [(float(freqs[i]), float(power[i] / strongest)) for i in peaks[:top]]
