from pathlib import Path

import numpy as np

from eulerian_magnification.io import read_video, write_video
from eulerian_magnification.linear import magnify_color, magnify_motion
from eulerian_magnification.riesz import magnify_riesz

METHODS = {
    "motion": magnify_motion,
    "color": magnify_color,
    "riesz": magnify_riesz,
}


def magnify_video(
    src: str | Path,
    dst: str | Path,
    freq_min: float,
    freq_max: float,
    amplification: float,
    method: str = "riesz",
    **options,
) -> int:
    """Magnify `src` into `dst`, one frame at a time. Returns the number of frames written."""
    fps, frames = read_video(src)
    magnified = METHODS[method](
        frames, fps, freq_min, freq_max, amplification, **options
    )
    return write_video(dst, fps, magnified)


def eulerian_magnification(
    vid_data: np.ndarray,
    fps: float,
    freq_min: float,
    freq_max: float,
    amplification: float,
    pyramid_levels: int | None = None,
) -> np.ndarray:
    """Magnify motion in an in-memory float [0, 1] BGR video. Prefer `magnify_video`."""
    frames = (np.clip(f * 255, 0, 255).round().astype(np.uint8) for f in vid_data)
    out = magnify_motion(
        frames, fps, freq_min, freq_max, amplification, levels=pyramid_levels
    )
    return np.stack(list(out)).astype(np.float32) / 255


def show_frequencies(vid_data: np.ndarray, fps: float, bounds=None) -> None:
    """Plot the average brightness over time and its frequency spectrum.

    `bounds` is (x_min, x_max, y_min, y_max) to look at one region.
    """
    from matplotlib import pyplot  # noqa: PLC0415  (slow import, only needed here)

    if bounds:
        vid_data = vid_data[:, bounds[2] : bounds[3], bounds[0] : bounds[1]]
    averages = vid_data.mean(axis=(1, 2, 3))
    averages = averages - averages.mean()
    freqs = np.fft.rfftfreq(len(averages), d=1.0 / fps)
    spectrum = np.abs(np.fft.rfft(averages))

    _, (top, bottom) = pyplot.subplots(2, 1, figsize=(20, 10))
    top.set(title="Average brightness", xlabel="Time (s)")
    top.plot(np.arange(len(averages)) / fps, averages)
    bottom.set(title="Spectrum", xlabel="Frequency (Hz)")
    bottom.plot(freqs[1:], spectrum[1:])
    pyplot.show()
