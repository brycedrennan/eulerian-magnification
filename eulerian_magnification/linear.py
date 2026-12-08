"""Linear Eulerian video magnification (Wu et al. 2012), streamed one frame at a time.

http://people.csail.mit.edu/mrub/papers/vidmag.pdf
"""

import math
from collections.abc import Iterable, Iterator

import cv2
import numpy as np

from eulerian_magnification.filters import Bandpass
from eulerian_magnification.pyramid import (
    build_laplacian,
    collapse_laplacian,
    default_levels,
)
from eulerian_magnification.transforms import from_yiq, to_yiq


def level_amplifications(
    shape: tuple[int, ...], levels: int, amplification: float, wavelength_cutoff: float
) -> list[float]:
    """Per-level amplification, finest level first.

    The linear approximation breaks down when amplified motion is large relative to
    the spatial wavelength, so fine levels get less amplification (paper, eq. 14).
    The finest level (mostly noise) and the low-pass residual are not amplified.
    """
    wavelength = math.hypot(shape[0], shape[1]) / 3 / 2 ** (levels - 1)
    alphas = []
    for level in range(levels):
        if wavelength_cutoff:
            limit = 2 * (wavelength * (1 + amplification) / wavelength_cutoff - 1)
            alpha = float(np.clip(limit, 0, amplification))
        else:
            alpha = amplification
        alphas.append(0.0 if level in (0, levels - 1) else alpha)
        wavelength *= 2
    return alphas


def magnify_motion(
    frames: Iterable[np.ndarray],
    fps: float,
    freq_min: float,
    freq_max: float,
    amplification: float = 10,
    *,
    levels: int | None = None,
    wavelength_cutoff: float = 16,
    chroma_attenuation: float = 0.1,
    order: int = 1,
) -> Iterator[np.ndarray]:
    """Amplify small motions using a Laplacian pyramid. uint8 BGR frames in and out."""
    alphas: list[float] = []
    filters: list[Bandpass] = []
    for frame in frames:
        yiq = to_yiq(frame)
        if not filters:
            levels = levels or default_levels(yiq.shape)
            alphas = level_amplifications(
                yiq.shape, levels, amplification, wavelength_cutoff
            )
            filters = [Bandpass(fps, freq_min, freq_max, order) for _ in alphas]
        bands = build_laplacian(yiq, len(alphas))
        delta = collapse_laplacian(
            [
                alpha * filt(band) if alpha else np.zeros_like(band)
                for band, alpha, filt in zip(bands, alphas, filters, strict=True)
            ]
        )
        delta[..., 1:] *= chroma_attenuation
        yield from_yiq(yiq + delta)


def magnify_color(
    frames: Iterable[np.ndarray],
    fps: float,
    freq_min: float,
    freq_max: float,
    amplification: float = 50,
    *,
    level: int = 4,
    chroma_attenuation: float = 1,
    order: int = 1,
) -> Iterator[np.ndarray]:
    """Amplify small color changes (e.g. pulse in skin) using a blurred, downsampled video."""
    bandpass = Bandpass(fps, freq_min, freq_max, order)
    for frame in frames:
        yiq = to_yiq(frame)
        small = yiq
        for _ in range(level):
            small = cv2.pyrDown(small)
        delta = amplification * bandpass(small)
        delta[..., 1:] *= chroma_attenuation
        delta = cv2.resize(delta, yiq.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        yield from_yiq(yiq + delta)
