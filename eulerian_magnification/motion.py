"""Motion magnification by phase: Riesz pyramids (Wadhwa et al. 2014), streamed.

Motion shows up as a shift in the local phase of each pyramid band. Amplifying the
band-passed phase (rather than intensity, as the original 2012 linear method did)
moves edges without amplifying noise, and holds up at much larger amplification.

http://people.csail.mit.edu/nwadhwa/riesz-pyramid/
"""

import functools
from collections.abc import Iterable, Iterator

import cv2
import numpy as np
import scipy.fft

from eulerian_magnification.color import from_yiq, to_yiq
from eulerian_magnification.filters import Bandpass
from eulerian_magnification.pyramid import (
    build_laplacian,
    collapse_laplacian,
    default_levels,
)

_EPS = 1e-9


@functools.cache
def _riesz_kernels(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Frequency responses of the Riesz transform: -i * w / |w|, per axis."""
    wy = scipy.fft.fftfreq(shape[0])[:, None]
    wx = scipy.fft.rfftfreq(shape[1])[None, :]
    norm = np.hypot(wx, wy)
    norm[0, 0] = 1
    return (-1j * wx / norm).astype(np.complex64), (-1j * wy / norm).astype(
        np.complex64
    )


def riesz(band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Riesz transform of a band-passed image (the 2-D analogue of the Hilbert transform)."""
    kx, ky = _riesz_kernels(band.shape)
    spectrum = scipy.fft.rfft2(band, workers=-1)
    return (
        scipy.fft.irfft2(spectrum * kx, s=band.shape, workers=-1),
        scipy.fft.irfft2(spectrum * ky, s=band.shape, workers=-1),
    )


class _Level:
    """Phase tracking state for one pyramid level."""

    def __init__(
        self, band: np.ndarray, fps: float, freq_min: float, freq_max: float, order: int
    ):
        self.prev = (band, *riesz(band))
        self.phase_cos = np.zeros_like(band)
        self.phase_sin = np.zeros_like(band)
        self.filter_cos = Bandpass(fps, freq_min, freq_max, order)
        self.filter_sin = Bandpass(fps, freq_min, freq_max, order)

    def magnify(
        self, band: np.ndarray, amplification: float, sigma: float
    ) -> np.ndarray:
        r, x, y = band, *riesz(band)
        pr, px, py = self.prev
        self.prev = (r, x, y)

        # Quaternion product current * conj(previous): the phase change since the last frame.
        q_r = r * pr + x * px + y * py
        q_x = pr * x - r * px
        q_y = pr * y - r * py
        q_xy = np.sqrt(q_x**2 + q_y**2) + _EPS
        q_amp = np.sqrt(q_r**2 + q_xy**2)
        dphase = np.arccos(np.clip(q_r / q_amp, -1, 1))
        self.phase_cos += dphase * q_x / q_xy
        self.phase_sin += dphase * q_y / q_xy

        # Band-pass the accumulated phase in time, then smooth it in space, trusting
        # strong edges (high amplitude) over flat noisy areas.
        amp = np.sqrt(q_amp)
        weight = cv2.GaussianBlur(amp, (0, 0), sigma) + _EPS
        pc = (
            cv2.GaussianBlur(self.filter_cos(self.phase_cos) * amp, (0, 0), sigma)
            / weight
        )
        ps = (
            cv2.GaussianBlur(self.filter_sin(self.phase_sin) * amp, (0, 0), sigma)
            / weight
        )

        # Shift the band's phase by the amplified phase.
        pc *= amplification
        ps *= amplification
        mag = np.sqrt(pc**2 + ps**2) + _EPS
        sin_over_mag = np.sin(mag) / mag
        return np.cos(mag) * r - sin_over_mag * (pc * x + ps * y)


def magnify_motion(
    frames: Iterable[np.ndarray],
    fps: float,
    freq_min: float,
    freq_max: float,
    amplification: float = 20,
    *,
    levels: int | None = None,
    sigma: float = 2,
    order: int = 1,
) -> Iterator[np.ndarray]:
    """Amplify small motions by shifting local phase. uint8 BGR frames in and out.

    Only luminance is processed; color passes through untouched.
    """
    state: list[_Level] = []
    for frame in frames:
        yiq = to_yiq(frame)
        levels = levels or default_levels(yiq.shape)
        bands = build_laplacian(np.ascontiguousarray(yiq[..., 0]), levels)
        if not state:
            state = [_Level(b, fps, freq_min, freq_max, order) for b in bands[:-1]]
            yield frame
            continue
        bands[:-1] = [
            s.magnify(b, amplification, sigma)
            for s, b in zip(state, bands[:-1], strict=True)
        ]
        yiq[..., 0] = collapse_laplacian(bands)
        yield from_yiq(yiq)
