"""Motion magnification by phase: Riesz pyramids (Wadhwa et al. 2014), streamed.

Motion shows up as a shift in the local phase of each pyramid band. Amplifying the
band-passed phase (rather than intensity, as the original 2012 linear method did)
moves edges without amplifying noise, and holds up at much larger amplification.

http://people.csail.mit.edu/nwadhwa/riesz-pyramid/
"""

import functools
import math
from collections.abc import Iterable, Iterator, Sequence

import cv2
import numpy as np
import scipy.fft

from eulerian_magnification.color import from_yiq, to_yiq
from eulerian_magnification.filters import make_bandpass
from eulerian_magnification.pyramid import (
    build_laplacian,
    collapse_laplacian,
    default_levels,
)

_EPS = 1e-9


@functools.lru_cache(maxsize=64)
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


def _riesz_reflect(band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Riesz transform with reflected borders so motion on one edge doesn't wrap to the other."""
    pad = min(8, min(band.shape) - 1)
    if pad <= 0:
        return riesz(band)
    padded = cv2.copyMakeBorder(band, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    rx, ry = riesz(padded)
    return rx[pad:-pad, pad:-pad], ry[pad:-pad, pad:-pad]


class _Level:
    """Phase tracking state for one pyramid level."""

    def __init__(
        self,
        band: np.ndarray,
        fps: float,
        freq_min: float,
        freq_max: float,
        order: int,
        bands: Sequence[tuple[float, float]] | None = None,
    ):
        active = list(bands) if bands is not None else [(freq_min, freq_max)]
        self.prev = (band, *_riesz_reflect(band))
        self.phase_cos = np.zeros_like(band)
        self.phase_sin = np.zeros_like(band)
        self.filter_cos = make_bandpass(fps, active, order)
        self.filter_sin = make_bandpass(fps, active, order)

    def magnify(
        self,
        band: np.ndarray,
        amplification: float,
        sigma: float,
        noise_floor: float = 0.0,
    ) -> np.ndarray:
        r, x, y = band, *_riesz_reflect(band)
        pr, px, py = self.prev
        self.prev = (r, x, y)

        # Quaternion product current * conj(previous): the phase change since the last frame.
        q_r = r * pr + x * px + y * py
        q_x = pr * x - r * px
        q_y = pr * y - r * py
        q_xy = cv2.magnitude(q_x, q_y) + _EPS
        q_amp, dphase = cv2.cartToPolar(q_r, q_xy)
        scale = dphase / q_xy
        self.phase_cos += scale * q_x
        self.phase_sin += scale * q_y

        # Band-pass the accumulated phase in time, then smooth it in space, trusting
        # strong edges (high amplitude) over flat noisy areas.
        amp = np.sqrt(q_amp)
        smooth_amp = cv2.GaussianBlur(amp, (0, 0), sigma)
        weight = smooth_amp + _EPS
        pc = (
            cv2.GaussianBlur(self.filter_cos(self.phase_cos) * amp, (0, 0), sigma)
            / weight
        )
        ps = (
            cv2.GaussianBlur(self.filter_sin(self.phase_sin) * amp, (0, 0), sigma)
            / weight
        )
        if noise_floor > 0:
            # Smoothstep gate: zero out flat noisy regions while leaving real edges at full strength.
            t = np.clip((smooth_amp - noise_floor) / noise_floor, 0.0, 1.0)
            gate = t * t * (3.0 - 2.0 * t)
            pc *= gate
            ps *= gate

        # Shift the band's phase by the amplified phase.
        pc *= amplification
        ps *= amplification
        mag = cv2.magnitude(pc, ps) + _EPS
        shift = math.pi * np.tanh(mag / math.pi) if noise_floor > 0 else mag
        cos_mag, sin_mag = cv2.polarToCart(None, shift)  # ty: ignore[no-matching-overload]
        return cos_mag * r - (sin_mag / mag) * (pc * x + ps * y)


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
    noise_floor: float = 0.0,
    bands: Sequence[tuple[float, float]] | None = None,
) -> Iterator[np.ndarray]:
    """Amplify small motions by shifting local phase. uint8 BGR frames in and out.

    Only luminance is processed; color passes through untouched.
    Setting `noise_floor` (e.g. 0.015 for webcams) suppresses shimmer in flat noisy areas
    and softly caps extreme phase shifts to prevent tearing on sudden motion.
    Pass `bands` to amplify multiple disjoint frequency bands simultaneously.
    """
    active = list(bands) if bands is not None else [(freq_min, freq_max)]
    make_bandpass(fps, active, order)
    if levels is not None and levels < 2:
        raise ValueError(f"levels must be at least 2, got {levels}")
    if not 0 < sigma < math.inf:
        raise ValueError(f"sigma must be a positive number, got {sigma}")
    if not 0 <= noise_floor < math.inf:
        raise ValueError(
            f"noise_floor must be a non-negative number, got {noise_floor}"
        )

    def _magnify() -> Iterator[np.ndarray]:
        state: list[_Level] = []
        resolved_levels = levels
        for frame in frames:
            yiq = to_yiq(frame)
            if resolved_levels is None:
                resolved_levels = default_levels(yiq.shape)
                if resolved_levels < 2:
                    raise ValueError(
                        f"frame is too small for motion magnification: {yiq.shape[1]}x{yiq.shape[0]}"
                    )
            pyr = build_laplacian(np.ascontiguousarray(yiq[..., 0]), resolved_levels)
            if not state:
                state = [
                    _Level(b, fps, freq_min, freq_max, order, active) for b in pyr[:-1]
                ]
                yield frame
                continue
            pyr[:-1] = [
                s.magnify(b, amplification, sigma, noise_floor)
                for s, b in zip(state, pyr[:-1], strict=True)
            ]
            yiq[..., 0] = collapse_laplacian(pyr)
            yield from_yiq(yiq)

    return _magnify()
