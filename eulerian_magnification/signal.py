"""Signal extraction and spectral-locking helpers for real-time magnification."""

from collections.abc import Sequence

import numpy as np
import scipy.fft
from scipy.signal import detrend, find_peaks

from eulerian_magnification.api import _peak_freq


def cancel_background_exposure(
    roi: np.ndarray,
    bg_luma: np.ndarray,
) -> np.ndarray:
    """Regress out common-mode lighting/auto-exposure changes measured outside the ROI.

    `roi` has shape `(N,)` or `(N, C)` and `bg_luma` has shape `(N,)`. Only positively
    correlated common-mode drift (`beta >= 0`) is removed so anti-phase noise is never
    amplified.
    """
    arr = np.asarray(roi, dtype=np.float64)
    bg = np.asarray(bg_luma, dtype=np.float64)
    if len(arr) < 4 or len(arr) != len(bg):
        return arr.astype(np.float32)

    bg_mean = float(bg.mean())
    if bg_mean <= 1e-6:
        return arr.astype(np.float32)
    d_bg = detrend(bg / bg_mean - 1.0, type="linear")
    denom = float(np.dot(d_bg, d_bg))
    if denom <= 1e-10:
        return arr.astype(np.float32)

    squeezed = arr.ndim == 1
    mat = arr[:, None] if squeezed else arr.copy()
    out = mat.copy()
    for ch in range(mat.shape[1]):
        col = mat[:, ch]
        col_mean = float(col.mean())
        if col_mean <= 1e-6:
            continue
        d_col = detrend(col / col_mean - 1.0, type="linear")
        beta = float(np.dot(d_col, d_bg) / denom)
        if beta > 0.0:
            # Clamp beta to [0, 1.5] so unrelated spikes cannot over-subtract.
            beta = min(beta, 1.5)
            out[:, ch] = col - (beta * col_mean) * d_bg
    return out[:, 0].astype(np.float32) if squeezed else out.astype(np.float32)


def pos_pulse_signal(rgb: np.ndarray, fps: float) -> np.ndarray:
    """Extract a specular-invariant rPPG pulse trace using POS (Wang et al. 2017).

    `rgb` has shape `(N, 3)` in `(R, G, B)` channel order. Projects temporally normalized
    RGB onto the plane orthogonal to skin tone so white glare, head-tilt shading, and
    uniform illumination changes cancel while hemoglobin absorption survives. Falls back
    to inverted normalized green for monochrome inputs (`R == G == B`).
    """
    arr = np.asarray(rgb, dtype=np.float64)
    n = len(arr)
    if n < 4:
        return np.zeros(n, dtype=np.float32)

    is_monochrome = bool(
        np.allclose(arr[:, 0], arr[:, 1], rtol=1e-4, atol=1e-4)
        and np.allclose(arr[:, 1], arr[:, 2], rtol=1e-4, atol=1e-4)
    )
    if is_monochrome:
        # Monochrome fallback (e.g. grayscale IR camera or synthetic test footage).
        g = arr[:, 1]
        g_mean = float(g.mean())
        if g_mean <= 1e-6:
            return np.zeros(n, dtype=np.float32)
        return (-detrend(g / g_mean - 1.0, type="linear")).astype(np.float32)

    win = min(n, max(8, round(1.6 * fps)))
    out = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)

    for start in range(n - win + 1):
        seg = arr[start : start + win]
        means = seg.mean(axis=0)
        if np.any(means <= 1e-6):
            continue
        cn = seg / means
        s1 = cn[:, 1] - cn[:, 2]
        s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
        std1 = float(s1.std())
        std2 = float(s2.std())
        if std2 > 1e-7:
            h = -(s1 + (std1 / std2) * s2)
        else:
            h = -s1
        h = h - h.mean()
        out[start : start + win] += h
        counts[start : start + win] += 1.0

    valid = counts > 0
    out[valid] /= counts[valid]
    return out.astype(np.float32)


def spatial_motion_score(prev_gray: np.ndarray, gray: np.ndarray) -> float:
    """Normalized spatial frame-to-frame motion ignoring uniform brightness flicker."""
    if prev_gray.shape != gray.shape or gray.size == 0:
        return 0.0
    a = prev_gray.astype(np.float32)
    b = gray.astype(np.float32)
    a = a - float(a.mean())
    b = b - float(b.mean())
    return float(np.abs(b - a).mean() / 255.0)


def harmonic_rank_peaks(
    freqs: np.ndarray,
    power: np.ndarray,
    f_lo: float,
    f_hi: float,
    noise_med: float,
    *,
    suppress_harmonics: bool = False,
) -> list[tuple[float, float, float]]:
    """Return `[(hz, raw_power, harmonic_score), ...]` ranked by fundamental likelihood.

    Scores each candidate frequency `f` by `P(f) + 0.5 * P(2f)` when `P(f)` itself clears
    the noise floor, preventing pulse auto-tune from locking onto the 2nd harmonic
    (double the real heart rate).
    """
    if len(freqs) < 4:
        return []
    df = float(freqs[1] - freqs[0])
    nyquist = float(freqs[-1])
    candidates: list[tuple[float, float, float]] = []
    for idx in find_peaks(power)[0]:
        i = int(idx)
        if i < 2 or power[i] <= 0:
            continue
        hz = _peak_freq(power, i, df)
        if not (f_lo <= hz <= f_hi):
            continue
        raw = float(power[i])
        score = raw
        if raw > 2.5 * noise_med and 2.0 * hz < nyquist:
            p2 = float(np.interp(2.0 * hz, freqs, power))
            score = raw + 0.5 * p2
        candidates.append((hz, raw, score))

    candidates.sort(key=lambda item: item[2], reverse=True)
    if not suppress_harmonics:
        return candidates

    kept: list[tuple[float, float, float]] = []
    for hz, raw, score in candidates:
        is_harmonic = any(
            abs(hz - 2.0 * fund) <= 0.1 * (2.0 * fund) and fund_raw > 2.5 * noise_med
            for fund, fund_raw, _ in kept
        )
        if not is_harmonic:
            kept.append((hz, raw, score))
    return kept


def noise_floor_median(power: np.ndarray) -> float:
    """Robust median noise floor of an rFFT power spectrum (skipping DC and bin-1 drift)."""
    usable = power[2:]
    pos = usable[usable > 0]
    return float(np.median(pos)) if len(pos) else 1.0


def hotspot_power_spectrum(
    frames: Sequence[np.ndarray] | np.ndarray,
    fps: float,
    f_lo: float,
    f_hi: float,
    *,
    cancel_global_flicker: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute `(freqs, power, hotspot_map)` from a stack of small float32 frames.

    For 2-D spatial stacks, identifies pixels carrying localized in-band rhythm energy
    and re-weights the spectrum toward them so static background sensor noise does not
    dilute SNR. When `cancel_global_flicker=True`, removes full-frame common-mode
    compression/I-frame pulsing via per-frequency spatial median subtraction before
    scoring hotspots and computing the weighted spectrum.
    """
    stack = np.asarray(frames, dtype=np.float32)
    n = len(stack)
    if n < 4:
        return np.array([], np.float64), np.array([], np.float64), None
    if stack.ndim > 3:
        stack = stack.mean(axis=tuple(range(3, stack.ndim)))

    is_spatial = stack.ndim >= 3 and stack.shape[1] * stack.shape[2] >= 16
    if cancel_global_flicker and is_spatial:
        stack = stack - stack.mean(axis=(1, 2), keepdims=True)

    window = np.hanning(n).astype(np.float32).reshape((-1,) + (1,) * (stack.ndim - 1))
    detrended = detrend(stack - stack[0:1], axis=0, type="linear") * window
    freqs = scipy.fft.rfftfreq(n, d=1.0 / fps)
    spec_px = np.abs(scipy.fft.rfft(detrended, axis=0)) ** 2

    if not is_spatial:
        axes = tuple(range(1, spec_px.ndim))
        power = spec_px.mean(axis=axes) if axes else spec_px
        return freqs, np.asarray(power, dtype=np.float64), None

    in_band = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(in_band):
        power = spec_px.mean(axis=(1, 2))
        return freqs, np.asarray(power, dtype=np.float64), None

    if cancel_global_flicker:
        # Full-frame H.264/H.265 I-frame refreshes lift the spatial median at the keyframe
        # rate across the whole scene; subtracting/normalizing by it leaves only localized motion.
        bg_spec = np.median(spec_px, axis=(1, 2), keepdims=True)
        bg_floor = float(np.median(bg_spec[2:])) if len(bg_spec) > 2 else 0.0
        excess_px = np.maximum(0.0, spec_px - bg_spec)
        rel_in_band = excess_px[in_band] / (bg_spec[in_band] + 1e-6)
        band_energy = rel_in_band.max(axis=0)
    else:
        bg_floor = 0.0
        excess_px = spec_px
        band_energy = spec_px[in_band].sum(axis=0)

    med = float(np.median(band_energy))
    p95 = float(np.percentile(band_energy, 95))
    if p95 <= max(med * 2.5, 1e-8):
        power = excess_px.mean(axis=(1, 2))
        if bg_floor > 0.0:
            power = np.maximum(power, bg_floor)
        return freqs, np.asarray(power, dtype=np.float64), None

    weights = np.clip((band_energy - med) / max(p95 - med, 1e-8), 0.0, 1.0) ** 2
    w_sum = float(weights.sum())
    if w_sum <= 1e-8:
        power = excess_px.mean(axis=(1, 2))
        if bg_floor > 0.0:
            power = np.maximum(power, bg_floor)
        return freqs, np.asarray(power, dtype=np.float64), None

    power = (excess_px * weights[None, :, :]).sum(axis=(1, 2)) / w_sum
    if bg_floor > 0.0:
        power = np.maximum(power, bg_floor)
    hotspot = (weights / max(float(weights.max()), 1e-8)).astype(np.float32)
    return freqs, np.asarray(power, dtype=np.float64), hotspot
