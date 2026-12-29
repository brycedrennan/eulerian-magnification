import numpy as np
import pytest
import scipy.fft

from eulerian_magnification.signal import (
    cancel_background_exposure,
    harmonic_rank_peaks,
    hotspot_power_spectrum,
    pos_pulse_signal,
    spatial_motion_score,
)


def _dominant_hz(sig: np.ndarray, fps: float) -> float:
    s = sig - sig.mean()
    spec = np.abs(scipy.fft.rfft(s * np.hanning(len(s)))) ** 2
    freqs = scipy.fft.rfftfreq(len(s), d=1.0 / fps)
    idx = int(np.argmax(spec[2:])) + 2
    return float(freqs[idx])


def test_pos_cancels_specular_glare_and_keeps_pulse():
    fps = 30.0
    t = np.arange(180) / fps
    # Huge 0.6 Hz white-light specular glare (10x stronger than the 1.2 Hz hemoglobin pulse!)
    glare = 1.0 + 0.08 * np.sin(2 * np.pi * 0.6 * t)
    pulse = np.sin(2 * np.pi * 1.2 * t)
    # Realistic skin RGB with hemoglobin absorbing green strongly.
    r = 190.0 * glare * (1.0 - 0.002 * pulse)
    g = 140.0 * glare * (1.0 - 0.008 * pulse)
    b = 110.0 * glare * (1.0 - 0.004 * pulse)
    rgb = np.column_stack([r, g, b])

    # Raw green is completely drowned by the 0.6 Hz glare.
    assert _dominant_hz(-g, fps) == pytest.approx(0.6, abs=0.1)
    # POS cancels specular glare mathematically and recovers the 1.2 Hz pulse cleanly.
    pos = pos_pulse_signal(rgb, fps)
    assert _dominant_hz(pos, fps) == pytest.approx(1.2, abs=0.1)

    # Monochrome fallback (R == G == B) still recovers brightness oscillation cleanly.
    mono = np.column_stack([120 + 10 * pulse] * 3)
    assert _dominant_hz(pos_pulse_signal(mono, fps), fps) == pytest.approx(1.2, abs=0.1)

    # Pure uniform illumination flicker on colored skin cancels to ~0 (must NOT fall back to green).
    pure_flicker = np.column_stack([180.0 * glare, 130.0 * glare, 100.0 * glare])
    assert float(np.max(np.abs(pos_pulse_signal(pure_flicker, fps)))) < 1e-5

    # Short 4..7 sample RGB traces still run POS cleanly without skipping the window loop.
    short_rgb = rgb[:6]
    short_out = pos_pulse_signal(short_rgb, fps)
    assert short_out.shape == (6,)
    assert float(np.max(np.abs(short_out))) > 1e-4


def test_cancel_background_exposure_removes_room_flicker():
    fps = 30.0
    t = np.arange(180) / fps
    exposure_pump = 1.0 + 0.12 * np.sin(2 * np.pi * 0.5 * t)
    pulse = 1.0 - 0.008 * np.sin(2 * np.pi * 1.3 * t)
    bg = 100.0 * exposure_pump
    roi = np.column_stack(
        [180.0 * exposure_pump, 140.0 * exposure_pump * pulse, 110.0 * exposure_pump]
    )

    cleaned = cancel_background_exposure(roi, bg)
    assert _dominant_hz(-roi[:, 1], fps) == pytest.approx(0.5, abs=0.1)
    assert _dominant_hz(-cleaned[:, 1], fps) == pytest.approx(1.3, abs=0.1)


def test_harmonic_rank_peaks_locks_fundamental_over_stronger_second_harmonic():
    fps = 30.0
    freqs = np.linspace(0.0, fps / 2, 301)
    # 1.1 Hz fundamental (power=80) with a stronger 2nd harmonic at 2.2 Hz (power=100).
    power = np.full_like(freqs, 1.0)
    power += 80.0 * np.exp(-0.5 * ((freqs - 1.1) / 0.06) ** 2)
    power += 100.0 * np.exp(-0.5 * ((freqs - 2.2) / 0.06) ** 2)

    ranked = harmonic_rank_peaks(freqs, power, 0.5, 4.0, 1.0, suppress_harmonics=True)
    assert ranked
    assert ranked[0][0] == pytest.approx(1.1, abs=0.05)
    # 2nd harmonic at 2.2 Hz is suppressed once fundamental 1.1 Hz is locked.
    assert all(abs(hz - 2.2) > 0.2 for hz, _, _ in ranked)

    # Pure tone at 2.2 Hz with NO fundamental at 1.1 Hz still locks onto 2.2 Hz.
    pure = np.full_like(freqs, 1.0) + 100.0 * np.exp(-0.5 * ((freqs - 2.2) / 0.06) ** 2)
    ranked_pure = harmonic_rank_peaks(
        freqs, pure, 0.5, 4.0, 1.0, suppress_harmonics=True
    )
    assert ranked_pure[0][0] == pytest.approx(2.2, abs=0.05)


def test_spatial_motion_score_ignores_uniform_flicker_but_catches_movement():
    a = np.full((64, 64), 100, np.uint8)
    b = np.full((64, 64), 140, np.uint8)
    assert spatial_motion_score(a, b) == 0.0

    # Shifted pattern produces clear spatial motion score.
    p1 = np.zeros((64, 64), np.uint8)
    p1[20:44, 20:44] = 200
    p2 = np.roll(p1, 8, axis=1)
    assert spatial_motion_score(p1, p2) > 0.04


def test_hotspot_power_spectrum_boosts_localized_rhythm_snr():
    rng = np.random.default_rng(0)
    fps = 30.0
    n = 150
    t = np.arange(n) / fps
    # 90% noisy static wall + small 10x10 patch oscillating at 0.4 Hz.
    frames = rng.normal(100.0, 2.5, (n, 32, 32)).astype(np.float32)
    frames[:, 10:18, 10:18] += (8.0 * np.sin(2 * np.pi * 0.4 * t))[:, None, None]

    freqs, power, hotspot = hotspot_power_spectrum(frames, fps, 0.15, 2.0)
    assert hotspot is not None
    assert hotspot.shape == (32, 32)
    # Hotspot concentrates energy on the moving patch, not the static wall.
    assert float(hotspot[10:18, 10:18].mean()) > 5.0 * float(hotspot[0:8, 0:8].mean())
    # Peak frequency matches 0.4 Hz with high SNR.
    peak_idx = int(np.argmax(power[2:])) + 2
    assert float(freqs[peak_idx]) == pytest.approx(0.4, abs=0.08)


def test_hotspot_power_spectrum_cancels_global_iframe_flicker():
    rng = np.random.default_rng(1)
    fps = 15.0
    n = 120
    t = np.arange(n) / fps
    # Full-frame 1.0 Hz I-frame pulse + localized 0.5 Hz chest breathing.
    frames = rng.normal(80.0, 1.5, (n, 32, 32)).astype(np.float32)
    frames += (10.0 * np.sin(2 * np.pi * 1.0 * t))[:, None, None]
    frames[:, 12:20, 12:20] += (5.0 * np.sin(2 * np.pi * 0.5 * t))[:, None, None]

    freqs, power, hotspot = hotspot_power_spectrum(
        frames, fps, 0.25, 1.2, cancel_global_flicker=True
    )
    assert hotspot is not None
    peak_idx = int(np.argmax(power[2:])) + 2
    assert float(freqs[peak_idx]) == pytest.approx(0.5, abs=0.08)

    # 4-D RGB stacks reduce cleanly to 1-D power and 2-D hotspot.
    rgb_frames = np.repeat(frames[..., None], 3, axis=-1)
    f4, p4, h4 = hotspot_power_spectrum(
        rgb_frames, fps, 0.25, 1.2, cancel_global_flicker=True
    )
    assert p4.ndim == 1 and len(p4) == len(f4)
    assert h4 is not None and h4.shape == (32, 32)

    # Smooth localized rhythm on noisier background keeps high SNR above background floor.
    from eulerian_magnification.signal import noise_floor_median

    smooth = rng.normal(100.0, 2.0, (120, 32, 32)).astype(np.float32)
    smooth[:, 10:20, 10:20] = (
        rng.normal(150.0, 0.1, (120, 10, 10)).astype(np.float32)
        + (5.0 * np.sin(2 * np.pi * 0.5 * np.arange(120) / 20.0))[:, None, None]
    )
    fs, ps, _ = hotspot_power_spectrum(
        smooth, 20.0, 0.25, 1.2, cancel_global_flicker=True
    )
    pk = int(np.argmax(ps[2:])) + 2
    assert float(fs[pk]) == pytest.approx(0.5, abs=0.08)
    assert float(ps[pk]) / noise_floor_median(ps) > 20.0
