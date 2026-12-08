import numpy as np
import pytest

from eulerian_magnification.motion import magnify_motion, riesz
from tests.base import FPS, FRAMES, motion_amplitude, wobbling_blob

H, W = 64, 128


def _stripes(wavelength: int, shift: float, freq: float):
    x = np.arange(W)
    for t in range(FRAMES):
        s = shift * np.sin(2 * np.pi * freq * t / FPS)
        row = 128 + 60 * np.cos(2 * np.pi * (x - s) / wavelength)
        yield np.repeat(np.tile(row, (H, 1))[..., None], 3, 2).round().astype(np.uint8)


def _stripe_shift(frames, wavelength: int, freq: float) -> float:
    """Amplitude (pixels) of the stripes' sideways motion at `freq`, ignoring the first half."""
    k = W // wavelength
    phase = np.unwrap(
        [np.angle(np.fft.rfft(f[..., 1].astype(float).mean(0))[k]) for f in frames]
    )
    s = (-phase * wavelength / (2 * np.pi))[FRAMES // 2 :]
    t = np.arange(FRAMES)[FRAMES // 2 :] / FPS
    return 2 * abs(np.mean((s - s.mean()) * np.exp(-2j * np.pi * freq * t)))


def test_riesz_of_cosine_is_sine():
    x = np.arange(64)
    band = np.tile(np.cos(2 * np.pi * x / 8), (32, 1)).astype(np.float32)
    rx, ry = riesz(band)
    np.testing.assert_allclose(
        rx, np.tile(np.sin(2 * np.pi * x / 8), (32, 1)), atol=1e-5
    )
    np.testing.assert_allclose(ry, 0, atol=1e-5)


def test_shifts_stripes_by_one_plus_amplification():
    before = _stripe_shift(_stripes(8, 0.2, 1.0), 8, 1.0)
    after = _stripe_shift(
        magnify_motion(_stripes(8, 0.2, 1.0), FPS, 0.5, 2.0, 10), 8, 1.0
    )
    assert after / before == pytest.approx(11, rel=0.1)


def test_amplifies_blob_motion_in_band_only():
    in_band = motion_amplitude(
        magnify_motion(wobbling_blob(1.0), FPS, 0.5, 2.0, 10), 1.0
    )
    out_band = motion_amplitude(
        magnify_motion(wobbling_blob(5.0), FPS, 0.5, 2.0, 10), 5.0
    )
    assert in_band > 3 * motion_amplitude(wobbling_blob(1.0), 1.0)
    assert out_band < 2 * motion_amplitude(wobbling_blob(5.0), 5.0)


def test_static_video_is_unchanged():
    frame = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    for out in magnify_motion([frame] * 10, FPS, 0.5, 2.0, 50):
        assert np.abs(out.astype(int) - frame).max() <= 1
