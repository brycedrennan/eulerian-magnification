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


def test_tracks_tiny_sub_milliradian_phase_shift():
    """Float32 arccos collapses to 0 below ~5e-4 rad; cartToPolar preserves small shifts."""
    from eulerian_magnification.motion import _Level

    x = np.arange(64)
    shift = 1e-4
    b0 = np.tile(np.cos(2 * np.pi * x / 8), (32, 1)).astype(np.float32)
    b1 = np.tile(np.cos(2 * np.pi * x / 8 - shift), (32, 1)).astype(np.float32)
    level = _Level(b0, FPS, 0.5, 2.0, 1)
    level.magnify(b1, 10, 2)
    assert np.median(level.phase_cos) == pytest.approx(-shift, rel=0.05)


def test_validates_motion_arguments_eagerly():
    with pytest.raises(ValueError, match="fps/2"):
        magnify_motion([], FPS, 1, 20)
    for levels in (0, 1):
        with pytest.raises(ValueError, match="levels must be at least 2"):
            magnify_motion([], FPS, 0.5, 2.0, levels=levels)
    for sigma in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="sigma must be a positive number"):
            magnify_motion([], FPS, 0.5, 2.0, sigma=sigma)
    tiny = np.zeros((16, 16, 3), np.uint8)
    with pytest.raises(ValueError, match="too small"):
        list(magnify_motion([tiny, tiny], FPS, 0.5, 2.0))


def test_riesz_kernel_cache_is_bounded():
    from eulerian_magnification.motion import _riesz_kernels

    assert _riesz_kernels.cache_info().maxsize == 64


def test_motion_near_left_border_does_not_wrap_to_right_border():
    """Unpadded FFT Riesz leaks oscillating edges across opposite borders."""
    x = np.arange(W)
    frames = []
    for t in range(60):
        img = np.full((H, W, 3), 120, np.uint8)
        shift = 0.8 * np.sin(2 * np.pi * 1.0 * t / FPS)
        edge = np.clip(120 + 80 * np.tanh((x[:12] - (2 + shift)) / 1.5), 0, 255)
        img[:, :12, :] = edge[None, :, None].astype(np.uint8)
        img[:, W - 4 :, :] = 220  # completely static sharp edge on opposite border
        frames.append(img)

    out = np.stack(list(magnify_motion(frames, FPS, 0.5, 2.0, amplification=20)))
    inp = np.stack(frames)
    assert np.abs(out[20:, :, -4:].astype(int) - inp[20:, :, -4:]).max() <= 1


def test_noise_floor_suppresses_background_shimmer_while_keeping_motion():
    rng = np.random.default_rng(7)
    noisy = [
        np.clip(f.astype(float) + rng.normal(0, 3.0, f.shape), 0, 255)
        .round()
        .astype(np.uint8)
        for f in wobbling_blob(1.0)
    ]
    inp = np.stack(noisy)
    raw = np.stack(list(magnify_motion(noisy, FPS, 0.5, 2.0, amplification=20)))
    clean = np.stack(
        list(magnify_motion(noisy, FPS, 0.5, 2.0, amplification=20, noise_floor=0.015))
    )
    shimmer_raw = np.abs(raw[40:, :24, :24].astype(float) - inp[40:, :24, :24]).mean()
    shimmer_clean = np.abs(
        clean[40:, :24, :24].astype(float) - inp[40:, :24, :24]
    ).mean()
    assert shimmer_raw > 1.0
    assert shimmer_clean < 0.1 * shimmer_raw
    assert motion_amplitude(clean, 1.0) > 3 * motion_amplitude(noisy, 1.0)

    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="noise_floor must be"):
            magnify_motion([], FPS, 0.5, 2.0, noise_floor=bad)
