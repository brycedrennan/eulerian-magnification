import numpy as np
import pytest

from eulerian_magnification.color import from_yiq, magnify_color, to_yiq
from tests.base import FPS, FRAMES


def test_yiq_roundtrip_is_exact():
    img = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    np.testing.assert_array_equal(from_yiq(to_yiq(img)), img)


def test_gray_has_no_color():
    yiq = to_yiq(np.full((1, 1, 3), 200, np.uint8))
    np.testing.assert_allclose(yiq[0, 0], [200 / 255, 0, 0], atol=1e-6)


def test_from_yiq_clips():
    assert from_yiq(np.array([[[2.0, 0, 0], [-1.0, 0, 0]]], np.float32)).tolist() == [
        [[255, 255, 255], [0, 0, 0]]
    ]


def test_amplifies_brightness_flicker_in_band():
    t = np.arange(FRAMES) / FPS
    level = 128 + 2 * np.sin(2 * np.pi * 1.0 * t)
    frames = [np.full((64, 64, 3), v).round().astype(np.uint8) for v in level]
    out = np.array(
        [f.mean() for f in magnify_color(frames, FPS, 0.5, 2.0, 10, level=2)]
    )
    assert np.ptp(out[FRAMES // 2 :]) > 5 * np.ptp(level[FRAMES // 2 :])


def test_static_video_is_unchanged():
    frame = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    for out in magnify_color([frame] * 10, FPS, 0.5, 2.0, 50):
        np.testing.assert_array_equal(out, frame)


def test_validates_color_arguments_eagerly():
    with pytest.raises(ValueError, match="fps/2"):
        magnify_color([], FPS, 1, 20)
    with pytest.raises(ValueError, match="level must be non-negative"):
        magnify_color([], FPS, 0.5, 2.0, level=-1)


def test_track_motion_reduces_ghosting_on_moving_pulsing_face():
    """Advecting the filter along DIS optical flow cuts ghosting while keeping the pulse."""
    h, w, n = 144, 192, 150
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    frames, centers = [], []
    for t in range(n):
        cx = 96.0 + 20.0 * np.sin(2 * np.pi * 0.6 * t / FPS)
        cy = 72.0 + 8.0 * np.cos(2 * np.pi * 0.4 * t / FPS)
        centers.append((cx, cy))
        pulse = 3.0 * np.sin(2 * np.pi * 1.2 * t / FPS)
        img = np.full((h, w, 3), (80, 90, 100), np.float32)
        in_face = ((xx - cx) / 28.0) ** 2 + ((yy - cy) / 36.0) ** 2 <= 1.0
        img[in_face] = (120.0, 150.0 + pulse, 200.0 - 0.5 * pulse)
        frames.append(np.clip(img, 0, 255).round().astype(np.uint8))

    plain = list(magnify_color(frames, FPS, 0.9, 1.5, amplification=30, level=3))
    tracked = list(
        magnify_color(
            frames, FPS, 0.9, 1.5, amplification=30, level=3, track_motion=True
        )
    )

    def metrics(out):
        center_g, ghost = [], []
        for f, orig, (cx, cy) in zip(out[75:], frames[75:], centers[75:], strict=True):
            ix, iy = round(cx), round(cy)
            center_g.append(float(f[iy - 8 : iy + 8, ix - 8 : ix + 8, 1].mean()))
            bg = ((xx - cx) / 36.0) ** 2 + ((yy - cy) / 44.0) ** 2 > 1.0
            ghost.append(float(np.abs(f[bg].astype(float) - orig[bg]).mean()))
        sig = np.array(center_g) - np.mean(center_g)
        t_arr = np.arange(len(sig)) / FPS
        pulse_amp = 2 * abs(np.mean(sig * np.exp(-2j * np.pi * 1.2 * t_arr)))
        return pulse_amp, float(np.mean(ghost))

    _, ghost_plain = metrics(plain)
    pulse_tracked, ghost_tracked = metrics(tracked)
    assert ghost_tracked < 0.5 * ghost_plain
    assert pulse_tracked > 30.0  # strong 1.2 Hz pulse preserved inside moving face

    # Tiny synthetic frames (<12px) and wide/thin strips (12..15px tall) skip NaN DIS flow.
    tiny = [np.full((8, 8, 3), 100, np.uint8) for _ in range(10)]
    out_tiny = list(
        magnify_color(tiny, FPS, 0.9, 1.5, amplification=10, level=1, track_motion=True)
    )
    assert len(out_tiny) == 10 and out_tiny[0].shape == (8, 8, 3)

    strip = [np.full((14, 240, 3), 128, np.uint8) for _ in range(5)]
    out_strip = list(
        magnify_color(
            strip, FPS, 0.9, 1.5, amplification=10, level=1, track_motion=True
        )
    )
    assert out_strip[-1].mean() == pytest.approx(128.0, abs=1.0)
