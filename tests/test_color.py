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
