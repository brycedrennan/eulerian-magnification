import numpy as np

from eulerian_magnification.linear import (
    level_amplifications,
    magnify_color,
    magnify_motion,
)
from tests.base import FPS, FRAMES, motion_amplitude, wobbling_blob


def test_amplifies_motion_in_band():
    before = motion_amplitude(wobbling_blob(1.0), 1.0)
    after = motion_amplitude(magnify_motion(wobbling_blob(1.0), FPS, 0.5, 2.0, 10), 1.0)
    assert after > 2.5 * before


def test_leaves_motion_outside_band_mostly_alone():
    before = motion_amplitude(wobbling_blob(5.0), 5.0)
    after = motion_amplitude(magnify_motion(wobbling_blob(5.0), FPS, 0.5, 2.0, 10), 5.0)
    assert after < 1.5 * before


def test_static_video_is_unchanged():
    frame = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    for out in magnify_motion([frame] * 10, FPS, 0.5, 2.0, 50):
        np.testing.assert_array_equal(out, frame)


def test_level_amplifications_attenuate_fine_levels():
    alphas = level_amplifications((544, 960), 6, amplification=50, wavelength_cutoff=80)
    assert alphas[0] == alphas[-1] == 0  # finest level and residual untouched
    assert 0 < alphas[1] < alphas[2] == 50


def test_color_amplifies_brightness_flicker():
    t = np.arange(FRAMES) / FPS
    level = 128 + 2 * np.sin(2 * np.pi * 1.0 * t)
    frames = [
        np.full((64, 64, 3), v, np.float32).round().astype(np.uint8) for v in level
    ]
    out = np.array(
        [f.mean() for f in magnify_color(frames, FPS, 0.5, 2.0, 10, level=2)]
    )
    assert np.ptp(out[FRAMES // 2 :]) > 5 * np.ptp(level[FRAMES // 2 :])
