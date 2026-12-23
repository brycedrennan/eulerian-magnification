import warnings

import cv2
import numpy as np
import pytest

import eulerian_magnification as em
from tests.base import FPS

SIZE, SUBJECT = 192, slice(64, 128)


def scene(shift=(0.0, 0.0), subject=0.0, seed=0) -> np.ndarray:
    """Textured wall with a textured square in the middle, moved sideways by `subject` pixels."""
    rng = np.random.default_rng(seed)
    wall, square = (
        cv2.GaussianBlur(rng.uniform(0, 255, (SIZE + 40, SIZE + 40)), (0, 0), 2)
        for _ in range(2)
    )
    mask = np.zeros_like(wall)
    mask[84:148, 84:148] = 1

    def move(image, x, y):
        matrix = np.array([[1, 0, x - 20], [0, 1, y - 20]], float)
        return cv2.warpAffine(image, matrix, (SIZE, SIZE), flags=cv2.INTER_CUBIC)

    x, y = shift
    alpha = move(mask, x + subject, y)
    image = move(wall, x, y) * (1 - alpha) + move(square, x + subject, y) * alpha
    image = np.clip((image - 128) * 4 + 128, 0, 255).round().astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def movement(frames, area, freq) -> float:
    """Amplitude in pixels at `freq` Hz of the sideways motion of one area, after 2 seconds."""
    patches = [f[area][..., 1].astype(np.float32) for f in frames]
    window = cv2.createHanningWindow(patches[0].shape[::-1], cv2.CV_32F)
    x = [cv2.phaseCorrelate(patches[0], p, window)[0][0] for p in patches]
    x = np.array(x[2 * FPS :])
    t = np.arange(len(x)) / FPS
    return 2 * abs(np.mean((x - x.mean()) * np.exp(-2j * np.pi * freq * t)))


def test_magnifies_subject_but_not_shake():
    """Shake is in the amplified band and bigger than the motion of interest."""
    t = np.arange(6 * FPS) / FPS
    wobble = 0.2 * np.sin(2 * np.pi * t)
    shake = [
        (np.sin(2 * np.pi * a), 2 * np.sin(2 * np.pi * 0.7 * a) + a / 2) for a in t
    ]
    frames = [scene(s, w) for s, w in zip(shake, wobble, strict=True)]
    wall, subject = np.s_[4:60, 4:188], np.s_[SUBJECT, SUBJECT]

    def magnify(**options):
        return list(em.magnify_frames(frames, FPS, (0.6, 1.6), 5, **options))

    assert movement(magnify(), wall, 1.0) > 2
    steady = magnify(stabilize=True)
    assert movement(steady, wall, 1.0) < 0.05
    assert movement(steady, subject, 1.0) == pytest.approx(0.2 * 6, rel=0.3)


def test_edges_keep_last_known_content():
    shifts = [(0, 0), (6, 0), (-6.4, 3), (0, -7.7), (2, 2)]
    out = list(em.stabilize_frames(scene(s) for s in shifts))
    for frame in out:
        assert np.abs(frame.astype(int) - out[0]).mean() < 4
        assert np.abs(frame[:, :3].astype(int) - out[0][:, :3]).mean() < 12


def test_starts_over_at_a_cut():
    a, b = scene(), scene(seed=1)
    with pytest.warns(UserWarning, match=r"started over 1 time\(s\)"):
        out = list(em.stabilize_frames([a, a, b, b]))
    np.testing.assert_array_equal(out[1], a)
    np.testing.assert_array_equal(out[2], b)


def test_featureless_frames_pass_through():
    blank = np.zeros((32, 32, 3), np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = list(em.stabilize_frames([blank, blank + 9]))
    np.testing.assert_array_equal(out, [blank, blank + 9])
