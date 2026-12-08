import numpy as np

from eulerian_magnification.transforms import from_yiq, to_yiq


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
