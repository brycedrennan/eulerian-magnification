import numpy as np

from eulerian_magnification.pyramid import (
    build_laplacian,
    collapse_laplacian,
    default_levels,
)


def test_roundtrip_odd_size():
    img = np.random.default_rng(0).random((101, 67, 3)).astype(np.float32)
    pyramid = build_laplacian(img, 4)
    assert [p.shape[:2] for p in pyramid] == [(101, 67), (51, 34), (26, 17), (13, 9)]
    np.testing.assert_allclose(collapse_laplacian(pyramid), img, atol=1e-5)


def test_default_levels():
    assert default_levels((544, 960)) == 6
    assert default_levels((10, 10)) == 1
