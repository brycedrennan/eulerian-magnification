import numpy as np
import pytest

from eulerian_magnification.filters import Bandpass


def _run(filt, signal):
    return np.array([filt(np.full(2, v, np.float32))[0] for v in signal])


def test_passes_band_and_rejects_outside():
    fps = 30
    t = np.arange(600) / fps
    tail = slice(300, None)  # after the filter settles
    in_band = _run(Bandpass(fps, 0.8, 1.2, order=2), np.sin(2 * np.pi * 1.0 * t))
    out_band = _run(Bandpass(fps, 0.8, 1.2, order=2), np.sin(2 * np.pi * 5.0 * t))
    assert in_band[tail].std() == pytest.approx(np.sqrt(0.5), rel=0.05)
    assert out_band[tail].std() < 0.02


def test_constant_input_gives_zero_from_first_frame():
    out = _run(Bandpass(30, 0.4, 3), [7.0] * 10)
    np.testing.assert_allclose(out, 0, atol=1e-5)


def test_keeps_float32():
    assert Bandpass(30, 0.4, 3)(np.ones(3, np.float32)).dtype == np.float32


def test_rejects_band_above_nyquist():
    with pytest.raises(ValueError, match="fps/2"):
        Bandpass(30, 1, 20)


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_rejects_bad_fps(fps):
    with pytest.raises(ValueError, match="fps must be a positive number"):
        Bandpass(fps, 1, 2)


@pytest.mark.parametrize("order", [0, -1])
def test_rejects_non_positive_order(order):
    with pytest.raises(ValueError, match="order must be at least 1"):
        Bandpass(30, 1, 2, order=order)
