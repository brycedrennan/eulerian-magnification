import numpy as np
import pytest

from eulerian_magnification.filters import Bandpass, MultiBandpass, merge_bands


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


def test_multibandpass_passes_both_bands_and_suppresses_between():
    fps = 30
    t = np.arange(900) / fps
    tail = slice(450, None)
    filt = lambda: MultiBandpass(fps, [(0.6, 1.0), (3.5, 4.5)], order=2)  # noqa: E731
    assert _run(filt(), np.sin(2 * np.pi * 0.8 * t))[tail].std() == pytest.approx(
        np.sqrt(0.5), rel=0.08
    )
    assert _run(filt(), np.sin(2 * np.pi * 4.0 * t))[tail].std() == pytest.approx(
        np.sqrt(0.5), rel=0.08
    )
    # Frequency right between the two bands and above them are both suppressed.
    assert _run(filt(), np.sin(2 * np.pi * 2.2 * t))[tail].std() < 0.08
    assert _run(filt(), np.sin(2 * np.pi * 8.0 * t))[tail].std() < 0.05


def test_merge_bands_merges_overlaps_and_validates():
    assert merge_bands([(2.0, 3.0), (0.5, 1.0), (0.8, 1.5)]) == [
        (0.5, 1.5),
        (2.0, 3.0),
    ]
    with pytest.raises(ValueError, match="at least one"):
        merge_bands([])
    with pytest.raises(ValueError, match="need 0 < freq_min < freq_max"):
        merge_bands([(2.0, 1.0)])
