import numpy as np
import pytest

from eulerian_magnification.baby import (
    BabyTracker,
    BreathingSpot,
    PersonBox,
    PersonDetector,
    build_baby_mask,
    draw_baby_overlay,
    find_breathing_spot,
)


def _crib_with_iframe_pulse_and_breathing_baby(
    fps: float = 15.0, n: int = 120, breath_hz: float = 0.55
) -> np.ndarray:
    """Simulate a 15 fps IR Reolink crib stream with a strong 1.0 Hz I-frame pulse."""
    rng = np.random.default_rng(123)
    h, w = 36, 64
    t = np.arange(n, dtype=np.float32) / fps
    # Background crib + IR sensor grain.
    frames = rng.normal(70.0, 1.5, (n, h, w)).astype(np.float32)
    # Full-frame 1.0 Hz H.264 I-frame pulsing across EVERY pixel (5x stronger than baby!).
    iframe_pulse = 6.0 * np.sin(2.0 * np.pi * 1.0 * t)
    # Also add spatial texture pulse (simulates I-frame sharpening across crib bars).
    bars = ((np.arange(w) % 6) < 2).astype(np.float32)[None, None, :]
    frames += iframe_pulse[:, None, None] * (1.0 + 0.8 * bars)
    # Localized sleeping baby chest at (x=40..50, y=14..24) breathing at 0.55 Hz.
    baby_breath = 4.5 * np.sin(2.0 * np.pi * breath_hz * t)
    frames[:, 14:24, 40:50] += baby_breath[:, None, None]
    return frames


def test_find_breathing_spot_ignores_iframe_pulse_and_locks_baby_chest():
    frames = _crib_with_iframe_pulse_and_breathing_baby(fps=15.0, n=120, breath_hz=0.55)
    spot = find_breathing_spot(frames, fps=15.0, f_lo=0.25, f_hi=1.1)
    assert spot is not None
    # Locks onto the baby chest center (~45/64=0.70, ~19/36=0.53) and 0.55 Hz, not 1.0 Hz!
    assert spot.center[0] == pytest.approx(45 / 64, abs=0.1)
    assert spot.center[1] == pytest.approx(19 / 36, abs=0.12)
    assert spot.hz == pytest.approx(0.55, abs=0.08)
    assert spot.snr >= 4.5

    # Pure static noise with no breathing returns None cleanly.
    noise = np.random.default_rng(0).normal(80.0, 2.0, (90, 36, 64)).astype(np.float32)
    assert find_breathing_spot(noise, fps=15.0) is None


def test_person_detector_loads_bundled_nanodet_and_validates():
    with pytest.raises(ValueError, match="score_threshold"):
        PersonDetector(score_threshold=1.5)
    det = PersonDetector()
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    assert det.detect(blank) == []


def test_baby_tracker_hybrid_person_plus_breathing_and_overlay(monkeypatch):
    frames_small = _crib_with_iframe_pulse_and_breathing_baby(
        fps=15.0, n=120, breath_hz=0.55
    )
    tracker = BabyTracker(detect_every=1, smooth=0.5, hold_frames=2)
    fake_person = PersonBox(box=(0.55, 0.30, 0.30, 0.45), score=0.75)
    monkeypatch.setattr(tracker._detector, "detect", lambda _f: [fake_person])

    frame = np.full((180, 320, 3), 80, dtype=np.uint8)
    mask0, person, spot0 = tracker.update(frame)
    assert person is not None
    assert spot0 is None
    assert mask0.shape == (180, 320)
    assert mask0[95, 224] > 0.7  # inside baby box
    assert mask0[10, 10] == 0.0  # outside crib

    # Breathing physics refines the lock onto the chest spot inside the person box.
    spot = tracker.update_breathing(frames_small, fps=15.0)
    assert spot is not None
    assert spot.hz == pytest.approx(0.55, abs=0.08)
    zb = tracker.zoom_box()
    assert zb is not None
    assert 0.0 <= zb[0] < zb[0] + zb[2] <= 1.0

    # Overlay draws calmly without mutating input.
    orig = frame.copy()
    drawn = draw_baby_overlay(frame, person, spot)
    np.testing.assert_array_equal(frame, orig)
    assert not np.array_equal(drawn, frame)

    # Mask works with breathing spot alone (e.g. dark IR swaddled baby missed by person detector).
    mask_spot = build_baby_mask(
        (180, 320), None, BreathingSpot((0.6, 0.4, 0.2, 0.2), (0.7, 0.5), 0.55, 10.0)
    )
    assert mask_spot[90, 224] > 0.7
    assert mask_spot[10, 10] == 0.0

    # Smooth IR-lit chest (lower noise than dark background) must still lock cleanly.
    rng = np.random.default_rng(7)
    t = np.arange(120) / 20.0
    smooth_scene = rng.normal(100.0, 2.0, (120, 36, 64)).astype(np.float32)
    smooth_scene[:, 12:24, 24:40] = (
        rng.normal(150.0, 0.1, (120, 12, 16)).astype(np.float32)
        + (5.0 * np.sin(2 * np.pi * 0.5 * t))[:, None, None]
    )
    smooth_spot = find_breathing_spot(smooth_scene, 20.0)
    assert smooth_spot is not None
    assert smooth_spot.hz == pytest.approx(0.5, abs=0.08)

    # Off-crop projected person boxes must not paint a stray 1px border line.
    off_crop = draw_baby_overlay(
        frame, PersonBox(box=(1.2, 0.1, 0.2, 0.3), score=0.9), None
    )
    np.testing.assert_array_equal(off_crop, frame)

    tracker.reset()
    assert tracker.person is None
    assert tracker.spot is None
    assert tracker.zoom_box() is None
