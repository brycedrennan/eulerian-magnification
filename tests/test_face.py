from pathlib import Path

import numpy as np
import pytest

import eulerian_magnification as em
from eulerian_magnification.face import (
    Face,
    FaceTracker,
    build_face_mask,
    draw_face_overlay,
)


def _synthetic_face_frame():
    """Frame with a skin-colored face oval, dark hair, eyes, mouth, and blue background."""
    frame = np.full((240, 240, 3), (200, 100, 40), np.uint8)  # cool blue background
    skin_bgr = (120, 155, 210)
    # Face oval centered at (120, 120), size ~100x130
    yy, xx = np.mgrid[:240, :240]
    in_face = ((xx - 120) / 50.0) ** 2 + ((yy - 120) / 65.0) ** 2 <= 1.0
    frame[in_face] = skin_bgr
    # Dark hair strip at top of oval
    frame[(yy < 72) & in_face] = (20, 20, 20)
    # Dark eyes & mouth
    for ex, ey in [(100, 108), (140, 108)]:
        frame[((xx - ex) ** 2 + (yy - ey) ** 2) <= 36] = (15, 15, 15)
    frame[((xx - 120) / 18.0) ** 2 + ((yy - 148) / 7.0) ** 2 <= 1.0] = (50, 40, 140)
    face = Face(
        box=(70.0, 55.0, 100.0, 130.0),
        right_eye=(100.0, 108.0),
        left_eye=(140.0, 108.0),
        nose=(120.0, 128.0),
        right_mouth=(104.0, 148.0),
        left_mouth=(136.0, 148.0),
        score=0.95,
    )
    return frame, face


def test_build_face_mask_excludes_background_eyes_mouth_and_hair():
    frame, face = _synthetic_face_frame()
    skin_mask = build_face_mask(frame, [face], skin=True)
    assert skin_mask.shape == (240, 240)
    assert skin_mask.dtype == np.float32
    # Background, hair, eyes, mouth are excluded; forehead & cheeks are kept.
    assert skin_mask[10, 10] == 0.0
    assert skin_mask[62, 120] < 0.2  # dark hair at top
    assert skin_mask[108, 100] < 0.2  # right eye
    assert skin_mask[108, 140] < 0.2  # left eye
    assert skin_mask[148, 120] < 0.2  # mouth
    assert skin_mask[88, 120] > 0.7  # forehead skin
    assert skin_mask[128, 96] > 0.7  # right cheek skin
    assert skin_mask[128, 144] > 0.7  # left cheek skin

    # Without skin gating, eyes/hair inside the oval stay included while background stays 0.
    oval_mask = build_face_mask(frame, [face], skin=False)
    assert oval_mask[10, 10] == 0.0
    assert oval_mask[108, 100] > 0.8


def test_draw_face_overlay_marks_boundary_without_mutating_input():
    frame, face = _synthetic_face_frame()
    mask = build_face_mask(frame, [face], skin=True)
    original = frame.copy()
    drawn = draw_face_overlay(frame, mask)
    np.testing.assert_array_equal(frame, original)
    assert drawn.shape == frame.shape
    assert not np.array_equal(drawn, frame)


def test_face_tracker_bundled_model_and_smoothing(monkeypatch):
    # Bundled ONNX model loads and runs cleanly on a blank frame.
    blank = np.zeros((180, 320, 3), np.uint8)
    mask = em.face_mask(blank, skin=True)
    assert mask.shape == (180, 320)
    assert mask.max() == 0.0

    # Verify EMA smoothing, hold_frames dropout tolerance, and reset().
    frame, f0 = _synthetic_face_frame()
    f1 = Face(
        box=(80.0, 55.0, 100.0, 130.0),
        right_eye=(110.0, 108.0),
        left_eye=(150.0, 108.0),
        nose=(130.0, 128.0),
        right_mouth=(114.0, 148.0),
        left_mouth=(146.0, 148.0),
        score=0.95,
    )
    sequence = iter([[f0], [f1], [], []])
    tracker = FaceTracker(detect_every=1, smooth=0.5, hold_frames=1)
    monkeypatch.setattr(tracker, "detect", lambda _frame: next(sequence))

    _, faces0 = tracker.update(frame, skin=True)
    assert faces0[0].box[0] == pytest.approx(70.0)
    _, faces1 = tracker.update(frame, skin=True)
    assert faces1[0].box[0] == pytest.approx(75.0)  # smoothed halfway from 70 -> 80
    _, faces2 = tracker.update(frame, skin=True)
    assert len(faces2) == 1  # held for 1 missed frame
    _, faces3 = tracker.update(frame, skin=True)
    assert faces3 == []  # cleared after hold_frames exceeded


def test_face_tracker_on_local_face_video():
    local = Path("eulerian_source_videos/face.mp4")
    if not local.is_file():
        pytest.skip("local MIT face.mp4 not downloaded")
    _, frames = em.read_video(local)
    first = next(frames)
    tracker = FaceTracker(detect_every=2)
    mask, faces = tracker.update(first, skin=True)
    assert len(faces) == 1
    assert faces[0].score > 0.7
    assert mask[5, 5] == 0.0
    assert 0.1 < (mask > 0.4).mean() < 0.7
    re_x, re_y = round(faces[0].right_eye[0]), round(faces[0].right_eye[1])
    assert mask[re_y, re_x] < 0.15


def test_face_tracker_validates_arguments():
    with pytest.raises(ValueError, match="score_threshold"):
        FaceTracker(score_threshold=1.5)
    with pytest.raises(ValueError, match="detect_every"):
        FaceTracker(detect_every=0)
    with pytest.raises(ValueError, match="smooth"):
        FaceTracker(smooth=0.0)
