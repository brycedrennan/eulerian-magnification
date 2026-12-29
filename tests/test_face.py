import itertools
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


def test_face_tracker_stabilizes_noisy_skin_mask_and_tracks_motion(monkeypatch):
    frame, f0 = _synthetic_face_frame()
    rng = np.random.default_rng(7)

    raw_tracker = FaceTracker(detect_every=1, smooth=1.0)
    stab_tracker = FaceTracker(detect_every=2, smooth=0.4)

    def _jitter(face: Face) -> Face:
        dx, dy = rng.normal(0.0, 1.0, 2)
        return Face(
            box=(face.box[0] + dx, face.box[1] + dy, face.box[2], face.box[3]),
            right_eye=(face.right_eye[0] + dx, face.right_eye[1] + dy),
            left_eye=(face.left_eye[0] + dx, face.left_eye[1] + dy),
            nose=(face.nose[0] + dx, face.nose[1] + dy),
            right_mouth=(face.right_mouth[0] + dx, face.right_mouth[1] + dy),
            left_mouth=(face.left_mouth[0] + dx, face.left_mouth[1] + dy),
            score=face.score,
        )

    raw_masks = []
    stab_masks = []
    for _ in range(20):
        noisy = np.clip(
            frame.astype(np.float32) + rng.normal(0.0, 10.0, frame.shape), 0, 255
        ).astype(np.uint8)
        jf = _jitter(f0)
        monkeypatch.setattr(raw_tracker, "detect", lambda _f, face=jf: [face])
        monkeypatch.setattr(stab_tracker, "detect", lambda _f, face=jf: [face])
        m_raw, _ = raw_tracker.update(noisy, skin=True)
        m_stab, _ = stab_tracker.update(noisy, skin=True)
        raw_masks.append(m_raw)
        stab_masks.append(m_stab)

    raw_diff = float(
        np.mean([np.abs(a - b).mean() for a, b in itertools.pairwise(raw_masks)])
    )
    stab_diff = float(
        np.mean([np.abs(a - b).mean() for a, b in itertools.pairwise(stab_masks)])
    )
    assert stab_diff < raw_diff * 0.25

    # When the face moves significantly, motion-compensated blending follows promptly.
    shifted_frame = np.roll(frame, 30, axis=1)
    shifted_face = Face(
        box=(f0.box[0] + 30.0, f0.box[1], f0.box[2], f0.box[3]),
        right_eye=(f0.right_eye[0] + 30.0, f0.right_eye[1]),
        left_eye=(f0.left_eye[0] + 30.0, f0.left_eye[1]),
        nose=(f0.nose[0] + 30.0, f0.nose[1]),
        right_mouth=(f0.right_mouth[0] + 30.0, f0.right_mouth[1]),
        left_mouth=(f0.left_mouth[0] + 30.0, f0.left_mouth[1]),
        score=f0.score,
    )
    monkeypatch.setattr(stab_tracker, "detect", lambda _f: [shifted_face])
    for _ in range(6):
        moved_mask, _ = stab_tracker.update(shifted_frame, skin=True)
    # New forehead location (x=150, y=88) is active; old left cheek edge (x=76, y=128) cleared.
    assert moved_mask[88, 150] > 0.65
    assert moved_mask[128, 76] < 0.15


def test_face_tracker_resets_on_frame_size_change_and_honors_hold_frames(monkeypatch):
    frame, f0 = _synthetic_face_frame()
    calls = 0

    def fake_detect(_fr):
        nonlocal calls
        calls += 1
        return [f0] if calls == 1 else []

    tracker = FaceTracker(detect_every=3, smooth=0.4, hold_frames=6)
    monkeypatch.setattr(tracker, "detect", fake_detect)

    _, faces = tracker.update(frame, skin=True)
    assert len(faces) == 1
    # hold_frames=6 with detect_every=3 -> clears after max(1, 6//3)=2 missed detections (~9 frames, not 21).
    for _ in range(9):
        _, faces = tracker.update(frame, skin=True)
    assert faces == []

    # Changing frame dimensions forces an immediate reset and re-detection.
    calls = 0
    _, faces = tracker.update(frame, skin=True)
    assert len(faces) == 1
    small = frame[::2, ::2]
    _, faces_resized = tracker.update(small, skin=True)
    assert (
        faces_resized == []
    )  # stale full-res face cleared instead of projected onto half-res


def test_face_tracker_validates_arguments():
    with pytest.raises(ValueError, match="score_threshold"):
        FaceTracker(score_threshold=1.5)
    with pytest.raises(ValueError, match="detect_every"):
        FaceTracker(detect_every=0)
    with pytest.raises(ValueError, match="smooth"):
        FaceTracker(smooth=0.0)
