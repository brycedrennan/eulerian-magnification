import itertools

import numpy as np
import pytest

import eulerian_magnification as em
from tests.base import (
    FPS,
    FRAMES,
    get_test_media_filepath,
    motion_amplitude,
    needs_ffmpeg,
    probe,
    run_ffmpeg,
    wobbling_blob,
)


def test_magnify_file_to_file(tmp_path):
    src, dst = tmp_path / "in.avi", tmp_path / "out.avi"
    em.write_video(src, FPS, wobbling_blob(1.0))
    assert em.magnify(src, dst, (0.5, 2.0), 10) == FRAMES
    _, frames = em.read_video(dst)
    assert motion_amplitude(frames, 1.0) > 0.5


def test_magnify_frames_passes_mode_options():
    frames = [np.full((32, 32, 3), 100, np.uint8)] * 3
    out = list(em.magnify_frames(frames, FPS, (0.5, 2.0), mode="color", level=1))
    assert len(out) == 3


@pytest.mark.parametrize("stabilize", [False, True])
def test_side_by_side(stabilize):
    frames = list(wobbling_blob(1.0))
    options = {"stabilize": stabilize}
    plain = em.magnify_frames(frames, FPS, (0.5, 2.0), **options)
    both = em.magnify_frames(
        iter(frames), FPS, (0.5, 2.0), side_by_side=True, **options
    )
    for original, magnified, pair in zip(frames, plain, both, strict=True):
        np.testing.assert_array_equal(pair, np.hstack([original, magnified]))


def test_progress(tmp_path):
    src, dst = tmp_path / "in.avi", tmp_path / "out.avi"
    em.write_video(src, FPS, wobbling_blob(1.0))
    seen = []

    def progress(frames, total):
        seen.append(total)
        for frame in frames:
            seen.append(1)
            yield frame

    em.magnify(src, dst, (0.5, 2.0), progress=progress)
    assert seen == [FRAMES] + [1] * FRAMES


def test_unknown_mode():
    with pytest.raises(ValueError, match="mode must be one of"):
        em.magnify_frames([], FPS, (0.5, 2.0), mode="sound")  # ty: ignore[invalid-argument-type]


def test_find_frequencies(tmp_path):
    path = tmp_path / "blob.avi"
    em.write_video(path, FPS, wobbling_blob(1.2, shift=1))
    (hz, strength), *_ = em.find_frequencies(path)
    assert hz == pytest.approx(1.2, abs=0.01)
    assert strength == 1


@pytest.mark.parametrize(("seconds", "hz"), [(3, 1), (4, 2), (30, 1 / 6)])
def test_find_frequencies_ignores_drift(tmp_path, seconds, hz):
    path = tmp_path / "drift.avi"
    t = np.arange(seconds * FPS) / FPS
    light = 100 + 8 * t / seconds + 2 * np.sin(2 * np.pi * hz * t)
    em.write_video(
        path, FPS, (np.full((64, 64, 3), v, np.uint8) for v in light.round())
    )
    assert em.find_frequencies(path)[0][0] == pytest.approx(hz, abs=0.01)


def test_find_frequencies_region(tmp_path):
    path = tmp_path / "blob.avi"
    em.write_video(path, FPS, wobbling_blob(1.2, shift=1))
    assert em.find_frequencies(path, region=(0, 0, 20, 20)) == []
    assert em.find_frequencies(path, region=(44, 44, 40, 40))[0][0] == pytest.approx(
        1.2, abs=0.01
    )
    with pytest.raises(ValueError, match="region"):
        em.find_frequencies(path, region=(200, 0, 20, 20))


def test_magnify_preserves_source(tmp_path):
    path = tmp_path / "in.avi"
    em.write_video(path, FPS, wobbling_blob(1.0))
    alias = tmp_path / "alias.avi"
    alias.hardlink_to(path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="different files"):
        em.magnify(path, alias, (0.5, 2.0))
    assert path.read_bytes() == original


@pytest.mark.parametrize("mode", ["motion", "color"])
def test_real_video_smoke(mode):
    fps, frames = em.read_video(get_test_media_filepath("baby.mp4"))
    frames = list(itertools.islice(frames, 30))
    out = list(em.magnify_frames(iter(frames), fps, (0.4, 3.0), 10, mode))
    assert len(out) == 30
    assert out[-1].shape == frames[-1].shape
    assert np.abs(out[-1].astype(int) - frames[-1]).mean() < 10


@needs_ffmpeg
def test_find_frequencies_uneven_timestamps(tmp_path):
    """A 1.2 Hz blob with half its frames missing after 2 s, as when a phone's frame rate drops."""
    even, uneven = tmp_path / "even.mp4", tmp_path / "uneven.mp4"
    em.write_video(even, FPS, wobbling_blob(1.2, shift=1))
    select = "select='lt(t,2)+not(mod(n,2))'"
    run_ffmpeg("-i", even, "-vf", select, "-fps_mode", "vfr", uneven)
    assert em.find_frequencies(uneven)[0][0] == pytest.approx(1.2, abs=0.05)


@needs_ffmpeg
def test_magnify_keeps_audio(tmp_path):
    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    tone = tmp_path / "tone.wav"
    run_ffmpeg("-f", "lavfi", "-i", "sine=duration=5", tone)
    em.write_video(src, FPS, wobbling_blob(1.0), audio_from=tone)
    assert em.magnify(src, dst, (0.5, 2.0), 10) == FRAMES
    assert [s["codec_name"] for s in probe(dst)] == ["h264", "aac"]


def test_magnify_rejects_bad_band_before_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "eulerian_magnification.api.read_video",
        lambda _: pytest.fail("video opened"),
    )
    with pytest.raises(ValueError, match="need 0 < freq_min < freq_max"):
        em.magnify(tmp_path / "in.avi", tmp_path / "out.avi", (3.0, 1.0))


def test_find_frequencies_excludes_nyquist_and_handles_portrait(tmp_path):
    path = tmp_path / "tall.avi"
    # Alternating frames create energy right at Nyquist (FPS / 2); portrait shape checks max(H, W).
    frames = [
        np.full((256, 32, 3), 120 + (4 if i % 2 else -4), np.uint8) for i in range(60)
    ]
    em.write_video(path, FPS, frames)
    found = em.find_frequencies(path)
    assert all(hz < FPS / 2 for hz, _ in found)


@pytest.mark.parametrize(("true_hz", "seconds"), [(1.15, 10), (0.93, 6), (2.37, 8)])
def test_find_frequencies_interpolates_between_bins(tmp_path, true_hz, seconds):
    path = tmp_path / "offbin.avi"
    t = np.arange(seconds * FPS) / FPS
    light = 120 + 15 * np.sin(2 * np.pi * true_hz * t)
    em.write_video(
        path, FPS, (np.full((32, 32, 3), v, np.uint8) for v in light.round())
    )
    assert em.find_frequencies(path)[0][0] == pytest.approx(true_hz, abs=0.005)


def test_magnify_and_find_frequencies_with_fps_and_slice(tmp_path):
    # High-speed clip: 300 frames saved at 30 fps, representing 600 fps capture.
    # A 1.2 Hz playback rhythm corresponds to 24 Hz at 600 fps.
    src, dst = tmp_path / "highspeed.avi", tmp_path / "out.avi"
    em.write_video(src, FPS, wobbling_blob(1.2, shift=1))
    assert em.find_frequencies(src, fps=600)[0][0] == pytest.approx(24.0, abs=0.2)

    written = em.magnify(src, dst, (20, 30), 10, fps=600, start=1.0, duration=2.0)
    assert written == 60
    playback_fps, out_frames = em.read_video(dst)
    assert playback_fps == FPS
    assert len(list(out_frames)) == 60


@pytest.mark.parametrize("mode", ["motion", "color"])
def test_magnify_frames_region_only_changes_roi(mode):
    frames = list(wobbling_blob(1.0))
    # Region covers only the top-left corner; the wobbling blob is centered at (64, 64).
    out = list(
        em.magnify_frames(frames, FPS, (0.5, 2.0), 10, mode=mode, region=(0, 0, 24, 24))
    )
    for orig, mag in zip(frames, out, strict=True):
        # Far outside the region (bottom-right) is byte-for-byte untouched.
        np.testing.assert_array_equal(mag[64:, 64:], orig[64:, 64:])

    # Region centered on the blob amplifies it while leaving the border untouched.
    roi_out = list(
        em.magnify_frames(
            frames, FPS, (0.5, 2.0), 10, mode="motion", region=(44, 44, 40, 40)
        )
    )
    assert motion_amplitude(roi_out, 1.0) > 3 * motion_amplitude(frames, 1.0)
    np.testing.assert_array_equal(roi_out[-1][:10, :10], frames[-1][:10, :10])


def test_magnify_frames_mask_controls_blending():
    frames = list(wobbling_blob(1.0))
    zero_mask = np.zeros((128, 128), np.float32)
    full_mask = np.ones((128, 128), np.float32)

    zero_out = list(em.magnify_frames(frames, FPS, (0.5, 2.0), 10, mask=zero_mask))
    for orig, mag in zip(frames, zero_out, strict=True):
        np.testing.assert_array_equal(mag, orig)

    full_out = list(em.magnify_frames(frames, FPS, (0.5, 2.0), 10, mask=full_mask))
    plain_out = list(em.magnify_frames(frames, FPS, (0.5, 2.0), 10))
    for a, b in zip(full_out, plain_out, strict=True):
        np.testing.assert_array_equal(a, b)


def test_region_and_mask_validation():
    frame = np.zeros((64, 64, 3), np.uint8)
    mask = np.ones((64, 64), np.float32)
    with pytest.raises(ValueError, match="either region or mask"):
        em.magnify_frames([frame], FPS, (0.5, 2.0), region=(0, 0, 10, 10), mask=mask)
    with pytest.raises(ValueError, match="region must"):
        em.magnify_frames([frame], FPS, (0.5, 2.0), region=(0, 0, 0, 10))
    with pytest.raises(ValueError, match="2-D array"):
        em.magnify_frames([frame], FPS, (0.5, 2.0), mask=np.ones((64, 64, 1)))
    with pytest.raises(ValueError, match="between 0 and 1"):
        em.magnify_frames([frame], FPS, (0.5, 2.0), mask=np.full((64, 64), 2.0))
    with pytest.raises(ValueError, match="does not match frame size"):
        list(em.magnify_frames([frame], FPS, (0.5, 2.0), mask=np.ones((32, 32))))


@pytest.mark.parametrize("mode", ["motion", "color"])
def test_magnifier_matches_magnify_frames(mode):
    frames = list(wobbling_blob(1.0))[:30]
    expected = list(
        em.magnify_frames(
            frames, FPS, (0.5, 2.0), 10, mode=mode, region=(40, 40, 48, 48)
        )
    )
    mag = em.Magnifier(FPS, (0.5, 2.0), 10, mode=mode, region=(40, 40, 48, 48))
    actual = [mag(frame) for frame in frames]
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)

    with pytest.raises(ValueError, match="fps/2"):
        em.Magnifier(FPS, (1.0, 20.0))
