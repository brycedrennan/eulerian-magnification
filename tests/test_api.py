import itertools

import numpy as np
import pytest

import eulerian_magnification as em
from tests.base import (
    FPS,
    FRAMES,
    get_test_media_filepath,
    motion_amplitude,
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


def test_unknown_mode():
    with pytest.raises(ValueError, match="mode must be one of"):
        em.magnify_frames([], FPS, (0.5, 2.0), mode="sound")  # ty: ignore[invalid-argument-type]


def test_find_frequencies(tmp_path):
    path = tmp_path / "blob.avi"
    em.write_video(path, FPS, wobbling_blob(1.2, shift=1))
    (hz, strength), *_ = em.find_frequencies(path)
    assert hz == pytest.approx(1.2, abs=0.01)
    assert strength == 1


def test_find_frequencies_region(tmp_path):
    path = tmp_path / "blob.avi"
    em.write_video(path, FPS, wobbling_blob(1.2, shift=1))
    assert em.find_frequencies(path, region=(0, 0, 20, 20)) == []
    assert em.find_frequencies(path, region=(44, 44, 40, 40))[0][0] == pytest.approx(
        1.2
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
