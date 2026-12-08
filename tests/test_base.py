import itertools

import numpy as np
import pytest

import eulerian_magnification as em
from eulerian_magnification.base import METHODS
from tests.base import FPS, get_test_media_filepath, motion_amplitude, wobbling_blob


def test_magnify_video_file_to_file(tmp_path):
    src, dst = tmp_path / "in.avi", tmp_path / "out.avi"
    em.write_video(src, FPS, wobbling_blob(1.0))
    assert em.magnify_video(src, dst, 0.5, 2.0, 10) == 150
    _, frames = em.read_video(dst)
    assert motion_amplitude(frames, 1.0) > 0.5


def test_legacy_in_memory_api():
    video = np.stack(list(wobbling_blob(1.0))).astype(np.float32) / 255
    out = em.eulerian_magnification(video, FPS, 0.5, 2.0, 10)
    assert out.shape == video.shape
    assert motion_amplitude((out * 255).astype(np.uint8), 1.0) > 0.5


@pytest.mark.parametrize("method", METHODS)
def test_real_video_smoke(method):
    fps, frames = em.read_video(get_test_media_filepath("baby.mp4"))
    frames = list(itertools.islice(frames, 30))
    out = list(METHODS[method](iter(frames), fps, 0.4, 3.0, 10))
    assert len(out) == 30
    assert out[-1].shape == frames[-1].shape
    assert np.abs(out[-1].astype(int) - frames[-1]).mean() < 10
