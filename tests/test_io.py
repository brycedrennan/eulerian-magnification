import numpy as np
import pytest

from eulerian_magnification.io import load_video_float, read_video, write_video
from tests.base import wobbling_blob


@pytest.mark.parametrize("suffix", [".avi", ".mp4"])
def test_write_then_read(tmp_path, suffix):
    path = tmp_path / f"blob{suffix}"
    frames = list(wobbling_blob(1.0))[:20]
    assert write_video(path, 25, frames) == 20

    fps, read = read_video(path)
    read = list(read)
    assert fps == 25
    assert len(read) == 20
    assert np.abs(read[5].astype(int) - frames[5]).mean() < 3

    video, fps = load_video_float(path)
    assert video.shape == (20, *frames[0].shape)
    assert video.dtype == np.float32


def test_read_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.mp4"):
        read_video(tmp_path / "nope.mp4")
