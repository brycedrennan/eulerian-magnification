import numpy as np
import pytest

from eulerian_magnification.io import read_video, write_video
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


def test_read_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.mp4"):
        read_video(tmp_path / "nope.mp4")


def test_write_unopenable_destination(tmp_path):
    with pytest.raises(OSError, match="can't write video"):
        write_video(tmp_path / "missing" / "out.mp4", 25, wobbling_blob(1.0))


def test_rejects_frame_size_change(tmp_path):
    frame = next(wobbling_blob(1.0))
    with pytest.raises(ValueError, match="same dimensions"):
        write_video(tmp_path / "out.avi", 25, [frame, frame[:32]])


def test_rejects_grayscale_frame(tmp_path):
    frame = next(wobbling_blob(1.0))
    with pytest.raises(ValueError, match="uint8 BGR"):
        write_video(tmp_path / "out.avi", 25, [frame[..., 0]])
