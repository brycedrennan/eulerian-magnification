from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np


def read_video(path: str | Path) -> tuple[float, Iterator[np.ndarray]]:
    """Open a video. Returns its frame rate and a lazy iterator of uint8 BGR frames."""
    path = str(path)
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"OpenCV can't read video: {path}")

    def frames() -> Iterator[np.ndarray]:
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    return
                yield frame
        finally:
            capture.release()

    return capture.get(cv2.CAP_PROP_FPS), frames()


def write_video(path: str | Path, fps: float, frames: Iterable[np.ndarray]) -> int:
    """Write uint8 BGR frames as they arrive. `.avi` uses MJPG, anything else mp4v.

    Returns the number of frames written.
    """
    path = str(path)
    codec = "MJPG" if path.lower().endswith(".avi") else "mp4v"
    writer = None
    count = 0
    try:
        for frame in frames:
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("expected a uint8 BGR frame")
            if writer is None:
                height, width = frame.shape[:2]
                fourcc = cv2.VideoWriter.fourcc(*codec)
                writer = cv2.VideoWriter(path, fourcc, fps, (width, height), True)
                if not writer.isOpened():
                    raise OSError(f"OpenCV can't write video: {path}")
            elif frame.shape[:2] != (height, width):
                raise ValueError("all frames must have the same dimensions")
            writer.write(frame)
            count += 1
    finally:
        if writer is not None:
            writer.release()
    return count
