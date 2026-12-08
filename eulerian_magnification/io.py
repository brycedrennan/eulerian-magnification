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
            if writer is None:
                height, width = frame.shape[:2]
                fourcc = cv2.VideoWriter.fourcc(*codec)
                writer = cv2.VideoWriter(path, fourcc, fps, (width, height), True)
            writer.write(frame)
            count += 1
    finally:
        if writer is not None:
            writer.release()
    return count


def load_video_float(path: str | Path) -> tuple[np.ndarray, float]:
    """Load a whole video into memory as float [0, 1] BGR. Prefer `read_video` for long videos."""
    fps, frames = read_video(path)
    return np.stack(list(frames)).astype(np.float32) / 255, fps
