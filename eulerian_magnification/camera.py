import os
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import suppress
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from eulerian_magnification.api import magnify_frames
from eulerian_magnification.io import write_video

_WINDOW = "Eulerian magnification (press any key to quit)"
_MAX_WIDTH = 640  # keeps up with a 30 fps camera on a laptop


def magnify_camera(
    freq: tuple[float, float],
    *args,
    camera: int = 0,
    output: str | Path | None = None,
    max_width: int = _MAX_WIDTH,
    **options,
) -> int:
    """Show live magnified video from a camera until a key is pressed or the window is closed.

    Takes the same options as `magnify_frames`. Pass `output` to save the live magnified video
    to a file, and `max_width` to control the downscale cap. Returns the number of frames shown.
    """
    if not 0 < freq[0] < freq[1]:
        raise ValueError(
            f"need 0 < freq_min < freq_max, got {freq[0]:g}-{freq[1]:g} Hz"
        )
    if max_width < 1:
        raise ValueError(f"max_width must be positive, got {max_width}")
    if output is not None:
        out_path = Path(output).resolve()
        if out_path.is_dir() or not out_path.parent.is_dir():
            raise OSError(f"can't write video: {out_path}")
    _require_window()
    capture = cv2.VideoCapture(camera)
    try:
        if not capture.isOpened():
            raise OSError(
                f"can't open camera {camera}: check that it is connected, not in use, "
                "and that this program is allowed to use it"
            )
        frames = _camera_frames(capture, max_width=max_width)
        shown = sum(1 for _ in _show(islice(frames, 10)))  # cameras start unevenly
        if shown < 10:
            return shown
        _lock_exposure(capture)

        # Hz are only right if we know the true frame rate, and cameras misreport theirs (or slow
        # down in dim light, or outrun this computer). So time a trial run of the real work.
        trial = magnify_frames(frames, 4 * freq[1], freq, *args, **options)
        start = time.perf_counter()
        count = sum(1 for _ in _show(islice(trial, 30)))
        shown += count
        if count < 30:
            return shown
        fps = count / (time.perf_counter() - start)
        if freq[1] >= fps / 2:
            raise ValueError(
                f"camera ran at {fps:.1f} fps: need freq_max < fps/2 ({fps / 2:g} Hz), "
                f"got {freq[0]:g}-{freq[1]:g} Hz"
            )
        live = magnify_frames(frames, fps, freq, *args, **options)
        if output is None:
            return shown + sum(1 for _ in _show(live))
        recorded = _show(live)
        first = next(recorded, None)
        if first is None:
            return shown
        return shown + write_video(output, fps, _prepend(first, recorded))
    finally:
        capture.release()
        with suppress(cv2.error):
            cv2.destroyWindow(_WINDOW)


def _lock_exposure(capture: cv2.VideoCapture) -> None:
    """Best-effort lock of auto-exposure and white balance so brightness pumping isn't magnified."""
    with suppress(cv2.error, AttributeError):
        backend = capture.getBackendName().upper()
        manual = 1.0 if backend == "V4L2" else 0.25 if backend == "DSHOW" else 0.0
        capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
        capture.set(cv2.CAP_PROP_AUTO_WB, 0.0)


def _prepend(first: np.ndarray, rest: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
    yield first
    yield from rest


def _require_window() -> None:
    if not cv2.currentUIFramework():
        raise OSError(
            "this OpenCV build can't open windows. Replace it with one that can: "
            "pip uninstall -y opencv-python-headless && pip install opencv-python"
        )
    if sys.platform == "linux" and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise OSError("live video needs a graphical desktop, and there is none here")


def _camera_frames(
    capture: cv2.VideoCapture, max_width: int = _MAX_WIDTH
) -> Iterator[np.ndarray]:
    while True:
        ok, frame = capture.read()
        if not ok:
            raise OSError("the camera stopped sending video")
        height, width = frame.shape[:2]
        scale = max_width / max(width, height)
        if scale < 1:
            size = round(width * scale), round(height * scale)
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        yield frame


def _show(frames: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    """Show each frame, yielding it back, until a key is pressed or the window is closed."""
    was_visible = False  # stays so on GTK, which can't tell
    for frame in frames:
        cv2.imshow(_WINDOW, frame)
        key = cv2.waitKey(1)
        visible = cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) >= 1
        if key != -1 or (was_visible and not visible):
            return
        was_visible = visible
        yield frame
