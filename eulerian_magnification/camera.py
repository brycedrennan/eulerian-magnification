import os
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import suppress
from itertools import islice

import cv2
import numpy as np

from eulerian_magnification.api import magnify_frames

_WINDOW = "Eulerian magnification (press any key to quit)"
_MAX_WIDTH = 640  # keeps up with a 30 fps camera on a laptop


def magnify_camera(freq: tuple[float, float], *args, camera: int = 0, **options) -> int:
    """Show live magnified video from a camera until a key is pressed or the window is closed.

    Takes the same options as `magnify_frames`. Returns the number of frames shown.
    """
    if not 0 < freq[0] < freq[1]:
        raise ValueError(
            f"need 0 < freq_min < freq_max, got {freq[0]:g}-{freq[1]:g} Hz"
        )
    _require_window()
    capture = cv2.VideoCapture(camera)
    try:
        if not capture.isOpened():
            raise OSError(
                f"can't open camera {camera}: check that it is connected, not in use, "
                "and that this program is allowed to use it"
            )
        frames = _camera_frames(capture)
        shown = sum(1 for _ in _show(islice(frames, 10)))  # cameras start unevenly
        if shown < 10:
            return shown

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
        return shown + sum(1 for _ in _show(live))
    finally:
        capture.release()
        with suppress(cv2.error):
            cv2.destroyWindow(_WINDOW)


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


def _camera_frames(capture: cv2.VideoCapture) -> Iterator[np.ndarray]:
    while True:
        ok, frame = capture.read()
        if not ok:
            raise OSError("the camera stopped sending video")
        height, width = frame.shape[:2]
        scale = _MAX_WIDTH / max(width, height)
        if scale < 1:
            size = round(width * scale), round(height * scale)
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        yield frame


def _show(frames: Iterable[np.ndarray]) -> Iterator[None]:
    """Show each frame, until a key is pressed or the window is closed."""
    was_visible = False  # stays so on GTK, which can't tell
    for frame in frames:
        cv2.imshow(_WINDOW, frame)
        key = cv2.waitKey(1)
        visible = cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) >= 1
        if key != -1 or (was_visible and not visible):
            return
        was_visible = visible
        yield
