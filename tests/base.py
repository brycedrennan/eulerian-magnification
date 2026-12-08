import hashlib
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import requests

TEST_DATA_PATH = Path(tempfile.gettempdir()) / "eulerian-magnification"
TEST_DATA_URL = "https://s3-us-west-1.amazonaws.com/eulerian-magnify/"

FPS, FRAMES, SIZE = 30, 150, 128
_YY, _XX = np.mgrid[:SIZE, :SIZE]


def wobbling_blob(
    freq: float, shift: float = 0.25, sigma: float = 5
) -> Iterator[np.ndarray]:
    """Gray video of a bright blob moving left-right by `shift` pixels at `freq` Hz."""
    for t in range(FRAMES):
        cx = SIZE / 2 + shift * np.sin(2 * np.pi * freq * t / FPS)
        img = 40 + 180 * np.exp(
            -((_XX - cx) ** 2 + (_YY - SIZE / 2) ** 2) / (2 * sigma**2)
        )
        yield np.repeat(img[..., None], 3, axis=2).round().astype(np.uint8)


def motion_amplitude(frames, freq: float) -> float:
    """Amplitude (pixels) of the blob's left-right motion at `freq`, ignoring the first half."""
    xs = []
    for frame in frames:
        weight = np.clip(frame[..., 1].astype(float) - 40, 0, None)
        xs.append((weight * _XX).sum() / weight.sum())
    x = np.array(xs[FRAMES // 2 :])
    t = np.arange(FRAMES)[FRAMES // 2 :] / FPS
    return 2 * abs(np.mean((x - x.mean()) * np.exp(-2j * np.pi * freq * t)))


def get_test_media_filepath(filename: str) -> Path:
    url = f"{TEST_DATA_URL}{filename}"
    path = TEST_DATA_PATH / (
        hashlib.md5(url.encode()).hexdigest() + Path(filename).suffix
    )
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path
