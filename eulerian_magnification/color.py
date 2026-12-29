"""Color magnification (Wu et al. 2012), streamed, plus YIQ color conversion.

Amplifies small brightness/color changes, such as the pulse in skin, by band-passing a
blurred, downsampled copy of the video over time and adding it back.

http://people.csail.mit.edu/mrub/papers/vidmag.pdf
"""

from collections.abc import Iterable, Iterator, Sequence

import cv2
import numpy as np

from eulerian_magnification.filters import make_bandpass

# NTSC YIQ: Y is brightness, I and Q are color. Columns ordered B, G, R to match OpenCV.
_BGR_TO_YIQ = np.array(
    [
        [0.114, 0.587, 0.299],
        [-0.322, -0.274, 0.596],
        [0.312, -0.523, 0.211],
    ],
    np.float32,
)
_YIQ_TO_BGR = np.linalg.inv(_BGR_TO_YIQ).astype(np.float32)


def to_yiq(bgr: np.ndarray) -> np.ndarray:
    """uint8 BGR image -> float32 YIQ with Y in [0, 1]."""
    return cv2.transform(bgr.astype(np.float32), _BGR_TO_YIQ / 255)


def from_yiq(yiq: np.ndarray) -> np.ndarray:
    """float32 YIQ -> uint8 BGR, clipped."""
    bgr = cv2.transform(yiq, _YIQ_TO_BGR * 255)
    np.clip(bgr, 0, 255, out=bgr)
    return np.rint(bgr, out=bgr).astype(np.uint8)


def magnify_color(
    frames: Iterable[np.ndarray],
    fps: float,
    freq_min: float,
    freq_max: float,
    amplification: float = 50,
    *,
    level: int = 4,
    chroma_attenuation: float = 1,
    order: int = 1,
    bands: Sequence[tuple[float, float]] | None = None,
) -> Iterator[np.ndarray]:
    """Amplify small color changes. uint8 BGR frames in and out.

    `level` sets how much to blur (each level halves the resolution);
    `chroma_attenuation` scales the color part of the change (0 = brightness only).
    Pass `bands` to amplify multiple disjoint frequency bands simultaneously.
    """
    active = list(bands) if bands is not None else [(freq_min, freq_max)]
    bandpass = make_bandpass(fps, active, order)
    if level < 0:
        raise ValueError(f"level must be non-negative, got {level}")

    def _magnify() -> Iterator[np.ndarray]:
        for frame in frames:
            yiq = to_yiq(frame)
            small = yiq
            for _ in range(level):
                small = cv2.pyrDown(small)
            delta = amplification * bandpass(small)
            delta[..., 1:] *= chroma_attenuation
            delta = cv2.resize(delta, yiq.shape[1::-1], interpolation=cv2.INTER_LINEAR)
            yield from_yiq(yiq + delta)

    return _magnify()
