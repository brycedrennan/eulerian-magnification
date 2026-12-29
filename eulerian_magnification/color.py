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


_FLOW_MAX_SIDE = 240


def _flow_gray(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = _FLOW_MAX_SIDE / max(w, h)
    if scale < 1:
        gray = cv2.resize(
            gray,
            (max(8, round(w * scale)), max(8, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return gray


def _warp_filter_state(
    bandpass,
    dis: cv2.DISOpticalFlow,
    prev_gray: np.ndarray,
    gray: np.ndarray,
    small: np.ndarray,
) -> None:
    """Compute backward dense optical flow (curr -> prev) and advect `bandpass` state."""
    gh, gw = gray.shape
    sh, sw = small.shape[:2]
    if min(gh, gw) < 16 or min(sh, sw) < 2:
        return
    flow = dis.calc(gray, prev_gray, np.zeros((gh, gw, 2), np.float32))
    if not np.isfinite(flow).all():
        return

    # Photometric consistency check at flow resolution to softly reset occluded pixels.
    gx = np.arange(gw, dtype=np.float32)[None, :] + flow[..., 0]
    gy = np.arange(gh, dtype=np.float32)[:, None] + flow[..., 1]
    warped_prev = cv2.remap(
        prev_gray, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    err = np.abs(gray.astype(np.float32) - warped_prev.astype(np.float32))

    flow_s = cv2.resize(flow, (sw, sh), interpolation=cv2.INTER_AREA)
    flow_s[..., 0] *= sw / gw
    flow_s[..., 1] *= sh / gh
    map_x = np.arange(sw, dtype=np.float32)[None, :] + flow_s[..., 0]
    map_y = np.arange(sh, dtype=np.float32)[:, None] + flow_s[..., 1]
    err_s = cv2.resize(err, (sw, sh), interpolation=cv2.INTER_AREA)
    in_bounds = (map_x >= 0) & (map_x <= sw - 1) & (map_y >= 0) & (map_y <= sh - 1)
    confidence = (np.exp(-((err_s / 18.0) ** 2)) * in_bounds)[..., None].astype(
        np.float32
    )
    bandpass.warp(map_x, map_y, confidence, small)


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
    track_motion: bool = False,
) -> Iterator[np.ndarray]:
    """Amplify small color changes. uint8 BGR frames in and out.

    `level` sets how much to blur (each level halves the resolution);
    `chroma_attenuation` scales the color part of the change (0 = brightness only).
    Pass `bands` to amplify multiple disjoint frequency bands simultaneously.
    Set `track_motion=True` to advect the temporal filter along dense optical flow
    (DIS) so moving faces/subjects carry their pulse signal without ghosting.
    """
    active = list(bands) if bands is not None else [(freq_min, freq_max)]
    bandpass = make_bandpass(fps, active, order)
    if level < 0:
        raise ValueError(f"level must be non-negative, got {level}")

    def _magnify() -> Iterator[np.ndarray]:
        dis = (
            cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            if track_motion
            else None
        )
        prev_gray: np.ndarray | None = None
        for frame in frames:
            yiq = to_yiq(frame)
            small = yiq
            for _ in range(level):
                small = cv2.pyrDown(small)
            if dis is not None:
                gray = _flow_gray(frame)
                if prev_gray is not None:
                    _warp_filter_state(bandpass, dis, prev_gray, gray, small)
                prev_gray = gray
            delta = amplification * bandpass(small)
            delta[..., 1:] *= chroma_attenuation
            delta = cv2.resize(delta, yiq.shape[1::-1], interpolation=cv2.INTER_LINEAR)
            yield from_yiq(yiq + delta)

    return _magnify()
