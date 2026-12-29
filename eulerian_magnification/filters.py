import math
from collections.abc import Sequence

import cv2
import numpy as np
import scipy.signal


def merge_bands(bands: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Validate and merge overlapping frequency bands into sorted disjoint (lo, hi) pairs."""
    if not bands:
        raise ValueError("need at least one frequency band")
    ordered = sorted((float(lo), float(hi)) for lo, hi in bands)
    merged: list[tuple[float, float]] = []
    for lo, hi in ordered:
        if not 0 < lo < hi < math.inf:
            raise ValueError(f"need 0 < freq_min < freq_max, got {lo:g}-{hi:g} Hz")
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


class Bandpass:
    """Streaming Butterworth band-pass filter over time.

    Call it with one frame (any array shape) at a time; it returns that frame's
    filtered value. State is two arrays per filter section, so memory does not
    grow with video length.
    """

    def __init__(self, fps: float, freq_min: float, freq_max: float, order: int = 1):
        if not 0 < fps < math.inf:
            raise ValueError(f"fps must be a positive number, got {fps}")
        if not 0 < freq_min < freq_max < fps / 2:
            raise ValueError(
                f"need 0 < freq_min < freq_max < fps/2 ({fps / 2:g} Hz), got {freq_min}-{freq_max} Hz"
            )
        if order < 1:
            raise ValueError(f"order must be at least 1, got {order}")
        sos = scipy.signal.butter(
            order, [freq_min, freq_max], btype="bandpass", fs=fps, output="sos"
        )
        self._sections = sos.tolist()  # python floats keep float32 frames float32
        self._zi = scipy.signal.sosfilt_zi(sos).tolist()
        self._state: list[list[np.ndarray]] = []

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if not self._state:
            # Start as if the first frame had always been there, so the output doesn't flash.
            self._state = [[z0 * x, z1 * x] for z0, z1 in self._zi]
        for (b0, b1, b2, _, a1, a2), z in zip(self._sections, self._state, strict=True):
            y = b0 * x + z[0]
            z[0] = b1 * x - a1 * y + z[1]
            z[1] = b2 * x - a2 * y
            x = y
        return x

    def warp(
        self,
        map_x: np.ndarray,
        map_y: np.ndarray,
        confidence: np.ndarray,
        current: np.ndarray,
    ) -> None:
        """Advect temporal filter state along backward optical flow, resetting occluded pixels."""
        if not self._state:
            return
        inv = 1.0 - confidence
        for (z0_init, z1_init), z in zip(self._zi, self._state, strict=True):
            w0 = cv2.remap(
                z[0], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            w1 = cv2.remap(
                z[1], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            z[0] = (confidence * w0 + inv * (z0_init * current)).astype(
                np.float32, copy=False
            )
            z[1] = (confidence * w1 + inv * (z1_init * current)).astype(
                np.float32, copy=False
            )


class MultiBandpass:
    """Streaming multi-band filter: passes each disjoint (lo, hi) band and suppresses the rest."""

    def __init__(
        self, fps: float, bands: Sequence[tuple[float, float]], order: int = 1
    ):
        merged = merge_bands(bands)
        self._filters = [Bandpass(fps, lo, hi, order) for lo, hi in merged]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = self._filters[0](x)
        for filt in self._filters[1:]:
            out = out + filt(x)
        return out

    def warp(
        self,
        map_x: np.ndarray,
        map_y: np.ndarray,
        confidence: np.ndarray,
        current: np.ndarray,
    ) -> None:
        for filt in self._filters:
            filt.warp(map_x, map_y, confidence, current)


def make_bandpass(
    fps: float, bands: Sequence[tuple[float, float]], order: int = 1
) -> Bandpass | MultiBandpass:
    """Return a single `Bandpass` when one band suffices, else a `MultiBandpass`."""
    merged = merge_bands(bands)
    if len(merged) == 1:
        lo, hi = merged[0]
        return Bandpass(fps, lo, hi, order)
    return MultiBandpass(fps, merged, order)
