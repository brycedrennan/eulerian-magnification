"""Remove camera shake, so that magnification doesn't blow it up too."""

import warnings
from collections.abc import Iterable, Iterator

import cv2
import numpy as np

_MIN_POINTS = 12


def stabilize_frames(frames: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    """Hold a handheld shot still, as if on a tripod. uint8 BGR frames in and out, lazily.

    Every frame is lined up with the first one, using whatever most of the picture does as the
    camera's motion. Parts the camera moved away from keep their last known content. If a frame
    no longer matches (a cut, or the camera turned away), it becomes the new one to line up with.
    """
    anchor = None  # gray image and points in it that frames are lined up with
    affine, view, ones = np.eye(2, 3), np.empty(0), np.empty(0, np.uint8)
    resets = 0
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = None
        if anchor:
            found = _align(*anchor, gray, affine)
            resets += found is None
        if found is None:
            affine, view = np.eye(2, 3), frame
            points = cv2.goodFeaturesToTrack(gray, 1000, 0.01, 8)
            usable = points is not None and len(points) >= _MIN_POINTS
            anchor = (gray, points) if usable else None
        else:
            affine = found
            if ones.shape != gray.shape:
                ones = np.ones_like(gray)
            # Linear, because OpenCV's cubic is off by up to 0.045 pixels, which gets magnified.
            size, inverse = gray.shape[::-1], cv2.WARP_INVERSE_MAP
            visible = cv2.warpAffine(
                ones, affine, size, flags=cv2.INTER_NEAREST | inverse
            )
            warped = cv2.warpAffine(
                frame,
                affine,
                size,
                flags=cv2.INTER_LINEAR | inverse,
                borderMode=cv2.BORDER_REPLICATE,
            )
            view = view.copy()
            cv2.copyTo(warped, visible, view)
        yield view
    if resets:
        warnings.warn(
            f"stabilizing started over {resets} time(s): the camera moved too far or the scene changed",
            stacklevel=2,
        )


def _align(
    reference: np.ndarray, points: np.ndarray, gray: np.ndarray, guess: np.ndarray
) -> np.ndarray | None:
    """Affine map from reference to `gray` coordinates, or None if they don't match."""
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        reference,
        gray,
        points,
        cv2.transform(points, guess).astype(np.float32),
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.001),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    tracked = status.ravel() == 1
    if tracked.sum() < max(_MIN_POINTS, len(points) / 2):
        return None
    src, dst = points[tracked, 0], moved[tracked, 0]
    # Least median of squares, not RANSAC: points on the subject move by a fraction of a pixel, and
    # a fixed inlier limit lets them drag the background along, which then gets magnified.
    affine, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if affine is None:
        return None
    error = np.linalg.norm(cv2.transform(src[None], affine)[0] - dst, axis=1)
    return affine if np.median(error) < 2 else None
