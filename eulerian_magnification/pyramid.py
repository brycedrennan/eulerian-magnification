import math

import cv2
import numpy as np


def default_levels(shape: tuple[int, ...], min_size: int = 16) -> int:
    """Deepest pyramid whose coarsest level is still at least `min_size` pixels."""
    return max(1, int(math.log2(min(shape[:2]) / min_size)) + 1)


def build_laplacian(image: np.ndarray, levels: int) -> list[np.ndarray]:
    """Band-pass levels, finest first, followed by the low-pass residual."""
    pyramid = []
    for _ in range(levels - 1):
        down = cv2.pyrDown(image)
        pyramid.append(image - cv2.pyrUp(down, dstsize=image.shape[1::-1]))
        image = down
    pyramid.append(image)
    return pyramid


def collapse_laplacian(pyramid: list[np.ndarray]) -> np.ndarray:
    image = pyramid[-1]
    for band in reversed(pyramid[:-1]):
        image = band + cv2.pyrUp(image, dstsize=band.shape[1::-1])
    return image
