import numpy as np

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
    return bgr.astype(np.float32) @ (_BGR_TO_YIQ.T / 255)


def from_yiq(yiq: np.ndarray) -> np.ndarray:
    """float32 YIQ -> uint8 BGR, clipped."""
    bgr = yiq @ (_YIQ_TO_BGR.T * 255)
    return np.clip(bgr, 0, 255).round().astype(np.uint8)
