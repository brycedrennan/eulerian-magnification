import sys
from importlib.metadata import version
from pathlib import Path

try:
    from .api import PRESETS, Magnifier, find_frequencies, magnify, magnify_frames
    from .camera import magnify_camera
    from .face import FaceTracker, face_mask
    from .io import read_video, write_video
    from .stabilize import stabilize_frames
except ModuleNotFoundError as error:
    if error.name != "cv2":
        raise
    _message = 'OpenCV is missing. Install it with: pip install "eulerian-magnification[opencv]"'
    if Path(sys.argv[0]).stem == "eulerian-magnify":  # command line: no traceback
        sys.exit(_message)
    raise ImportError(_message, name="cv2") from None

__all__ = [
    "PRESETS",
    "FaceTracker",
    "Magnifier",
    "face_mask",
    "find_frequencies",
    "magnify",
    "magnify_camera",
    "magnify_frames",
    "read_video",
    "stabilize_frames",
    "write_video",
]

__version__ = version("eulerian-magnification")
