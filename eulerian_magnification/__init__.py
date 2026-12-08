from importlib.metadata import version

from .base import eulerian_magnification, magnify_video, show_frequencies
from .io import load_video_float, read_video, write_video
from .linear import magnify_color, magnify_motion
from .riesz import magnify_riesz

__all__ = [
    "eulerian_magnification",
    "load_video_float",
    "magnify_color",
    "magnify_motion",
    "magnify_riesz",
    "magnify_video",
    "read_video",
    "show_frequencies",
    "write_video",
]

__version__ = version("eulerian-magnification")
