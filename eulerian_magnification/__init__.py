from importlib.metadata import version

from .base import eulerian_magnification, show_frequencies
from .io import load_video_float

__all__ = ["eulerian_magnification", "load_video_float", "show_frequencies"]

__version__ = version("eulerian-magnification")
