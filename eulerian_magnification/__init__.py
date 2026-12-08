from importlib.metadata import version

from .api import find_frequencies, magnify, magnify_frames
from .io import read_video, write_video

__all__ = ["find_frequencies", "magnify", "magnify_frames", "read_video", "write_video"]

__version__ = version("eulerian-magnification")
