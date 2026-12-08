"""Re-run the examples from the MIT paper with its published settings.

http://people.csail.mit.edu/mrub/papers/vidmag.pdf (settings from its reproduceResults.m)
"""

from pathlib import Path

import requests

import eulerian_magnification as em

SOURCE_URL = "https://people.csail.mit.edu/mrub/evm/video/"
VIDEOS_DIR = Path("eulerian_source_videos")

# name, method, freq_min, freq_max, amplification, options
PAPER_SETTINGS = [
    (
        "baby",
        "motion",
        0.4,
        3,
        10,
        {"wavelength_cutoff": 16, "chroma_attenuation": 0.1},
    ),
    ("baby2", "color", 2.33, 2.67, 150, {"level": 6}),
    (
        "camera",
        "motion",
        45,
        100,
        150,
        {"wavelength_cutoff": 20, "chroma_attenuation": 0},
    ),
    ("face", "color", 50 / 60, 60 / 60, 50, {"level": 4}),
    (
        "face2",
        "motion",
        0.5,
        10,
        20,
        {"wavelength_cutoff": 80, "chroma_attenuation": 0},
    ),
    (
        "guitar",
        "motion",
        72,
        92,
        50,
        {"wavelength_cutoff": 40, "chroma_attenuation": 0},
    ),
    (
        "shadow",
        "motion",
        0.5,
        10,
        5,
        {"wavelength_cutoff": 48, "chroma_attenuation": 0},
    ),
    (
        "subway",
        "motion",
        3.6,
        6.2,
        60,
        {"wavelength_cutoff": 90, "chroma_attenuation": 0.3},
    ),
    (
        "wrist",
        "motion",
        0.4,
        3,
        10,
        {"wavelength_cutoff": 16, "chroma_attenuation": 0.1},
    ),
]


def download(name: str) -> Path:
    path = VIDEOS_DIR / f"{name}.mp4"
    if not path.exists():
        print(f"Downloading {name}")
        VIDEOS_DIR.mkdir(exist_ok=True)
        response = requests.get(f"{SOURCE_URL}{name}.mp4", timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def replicate_study() -> None:
    for name, method, freq_min, freq_max, amplification, options in PAPER_SETTINGS:
        src = download(name)
        dst = src.with_name(
            f"{name}__{method}_{freq_min:g}-{freq_max:g}Hz_x{amplification}.avi"
        )
        print(f"Magnifying {src} -> {dst}")
        em.magnify_video(src, dst, freq_min, freq_max, amplification, method, **options)


if __name__ == "__main__":
    replicate_study()
