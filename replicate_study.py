"""Re-run the examples from the MIT papers.

Videos and frequency bands: http://people.csail.mit.edu/mrub/vidmag/
"""

from pathlib import Path

import requests

import eulerian_magnification as em

SOURCE_URL = "https://people.csail.mit.edu/mrub/evm/video/"
VIDEOS_DIR = Path("eulerian_source_videos")

# name, mode, (freq_min, freq_max), amplification, options
EXAMPLES = [
    ("baby", "motion", (0.4, 3), 20, {}),
    ("baby2", "color", (2.33, 2.67), 150, {"level": 6}),
    ("camera", "motion", (45, 100), 60, {}),
    ("face", "color", (50 / 60, 60 / 60), 50, {"level": 4}),
    ("face2", "motion", (0.5, 10), 20, {}),
    ("guitar", "motion", (72, 92), 50, {}),
    ("shadow", "motion", (0.5, 10), 10, {}),
    ("subway", "motion", (3.6, 6.2), 30, {}),
    ("wrist", "motion", (0.4, 3), 20, {}),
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
    for name, mode, freq, amplification, options in EXAMPLES:
        src = download(name)
        dst = src.with_name(
            f"{name}__{mode}_{freq[0]:g}-{freq[1]:g}Hz_x{amplification}.avi"
        )
        print(f"Magnifying {src} -> {dst}")
        em.magnify(src, dst, freq, amplification, mode, **options)  # ty: ignore[invalid-argument-type]


if __name__ == "__main__":
    replicate_study()
