# Eulerian Video Magnification

Amplify tiny movements in video.

Based on the amazing research done at MIT:
http://people.csail.mit.edu/mrub/vidmag/

## Installation

    pip install "eulerian-magnification[opencv]"

Leave off `[opencv]` if you already have OpenCV installed (`opencv-python`, `opencv-contrib-python`, ...).
Requires Python 3.12+.

## Usage

From the command line:

    # find the rhythm you want to amplify (e.g. breathing, pulse)
    eulerian-magnify frequencies baby.mp4

    # make breathing motion 20x bigger
    eulerian-magnify magnify baby.mp4 baby_magnified.avi --freq 0.4 3 -x 20

    # make the pulse visible in a face
    eulerian-magnify magnify face.mp4 face_magnified.avi --freq 0.83 1 -x 50 --color

From Python:

    import eulerian_magnification as em

    em.find_frequencies("face.mp4", region=(200, 100, 130, 80))  # [(0.9, 1.0), ...] (hz, strength)
    em.magnify("baby.mp4", "baby_magnified.avi", freq=(0.4, 3), amplification=20)
    em.magnify("face.mp4", "face_magnified.avi", freq=(0.83, 1), amplification=50, mode="color")

    # or any stream of uint8 BGR frames, e.g. a camera
    for frame in em.magnify_frames(frames, fps, freq=(0.4, 3)):
        ...

Two modes:
 - `motion` (default): phase-based magnification with Riesz pyramids
   ([Wadhwa et al. 2014](http://people.csail.mit.edu/nwadhwa/riesz-pyramid/)). Moves edges rather than
   brightening/darkening them, so it adds little noise and holds up at high amplification.
 - `color`: Eulerian color magnification ([Wu et al. 2012](http://people.csail.mit.edu/mrub/vidmag/)) for subtle
   color changes like a pulse.

Videos are processed one frame at a time, so memory stays small however long the video is, and it runs at roughly
real time on a laptop CPU. No GPU needed. `freq` is in Hz and must be below half the frame rate.

This works best on steady footage with very little other motion: use a tripod or stabilize first.
`replicate_study.py` re-runs the examples from the MIT papers.

## Troubleshooting

**The output wobbles or smears everywhere.**

The video probably has too much real motion (camera shake, people moving). Stabilize it, narrow `freq` to just the
rhythm you care about (`eulerian-magnify frequencies` helps), or lower the amplification.

## Development

    make init   # set up the environment with uv
    make check  # format, lint, typecheck, test

## Releasing

    gh release create vX.Y.Z --generate-notes

CI publishes the release to PyPI.


## Author

Bryce Drennan <eulerian-magnify@brycedrennan.com>
