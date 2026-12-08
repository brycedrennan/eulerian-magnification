# Eulerian Video Magnification

Amplify tiny movements in video.

Based on the amazing research done at MIT:
http://people.csail.mit.edu/mrub/vidmag/

**Warning from the author: This code is not in a working state.**  I'm slowly adding testing to identify whats wrong, but this project is very low priority.  Pull-requests welcome!

## Installation
  - `pip install eulerian-magnification opencv-python`

## Requirements
  - Python 3.12+
  - OpenCV 4+ (`opencv-python`, `opencv-python-headless`, or `opencv-contrib-python`).
  - numpy, scipy, matplotlib

## Usage

This technique works best with videos that have very little motion. Pre-processing a video through a stabilization
algorithm may help.  Some excellent videos sources can be found here: http://people.csail.mit.edu/mrub/vidmag/

    import eulerian_magnification as em

    # breathing: amplify motion between 0.4 and 3 Hz by 20x
    em.magnify_video("baby.mp4", "baby_magnified.avi", freq_min=0.4, freq_max=3, amplification=20)

    # pulse: amplify color changes near the heart rate
    em.magnify_video("face.mp4", "face_magnified.avi", 50 / 60, 60 / 60, 50, method="color")

Videos are processed one frame at a time, so memory use stays small no matter how long the video is.
`freq_min` and `freq_max` are in hertz and must be below half the frame rate.

Methods:
 - `riesz` (default): phase-based magnification with Riesz pyramids (Wadhwa et al. 2014). Moves edges instead of
   brightening/darkening them, so it adds far less noise and holds up at higher amplification. Luminance only.
   Options: `levels`, `sigma` (spatial smoothing of the phase), `order`.
 - `motion`: linear Eulerian magnification on a Laplacian pyramid (Wu et al. 2012). Options: `wavelength_cutoff`
   (amplify fine detail less, to avoid artifacts), `chroma_attenuation`, `levels`, `order` (filter sharpness).
 - `color`: amplifies brightness/color changes in a blurred copy of the video, for things like pulse. Options: `level`
   (how much to blur), `chroma_attenuation`, `order`.

The generators `magnify_riesz`, `magnify_motion` and `magnify_color` take any iterable of uint8 BGR frames, so you can feed them from
a camera too.

To find the frequency you want, plot the brightness spectrum of a region:

    video, fps = em.load_video_float("baby.mp4")
    em.show_frequencies(video, fps)

`replicate_study.py` re-runs the paper's examples with its published settings.

## Troubleshooting


**When I process the video it looks all weird - alternating from bright to dark - what am I doing wrong?**

Most likely the video you're trying to process just has too much movement. Try running it through a video stabilizer.
Even with stabilization, it can be hard to find the correct frequency and amplification parameters that isolate the
hidden motion you're trying to display.

Additionally, some videos are better suited to motion amplification using a laplacian pyramid.

**Windows: IndexError: tuple index out of range**

On windows with OpenCv2 it may be necessary to add *C:\\OpenCV2.3\\build\\x86\\vc10\\bin* to the system path for videos to load
properly.  Make sure you adjust the path to the actual location of your opencv library.

## Development

    make init   # set up the environment with uv
    make check  # format, lint, typecheck, test

## Releasing

    gh release create vX.Y.Z --generate-notes

CI publishes the release to PyPI.


## Author

Bryce Drennan <eulerian-magnify@brycedrennan.com>
