# Eulerian Video Magnification

See what is too small to see: breathing, a pulse, a vibrating string. This tool finds tiny repeating movements and
color changes in ordinary video and makes them bigger.

![A sleeping baby: in the original the chest looks still, in the magnified copy it rises and falls](https://raw.githubusercontent.com/brycedrennan/eulerian-magnification/master/docs/baby.gif)

*Source video from MIT's [Eulerian Video Magnification](https://people.csail.mit.edu/mrub/evm/) page: Wu, Rubinstein,
Shih, Guttag, Durand and Freeman, "Eulerian Video Magnification for Revealing Subtle Changes in the World",
SIGGRAPH 2012. Magnified with this package.*

## Install

    pip install "eulerian-magnification[opencv]"

Needs Python 3.12+. Leave off `[opencv]` if you already have OpenCV 4.10 or newer (`opencv-python`,
`opencv-contrib-python`, ...).

Installing [ffmpeg](https://ffmpeg.org) as well is optional but recommended: with it, results keep their sound and mp4
files play in browsers.

## Command line

Try it on MIT's sample clips: [baby.mp4](https://people.csail.mit.edu/mrub/evm/video/baby.mp4),
[face.mp4](https://people.csail.mit.edu/mrub/evm/video/face.mp4),
[subway.mp4](https://people.csail.mit.edu/mrub/evm/video/subway.mp4).

    # breathing: make movement 20x bigger (or use --preset baby-breathing)
    eulerian-magnify magnify baby.mp4 baby_magnified.mp4 --freq 0.4 3 -x 20

    # pulse: make color changes in a face 50x stronger (or use --preset pulse)
    eulerian-magnify magnify face.mp4 face_magnified.mp4 --freq 0.83 1 -x 50 --color

    # original on the left, magnified on the right, exported as a short GIF
    eulerian-magnify magnify baby.mp4 baby_both.gif --preset baby-breathing --duration 4 --side-by-side

    # handheld footage: remove the camera shake first
    eulerian-magnify magnify subway.mp4 subway_magnified.mp4 --freq 3.6 6.2 -x 8 --stabilize

    # magnify only one area (x y width height), leaving the background untouched
    eulerian-magnify magnify face.mp4 face_roi.mp4 --preset pulse --region 200 100 130 80

    # list the strongest rhythms, here in one area (x y width height)
    eulerian-magnify frequencies face.mp4 --region 200 100 130 80

    # live from a webcam (optionally saved with --output)
    eulerian-magnify camera --preset baby-breathing

Leave off the output filename to write `<name>_magnified.mp4` beside the input. Output format follows the
extension: `.mp4` (H.264), `.avi` (Motion JPEG), `.mkv` (lossless FFV1), `.gif` (animated GIF), or `.webm` (VP9).

## Python

    import eulerian_magnification as em

    em.magnify("baby.mp4", "baby_magnified.mp4", freq=(0.4, 3), amplification=20)
    em.magnify("face.mp4", "face_magnified.mp4", freq=(0.83, 1), amplification=50, mode="color")
    em.magnify("subway.mp4", "subway_both.mp4", freq=(3.6, 6.2), amplification=8, stabilize=True, side_by_side=True)

    em.find_frequencies("face.mp4", region=(200, 100, 130, 80))  # [(0.9, 1.0), ...]: Hz, relative strength

    # any stream of frames (uint8, BGR), one at a time
    fps, frames = em.read_video("baby.mp4")
    em.write_video("out.mp4", fps, em.magnify_frames(frames, fps, freq=(0.4, 3), region=(100, 80, 200, 160)))

    # push one frame at a time (e.g. WebRTC, GUI or server callbacks)
    mag = em.Magnifier(fps=30, freq=(0.8, 2.0), amplification=50, mode="color")
    out_frame = mag(frame)

`em.magnify_camera(freq=(0.4, 3))` shows a live webcam, and `em.stabilize_frames(frames)` only removes camera shake.
Pass `mask` (a 2-D float array in `[0, 1]`) to `magnify_frames` / `Magnifier` for arbitrary shapes, and `start` /
`duration` to slice clips.

## Choosing the settings

**`--freq LOW HIGH`** is the range of rhythms to magnify, in Hz: times per second. Divide a per-minute rate by 60, so
a pulse of 72 beats per minute is 72 / 60 = 1.2 Hz. Rhythms outside it are mostly left alone.

**`-x`** is how much bigger to make it. Start with the values below, then halve it if the picture smears and double it if
you see nothing.

| Looking for | Start with | Then |
|---|---|---|
| Pulse, as color in a face | `--color --freq 0.8 2 -x 50` (48-120 per minute) | Narrow to the real rate: `--freq 0.83 1` for 50-60 per minute |
| Pulse, newborn | `--color --freq 2.3 2.7 -x 150` (138-162 per minute) | Cleaner with `--level 6` |
| Breathing, baby | `--freq 0.4 3 -x 20` | |
| Breathing, adult | `--freq 0.15 0.5 -x 20` (9-30 per minute) | Record at least 30 seconds |
| Vibration | A narrow range around the known frequency, `-x 50` | Lower `-x` if edges tear |

Not sure of the rhythm? `frequencies` lists the strongest ones. That can be slow drift or video compression rather than
what you are after, so point `--region` at the right spot.

**Frame rate sets the limit.** `HIGH` must be below half the frame rate: a 30 fps video can only show rhythms below
15 Hz. Anything faster is not just missing, it can show up as a false slower one.

**High-speed footage** is usually saved in slow motion. Pass `--fps` with the true recording rate so `--freq` uses
real Hz while output playback stays in slow motion: for a guitar string at 82 Hz filmed at 600 fps and saved at
30 fps, use `--fps 600 --freq 72 92`.

**Two modes.** The default magnifies movement by shifting edges
([Wadhwa et al. 2014](https://people.csail.mit.edu/nwadhwa/riesz-pyramid/)), which adds little noise. `--color`
strengthens color and brightness changes instead ([Wu et al. 2012](https://people.csail.mit.edu/mrub/evm/)).

## Troubleshooting

**The picture wobbles or smears.** There is too much real movement. Use a tripod, narrow `--freq`, lower `-x`, or try
`--stabilize`. Stabilizing holds still whatever fills most of the picture, so don't use it on a close-up of the thing
you want to magnify.

**Color mode looks blotchy.** Narrow `--freq`, or blur more with `--level 6` (the default is 4).

**Nothing seems to happen.** Check that the rhythm is inside `--freq`, then raise `-x`. Use good light and let the
subject fill the frame.

**No sound, or the mp4 won't play in a browser.** Install ffmpeg and run it again.

**`camera` can't open a window.** On Linux and Windows, `[opencv]` installs a build without windows:
`pip uninstall opencv-python-headless`, then `pip install opencv-python`.

**Coming from 0.22?** The old functions are gone; see the
[release notes](https://github.com/brycedrennan/eulerian-magnification/releases).

Magnifying long videos is fine: frames are processed one at a time, so memory use does not grow. `frequencies` does hold
the whole video in memory (shrunk), so give it a clip of a few minutes. There is no GPU code, and a 960x544 clip runs at
about real time on a laptop.

## Please note

This is not a medical device. Don't use it to diagnose, monitor or make decisions about anyone's health.

This is an independent implementation, not connected to MIT. MIT's
[project page](https://people.csail.mit.edu/mrub/evm/) describes the method as patent pending and offers its own code
for non-commercial research only. Check what applies to your own use.

This package's code is under the [MIT license](https://github.com/brycedrennan/eulerian-magnification/blob/master/LICENSE.txt).

## Development

    make init   # set up the environment with uv
    make check  # format, lint, typecheck, test

`replicate_study.py` downloads and re-runs the examples from the MIT papers. `space/` is a small web demo for Hugging
Face Spaces. To release, run `gh release create vX.Y.Z --generate-notes`; CI publishes to PyPI.

## Author

Bryce Drennan <eulerian-magnify@brycedrennan.com>
