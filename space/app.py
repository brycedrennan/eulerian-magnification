"""Hugging Face Space: upload a short video, get it back with tiny changes magnified."""

import tempfile
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import cv2
import gradio as gr  # ty: ignore[import-not-found]

import eulerian_magnification as em

MAX_FRAMES = 600  # 20 seconds at 30 frames per second
MAX_SIDE = 640  # pixels
MAX_UPLOAD = "50mb"

INTRO = f"""# Eulerian video magnification
Make tiny movements and color changes in video big enough to see: breathing, a pulse, a vibration.

Works best with a camera on a tripod. This demo uses the first {MAX_FRAMES} frames (20 seconds at 30 fps),
shrunk to {MAX_SIDE} pixels, without sound; uploads can be up to {MAX_UPLOAD.upper()}. For full size and length,
[install the package](https://github.com/brycedrennan/eulerian-magnification). Not a medical device.

Hz means times per second: 60 beats per minute is 1 Hz. Files are deleted within an hour."""


def shrink(frame):
    scale = MAX_SIDE / max(frame.shape[:2])
    if scale >= 1:
        return frame
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def run(src, mode, low, high, amplification, stabilize, side_by_side) -> Iterator[str]:
    if not src:
        raise gr.Error("Upload a video first.")
    if low is None or high is None:
        raise gr.Error("Fill in both Hz values.")
    # Yield, not return: Gradio copies the file, then the folder is deleted.
    with tempfile.TemporaryDirectory() as tmp:
        dst = str(Path(tmp) / "magnified.mp4")
        try:
            fps, frames = em.read_video(src)
            magnified = em.magnify_frames(
                map(shrink, islice(frames, MAX_FRAMES)),
                fps,
                (low, high),
                amplification,
                mode,
                stabilize=stabilize,
                side_by_side=side_by_side,
            )
            em.write_video(dst, fps, magnified)
        except (ValueError, OSError) as error:
            raise gr.Error(str(error).replace(src, "your file")) from error
        yield dst


with gr.Blocks(title="Eulerian video magnification", delete_cache=(600, 1800)) as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column():
            src = gr.Video(label="Video", sources=["upload"])
            mode = gr.Radio(["motion", "color"], value="motion", label="Magnify")
            with gr.Row():
                low = gr.Number(0.4, label="From (Hz)")
                high = gr.Number(3, label="To (Hz)")
            amplification = gr.Slider(1, 150, 20, step=1, label="Amplification")
            stabilize = gr.Checkbox(label="Remove camera shake first")
            side_by_side = gr.Checkbox(True, label="Show the original on the left")
            button = gr.Button("Magnify", variant="primary")
            gr.Examples(
                [["motion", 0.4, 3, 20], ["color", 0.8, 2, 50]],
                [mode, low, high, amplification],
                example_labels=["Breathing", "Pulse in a face"],
                label="Starting points",
            )
        out = gr.Video(label="Magnified")
    button.click(
        run,
        [src, mode, low, high, amplification, stabilize, side_by_side],
        out,
        api_name="magnify",
    )

demo.queue(max_size=10)

if __name__ == "__main__":
    demo.launch(max_file_size=MAX_UPLOAD)
