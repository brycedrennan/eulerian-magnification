import os
import sys
import warnings
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Annotated, Any

import cv2
import typer

from eulerian_magnification import __version__
from eulerian_magnification.api import PRESETS, Mode, find_frequencies, magnify
from eulerian_magnification.camera import magnify_camera

app = typer.Typer(
    help="Amplify tiny movements and color changes in video.", no_args_is_help=True
)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"eulerian-magnify {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_show_version,
            is_eager=True,
            help="Show version and exit.",
        ),
    ] = False,
) -> None:
    pass


Source = Annotated[Path, typer.Argument(exists=True, dir_okay=False)]
Freq = Annotated[
    tuple[float, float] | None,
    typer.Option(help="Band to amplify, in Hz: MIN MAX (optional with --preset)."),
]
PresetOption = Annotated[
    str | None,
    typer.Option(
        "--preset",
        help=f"Starting settings ({', '.join(PRESETS)}). Other flags override it.",
    ),
]
Amplification = Annotated[
    float | None,
    typer.Option("--amplification", "-x", help="Default 20 (motion), 50 (color)."),
]
Color = Annotated[
    bool,
    typer.Option("--color", help="Amplify color changes (pulse) instead of motion."),
]
SideBySide = Annotated[
    bool, typer.Option("--side-by-side", help="Show the original on the left.")
]
Stabilize = Annotated[
    bool,
    typer.Option(
        "--stabilize", help="Remove camera shake first, for handheld footage."
    ),
]
Region = Annotated[
    tuple[int, int, int, int] | None,
    typer.Option(help="Only process X Y WIDTH HEIGHT."),
]
FpsOverride = Annotated[
    float | None,
    typer.Option(
        "--fps",
        help="True recording frame rate (Hz), e.g. for high-speed clips saved in slow motion.",
    ),
]
Start = Annotated[
    float,
    typer.Option("--start", help="Start time in seconds."),
]
Duration = Annotated[
    float | None,
    typer.Option("--duration", help="Length to process, in seconds."),
]


def _resolve_settings(
    preset: str | None,
    freq: tuple[float, float] | None,
    amplification: float | None,
    color: bool,
) -> tuple[tuple[float, float], float | None, Mode]:
    if preset is not None:
        if preset not in PRESETS:
            raise ValueError(
                f"unknown preset {preset!r}; choose from {', '.join(PRESETS)}"
            )
        cfg = PRESETS[preset]
        resolved_freq = freq if freq is not None else cfg["freq"]
        resolved_amp = (
            amplification if amplification is not None else cfg["amplification"]
        )
        mode: Mode = "color" if (color or cfg["mode"] == "color") else "motion"
        return resolved_freq, resolved_amp, mode
    if freq is None:
        raise ValueError(f"pass --freq MIN MAX or --preset ({', '.join(PRESETS)})")
    return freq, amplification, "color" if color else "motion"


def _default_output(src: Path) -> Path:
    candidate = src.with_name(f"{src.stem}_magnified.mp4")
    if not candidate.exists():
        return candidate
    index = 2
    while True:
        candidate = src.with_name(f"{src.stem}_magnified_{index}.mp4")
        if not candidate.exists():
            return candidate
        index += 1


@contextmanager
def _plain_messages() -> Generator[None]:
    """Print errors the user can fix, and warnings, as plain lines instead of Python internals."""

    def show(message, *_args, **_options) -> None:
        # On a terminal, replace the progress bar; it draws itself again below.
        clear = "\r\033[K" if sys.stderr.isatty() else ""
        typer.echo(f"{clear}Warning: {message}", err=True)

    # OpenCV and its built-in ffmpeg would add their own noise about unreadable files.
    if hasattr(cv2.utils, "logging"):  # OpenCV 4.13+
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
    with warnings.catch_warnings():
        warnings.showwarning = show  # ty: ignore[invalid-assignment]
        try:
            yield
        except FileNotFoundError as error:
            typer.echo(f"Error: file not found: {error.filename or error}", err=True)
        except (OSError, ValueError) as error:
            typer.echo(f"Error: {error}", err=True)
        except KeyboardInterrupt:
            typer.echo("Interrupted.", err=True)
            raise typer.Exit(130) from None
        else:
            return
    raise typer.Exit(1)


@app.command(name="magnify")
def magnify_command(
    src: Source,
    dst: Annotated[
        Path | None,
        typer.Argument(help="Output video path (default: <src>_magnified.mp4)."),
    ] = None,
    freq: Freq = None,
    preset: PresetOption = None,
    amplification: Amplification = None,
    color: Color = False,
    level: Annotated[
        int | None,
        typer.Option(
            "--level",
            help="Blur level for --color mode (default 4; try 6 if blotchy).",
        ),
    ] = None,
    chroma_attenuation: Annotated[
        float | None,
        typer.Option(
            "--chroma-attenuation",
            help="Color scaling for --color mode (default 1; 0 = brightness only).",
        ),
    ] = None,
    levels: Annotated[
        int | None,
        typer.Option(
            "--levels",
            help="Pyramid levels for motion mode (default chosen from frame size).",
        ),
    ] = None,
    sigma: Annotated[
        float | None,
        typer.Option(
            "--sigma",
            help="Spatial smoothing for motion mode (default 2).",
        ),
    ] = None,
    order: Annotated[
        int | None,
        typer.Option(
            "--order",
            help="Temporal Butterworth filter order (default 1).",
        ),
    ] = None,
    region: Region = None,
    fps: FpsOverride = None,
    start: Start = 0.0,
    duration: Duration = None,
    side_by_side: SideBySide = False,
    stabilize: Stabilize = False,
) -> None:
    """Magnify SRC into DST (.mp4 = H.264, .avi = MJPEG, .mkv = lossless FFV1, .gif = GIF).

    Audio is kept when ffmpeg is installed (except for .gif).
    """
    with _plain_messages():
        resolved_freq, resolved_amp, mode = _resolve_settings(
            preset, freq, amplification, color
        )
        if level is not None and mode != "color":
            raise ValueError("--level is only used with --color")
        if chroma_attenuation is not None and mode != "color":
            raise ValueError("--chroma-attenuation is only used with --color")
        if levels is not None and mode != "motion":
            raise ValueError("--levels is only used in motion mode")
        if sigma is not None and mode != "motion":
            raise ValueError("--sigma is only used in motion mode")
        out_path = dst if dst is not None else _default_output(src)
        stack = ExitStack()  # closes the progress bar

        def progress(frames, total):
            bar = typer.progressbar(
                frames,
                length=total,
                label="Magnifying",
                file=sys.stderr,
                hidden=not sys.stderr.isatty(),
            )
            return stack.enter_context(bar)

        with stack:
            options: dict[str, Any] = {}
            if level is not None:
                options["level"] = level
            if chroma_attenuation is not None:
                options["chroma_attenuation"] = chroma_attenuation
            if levels is not None:
                options["levels"] = levels
            if sigma is not None:
                options["sigma"] = sigma
            if order is not None:
                options["order"] = order
            if region is not None:
                options["region"] = region
            count = magnify(
                src,
                out_path,
                resolved_freq,
                resolved_amp,
                mode,
                fps=fps,
                start=start,
                duration=duration,
                side_by_side=side_by_side,
                stabilize=stabilize,
                progress=progress,
                **options,
            )
        typer.echo(f"Wrote {count} frames to {out_path}")


@app.command()
def camera(
    freq: Freq = None,
    preset: PresetOption = None,
    amplification: Amplification = None,
    color: Color = False,
    side_by_side: SideBySide = False,
    stabilize: Stabilize = False,
    camera: Annotated[
        str | None,
        typer.Option(
            help="Camera index (0, 1, ...) or RTSP/stream URL (default: pick in UI)."
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Also save the live magnified video here."),
    ] = None,
    max_width: Annotated[
        int | None,
        typer.Option(
            "--max-width", help="Downscale cap for live processing (default 640)."
        ),
    ] = None,
    port: Annotated[
        int,
        typer.Option("--port", help="Port for the local web UI (0 = automatic)."),
    ] = 0,
    no_browser: Annotated[
        bool,
        typer.Option(
            "--no-browser", help="Print the UI URL without opening a browser."
        ),
    ] = False,
) -> None:
    """Open a real-time browser UI for live webcam or IP/RTSP camera magnification."""
    with _plain_messages():
        if preset is None and freq is None:
            resolved_freq: tuple[float, float] = (0.4, 3.0)
            resolved_amp = amplification
            mode: Mode = "color" if color else "motion"
        else:
            resolved_freq, resolved_amp, mode = _resolve_settings(
                preset, freq, amplification, color
            )
        extra: dict[str, Any] = {}
        if output is not None:
            extra["output"] = output
        if max_width is not None:
            extra["max_width"] = max_width
        if port:
            extra["port"] = port
        if no_browser:
            extra["open_browser"] = False
        if preset is not None:
            extra["preset"] = preset
        parsed_cam: int | str | None = (
            int(camera) if camera is not None and camera.isdigit() else camera
        )
        if parsed_cam is None:
            extra["auto_start"] = False
        magnify_camera(
            resolved_freq,
            resolved_amp,
            mode,
            side_by_side=side_by_side,
            stabilize=stabilize,
            camera=parsed_cam,
            on_ready=lambda url: typer.echo(f"Live UI: {url} (press Ctrl-C to quit)"),
            **extra,
        )


@app.command()
def frequencies(
    src: Source,
    region: Region = None,
    min_freq: Annotated[
        float,
        typer.Option("--min-freq", help="Ignore rhythms slower than this (Hz)."),
    ] = 0.15,
    top: Annotated[
        int,
        typer.Option("--top", min=1, help="Maximum number of peaks to show."),
    ] = 5,
    fps: FpsOverride = None,
    start: Start = 0.0,
    duration: Duration = None,
) -> None:
    """List the strongest repeating changes in SRC, to choose --freq."""
    with _plain_messages():
        found = find_frequencies(
            src,
            region,
            min_freq=min_freq,
            top=top,
            fps=fps,
            start=start,
            duration=duration,
        )
        if not found:
            typer.echo("No repeating changes found.", err=True)
        for hz, strength in found:
            typer.echo(
                f"{hz:6.2f} Hz  {60 * hz:5.0f}/min  {'#' * round(40 * strength)}"
            )
