import os
import sys
import warnings
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Annotated

import cv2
import typer

from eulerian_magnification import __version__
from eulerian_magnification.api import find_frequencies, magnify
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
    tuple[float, float], typer.Option(help="Band to amplify, in Hz: MIN MAX.")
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
    dst: Path,
    freq: Freq,
    amplification: Amplification = None,
    color: Color = False,
    level: Annotated[
        int | None,
        typer.Option(
            "--level",
            help="Blur level for --color mode (default 4; try 6 if blotchy).",
        ),
    ] = None,
    side_by_side: SideBySide = False,
    stabilize: Stabilize = False,
) -> None:
    """Magnify SRC into DST (.avi = Motion JPEG, otherwise H.264; audio is kept).

    Without the ffmpeg program there is no audio, and browsers may not play the result.
    """
    with _plain_messages():
        if level is not None and not color:
            raise ValueError("--level is only used with --color")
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
            options = {"level": level} if level is not None else {}
            count = magnify(
                src,
                dst,
                freq,
                amplification,
                "color" if color else "motion",
                side_by_side=side_by_side,
                stabilize=stabilize,
                progress=progress,
                **options,
            )
        typer.echo(f"Wrote {count} frames to {dst}")


@app.command()
def camera(
    freq: Freq,
    amplification: Amplification = None,
    color: Color = False,
    side_by_side: SideBySide = False,
    stabilize: Stabilize = False,
    camera: Annotated[int, typer.Option(help="Which camera, counting from 0.")] = 0,
) -> None:
    """Show live magnified video from a webcam until a key is pressed."""
    with _plain_messages():
        magnify_camera(
            freq,
            amplification,
            "color" if color else "motion",
            side_by_side=side_by_side,
            stabilize=stabilize,
            camera=camera,
        )


@app.command()
def frequencies(
    src: Source,
    region: Annotated[
        tuple[int, int, int, int] | None,
        typer.Option(help="Only look at X Y WIDTH HEIGHT."),
    ] = None,
    min_freq: Annotated[
        float,
        typer.Option("--min-freq", help="Ignore rhythms slower than this (Hz)."),
    ] = 0.15,
    top: Annotated[
        int,
        typer.Option("--top", min=1, help="Maximum number of peaks to show."),
    ] = 5,
) -> None:
    """List the strongest repeating changes in SRC, to choose --freq."""
    with _plain_messages():
        found = find_frequencies(src, region, min_freq=min_freq, top=top)
        if not found:
            typer.echo("No repeating changes found.", err=True)
        for hz, strength in found:
            typer.echo(
                f"{hz:6.2f} Hz  {60 * hz:5.0f}/min  {'#' * round(40 * strength)}"
            )
