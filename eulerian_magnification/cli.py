from pathlib import Path
from typing import Annotated

import typer

from eulerian_magnification.api import find_frequencies, magnify

app = typer.Typer(
    help="Amplify tiny movements and color changes in video.", no_args_is_help=True
)


@app.command(name="magnify")
def magnify_command(
    src: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    dst: Path,
    freq: Annotated[
        tuple[float, float], typer.Option(help="Band to amplify, in Hz: MIN MAX.")
    ],
    amplification: Annotated[
        float | None,
        typer.Option("--amplification", "-x", help="Default 20 (motion), 50 (color)."),
    ] = None,
    color: Annotated[
        bool,
        typer.Option(
            "--color", help="Amplify color changes (pulse) instead of motion."
        ),
    ] = False,
) -> None:
    """Magnify SRC into DST (.avi = MJPG, otherwise mp4v)."""
    count = magnify(src, dst, freq, amplification, "color" if color else "motion")
    typer.echo(f"Wrote {count} frames to {dst}")


@app.command()
def frequencies(
    src: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    region: Annotated[
        tuple[int, int, int, int] | None,
        typer.Option(help="Only look at X Y WIDTH HEIGHT."),
    ] = None,
) -> None:
    """List the strongest repeating changes in SRC, to choose --freq."""
    for hz, strength in find_frequencies(src, region):
        typer.echo(f"{hz:6.2f} Hz  {60 * hz:5.0f}/min  {'#' * round(40 * strength)}")
