from typer.testing import CliRunner

import eulerian_magnification as em
from eulerian_magnification.cli import app
from tests.base import FPS, FRAMES, wobbling_blob

runner = CliRunner()


def test_magnify_and_frequencies(tmp_path):
    src, dst = tmp_path / "in.avi", tmp_path / "out.avi"
    em.write_video(src, FPS, wobbling_blob(1.2, shift=1))

    result = runner.invoke(app, ["frequencies", str(src)])
    assert result.exit_code == 0, result.output
    assert result.output.split()[0] == "1.20"

    result = runner.invoke(
        app, ["magnify", str(src), str(dst), "--freq", "1", "2", "-x", "5"]
    )
    assert result.exit_code == 0, result.output
    assert f"Wrote {FRAMES} frames" in result.output
    assert dst.exists()


def test_rejects_band_above_nyquist(tmp_path):
    src = tmp_path / "in.avi"
    em.write_video(src, FPS, wobbling_blob(1.0))
    result = runner.invoke(
        app, ["magnify", str(src), str(tmp_path / "o.avi"), "--freq", "1", "20"]
    )
    assert result.exit_code != 0
    assert "fps/2" in str(result.exception)
