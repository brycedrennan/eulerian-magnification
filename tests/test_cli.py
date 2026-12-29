import sys
import warnings

import pytest
from typer.testing import CliRunner

import eulerian_magnification as em
from eulerian_magnification.cli import app
from tests.base import FPS, FRAMES, SIZE, wobbling_blob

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


def test_no_frequencies(tmp_path):
    src = tmp_path / "still.avi"
    em.write_video(src, FPS, [next(wobbling_blob(1.0))] * 30)
    result = runner.invoke(app, ["frequencies", str(src)])
    assert (result.exit_code, result.stdout) == (0, "")
    assert result.stderr == "No repeating changes found.\n"


def test_magnify_options(tmp_path):
    src, dst = tmp_path / "in.avi", tmp_path / "out.avi"
    em.write_video(src, FPS, wobbling_blob(1.0))
    args = ["magnify", str(src), str(dst), "--freq", "1", "2"]
    result = runner.invoke(
        app, [*args, "--side-by-side", "--stabilize", "--color", "--level", "2"]
    )
    assert result.exit_code == 0, result.output
    assert next(em.read_video(dst)[1]).shape == (SIZE, 2 * SIZE, 3)

    bad = runner.invoke(app, [*args, "--level", "6"])
    assert bad.exit_code == 1
    assert "--level is only used with --color" in bad.stderr


def test_user_errors_are_one_line(tmp_path):
    src, out = tmp_path / "in.avi", str(tmp_path / "out.avi")
    em.write_video(src, FPS, wobbling_blob(1.0))
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    for args, message in [
        (["magnify", src, out, "--freq", 1, 20], "fps/2 (15 Hz)"),
        (["magnify", src, src, "--freq", 1, 2], "must be different files"),
        (["magnify", src, tmp_path / "no" / "o.avi", "--freq", 1, 2], "can't write"),
        (["magnify", broken, out, "--freq", 1, 2], "not a readable video"),
        (["frequencies", broken], "not a readable video"),
        (["frequencies", src, "--region", 500, 0, 9, 9], "region must"),
    ]:
        result = runner.invoke(app, [str(a) for a in args])
        assert result.exit_code == 1
        assert result.stdout == ""
        assert result.stderr.startswith("Error: ")
        assert message in result.stderr
        assert result.stderr.count("\n") == 1


def test_warnings_are_plain(monkeypatch):
    def warn(*_args, **_options):
        warnings.warn("camera is wobbly", stacklevel=1)

    monkeypatch.setattr("eulerian_magnification.cli.magnify_camera", warn)
    result = runner.invoke(app, ["camera", "--freq", "1", "2"])
    assert result.exit_code == 0
    assert result.stderr == "Warning: camera is wobbly\n"


def test_camera_options(monkeypatch):
    calls = []

    def fake_camera(*args, **options):
        on_ready = options.pop("on_ready", None)
        if on_ready is not None:
            on_ready("http://127.0.0.1:9999/")
        calls.append((args, options))

    monkeypatch.setattr("eulerian_magnification.cli.magnify_camera", fake_camera)
    args = [
        "camera",
        "--freq",
        "1",
        "2",
        "-x",
        "9",
        "--color",
        "--side-by-side",
        "--stabilize",
    ]
    res = runner.invoke(app, [*args, "--camera", "1"])
    assert res.exit_code == 0
    assert "http://127.0.0.1:9999/" in res.output
    assert calls == [
        (((1, 2), 9, "color"), {"side_by_side": True, "stabilize": True, "camera": 1})
    ]

    # Zero-arg `camera` starts idle (does not open any camera until picked in UI).
    calls.clear()
    res = runner.invoke(app, ["camera"])
    assert res.exit_code == 0
    assert calls == [
        (
            ((0.4, 3.0), None, "motion"),
            {
                "side_by_side": False,
                "stabilize": False,
                "camera": None,
                "auto_start": False,
            },
        )
    ]

    # RTSP stream URL + preset pass through cleanly.
    calls.clear()
    url = "rtsp://admin:pass@192.168.1.50:554/h264Preview_01_main"
    res = runner.invoke(app, ["camera", "--camera", url, "--preset", "baby-breathing"])
    assert res.exit_code == 0
    assert calls == [
        (
            ((0.4, 3.0), 20, "motion"),
            {
                "side_by_side": False,
                "stabilize": False,
                "camera": url,
                "preset": "baby-breathing",
            },
        )
    ]


def test_version_and_frequency_options(tmp_path):
    ver = runner.invoke(app, ["--version"])
    assert ver.exit_code == 0
    assert ver.output.strip() == f"eulerian-magnify {em.__version__}"

    src = tmp_path / "in.avi"
    em.write_video(src, FPS, wobbling_blob(1.2, shift=1))
    result = runner.invoke(
        app, ["frequencies", str(src), "--min-freq", "1.0", "--top", "1"]
    )
    assert result.exit_code == 0, result.output
    assert len(result.output.strip().splitlines()) == 1
    assert result.output.split()[0] == "1.20"


def test_keyboard_interrupt_exits_cleanly(monkeypatch):
    def stop(*_args, **_options):
        raise KeyboardInterrupt

    monkeypatch.setattr("eulerian_magnification.cli.magnify_camera", stop)
    result = runner.invoke(app, ["camera", "--freq", "1", "2"])
    assert result.exit_code == 130
    assert result.stderr == "Interrupted.\n"


@pytest.mark.parametrize("total", [FRAMES, None])
@pytest.mark.parametrize("terminal", [True, False])
def test_progress(tmp_path, monkeypatch, total, terminal):
    src, dst = tmp_path / "in.avi", tmp_path / "out.avi"
    em.write_video(src, FPS, wobbling_blob(1.0))
    monkeypatch.setattr("eulerian_magnification.api.count_frames", lambda *_: total)
    stderr = (tmp_path / "stderr").open("w+", newline="")
    monkeypatch.setattr(stderr, "isatty", lambda: terminal, raising=False)
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(sys, "stdout", stderr)  # both go to the same terminal
    monkeypatch.setattr("shutil.which", lambda _: None)  # causes a warning
    args = ["magnify", str(src), str(dst), "--freq", "1", "2", "--color"]
    app(args, standalone_mode=False)
    stderr.seek(0)
    shown = stderr.read()
    assert ("Magnifying" in shown) == terminal
    assert ("100%" in shown) == (terminal and total is not None)
    assert ("\r\033[KWarning: ffmpeg is" in shown) == terminal
    assert f"\nWrote {FRAMES} frames" in shown
    assert shown.count("\n") == (3 if terminal else 2)


def test_presets_default_output_and_extra_options(tmp_path):
    src = tmp_path / "clip.avi"
    em.write_video(src, FPS, wobbling_blob(1.0))

    # Default output path without overwriting existing files.
    r1 = runner.invoke(
        app,
        ["magnify", str(src), "--preset", "baby-breathing", "--duration", "1"],
    )
    assert r1.exit_code == 0, r1.output
    first_out = tmp_path / "clip_magnified.mp4"
    assert first_out.exists()

    r2 = runner.invoke(
        app,
        [
            "magnify",
            str(src),
            "--preset",
            "pulse",
            "--chroma-attenuation",
            "0.5",
            "--order",
            "2",
            "--region",
            "32",
            "32",
            "64",
            "64",
            "--start",
            "1",
            "--duration",
            "1",
        ],
    )
    assert r2.exit_code == 0, r2.output
    assert (tmp_path / "clip_magnified_2.mp4").exists()

    # Motion-only options work in motion mode and fail in color mode.
    dst = tmp_path / "m.avi"
    r3 = runner.invoke(
        app,
        [
            "magnify",
            str(src),
            str(dst),
            "--freq",
            "0.5",
            "2",
            "--levels",
            "3",
            "--sigma",
            "1.5",
            "--duration",
            "0.5",
        ],
    )
    assert r3.exit_code == 0, r3.output

    for bad_args, msg in [
        (["magnify", str(src)], "pass --freq MIN MAX or --preset"),
        (["magnify", str(src), "--preset", "nope"], "unknown preset"),
        (
            ["magnify", str(src), "--preset", "pulse", "--levels", "3"],
            "--levels is only used in motion mode",
        ),
        (
            ["magnify", str(src), "--preset", "pulse", "--sigma", "1"],
            "--sigma is only used in motion mode",
        ),
        (
            ["magnify", str(src), "--freq", "1", "2", "--chroma-attenuation", "0.5"],
            "--chroma-attenuation is only used with --color",
        ),
    ]:
        res = runner.invoke(app, bad_args)
        assert res.exit_code == 1
        assert msg in res.stderr


def test_cli_frequencies_fps_and_camera_extra_options(tmp_path, monkeypatch):
    src = tmp_path / "in.avi"
    em.write_video(src, FPS, wobbling_blob(1.2, shift=1))
    res = runner.invoke(
        app,
        ["frequencies", str(src), "--fps", "600", "--start", "0.5", "--duration", "3"],
    )
    assert res.exit_code == 0, res.output
    assert float(res.output.split()[0]) == pytest.approx(24.0, abs=0.5)

    calls = []

    def fake_camera(*args, **options):
        options.pop("on_ready", None)
        calls.append((args, options))

    monkeypatch.setattr("eulerian_magnification.cli.magnify_camera", fake_camera)
    out = tmp_path / "cam.mp4"
    res = runner.invoke(
        app,
        [
            "camera",
            "--preset",
            "pulse",
            "--output",
            str(out),
            "--max-width",
            "320",
            "--port",
            "8765",
            "--no-browser",
        ],
    )
    assert res.exit_code == 0, res.output
    assert calls == [
        (
            ((0.8, 2.0), 50, "color"),
            {
                "side_by_side": False,
                "stabilize": False,
                "camera": None,
                "output": out,
                "max_width": 320,
                "port": 8765,
                "open_browser": False,
                "preset": "pulse",
                "auto_start": False,
            },
        )
    ]
