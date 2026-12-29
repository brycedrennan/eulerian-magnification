import errno
import os
import shutil
import stat
import subprocess
import warnings

import cv2
import numpy as np
import pytest

from eulerian_magnification.io import (
    _video_delay,
    count_frames,
    read_video,
    write_video,
)
from tests.base import needs_ffmpeg, probe, run_ffmpeg, wobbling_blob


@pytest.fixture(params=["ffmpeg", "opencv"])
def writer(request, monkeypatch):
    """Run the test with ffmpeg, then again as if it were not installed."""
    if request.param == "opencv":
        monkeypatch.setattr(shutil, "which", lambda name: None)
    elif not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    return request.param


def flash_and_beep(path, delay=0.0, select="1", codec=()):
    """5 s video that is white, and beeps, at 1-1.2 s and 3-3.2 s of the video.

    The video starts `delay` seconds after the audio. `select` picks frames to keep.
    """
    flash = f"color=black:size=64x48:rate=30:duration=5,drawbox=c=white:t=fill:enable='between(mod(t,2),1,1.19)',select='{select}'"
    on = f"between(mod(t-{delay},2),1,1.2)*between(t,{delay},{delay}+4)"
    beep = f"aevalsrc='{on}*sin(2*PI*1000*t)':s=48000:d={5 + delay}"
    args = ["-itsoffset", delay, "-f", "lavfi", "-i", flash, "-f", "lavfi", "-i", beep]
    run_ffmpeg(*args, "-fps_mode", "vfr", *codec, path)


def onsets(signal, rate):
    on = signal > signal.max() / 3
    return (np.flatnonzero(on[1:] & ~on[:-1]) + 1) / rate


def beep_times(path):
    pcm = run_ffmpeg(
        "-i", path, "-map", "0:a", "-ac", 1, "-ar", 48000, "-f", "s16le", "-"
    )
    samples = np.abs(np.frombuffer(pcm, np.int16).astype(int))
    return onsets(samples[: len(samples) // 48 * 48].reshape(-1, 48).max(1), 1000)


@pytest.mark.filterwarnings("ignore:ffmpeg is not installed")
@pytest.mark.parametrize("suffix", [".avi", ".mp4"])
def test_write_then_read(tmp_path, suffix, writer):
    path = tmp_path / f"blob{suffix}"
    frames = list(wobbling_blob(1.0))[:20]
    assert write_video(path, 25, frames) == 20

    fps, read = read_video(path)
    read = list(read)
    assert fps == 25
    assert len(read) == 20
    assert np.abs(read[5].astype(int) - frames[5]).mean() < 3
    assert os.listdir(tmp_path) == [path.name]


@needs_ffmpeg
def test_mp4_plays_in_browsers(tmp_path):
    path = tmp_path / "odd.mp4"
    frame = np.zeros((33, 47, 3), np.uint8)
    frame[:] = (50, 70, 200)
    write_video(path, 30000 / 1001, [frame] * 10)

    (video,) = probe(path)
    assert (video["codec_name"], video["pix_fmt"]) == ("h264", "yuv420p")
    assert (video["width"], video["height"]) == (48, 34)
    assert video["r_frame_rate"] == "30000/1001"
    assert video["color_space"] == "bt709"
    data = path.read_bytes()
    assert data.index(b"moov") < data.index(b"mdat")  # faststart
    # The added row and column repeat the edge instead of being black.
    rgb = run_ffmpeg(
        "-i", path, "-frames:v", 1, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    )
    corner = np.frombuffer(rgb, np.uint8)[-3:]
    assert np.abs(corner.astype(int) - (200, 70, 50)).max() < 6


@needs_ffmpeg
@pytest.mark.parametrize("dst", ["out.mp4", "out.avi"])
@pytest.mark.parametrize(
    ("src", "delay", "select"),
    [
        ("even.mp4", 0, "1"),
        ("late_video.ts", 0.5, "1"),
        ("late_video.mp4", 0.5, "1"),
        ("skipped_frames.mp4", 0, "not(between(mod(n,20),3,5))"),
        ("slows_down.mp4", 0.5, "lt(t,2)+not(mod(n,3))"),
        # The last frames of these have no timestamp.
        ("b_frames.avi", 0, "1"),
        ("even.mpg", 0, "1"),
    ],
)
def test_audio_stays_in_sync(tmp_path, src, delay, select, dst):
    src, dst = tmp_path / src, tmp_path / dst
    codec = ["-c:v", "libx264", "-c:a", "pcm_s16le"] if src.suffix == ".avi" else []
    flash_and_beep(src, delay, select, codec)
    fps, frames = read_video(src)
    assert fps == pytest.approx(30, abs=0.01)
    write_video(dst, fps, frames, audio_from=src)

    fps, frames = read_video(dst)
    flashes = onsets(np.array([f.mean() for f in frames]), fps)
    assert flashes == pytest.approx([1, 3], abs=0.07)
    assert beep_times(dst) == pytest.approx([1, 3], abs=0.01)


@needs_ffmpeg
def test_audio_from_silent_file(tmp_path):
    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    write_video(src, 25, [np.zeros((32, 32, 3), np.uint8)] * 5)
    write_video(dst, 25, read_video(src)[1], audio_from=src)
    assert [s["codec_type"] for s in probe(dst)] == ["video"]


def test_warns_without_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    frames = [np.zeros((32, 32, 3), np.uint8)] * 5
    src = tmp_path / "in.avi"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        write_video(src, 25, frames)
    with pytest.warns(UserWarning, match="out.avi has no audio$"):
        write_video(tmp_path / "out.avi", 25, frames, audio_from=src)
    with pytest.warns(UserWarning, match="no audio and may not play in browsers"):
        write_video(tmp_path / "out.mp4", 25, frames, audio_from=src)


@pytest.mark.filterwarnings("ignore:ffmpeg is not installed")
def test_failure_keeps_existing_file(tmp_path, writer):
    path = tmp_path / "out.mp4"
    path.write_text("precious")

    def frames():
        yield from [np.zeros((480, 640, 3), np.uint8)] * 5
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):  # noqa: PT011
        write_video(path, 25, frames())
    assert path.read_text() == "precious"
    assert os.listdir(tmp_path) == [path.name]


@pytest.mark.filterwarnings("ignore:ffmpeg is not installed")
@pytest.mark.parametrize("name", ["out.avi", "out.mp4"])
def test_full_disk_keeps_existing_file(tmp_path, writer, name):
    resource = pytest.importorskip("resource")
    path = tmp_path / name
    path.write_text("precious")
    noise = np.random.default_rng(0).integers(0, 255, (30, 240, 320, 3), np.uint8)
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (200_000, limits[1]))
    try:
        with pytest.raises(OSError, match=name):
            write_video(path, 25, noise)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    assert path.read_text() == "precious"
    assert os.listdir(tmp_path) == [name]


@needs_ffmpeg
def test_ffmpeg_error_is_reported(tmp_path):
    frames = [np.zeros((480, 640, 3), np.uint8)] * 50
    with pytest.raises(OSError, match=r"can't write out\.nope: .*output format"):
        write_video(tmp_path / "out.nope", 25, frames)
    assert os.listdir(tmp_path) == []


@pytest.mark.skipif(os.name == "nt", reason="uses a shell script")
@pytest.mark.parametrize("read_input", ["exec 0<&-", "cat > /dev/null"])
def test_noisy_ffmpeg_failure_does_not_hang(tmp_path, monkeypatch, read_input):
    """More error output than a pipe holds, quitting before or after reading all frames."""
    fake = tmp_path / "ffmpeg"
    fake.write_text(
        f"#!/bin/sh\nhead -c 300000 /dev/zero | tr '\\0' x >&2\n{read_input}\necho disk full >&2\nexit 1\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    with pytest.raises(OSError, match="disk full"):
        write_video(tmp_path / "o.mp4", 25, [np.zeros((480, 640, 3), np.uint8)] * 5)
    assert not (tmp_path / "o.mp4").exists()


@pytest.mark.skipif(os.name == "nt", reason="uses a shell script")
def test_ffmpeg_without_h264(tmp_path, monkeypatch):
    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\necho \"Unknown encoder 'libx264'\" >&2\nexit 1\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    with pytest.raises(OSError, match=r"install a full build, or write to \.avi"):
        write_video(tmp_path / "o.mp4", 25, wobbling_blob(1.0))


@needs_ffmpeg
def test_repeats_skipped_frames(tmp_path):
    path = tmp_path / "in.mp4"
    flash_and_beep(path, select="not(between(mod(n,20),3,5))")
    capture = cv2.VideoCapture(str(path))
    assert capture.get(cv2.CAP_PROP_FPS) < 26  # what OpenCV says: the average rate
    fps, frames = read_video(path)
    assert fps == 30
    assert len(list(frames)) == 150


@pytest.mark.parametrize("reported", [0, float("nan"), 1000])
def test_wrong_frame_rate_is_measured(tmp_path, monkeypatch, reported):
    path = tmp_path / "in.avi"
    write_video(path, 25, list(wobbling_blob(1.0))[:20])
    report_frame_rate(monkeypatch, reported)
    fps, frames = read_video(path)
    assert fps == 25
    assert len(list(frames)) == 20


def test_no_frame_rate_or_timestamps(tmp_path, monkeypatch):
    path = tmp_path / "in.avi"
    write_video(path, 25, list(wobbling_blob(1.0))[:20])
    report_frame_rate(monkeypatch, 0, timestamps=False)
    with pytest.raises(ValueError, match="no usable frame rate"):
        read_video(path)


def report_frame_rate(monkeypatch, fps, timestamps=True):
    class Capture:  # wraps, because subclassing cv2.VideoCapture crashes Python
        def __init__(self, *args):
            self._capture = real_capture(*args)

        def __getattr__(self, name):
            return getattr(self._capture, name)

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return fps
            if prop == cv2.CAP_PROP_POS_MSEC and not timestamps:
                return 0.0
            return self._capture.get(prop)

    real_capture = cv2.VideoCapture
    monkeypatch.setattr(cv2, "VideoCapture", Capture)


@needs_ffmpeg
def test_no_timestamps(tmp_path):
    path = tmp_path / "raw.h264"
    source = "testsrc=size=64x48:rate=30:duration=1"
    run_ffmpeg("-f", "lavfi", "-i", source, "-c:v", "libx264", path)
    with pytest.warns(UserWarning, match="no timestamps: assuming 25 frames"):
        fps, frames = read_video(path)
    assert (fps, len(list(frames))) == (25, 30)


@needs_ffmpeg
def test_timestamp_jump(tmp_path):
    path = tmp_path / "jump.mkv"
    source = "testsrc=size=64x48:rate=30:duration=1,setpts='PTS+gte(N,15)*90000/TB'"
    run_ffmpeg("-f", "lavfi", "-i", source, "-fps_mode", "passthrough", path)
    with pytest.raises(ValueError, match="jump from .*re-encode"):
        list(read_video(path)[1])


@needs_ffmpeg
def test_truncated_file_warns(tmp_path):
    path = tmp_path / "in.mp4"
    source = "testsrc=size=160x120:rate=30:duration=4"
    run_ffmpeg("-f", "lavfi", "-i", source, "-movflags", "+faststart", path)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    with pytest.warns(UserWarning, match="of 120 frames"):
        list(read_video(path)[1])


@pytest.mark.parametrize("content", [b"", b"not a video" * 1000])
def test_read_unreadable_file(tmp_path, content):
    path = tmp_path / "bad.mp4"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=r"not a readable video .*bad\.mp4"):
        read_video(path)


@pytest.mark.skipif(os.name == "nt", reason="Windows forbids colons")
def test_read_relative_name_with_colon(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_video("a.avi", 25, [np.zeros((32, 32, 3), np.uint8)] * 5)
    os.rename("a.avi", "2026-05-01T12:30.avi")
    assert len(list(read_video("2026-05-01T12:30.avi")[1])) == 5


def test_read_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.mp4"):
        read_video(tmp_path / "nope.mp4")


def test_write_unopenable_destination(tmp_path):
    for path in (tmp_path / "missing" / "out.mp4", tmp_path):
        with pytest.raises(OSError, match="can't write video"):
            write_video(path, 25, wobbling_blob(1.0))


def test_write_nothing(tmp_path):
    with pytest.raises(ValueError, match="no frames"):
        write_video(tmp_path / "out.avi", 25, [])


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_write_bad_frame_rate(tmp_path, fps):
    with pytest.raises(ValueError, match="fps must be a positive number"):
        write_video(tmp_path / "out.avi", fps, wobbling_blob(1.0))


def test_rejects_frame_size_change(tmp_path, writer):
    frame = next(wobbling_blob(1.0))
    with pytest.raises(ValueError, match="same dimensions"):
        write_video(tmp_path / "out.avi", 25, [frame, frame[:32]])


def test_rejects_grayscale_frame(tmp_path, writer):
    frame = next(wobbling_blob(1.0))
    with pytest.raises(ValueError, match="uint8 BGR"):
        write_video(tmp_path / "out.avi", 25, [frame[..., 0]])


@pytest.mark.parametrize(
    ("count", "file_fps", "expected"),
    [(300, 25, 360), (0, 30, None), (-9e15, 30, None), (300, 0, None)],
)
def test_count_frames(tmp_path, monkeypatch, count, file_fps, expected):
    class Capture:
        def get(self, prop):
            return count if prop == cv2.CAP_PROP_FRAME_COUNT else file_fps

        def release(self):
            pass

    monkeypatch.setattr("eulerian_magnification.io._open", lambda _: Capture())
    assert count_frames(tmp_path, 30) == expected


@pytest.mark.parametrize(
    "stdout",
    [
        b'{"streams": [{"start_time": "N/A"}], "format": {"start_time": "0.0"}}',
        b"not json",
    ],
)
def test_video_delay_handles_bad_ffprobe_output(monkeypatch, stdout):
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/ffprobe")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_, **__: subprocess.CompletedProcess([], 0, stdout=stdout),
    )
    assert _video_delay("any.mp4") == 0


def test_video_delay_handles_ffprobe_failure(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/ffprobe")

    def fail(*_, **__):
        raise subprocess.CalledProcessError(1, "ffprobe")

    monkeypatch.setattr(subprocess, "run", fail)
    assert _video_delay("any.mp4") == 0


def test_ffmpeg_writer_handles_windows_einval_pipe(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/ffmpeg")

    class FakeStdin:
        def write(self, _data):
            raise OSError(errno.EINVAL, "Invalid argument")

        def close(self):
            pass

    class FakePopen:
        def __init__(self, _cmd, **_kw):
            self.stdin = FakeStdin()
            self._stderr = _kw["stderr"]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def wait(self):
            self._stderr.write(b"encoder failed\n")
            return 1

        def kill(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    with pytest.raises(OSError, match="encoder failed"):
        write_video(tmp_path / "out.mp4", 25, [np.zeros((32, 32, 3), np.uint8)] * 2)


@needs_ffmpeg
def test_mkv_is_lossless_even_with_odd_dimensions(tmp_path):
    path = tmp_path / "lossless.mkv"
    frames = list(np.random.default_rng(0).integers(0, 256, (8, 33, 47, 3), np.uint8))
    assert write_video(path, 25, frames) == 8
    (video,) = probe(path)
    assert video["codec_name"] == "ffv1"
    fps, read = read_video(path)
    assert fps == 25
    np.testing.assert_array_equal(np.stack(list(read)), np.stack(frames))


@needs_ffmpeg
def test_gif_and_webm_output(tmp_path):
    frames = list(wobbling_blob(1.0))[:15]
    src = tmp_path / "src.mp4"
    tone = tmp_path / "tone.wav"
    run_ffmpeg("-f", "lavfi", "-i", "sine=duration=1", tone)
    write_video(src, 25, frames, audio_from=tone)

    gif = tmp_path / "out.gif"
    assert write_video(gif, 25, frames, audio_from=src) == 15
    assert gif.read_bytes()[:6] in {b"GIF87a", b"GIF89a"}

    webm = tmp_path / "out.webm"
    assert write_video(webm, 25, frames, audio_from=src) == 15
    assert [s["codec_name"] for s in probe(webm)] == ["vp9", "opus"]


@pytest.mark.parametrize("suffix", [".gif", ".mkv", ".webm"])
def test_special_formats_require_ffmpeg(tmp_path, monkeypatch, suffix):
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(OSError, match="requires ffmpeg"):
        write_video(
            tmp_path / f"out{suffix}", 25, [np.zeros((32, 32, 3), np.uint8)] * 2
        )


@needs_ffmpeg
def test_read_and_write_slice_keeps_audio_in_sync(tmp_path):
    src, dst = tmp_path / "in.mp4", tmp_path / "slice.mp4"
    flash_and_beep(src)  # flashes and beeps at 1s and 3s
    fps, frames = read_video(src, start=2.0, duration=2.0)
    assert write_video(dst, fps, frames, audio_from=src, audio_start=2.0) == 60
    assert count_frames(src, fps, start=2.0, duration=2.0) == 60

    out_fps, out_frames = read_video(dst)
    flashes = onsets(np.array([f.mean() for f in out_frames]), out_fps)
    assert flashes == pytest.approx([1.0], abs=0.07)
    assert beep_times(dst) == pytest.approx([1.0], abs=0.02)


def test_read_video_slice_validation_and_fallback_fps(tmp_path, monkeypatch):
    path = tmp_path / "in.avi"
    write_video(path, 25, list(wobbling_blob(1.0))[:20])
    with pytest.raises(ValueError, match="start must be"):
        read_video(path, start=-1)
    with pytest.raises(ValueError, match="duration must be"):
        read_video(path, duration=0)
    with pytest.raises(ValueError, match="fps must be"):
        read_video(path, fallback_fps=0)

    report_frame_rate(monkeypatch, 0, timestamps=False)
    with pytest.warns(UserWarning, match="assuming 60 frames"):
        fps, frames = read_video(path, fallback_fps=60)
    assert (fps, len(list(frames))) == (60, 20)


@needs_ffmpeg
def test_write_video_keeps_all_frames_when_audio_is_shorter(tmp_path):
    tone = tmp_path / "short.wav"
    run_ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=0.4", tone)
    frames = [np.full((64, 64, 3), i % 256, np.uint8) for i in range(60)]
    dst = tmp_path / "out.mp4"
    # 2.0s video with 0.4s audio: apad ensures -shortest ends at video EOF, not 0.4s.
    assert write_video(dst, 30, frames, audio_from=tone) == 60
    _, read_back = read_video(dst)
    assert len(list(read_back)) == 60

    # Even when audio_start is past the end of the audio track, all video frames are written.
    dst2 = tmp_path / "out_past.mp4"
    assert write_video(dst2, 30, frames, audio_from=tone, audio_start=1.0) == 60
    _, read_back2 = read_video(dst2)
    assert len(list(read_back2)) == 60
