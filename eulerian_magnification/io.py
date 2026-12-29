import errno
import json
import math
import os
import shutil
import subprocess
import tempfile
import warnings
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import cv2
import numpy as np


def read_video(
    path: str | Path,
    *,
    start: float = 0.0,
    duration: float | None = None,
    fallback_fps: float | None = None,
) -> tuple[float, Iterator[np.ndarray]]:
    """Open a video. Returns its frame rate and a lazy iterator of uint8 BGR frames.

    Frames come at a constant rate: where the file's timestamps are uneven (phones, screen
    recordings), frames are repeated or dropped so that frame `n` is always at `n / fps` seconds.
    `start` and `duration` (in seconds) slice the playback timeline. `fallback_fps` is used
    only when the file itself has no usable frame rate or timestamps.
    """
    if not 0 <= start < math.inf:
        raise ValueError(f"start must be a non-negative number, got {start}")
    if duration is not None and not 0 < duration < math.inf:
        raise ValueError(f"duration must be a positive number, got {duration}")
    if fallback_fps is not None and not 0 < fallback_fps < math.inf:
        raise ValueError(f"fps must be a positive number, got {fallback_fps}")
    path = str(path)
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    fps, has_timestamps = _frame_rate(path, fallback_fps=fallback_fps)
    start_frame = round(start * fps)
    limit = None if duration is None else max(1, round(duration * fps))
    capture = _open(path)

    def frames() -> Iterator[np.ndarray]:
        decoded = count = yielded = 0  # frames read, CFR timeline index, frames emitted
        previous, previous_t = None, 0.0
        reached_limit = False
        try:
            while limit is None or yielded < limit:
                ok, frame = capture.read()
                if not ok or frame is None or frame.size == 0:
                    break
                decoded += 1
                if has_timestamps:
                    t = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    if (
                        t <= 0 and count
                    ):  # missing on the last frames of some avi and mpg
                        t = previous_t + 1 / fps
                    if not -1 < t - previous_t < 60:
                        raise ValueError(
                            f"timestamps in {path} jump from {previous_t:.1f}s to {t:.1f}s; "
                            "re-encode it first: ffmpeg -i INPUT -fps_mode cfr OUTPUT.mp4"
                        )
                    # Under 3/4 frame off is jitter: following it would only add judder.
                    late = t * fps - count
                    if late < -0.75:
                        continue
                    if late > 0.75 and previous is not None:
                        for _ in range(round(late)):
                            if count >= start_frame:
                                yield previous
                                yielded += 1
                                if limit is not None and yielded >= limit:
                                    reached_limit = True
                                    break
                            count += 1
                        if reached_limit:
                            break
                    previous, previous_t = frame, t
                if count >= start_frame:
                    yield frame
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        reached_limit = True
                count += 1
        finally:
            expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            capture.release()
        if not reached_limit and max(decoded, count) < 0.9 * expected:
            warnings.warn(
                f"read only {decoded} of {expected:.0f} frames in {path}: it may be damaged or trimmed",
                stacklevel=2,
            )

    return fps, frames()


def count_frames(
    path: str | Path,
    fps: float,
    *,
    start: float = 0.0,
    duration: float | None = None,
) -> int | None:
    """About how many frames `read_video` will give at `fps`, or None if the file doesn't say."""
    capture = _open(str(path))
    count, file_fps = (
        capture.get(p) for p in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FPS)
    )
    capture.release()
    # Some files (webm, raw streams) report zero, negative or not-a-number.
    if not (0 < count < 1e9 and 0 < file_fps < math.inf):
        return max(1, round(duration * fps)) if duration is not None else None
    total = max(0, round(count * fps / file_fps) - round(start * fps))
    if duration is not None:
        total = min(total, max(1, round(duration * fps)))
    return max(1, total)


def _open(path: str) -> cv2.VideoCapture:
    # Skip OpenCV's fallback backends: they only add noise to stderr when a file is damaged.
    ffmpeg = cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG)
    # Absolute, because ffmpeg takes "12:30.mp4" for a URL.
    capture = cv2.VideoCapture(
        os.path.abspath(path), cv2.CAP_FFMPEG if ffmpeg else cv2.CAP_ANY
    )
    if not capture.isOpened():
        raise ValueError(
            f"not a readable video (empty, damaged or unsupported): {path}"
        )
    return capture


def _frame_rate(path: str, *, fallback_fps: float | None = None) -> tuple[float, bool]:
    """Frame rate, and whether frames have timestamps, checked against the first 100 frames."""
    capture = _open(path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    times = []
    while len(times) < 100 and capture.grab():
        times.append(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    capture.release()
    if not times:
        raise ValueError(f"no video frames could be read from {path}")

    steps = np.diff(times)
    steps = steps[steps > 0]
    if len(steps):
        typical = np.median(steps)
        inliers = steps[(steps > typical / 2) & (steps < typical * 1.5)]
        rate = 1 / (inliers.mean() if len(inliers) else typical)
        # Files report their average rate, which is low if frames were skipped, or nonsense
        # (0, NaN, 1000 in some webm files). A real one can still beat a slow first 100 frames.
        if not 0.95 * rate < fps < 4 * rate:
            fps = round(float(rate), 3)
    if not 0 < fps < math.inf:
        if fallback_fps is not None:
            fps = fallback_fps
        else:
            raise ValueError(
                f"{path} has no usable frame rate; set one first: ffmpeg -r FPS -i INPUT OUTPUT.mp4"
            )
    if len(times) > 1 and not len(steps):
        warnings.warn(
            f"{path} has no timestamps: assuming {fps:g} frames per second",
            stacklevel=3,
        )
    return fps, len(steps) > 0


def write_video(
    path: str | Path,
    fps: float,
    frames: Iterable[np.ndarray],
    audio_from: str | Path | None = None,
    *,
    audio_start: float = 0.0,
) -> int:
    """Write uint8 BGR frames as they arrive. Returns the number of frames written.

    Format is chosen from the extension: `.avi` is Motion JPEG, `.mkv` is lossless FFV1,
    `.gif` is an animated GIF (no audio), `.webm` is VP9, and `.mp4`/other is H.264.
    The first audio track of `audio_from`, if it has one (and the format supports audio),
    is added starting at `audio_start` seconds. Without `ffmpeg` there is no audio,
    `.mkv`/`.gif`/`.webm` aren't supported, and mp4 files fall back to `mp4v`.

    `path` is only created or replaced once everything has been written.
    """
    path = Path(path).resolve()
    if not 0 < fps < math.inf:
        raise ValueError(f"fps must be a positive number, got {fps}")
    if not 0 <= audio_start < math.inf:
        raise ValueError(
            f"audio_start must be a non-negative number, got {audio_start}"
        )
    if path.is_dir() or not path.parent.is_dir():
        raise OSError(f"can't write video: {path}")
    if audio_from and not Path(audio_from).is_file():
        raise FileNotFoundError(audio_from)
    frames = iter(frames)
    frame = next(frames, None)
    if frame is None:
        raise ValueError("no frames to write")
    shape = frame.shape
    count = 0
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".eulerian-") as tmp:
        partial = Path(tmp) / path.name
        with _writer(partial, fps, shape[1::-1], audio_from, audio_start) as write:
            while frame is not None:
                if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                    raise ValueError("expected a uint8 BGR frame")
                if frame.shape != shape:
                    raise ValueError("all frames must have the same dimensions")
                write(frame)
                count += 1
                frame = next(frames, None)
        os.replace(partial, path)
    return count


def _writer(
    path: Path,
    fps: float,
    size: tuple[int, int],
    audio_from,
    audio_start: float = 0.0,
):
    suffix = path.suffix.lower()
    if shutil.which("ffmpeg"):
        return _ffmpeg_writer(path, fps, size, suffix, audio_from, audio_start)
    if suffix in {".gif", ".mkv", ".webm"}:
        raise OSError(f"writing {suffix} requires ffmpeg")
    avi = suffix == ".avi"
    problems = ["has no audio"] if audio_from else []
    if not avi:
        problems.append("may not play in browsers")
    if problems:
        warnings.warn(
            f"ffmpeg is not installed, so {path.name} {' and '.join(problems)}",
            stacklevel=3,
        )
    return _opencv_writer(path, fps, size, "MJPG" if avi else "mp4v")


@contextmanager
def _opencv_writer(
    path: Path, fps: float, size: tuple[int, int], codec: str
) -> Generator[Callable[[np.ndarray], object]]:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*codec), fps, size, True)
    count = 0

    def write(frame: np.ndarray) -> None:
        nonlocal count
        writer.write(frame)
        count += 1

    try:
        if not writer.isOpened():
            raise OSError(f"OpenCV can't write video: {path.name}")
        yield write
    finally:
        writer.release()
    # OpenCV says nothing when the disk is full, so count what can be read back.
    capture = cv2.VideoCapture(str(path))
    readable = 0
    while capture.grab():
        readable += 1
    capture.release()
    if readable < count:
        raise OSError(
            f"only {readable} of {count} frames of {path.name} were saved: is the disk full?"
        )


@contextmanager
def _ffmpeg_writer(
    path: Path,
    fps: float,
    size: tuple[int, int],
    suffix: str,
    audio_from,
    audio_start: float = 0.0,
) -> Generator[Callable[[np.ndarray], object]]:
    width, height = size
    # yuv420p codecs need even dimensions: repeat the last row/column if necessary.
    even = suffix not in {".avi", ".mkv", ".gif"}
    right, bottom = (width % 2, height % 2) if even else (0, 0)
    command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24"]
    command += ["-video_size", f"{width + right}x{height + bottom}"]
    command += ["-framerate", str(fps), "-i", "pipe:0"]
    if audio_from and suffix != ".gif":
        source = str(Path(audio_from).resolve())
        offset = _video_delay(source) + audio_start
        command += ["-itsoffset", str(-offset), "-i", source]
        # aresample trims/pads the start, and apad ensures -shortest stops at video EOF even if audio is shorter.
        command += ["-map", "0:v", "-map", "1:a:0?", "-shortest"]
        command += ["-af", "aresample=async=1:first_pts=0,apad"]
        if suffix in {".avi", ".mkv"}:
            command += ["-c:a", "pcm_s16le"]
        elif suffix == ".webm":
            command += ["-c:a", "libopus", "-b:a", "128k"]
        else:
            command += ["-c:a", "aac", "-b:a", "192k"]
    if suffix == ".avi":
        command += ["-vf", "scale=flags=bicubic+accurate_rnd"]
        command += ["-c:v", "mjpeg", "-q:v", "2", "-pix_fmt", "yuvj420p"]
    elif suffix == ".mkv":
        command += ["-c:v", "ffv1", "-pix_fmt", "bgr0"]
    elif suffix == ".gif":
        command += [
            "-vf",
            "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
            "-loop",
            "0",
        ]
    elif suffix == ".webm":
        command += ["-vf", "scale=out_color_matrix=bt709:flags=bicubic+accurate_rnd"]
        command += ["-colorspace", "bt709", "-color_range", "tv"]
        command += [
            "-c:v",
            "libvpx-vp9",
            "-crf",
            "30",
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
        ]
    else:
        # Say which color matrix was used, or players guess and shift the colors.
        command += ["-vf", "scale=out_color_matrix=bt709:flags=bicubic+accurate_rnd"]
        command += ["-colorspace", "bt709", "-color_range", "tv"]
        command += ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"]
        command += ["-movflags", "+faststart"]
    command.append(str(path))

    # Errors go to a file, not a pipe: nobody would be reading the pipe and it could fill up.
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log
        ) as process,
    ):
        stdin = process.stdin
        assert stdin is not None

        def write(frame: np.ndarray) -> None:
            if right or bottom:
                frame = cv2.copyMakeBorder(
                    frame, 0, bottom, 0, right, cv2.BORDER_REPLICATE
                )
            stdin.write(np.ascontiguousarray(frame).data)

        broken = False
        try:
            yield write
            stdin.close()
        except BrokenPipeError:  # ffmpeg quit early; its log says why
            broken = True
        except OSError as error:  # Windows raises EINVAL on a closed subprocess pipe
            if error.errno != errno.EINVAL:
                process.kill()
                raise
            broken = True
        except BaseException:
            process.kill()
            raise
        finally:
            with suppress(OSError):
                stdin.close()
        if process.wait() or broken:
            log.seek(0)
            message = log.read().decode(errors="replace").strip()
            if "Unknown encoder" in message:
                message += "\nThis ffmpeg can't make H.264: install a full build, or write to .avi"
            raise OSError(f"ffmpeg can't write {path.name}: {message}")


def _video_delay(path: str) -> float:
    """Seconds between the start of a file and its first video frame."""
    if not shutil.which("ffprobe"):
        return 0
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json"]
    command += ["-show_entries", "stream=start_time:format=start_time", path]
    try:
        output = subprocess.run(command, capture_output=True, check=True).stdout
        info = json.loads(output)
        video, file = info["streams"][0]["start_time"], info["format"]["start_time"]
        return float(video) - float(file)
    except (KeyError, IndexError, ValueError, subprocess.CalledProcessError):
        return 0
