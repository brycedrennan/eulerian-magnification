import cv2
import numpy as np
import pytest

import eulerian_magnification as em


class FakeCamera:
    """30 fps camera on a fake clock. Never opens real hardware."""

    def __init__(
        self, frames=1000, opened=True, shape=(720, 1280, 3), backend="AVFOUNDATION"
    ):
        self.left, self.opened, self.shape = frames, opened, shape
        self.now, self.released = 0.0, False
        self.backend = backend
        self.props: dict[int, float] = {}

    def isOpened(self):
        return self.opened

    def getBackendName(self):
        return self.backend

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def read(self):
        if not self.left:
            return False, None
        self.left -= 1
        self.now += 1 / 30
        return True, np.full(self.shape, 100, np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def screen(monkeypatch):
    """Replaces the window: records frames, and presses a key after `keep` of them."""

    class Screen:
        keep = 60
        visible = (1,)
        frames: list[np.ndarray] = []
        closed: list[str] = []

        def plug_in(self, camera):
            monkeypatch.setattr(cv2, "VideoCapture", lambda index: camera)
            monkeypatch.setattr("time.perf_counter", lambda: camera.now)
            return camera

    s = Screen()
    s.frames = []
    s.closed = []
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(cv2, "currentUIFramework", lambda: "TEST")
    monkeypatch.setattr(cv2, "imshow", lambda _, frame: s.frames.append(frame))
    monkeypatch.setattr(
        cv2, "waitKey", lambda _: ord("q") if len(s.frames) > s.keep else -1
    )
    monkeypatch.setattr(
        cv2,
        "getWindowProperty",
        lambda *_: s.visible[min(len(s.frames), len(s.visible)) - 1],
    )
    monkeypatch.setattr(cv2, "destroyWindow", lambda name: s.closed.append(name))
    return s


@pytest.mark.parametrize("keep", [0, 5, 25, 60])
def test_runs_until_key(screen, keep):
    screen.keep = keep
    camera = screen.plug_in(FakeCamera())
    assert em.magnify_camera((0.5, 2), 5, "color", side_by_side=True) == keep
    assert camera.released
    assert screen.frames[-1].shape == (360, 640 if keep < 10 else 1280, 3)


def test_stops_when_window_is_closed(screen):
    screen.visible = (1, 1, 0)
    camera = screen.plug_in(FakeCamera())
    assert em.magnify_camera((0.5, 2)) == 2
    assert camera.released


def test_window_that_never_says_it_is_visible(screen):
    """OpenCV built with GTK always answers -1."""
    screen.visible = (-1,)
    screen.plug_in(FakeCamera())
    assert em.magnify_camera((0.5, 2), mode="color") == screen.keep


@pytest.mark.parametrize("freq", [(3, 1), (-1, -2), (0, 1)])
def test_bad_band_is_rejected_before_opening_the_camera(monkeypatch, freq):
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: pytest.fail("camera opened"))
    with pytest.raises(ValueError, match="need 0 < freq_min < freq_max, got"):
        em.magnify_camera(freq)


def test_uses_measured_frame_rate(screen):
    """14 Hz fits in the camera's real 30 fps, 16 Hz does not."""
    screen.plug_in(FakeCamera())
    assert em.magnify_camera((1, 14), mode="color") == 60
    screen.frames.clear()
    screen.plug_in(FakeCamera())
    with pytest.raises(ValueError, match=r"camera ran at 30\.0 fps.*fps/2 \(15 Hz\)"):
        em.magnify_camera((1, 16), mode="color")


def test_portrait_camera_scales_by_longest_side(screen):
    screen.keep = 5
    screen.plug_in(FakeCamera(shape=(1280, 720, 3)))
    assert em.magnify_camera((0.5, 2), mode="color") == 5
    assert screen.frames[-1].shape == (640, 360, 3)
    assert len(screen.closed) == 1


def test_camera_problems(screen):
    screen.plug_in(FakeCamera(opened=False))
    with pytest.raises(OSError, match="can't open camera 3"):
        em.magnify_camera((0.5, 2), camera=3)
    camera = screen.plug_in(FakeCamera(frames=20))
    with pytest.raises(OSError, match="stopped sending video"):
        em.magnify_camera((0.5, 2))
    assert camera.released


def test_needs_windows(monkeypatch):
    def no_camera(_):
        raise AssertionError("camera was opened")

    monkeypatch.setattr(cv2, "VideoCapture", no_camera)
    monkeypatch.setattr(cv2, "currentUIFramework", lambda: "")
    with pytest.raises(OSError, match="pip install opencv-python"):
        em.magnify_camera((0.5, 2))

    monkeypatch.setattr(cv2, "currentUIFramework", lambda: "GTK3")
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with pytest.raises(OSError, match="graphical desktop"):
        em.magnify_camera((0.5, 2))


@pytest.mark.parametrize(
    ("backend", "expected_ae"),
    [("V4L2", 1.0), ("DSHOW", 0.25), ("AVFOUNDATION", 0.0)],
)
def test_locks_exposure_and_wb_after_warmup(screen, backend, expected_ae):
    screen.keep = 15
    camera = screen.plug_in(FakeCamera(backend=backend))
    em.magnify_camera((0.5, 2), mode="color")
    assert camera.props[cv2.CAP_PROP_AUTO_EXPOSURE] == expected_ae
    assert camera.props[cv2.CAP_PROP_AUTO_WB] == 0.0


def test_camera_output_and_max_width(screen, tmp_path, monkeypatch):
    real_capture = cv2.VideoCapture
    screen.keep = 55  # 10 warmup + 30 trial + 15 recorded live frames
    out = tmp_path / "live.avi"
    screen.plug_in(FakeCamera(shape=(720, 1280, 3)))
    assert em.magnify_camera((0.5, 2), mode="color", output=out, max_width=320) == 55
    monkeypatch.setattr(cv2, "VideoCapture", real_capture)
    _, frames = em.read_video(out)
    frames = list(frames)
    assert len(frames) == 15
    assert frames[0].shape == (180, 320, 3)

    with pytest.raises(ValueError, match="max_width must be positive"):
        em.magnify_camera((0.5, 2), max_width=0)
    with pytest.raises(OSError, match="can't write video"):
        em.magnify_camera((0.5, 2), output=tmp_path / "missing" / "out.avi")
