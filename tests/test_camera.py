import json
import threading
import time
import urllib.error
import urllib.request
from contextlib import suppress

import cv2
import numpy as np
import pytest

import eulerian_magnification as em


class FakeCamera:
    """30 fps camera on a fake clock. Never opens real hardware."""

    def __init__(
        self,
        frames=5000,
        opened=True,
        shape=(720, 1280, 3),
        backend="AVFOUNDATION",
        flicker_hz: float | tuple[float, ...] | None = None,
    ):
        self.left, self.opened, self.shape = frames, opened, shape
        self.now, self.released = 0.0, False
        self.backend = backend
        self.flicker_hz = flicker_hz
        self.props: dict[int, float] = {}
        self.frame_idx = 0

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
        val = 100
        if self.flicker_hz is not None:
            freqs = (
                (self.flicker_hz,)
                if isinstance(self.flicker_hz, int | float)
                else self.flicker_hz
            )
            wave = sum(np.sin(2 * np.pi * f * self.frame_idx / 30) for f in freqs)
            val = round(120 + (25 / len(freqs)) * wave)
        self.frame_idx += 1
        time.sleep(0.002)
        return True, np.full(self.shape, val, np.uint8)

    def release(self):
        self.released = True


def _http_json(url: str, body: dict | None = None, headers: dict | None = None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _read_first_jpeg(stream_url: str) -> np.ndarray:
    with urllib.request.urlopen(stream_url, timeout=5) as resp:
        buf = b""
        while len(buf) < 2_000_000:
            chunk = resp.read(4096)
            if not chunk:
                break
            buf += chunk
            start = buf.find(b"\xff\xd8")
            end = buf.find(b"\xff\xd9", start + 2) if start != -1 else -1
            if start != -1 and end != -1:
                jpg = np.frombuffer(buf[start : end + 2], np.uint8)
                decoded = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
                assert decoded is not None
                return decoded
    raise AssertionError("no JPEG frame received from /stream")


def _run_live(monkeypatch, camera: FakeCamera, *args, **kwargs):
    """Run magnify_camera in a background thread and wait until its HTTP URL is ready."""
    monkeypatch.setattr(cv2, "VideoCapture", lambda _index: camera)
    monkeypatch.setattr("time.perf_counter", lambda: camera.now)
    opened_urls: list[str] = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened_urls.append(url) or True)

    ready = threading.Event()
    url_holder: list[str] = []
    result: dict[str, object] = {}

    def on_ready(url: str) -> None:
        url_holder.append(url)
        ready.set()

    def worker() -> None:
        try:
            result["frames"] = em.magnify_camera(*args, on_ready=on_ready, **kwargs)
        except Exception as err:  # noqa: BLE001
            result["error"] = err
            ready.set()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    assert ready.wait(timeout=5)
    assert "error" not in result, result.get("error")
    return url_holder[0], thread, result, opened_urls


def _wait_for_frames(url: str, minimum: int = 20) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        _, st = _http_json(f"{url}api/state")
        if st["frames"] >= minimum and st["fps"]:
            return st
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {minimum} frames")


def test_live_ui_stream_controls_and_stop(monkeypatch):
    camera = FakeCamera(shape=(720, 1280, 3))
    url, thread, result, opened = _run_live(
        monkeypatch, camera, (0.5, 2.0), 5, "color", side_by_side=True
    )
    try:
        assert opened == [url]
        with urllib.request.urlopen(url, timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert "Eulerian Magnification" in html
        assert "/stream" in html

        st = _wait_for_frames(url, 20)
        assert st["mode"] == "color"
        assert st["side_by_side"] is True
        assert st["frame_size"] == [640, 360]

        frame = _read_first_jpeg(f"{url}stream")
        assert frame.shape == (360, 1280, 3)

        # Live preset switch + ROI + Nyquist warning + bad patch rejection.
        _, st = _http_json(f"{url}api/preset", {"name": "breathing"})
        assert (st["mode"], st["freq"], st["amplification"]) == (
            "motion",
            [0.15, 0.5],
            20,
        )

        _, st = _http_json(
            f"{url}api/config",
            {
                "region": [100, 60, 200, 120],
                "side_by_side": False,
                "stabilize": True,
                "levels": 3,
                "max_width": 480,
            },
        )
        assert st["region"] == [100, 60, 200, 120]
        assert st["stabilize"] is True
        assert st["levels"] == 3
        assert st["max_width"] == 480

        # Pulse preset enables face + skin + optical-flow pixel tracking; config can toggle them.
        _, st = _http_json(f"{url}api/preset", {"name": "pulse"})
        assert st["face_mask"] is True
        assert st["skin_only"] is True
        assert st["track_motion"] is True
        _, st = _http_json(
            f"{url}api/config",
            {
                "face_mask": False,
                "skin_only": False,
                "face_overlay": False,
                "track_motion": False,
            },
        )
        assert st["face_mask"] is False
        assert st["skin_only"] is False
        assert st["face_overlay"] is False
        assert st["track_motion"] is False

        # Vitals preset activates dual pulse + breathing, X-Ray heatmap, and split wipe cleanly.
        _, st = _http_json(f"{url}api/preset", {"name": "vitals"})
        assert st["vitals"] is True
        assert st["face_mask"] is True
        assert st["track_motion"] is True
        assert st["active_preset"] == "vitals"

        _, st = _http_json(f"{url}api/config", {"xray": True, "split_pos": 0.4})
        assert st["xray"] is True
        assert st["split_pos"] == pytest.approx(0.4)
        assert st["side_by_side"] is False
        _wait_for_frames(url, st["frames"] + 3)
        split_frame = _read_first_jpeg(f"{url}stream")
        assert split_frame.shape == (270, 480, 3)

        with pytest.raises(urllib.error.HTTPError, match="400"):
            _http_json(f"{url}api/config", {"split_pos": 1.5})

        _, st = _http_json(
            f"{url}api/config",
            {"xray": False, "split_pos": None, "vitals": False, "face_mask": False},
        )
        assert st["xray"] is False
        assert st["split_pos"] is None
        assert st["vitals"] is False

        # Native-resolution ROI zoom promotes a drawn region into a zoomed crop and clears cleanly.
        _, st = _http_json(
            f"{url}api/config", {"zoom_roi": True, "region": [120, 60, 160, 120]}
        )
        assert st["zoom_roi"] is True
        assert st["region"] is None
        _wait_for_frames(url, st["frames"] + 3)
        _, st = _http_json(f"{url}api/state")
        assert st["zoom_factor"] > 1.5
        _, st = _http_json(f"{url}api/config", {"region": None, "zoom_roi": False})
        _wait_for_frames(url, st["frames"] + 2)
        _, st = _http_json(f"{url}api/state")
        assert st["zoom_factor"] == pytest.approx(1.0)

        # Baby preset activates baby tracking + native zoom.
        _, st = _http_json(f"{url}api/preset", {"name": "baby-breathing"})
        assert st["baby_track"] is True
        assert st["zoom_roi"] is True
        _, st = _http_json(f"{url}api/config", {"baby_track": False, "zoom_roi": False})

        # High frequency above Nyquist produces a warning instead of crashing.
        _http_json(f"{url}api/config", {"freq": [1.0, 20.0]})
        time.sleep(0.05)
        _, st = _http_json(f"{url}api/state")
        assert st["warning"] and "below half the camera rate" in st["warning"]

        # Invalid config returns HTTP 400 cleanly.
        with pytest.raises(urllib.error.HTTPError, match="400"):
            _http_json(f"{url}api/config", {"freq": [5.0, 1.0]})

        # Cross-origin POST is rejected with 403.
        with pytest.raises(urllib.error.HTTPError, match="403"):
            _http_json(
                f"{url}api/stop",
                {},
                headers={"Origin": "https://evil.example"},
            )
    finally:
        with suppress(Exception):
            _http_json(f"{url}api/stop", {})
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert camera.released
    assert isinstance(result.get("frames"), int) and result["frames"] >= 20


def test_live_detect_frequencies(monkeypatch):
    camera = FakeCamera(shape=(128, 128, 3), flicker_hz=1.5)
    url, thread, _, _ = _run_live(
        monkeypatch, camera, (0.4, 4.0), mode="color", open_browser=False
    )
    try:
        _wait_for_frames(url, 90)
        _, payload = _http_json(f"{url}api/detect", {})
        assert payload["peaks"]
        assert payload["peaks"][0]["hz"] == pytest.approx(1.5, abs=0.1)

        # Spectrogram + live waveform endpoint returns columns and filtered time-series samples.
        _, spec = _http_json(f"{url}api/spectrum")
        assert spec["seq"] >= 1
        assert spec["wave_seq"] >= 20
        assert spec["columns"]
        assert len(spec["columns"][-1]) == spec["bins"]
        assert len(spec["waveform"]) >= 20
        assert spec["waveform"][-1]["t"] > spec["waveform"][0]["t"]
        # Waveform clearly oscillates (non-zero peak amplitude on the 1.5 Hz signal).
        assert max(abs(s["v"][0]) for s in spec["waveform"][-30:]) > 1.0
        assert spec["locked_hz"] == pytest.approx(1.5, abs=0.15)

        _, inc = _http_json(
            f"{url}api/spectrum?since={spec['seq']}&wave_since={spec['wave_seq']}"
        )
        assert inc["seq"] >= spec["seq"]
        assert inc["wave_seq"] >= spec["wave_seq"]
        assert len(inc["columns"]) < len(spec["columns"]) or len(spec["columns"]) == 1

        # Auto-tune honed the frequency band tightly around 1.5 Hz.
        _, st = _http_json(f"{url}api/state")
        assert st["auto_tune"] is True
        assert st["denoise"] is True
        assert st["freq"][0] < 1.5 < st["freq"][1]
        assert st["freq"][1] - st["freq"][0] < 1.0

        # Manually setting freq disables auto_tune so the UI doesn't fight the user.
        _, st = _http_json(f"{url}api/config", {"freq": [0.5, 3.0], "denoise": False})
        assert st["auto_tune"] is False
        assert st["denoise"] is False
        assert st["freq"] == [0.5, 3.0]
    finally:
        with suppress(Exception):
            _http_json(f"{url}api/stop", {})
        thread.join(timeout=5)


def test_live_multiband_auto_tune_and_manual_bands(monkeypatch):
    camera = FakeCamera(shape=(128, 128, 3), flicker_hz=(0.9, 3.2))
    url, thread, _, _ = _run_live(
        monkeypatch, camera, (0.4, 4.0), mode="color", open_browser=False
    )
    try:
        _wait_for_frames(url, 110)
        _, st = _http_json(f"{url}api/state")
        assert len(st["locked_peaks"]) == 2
        assert st["locked_peaks"][0] == pytest.approx(0.9, abs=0.15)
        assert st["locked_peaks"][1] == pytest.approx(3.2, abs=0.15)
        assert len(st["bands"]) == 2
        assert st["bands"][0][0] < 0.9 < st["bands"][0][1]
        assert st["bands"][1][0] < 3.2 < st["bands"][1][1]
        # Dead space around 2.0 Hz between the two bands is NOT passed!
        assert st["bands"][0][1] < 2.0 < st["bands"][1][0]

        # Manual multi-band override + max_bands update.
        _, st = _http_json(
            f"{url}api/config",
            {"bands": [[0.2, 0.4], [1.0, 1.4]], "max_bands": 2},
        )
        assert st["bands"] == [[0.2, 0.4], [1.0, 1.4]]
        assert st["max_bands"] == 2
        assert st["auto_tune"] is False
    finally:
        with suppress(Exception):
            _http_json(f"{url}api/stop", {})
        thread.join(timeout=5)


def test_portrait_camera_scales_by_longest_side(monkeypatch):
    camera = FakeCamera(shape=(1280, 720, 3))
    url, thread, _, _ = _run_live(
        monkeypatch, camera, (0.5, 2.0), mode="color", open_browser=False
    )
    try:
        st = _wait_for_frames(url, 15)
        assert st["frame_size"] == [360, 640]
        frame = _read_first_jpeg(f"{url}stream")
        assert frame.shape == (640, 360, 3)
    finally:
        with suppress(Exception):
            _http_json(f"{url}api/stop", {})
        thread.join(timeout=5)


@pytest.mark.parametrize(
    ("backend", "expected_ae"),
    [("V4L2", 1.0), ("DSHOW", 0.25), ("AVFOUNDATION", 0.0)],
)
def test_locks_exposure_and_wb_after_warmup(monkeypatch, backend, expected_ae):
    camera = FakeCamera(shape=(128, 128, 3), backend=backend)
    url, thread, _, _ = _run_live(
        monkeypatch, camera, (0.5, 2.0), mode="color", open_browser=False
    )
    try:
        _wait_for_frames(url, 15)
        assert camera.props[cv2.CAP_PROP_AUTO_EXPOSURE] == expected_ae
        assert camera.props[cv2.CAP_PROP_AUTO_WB] == 0.0
    finally:
        with suppress(Exception):
            _http_json(f"{url}api/stop", {})
        thread.join(timeout=5)


def test_camera_output_and_max_width(tmp_path, monkeypatch):
    real_capture = cv2.VideoCapture
    out = tmp_path / "live.avi"
    camera = FakeCamera(shape=(720, 1280, 3))
    url, thread, _, _ = _run_live(
        monkeypatch,
        camera,
        (0.5, 2.0),
        mode="color",
        output=out,
        max_width=320,
        open_browser=False,
    )
    try:
        _wait_for_frames(url, 25)
    finally:
        with suppress(Exception):
            _http_json(f"{url}api/stop", {})
        thread.join(timeout=5)

    monkeypatch.setattr(cv2, "VideoCapture", real_capture)
    _, frames = em.read_video(out)
    frames = list(frames)
    assert len(frames) >= 10
    assert frames[0].shape == (180, 320, 3)


@pytest.mark.parametrize("freq", [(3, 1), (-1, -2), (0, 1)])
def test_bad_band_is_rejected_before_opening_the_camera(monkeypatch, freq):
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: pytest.fail("camera opened"))
    with pytest.raises(ValueError, match="need 0 < freq_min < freq_max, got"):
        em.magnify_camera(freq)


def test_pick_default_camera_prefers_builtin_over_iphone():
    from eulerian_magnification.camera import _pick_default_camera

    devices = [
        (0, "Bryce's iPhone 17 Camera", "AVCaptureDeviceTypeContinuityCamera"),
        (1, "FaceTime HD Camera", "AVCaptureDeviceTypeBuiltInWideAngleCamera"),
    ]
    assert _pick_default_camera(devices) == 1
    assert (
        _pick_default_camera(
            [
                (
                    0,
                    "iPhone Desk View Camera",
                    "AVCaptureDeviceTypeBuiltInWideAngleCamera",
                ),
                (1, "FaceTime HD Camera", "AVCaptureDeviceTypeBuiltInWideAngleCamera"),
            ]
        )
        == 1
    )
    assert _pick_default_camera([]) == 0


def test_camera_validation_and_disconnect(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="max_width must be positive"):
        em.magnify_camera((0.5, 2), max_width=0)
    with pytest.raises(ValueError, match="port must be"):
        em.magnify_camera((0.5, 2), port=70000)
    with pytest.raises(OSError, match="can't write video"):
        em.magnify_camera((0.5, 2), output=tmp_path / "missing" / "out.avi")

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: FakeCamera(opened=False))
    with pytest.raises(OSError, match="can't open camera 3"):
        em.magnify_camera((0.5, 2), camera=3, open_browser=False)

    dying = FakeCamera(frames=5, shape=(64, 64, 3))
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: dying)
    monkeypatch.setattr("time.perf_counter", lambda: dying.now)
    with pytest.raises(OSError, match="stopped sending video"):
        em.magnify_camera((0.5, 2), open_browser=False)
    assert dying.released


def test_rtsp_stream_url_redacts_credentials_and_reconnects(monkeypatch):
    from eulerian_magnification.camera import _redact_source

    secret_url = "rtsp://admin:SuperSecret123@192.168.1.50:554/h264Preview_01_main"
    redacted = _redact_source(secret_url)
    assert "SuperSecret123" not in redacted
    assert "admin" not in redacted
    assert redacted == "rtsp://***@192.168.1.50:554/h264Preview_01_main"

    # Unreachable stream error must also redact password.
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: FakeCamera(opened=False))
    with pytest.raises(
        OSError, match=r"can't open stream rtsp://\*\*\*@192\.168\.1\.50"
    ):
        em.magnify_camera((0.4, 3.0), camera=secret_url, open_browser=False)

    # Stream drops after 15 frames and auto-reconnects seamlessly.
    monkeypatch.setattr("eulerian_magnification.camera._RECONNECT_DELAYS", (0.01, 0.01))
    opened_sources: list[object] = []
    caps = [
        FakeCamera(frames=15, shape=(128, 128, 3)),
        FakeCamera(frames=500, shape=(128, 128, 3)),
    ]
    clock = [0.0]

    def open_cap(src):
        opened_sources.append(src)
        return caps.pop(0) if caps else FakeCamera(opened=False)

    monkeypatch.setattr(cv2, "VideoCapture", open_cap)
    monkeypatch.setattr(
        "time.perf_counter",
        lambda: (clock.__setitem__(0, clock[0] + 1 / 30), clock[0])[1],
    )
    monkeypatch.setattr("webbrowser.open", lambda _url: True)

    ready = threading.Event()
    url_holder: list[str] = []

    def worker() -> None:
        em.magnify_camera(
            (0.4, 3.0),
            camera=secret_url,
            preset="baby-breathing",
            open_browser=False,
            on_ready=lambda u: (url_holder.append(u), ready.set()),
        )

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    assert ready.wait(timeout=5)
    url = url_holder[0]
    try:
        # Wait past the drop at frame 15 to verify automatic reconnect.
        st = _wait_for_frames(url, 30)
        assert st["camera"] == redacted
        assert "SuperSecret123" not in json.dumps(st)
        assert st["active_preset"] == "baby-breathing"
        assert len(opened_sources) == 2
        assert opened_sources == [secret_url, secret_url]
    finally:
        with suppress(Exception):
            _http_json(f"{url}api/stop", {})
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_idle_startup_reolink_discovery_connect_and_disconnect(monkeypatch):
    from eulerian_magnification.reolink import ReolinkChannel

    opened_sources: list[object] = []
    cam = FakeCamera(frames=500, shape=(128, 128, 3))

    def fake_capture(src):
        opened_sources.append(src)
        return cam

    monkeypatch.setattr(cv2, "VideoCapture", fake_capture)
    monkeypatch.setattr("time.perf_counter", lambda: cam.now)
    monkeypatch.setattr("webbrowser.open", lambda _url: True)

    secret_rtsp = "rtsp://admin:TopSecret@192.168.61.23:554/h265Preview_01_main"
    monkeypatch.setattr(
        "eulerian_magnification.camera.discover_reolink_cameras",
        lambda host, user, pw: (
            [
                ReolinkChannel(
                    channel=0,
                    name="Nursery",
                    online=True,
                    model="RLC-810A",
                    codec="h265",
                    resolution="3840×2160",
                    fps=20,
                    rtsp_main=secret_rtsp,
                    rtsp_sub="rtsp://admin:TopSecret@192.168.61.23:554/h264Preview_01_sub",
                )
            ],
            True,
        ),
    )

    ready = threading.Event()
    url_holder: list[str] = []

    def worker() -> None:
        em.magnify_camera(
            (0.4, 3.0),
            auto_start=False,
            open_browser=False,
            on_ready=lambda u: (url_holder.append(u), ready.set()),
        )

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    assert ready.wait(timeout=5)
    url = url_holder[0]
    try:
        # Idle startup never touches VideoCapture until user picks a camera.
        _, st = _http_json(f"{url}api/state")
        assert st["camera"] is None
        assert st["camera_active"] is False
        assert opened_sources == []

        # Reolink discovery returns human camera names with zero passwords.
        _, disc = _http_json(
            f"{url}api/reolink/discover",
            {"host": "192.168.61.23", "username": "admin", "password": "TopSecret"},
        )
        assert disc["rtsp_enabled"] is True
        assert disc["channels"][0]["name"] == "Nursery"
        assert "TopSecret" not in json.dumps(disc)

        # Selecting the opaque Reolink ID connects to the real RTSP URL cleanly.
        _, st = _http_json(
            f"{url}api/config", {"camera": disc["channels"][0]["main_id"]}
        )
        assert st["camera_active"] is True
        assert st["camera_label"] == "Nursery (Main)"
        assert "TopSecret" not in json.dumps(st)
        _wait_for_frames(url, 20)
        assert opened_sources == [secret_rtsp]

        # Disconnecting releases the camera cleanly and returns to idle.
        _, st = _http_json(f"{url}api/config", {"camera": None})
        assert st["camera"] is None
        assert st["camera_active"] is False
        deadline = time.monotonic() + 2
        while not cam.released and time.monotonic() < deadline:
            time.sleep(0.02)
        assert cam.released
    finally:
        with suppress(Exception):
            _http_json(f"{url}api/stop", {})
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_redact_source_handles_invalid_ports_special_passwords_and_query_secrets():
    from eulerian_magnification.camera import _redact_source

    assert _redact_source(0) == "0"
    assert (
        _redact_source("rtsp://admin:p#ss?word@192.168.1.10:554/h264Preview_01_main")
        == "rtsp://***@192.168.1.10:554/h264Preview_01_main"
    )
    assert (
        _redact_source("rtsp://admin:secret@192.168.1.10:badport/stream")
        == "rtsp://***@192.168.1.10:badport/stream"
    )
    assert (
        _redact_source(
            "http://192.168.1.10/flv?port=1935&user=admin&password=secret&token=abc"
        )
        == "http://192.168.1.10/flv?port=1935&user=***&password=***&token=***"
    )
    assert (
        _redact_source("http://192.168.1.10?user=admin&password=secret&token=abc")
        == "http://192.168.1.10?user=***&password=***&token=***"
    )

    from eulerian_magnification.camera import _is_local_origin

    assert _is_local_origin("http://127.0.0.1", 80) is True
    assert _is_local_origin("http://localhost:8080", 8080) is True
    assert _is_local_origin("http://127.0.0.1:99999", 8080) is False


def test_security_headers_and_live_mode_state_invariants(monkeypatch):
    camera = FakeCamera(shape=(720, 1280, 3))
    url, thread, _, _ = _run_live(
        monkeypatch, camera, (0.4, 3.0), mode="motion", open_browser=False
    )
    try:
        _wait_for_frames(url, 20)

        # DNS rebinding Host header is rejected with 403 on GET and POST.
        with pytest.raises(urllib.error.HTTPError, match="403"):
            _http_json(f"{url}api/state", headers={"Host": "evil.example:9999"})
        # Cross-port localhost Origin is rejected with 403.
        with pytest.raises(urllib.error.HTTPError, match="403"):
            _http_json(
                f"{url}api/config",
                {"paused": True},
                headers={"Origin": "http://localhost:3000"},
            )
        # Cross-site Sec-Fetch-Site is rejected with 403 even on GET.
        with pytest.raises(urllib.error.HTTPError, match="403"):
            _http_json(f"{url}api/state", headers={"Sec-Fetch-Site": "cross-site"})

        # Baby Monitor + resolution switch (640p -> 480p) never crashes _run().
        _, st = _http_json(f"{url}api/preset", {"name": "baby-breathing"})
        assert st["baby_track"] is True
        _wait_for_frames(url, st["frames"] + 25)
        _, st = _http_json(f"{url}api/config", {"max_width": 480})
        _wait_for_frames(url, st["frames"] + 10)

        # Dragging an ROI during baby_track disables baby_track and accepts the region/zoom.
        _, st = _http_json(
            f"{url}api/config", {"region": [40, 40, 120, 90], "zoom_roi": False}
        )
        assert st["baby_track"] is False
        assert st["region"] == [40, 40, 120, 90]

        # Vitals -> Baby disables vitals cleanly.
        _, st = _http_json(f"{url}api/preset", {"name": "vitals"})
        assert st["vitals"] is True
        _, st = _http_json(f"{url}api/config", {"baby_track": True})
        assert st["vitals"] is False

        # Pausing then stopping and reconnecting unpauses cleanly and resumes streaming.
        _, st = _http_json(f"{url}api/config", {"paused": True})
        assert st["paused"] is True
        _, st = _http_json(f"{url}api/config", {"camera": None})
        assert st["paused"] is False
        assert st["camera_active"] is False
        _, st = _http_json(f"{url}api/config", {"camera": 0})
        assert st["paused"] is False
        _wait_for_frames(url, st["frames"] + 15)

        # /stream closes cleanly when an active camera stops (no idle thread leak).
        with urllib.request.urlopen(f"{url}stream", timeout=5) as resp:
            chunk = resp.read(256)
            assert b"--frame" in chunk
            _http_json(f"{url}api/config", {"camera": None})
            # Server exits the stream loop once _jpeg transitions to None.
            rest = resp.read()
            assert isinstance(rest, bytes)
    finally:
        with suppress(Exception):
            _http_json(f"{url}api/stop", {})
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_autotune_unlocks_when_signal_disappears_and_empty_frame_does_not_hang(
    monkeypatch,
):
    from eulerian_magnification.camera import _CameraSession, _LiveConfig

    # 1. Auto-tune unlocks after 4 weak ticks even when find_peaks returns no in-range peak.
    sess = _CameraSession(
        None, _LiveConfig(freq=(0.8, 2.0), amplification=20.0, mode="motion")
    )
    sess._locked_hz = 1.2
    sess._locked_peaks = [1.2]
    t0 = 10.0
    for i in range(40):
        sess._history.append(np.full((32, 32), 100, dtype=np.uint8))
        sess._history_times.append(t0 + i / 30.0)
    for step in range(4):
        sess._update_spectrum(t0 + 2.0 + step * 0.5)
    assert sess._locked_hz is None
    assert sess._locked_peaks == []

    # 2. A capture returning (True, None) fails cleanly instead of hanging magnify_camera.
    class _NoneFrameCam(FakeCamera):
        def read(self):
            return True, None

    cam = _NoneFrameCam(frames=5)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _i: cam)
    monkeypatch.setattr("webbrowser.open", lambda _u: True)
    with pytest.raises(OSError, match="stopped sending video"):
        em.magnify_camera((0.4, 3.0), camera=0, open_browser=False)
