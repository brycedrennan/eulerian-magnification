"""Localhost HTTP/MJPEG server and request-origin guards for live camera magnification."""

from __future__ import annotations

import json
import threading
from contextlib import suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from importlib import resources
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

_MAX_JSON_BODY = 65_536


class _LiveSession(Protocol):
    @property
    def stopped(self) -> bool: ...
    @property
    def camera_active(self) -> bool: ...
    def state(self) -> dict[str, Any]: ...
    def spectrum(self, since: int = 0, wave_since: int = 0) -> dict[str, Any]: ...
    def next_jpeg(
        self, last_seq: int, timeout: float = 1.0
    ) -> tuple[int, bytes | None]: ...
    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]: ...
    def apply_preset(self, name: str) -> dict[str, Any]: ...
    def detect_frequencies(self) -> list[dict[str, float]]: ...
    def discover_reolink(
        self, host: str, username: str = "admin", password: str = ""
    ) -> dict[str, Any]: ...
    def set_recording(self, enabled: bool) -> dict[str, Any]: ...
    def stop(self) -> None: ...


def _load_ui_html() -> bytes:
    return (
        resources.files("eulerian_magnification")
        .joinpath("camera_ui.html")
        .read_bytes()
    )


def _is_valid_host(host: str | None, port: int) -> bool:
    """Reject DNS-rebinding requests whose Host header isn't this local server."""
    if not host:
        return True
    low = host.strip().lower()
    allowed = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
    if port == 80:
        allowed |= {"127.0.0.1", "localhost", "[::1]"}
    return low in allowed


def _is_local_origin(origin: str | None, port: int) -> bool:
    if not origin:
        return True
    parsed = urlparse(origin)
    try:
        origin_port = parsed.port if parsed.port is not None else 80
    except ValueError:
        return False
    return (
        parsed.scheme == "http"
        and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        and origin_port == port
    )


def _make_handler(session: _LiveSession) -> type[BaseHTTPRequestHandler]:
    html_bytes = _load_ui_html()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _server_port(self) -> int:
            return int(getattr(self.server, "server_port", 0))

        def _check_request_origin(self, *, require_origin: bool = False) -> bool:
            port = self._server_port()
            if not _is_valid_host(self.headers.get("Host"), port):
                self._send_json({"error": "forbidden host"}, HTTPStatus.FORBIDDEN)
                return False
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                self._send_json(
                    {"error": "forbidden cross-site request"}, HTTPStatus.FORBIDDEN
                )
                return False
            if require_origin and not _is_local_origin(
                self.headers.get("Origin"), port
            ):
                self._send_json({"error": "forbidden origin"}, HTTPStatus.FORBIDDEN)
                return False
            return True

        def _send_json(
            self, payload: dict[str, Any], status: int = HTTPStatus.OK
        ) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            with suppress(BrokenPipeError, ConnectionResetError):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > _MAX_JSON_BODY:
                raise ValueError(f"request body too large (max {_MAX_JSON_BODY} bytes)")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise TypeError("expected a JSON object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_request_origin():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/":
                with suppress(BrokenPipeError, ConnectionResetError):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
            elif path == "/api/state":
                self._send_json(session.state())
            elif path == "/api/spectrum":
                qs = parse_qs(parsed.query)
                try:
                    since = int(qs.get("since", ["0"])[0])
                    wave_since = int(qs.get("wave_since", ["0"])[0])
                except ValueError:
                    self._send_json(
                        {"error": "since and wave_since must be integers"},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                self._send_json(session.spectrum(since=since, wave_since=wave_since))
            elif path == "/stream":
                seq = -1
                sent_frame = False
                try:
                    self.send_response(HTTPStatus.OK)
                    self.send_header(
                        "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                    )
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    while not session.stopped:
                        seq, jpeg = session.next_jpeg(seq, timeout=1.0)
                        if jpeg is None:
                            if sent_frame or not session.camera_active:
                                return
                            continue
                        header = (
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpeg)).encode("ascii")
                            + b"\r\n\r\n"
                        )
                        self.wfile.write(header + jpeg + b"\r\n")
                        self.wfile.flush()
                        sent_frame = True
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            else:
                with suppress(BrokenPipeError, ConnectionResetError):
                    self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_request_origin(require_origin=True):
                return
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/config":
                    self._send_json(session.update_config(body))
                elif path == "/api/preset":
                    self._send_json(session.apply_preset(str(body.get("name", ""))))
                elif path == "/api/detect":
                    self._send_json({"peaks": session.detect_frequencies()})
                elif path == "/api/reolink/discover":
                    raw_host = body.get("host")
                    raw_user = body.get("username")
                    raw_pass = body.get("password")
                    self._send_json(
                        session.discover_reolink(
                            raw_host if isinstance(raw_host, str) else "",
                            raw_user if isinstance(raw_user, str) else "admin",
                            raw_pass if isinstance(raw_pass, str) else "",
                        )
                    )
                elif path == "/api/record":
                    self._send_json(session.set_recording(bool(body.get("recording"))))
                elif path == "/api/stop":
                    try:
                        self._send_json({"stopped": True})
                    finally:
                        threading.Thread(target=session.stop, daemon=True).start()
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except (
                ValueError,
                TypeError,
                KeyError,
                PermissionError,
                OSError,
                json.JSONDecodeError,
            ) as error:
                self._send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    return Handler
