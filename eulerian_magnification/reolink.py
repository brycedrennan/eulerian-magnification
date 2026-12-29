"""Discover cameras, human names, and exact RTSP URLs from Reolink NVRs and IP cameras."""

import json
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlsplit


@dataclass(frozen=True)
class ReolinkChannel:
    """Metadata and ready-to-use RTSP URLs for one Reolink camera channel."""

    channel: int  # 0-indexed API channel (RTSP uses channel + 1)
    name: str
    online: bool
    model: str
    codec: str  # "h264" or "h265"
    resolution: str
    fps: int
    rtsp_main: str
    rtsp_sub: str

    def public_dict(self, *, rtsp_enabled: bool = True) -> dict[str, Any]:
        """Safe summary for the UI without embedding any credentials."""
        return {
            "channel": self.channel,
            "channel_num": self.channel + 1,
            "name": self.name,
            "online": self.online,
            "model": self.model,
            "codec": self.codec,
            "resolution": self.resolution,
            "fps": self.fps,
            "rtsp_enabled": rtsp_enabled,
            "main_id": f"reolink:{self.channel}:main",
            "sub_id": f"reolink:{self.channel}:sub",
        }


def _as_dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevent 301/302 HTTP->HTTPS redirects from converting POST into bodyless GET."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(newurl, code, msg, headers, fp)


def _normalize_host(raw: str) -> tuple[list[str], str]:
    """Return `(candidate_base_urls, rtsp_host)` from an IP, hostname, or full web URL."""
    text = raw.strip()
    if not text:
        raise ValueError("Reolink host or IP is required")
    if "://" in text:
        parsed = urlsplit(text)
        host = parsed.hostname or ""
        if not host:
            raise ValueError(f"invalid Reolink address: {raw!r}")
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            raise ValueError(f"Reolink address must use http or https, got {scheme!r}")
        netloc = f"[{host}]" if ":" in host else host
        port_part = f":{parsed.port}" if parsed.port else ""
        other = "https" if scheme == "http" else "http"
        alt_port = port_part if parsed.port not in (None, 80, 443) else ""
        return [
            f"{scheme}://{netloc}{port_part}",
            f"{other}://{netloc}{alt_port}",
        ], netloc
    # Plain IP / host (optionally host:port).
    parsed = urlsplit(f"http://{text}")
    host = parsed.hostname or ""
    if not host:
        raise ValueError(f"invalid Reolink address: {raw!r}")
    netloc = f"[{host}]" if ":" in host else host
    port_part = f":{parsed.port}" if parsed.port else ""
    if parsed.port == 443:
        return [f"https://{netloc}{port_part}", f"http://{netloc}"], netloc
    alt_port = port_part if parsed.port not in (None, 80, 443) else ""
    return [f"http://{netloc}{port_part}", f"https://{netloc}{alt_port}"], netloc


def _post_cgi(
    base_url: str,
    payload: list[dict[str, Any]],
    *,
    cmd: str | None = None,
    token: str | None = None,
    timeout: float = 5.0,
) -> list[dict[str, Any]]:
    query: list[str] = []
    if cmd is not None:
        query.append(f"cmd={quote(cmd)}")
    if token is not None:
        query.append(f"token={quote(token)}")
    url = f"{base_url}/cgi-bin/api.cgi"
    if query:
        url = f"{url}?{'&'.join(query)}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    # LAN Reolink NVRs use self-signed certificates when HTTPS is enabled.
    handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
    if url.startswith("https://"):
        ctx = ssl._create_unverified_context()  # noqa: SLF001
        handlers.append(urllib.request.HTTPSHandler(context=ctx))
    opener = urllib.request.build_opener(*handlers)
    with opener.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not isinstance(body, list):
        raise OSError("unexpected response from Reolink device")
    return body


def _rtsp_url(
    rtsp_host: str,
    rtsp_port: int,
    username: str,
    password: str,
    channel: int,
    codec: str,
    stream: str,
) -> str:
    prefix = "h265" if stream == "main" and "265" in codec.lower() else "h264"
    ch = f"{channel + 1:02d}"
    user_enc = quote(username, safe="")
    pass_enc = quote(password, safe="")
    auth = f"{user_enc}:{pass_enc}@" if password else f"{user_enc}@"
    return f"rtsp://{auth}{rtsp_host}:{rtsp_port}/{prefix}Preview_{ch}_{stream}"


def discover_reolink_cameras(
    host: str,
    username: str = "admin",
    password: str = "",
    *,
    timeout: float = 5.0,
) -> tuple[list[ReolinkChannel], bool]:
    """Query a Reolink NVR or standalone camera and return `(channels, rtsp_enabled)`.

    Uses the standard Reolink HTTP/HTTPS JSON CGI API (`/cgi-bin/api.cgi`) with zero
    third-party dependencies. Automatically detects channel names, online state,
    resolution, FPS, H.264/H.265 codec, and RTSP port.
    """
    base_urls, rtsp_host = _normalize_host(host)
    user = username.strip() or "admin"
    login_payload = [
        {
            "cmd": "Login",
            "action": 0,
            "param": {"User": {"userName": user, "password": password}},
        }
    ]

    active_base: str | None = None
    token: str | None = None
    last_err: Exception | None = None
    for candidate in base_urls:
        try:
            resp = _post_cgi(
                candidate, login_payload, cmd="Login", token="null", timeout=timeout
            )
            entry = _as_dict(resp[0] if resp else None)
            if entry.get("code") == 0:
                tok = _as_dict(_as_dict(entry.get("value")).get("Token")).get("name")
                if tok:
                    active_base = candidate
                    token = str(tok)
                    break
            err_obj = _as_dict(entry.get("error"))
            raw_detail = str(err_obj.get("detail") or "")
            detail = raw_detail or "login rejected"
            rsp_code = err_obj.get("rspCode")
            is_auth_err = rsp_code == -7 or any(
                word in raw_detail.lower()
                for word in ("login", "password", "user", "auth", "credential")
            )
            if is_auth_err:
                raise PermissionError(f"Reolink login failed: {detail}")
            last_err = OSError(detail)
        except PermissionError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
            last_err = err

    if active_base is None or token is None:
        raise OSError(f"can't reach Reolink at {rtsp_host}: {last_err}")

    try:
        # Query channel status + network ports (RTSP port / enable) in one round trip.
        info_resp = _post_cgi(
            active_base,
            [
                {"cmd": "GetChannelstatus", "action": 0, "param": {}},
                {"cmd": "GetNetPort", "action": 0, "param": {}},
            ],
            token=token,
            timeout=timeout,
        )
        by_cmd = {
            item.get("cmd"): item
            for item in info_resp
            if isinstance(item, dict) and item.get("code") == 0
        }

        net_port = _as_dict(
            _as_dict(_as_dict(by_cmd.get("GetNetPort")).get("value")).get("NetPort")
        )
        rtsp_port = int(net_port.get("rtspPort") or 554)
        rtsp_enabled = (
            True if net_port.get("rtspEnable") is None else bool(net_port["rtspEnable"])
        )

        ch_val = _as_dict(_as_dict(by_cmd.get("GetChannelstatus")).get("value"))
        # Reolink NVRs return the channel list under "status" (some docs use "channelStatus").
        raw_list = ch_val.get("status") or ch_val.get("channelStatus") or []
        raw_channels = [item for item in raw_list if isinstance(item, dict)]

        # Fallback for standalone Reolink cameras or older NVRs without GetChannelstatus.
        if not raw_channels:
            fallback = _post_cgi(
                active_base,
                [
                    {"cmd": "GetDevInfo", "action": 0, "param": {}},
                    {"cmd": "GetOsd", "action": 0, "param": {"channel": 0}},
                ],
                token=token,
                timeout=timeout,
            )
            fb_cmd = {
                item.get("cmd"): item
                for item in fallback
                if isinstance(item, dict) and item.get("code") == 0
            }
            dev_info = _as_dict(
                _as_dict(_as_dict(fb_cmd.get("GetDevInfo")).get("value")).get("DevInfo")
            )
            ch_num = max(1, int(dev_info.get("channelNum") or 1))
            if ch_num > 1:
                raw_channels = [
                    {"channel": i, "online": 1, "name": "", "typeInfo": ""}
                    for i in range(ch_num)
                ]
            else:
                osd = _as_dict(
                    _as_dict(_as_dict(fb_cmd.get("GetOsd")).get("value")).get("Osd")
                )
                cam_name = (
                    _as_dict(osd.get("osdChannel")).get("name")
                    or dev_info.get("name")
                    or "Camera 1"
                )
                raw_channels = [
                    {
                        "channel": 0,
                        "online": 1,
                        "name": cam_name,
                        "typeInfo": dev_info.get("model", ""),
                    }
                ]

        # Batch-fetch encoding info (codec, resolution, fps) and OSD names for online channels.
        online_ids = [
            int(ch["channel"] if ch.get("channel") is not None else idx)
            for idx, ch in enumerate(raw_channels)
            if ch.get("online", 1)
        ]
        enc_by_ch: dict[int, dict[str, Any]] = {}
        osd_by_ch: dict[int, str] = {}
        if online_ids:
            # Keep CGI batches modest so 16/36-channel NVRs don't reject oversized payloads.
            for offset in range(0, len(online_ids), 8):
                batch: list[dict[str, Any]] = []
                for ch_id in online_ids[offset : offset + 8]:
                    batch.append(
                        {"cmd": "GetEnc", "action": 0, "param": {"channel": ch_id}}
                    )
                    batch.append(
                        {"cmd": "GetOsd", "action": 0, "param": {"channel": ch_id}}
                    )
                try:
                    batch_resp = _post_cgi(
                        active_base, batch, token=token, timeout=timeout
                    )
                    for req_item, item in zip(batch, batch_resp, strict=False):
                        if not isinstance(item, dict) or item.get("code") != 0:
                            continue
                        val = _as_dict(item.get("value"))
                        fallback_ch = int(req_item["param"]["channel"])
                        if item.get("cmd") == "GetEnc" and isinstance(
                            val.get("Enc"), dict
                        ):
                            enc = val["Enc"]
                            ch_i = int(
                                enc["channel"]
                                if enc.get("channel") is not None
                                else fallback_ch
                            )
                            enc_by_ch[ch_i] = enc
                        elif item.get("cmd") == "GetOsd" and isinstance(
                            val.get("Osd"), dict
                        ):
                            osd = val["Osd"]
                            ch_i = int(
                                osd["channel"]
                                if osd.get("channel") is not None
                                else fallback_ch
                            )
                            nm = str(
                                _as_dict(osd.get("osdChannel")).get("name") or ""
                            ).strip()
                            if nm:
                                osd_by_ch[ch_i] = nm
                except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                    pass

        channels: list[ReolinkChannel] = []
        for idx, raw_ch in enumerate(raw_channels):
            ch_id = int(raw_ch["channel"] if raw_ch.get("channel") is not None else idx)
            online = bool(raw_ch.get("online", 0))
            raw_name = str(raw_ch.get("name") or "").strip()
            model = str(raw_ch.get("typeInfo") or "").strip()
            # Skip completely empty/unconnected NVR slots (offline with no model or name).
            if not online and not model and not raw_name:
                continue
            name = osd_by_ch.get(ch_id) or raw_name or f"Channel {ch_id + 1}"
            main_stream = _as_dict(_as_dict(enc_by_ch.get(ch_id)).get("mainStream"))
            codec = str(main_stream.get("vType") or "h264").lower()
            size = str(main_stream.get("size") or "").replace("*", "×")
            if not size and main_stream.get("width") and main_stream.get("height"):
                size = f"{main_stream['width']}×{main_stream['height']}"
            fps = int(main_stream.get("frameRate") or 0)
            channels.append(
                ReolinkChannel(
                    channel=ch_id,
                    name=name,
                    online=online,
                    model=model,
                    codec=codec,
                    resolution=size,
                    fps=fps,
                    rtsp_main=_rtsp_url(
                        rtsp_host, rtsp_port, user, password, ch_id, codec, "main"
                    ),
                    rtsp_sub=_rtsp_url(
                        rtsp_host, rtsp_port, user, password, ch_id, "h264", "sub"
                    ),
                )
            )
        channels.sort(key=lambda c: (not c.online, c.channel))
        return channels, rtsp_enabled
    finally:
        try:
            _post_cgi(
                active_base,
                [{"cmd": "Logout", "action": 0, "param": {}}],
                cmd="Logout",
                token=token,
                timeout=2.0,
            )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass
