import json
from typing import Any

import pytest

from eulerian_magnification.reolink import discover_reolink_cameras


def test_discover_reolink_nvr_channels_names_codecs_and_url_encoding(monkeypatch):
    calls: list[tuple[str, list[dict[str, Any]]]] = []

    def fake_post(base_url, payload, *, cmd=None, token=None, timeout=5.0):
        calls.append((base_url, payload))
        cmds = [p["cmd"] for p in payload]
        if cmds == ["Login"]:
            assert payload[0]["param"]["User"] == {
                "userName": "admin",
                "password": "p@ss#word!",
            }
            return [{"cmd": "Login", "code": 0, "value": {"Token": {"name": "tok123"}}}]
        if cmds == ["GetChannelstatus", "GetNetPort"]:
            return [
                {
                    "cmd": "GetChannelstatus",
                    "code": 0,
                    "value": {
                        "count": 4,
                        "status": [
                            {
                                "channel": 0,
                                "online": 1,
                                "name": "Nursery",
                                "typeInfo": "RLC-810A",
                            },
                            {
                                "channel": 1,
                                "online": 1,
                                "name": "Front Door",
                                "typeInfo": "RLC-510A",
                            },
                            {
                                "channel": 2,
                                "online": 0,
                                "name": "Garage",
                                "typeInfo": "",
                            },
                            {
                                "channel": 3,
                                "online": 0,
                                "name": "",
                                "typeInfo": "",
                            },
                        ],
                    },
                },
                {
                    "cmd": "GetNetPort",
                    "code": 0,
                    "value": {"NetPort": {"rtspPort": 554, "rtspEnable": 1}},
                },
            ]
        if "GetEnc" in cmds:
            return [
                {
                    "cmd": "GetEnc",
                    "code": 0,
                    "value": {
                        "Enc": {
                            "channel": 0,
                            "mainStream": {
                                "vType": "h265",
                                "size": "3840*2160",
                                "frameRate": 20,
                            },
                        }
                    },
                },
                {
                    "cmd": "GetEnc",
                    "code": 0,
                    "value": {
                        "Enc": {
                            "channel": 1,
                            "mainStream": {
                                "vType": "h264",
                                "size": "2560*1920",
                                "frameRate": 25,
                            },
                        }
                    },
                },
            ]
        if cmds == ["Logout"]:
            return [{"cmd": "Logout", "code": 0}]
        raise AssertionError(f"unexpected commands: {cmds}")

    monkeypatch.setattr("eulerian_magnification.reolink._post_cgi", fake_post)

    # Accepts full web URL like http://192.168.61.23/#/quality cleanly!
    channels, rtsp_enabled = discover_reolink_cameras(
        "http://192.168.61.23/#/quality", "admin", "p@ss#word!"
    )
    assert rtsp_enabled is True
    assert [c.name for c in channels] == ["Nursery", "Front Door", "Garage"]
    assert channels[0].codec == "h265"
    assert channels[0].resolution == "3840×2160"
    assert channels[0].fps == 20
    assert (
        channels[0].rtsp_main
        == "rtsp://admin:p%40ss%23word%21@192.168.61.23:554/h265Preview_01_main"
    )
    assert (
        channels[1].rtsp_main
        == "rtsp://admin:p%40ss%23word%21@192.168.61.23:554/h264Preview_02_main"
    )
    # Public dict never exposes credentials!
    pub = channels[0].public_dict(rtsp_enabled=rtsp_enabled)
    assert "p@ss" not in json.dumps(pub)
    assert pub["main_id"] == "reolink:0:main"
    # Logout was called cleanly.
    assert calls[-1][1][0]["cmd"] == "Logout"


def test_discover_reolink_handles_bad_login_and_standalone_camera(monkeypatch):
    monkeypatch.setattr(
        "eulerian_magnification.reolink._post_cgi",
        lambda *_a, **_kw: [
            {"cmd": "Login", "code": 1, "error": {"detail": "login failed"}}
        ],
    )
    with pytest.raises(PermissionError, match="Reolink login failed"):
        discover_reolink_cameras("192.168.61.23", "admin", "wrong")

    with pytest.raises(ValueError, match="host or IP is required"):
        discover_reolink_cameras("   ")


def test_reolink_custom_port_https_fallback_null_fields_and_missing_enc_channel(
    monkeypatch,
):
    from eulerian_magnification.reolink import _normalize_host

    urls, rtsp_host = _normalize_host("192.168.1.23:8443")
    assert rtsp_host == "192.168.1.23"
    assert urls == ["http://192.168.1.23:8443", "https://192.168.1.23:8443"]

    def fake_post(base_url, payload, *, cmd=None, token=None, timeout=5.0):
        cmds = [p["cmd"] for p in payload]
        if cmds == ["Login"]:
            # Simulate HTTP failing with a non-auth protocol error, then HTTPS succeeding.
            if base_url.startswith("http://"):
                return [
                    {
                        "cmd": "Login",
                        "code": 1,
                        "error": {"detail": "param error", "rspCode": -4},
                    }
                ]
            return [{"cmd": "Login", "code": 0, "value": {"Token": {"name": "t"}}}]
        if cmds == ["GetChannelstatus", "GetNetPort"]:
            return [
                {
                    "cmd": "GetChannelstatus",
                    "code": 0,
                    "value": {
                        "status": [
                            {"channel": 0, "online": 1, "name": "Cam A"},
                            {"channel": 1, "online": 1, "name": "Cam B"},
                        ]
                    },
                },
                {"cmd": "GetNetPort", "code": 0, "value": None},  # null value!
            ]
        if "GetEnc" in cmds:
            # Omit inner "channel" keys & include null osdChannel to test fallback pairing.
            return [
                {
                    "cmd": "GetEnc",
                    "code": 0,
                    "value": {
                        "Enc": {"mainStream": {"vType": "h264", "frameRate": 20}}
                    },
                },
                {"cmd": "GetOsd", "code": 0, "value": {"Osd": {"osdChannel": None}}},
                {
                    "cmd": "GetEnc",
                    "code": 0,
                    "value": {
                        "Enc": {"mainStream": {"vType": "h265", "frameRate": 15}}
                    },
                },
                {
                    "cmd": "GetOsd",
                    "code": 0,
                    "value": {"Osd": {"osdChannel": {"name": "Nursery"}}},
                },
            ]
        return [{"cmd": "Logout", "code": 0}]

    monkeypatch.setattr("eulerian_magnification.reolink._post_cgi", fake_post)
    channels, rtsp_enabled = discover_reolink_cameras(
        "192.168.1.23:8443", "admin", "pw"
    )
    assert rtsp_enabled is True
    assert [(c.channel, c.name, c.codec, c.fps) for c in channels] == [
        (0, "Cam A", "h264", 20),
        (1, "Nursery", "h265", 15),
    ]
