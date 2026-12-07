"""HEVC 4:2:0 requests must reach the wire and match the received SPS."""
from __future__ import annotations

import os
import re
import sys
import threading
import types

import pytest

from isharescreen import cli
from isharescreen.proxy.media.hevc_rps import parse_sps_format
from isharescreen.proxy.media.hwcaps import _HEVC420_SAMPLE, _HEVC444_SAMPLE
from isharescreen.proxy.protocol import offers
from isharescreen.proxy.session import SessionConfig, _hevc_decoder_chroma


def _fields(blob):
    """Read protobuf wire values, retaining repeated codec-bank fields."""
    result = {}
    pos = 0
    while pos < len(blob):
        tag, pos = offers._read_varint(blob, pos)
        value, pos = offers._read_varint(blob, pos)
        if tag & 7 == 2:
            length = value
            value = blob[pos:pos + length]
            pos += length
        else:
            assert tag & 7 == 0
        result.setdefault(tag >> 3, []).append(value)
    return result


def _settings():
    blob = offers._build_mediablob(7, session_id=1, timestamp=1)
    return _fields(_fields(blob)[5][0])


def _sps(sample):
    return next(n for n in re.split(b"\x00\x00\x00?\x01", sample)
                if n and (n[0] >> 1) & 63 == 33)


@pytest.mark.parametrize("codec, chroma, mask, banks", [
    ("hevc", "420", 3, [100]),
    ("hevc", "auto", 63, [100]),
    ("both", "auto", 63, [123, 100]),
    ("both", "420", 3, [123, 100]),
    ("avc", "420", 63, [123]),
])
def test_offer_limits_pixel_formats_without_changing_codec_banks(
        monkeypatch, codec, chroma, mask, banks):
    monkeypatch.setenv("ISS_VIDEO_CODEC", codec)
    monkeypatch.setenv("ISS_HEVC_CHROMA", chroma)
    monkeypatch.setenv("ISS_TILES_PER_FRAME", "4")
    settings = _settings()
    assert settings[8] == [mask]
    assert [_fields(bank)[1][0] for bank in settings[3]] == banks
    assert settings[9] == [1]  # SDR only
    assert settings[6] == [4]  # chroma selection does not alter tiling


@pytest.mark.parametrize("flag, env, expected_mask", [
    (None, None, 63),
    ("420", None, 3),
    (None, "420", 3),
    ("auto", "420", 63),
])
@pytest.mark.parametrize("headless", [False, True])
def test_cli_chroma_reaches_offer(monkeypatch, flag, env, expected_mask, headless):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("ISS_HEVC_CHROMA", raising=False)
    if env:
        monkeypatch.setenv("ISS_HEVC_CHROMA", env)
    monkeypatch.setattr(cli, "_setup_logging", lambda args: None)
    monkeypatch.setattr(cli.signal, "signal", lambda *args: None)
    # main installs a thread handler; restore it after the test.
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    config = SessionConfig(host="example.invalid", username="user", password="unused")
    monkeypatch.setattr(cli, "_build_session_config", lambda args: config)
    masks = []

    def run(config, *args, **kwargs):
        masks.append(_settings()[8][0])
        return 0

    monkeypatch.setattr(cli, "_run_smoke", run)
    monkeypatch.setitem(sys.modules, "isharescreen.frontend.desktop.app",
                        types.SimpleNamespace(run=run))
    argv = ["--frontend", "desktop", "--codec", "hevc"]
    if flag:
        argv += ["--hevc-chroma", flag]
    if headless:
        argv.append("--headless")
    assert cli.main(argv) == 0
    assert masks == [expected_mask]


@pytest.mark.parametrize("sample, chroma", [
    (_HEVC420_SAMPLE, "420"), (_HEVC444_SAMPLE, "444"),
])
def test_select_chroma_from_real_sps(monkeypatch, sample, chroma):
    monkeypatch.setenv("ISS_HEVC_CHROMA", "auto")
    sps = _sps(sample)
    assert parse_sps_format(sps) == (chroma, 8, 8)
    assert _hevc_decoder_chroma(sps) == chroma


def test_explicit_420_rejects_host_sending_444(monkeypatch):
    monkeypatch.setenv("ISS_HEVC_CHROMA", "420")
    assert _hevc_decoder_chroma(_sps(_HEVC420_SAMPLE)) == "420"
    with pytest.raises(RuntimeError, match="requested HEVC 4:2:0 8-bit.*4:4:4"):
        _hevc_decoder_chroma(_sps(_HEVC444_SAMPLE))


@pytest.mark.parametrize("sps", [b"", b"\x42\x01", _sps(_HEVC420_SAMPLE)[:16]])
def test_invalid_sps_cannot_claim_420(sps):
    with pytest.raises(ValueError):
        parse_sps_format(sps)
