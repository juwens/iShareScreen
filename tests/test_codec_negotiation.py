"""Frontend codec selection when HEVC hardware acceleration is unavailable."""
from __future__ import annotations

import os
import sys
import types

import pytest

from isharescreen.cli import _make_parser, _run_frontend
from isharescreen.proxy.media import registry
from isharescreen.proxy.session import Session, SessionConfig


@pytest.mark.parametrize("frontend, module, expected_codec", [
    ("desktop", "isharescreen.frontend.desktop.app", "hevc"),
    ("browser", "isharescreen.frontend.wt.server", "avc"),
])
def test_auto_codec_without_hevc_hardware(monkeypatch, frontend, module, expected_codec):
    # Frontend dispatch writes codec choices to the environment for Session.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("ISS_VIDEO_CODEC", raising=False)
    monkeypatch.delenv("ISS_DECODER", raising=False)
    monkeypatch.delenv("ISS_HEVC_CHROMA", raising=False)
    monkeypatch.setenv("ISS_TILES_PER_FRAME", "4")
    monkeypatch.setattr(registry, "_hevc444_method", lambda: None)
    monkeypatch.setattr(registry, "_vt_available", lambda: False)
    codecs = []

    def run(config, **_):
        codecs.append(Session(config)._video_codec)
        return 0

    # Exercise frontend dispatch without opening a window, browser or connection.
    monkeypatch.setitem(sys.modules, module, types.SimpleNamespace(run=run))
    args = _make_parser().parse_args(["--frontend", frontend])
    config = SessionConfig(host="example.invalid", username="user", password="unused")

    assert _run_frontend(config, args) == 0
    assert codecs == [expected_codec]
