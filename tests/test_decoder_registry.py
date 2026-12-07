"""Unit tests for the pluggable decoder registry (media/registry.py).

These exercise the selection LOGIC without a GPU: platform filtering, the
hardware-then-priority ordering, override aliasing, and codec resolution. The
availability probes are monkeypatched at their module-global seams
(`_hevc444_method`, `_vt_available`) — the lambdas in the specs resolve those
names at call time, so patching the module attribute steers selection.
"""
from __future__ import annotations

import pytest

from isharescreen.proxy.media import registry as R


def test_normalize_override_aliases():
    assert R.normalize_override("auto", "hevc") is None
    assert R.normalize_override("", "hevc") is None
    assert R.normalize_override(None, "hevc") is None
    assert R.normalize_override("vt", "hevc") == "vt-hevc444"
    assert R.normalize_override("videotoolbox", "hevc") == "vt-hevc444"
    assert R.normalize_override("qsv", "hevc") == "qsv-hevc444"
    # "libav" is codec-specific
    assert R.normalize_override("libav", "hevc") == "libav-hevc444"
    assert R.normalize_override("libav", "avc") == "libav-avc420"
    # already a spec name → passthrough
    assert R.normalize_override("qsv-hevc444", "hevc") == "qsv-hevc444"


def test_candidates_platform_filtered_and_sorted(monkeypatch):
    monkeypatch.setattr(R.sys, "platform", "win32")
    names = [s.name for s in R.candidates("hevc", "444")]
    assert "vt-hevc444" not in names                    # darwin-only filtered
    assert names == ["libav-hevc444", "qsv-hevc444", "libav-hevc444-sw"]  # hw prio 60>50, then sw

    monkeypatch.setattr(R.sys, "platform", "darwin")
    names = [s.name for s in R.candidates("hevc")]
    assert names[0] == "vt-hevc444"                     # prio 100 first
    assert "qsv-hevc444" not in names                   # win/linux only


@pytest.mark.parametrize("hardware, expected", [
    (True, "libav-hevc420"),
    (False, "libav-hevc420-sw"),
])
def test_hevc420_selection_never_probes_or_uses_444(monkeypatch, hardware, expected):
    monkeypatch.setattr(R.sys, "platform", "win32")
    monkeypatch.setattr(R, "_hevc420_available", lambda: hardware)

    def unexpected_probe():
        pytest.fail("HEVC 4:2:0 must not probe 4:4:4 decoders")

    monkeypatch.setattr(R, "_hevc444_method", unexpected_probe)
    assert R.resolve_codec("auto", chroma="420") == "hevc"
    assert R.select("hevc", chroma="420").name == expected
    # A stale explicit 4:4:4 or AVC override cannot select the wrong profile.
    assert R.select("hevc", chroma="420", override="qsv-hevc444").name == expected
    assert R.select("hevc", chroma="420", override="libav-avc420").name == expected
    assert R.normalize_override("libav", "hevc", "420") == "libav-hevc420"


def test_hevc420_construction_failure_keeps_codec_and_chroma(monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(R, "_hevc420_available", lambda: True)

    def broken_hardware(*args, **kwargs):
        raise RuntimeError("device unavailable")

    monkeypatch.setattr(R, "_REGISTRY", [
        replace(s, build=broken_hardware) if s.name == "libav-hevc420" else s
        for s in R.all_specs()
    ])
    spec, decoder = R.build_best("hevc", chroma="420", override=None, num_tiles=1)
    assert spec.name == "libav-hevc420-sw"
    assert decoder._chroma == "420"
    assert decoder._prefer_hwaccel is False


def test_windows_prefers_generic_then_qsv(monkeypatch):
    monkeypatch.setattr(R.sys, "platform", "win32")

    monkeypatch.setattr(R, "_hevc444_method", lambda: "libav")
    assert R.select("hevc").name == "libav-hevc444"     # generic wins when it works
    assert R.can_decode("hevc", "444") is True
    assert R.resolve_codec("auto") == "hevc"

    monkeypatch.setattr(R, "_hevc444_method", lambda: "qsv")
    assert R.select("hevc").name == "qsv-hevc444"        # QSV is the fallback
    assert R.resolve_codec("auto") == "hevc"


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_auto_keeps_hevc_when_only_software_is_available(monkeypatch, platform):
    monkeypatch.setattr(R.sys, "platform", platform)
    monkeypatch.setattr(R, "_hevc444_method", lambda: None)
    monkeypatch.setattr(R, "_vt_available", lambda: False)
    # libav-hevc444-sw (software) is always available, so select() never returns None
    assert R.select("hevc").name == "libav-hevc444-sw"
    assert R.can_decode("hevc", "444") is True           # SW decoder available
    assert R.can_decode("hevc", "444", hardware_only=True) is False
    assert R.resolve_codec("auto") == "hevc"            # missing HW must not downgrade the codec
    assert R.resolve_codec("hevc") == "hevc"
    assert R.resolve_codec("avc") == "avc"              # explicit H.264 remains available


def test_macos_prefers_vt_then_libav(monkeypatch):
    monkeypatch.setattr(R.sys, "platform", "darwin")
    monkeypatch.setattr(R, "_hevc444_method", lambda: "libav")

    monkeypatch.setattr(R, "_vt_available", lambda: True)
    assert R.select("hevc").name == "vt-hevc444"         # prio 100 over libav 60

    monkeypatch.setattr(R, "_vt_available", lambda: False)
    assert R.select("hevc").name == "libav-hevc444"      # VT down → libav fallback


def test_override_honored_unsupported_or_unknown_falls_to_auto(monkeypatch):
    monkeypatch.setattr(R.sys, "platform", "win32")
    monkeypatch.setattr(R, "_hevc444_method", lambda: "libav")
    assert R.select("hevc", override="qsv-hevc444").name == "qsv-hevc444"
    # vt-hevc444 is darwin-only → on win32 it's unsupported → auto (libav)
    assert R.select("hevc", override="vt-hevc444").name == "libav-hevc444"
    # unknown name → auto
    assert R.select("hevc", override="nope").name == "libav-hevc444"


def test_avc_always_available_everywhere(monkeypatch):
    for plat in ("darwin", "win32", "linux"):
        monkeypatch.setattr(R.sys, "platform", plat)
        assert R.can_decode("avc", "420") is True
        assert R.select("avc").name == "libav-avc420"
        assert R.resolve_codec("avc") == "avc"           # explicit passthrough
