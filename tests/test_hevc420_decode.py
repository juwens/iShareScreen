"""HEVC Main hardware selection and downloaded-frame accounting, without a GPU."""
from __future__ import annotations

import re
import types

from isharescreen.proxy.media import hevc, hwcaps, registry


def test_probe_selects_working_backend_and_caches_it(monkeypatch):
    monkeypatch.setattr(hwcaps.sys, "platform", "win32")
    monkeypatch.setattr(hwcaps, "_method_cache", {})
    calls = []

    def probe(backend, *, chroma):
        calls.append((backend, chroma))
        return backend == "d3d12va"

    monkeypatch.setattr(hwcaps, "_probe_one", probe)
    assert hwcaps.hevc420_hwaccel() == "d3d12va"
    assert hwcaps.hevc420_hwaccel() == "d3d12va"
    assert calls == [("d3d11va", "420"), ("d3d12va", "420")]


def test_production_uses_probed_backend_and_forbids_silent_software(monkeypatch):
    from av.codec import hwaccel

    requested = []

    def hw_accel(**kwargs):
        requested.append(kwargs)
        return object()

    codec = types.SimpleNamespace(open=lambda: None)
    monkeypatch.setattr(hwaccel, "HWAccel", hw_accel)
    monkeypatch.setattr(hevc, "av", types.SimpleNamespace(
        CodecContext=types.SimpleNamespace(create=lambda *a, **k: codec),
    ))
    monkeypatch.setattr(hwcaps, "hevc420_hwaccel", lambda: "d3d12va")
    decoder = hevc.HevcDecoder(1, chroma="420")
    monkeypatch.setattr(decoder, "_build_extradata", lambda: b"")
    decoder._create_codec(force_software=False)
    assert requested == [{"device_type": "d3d12va", "allow_software_fallback": False}]
    assert decoder.hw_accel == "d3d12va"
    # PyAV transfers GPU surfaces into ordinary NV12 frames. This must not
    # cause a false "decoding in software" report after the strict HW setup.
    decoder._publish_frame(types.SimpleNamespace(
        pts=1, format=types.SimpleNamespace(name="nv12"),
    ))
    assert decoder.hw_accel == "d3d12va"


def test_no_hardware_still_decodes_hevc420_on_cpu(monkeypatch):
    monkeypatch.setattr(registry, "_hevc420_available", lambda: False)
    spec, decoder = registry.build_best(
        "hevc", chroma="420", override=None, num_tiles=1, enable_quality_gate=False,
    )
    assert spec.name == "libav-hevc420-sw"
    nals = [n for n in re.split(b"\x00\x00\x00?\x01", hwcaps._HEVC420_SAMPLE) if n]
    params = {(n[0] >> 1) & 63: n for n in nals}
    try:
        decoder.set_params(params[32], params[33], {0: params[34]})
        decoder.start()
        decoder.feed_burst({0: [params[20]]})
        frame = decoder.get_frame(0)
        assert decoder.hw_accel is None
        assert frame is not None
        assert (frame.width, frame.height) == (64, 64)
        assert (frame.chroma_width, frame.chroma_height) == (32, 32)
    finally:
        decoder.close()
