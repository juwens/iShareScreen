"""GPU capability probes for HEVC 4:4:4 and 4:2:0 hardware decode.

Apple's screen-share default video codec is HEVC RExt 4:4:4. Hardware support
depends on both the GPU and the decoder API: Intel Quick Sync can work even
when the generic libav hwaccel probes fail. These probes only determine
hardware availability; the registry also offers CPU HEVC decoding, so a
missing GPU path does not force `--codec auto` to H.264 on desktop.

Detection uses real hardware decoding of tiny embedded IDRs with software
fallback disabled. PyAV may return downloaded frames (e.g. NV12), so pixel
format alone cannot establish whether the GPU decoded them.
"""
from __future__ import annotations

import logging
import os
import sys

log = logging.getLogger(__name__)

# A 64x64 HEVC Main 4:4:4 8-bit IDR access unit (VPS + SPS + PPS + IDR slice,
# Annex-B), produced by libx265 from a yuv444p frame. Self-contained: it
# decodes with a fresh decoder context, no external parameter sets. ~97 bytes.
_HEVC444_SAMPLE = bytes.fromhex(
    "0000000140010c01ffff0408000003009e280000030000baba0240000000014201"
    "010408000003009e280000030000ba90041020b2dd25261734040000030004003d"
    "090020000000014401c070306011200000012801ade0d117ffd39173238b80"
)

# A 64x64 HEVC Main 8-bit 4:2:0 IDR, generated with libx265 from yuv420p.
# VPS + SPS + PPS + IDR only (SEI removed); no encoder needed at runtime.
_HEVC420_SAMPLE = bytes.fromhex(
    "0000000140010c01ffff01600000030090000003000003001eba024000000001"
    "42010101600000030090000003000003001ea020810596e92930b9a020000003"
    "002000000303c1000000014401c0718112000000012801ade0d117ff9d2dcc8e2e"
)

# Per-platform hwaccel candidates to probe, in priority order — mirrors the
# decoder's own list in hevc.py so the probe tests what production would use.
_PROBE_HWACCELS: dict[str, tuple[str, ...]] = {
    "darwin": ("videotoolbox",),
    "win32": ("d3d11va", "d3d12va"),
    "*": ("vaapi", "cuda"),
}


def _probe_one(hwaccel_type: str, *, chroma: str = "444") -> bool:
    """True iff `hwaccel_type` hardware-decodes the embedded HEVC sample.

    Uses `allow_software_fallback=False` so libav will NOT silently decode in
    software when the GPU lacks the profile: a produced frame then means the
    GPU did it, while an unsupported profile yields no frame / an exception.
    (Inspecting `frame.format` is unreliable — VideoToolbox hands back a normal
    `nv24`/`nv12` frame even on a true hardware decode.)"""
    try:
        import av
        from av.codec.hwaccel import HWAccel

        try:
            hw = HWAccel(device_type=hwaccel_type, allow_software_fallback=False)
        except TypeError:
            # Older PyAV without the kwarg can't distinguish HW from a SW
            # fallback here; be conservative and report no hardware support.
            log.info("hevc%s probe (%s): PyAV lacks allow_software_fallback; "
                     "assuming no HW support", chroma, hwaccel_type)
            return False
        ctx = av.CodecContext.create("hevc", "r", hwaccel=hw)
        sample = _HEVC420_SAMPLE if chroma == "420" else _HEVC444_SAMPLE
        frames = list(ctx.decode(av.Packet(sample)))
        frames += list(ctx.decode(None))  # flush
        ok = bool(frames)
        log.info("hevc%s probe (%s): %s%s", chroma, hwaccel_type,
                 "HW-decoded" if ok else "no HW frame",
                 (" (fmt=%s)" % frames[0].format.name) if frames else "")
        return ok
    except Exception as e:
        log.info("hevc%s probe (%s): unavailable (%s)", chroma, hwaccel_type, e)
        return False


_method_cache: dict[str, str] = {}


def hevc420_hwaccel() -> "str | None":
    """First backend proven to decode HEVC 4:2:0; reused by the real decoder."""
    if "420" not in _method_cache:
        hwaccels = _PROBE_HWACCELS.get(sys.platform, _PROBE_HWACCELS["*"])
        _method_cache["420"] = next(
            (h for h in hwaccels if _probe_one(h, chroma="420")), "",
        )
    return _method_cache["420"] or None


def _qsv_hevc444() -> bool:
    """Whether Intel Quick Sync (`hevc_qsv`) hardware-decodes HEVC 4:4:4.
    On Intel Gen11+/Xe iGPUs this succeeds where the generic libav hwaccel
    can't (libav's d3d11va HEVC path lacks the 4:4:4 profile). Lazy import so
    the QSV decoder module is only pulled in when probing."""
    try:
        from .qsvhevc import qsv_hevc444_available
        return qsv_hevc444_available()
    except Exception as e:
        log.info("hevc444 qsv probe: unavailable (%s)", e)
        return False


def hevc444_decode_method() -> "str | None":
    """How HEVC 4:4:4 can be hardware-decoded here: ``"qsv"`` (Intel Quick
    Sync), ``"libav"`` (generic libav hwaccel / native VideoToolbox), or
    ``None`` (no HW 4:4:4; software HEVC remains available).
    Cached for the process lifetime."""
    if "method" in _method_cache:
        return _method_cache["method"] or None
    override = os.environ.get("ISS_HEVC444")
    if override == "0":
        _method_cache["method"] = ""
        return None
    method = ""
    if sys.platform == "darwin":
        method = "libav"          # native VideoToolbox path (vtdecode.py)
    else:
        hwaccels = _PROBE_HWACCELS.get(sys.platform, _PROBE_HWACCELS["*"])
        if any(_probe_one(h) for h in hwaccels):
            method = "libav"
        elif _qsv_hevc444():
            method = "qsv"
    if override == "1" and not method:
        method = "libav"          # forced on; trust the libav path
    _method_cache["method"] = method
    return method or None


def supports_hevc444_hwdecode() -> bool:
    """Whether this platform's GPU can hardware-decode HEVC 4:4:4 by any path.
    Cached for the process lifetime (the answer can't change without new
    hardware).

    `ISS_HEVC444=0`/`1` overrides the probe (report no HW / force libav HW) —
    an escape hatch for a misbehaving probe and for testing the fallback path
    on 4:4:4-capable hardware."""
    return hevc444_decode_method() is not None


# NOTE: codec resolution (`--codec auto` -> hevc/avc) moved to
# media/registry.py::resolve_codec, which asks the decoder registry whether any
# 4:4:4 decoder is available rather than probing here directly. hwcaps remains
# the probe provider (the registry's availability callbacks delegate to it).

__all__ = ["supports_hevc444_hwdecode", "hevc444_decode_method", "hevc420_hwaccel"]
