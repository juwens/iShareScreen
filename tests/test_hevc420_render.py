"""Tiled 4:2:0 chroma must form one contiguous, correctly cropped canvas."""
from __future__ import annotations

import types

import numpy as np
import pytest

from isharescreen.frontend.desktop.gpu import Renderer
from isharescreen.proxy.media.tiles import TileFrame


@pytest.mark.parametrize("subsample", [1, 2])
def test_four_tiles_pack_chroma_and_crop_bottom_padding(subsample):
    width, height, slot_height = 8, 22, 6  # fourth tile has two padding rows
    cw, ch = width // subsample, slot_height // subsample
    planes = {name: np.zeros((height, width), dtype=np.uint8) for name in ("y", "u", "v")}

    def write_texture(destination, data, layout, size):
        x, y, _ = destination["origin"]
        w, h, _ = size
        assert data.shape == (h, w)
        planes[destination["texture"]][y:y + h, x:x + w] = data

    # Exercise the real upload routine with an in-memory texture queue.
    renderer = Renderer.__new__(Renderer)
    renderer._w, renderer._h = width, height
    renderer._mode = None
    renderer._content_w = renderer._content_h = 0
    renderer._dbg_tiles = {}
    renderer._device = types.SimpleNamespace(queue=types.SimpleNamespace(write_texture=write_texture))
    renderer._y_tex, renderer._u_tex, renderer._v_tex = "y", "u", "v"
    for index in (3, 1, 0, 2):
        tile = TileFrame(
            y=bytes([40 + index * 10]) * width * slot_height,
            u=bytes([80 + index * 10]) * cw * ch,
            v=bytes([180 - index * 10]) * cw * ch,
            width=width, height=slot_height, y_stride=width, uv_stride=cw,
            chroma_width=cw, chroma_height=ch,
        )
        renderer.upload_tile(index, tile, slot_height)

    assert renderer.content_dims() == (width, height)
    assert renderer._chroma_ratio == (1 / subsample, 1 / subsample)
    for row in range(height):
        assert np.all(planes["y"][row] == 40 + (row // slot_height) * 10)
    for row in range(height // subsample):
        index = row // ch
        assert np.all(planes["u"][row, :cw] == 80 + index * 10)
        assert np.all(planes["v"][row, :cw] == 180 - index * 10)
    # Neither the padded bottom rows nor the unused chroma texture area is uploaded.
    assert not planes["u"][height // subsample:].any()
    assert not planes["v"][:, cw:].any()
