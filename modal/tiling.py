"""Tile placement and feathered blending for tiled GPU inference.

These are the proven helpers from ``photoreal_app.py``, extracted so the
``photoreal-restore`` app can share them without importing (and risking) the
live ``photoreal-finish`` application. ``photoreal_app.py`` keeps its own copy
deliberately: it is deployed and working, so it must not be refactored as part
of the restoration work.

All coordinates are expressed in the space of the array being blended, so a
super-resolution caller must multiply offsets and overlaps by ``model.scale``.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "tile_starts",
    "feather_weights",
    "blend_accumulate",
    "round_to_multiple",
]


def tile_starts(total: int, tile: int, overlap: int) -> list[int]:
    """Offset of every tile along one axis.

    Tiles are ``tile`` long. The number of tiles is the smallest one that still
    guarantees ``overlap`` shared pixels between neighbours, and the offsets are
    spread evenly so no two tiles are near-duplicates and no pixel is missed.
    """
    if tile <= 0:
        raise ValueError("tile must be positive")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if total <= tile:
        return [0]
    if overlap >= tile:
        raise ValueError("overlap must be smaller than tile")
    span = total - tile
    stride = tile - overlap
    gaps = -(-span // stride)
    if gaps <= 1:
        return [0, span]
    step = span / gaps
    starts = [int(round(i * step)) for i in range(gaps + 1)]
    starts[0], starts[-1] = 0, span
    deduped = [starts[0]]
    for value in starts[1:]:
        if value > deduped[-1]:
            deduped.append(value)
    return deduped


def feather_weights(length: int, overlap: int, left_edge: bool, right_edge: bool):
    """1-D blend weights for one tile: smoothstep ramps on non-border sides.

    ``overlap`` is clamped to ``length`` so that a last tile shorter than the
    overlap still gets a valid (monotone) ramp instead of a shape mismatch.
    """
    weights = np.ones(length, dtype="float32")
    ramp_len = min(overlap, length)
    if overlap > 0 and not left_edge and ramp_len > 0:
        ramp = np.linspace(0.0, 1.0, ramp_len, dtype="float32")
        weights[:ramp_len] = ramp * ramp * (3.0 - 2.0 * ramp)
    if overlap > 0 and not right_edge and ramp_len > 0:
        ramp = np.linspace(1.0, 0.0, ramp_len, dtype="float32")
        weights[length - ramp_len:] = ramp * ramp * (3.0 - 2.0 * ramp)
    return weights


def blend_accumulate(
    accumulator,
    weight_sum,
    tile_rgb,
    x0: int,
    y0: int,
    overlap: int,
    full_w: int,
    full_h: int,
) -> None:
    """Feather ``tile_rgb`` into the running accumulator (in place)."""
    h, w = tile_rgb.shape[:2]
    wx = feather_weights(w, overlap, left_edge=(x0 == 0), right_edge=(x0 + w >= full_w))
    wy = feather_weights(h, overlap, left_edge=(y0 == 0), right_edge=(y0 + h >= full_h))
    mask = wy[:, None] * wx[None, :]
    accumulator[y0 : y0 + h, x0 : x0 + w] += tile_rgb * mask[:, :, None]
    weight_sum[y0 : y0 + h, x0 : x0 + w] += mask


def round_to_multiple(value: int, multiple: int = 8) -> int:
    """Largest multiple of ``multiple`` that is <= value (and >= multiple)."""
    return max(multiple, (value // multiple) * multiple)
