# SPDX-License-Identifier: MIT
# Adapted from PyHIP GR Read (tingqli/pyhip@92089302e). See LICENSE in this directory.
"""Qwen3.8 dimensions and prefill launch configurations."""

from functools import lru_cache

C, H, R = 4, 2560, 320
K = C * H
DECODE_MAX_ROWS = 64
DECODE_SPLIT_K = 4

# Relative cost per CTA round from the MI308X tuning. The M256 Up and M64
# Down variants both run one CTA per CU.
_UP_ROUND_COST = ((2, 280), (4, 144), (8, 77))
_UP_SMALL_ROUND_COST = _UP_ROUND_COST + ((10, 65), (20, 40))
_DOWN_ROUND_COST = ((1, 140), (2, 105))


def _select_splits(tiles, compute_units, costs):
    return min(
        costs,
        key=lambda item: ((tiles * item[0] + compute_units - 1) // compute_units)
        * item[1],
    )[0]


@lru_cache(maxsize=128)
def prefill_config(rows, compute_units):
    """Choose Down and Up tiles without autotuning or compiling per row count."""
    mi308x = compute_units == 80
    if mi308x and rows <= 128:
        down = (16, 2, 10, 1024)
    elif mi308x and rows <= 256:
        down = (16, 2, 10, 512)
    elif mi308x and rows <= 512:
        down = (32, 4, 5, 512)
    elif mi308x and rows <= 2048:
        down = (32, 4, 5, 128)
    else:
        splits = _select_splits((rows + 63) // 64, compute_units, _DOWN_ROUND_COST)
        down = (64, 4, splits, 64)

    if mi308x and rows <= 512:
        up_tiles = 64 if rows <= 128 else 128 if rows <= 256 else 256
        return down, (up_tiles, 40), 7 if rows <= 128 else 6
    costs = _UP_SMALL_ROUND_COST if mi308x and rows <= 4096 else _UP_ROUND_COST
    splits = _select_splits((rows + 255) // 256, compute_units, costs)
    return down, (256, splits), 3
