# -*- coding: utf-8 -*-
"""TileSet definitions and wall construction (see docs/rules-v2.md §1, §6.1).

Zero third-party dependencies (pure Python stdlib).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, Optional, Tuple


# Standard 34 tile types in Python engine pyid encoding (matches tile.py / jaxenv/rules.py):
#   1..9   -> 万子 (idx 0..8)
#   11..19 -> 条子 (idx 9..17)
#   21..29 -> 筒子 (idx 18..26)
#   31..37 -> 字牌 东/西/南/北/中/白/发 (idx 27..33)
STANDARD_PYIDS: Tuple[int, ...] = (
    tuple(range(1, 10))
    + tuple(range(11, 20))
    + tuple(range(21, 30))
    + tuple(range(31, 38))
)
NO_HONORS_PYIDS: Tuple[int, ...] = (
    tuple(range(1, 10))
    + tuple(range(11, 20))
    + tuple(range(21, 30))
)

IDX_TO_PYID: Tuple[int, ...] = STANDARD_PYIDS
PYID_TO_IDX: Dict[int, int] = {t: i for i, t in enumerate(STANDARD_PYIDS)}

# (start_idx, end_idx) slices into the 34-dim index space
SUIT_SLICES: Tuple[Tuple[int, int], ...] = (
    (0, 9),    # 万
    (9, 18),   # 条
    (18, 27),  # 筒
    (27, 34),  # 字
)


def pyid_to_idx(pyid: int) -> int:
    """Convert Python engine tile ID (1..9, 11..19, 21..29, 31..37) to 0..33 index."""
    return PYID_TO_IDX[pyid]


def idx_to_pyid(idx: int) -> int:
    """Convert 0..33 internal index to Python engine tile ID."""
    return IDX_TO_PYID[idx]


@dataclass(frozen=True)
class TileSet:
    """Immutable tile-set descriptor supporting 136-tile and 108-tile (or custom) decks."""

    name: str
    wall_size: int
    valid_pyids: Tuple[int, ...]
    valid_tile_mask: Tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.valid_tile_mask) != 34:
            raise ValueError(
                f"valid_tile_mask must have length 34, got {len(self.valid_tile_mask)}"
            )
        if self.wall_size != len(self.valid_pyids) * 4:
            raise ValueError(
                f"wall_size ({self.wall_size}) != 4 * len(valid_pyids) ({len(self.valid_pyids) * 4})"
            )

    def contains(self, pyid: int) -> bool:
        """Return True iff `pyid` belongs to this tile set."""
        idx = PYID_TO_IDX.get(pyid)
        return idx is not None and bool(self.valid_tile_mask[idx])

    @property
    def suit_slices(self) -> Tuple[Tuple[int, int], ...]:
        """Active (start, end) slices in the 34-dim index space for this tile set."""
        return tuple(
            (lo, hi)
            for lo, hi in SUIT_SLICES
            if any(self.valid_tile_mask[lo:hi])
        )

    def build_wall(self, seed: Optional[int] = None) -> list[int]:
        """Build and shuffle a full wall of `wall_size` tiles.

        Uses `sorted(list(valid_pyids) * 4)` before shuffling so that
        `TILESETS['standard_136'].build_wall(seed)` matches `tile_pool.Pool(seed).tiles`
        bit-for-bit (since `tile.all_tiles()` returns `sorted(list(...) * 4)`).
        """
        wall = sorted(list(self.valid_pyids) * 4)
        if seed is not None:
            rng = random.Random(seed)
            rng.shuffle(wall)
        else:
            random.shuffle(wall)
        return wall


STANDARD_136 = TileSet(
    name="standard_136",
    wall_size=136,
    valid_pyids=STANDARD_PYIDS,
    valid_tile_mask=(1,) * 34,
)

NO_HONORS_108 = TileSet(
    name="no_honors_108",
    wall_size=108,
    valid_pyids=NO_HONORS_PYIDS,
    valid_tile_mask=(1,) * 27 + (0,) * 7,
)

TILESETS: Dict[str, TileSet] = {
    "standard_136": STANDARD_136,
    "no_honors_108": NO_HONORS_108,
}


def register_tileset(tileset: TileSet) -> None:
    """Register a custom TileSet under its `name`."""
    TILESETS[tileset.name] = tileset


def get_tileset(name: str) -> TileSet:
    """Look up a registered TileSet by name."""
    try:
        return TILESETS[name]
    except KeyError:
        raise KeyError(
            f"Unknown tileset: {name!r}. Available: {sorted(TILESETS)}"
        ) from None
