# -*- coding: utf-8 -*-
"""Yaku evaluation protocol and registry (see docs/rules-v2.md §4.2, §6.1).

Zero third-party dependencies (pure Python stdlib).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

from rules.config import RuleConfig
from rules.tileset import PYID_TO_IDX


# Bitmask flags for YakuResult.yaku_mask
YAKU_SEVEN_PAIRS: int = 1 << 0
YAKU_TOITOI: int = 1 << 1
YAKU_QINGYISE: int = 1 << 2
YAKU_RINSHAN: int = 1 << 3
YAKU_CHANKAN: int = 1 << 4
YAKU_TENPAI: int = 1 << 5

_NON_CHI_MELD_TYPES = frozenset({"peng", "daiminkan", "buhang", "ankan", "gang"})


@dataclass(frozen=True)
class HandContext:
    """Context of a completed winning hand for yaku evaluation.

    `closed_tiles` includes the winning tile `win_tile` (length 3 * (4 - len(melds)) + 2).
    `melds` is a tuple of `(meld_type, tile_pyid)` where `meld_type` is one of
    `'peng'`, `'daiminkan'`, `'buhang'`, `'ankan'` (legacy `'gang'` also accepted).
    """

    closed_tiles: Tuple[int, ...]
    melds: Tuple[Tuple[str, int], ...]
    win_tile: int
    win_type: str  # 'self' or 'ron'
    is_locked: bool = False
    is_rinshan: bool = False
    is_chankan: bool = False
    is_tenhou: bool = False


@dataclass(frozen=True)
class YakuResult:
    """Evaluated yaku multiplier, names, and bitmask."""

    multiplier: int
    yaku_names: Tuple[str, ...]
    yaku_mask: int


YakuEvaluator = Callable[[HandContext, RuleConfig], YakuResult]


def evaluate_yaku_flat(hand_ctx: HandContext, cfg: RuleConfig) -> YakuResult:
    """Flat evaluator (v1): every winning hand is 平胡 ×1."""
    return YakuResult(multiplier=1, yaku_names=("平胡",), yaku_mask=0)


def evaluate_yaku_jinbei_v2(hand_ctx: HandContext, cfg: RuleConfig) -> YakuResult:
    """Exact high-point (高点法) O(34) yaku evaluator per docs/rules-v2.md §4.2.

    Proof of equivalence to exhaustive high-point search under the v2 yaku set:
    - Qingyise, Rinshan, Chankan, and Tenpai are decomposition-independent.
    - Seven Pairs and Toitoi are mutually exclusive (Toitoi requires counts in {0, 2, 3}
      with (4 - n_melds) triplets and 1 pair, whereas Seven Pairs requires all counts in
      {0, 2} [or {0, 2, 4} when non-strict], which can never match Toitoi).
    - A closed hand admits an all-triplet + 1-pair decomposition iff its 34-tile count
      histogram contains exactly (4 - n_melds) threes, 1 two, and 0 other non-zero counts
      (since max tile multiplicity is 4, no tile can simultaneously supply a triplet and pair).
      Hence ambiguous hands such as 三连刻 (111222333m) automatically score as Toitoi.
    """
    closed = hand_ctx.closed_tiles
    melds = hand_ctx.melds
    n_melds = len(melds)

    counts = [0] * 34
    for t in closed:
        counts[PYID_TO_IDX[t]] += 1

    multiplier = 1
    names: list[str] = []
    mask = 0

    # 1. Seven Pairs (七对子): only if no melds and 14 closed tiles
    is_seven_pairs = False
    if cfg.allow_seven_pairs and n_melds == 0 and len(closed) == 14:
        if cfg.strict_seven_pairs:
            # Strict: 7 distinct pairs (each non-zero count is strictly 2)
            distinct_pairs = 0
            valid_7p = True
            for c in counts:
                if c == 2:
                    distinct_pairs += 1
                elif c != 0:
                    valid_7p = False
                    break
            is_seven_pairs = valid_7p and distinct_pairs == 7
        else:
            # Non-strict (龙七对 allowed): all counts in {0, 2, 4}
            is_seven_pairs = all(c in (0, 2, 4) for c in counts)

    if is_seven_pairs:
        if cfg.yaku_seven_pairs_mult > 1:
            multiplier *= cfg.yaku_seven_pairs_mult
            names.append("七对子")
            mask |= YAKU_SEVEN_PAIRS

    # 2. Toitoi (碰碰胡): mutually exclusive with Seven Pairs
    if not is_seven_pairs:
        all_melds_non_chi = all(mtype in _NON_CHI_MELD_TYPES for mtype, _ in melds)
        if all_melds_non_chi:
            n_triplets = 0
            n_pairs = 0
            n_others = 0
            for c in counts:
                if c == 0:
                    continue
                elif c == 3:
                    n_triplets += 1
                elif c == 2:
                    n_pairs += 1
                else:
                    n_others += 1
            if n_triplets == (4 - n_melds) and n_pairs == 1 and n_others == 0:
                if cfg.yaku_toitoi_mult > 1:
                    multiplier *= cfg.yaku_toitoi_mult
                    names.append("碰碰胡")
                    mask |= YAKU_TOITOI

    # 3. Qingyise (清一色): all closed + meld tiles strictly in one numbered suit, zero honors
    suit_seen = -1
    is_qingyise = len(closed) > 0
    for t in closed:
        suit = t // 10
        if suit >= 3:  # honor (31..37)
            is_qingyise = False
            break
        if suit_seen == -1:
            suit_seen = suit
        elif suit != suit_seen:
            is_qingyise = False
            break
    if is_qingyise:
        for _, mtile in melds:
            suit = mtile // 10
            if suit >= 3:
                is_qingyise = False
                break
            if suit_seen == -1:
                suit_seen = suit
            elif suit != suit_seen:
                is_qingyise = False
                break
    if is_qingyise and suit_seen in (0, 1, 2):
        if cfg.yaku_qingyise_mult > 1:
            multiplier *= cfg.yaku_qingyise_mult
            names.append("清一色")
            mask |= YAKU_QINGYISE

    # 4. Rinshan (杠上开花): self-draw on replacement tile
    if hand_ctx.win_type == "self" and hand_ctx.is_rinshan:
        if cfg.yaku_rinshan_mult > 1:
            multiplier *= cfg.yaku_rinshan_mult
            names.append("杠上开花")
            mask |= YAKU_RINSHAN

    # 5. Chankan (抢杠胡): ron on buhang (only triggers if yaku_chankan_mult > 1)
    if hand_ctx.win_type == "ron" and hand_ctx.is_chankan and cfg.yaku_chankan_mult > 1:
        multiplier *= cfg.yaku_chankan_mult
        names.append("抢杠胡")
        mask |= YAKU_CHANKAN

    # 6. Tenpai bonus (报听胡): Option B (mandatory_tenpai == False) when locked
    if (not cfg.mandatory_tenpai) and hand_ctx.is_locked and cfg.tenpai_win_mult > 1:
        multiplier *= cfg.tenpai_win_mult
        names.append("报听胡")
        mask |= YAKU_TENPAI

    # Apply multiplier cap if configured
    if cfg.max_multiplier is not None and multiplier > cfg.max_multiplier:
        multiplier = cfg.max_multiplier

    if not names:
        names.append("平胡")

    return YakuResult(
        multiplier=multiplier,
        yaku_names=tuple(names),
        yaku_mask=mask,
    )


YAKU_EVALUATORS: Dict[str, YakuEvaluator] = {
    "flat": evaluate_yaku_flat,
    "jinbei_v2": evaluate_yaku_jinbei_v2,
}


def register_yaku_evaluator(name: str, fn: YakuEvaluator) -> None:
    """Register a custom yaku evaluator under `name`."""
    YAKU_EVALUATORS[name] = fn


def get_yaku_evaluator(name: str) -> YakuEvaluator:
    """Look up a registered yaku evaluator by name."""
    try:
        return YAKU_EVALUATORS[name]
    except KeyError:
        raise KeyError(
            f"Unknown yaku evaluator: {name!r}. Available: {sorted(YAKU_EVALUATORS)}"
        ) from None
