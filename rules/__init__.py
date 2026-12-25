# -*- coding: utf-8 -*-
"""Extensible Mahjong rule system (see docs/rules-v2.md §1–§6).

Public entry point exporting RuleConfig, TileSet, RuleSet, yaku/scoring registries,
lifecycle hooks, and built-in presets.
"""

from __future__ import annotations

from rules.config import RuleConfig
from rules.presets import (
    DATONG_108,
    JINBEI_V1,
    JINBEI_V2,
    JINBEI_V2_RIICHI_LITE,
    PRESETS,
    get_preset,
    register_preset,
)
from rules.ruleset import (
    HOOKS,
    RuleHook,
    RuleSet,
    get_hook,
    meld_counts_from_melds,
    register_hook,
    resolve_ruleset,
)
from rules.scoring import (
    SCORERS,
    SettlementResult,
    gang_delta,
    get_scorer,
    register_scorer,
    settle_hand,
)
from rules.tileset import (
    IDX_TO_PYID,
    NO_HONORS_108,
    NO_HONORS_PYIDS,
    PYID_TO_IDX,
    STANDARD_136,
    STANDARD_PYIDS,
    SUIT_SLICES,
    TILESETS,
    TileSet,
    get_tileset,
    idx_to_pyid,
    pyid_to_idx,
    register_tileset,
)
from rules.yaku import (
    YAKU_CHANKAN,
    YAKU_EVALUATORS,
    YAKU_QINGYISE,
    YAKU_RINSHAN,
    YAKU_SEVEN_PAIRS,
    YAKU_TENPAI,
    YAKU_TOITOI,
    HandContext,
    YakuResult,
    get_yaku_evaluator,
    register_yaku_evaluator,
)

__all__ = [
    # Tilesets
    "TileSet",
    "STANDARD_136",
    "NO_HONORS_108",
    "STANDARD_PYIDS",
    "NO_HONORS_PYIDS",
    "PYID_TO_IDX",
    "IDX_TO_PYID",
    "SUIT_SLICES",
    "TILESETS",
    "get_tileset",
    "register_tileset",
    "pyid_to_idx",
    "idx_to_pyid",
    # Config
    "RuleConfig",
    # Yaku
    "HandContext",
    "YakuResult",
    "YAKU_SEVEN_PAIRS",
    "YAKU_TOITOI",
    "YAKU_QINGYISE",
    "YAKU_RINSHAN",
    "YAKU_CHANKAN",
    "YAKU_TENPAI",
    "YAKU_EVALUATORS",
    "register_yaku_evaluator",
    "get_yaku_evaluator",
    # Scoring
    "SettlementResult",
    "SCORERS",
    "gang_delta",
    "settle_hand",
    "register_scorer",
    "get_scorer",
    # Presets
    "JINBEI_V1",
    "JINBEI_V2",
    "JINBEI_V2_RIICHI_LITE",
    "DATONG_108",
    "PRESETS",
    "get_preset",
    "register_preset",
    # RuleSet & Hooks
    "RuleSet",
    "RuleHook",
    "HOOKS",
    "register_hook",
    "get_hook",
    "resolve_ruleset",
    "meld_counts_from_melds",
]
