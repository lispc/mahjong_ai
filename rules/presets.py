# -*- coding: utf-8 -*-
"""Built-in rule presets (see docs/rules-v2.md §6.3).

Zero third-party dependencies (pure Python stdlib).
"""

from __future__ import annotations

from typing import Dict

from rules.config import RuleConfig


# Legacy v1 rule set (backward-compatible with historical benchmark/engine semantics)
JINBEI_V1 = RuleConfig(
    name="jinbei_v1",
    tile_set="standard_136",
    forbid_gang_on_empty_wall=False,
    allow_buhang=False,
    allow_ankan=False,
    allow_chankan_buhang=False,
    mandatory_tenpai=False,
    tenpai_after_meld=False,
    forbid_false_tenpai=False,
    tenpai_win_mult=1,
    tenpai_fail_on_ron=False,
    auto_ron=False,
    yaku_profile="flat",
    scorer_profile="v1_proxy",
    yibaosan_enabled=False,
    daiminkan_score=0,
    buhang_score_each=0,
    ankan_score_each=0,
)

# Default v2 main rule set (Option A: mandatory tenpai, zero-sum scoring, v2 yaku)
JINBEI_V2 = RuleConfig(
    name="jinbei_v2",
)

# Option B: optional tenpai (dama allowed), locked tenpai wins get ×2 multiplier
JINBEI_V2_RIICHI_LITE = RuleConfig(
    name="jinbei_v2_riichi_lite",
    mandatory_tenpai=False,
    tenpai_win_mult=2,
)

# Datong 108-tile variant: no honors (万/条/筒 only), otherwise identical to jinbei_v2
DATONG_108 = RuleConfig(
    name="datong_108",
    tile_set="no_honors_108",
)


PRESETS: Dict[str, RuleConfig] = {
    "jinbei_v1": JINBEI_V1,
    "jinbei_v2": JINBEI_V2,
    "jinbei_v2_riichi_lite": JINBEI_V2_RIICHI_LITE,
    "datong_108": DATONG_108,
}


def register_preset(cfg: RuleConfig) -> None:
    """Register a custom RuleConfig preset under `cfg.name`."""
    PRESETS[cfg.name] = cfg


def get_preset(name: str) -> RuleConfig:
    """Look up a registered RuleConfig preset by name."""
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(
            f"Unknown preset: {name!r}. Available: {sorted(PRESETS)}"
        ) from None
