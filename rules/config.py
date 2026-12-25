# -*- coding: utf-8 -*-
"""Data-driven frozen RuleConfig (see docs/rules-v2.md §6.2).

Hashable (compatible with JAX static pytree fields) and JSON-serializable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from typing import Any, Dict, Mapping, Optional, Tuple


@dataclass(frozen=True)
class RuleConfig:
    """Complete, immutable rule configuration for Mahjong variants."""

    name: str = "jinbei_v2"

    # 1. 牌组与牌山
    tile_set: str = "standard_136"          # "standard_136" | "no_honors_108"
    dead_wall_size: int = 0                 # 王牌留墩数（日麻=14）
    forbid_gang_on_empty_wall: bool = True  # W==0 禁一切杠
    max_total_gangs: Optional[int] = None   # None=无四杠流局；日麻=4

    # 2. 动作与副露
    allow_chi: bool = False
    allow_peng: bool = True
    allow_daiminkan: bool = True            # 点杠
    allow_buhang: bool = True               # 补杠
    allow_ankan: bool = True                # 暗杠
    allow_self_gang_after_peng: bool = False
    ankan_hidden: bool = True               # 暗杠牌种对对手隐藏

    # 3. 抢杠胡
    allow_chankan_buhang: bool = True
    allow_chankan_ankan: bool = False

    # 4. 报听与锁手
    enable_tenpai: bool = True
    mandatory_tenpai: bool = True           # True=Option A；False=Option B
    tenpai_after_meld: bool = True          # False=仅门清可报听（v1/日麻）
    forbid_false_tenpai: bool = True        # True=禁虚听（own_total[t]<4）
    tenpai_gang_mode: str = "none"          # "none" | "buhang_only" | "no_wait_change"
    tenpai_win_mult: int = 1                # Option A=1, Option B=2
    tenpai_fail_on_ron: bool = True         # 宣言牌被胡→报听失败
    tenhou_bypasses_tenpai: bool = True     # 天胡免报听
    rinshan_bypasses_tenpai: bool = True    # 杠上开花免报听

    # 5. 和牌与响应
    allow_seven_pairs: bool = True
    strict_seven_pairs: bool = True         # True=7种不同对；False=允许龙七对
    head_bump: bool = True                  # True=截胡；False=一炮多响
    auto_tsumo: bool = True
    auto_ron: bool = True                   # False=可选胡 + 过水/振听
    furiten_mode: str = "none"              # "none" | "same_turn" | "riichi_full"

    # 6. 番型与计分
    yaku_profile: str = "jinbei_v2"         # 注册表 key："flat" | "jinbei_v2" | ...
    scorer_profile: str = "jinbei_v2"       # 注册表 key："v1_proxy" | "jinbei_v2" | ...
    base_win_unit: int = 1
    yaku_seven_pairs_mult: int = 2
    yaku_toitoi_mult: int = 2
    yaku_qingyise_mult: int = 2
    yaku_rinshan_mult: int = 2
    yaku_chankan_mult: int = 1
    max_multiplier: Optional[int] = None
    yibaosan_enabled: bool = True
    daiminkan_score: int = 3
    buhang_score_each: int = 1
    ankan_score_each: int = 2
    gang_survives_draw: bool = True
    draw_noten_penalty: bool = False
    draw_noten_pool: int = 6

    # 7. 扩展生命周期钩子（默认空，供未来特殊规则挂载）
    extra_hooks: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.extra_hooks, tuple):
            object.__setattr__(self, "extra_hooks", tuple(self.extra_hooks))
        if self.dead_wall_size < 0:
            raise ValueError(f"dead_wall_size must be >= 0, got {self.dead_wall_size}")
        if self.max_total_gangs is not None and self.max_total_gangs < 0:
            raise ValueError(
                f"max_total_gangs must be None or >= 0, got {self.max_total_gangs}"
            )
        if self.base_win_unit < 0:
            raise ValueError(f"base_win_unit must be >= 0, got {self.base_win_unit}")
        if self.tenpai_win_mult < 1:
            raise ValueError(f"tenpai_win_mult must be >= 1, got {self.tenpai_win_mult}")
        if self.max_multiplier is not None and self.max_multiplier < 1:
            raise ValueError(
                f"max_multiplier must be None or >= 1, got {self.max_multiplier}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        d = asdict(self)
        d["extra_hooks"] = list(self.extra_hooks)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuleConfig:
        """Deserialize from a dictionary (e.g. loaded from JSON)."""
        valid_names = {f.name for f in fields(cls)}
        unknown = set(data.keys()) - valid_names
        if unknown:
            raise ValueError(f"Unknown RuleConfig field(s): {sorted(unknown)}")
        kwargs: Dict[str, Any] = dict(data)
        if "extra_hooks" in kwargs and kwargs["extra_hooks"] is not None:
            kwargs["extra_hooks"] = tuple(kwargs["extra_hooks"])
        return cls(**kwargs)

    def to_json(self, **json_kwargs: Any) -> str:
        """Serialize directly to a JSON string."""
        return json.dumps(self.to_dict(), **json_kwargs)

    @classmethod
    def from_json(cls, raw: str) -> RuleConfig:
        """Deserialize directly from a JSON string."""
        return cls.from_dict(json.loads(raw))
