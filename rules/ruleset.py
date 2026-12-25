# -*- coding: utf-8 -*-
"""RuleSet facade, hook registry, and win/tenpai/yaku/scoring helpers.

Implements the engine-facing API defined in docs/rules-v2.md §1–§6.
Uses `algo.eval.fast_core` C lookup tables when available, falling back cleanly
to pure-Python `algo.eval.v2`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

from rules.config import RuleConfig
from rules.presets import JINBEI_V1, get_preset
from rules.scoring import (
    ScoreTuple,
    Scorer,
    SettlementResult,
    gang_delta as _gang_delta,
    get_scorer,
)
from rules.tileset import PYID_TO_IDX, TileSet, get_tileset
from rules.yaku import HandContext, YakuEvaluator, YakuResult, get_yaku_evaluator


# ---------------------------------------------------------------------------
# Optional fast_core C backend with safe fallback to algo.eval.v2
# ---------------------------------------------------------------------------

try:
    from algo.eval import fast_core as _fast_core_mod
except Exception:
    _fast_core_mod = None

_FAST_CORE_LIB = None
_FAST_CORE_FAILED = False


def _get_fast_core():
    """Return `(fast_core_module, cdll_lib)` or `(None, None)` if unavailable."""
    global _FAST_CORE_LIB, _FAST_CORE_FAILED
    if _FAST_CORE_FAILED or _fast_core_mod is None:
        return None, None
    if _FAST_CORE_LIB is None:
        try:
            _FAST_CORE_LIB = _fast_core_mod._get_lib()
        except Exception:
            _FAST_CORE_FAILED = True
            return None, None
    return _fast_core_mod, _FAST_CORE_LIB


def _is_physical_win_python(
    closed_tiles: Sequence[int],
    n_melds: int,
    allow_seven_pairs: bool,
    strict_seven_pairs: bool,
) -> bool:
    """Pure-Python physical win fallback via `algo.eval.v2`."""
    from algo.eval import v2 as _v2

    if n_melds < 0 or n_melds > 4:
        return False
    if len(closed_tiles) != 3 * (4 - n_melds) + 2:
        return False

    if allow_seven_pairs and strict_seven_pairs:
        return bool(_v2.is_win_with_melds(list(closed_tiles), n_melds))

    if allow_seven_pairs and not strict_seven_pairs and n_melds == 0:
        counts: Dict[int, int] = {}
        for t in closed_tiles:
            counts[t] = counts.get(t, 0) + 1
        if all(c in (2, 4) for c in counts.values()):
            return True

    return bool(_v2._can_split(list(closed_tiles)))


# ---------------------------------------------------------------------------
# Lifecycle hook registry (docs/rules-v2.md §6.4)
# ---------------------------------------------------------------------------

OnGameStartHook = Callable[[Any, RuleConfig], Any]
LegalActionFilterHook = Callable[[Any, Any, RuleConfig], Any]
CanWinExtraHook = Callable[[Any, int, HandContext, RuleConfig], bool]
OnWinResolvedHook = Callable[[Any, Any, RuleConfig], Tuple[Any, bool]]


@dataclass(frozen=True)
class RuleHook:
    """Bundle of optional rule lifecycle hooks (any unset hook is a no-op)."""

    name: str
    on_game_start: Optional[OnGameStartHook] = None
    legal_action_filter: Optional[LegalActionFilterHook] = None
    can_win_extra: Optional[CanWinExtraHook] = None
    on_win_resolved: Optional[OnWinResolvedHook] = None


HOOKS: Dict[str, RuleHook] = {}


def register_hook(
    name: str,
    hook: Union[RuleHook, Mapping[str, Callable[..., Any]], Any, None] = None,
    *,
    on_game_start: Optional[OnGameStartHook] = None,
    legal_action_filter: Optional[LegalActionFilterHook] = None,
    can_win_extra: Optional[CanWinExtraHook] = None,
    on_win_resolved: Optional[OnWinResolvedHook] = None,
) -> RuleHook:
    """Register a named lifecycle hook bundle in `HOOKS`.

    Accepts a `RuleHook` instance, a dict mapping hook point names to callables,
    an object with matching attributes, or direct keyword arguments.
    """
    if isinstance(hook, RuleHook):
        resolved = hook if hook.name == name else RuleHook(
            name=name,
            on_game_start=hook.on_game_start,
            legal_action_filter=hook.legal_action_filter,
            can_win_extra=hook.can_win_extra,
            on_win_resolved=hook.on_win_resolved,
        )
    elif isinstance(hook, Mapping):
        valid_keys = {
            "on_game_start",
            "legal_action_filter",
            "can_win_extra",
            "on_win_resolved",
        }
        unknown = set(hook.keys()) - valid_keys
        if unknown:
            raise ValueError(f"Unknown hook point(s): {sorted(unknown)}")
        resolved = RuleHook(
            name=name,
            on_game_start=hook.get("on_game_start", on_game_start),
            legal_action_filter=hook.get("legal_action_filter", legal_action_filter),
            can_win_extra=hook.get("can_win_extra", can_win_extra),
            on_win_resolved=hook.get("on_win_resolved", on_win_resolved),
        )
    elif hook is not None:
        resolved = RuleHook(
            name=name,
            on_game_start=getattr(hook, "on_game_start", on_game_start),
            legal_action_filter=getattr(hook, "legal_action_filter", legal_action_filter),
            can_win_extra=getattr(hook, "can_win_extra", can_win_extra),
            on_win_resolved=getattr(hook, "on_win_resolved", on_win_resolved),
        )
    else:
        resolved = RuleHook(
            name=name,
            on_game_start=on_game_start,
            legal_action_filter=legal_action_filter,
            can_win_extra=can_win_extra,
            on_win_resolved=on_win_resolved,
        )

    HOOKS[name] = resolved
    return resolved


def get_hook(name: str) -> RuleHook:
    """Look up a registered lifecycle hook by name."""
    try:
        return HOOKS[name]
    except KeyError:
        raise KeyError(
            f"Unknown hook: {name!r}. Available: {sorted(HOOKS)}"
        ) from None


# ---------------------------------------------------------------------------
# Helper: convert meld list to tile count dictionary
# ---------------------------------------------------------------------------

def meld_counts_from_melds(melds: Sequence[Tuple[str, int]]) -> Dict[int, int]:
    """Compute `{pyid: count}` owned in `melds` (peng=3, any gang=4, chi=1 each)."""
    counts: Dict[int, int] = {}
    for mtype, mtile in melds:
        if mtype == "peng":
            counts[mtile] = counts.get(mtile, 0) + 3
        elif mtype in ("daiminkan", "buhang", "ankan", "gang"):
            counts[mtile] = counts.get(mtile, 0) + 4
        elif mtype == "chi":
            for t in (mtile, mtile + 1, mtile + 2):
                counts[t] = counts.get(t, 0) + 1
        else:
            raise ValueError(f"Unknown meld type: {mtype!r}")
    return counts


# ---------------------------------------------------------------------------
# RuleSet facade
# ---------------------------------------------------------------------------

class RuleSet:
    """Resolved rule bundle combining config, tileset, yaku evaluator, scorer, and hooks."""

    def __init__(
        self,
        config: RuleConfig,
        tileset: Optional[TileSet] = None,
        yaku_evaluator: Optional[YakuEvaluator] = None,
        scorer: Optional[Scorer] = None,
        hooks: Optional[Sequence[RuleHook]] = None,
    ) -> None:
        self.config: RuleConfig = config
        self.tileset: TileSet = (
            tileset if tileset is not None else get_tileset(config.tile_set)
        )
        self.yaku_evaluator: YakuEvaluator = (
            yaku_evaluator
            if yaku_evaluator is not None
            else get_yaku_evaluator(config.yaku_profile)
        )
        self.scorer: Scorer = (
            scorer if scorer is not None else get_scorer(config.scorer_profile)
        )
        self.hooks: Tuple[RuleHook, ...] = (
            tuple(hooks)
            if hooks is not None
            else tuple(get_hook(hname) for hname in config.extra_hooks)
        )

    def __repr__(self) -> str:
        return (
            f"RuleSet(name={self.config.name!r}, tile_set={self.tileset.name!r}, "
            f"yaku={self.config.yaku_profile!r}, scorer={self.config.scorer_profile!r})"
        )

    # ---- Wall construction ----

    def build_wall(self, seed: Optional[int] = None) -> list[int]:
        """Build a shuffled wall using this rule set's TileSet."""
        return self.tileset.build_wall(seed=seed)

    # ---- Lifecycle hooks (no-op defaults when self.hooks is empty) ----

    def run_on_game_start(self, state: Any) -> Any:
        for h in self.hooks:
            if h.on_game_start is not None:
                state = h.on_game_start(state, self.config)
        return state

    def run_legal_action_filter(self, state: Any, mask: Any) -> Any:
        for h in self.hooks:
            if h.legal_action_filter is not None:
                mask = h.legal_action_filter(state, mask, self.config)
        return mask

    def run_can_win_extra(self, state: Any, player_idx: int, hand: HandContext) -> bool:
        for h in self.hooks:
            if h.can_win_extra is not None:
                if not h.can_win_extra(state, player_idx, hand, self.config):
                    return False
        return True

    def run_on_win_resolved(self, state: Any, winners: Any) -> Tuple[Any, bool]:
        done = True
        for h in self.hooks:
            if h.on_win_resolved is not None:
                state, h_done = h.on_win_resolved(state, winners, self.config)
                done = done and bool(h_done)
        return state, done

    # ---- Win & Tenpai predicates ----

    def is_physical_win(self, closed_tiles: Sequence[int], n_melds: int = 0) -> bool:
        """Return True iff `closed_tiles` + `n_melds` forms a valid physical winning shape.

        Respects `tileset.valid_tile_mask`, `cfg.allow_seven_pairs`, and `cfg.strict_seven_pairs`.
        Uses C `fast_core.fc_is_win` when available (and all counts <= 4), otherwise falls back
        to pure-Python `algo.eval.v2`.
        """
        if n_melds < 0 or n_melds > 4:
            return False
        if len(closed_tiles) != 3 * (4 - n_melds) + 2:
            return False

        cfg = self.config
        mask = self.tileset.valid_tile_mask
        t2i = PYID_TO_IDX

        fc_mod, fc_lib = _get_fast_core()
        if fc_mod is not None and fc_lib is not None:
            c34 = fc_mod._CInt34()
            max_cnt = 0
            for t in closed_tiles:
                idx = t2i.get(t)
                if idx is None or not mask[idx]:
                    return False
                nv = c34[idx] + 1
                c34[idx] = nv
                if nv > max_cnt:
                    max_cnt = nv

            if max_cnt <= 4:
                allow_7p_c = 1 if (cfg.allow_seven_pairs and cfg.strict_seven_pairs) else 0
                if fc_lib.fc_is_win(c34, int(n_melds), allow_7p_c):
                    return True
                if cfg.allow_seven_pairs and not cfg.strict_seven_pairs and n_melds == 0:
                    return all(c34[k] in (0, 2, 4) for k in range(34))
                return False
            # Count > 4 (only reachable in mathematical wait checks when forbid_false_tenpai=False)
            return _is_physical_win_python(
                closed_tiles, n_melds, cfg.allow_seven_pairs, cfg.strict_seven_pairs
            )

        # Pure-Python fallback
        for t in closed_tiles:
            idx = t2i.get(t)
            if idx is None or not mask[idx]:
                return False
        return _is_physical_win_python(
            closed_tiles, n_melds, cfg.allow_seven_pairs, cfg.strict_seven_pairs
        )

    def can_win(
        self,
        closed_tiles: Sequence[int],
        melds: Sequence[Tuple[str, int]],
        is_locked: bool,
        win_type: str,
        is_tenhou: bool = False,
        is_rinshan: bool = False,
        is_chankan: bool = False,
        state: Any = None,
        player_idx: int = 0,
    ) -> bool:
        """Full win legality check (physical win + mandatory_tenpai exemptions + extra hooks)."""
        if win_type not in ("self", "ron"):
            raise ValueError(f"win_type must be 'self' or 'ron', got {win_type!r}")

        n_melds = len(melds)
        if not self.is_physical_win(closed_tiles, n_melds):
            return False

        cfg = self.config
        if cfg.mandatory_tenpai and not is_locked:
            bypassed = (
                (win_type == "self" and is_tenhou and cfg.tenhou_bypasses_tenpai)
                or (win_type == "self" and is_rinshan and cfg.rinshan_bypasses_tenpai)
            )
            if not bypassed:
                return False

        if self.hooks:
            hand_ctx = HandContext(
                closed_tiles=tuple(closed_tiles),
                melds=tuple(melds),
                win_tile=closed_tiles[-1] if closed_tiles else 0,
                win_type=win_type,
                is_locked=bool(is_locked),
                is_rinshan=bool(is_rinshan),
                is_chankan=bool(is_chankan),
                is_tenhou=bool(is_tenhou),
            )
            if not self.run_can_win_extra(state, player_idx, hand_ctx):
                return False

        return True

    def legal_waits(
        self,
        closed_tiles: Sequence[int],
        own_meld_counts_dict: Optional[Mapping[int, int]] = None,
        n_melds: int = 0,
    ) -> list[int]:
        """Return sorted list of legal winning tile pyids for a waiting hand.

        Checks every tile in `self.tileset.valid_pyids`. When `cfg.forbid_false_tenpai`
        is True, requires `own_total[t] = closed_count[t] + own_meld_counts[t] < 4`
        (forbidding 虚听 while permitting 空听 where remaining copies are outside own hand/melds).
        """
        if n_melds < 0 or n_melds > 4:
            return []
        if len(closed_tiles) != 3 * (4 - n_melds) + 1:
            return []

        cfg = self.config
        mask = self.tileset.valid_tile_mask
        t2i = PYID_TO_IDX
        own_meld_get = own_meld_counts_dict.get if own_meld_counts_dict else None
        waits: list[int] = []

        fc_mod, fc_lib = _get_fast_core()
        if fc_mod is not None and fc_lib is not None:
            c34 = fc_mod._CInt34()
            max_cnt = 0
            for t in closed_tiles:
                idx = t2i.get(t)
                if idx is None or not mask[idx]:
                    return []
                nv = c34[idx] + 1
                c34[idx] = nv
                if nv > max_cnt:
                    max_cnt = nv

            if max_cnt <= 4:
                allow_7p_c = 1 if (cfg.allow_seven_pairs and cfg.strict_seven_pairs) else 0
                non_strict_7p = (
                    cfg.allow_seven_pairs and not cfg.strict_seven_pairs and n_melds == 0
                )
                n_melds_i = int(n_melds)
                for t in self.tileset.valid_pyids:
                    idx = t2i[t]
                    own_total = c34[idx] + (own_meld_get(t, 0) if own_meld_get else 0)
                    if cfg.forbid_false_tenpai and own_total >= 4:
                        continue
                    if c34[idx] < 4:
                        c34[idx] += 1
                        won = bool(fc_lib.fc_is_win(c34, n_melds_i, allow_7p_c))
                        if not won and non_strict_7p:
                            won = all(c34[k] in (0, 2, 4) for k in range(34))
                        c34[idx] -= 1
                    else:
                        # c34[idx] == 4, reachable only when forbid_false_tenpai=False
                        won = _is_physical_win_python(
                            list(closed_tiles) + [t],
                            n_melds,
                            cfg.allow_seven_pairs,
                            cfg.strict_seven_pairs,
                        )
                    if won:
                        waits.append(t)
                return waits

        # Pure-Python fallback
        closed_counts: Dict[int, int] = {}
        for t in closed_tiles:
            idx = t2i.get(t)
            if idx is None or not mask[idx]:
                return []
            closed_counts[t] = closed_counts.get(t, 0) + 1

        buf = list(closed_tiles) + [0]
        for t in self.tileset.valid_pyids:
            own_total = closed_counts.get(t, 0) + (own_meld_get(t, 0) if own_meld_get else 0)
            if cfg.forbid_false_tenpai and own_total >= 4:
                continue
            buf[-1] = t
            if _is_physical_win_python(
                buf, n_melds, cfg.allow_seven_pairs, cfg.strict_seven_pairs
            ):
                waits.append(t)
        return waits

    def can_declare_tenpai(
        self,
        closed_tiles: Sequence[int],
        own_meld_counts_dict: Optional[Mapping[int, int]] = None,
        n_melds: int = 0,
        is_locked: bool = False,
    ) -> bool:
        """Return True iff the player is legally eligible to declare tenpai now."""
        cfg = self.config
        if not cfg.enable_tenpai:
            return False
        if is_locked:
            return False
        if not cfg.tenpai_after_meld and n_melds > 0:
            return False
        return len(self.legal_waits(closed_tiles, own_meld_counts_dict, n_melds)) > 0

    # ---- Yaku & Scoring delegation ----

    def evaluate_yaku(self, hand_ctx: HandContext) -> YakuResult:
        """Evaluate yaku multiplier, names, and bitmask for a winning hand."""
        return self.yaku_evaluator(hand_ctx, self.config)

    def gang_delta(
        self,
        gang_type: str,
        ganger: int,
        feeder: Optional[int] = None,
    ) -> ScoreTuple:
        """Return strictly zero-sum score delta for a completed gang event."""
        return _gang_delta(gang_type, ganger, feeder, self.config)

    def settle(
        self,
        win_type: str,
        winner: Optional[int] = None,
        dealer: Optional[int] = None,
        locked: Sequence[bool] = (False, False, False, False),
        gang_scores: Optional[Sequence[int]] = None,
        yaku_result: Optional[YakuResult] = None,
        tenpai_at_draw: Optional[Sequence[bool]] = None,
    ) -> SettlementResult:
        """Settle end-of-hand scores using this rule set's configured scorer."""
        return self.scorer(
            win_type,
            winner,
            dealer,
            locked,
            gang_scores,
            yaku_result,
            tenpai_at_draw,
            self.config,
        )


def resolve_ruleset(
    rules: Union[None, str, RuleConfig, RuleSet] = None,
) -> RuleSet:
    """Resolve `None | str | RuleConfig | RuleSet` into a `RuleSet`.

    Defaults to `jinbei_v1` when `rules is None` for full backward compatibility.
    """
    if rules is None:
        return RuleSet(JINBEI_V1)
    if isinstance(rules, RuleSet):
        return rules
    if isinstance(rules, str):
        return RuleSet(get_preset(rules))
    if isinstance(rules, RuleConfig):
        return RuleSet(rules)
    raise TypeError(
        f"rules must be None, preset name str, RuleConfig, or RuleSet; got {type(rules).__name__}"
    )
