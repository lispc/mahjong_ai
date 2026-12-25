# -*- coding: utf-8 -*-
"""Zero-sum scoring & gang ledger settlement (see docs/rules-v2.md §5, §6.1).

Zero third-party dependencies (pure Python stdlib).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

from rules.config import RuleConfig
from rules.yaku import YakuResult


ScoreTuple = Tuple[int, int, int, int]


@dataclass(frozen=True)
class SettlementResult:
    """End-of-hand score breakdown across all 4 seats."""

    scores: ScoreTuple
    win_scores: ScoreTuple
    gang_scores: ScoreTuple
    noten_scores: ScoreTuple
    yaku_names: Tuple[str, ...]
    multiplier: int


Scorer = Callable[
    [
        str,
        Optional[int],
        Optional[int],
        Sequence[bool],
        Optional[Sequence[int]],
        Optional[YakuResult],
        Optional[Sequence[bool]],
        RuleConfig,
    ],
    SettlementResult,
]


def _to_score4(seq: Optional[Sequence[int]]) -> ScoreTuple:
    if seq is None:
        return (0, 0, 0, 0)
    if len(seq) != 4:
        raise ValueError(f"Expected 4-element score sequence, got length {len(seq)}")
    return (int(seq[0]), int(seq[1]), int(seq[2]), int(seq[3]))


def gang_delta(
    gang_type: str,
    ganger: int,
    feeder: Optional[int],
    cfg: RuleConfig,
) -> ScoreTuple:
    """Compute strictly zero-sum score delta for a completed gang event.

    - 'daiminkan' (or legacy 'gang'): feeder pays `cfg.daiminkan_score` to ganger.
    - 'buhang': each of the 3 other players pays `cfg.buhang_score_each` to ganger.
    - 'ankan': each of the 3 other players pays `cfg.ankan_score_each` to ganger.
    """
    if not (0 <= ganger < 4):
        raise ValueError(f"ganger seat must be in 0..3, got {ganger}")

    deltas = [0, 0, 0, 0]
    if gang_type in ("daiminkan", "gang"):
        if feeder is None or not (0 <= feeder < 4) or feeder == ganger:
            raise ValueError(
                f"daiminkan requires valid feeder != ganger (0..3), got feeder={feeder}, ganger={ganger}"
            )
        amt = int(cfg.daiminkan_score)
        deltas[ganger] += amt
        deltas[feeder] -= amt
    elif gang_type == "buhang":
        each = int(cfg.buhang_score_each)
        for i in range(4):
            deltas[i] = 3 * each if i == ganger else -each
    elif gang_type == "ankan":
        each = int(cfg.ankan_score_each)
        for i in range(4):
            deltas[i] = 3 * each if i == ganger else -each
    else:
        raise ValueError(f"Unknown gang_type: {gang_type!r}")

    res = (deltas[0], deltas[1], deltas[2], deltas[3])
    assert sum(res) == 0, f"gang_delta must be zero-sum, got {res}"
    return res


def _score_v1_proxy(
    win_type: str,
    winner: Optional[int],
    dealer: Optional[int],
    locked: Sequence[bool],
    gang_scores: Optional[Sequence[int]],
    yaku_result: Optional[YakuResult],
    tenpai_at_draw: Optional[Sequence[bool]],
    cfg: RuleConfig,
) -> SettlementResult:
    """Legacy v1 score-proxy (docs/eval-protocol.md §1).

    Self-draw: winner +3, others 0 (intentionally non-zero-sum, matching v1 history).
    Ron: winner +1, dealer -1, others 0.
    Draw: all 0.
    """
    win_scores = [0, 0, 0, 0]
    noten_scores: ScoreTuple = (0, 0, 0, 0)
    raw_gang = _to_score4(gang_scores)
    eff_gang: ScoreTuple = (
        (0, 0, 0, 0) if (win_type == "draw" and not cfg.gang_survives_draw) else raw_gang
    )

    if win_type == "self":
        if winner is None or not (0 <= winner < 4):
            raise ValueError(f"Invalid winner seat for self win: {winner}")
        win_scores[winner] = 3
        yaku_names = yaku_result.yaku_names if yaku_result is not None else ("平胡",)
        mult = yaku_result.multiplier if yaku_result is not None else 1
    elif win_type == "ron":
        if (
            winner is None
            or dealer is None
            or not (0 <= winner < 4)
            or not (0 <= dealer < 4)
            or winner == dealer
        ):
            raise ValueError(f"Invalid winner/dealer for ron: winner={winner}, dealer={dealer}")
        win_scores[winner] = 1
        win_scores[dealer] = -1
        yaku_names = yaku_result.yaku_names if yaku_result is not None else ("平胡",)
        mult = yaku_result.multiplier if yaku_result is not None else 1
    elif win_type == "draw":
        yaku_names = ()
        mult = 0
    else:
        raise ValueError(f"Unknown win_type: {win_type!r}")

    ws = (win_scores[0], win_scores[1], win_scores[2], win_scores[3])
    scores = (
        ws[0] + eff_gang[0] + noten_scores[0],
        ws[1] + eff_gang[1] + noten_scores[1],
        ws[2] + eff_gang[2] + noten_scores[2],
        ws[3] + eff_gang[3] + noten_scores[3],
    )
    return SettlementResult(
        scores=scores,
        win_scores=ws,
        gang_scores=eff_gang,
        noten_scores=noten_scores,
        yaku_names=yaku_names,
        multiplier=mult,
    )


def _score_jinbei_v2(
    win_type: str,
    winner: Optional[int],
    dealer: Optional[int],
    locked: Sequence[bool],
    gang_scores: Optional[Sequence[int]],
    yaku_result: Optional[YakuResult],
    tenpai_at_draw: Optional[Sequence[bool]],
    cfg: RuleConfig,
) -> SettlementResult:
    """Strictly zero-sum Jinbei v2 settlement per docs/rules-v2.md §5."""
    if len(locked) != 4:
        raise ValueError(f"locked must have length 4, got {len(locked)}")

    win_scores = [0, 0, 0, 0]
    noten_scores = [0, 0, 0, 0]
    raw_gang = _to_score4(gang_scores)
    eff_gang: ScoreTuple = (
        (0, 0, 0, 0) if (win_type == "draw" and not cfg.gang_survives_draw) else raw_gang
    )

    if win_type == "self":
        if winner is None or not (0 <= winner < 4):
            raise ValueError(f"Invalid winner seat for self win: {winner}")
        mult = yaku_result.multiplier if yaku_result is not None else 1
        yaku_names = yaku_result.yaku_names if yaku_result is not None else ("平胡",)
        f_unit = mult * int(cfg.base_win_unit)
        for i in range(4):
            win_scores[i] = 3 * f_unit if i == winner else -f_unit
    elif win_type == "ron":
        if (
            winner is None
            or dealer is None
            or not (0 <= winner < 4)
            or not (0 <= dealer < 4)
            or winner == dealer
        ):
            raise ValueError(f"Invalid winner/dealer for ron: winner={winner}, dealer={dealer}")
        mult = yaku_result.multiplier if yaku_result is not None else 1
        yaku_names = yaku_result.yaku_names if yaku_result is not None else ("平胡",)
        f_unit = mult * int(cfg.base_win_unit)
        # 一包三: yibaosan_enabled & winner locked & dealer NOT locked
        if cfg.yibaosan_enabled and bool(locked[winner]) and not bool(locked[dealer]):
            win_scores[winner] = 3 * f_unit
            win_scores[dealer] = -3 * f_unit
        else:
            win_scores[winner] = f_unit
            win_scores[dealer] = -f_unit
    elif win_type == "draw":
        mult = 0
        yaku_names = ()
        if cfg.draw_noten_penalty and tenpai_at_draw is not None:
            if len(tenpai_at_draw) != 4:
                raise ValueError(
                    f"tenpai_at_draw must have length 4, got {len(tenpai_at_draw)}"
                )
            flags = [bool(x) for x in tenpai_at_draw]
            k = sum(flags)
            if k in (1, 2, 3):
                pool = int(cfg.draw_noten_pool)
                if pool % k != 0 or pool % (4 - k) != 0:
                    raise ValueError(
                        f"draw_noten_pool={pool} must be divisible by k={k} and 4-k={4 - k}"
                    )
                gain = pool // k
                loss = pool // (4 - k)
                for i in range(4):
                    noten_scores[i] = gain if flags[i] else -loss
    else:
        raise ValueError(f"Unknown win_type: {win_type!r}")

    ws = (win_scores[0], win_scores[1], win_scores[2], win_scores[3])
    ns = (noten_scores[0], noten_scores[1], noten_scores[2], noten_scores[3])
    scores = (
        ws[0] + eff_gang[0] + ns[0],
        ws[1] + eff_gang[1] + ns[1],
        ws[2] + eff_gang[2] + ns[2],
        ws[3] + eff_gang[3] + ns[3],
    )
    assert sum(scores) == 0, f"jinbei_v2 settlement must be zero-sum, got {scores}"

    return SettlementResult(
        scores=scores,
        win_scores=ws,
        gang_scores=eff_gang,
        noten_scores=ns,
        yaku_names=yaku_names,
        multiplier=mult,
    )


SCORERS: Dict[str, Scorer] = {
    "v1_proxy": _score_v1_proxy,
    "jinbei_v2": _score_jinbei_v2,
}


def register_scorer(name: str, fn: Scorer) -> None:
    """Register a custom hand settlement scorer under `name`."""
    SCORERS[name] = fn


def get_scorer(name: str) -> Scorer:
    """Look up a registered scorer by name."""
    try:
        return SCORERS[name]
    except KeyError:
        raise KeyError(
            f"Unknown scorer: {name!r}. Available: {sorted(SCORERS)}"
        ) from None


def settle_hand(
    win_type: str,
    winner: Optional[int],
    dealer: Optional[int],
    locked: Sequence[bool],
    gang_scores: Optional[Sequence[int]],
    yaku_result: Optional[YakuResult],
    tenpai_at_draw: Optional[Sequence[bool]],
    cfg: RuleConfig,
) -> SettlementResult:
    """Settle a hand using the scorer configured in `cfg.scorer_profile`."""
    scorer = get_scorer(cfg.scorer_profile)
    return scorer(
        win_type,
        winner,
        dealer,
        locked,
        gang_scores,
        yaku_result,
        tenpai_at_draw,
        cfg,
    )
