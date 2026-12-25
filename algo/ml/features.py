# -*- coding: utf-8 -*-
"""Observable game-state tracking & ML feature extractors for `jinbei_v2`.

Strict ZERO-LEAKAGE design:
  - `V2ObservableTracker` ONLY processes public messages (`put`, `meld`, `tenpai`)
    and own actions (`init_tiles`, `add`, `next`). It NEVER reads opponent hands,
    wall order, or any oracle attribute.
  - All tile mappings match `algo.eval.fast_core.TILE_TO_IDX` / `IDX_TO_TILE`
    and `algo.agents.v2_rule_agent._V2TrackedAgent` 100% identically.

Provides 4 modular feature extractors:
  1. Route 1A (Tabular Per-(Opp, Tile) Risk): `extract_opp_tile_risk_features`
  2. Route 1A-NN (Opponent Sequence + Per-Tile Tensor): `extract_opp_seq_features`
  3. Route 1B (Post-Discard 13-Tile State Value): `extract_post_discard_value_features`
  4. Route 3 (Suit-Isolated End-to-End Spatial Tensor): `extract_e2e_features`
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from algo.eval import fast_core
from rules.presets import JINBEI_V2
from rules.ruleset import RuleSet, resolve_ruleset

_T2I = fast_core.TILE_TO_IDX
_I2T = fast_core.IDX_TO_TILE
_TURN_NORM_SCALE = 105.0  # ~84 wall draws + ~21 self draws in jinbei_v2
_SEQ_PAD_IDX = 34


def _suit_of_idx(idx: int) -> int:
    """Return 0 (万), 1 (条), 2 (筒), or 3 (字)."""
    return idx // 9 if idx < 27 else 3


def _meld_tile_count(mtype: str) -> int:
    if mtype == 'peng':
        return 3
    if mtype in ('daiminkan', 'buhang', 'ankan', 'gang'):
        return 4
    return 0


# ---------------------------------------------------------------------------
# Purely Observable Game State Tracker
# ---------------------------------------------------------------------------


class OppState:
    """Complete observable state of a single opponent."""

    __slots__ = (
        'name',
        'discards',
        'discard_counts',
        'decl_tile',
        'decl_turn',
        'locked',
        'post_lock_safe_mask',
        'open_melds',
        'n_ankan',
        'gang_score',
    )

    def __init__(self, name: str, init_gang_score: int = 0) -> None:
        self.name: str = name
        # Ordered list of (tile_idx 0..33, turn_idx, is_after_lock)
        self.discards: List[Tuple[int, int, bool]] = []
        self.discard_counts: List[int] = [0] * 34
        self.decl_tile: int = -1
        self.decl_turn: int = -1
        self.locked: bool = False
        self.post_lock_safe_mask: int = 0
        # List of (mtype, tile_idx 0..33)
        self.open_melds: List[Tuple[str, int]] = []
        self.n_ankan: int = 0
        self.gang_score: int = int(init_gang_score)


class V2ObservableTracker:
    """Tracks complete observable game state for one player in `jinbei_v2`.

    Event ordering in `driver/engine.py` under `jinbei_v2` (`tenpai_fail_on_ron=True`):
      1. Discarder discards `d`.
      2. Ron check runs first (if someone rons, game ends; tenpai fails).
      3. If no ron and discarder declared tenpai, `Message(sender, 'tenpai', None)`
         is delivered to ALL agents BEFORE `meld` (if claimed) or `put` (if passed).
      4. Then either `Message(claimer, 'meld', {'type': 'daiminkan'|'peng', 'tile': d})`
         is delivered to all agents, OR `Message(discarder, 'put', d)` is delivered to
         all other agents.

    Matches `_V2TrackedAgent.post_lock_safe_mask`, `used`, and `wall_rem` 100% identically.
    """

    def __init__(self, self_name: str, ruleset=None) -> None:
        self.self_name: str = self_name
        self.ruleset: RuleSet = resolve_ruleset(ruleset if ruleset is not None else JINBEI_V2)
        self.cfg = self.ruleset.config
        self.n_tiles: int = len(self.ruleset.tileset.valid_pyids)
        self.init_wall_rem: int = max(
            0, self.ruleset.tileset.wall_size - 52 - self.cfg.dead_wall_size
        )
        self._players_order: Optional[Tuple[str, ...]] = None
        self.reset()

    def on_rules(self, ruleset) -> None:
        self.ruleset = resolve_ruleset(ruleset)
        self.cfg = self.ruleset.config
        self.n_tiles = len(self.ruleset.tileset.valid_pyids)
        self.init_wall_rem = max(
            0, self.ruleset.tileset.wall_size - 52 - self.cfg.dead_wall_size
        )

    def set_players_order(self, players_order: Sequence[str]) -> None:
        """Set public table seating order `[seat0, seat1, seat2, seat3]` (CCW)."""
        order = tuple(players_order)
        self._players_order = order
        if self.self_name in order:
            me = order.index(self.self_name)
            n = len(order)
            for off in range(1, n):
                p = order[(me + off) % n]
                self._ensure_opp(p)
            if self.turn_idx == 0 and self._next_actor is None:
                self._next_actor = order[0]

    def reset(self, cur: Optional[Sequence[int]] = None, players_order: Optional[Sequence[str]] = None) -> None:
        self.cur: List[int] = list(cur) if cur is not None else []
        self.melds: List[Tuple[str, int]] = []
        self.locked: bool = False
        self.own_discards: List[Tuple[int, int]] = []  # (tile_idx, turn_idx)
        self.own_gang_score: int = 0
        self.wall_rem: int = self.init_wall_rem
        self.turn_idx: int = 0

        self.used: List[int] = [0] * 34
        mask = self.ruleset.tileset.valid_tile_mask
        for i in range(34):
            if not mask[i]:
                self.used[i] = 4

        self.opp_hidden_ankans: int = 0
        self._opps: Dict[str, OppState] = {}
        self._seat_order_seen: List[str] = []
        self._unseen_opp_gang_delta: int = 0

        self._last_self_discard: Optional[int] = None
        self._pending_self_discard_safe: Optional[Tuple[int, frozenset]] = None
        self._pending_peng_player: Optional[str] = None
        self._pending_decl_player: Optional[str] = None
        self._next_actor: Optional[str] = None

        if players_order is not None:
            self.set_players_order(players_order)
        elif self._players_order is not None:
            self.set_players_order(self._players_order)

    def _ensure_opp(self, opp_name: str) -> OppState:
        st = self._opps.get(opp_name)
        if st is None:
            st = OppState(opp_name, init_gang_score=self._unseen_opp_gang_delta)
            self._opps[opp_name] = st
        return st

    def _note_opp_seen(self, opp_name: str) -> None:
        if opp_name != self.self_name:
            self._ensure_opp(opp_name)
            if opp_name not in self._seat_order_seen:
                self._seat_order_seen.append(opp_name)

    def _ccw_next(self, player_name: str) -> Optional[str]:
        if self._players_order and player_name in self._players_order:
            idx = self._players_order.index(player_name)
            return self._players_order[(idx + 1) % len(self._players_order)]
        return None

    def _apply_gang_delta_all(self, ganger: str, each: int) -> None:
        if each == 0:
            return
        if ganger != self.self_name:
            self._ensure_opp(ganger)
        if ganger == self.self_name:
            self.own_gang_score += 3 * each
        else:
            self.own_gang_score -= each
        for name, opp in self._opps.items():
            if name == ganger:
                opp.gang_score += 3 * each
            else:
                opp.gang_score -= each
        self._unseen_opp_gang_delta -= each

    def _apply_daiminkan_delta(self, ganger: str, feeder: Optional[str], amt: int) -> None:
        if amt == 0:
            return
        if ganger == self.self_name:
            self.own_gang_score += amt
        else:
            self._ensure_opp(ganger).gang_score += amt
        if feeder is not None and feeder != ganger:
            if feeder == self.self_name:
                self.own_gang_score -= amt
            else:
                self._ensure_opp(feeder).gang_score -= amt

    def flush_self_discard_safe(self) -> None:
        """If our previous discard survived without any ron, mark it post-lock safe."""
        if self._pending_self_discard_safe is None:
            return
        idx, locked_snap = self._pending_self_discard_safe
        self._pending_self_discard_safe = None
        if self.cfg.auto_ron and self.cfg.tenpai_gang_mode == 'none':
            bit = 1 << idx
            for k in locked_snap:
                opp = self._ensure_opp(k)
                opp.post_lock_safe_mask |= bit

    def _mark_post_lock_safe_for_discard(self, discarder: str, idx: int, is_decl: bool) -> None:
        cfg = self.cfg
        if not (cfg.auto_ron and cfg.tenpai_gang_mode == 'none'):
            return
        bit = 1 << idx
        if is_decl:
            for name, opp in self._opps.items():
                if opp.locked and name != discarder:
                    opp.post_lock_safe_mask |= bit
            if (discarder != self.self_name
                    and (not cfg.mandatory_tenpai)
                    and cfg.auto_tsumo):
                self._ensure_opp(discarder).post_lock_safe_mask |= bit
        else:
            for name, opp in self._opps.items():
                if not opp.locked:
                    continue
                if name != discarder:
                    opp.post_lock_safe_mask |= bit
                elif cfg.auto_tsumo:
                    opp.post_lock_safe_mask |= bit

    def sync_own_state(self, cur: Sequence[int], melds: Sequence[Tuple[str, int]]) -> None:
        self.cur = list(cur)
        self.melds = list(melds)

    def on_add(self, tile_val: int, cur_after: Optional[Sequence[int]] = None) -> None:
        """Update tracker when self draws `tile_val`."""
        self.flush_self_discard_safe()
        self.wall_rem = max(0, self.wall_rem - 1)
        self.turn_idx += 1
        if self.locked:
            idx = _T2I[tile_val]
            self._last_self_discard = tile_val
            self.used[idx] += 1
            self.own_discards.append((idx, self.turn_idx))
            self._next_actor = self._ccw_next(self.self_name)
        else:
            self._last_self_discard = None
            self._next_actor = self.self_name
        if cur_after is not None:
            self.cur = list(cur_after)
        else:
            self.cur.append(tile_val)

    def on_self_discard(self, tile_val: int, cur_after: Optional[Sequence[int]] = None) -> None:
        """Update tracker when self discards `tile_val` (unlocked turn)."""
        idx = _T2I[tile_val]
        self.turn_idx += 1
        self.used[idx] += 1
        self.own_discards.append((idx, self.turn_idx))
        self._last_self_discard = tile_val
        locked_now = self.locked_opps
        if locked_now:
            self._pending_self_discard_safe = (idx, frozenset(locked_now))
        else:
            self._pending_self_discard_safe = None
        if self._pending_peng_player == self.self_name:
            self._pending_peng_player = None
        self._next_actor = self._ccw_next(self.self_name)
        if cur_after is not None:
            self.cur = list(cur_after)
        elif tile_val in self.cur:
            self.cur.remove(tile_val)

    def on_msg(
        self,
        msg,
        own_melds: Optional[Sequence[Tuple[str, int]]] = None,
        cur_now: Optional[Sequence[int]] = None,
    ) -> None:
        """Process an observable engine `Message` (`put`, `meld`, `tenpai`)."""
        mtype_outer = msg.type
        if mtype_outer == 'put':
            self.flush_self_discard_safe()
            sender = msg.sender
            t = msg.data
            idx = _T2I[t]
            self._note_opp_seen(sender)
            self.turn_idx += 1
            self.used[idx] += 1
            opp = self._ensure_opp(sender)

            if self._pending_peng_player == sender:
                self._pending_peng_player = None
            else:
                self.wall_rem = max(0, self.wall_rem - 1)

            is_decl = (self._pending_decl_player == sender)
            if is_decl:
                self._pending_decl_player = None
                opp.decl_tile = idx
                opp.decl_turn = self.turn_idx
                is_after_lock = False
            else:
                is_after_lock = bool(opp.locked)

            opp.discards.append((idx, self.turn_idx, is_after_lock))
            opp.discard_counts[idx] += 1
            self._mark_post_lock_safe_for_discard(sender, idx, is_decl=is_decl)
            self._last_self_discard = None
            self._next_actor = self._ccw_next(sender)

        elif mtype_outer == 'meld':
            self.flush_self_discard_safe()
            sender = msg.sender
            mtype = msg.data['type']
            t = msg.data['tile']
            self._note_opp_seen(sender)

            if mtype == 'peng':
                idx = _T2I[t]
                self.turn_idx += 1
                decl_p = self._pending_decl_player
                self._pending_decl_player = None
                if decl_p is not None and decl_p != self.self_name:
                    dopp = self._ensure_opp(decl_p)
                    dopp.decl_tile = idx
                    dopp.decl_turn = self.turn_idx
                    dopp.discards.append((idx, self.turn_idx, False))
                    dopp.discard_counts[idx] += 1
                    self._mark_post_lock_safe_for_discard(decl_p, idx, is_decl=True)
                else:
                    if (self.cfg.auto_ron
                            and self.cfg.auto_tsumo
                            and self.cfg.tenpai_gang_mode == 'none'):
                        bit = 1 << idx
                        for opp in self._opps.values():
                            if opp.locked:
                                opp.post_lock_safe_mask |= bit

                if sender == self.self_name:
                    self.used[idx] += 3
                    if self._pending_peng_player is None:
                        self.wall_rem = max(0, self.wall_rem - 1)
                    if own_melds is not None:
                        self.melds = list(own_melds)
                    if cur_now is not None:
                        self.cur = list(cur_now)
                else:
                    opp = self._ensure_opp(sender)
                    opp.open_melds.append(('peng', idx))
                    if self._last_self_discard == t:
                        self.used[idx] += 2
                    else:
                        self.used[idx] += 3
                        if self._pending_peng_player is None:
                            self.wall_rem = max(0, self.wall_rem - 1)

                self._pending_peng_player = sender
                self._last_self_discard = None
                self._next_actor = sender

            elif mtype in ('daiminkan', 'gang'):
                idx = _T2I[t]
                self.turn_idx += 1
                decl_p = self._pending_decl_player
                self._pending_decl_player = None

                # Determine observable feeder for exact daiminkan gang score
                if decl_p is not None:
                    feeder = decl_p
                elif self._last_self_discard == t:
                    feeder = self.self_name
                elif self._pending_peng_player is not None:
                    feeder = self._pending_peng_player
                elif self._next_actor is not None and self._next_actor != sender:
                    feeder = self._next_actor
                else:
                    feeder = None
                self._apply_daiminkan_delta(sender, feeder, int(self.cfg.daiminkan_score))

                if decl_p is not None and decl_p != self.self_name:
                    dopp = self._ensure_opp(decl_p)
                    dopp.decl_tile = idx
                    dopp.decl_turn = self.turn_idx
                    dopp.discards.append((idx, self.turn_idx, False))
                    dopp.discard_counts[idx] += 1
                    self._mark_post_lock_safe_for_discard(decl_p, idx, is_decl=True)
                else:
                    if (self.cfg.auto_ron
                            and self.cfg.auto_tsumo
                            and self.cfg.tenpai_gang_mode == 'none'):
                        bit = 1 << idx
                        for opp in self._opps.values():
                            if opp.locked:
                                opp.post_lock_safe_mask |= bit

                if sender == self.self_name:
                    self.used[idx] += 4
                    if self._pending_peng_player is None:
                        self.wall_rem = max(0, self.wall_rem - 1)
                    if own_melds is not None:
                        self.melds = list(own_melds)
                    if cur_now is not None:
                        self.cur = list(cur_now)
                else:
                    opp = self._ensure_opp(sender)
                    opp.open_melds.append(('daiminkan', idx))
                    if self._last_self_discard == t:
                        self.used[idx] += 3
                    else:
                        self.used[idx] += 4
                        if self._pending_peng_player is None:
                            self.wall_rem = max(0, self.wall_rem - 1)

                self._pending_peng_player = None
                self._last_self_discard = None
                self._next_actor = sender

            elif mtype == 'buhang':
                idx = _T2I[t]
                self.turn_idx += 1
                self._apply_gang_delta_all(sender, int(self.cfg.buhang_score_each))

                if (self.cfg.allow_chankan_buhang
                        and self.cfg.auto_ron
                        and self.cfg.tenpai_gang_mode == 'none'):
                    bit = 1 << idx
                    for name, opp in self._opps.items():
                        if opp.locked and name != sender:
                            opp.post_lock_safe_mask |= bit

                self.used[idx] += 1
                if sender == self.self_name:
                    if own_melds is not None:
                        self.melds = list(own_melds)
                    if cur_now is not None:
                        self.cur = list(cur_now)
                else:
                    self.wall_rem = max(0, self.wall_rem - 1)
                    opp = self._ensure_opp(sender)
                    upgraded = False
                    for mi, (mt, midx) in enumerate(opp.open_melds):
                        if mt == 'peng' and midx == idx:
                            opp.open_melds[mi] = ('buhang', idx)
                            upgraded = True
                            break
                    if not upgraded:
                        opp.open_melds.append(('buhang', idx))

                self._pending_peng_player = None
                self._last_self_discard = None
                self._next_actor = sender

            elif mtype == 'ankan':
                self.turn_idx += 1
                self._apply_gang_delta_all(sender, int(self.cfg.ankan_score_each))
                if sender == self.self_name:
                    if t is not None:
                        self.used[_T2I[t]] += 4
                    if own_melds is not None:
                        self.melds = list(own_melds)
                    if cur_now is not None:
                        self.cur = list(cur_now)
                else:
                    opp = self._ensure_opp(sender)
                    opp.n_ankan += 1
                    if t is not None:
                        self.used[_T2I[t]] += 4
                    else:
                        self.opp_hidden_ankans += 1
                    self.wall_rem = max(0, self.wall_rem - 1)

                self._pending_peng_player = None
                self._last_self_discard = None
                self._next_actor = sender

        elif mtype_outer == 'tenpai':
            self.flush_self_discard_safe()
            sender = msg.sender
            if sender != self.self_name:
                self._note_opp_seen(sender)
                opp = self._ensure_opp(sender)
                opp.locked = True
                self._pending_decl_player = sender
            else:
                self.locked = True
                self._pending_decl_player = None

    # ---- Query helpers ----

    @property
    def locked_opps(self) -> set:
        return {name for name, opp in self._opps.items() if opp.locked}

    @property
    def post_lock_safe_mask(self) -> Dict[str, int]:
        """Dict `{opp_name: 34-bit mask}` for locked opps (matches `_V2TrackedAgent`)."""
        return {name: opp.post_lock_safe_mask for name, opp in self._opps.items() if opp.locked}

    def get_opp(self, opp_name: str) -> OppState:
        return self._ensure_opp(opp_name)

    def opponents_ccw(self) -> List[str]:
        """Return opponent names in counterclockwise order `(right, across, left)`."""
        if self._players_order and self.self_name in self._players_order:
            me = self._players_order.index(self.self_name)
            n = len(self._players_order)
            return [self._players_order[(me + off) % n] for off in range(1, n)]
        ordered = [p for p in self._seat_order_seen if p in self._opps]
        for p in self._opps:
            if p not in ordered:
                ordered.append(p)
        return ordered[:3]

    def opponent_slots_ccw(self) -> List[Optional[OppState]]:
        """Always return a 3-element list `[right, across, left]` (None if unseen)."""
        names = self.opponents_ccw()
        slots: List[Optional[OppState]] = [self._opps.get(n) for n in names[:3]]
        while len(slots) < 3:
            slots.append(None)
        return slots

    def own_hand_c34(self, cur: Optional[Sequence[int]] = None) -> List[int]:
        c = [0] * 34
        src = self.cur if cur is None else cur
        for t in src:
            c[_T2I[t]] += 1
        return c

    def own_melds_c34(self, melds: Optional[Sequence[Tuple[str, int]]] = None) -> List[int]:
        c = [0] * 34
        src = self.melds if melds is None else melds
        for mtype, mtile in src:
            idx = _T2I[mtile]
            if mtype == 'peng':
                c[idx] += 3
            elif mtype in ('daiminkan', 'buhang', 'ankan', 'gang'):
                c[idx] += 4
            elif mtype == 'chi':
                c[idx] += 1
                c[idx + 1] += 1
                c[idx + 2] += 1
        return c

    def visible_counts(self, cur: Optional[Sequence[int]] = None) -> List[int]:
        """Exact `visible[34]` counts (discards + open melds + own hand + own ankans)."""
        c_hand = self.own_hand_c34(cur)
        u = self.used
        return [min(4, u[i] + c_hand[i]) for i in range(34)]


# ---------------------------------------------------------------------------
# Shared helper: Suji & opponent discard temporal statistics
# ---------------------------------------------------------------------------


def _suji_flags(t: int, opp: OppState) -> Tuple[float, float, float, float, float]:
    """Return `(is_post_lock_suji, is_pre_lock_suji, is_double_suji, is_half_suji, post_lock_suji_sides)`."""
    if t >= 27:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    r = t % 9
    mask = opp.post_lock_safe_mask if opp.locked else 0
    dc = opp.discard_counts

    pl_lo = bool(opp.locked and r >= 3 and ((mask >> (t - 3)) & 1))
    pl_hi = bool(opp.locked and r <= 5 and ((mask >> (t + 3)) & 1))
    pr_lo = bool(r >= 3 and dc[t - 3] > 0)
    pr_hi = bool(r <= 5 and dc[t + 3] > 0)
    any_lo = pl_lo or pr_lo
    any_hi = pl_hi or pr_hi

    if r <= 2:
        is_pl_suji = 1.0 if pl_hi else 0.0
        is_pr_suji = 1.0 if pr_hi else 0.0
        is_dbl = 0.0
        is_half = 0.0
        pl_sides = 1.0 if pl_hi else 0.0
    elif r >= 6:
        is_pl_suji = 1.0 if pl_lo else 0.0
        is_pr_suji = 1.0 if pr_lo else 0.0
        is_dbl = 0.0
        is_half = 0.0
        pl_sides = 1.0 if pl_lo else 0.0
    else:
        is_pl_suji = 1.0 if (pl_lo and pl_hi) else 0.0
        is_pr_suji = 1.0 if (pr_lo and pr_hi) else 0.0
        is_dbl = 1.0 if (any_lo and any_hi) else 0.0
        is_half = 1.0 if (any_lo != any_hi) else 0.0
        pl_sides = 0.5 * (int(pl_lo) + int(pl_hi))

    return is_pl_suji, is_pr_suji, is_dbl, is_half, pl_sides


def _opp_discard_turn_bounds(opp: OppState) -> Tuple[List[float], List[float]]:
    """Return `(earliest_turn_norm[34], latest_turn_norm[34])` for opp discards."""
    early = [1.5] * 34
    late = [-0.5] * 34
    inv_scale = 1.0 / _TURN_NORM_SCALE
    for tidx, turn_i, _after in opp.discards:
        tn = turn_i * inv_scale
        if tn < early[tidx]:
            early[tidx] = tn
        if tn > late[tidx]:
            late[tidx] = tn
    return early, late


def _opp_suit_stats(opp: OppState) -> Tuple[List[int], List[int], int, int]:
    """Return `(suit_disc_cnt[4], suit_meld_cnt[4], n_discards, n_open_melds)`."""
    s_disc = [0, 0, 0, 0]
    for tidx, _turn_i, _after in opp.discards:
        s_disc[_suit_of_idx(tidx)] += 1
    s_meld = [0, 0, 0, 0]
    for _mt, tidx in opp.open_melds:
        s_meld[_suit_of_idx(tidx)] += 1
    return s_disc, s_meld, len(opp.discards), len(opp.open_melds)


def _compute_heur_priors_for_opp(
    tracker: V2ObservableTracker,
    agent,
    opp_name: str,
    vis: List[int],
    c_hand: List[int],
) -> Tuple[List[float], List[float], List[float]]:
    """Compute `(heur_p_ron_j[34], heur_avg_f_j[34], heur_p_dmk_j[34])` for one opp."""
    probs_j = [0.0] * 34
    exp_f_j = [1.0] * 34
    p_dmk_j = [0.0] * 34

    opp = tracker.get_opp(opp_name)
    if agent is not None and hasattr(agent, '_compute_opp_tile_hazards'):
        _p_tp, avg_f, probs_j, exp_f_j = agent._compute_opp_tile_hazards(
            opp_name, vis, sequence_only=False
        )
        if _p_tp <= 0.0:
            exp_f_j = [float(avg_f)] * 34

    # Daiminkan-feed probability prior (matching V2ScoreDPAgent._estimate_opp_risks)
    if not opp.locked and tracker.wall_rem > 0:
        nt = tracker.n_tiles
        rem_total = sum(max(0, 4 - vis[k]) for k in range(nt)) - 4 * tracker.opp_hidden_ankans
        M = float(max(12, rem_total))
        prog = 1.0 - min(1.0, tracker.wall_rem / max(1.0, float(tracker.init_wall_rem)))
        ht_boost = 1.0 + 0.45 * prog
        nm_p = len(opp.open_melds) + opp.n_ankan
        h_p = max(1, 13 - 3 * nm_p)
        if h_p >= 3 and M >= 3.0:
            pt = (h_p / M) * ((h_p - 1.0) / (M - 1.0)) * ((h_p - 2.0) / (M - 2.0))
            for i in range(nt):
                if opp.discard_counts[i] > 0:
                    continue
                if tracker.used[i] == 0 and c_hand[i] <= 1:
                    boost = ht_boost if (i >= 27 or (i % 9) in (0, 8)) else 1.0
                    p_dmk_j[i] = min(0.25, pt * boost)

    return probs_j, exp_f_j, p_dmk_j


# ---------------------------------------------------------------------------
# Feature Extractor 1 (Route 1A — Tabular Per-(Opp, Tile) Risk Features)
# ---------------------------------------------------------------------------


TILE_RISK_FEAT_NAMES: List[str] = [
    # Tile intrinsic (7)
    'is_honor',
    'is_terminal',
    'is_28',
    'is_37',
    'is_46',
    'is_5',
    'dist_from_5',
    # Visibility & Kabe (11)
    'vis_self',
    'vis_t',
    'vis_m2',
    'vis_m1',
    'vis_p1',
    'vis_p2',
    'min_kabe_left',
    'min_kabe_right',
    'kanchan_kabe',
    'wall_rem_norm',
    'rem_copies_est',
    # Opp-specific defense (8)
    'is_post_lock_safe',
    'is_opp_genbutsu',
    'opp_discarded_t_count',
    'is_post_lock_suji',
    'is_pre_lock_suji',
    'is_double_suji',
    'is_half_suji',
    'post_lock_suji_sides',
    # Temporal / Sequence & Matagi signals (23)
    'opp_discarded_m1_early',
    'opp_discarded_p1_early',
    'opp_discarded_m2_early',
    'opp_discarded_p2_early',
    'opp_discarded_m1_late',
    'opp_discarded_p1_late',
    'decl_same_suit',
    'decl_rank_diff',
    'decl_is_matagi_1',
    'decl_is_matagi_2',
    'decl_is_suji',
    'decl_is_honor',
    'opp_suit_disc_cnt',
    'opp_suit_disc_frac',
    'opp_other_suit_disc_frac',
    'opp_suit_meld_cnt',
    'opp_other_suit_meld_cnt',
    'opp_n_discards_norm',
    'opp_decl_turn_norm',
    'turns_since_lock_norm',
    'opp_n_open_melds',
    'opp_n_ankan',
    'opp_locked',
    # Baseline prior from V2ScoreDPAgent (3)
    'heur_p_ron_j',
    'heur_avg_f_j',
    'heur_p_dmk_j',
]


def extract_opp_tile_risk_features(
    tracker: V2ObservableTracker,
    agent,
    opp_name: str,
    tile_indices: Sequence[int],
    *,
    heur_priors: Optional[Tuple[Sequence[float], Sequence[float], Sequence[float]]] = None,
) -> np.ndarray:
    """Extract tabular per-(opp, tile) risk features of shape `(len(tile_indices), F_risk)` (float32)."""
    n_rows = len(tile_indices)
    n_feats = len(TILE_RISK_FEAT_NAMES)
    out = np.zeros((n_rows, n_feats), dtype=np.float32)
    if n_rows == 0:
        return out

    opp = tracker.get_opp(opp_name)
    c_hand = tracker.own_hand_c34(agent.cur if agent is not None else None)
    vis = tracker.visible_counts(agent.cur if agent is not None else None)
    rem = [max(0, 4 - vis[k]) for k in range(34)]
    wall_rem_norm = float(tracker.wall_rem) / max(1.0, float(tracker.init_wall_rem))

    if heur_priors is None:
        probs_j, exp_f_j, p_dmk_j = _compute_heur_priors_for_opp(
            tracker, agent, opp_name, vis, c_hand
        )
    else:
        probs_j, exp_f_j, p_dmk_j = heur_priors

    early_t, late_t = _opp_discard_turn_bounds(opp)
    s_disc, s_meld, n_disc, n_om = _opp_suit_stats(opp)
    denom_disc = float(max(1, n_disc))
    num_suit_disc_total = s_disc[0] + s_disc[1] + s_disc[2]

    decl_idx = opp.decl_tile
    decl_suit = _suit_of_idx(decl_idx) if decl_idx >= 0 else -1
    decl_rank = (decl_idx % 9) if (0 <= decl_idx < 27) else -1
    decl_is_hon = 1.0 if decl_idx >= 27 else 0.0
    opp_n_disc_norm = float(n_disc) / 24.0
    opp_decl_turn_norm = (opp.decl_turn / _TURN_NORM_SCALE) if opp.decl_turn >= 0 else -0.5
    turns_since_lock_norm = (
        max(0, tracker.turn_idx - opp.decl_turn) / _TURN_NORM_SCALE
        if (opp.locked and opp.decl_turn >= 0)
        else 0.0
    )
    opp_n_om_f = float(n_om)
    opp_n_ank_f = float(opp.n_ankan)
    opp_locked_f = 1.0 if opp.locked else 0.0
    pl_mask = opp.post_lock_safe_mask if opp.locked else 0

    for row_i, t in enumerate(tile_indices):
        is_hon = 1.0 if t >= 27 else 0.0
        s = _suit_of_idx(t)
        if t < 27:
            r = t % 9
            is_term = 1.0 if r in (0, 8) else 0.0
            is_28 = 1.0 if r in (1, 7) else 0.0
            is_37 = 1.0 if r in (2, 6) else 0.0
            is_46 = 1.0 if r in (3, 5) else 0.0
            is_5 = 1.0 if r == 4 else 0.0
            dist5 = float(abs(r - 4))

            vm2 = float(vis[t - 2]) if r >= 2 else 4.0
            vm1 = float(vis[t - 1]) if r >= 1 else 4.0
            vp1 = float(vis[t + 1]) if r <= 7 else 4.0
            vp2 = float(vis[t + 2]) if r <= 6 else 4.0
            kabe_l = float(min(rem[t - 1], rem[t - 2])) if r >= 2 else 0.0
            kabe_r = float(min(rem[t + 1], rem[t + 2])) if r <= 6 else 0.0
            kabe_k = float(min(rem[t - 1], rem[t + 1])) if (1 <= r <= 7) else 0.0

            m1_e = early_t[t - 1] if r >= 1 else 1.5
            p1_e = early_t[t + 1] if r <= 7 else 1.5
            m2_e = early_t[t - 2] if r >= 2 else 1.5
            p2_e = early_t[t + 2] if r <= 6 else 1.5
            m1_l = late_t[t - 1] if r >= 1 else -0.5
            p1_l = late_t[t + 1] if r <= 7 else -0.5

            other_suit_disc = num_suit_disc_total - s_disc[s]
        else:
            r = -1
            is_term = is_28 = is_37 = is_46 = is_5 = 0.0
            dist5 = 5.0
            vm2 = vm1 = vp1 = vp2 = 4.0
            kabe_l = kabe_r = kabe_k = 0.0
            m1_e = p1_e = m2_e = p2_e = 1.5
            m1_l = p1_l = -0.5
            other_suit_disc = num_suit_disc_total

        is_pl_safe = 1.0 if (opp.locked and ((pl_mask >> t) & 1)) else 0.0
        dc_t = opp.discard_counts[t]
        is_genbutsu = 1.0 if dc_t > 0 else 0.0
        is_pl_suji, is_pr_suji, is_dbl_suji, is_half_suji, pl_suji_sides = _suji_flags(t, opp)

        if decl_idx >= 0 and s == decl_suit:
            decl_same = 1.0
            if t < 27 and decl_rank >= 0:
                rdiff = abs(r - decl_rank)
                decl_rdiff = float(rdiff)
                decl_m1 = 1.0 if rdiff == 1 else 0.0
                decl_m2 = 1.0 if rdiff == 2 else 0.0
                decl_sj = 1.0 if rdiff == 3 else 0.0
            else:
                decl_rdiff = 0.0 if t == decl_idx else 9.0
                decl_m1 = decl_m2 = decl_sj = 0.0
        else:
            decl_same = 0.0
            decl_rdiff = 9.0
            decl_m1 = decl_m2 = decl_sj = 0.0

        suit_dc = float(s_disc[s])
        suit_df = suit_dc / denom_disc
        other_df = float(other_suit_disc) / denom_disc
        suit_mc = float(s_meld[s])
        other_mc = float(n_om - s_meld[s])

        out[row_i] = (
            is_hon, is_term, is_28, is_37, is_46, is_5, dist5,
            float(c_hand[t]), float(vis[t]), vm2, vm1, vp1, vp2,
            kabe_l, kabe_r, kabe_k, wall_rem_norm, float(rem[t]),
            is_pl_safe, is_genbutsu, float(dc_t),
            is_pl_suji, is_pr_suji, is_dbl_suji, is_half_suji, pl_suji_sides,
            m1_e, p1_e, m2_e, p2_e, m1_l, p1_l,
            decl_same, decl_rdiff, decl_m1, decl_m2, decl_sj, decl_is_hon,
            suit_dc, suit_df, other_df, suit_mc, other_mc,
            opp_n_disc_norm, opp_decl_turn_norm, turns_since_lock_norm,
            opp_n_om_f, opp_n_ank_f, opp_locked_f,
            float(probs_j[t]), float(exp_f_j[t]), float(p_dmk_j[t]),
        )

    return out


# ---------------------------------------------------------------------------
# Feature Extractor 2 (Route 1A-NN — Opponent Sequence + Per-Tile Tensor)
# ---------------------------------------------------------------------------


OPP_SEQ_TILE_FEAT_NAMES: List[str] = [
    # Intrinsic (7)
    'is_honor', 'is_terminal', 'is_28', 'is_37', 'is_46', 'is_5', 'dist_from_5_norm',
    # Visibility & Kabe (10)
    'vis_self_norm', 'vis_t_norm', 'rem_copies_norm',
    'vis_m2_norm', 'vis_m1_norm', 'vis_p1_norm', 'vis_p2_norm',
    'min_kabe_left_norm', 'min_kabe_right_norm', 'kanchan_kabe_norm',
    # Defense / Suji / Genbutsu (7)
    'is_post_lock_safe', 'is_opp_genbutsu', 'opp_discarded_t_norm',
    'is_post_lock_suji', 'is_pre_lock_suji', 'is_double_suji', 'is_half_suji',
    # Decl-rel & Suit / Meld / Prior (8)
    'decl_same_suit', 'decl_is_matagi_1', 'decl_is_matagi_2', 'decl_is_suji',
    'opp_has_open_meld_t', 'opp_suit_disc_frac', 'opp_suit_meld_norm', 'heur_p_ron_j',
]

OPP_SEQ_GLOB_FEAT_NAMES: List[str] = [
    'wall_rem_norm',
    'turn_norm',
    'opp_locked',
    'opp_n_discards_norm',
    'opp_decl_turn_norm',
    'turns_since_lock_norm',
    'opp_n_open_melds_norm',
    'opp_n_ankan_norm',
    'opp_gang_score_norm',
    'decl_is_honor',
    'opp_suit0_disc_frac',
    'opp_suit1_disc_frac',
    'opp_suit2_disc_frac',
    'opp_suit3_disc_frac',
    'opp_n_open_suits_norm',
    'n_post_lock_safe_norm',
]


def extract_opp_seq_features(
    tracker: V2ObservableTracker,
    opp_name: str,
    max_seq: int = 24,
    *,
    agent=None,
    heur_priors: Optional[Tuple[Sequence[float], Sequence[float], Sequence[float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract PyTorch Single-Pass Opponent Reader tensors:

    Returns:
      - `seq_tiles`: `int64[max_seq]` (0..33 tile idx, 34 = PAD)
      - `seq_meta`: `float32[max_seq, 5]` (`[turn_norm, is_decl, is_after_lock, is_honor, suit_norm]`)
      - `tile_feats`: `float32[34, F_tile]` (32 per-tile static/kabe/suji/genbutsu/decl-rel features)
      - `glob_feats`: `float32[F_glob]` (16 global opponent/table features)
    """
    opp = tracker.get_opp(opp_name)
    c_hand = tracker.own_hand_c34(agent.cur if agent is not None else None)
    vis = tracker.visible_counts(agent.cur if agent is not None else None)
    rem = [max(0, 4 - vis[k]) for k in range(34)]

    if heur_priors is None:
        probs_j, _, _ = _compute_heur_priors_for_opp(tracker, agent, opp_name, vis, c_hand)
    else:
        probs_j = heur_priors[0]

    # 1. Sequence tensor (keep most recent `max_seq` discards if longer)
    seq_tiles = np.full((max_seq,), _SEQ_PAD_IDX, dtype=np.int64)
    seq_meta = np.zeros((max_seq, 5), dtype=np.float32)
    discs = opp.discards[-max_seq:] if len(opp.discards) > max_seq else opp.discards
    inv_scale = 1.0 / _TURN_NORM_SCALE
    decl_marked = False
    for pos, (tidx, turn_i, after_lck) in enumerate(discs):
        seq_tiles[pos] = tidx
        is_decl_flag = 0.0
        if (not decl_marked) and opp.decl_turn == turn_i and opp.decl_tile == tidx:
            is_decl_flag = 1.0
            decl_marked = True
        seq_meta[pos, 0] = min(1.5, turn_i * inv_scale)
        seq_meta[pos, 1] = is_decl_flag
        seq_meta[pos, 2] = 1.0 if after_lck else 0.0
        seq_meta[pos, 3] = 1.0 if tidx >= 27 else 0.0
        seq_meta[pos, 4] = _suit_of_idx(tidx) / 3.0

    # 2. Per-tile features for all 34 tiles at once
    tile_feats = np.zeros((34, len(OPP_SEQ_TILE_FEAT_NAMES)), dtype=np.float32)
    s_disc, s_meld, n_disc, n_om = _opp_suit_stats(opp)
    denom_disc = float(max(1, n_disc))
    open_meld_tile_set = {midx for _mt, midx in opp.open_melds}

    decl_idx = opp.decl_tile
    decl_suit = _suit_of_idx(decl_idx) if decl_idx >= 0 else -1
    decl_rank = (decl_idx % 9) if (0 <= decl_idx < 27) else -1
    pl_mask = opp.post_lock_safe_mask if opp.locked else 0

    for t in range(34):
        s = _suit_of_idx(t)
        is_hon = 1.0 if t >= 27 else 0.0
        if t < 27:
            r = t % 9
            is_term = 1.0 if r in (0, 8) else 0.0
            is_28 = 1.0 if r in (1, 7) else 0.0
            is_37 = 1.0 if r in (2, 6) else 0.0
            is_46 = 1.0 if r in (3, 5) else 0.0
            is_5 = 1.0 if r == 4 else 0.0
            dist5_n = abs(r - 4) / 4.0

            vm2 = (vis[t - 2] / 4.0) if r >= 2 else 1.0
            vm1 = (vis[t - 1] / 4.0) if r >= 1 else 1.0
            vp1 = (vis[t + 1] / 4.0) if r <= 7 else 1.0
            vp2 = (vis[t + 2] / 4.0) if r <= 6 else 1.0
            kl = (min(rem[t - 1], rem[t - 2]) / 4.0) if r >= 2 else 0.0
            kr = (min(rem[t + 1], rem[t + 2]) / 4.0) if r <= 6 else 0.0
            kk = (min(rem[t - 1], rem[t + 1]) / 4.0) if (1 <= r <= 7) else 0.0
        else:
            r = -1
            is_term = is_28 = is_37 = is_46 = is_5 = 0.0
            dist5_n = 1.25
            vm2 = vm1 = vp1 = vp2 = 1.0
            kl = kr = kk = 0.0

        is_pl_safe = 1.0 if (opp.locked and ((pl_mask >> t) & 1)) else 0.0
        dc_t = opp.discard_counts[t]
        is_genb = 1.0 if dc_t > 0 else 0.0
        is_pl_s, is_pr_s, is_dbl_s, is_half_s, _ = _suji_flags(t, opp)

        if decl_idx >= 0 and s == decl_suit:
            d_same = 1.0
            if t < 27 and decl_rank >= 0:
                rd = abs(r - decl_rank)
                d_m1 = 1.0 if rd == 1 else 0.0
                d_m2 = 1.0 if rd == 2 else 0.0
                d_sj = 1.0 if rd == 3 else 0.0
            else:
                d_m1 = d_m2 = d_sj = 0.0
        else:
            d_same = d_m1 = d_m2 = d_sj = 0.0

        tile_feats[t] = (
            is_hon, is_term, is_28, is_37, is_46, is_5, dist5_n,
            c_hand[t] / 4.0, vis[t] / 4.0, rem[t] / 4.0,
            vm2, vm1, vp1, vp2, kl, kr, kk,
            is_pl_safe, is_genb, dc_t / 4.0,
            is_pl_s, is_pr_s, is_dbl_s, is_half_s,
            d_same, d_m1, d_m2, d_sj,
            1.0 if t in open_meld_tile_set else 0.0,
            s_disc[s] / denom_disc,
            s_meld[s] / 4.0,
            float(probs_j[t]),
        )

    # 3. Global opponent/table features
    open_suits = sum(1 for c in s_meld if c > 0)
    n_safe_bits = bin(pl_mask).count('1') if opp.locked else 0
    glob_feats = np.array(
        [
            float(tracker.wall_rem) / max(1.0, float(tracker.init_wall_rem)),
            min(1.5, tracker.turn_idx * inv_scale),
            1.0 if opp.locked else 0.0,
            n_disc / 24.0,
            (opp.decl_turn * inv_scale) if opp.decl_turn >= 0 else -0.5,
            (max(0, tracker.turn_idx - opp.decl_turn) * inv_scale)
            if (opp.locked and opp.decl_turn >= 0)
            else 0.0,
            n_om / 4.0,
            opp.n_ankan / 4.0,
            opp.gang_score / 12.0,
            1.0 if decl_idx >= 27 else 0.0,
            s_disc[0] / denom_disc,
            s_disc[1] / denom_disc,
            s_disc[2] / denom_disc,
            s_disc[3] / denom_disc,
            open_suits / 4.0,
            n_safe_bits / 34.0,
        ],
        dtype=np.float32,
    )

    return seq_tiles, seq_meta, tile_feats, glob_feats


# ---------------------------------------------------------------------------
# Feature Extractor 3 (Route 1B — Post-Discard 13-Tile State Value Features)
# ---------------------------------------------------------------------------


VALUE_FEAT_NAMES: List[str] = [
    # Shanten breakdown (5)
    'sh_min',
    'sh_gen',
    'sh_7p',
    'sh_tt',
    'sh_qys',
    # Offense & table state (7)
    'ev_off',
    'p_win',
    'live_waits',
    'wall_rem_norm',
    'n_melds',
    'n_ankan_own',
    'own_locked',
    # Hand composition of post-discard 13 tiles (8)
    'n_pairs',
    'n_triplets',
    'n_quads',
    'n_honors',
    'n_terminals',
    'n_middle_37',
    'max_suit_cnt',
    'n_suits_in_hand',
    # Safety reserve in post-discard 13 tiles (4)
    'n_abs_safe_in_hand',
    'n_low_risk_in_hand',
    'min_p_ron_in_hand',
    'mean_p_ron_in_hand',
    # Threat & gang & this-discard context (10)
    'n_locked_opps',
    'total_p_tp',
    'weighted_push_cost',
    'locked_avg_f_sum',
    'gang_score_self',
    'max_opp_gang_score',
    'ev_push_this',
    'p_ron_this',
    'e_ron_loss_this',
    'e_dmk_this',
]


def extract_post_discard_value_features(
    agent,
    c13,
    u_arr,
    sh_detail,
    ev_off: float,
    p_win: float,
    live_waits: int,
    e_ron_loss,
    p_ron_any,
    e_dmk,
    threat: Tuple[float, float, float],
    *,
    tracker: Optional[V2ObservableTracker] = None,
    tile_idx: Optional[int] = None,
    ev_push_this: Optional[float] = None,
    p_ron_this: Optional[float] = None,
    e_ron_loss_this: Optional[float] = None,
    e_dmk_this: Optional[float] = None,
) -> np.ndarray:
    """Extract 34-dim float32 post-discard state value features for Route 1B."""
    nt = getattr(agent, 'n_tiles', 34)

    # Shanten breakdown (cap infeasible 99 -> 8.0)
    if isinstance(sh_detail, dict):
        sh_min = float(min(8, sh_detail.get('min', 8)))
        sh_gen = float(min(8, sh_detail.get('gen', 8)))
        sh_7p = float(min(8, sh_detail.get('7p', 8)))
        sh_tt = float(min(8, sh_detail.get('tt', 8)))
        sh_qys = float(min(8, sh_detail.get('qys', 8)))
    else:
        sh_min = float(min(8, sh_detail[0]))
        sh_gen = float(min(8, sh_detail[1]))
        sh_7p = float(min(8, sh_detail[2]))
        sh_tt = float(min(8, sh_detail[3]))
        sh_qys = float(min(8, sh_detail[4]))

    init_w = float(max(1, getattr(agent, '_init_wall_rem', 84)))
    wall_rem_norm = float(getattr(agent, 'wall_rem', 0)) / init_w
    melds = getattr(agent, 'melds', ())
    n_melds = float(len(melds))
    n_ankan_own = float(sum(1 for mt, _ in melds if mt == 'ankan'))
    own_locked = 1.0 if getattr(agent, '_is_locked_self', False) else 0.0

    # Hand composition on c13
    n_pairs = 0
    n_triplets = 0
    n_quads = 0
    n_honors = 0
    n_terminals = 0
    n_middle_37 = 0
    suit_cnt = [0, 0, 0]
    total_closed = 0

    for i in range(nt):
        ci = int(c13[i])
        if ci <= 0:
            continue
        total_closed += ci
        if ci == 2:
            n_pairs += 1
        elif ci == 3:
            n_triplets += 1
        elif ci >= 4:
            n_quads += 1

        if i >= 27:
            n_honors += ci
        else:
            s = i // 9
            r = i % 9
            suit_cnt[s] += ci
            if r in (0, 8):
                n_terminals += ci
            elif 2 <= r <= 6:
                n_middle_37 += ci

    max_suit_cnt = float(max(suit_cnt))
    n_suits_in_hand = float(sum(1 for sc in suit_cnt if sc > 0))

    # Safety reserve on c13
    locked_opps = getattr(agent, 'locked_opps', ())
    pl_masks = getattr(agent, 'post_lock_safe_mask', {})
    has_locked = len(locked_opps) > 0
    all_safe_mask = 0
    if has_locked:
        all_safe_mask = (1 << 34) - 1
        for k in locked_opps:
            all_safe_mask &= pl_masks.get(k, 0)

    is_arr_pron = hasattr(p_ron_any, '__len__')
    is_arr_eloss = hasattr(e_ron_loss, '__len__')
    is_arr_edmk = hasattr(e_dmk, '__len__')

    n_abs_safe = 0
    n_low_risk = 0
    min_p_ron = 1.0 if total_closed > 0 else 0.0
    sum_p_ron = 0.0

    for i in range(nt):
        ci = int(c13[i])
        if ci <= 0:
            continue
        if has_locked and ((all_safe_mask >> i) & 1):
            n_abs_safe += ci
        pi = float(p_ron_any[i]) if is_arr_pron else float(p_ron_any)
        if pi < 0.03:
            n_low_risk += ci
        if pi < min_p_ron:
            min_p_ron = pi
        sum_p_ron += ci * pi

    mean_p_ron = (sum_p_ron / float(total_closed)) if total_closed > 0 else 0.0

    # Threat, gang scores, and this-discard terms
    total_p_tp, weighted_push_cost, locked_avg_f_sum = threat
    if tracker is not None:
        gang_self = float(tracker.own_gang_score)
        opp_scores = [o.gang_score for o in tracker._opps.values()]
        max_opp_gang = float(max(opp_scores)) if opp_scores else 0.0
    else:
        gang_self = 0.0
        max_opp_gang = 0.0

    if p_ron_this is None:
        if is_arr_pron and tile_idx is not None:
            p_ron_this = float(p_ron_any[tile_idx])
        elif not is_arr_pron:
            p_ron_this = float(p_ron_any)
        else:
            p_ron_this = 0.0

    if e_ron_loss_this is None:
        if is_arr_eloss and tile_idx is not None:
            e_ron_loss_this = float(e_ron_loss[tile_idx])
        elif not is_arr_eloss:
            e_ron_loss_this = float(e_ron_loss)
        else:
            e_ron_loss_this = 0.0

    if e_dmk_this is None:
        if is_arr_edmk and tile_idx is not None:
            e_dmk_this = float(e_dmk[tile_idx])
        elif not is_arr_edmk:
            e_dmk_this = float(e_dmk)
        else:
            e_dmk_this = 0.0

    if ev_push_this is None:
        ev_push_this = (1.0 - float(p_ron_this)) * float(ev_off) - float(e_ron_loss_this) - float(e_dmk_this)

    return np.array(
        [
            sh_min, sh_gen, sh_7p, sh_tt, sh_qys,
            float(ev_off), float(p_win), float(live_waits),
            wall_rem_norm, n_melds, n_ankan_own, own_locked,
            float(n_pairs), float(n_triplets), float(n_quads),
            float(n_honors), float(n_terminals), float(n_middle_37),
            max_suit_cnt, n_suits_in_hand,
            float(n_abs_safe), float(n_low_risk), float(min_p_ron), float(mean_p_ron),
            float(len(locked_opps)), float(total_p_tp), float(weighted_push_cost), float(locked_avg_f_sum),
            gang_self, max_opp_gang,
            float(ev_push_this), float(p_ron_this), float(e_ron_loss_this), float(e_dmk_this),
        ],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Feature Extractor 4 (Route 3 — Suit-Isolated Spatial Tensor for E2E NN)
# ---------------------------------------------------------------------------


E2E_TILE_CHANNELS: int = 27
E2E_GLOB_DIM: int = 22


def extract_e2e_features(
    tracker: V2ObservableTracker,
    own_hand_c34: Sequence[int],
    own_melds_c34: Sequence[int],
    legal_mask_34: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract purely observable spatial tensor + global vector for Route 3 E2E NN.

    Returns:
      - `tile_planes`: `float32[27, 34]` (all entries in `[0.0, 1.0]`):
          0..3 : own closed hand binary planes (`>=1, >=2, >=3, ==4`)
          4    : own meld plane (`own_melds_c34 / 4.0`)
          5    : visible remaining count plane (`rem / 4.0`)
          6..26: 3 opponents in CCW order (`right, across, left`) × 7 planes:
                 +0 discard count (`cnt / 4.0`)
                 +1 recency-weighted discard (`max turn_norm`, clamped to `[0, 1]`)
                 +2 declaration tile one-hot
                 +3 post-lock absolute safe
                 +4 post-lock suji (1.0 full, 0.5 half on 4/5/6)
                 +5 pre-lock suji (1.0 full, 0.5 half on 4/5/6)
                 +6 open meld count (`cnt / 4.0`)
      - `glob_vec`: `float32[22]`:
          own (4): `wall_rem_norm, n_own_melds/4, own_locked, own_gang_score/12`
          3 opps × 6 (18): `(locked, n_discards/24, decl_turn_norm, n_open_melds/4, n_ankan/4, opp_gang_score/12)`
    """
    planes = np.zeros((E2E_TILE_CHANNELS, 34), dtype=np.float32)

    u = tracker.used
    for t in range(34):
        ch = int(own_hand_c34[t])
        if ch >= 1:
            planes[0, t] = 1.0
            if ch >= 2:
                planes[1, t] = 1.0
                if ch >= 3:
                    planes[2, t] = 1.0
                    if ch >= 4:
                        planes[3, t] = 1.0
        om = int(own_melds_c34[t])
        if om > 0:
            planes[4, t] = min(1.0, om * 0.25)
        vis_t = min(4, u[t] + ch)
        planes[5, t] = (4 - vis_t) * 0.25

    glob_vec = np.zeros((E2E_GLOB_DIM,), dtype=np.float32)
    glob_vec[0] = float(tracker.wall_rem) / max(1.0, float(tracker.init_wall_rem))
    glob_vec[1] = len(tracker.melds) * 0.25
    glob_vec[2] = 1.0 if tracker.locked else 0.0
    glob_vec[3] = tracker.own_gang_score / 12.0

    inv_scale = 1.0 / _TURN_NORM_SCALE
    slots = tracker.opponent_slots_ccw()

    for oi, opp in enumerate(slots):
        base_ch = 6 + oi * 7
        base_g = 4 + oi * 6
        if opp is None:
            glob_vec[base_g + 2] = -0.5
            continue

        # Plane +0: discard counts; Plane +1: recency-weighted discard
        for t in range(34):
            dc = opp.discard_counts[t]
            if dc > 0:
                planes[base_ch + 0, t] = min(1.0, dc * 0.25)
        for tidx, turn_i, _after in opp.discards:
            tn = min(1.0, turn_i * inv_scale)
            if tn > planes[base_ch + 1, tidx]:
                planes[base_ch + 1, tidx] = tn

        # Plane +2: declaration tile one-hot
        if 0 <= opp.decl_tile < 34:
            planes[base_ch + 2, opp.decl_tile] = 1.0

        # Planes +3, +4, +5: post-lock safe, post-lock suji, pre-lock suji
        pl_mask = opp.post_lock_safe_mask if opp.locked else 0
        dc_arr = opp.discard_counts
        for t in range(34):
            if opp.locked and ((pl_mask >> t) & 1):
                planes[base_ch + 3, t] = 1.0
            if t < 27:
                r = t % 9
                pl_lo = bool(opp.locked and r >= 3 and ((pl_mask >> (t - 3)) & 1))
                pl_hi = bool(opp.locked and r <= 5 and ((pl_mask >> (t + 3)) & 1))
                pr_lo = bool(r >= 3 and dc_arr[t - 3] > 0)
                pr_hi = bool(r <= 5 and dc_arr[t + 3] > 0)
                if r <= 2:
                    if pl_hi:
                        planes[base_ch + 4, t] = 1.0
                    if pr_hi:
                        planes[base_ch + 5, t] = 1.0
                elif r >= 6:
                    if pl_lo:
                        planes[base_ch + 4, t] = 1.0
                    if pr_lo:
                        planes[base_ch + 5, t] = 1.0
                else:
                    if pl_lo or pl_hi:
                        planes[base_ch + 4, t] = 0.5 * (int(pl_lo) + int(pl_hi))
                    if pr_lo or pr_hi:
                        planes[base_ch + 5, t] = 0.5 * (int(pr_lo) + int(pr_hi))

        # Plane +6: open meld tile counts
        for mtype, midx in opp.open_melds:
            mc = _meld_tile_count(mtype)
            if mc > 0:
                planes[base_ch + 6, midx] = min(1.0, planes[base_ch + 6, midx] + mc * 0.25)

        glob_vec[base_g + 0] = 1.0 if opp.locked else 0.0
        glob_vec[base_g + 1] = len(opp.discards) / 24.0
        glob_vec[base_g + 2] = (opp.decl_turn * inv_scale) if opp.decl_turn >= 0 else -0.5
        glob_vec[base_g + 3] = len(opp.open_melds) * 0.25
        glob_vec[base_g + 4] = opp.n_ankan * 0.25
        glob_vec[base_g + 5] = opp.gang_score / 12.0

    return planes, glob_vec
