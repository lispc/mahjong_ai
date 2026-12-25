# -*- coding: utf-8 -*-
"""Fast multiprocess Full-Action ML data collector on `jinbei_v2`.

Uses `rules.ruleset.RuleHook(on_game_start=...)` so `driver/engine.py` needs ZERO edits.
`V2ObservableTracker` NEVER reads `_oracle_agents` (strict zero leakage); ONLY the
collector wrapper reads `_oracle_agents` to compute exact God-view auxiliary labels.

Seat 0 Teacher Mix (configurable via `--teacher-2ply-frac`, default `0.35`):
  - `35%` `V2TwoPlySearchAgent(mode='c_2ply', blend_2ply=0.35, close_gap=0.40, top_k=4)`
  - `65%` `V2ScoreDPAgent`

Seats 1..3 Diverse Opponent Mix:
  - `50%` 3x `V2ScoreDPAgent`
  - `25%` shuffled `[V2ScoreDPAgent, V2FastGreedyAgent, Eval2PlusMeldV2]`
  - `25%` 3x `_EpsV2ScoreDPAgent(eps=0.15, close_delta=0.25)`

Collects ALL 4 decision types at Seat 0 with exact `future_score = terminal_total_score - sunk_gang_score_t`
and exact God-view aux labels (`aux_ron [34]`, `aux_opp_waits [3, 34]`, `aux_dmk [34]`, `has_locked`):
  - `self_turn.npz`:
      `tile_planes (float16 [N, 29, 34])`, `glob_vec (float32 [N, 26])`,
      `legal_mask_102 (uint8 [N, 102])`, `action_102 (int64 [N])`,
      `aux_ron (uint8 [N, 34])`, `aux_opp_waits (uint8 [N, 3, 34])`,
      `aux_dmk (uint8 [N, 34])`, `future_score (float32 [N])`,
      `has_locked (uint8 [N])`, `has_self_gang (uint8 [N])`
  - `responses.npz`:
      `tile_planes (float16 [M, 29, 34])`, `glob_vec (float32 [M, 26])`,
      `resp_kind (uint8 [M]: 0=peng, 1=daiminkan, 2=tenpai)`,
      `resp_label (uint8 [M]: 0/1)`, `future_score (float32 [M])`,
      `aux_ron (uint8 [M, 34])`, `aux_opp_waits (uint8 [M, 3, 34])`,
      `aux_dmk (uint8 [M, 34])`, `has_locked (uint8 [M])`

CLI:
    PYTHONPATH=. /opt/homebrew/bin/python3.13 algo/ml/full_action_data.py \
        --n-games 20000 --workers 8 --seed-start 600000 \
        --out-dir output/ml_v2/full_action/train
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure repo root is importable when invoked directly as a script
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import agent as base_agent
from algo.agents.fast_dp_agent import Eval2PlusMeldV2
from algo.agents.v2_rule_agent import V2FastGreedyAgent, V2ScoreDPAgent
from algo.eval import fast_core
from algo.ml.data_gen import _EpsV2ScoreDPAgent, _oracle_opp_waits_and_mults
from algo.ml.features import V2ObservableTracker
from algo.ml.full_action_models import (
    FA_GLOB_DIM,
    FA_SELF_ACTION_DIM,
    FA_TILE_CHANNELS,
    RESP_KIND_DAIMINKAN,
    RESP_KIND_PENG,
    RESP_KIND_TENPAI,
    extract_full_action_features,
)
from algo.ml.search_agent import V2TwoPlySearchAgent
from driver.engine import play_game
from rules.presets import JINBEI_V2
from rules.ruleset import RuleHook, RuleSet, resolve_ruleset

_T2I = fast_core.TILE_TO_IDX


# ---------------------------------------------------------------------------
# Seat-0 Teacher Wrapper: Records ALL 4 Full-Action Decisions with Zero Drift
# ---------------------------------------------------------------------------


class FullActionCollectorAgent(base_agent.Agent):
    """Wraps a `V2ScoreDPAgent` or `V2TwoPlySearchAgent` teacher at Seat 0.

    Delegates 100% of decisions to `teacher` (sharing the exact same `cur` & `melds`
    list objects so engine mutations stay strictly synchronized) while recording
    unified `(29, 34)` + `(26,)` full-action observations, 102-way self-turn actions,
    binary response decisions (`peng`, `daiminkan`, `tenpai`), sunk gang scores,
    and exact God-view aux labels.
    """

    def __init__(
        self,
        teacher: V2ScoreDPAgent,
        *,
        verify_parity: bool = True,
    ) -> None:
        super().__init__(name=teacher.name, verbose=False)
        self.teacher: V2ScoreDPAgent = teacher
        self.verify_parity: bool = bool(verify_parity)
        self.ruleset: RuleSet = resolve_ruleset(JINBEI_V2)
        self.tracker = V2ObservableTracker(self_name=teacher.name, ruleset=self.ruleset)

        # Attached strictly via RuleHook(on_game_start=...) for God-view LABELS only
        self._oracle_agents: Optional[List[Any]] = None
        self._oracle_by_name: Dict[str, Any] = {}

        # Pending self-turn snapshot when choose_self_gang() declines -> consumed by next()
        self._pending_self_snap: Optional[Tuple[Tuple[Tuple[int, ...], int, int], Dict[str, Any]]] = None
        self._last_discarded_idx: int = -1

        # Self-turn buffers
        self.buf_st_planes: List[np.ndarray] = []
        self.buf_st_glob: List[np.ndarray] = []
        self.buf_st_legal: List[np.ndarray] = []
        self.buf_st_action: List[int] = []
        self.buf_st_aux_ron: List[np.ndarray] = []
        self.buf_st_aux_waits: List[np.ndarray] = []
        self.buf_st_aux_dmk: List[np.ndarray] = []
        self.buf_st_sunk_gs: List[int] = []
        self.buf_st_has_locked: List[int] = []
        self.buf_st_has_sg: List[int] = []

        # Response buffers (peng=0, daiminkan=1, tenpai=2)
        self.buf_r_planes: List[np.ndarray] = []
        self.buf_r_glob: List[np.ndarray] = []
        self.buf_r_kind: List[int] = []
        self.buf_r_label: List[int] = []
        self.buf_r_sunk_gs: List[int] = []
        self.buf_r_aux_ron: List[np.ndarray] = []
        self.buf_r_aux_waits: List[np.ndarray] = []
        self.buf_r_aux_dmk: List[np.ndarray] = []
        self.buf_r_has_locked: List[int] = []

        # Verification counters
        self.n_parity_checks: int = 0
        self.n_mask_mismatches: int = 0
        self.n_wall_mismatches: int = 0
        self.n_used_mismatches: int = 0

    def attach_oracle(self, agents_list: Sequence[Any]) -> None:
        self._oracle_agents = list(agents_list)
        self._oracle_by_name = {a.name: a for a in agents_list}
        # Only public table seat names are passed to tracker (ZERO secret info)
        self.tracker.set_players_order([a.name for a in agents_list])

    # ---- Engine lifecycle hooks ----

    def on_rules(self, ruleset) -> None:
        self.ruleset = resolve_ruleset(ruleset)
        self.teacher.on_rules(self.ruleset)
        self.tracker.on_rules(self.ruleset)

    def init_tiles(self, l) -> None:
        self.teacher.init_tiles(list(l))
        # Share exact list instances with teacher so engine in-place mutations stay synced
        self.cur = self.teacher.cur
        self.melds = self.teacher.melds
        self.tracker.reset(cur=self.cur)
        self._pending_self_snap = None
        self._last_discarded_idx = -1

    def add(self, t):
        res = self.teacher.add(t)
        self.tracker.on_add(t, cur_after=self.cur)
        self._pending_self_snap = None
        return res

    def add_meld(self, meld_type, tile_val):
        self.teacher.add_meld(meld_type, tile_val)

    def handle_msg(self, msg):
        res = self.teacher.handle_msg(msg)
        self.tracker.on_msg(msg, own_melds=self.melds, cur_now=self.cur)
        self._pending_self_snap = None
        return res

    def _can_peng(self, tile_val):
        return self.teacher._can_peng(tile_val)

    def _can_gang(self, tile_val):
        return self.teacher._can_gang(tile_val)

    def respond_hu(self, tile_val, context=None):
        return self.teacher.respond_hu(tile_val, context=context)

    # ---- Parity & God-view label helpers ----

    def _turn_sig(self) -> Tuple[Tuple[int, ...], int, int]:
        return (tuple(sorted(self.cur)), self.tracker.wall_rem, len(self.melds))

    def _verify_tracker_parity(self) -> None:
        self.n_parity_checks += 1
        if self.tracker.post_lock_safe_mask != self.teacher.post_lock_safe_mask:
            self.n_mask_mismatches += 1
        if self.tracker.wall_rem != self.teacher.wall_rem:
            self.n_wall_mismatches += 1
        if self.tracker.used != self.teacher.used:
            self.n_used_mismatches += 1

    def _compute_oracle_aux(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        aux_ron_34 = np.zeros((34,), dtype=np.uint8)
        aux_opp_waits = np.zeros((3, 34), dtype=np.uint8)
        aux_dmk_34 = np.zeros((34,), dtype=np.uint8)
        locked_opps = self.tracker.locked_opps
        has_locked = 1 if locked_opps else 0

        if self._oracle_agents is None:
            return aux_ron_34, aux_opp_waits, aux_dmk_34, has_locked

        P_ron = self.teacher._build_v2_params(assume_locked=True)
        nt = self.tracker.n_tiles
        can_dmk_wall = self.tracker.wall_rem > 0
        opps_ccw = self.tracker.opponents_ccw()

        for oi, opp_name in enumerate(opps_ccw[:3]):
            opp_ag = self._oracle_by_name.get(opp_name)
            if opp_ag is None:
                continue
            opp_is_locked = opp_name in locked_opps
            waits_34, _mults_34, opp_c34 = _oracle_opp_waits_and_mults(opp_ag, P_ron)
            aux_opp_waits[oi] = waits_34
            if opp_is_locked:
                aux_ron_34 |= waits_34
            elif can_dmk_wall:
                for t in range(nt):
                    if int(opp_c34[t]) == 3:
                        aux_dmk_34[t] = 1

        return aux_ron_34, aux_opp_waits, aux_dmk_34, has_locked

    def _snapshot_self_turn(
        self,
        candidates: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> Dict[str, Any]:
        self.tracker.sync_own_state(self.cur, self.melds)
        if self.verify_parity:
            self._verify_tracker_parity()

        own_hand_c34 = self.tracker.own_hand_c34(self.cur)
        own_melds_c34 = self.tracker.own_melds_c34(self.melds)

        ankan_mask = np.zeros((34,), dtype=np.uint8)
        buhang_mask = np.zeros((34,), dtype=np.uint8)
        if candidates:
            for gtype, tile_val in candidates:
                idx = _T2I[tile_val]
                if gtype == 'ankan':
                    ankan_mask[idx] = 1
                elif gtype == 'buhang':
                    buhang_mask[idx] = 1

        legal_mask_102 = np.zeros((FA_SELF_ACTION_DIM,), dtype=np.uint8)
        for t in range(34):
            if own_hand_c34[t] > 0:
                legal_mask_102[t] = 1
        legal_mask_102[34:68] = ankan_mask
        legal_mask_102[68:102] = buhang_mask

        planes, glob_vec = extract_full_action_features(
            self.tracker,
            own_hand_c34,
            own_melds_c34,
            decision_kind='self_turn',
            target_tile_idx=-1,
            ankan_mask_34=ankan_mask if candidates else None,
            buhang_mask_34=buhang_mask if candidates else None,
        )
        aux_ron, aux_waits, aux_dmk, has_locked = self._compute_oracle_aux()

        return {
            'planes': planes.astype(np.float16),
            'glob_vec': glob_vec,
            'legal_mask_102': legal_mask_102,
            'aux_ron': aux_ron,
            'aux_waits': aux_waits,
            'aux_dmk': aux_dmk,
            'sunk_gs': int(self.tracker.own_gang_score),
            'has_locked': int(has_locked),
            'has_self_gang': 1 if candidates else 0,
        }

    def _commit_self_turn(self, snap: Dict[str, Any], action_102: int) -> None:
        self.buf_st_planes.append(snap['planes'])
        self.buf_st_glob.append(snap['glob_vec'])
        self.buf_st_legal.append(snap['legal_mask_102'])
        self.buf_st_action.append(int(action_102))
        self.buf_st_aux_ron.append(snap['aux_ron'])
        self.buf_st_aux_waits.append(snap['aux_waits'])
        self.buf_st_aux_dmk.append(snap['aux_dmk'])
        self.buf_st_sunk_gs.append(snap['sunk_gs'])
        self.buf_st_has_locked.append(snap['has_locked'])
        self.buf_st_has_sg.append(snap['has_self_gang'])

    def _record_response(
        self,
        *,
        decision_kind: str,
        resp_kind: int,
        target_tile_idx: int,
        resp_label: int,
        hand_override: Optional[Sequence[int]] = None,
    ) -> None:
        cur_src = self.cur if hand_override is None else hand_override
        own_hand_c34 = self.tracker.own_hand_c34(cur_src)
        own_melds_c34 = self.tracker.own_melds_c34(self.melds)
        planes, glob_vec = extract_full_action_features(
            self.tracker,
            own_hand_c34,
            own_melds_c34,
            decision_kind=decision_kind,
            target_tile_idx=target_tile_idx,
        )
        aux_ron, aux_waits, aux_dmk, has_locked = self._compute_oracle_aux()

        self.buf_r_planes.append(planes.astype(np.float16))
        self.buf_r_glob.append(glob_vec)
        self.buf_r_kind.append(int(resp_kind))
        self.buf_r_label.append(int(resp_label))
        self.buf_r_sunk_gs.append(int(self.tracker.own_gang_score))
        self.buf_r_aux_ron.append(aux_ron)
        self.buf_r_aux_waits.append(aux_waits)
        self.buf_r_aux_dmk.append(aux_dmk)
        self.buf_r_has_locked.append(int(has_locked))

    # ---- Delegated decision points (ALL 4 decision types) ----

    def choose_self_gang(self, candidates, context=None):
        self._pending_self_snap = None
        if not candidates:
            return None

        snap = self._snapshot_self_turn(candidates=candidates)
        sig = self._turn_sig()
        choice = self.teacher.choose_self_gang(candidates, context=context)

        if choice is not None:
            gtype, gtile = choice
            t_idx = _T2I[gtile]
            action_102 = (34 + t_idx) if gtype == 'ankan' else (68 + t_idx)
            self._commit_self_turn(snap, action_102)
            return choice

        # Teacher declined self-gang -> stash snapshot so next() records the discard
        # with the EXACT same Plane 28 & legal_mask_102 (including declined gangs!)
        self._pending_self_snap = (sig, snap)
        return None

    def next(self) -> int:
        self.tracker.sync_own_state(self.cur, self.melds)
        snap: Optional[Dict[str, Any]] = None
        if self._pending_self_snap is not None:
            sig, cached_snap = self._pending_self_snap
            self._pending_self_snap = None
            if sig == self._turn_sig():
                snap = cached_snap
        if snap is None:
            snap = self._snapshot_self_turn(candidates=None)

        discarded = self.teacher.next()
        disc_idx = _T2I[discarded]
        self._commit_self_turn(snap, disc_idx)
        self._last_discarded_idx = disc_idx
        self.tracker.on_self_discard(discarded, cur_after=self.cur)
        return discarded

    def declare_tenpai(self, hand, context=None) -> bool:
        self.tracker.sync_own_state(hand, self.melds)
        target_idx = self._last_discarded_idx
        if target_idx < 0 and self.tracker.own_discards:
            target_idx = self.tracker.own_discards[-1][0]
        ans = bool(self.teacher.declare_tenpai(hand, context=context))
        self._record_response(
            decision_kind='tenpai',
            resp_kind=RESP_KIND_TENPAI,
            target_tile_idx=target_idx,
            resp_label=1 if ans else 0,
            hand_override=hand,
        )
        return ans

    def respond_peng(self, tile_val, context=None) -> bool:
        self.tracker.flush_self_discard_safe()
        self.tracker.sync_own_state(self.cur, self.melds)
        ans = bool(self.teacher.respond_peng(tile_val, context=context))
        self._record_response(
            decision_kind='peng',
            resp_kind=RESP_KIND_PENG,
            target_tile_idx=_T2I[tile_val],
            resp_label=1 if ans else 0,
        )
        return ans

    def respond_gang(self, tile_val, context=None) -> bool:
        self.tracker.flush_self_discard_safe()
        self.tracker.sync_own_state(self.cur, self.melds)
        ans = bool(self.teacher.respond_gang(tile_val, context=context))
        self._record_response(
            decision_kind='daiminkan',
            resp_kind=RESP_KIND_DAIMINKAN,
            target_tile_idx=_T2I[tile_val],
            resp_label=1 if ans else 0,
        )
        return ans


# ---------------------------------------------------------------------------
# Worker: run a chunk of games & pack into numpy arrays
# ---------------------------------------------------------------------------


def _build_full_action_game_agents(
    game_idx: int,
    seed: int,
    teacher_2ply_frac: float,
    verify_parity: bool,
) -> Tuple[FullActionCollectorAgent, List[Any], bool]:
    rng = random.Random(seed ^ 0x9E3779B9)

    use_2ply = (rng.random() < teacher_2ply_frac)
    if use_2ply:
        teacher: V2ScoreDPAgent = V2TwoPlySearchAgent(
            name='P0_Collector',
            mode='c_2ply',
            blend_2ply=0.35,
            close_gap=0.40,
            top_k=4,
            verbose=False,
        )
    else:
        teacher = V2ScoreDPAgent(name='P0_Collector', verbose=False)

    collector = FullActionCollectorAgent(teacher, verify_parity=verify_parity)

    # Diverse opponent pool at seats 1..3:
    #   50% 3x V2ScoreDPAgent
    #   25% shuffled [V2ScoreDPAgent, V2FastGreedyAgent, Eval2PlusMeldV2]
    #   25% 3x _EpsV2ScoreDPAgent(eps=0.15, close_delta=0.25)
    bucket = game_idx % 8
    if bucket < 4:
        opps: List[Any] = [
            V2ScoreDPAgent('P1_V2DP', verbose=False),
            V2ScoreDPAgent('P2_V2DP', verbose=False),
            V2ScoreDPAgent('P3_V2DP', verbose=False),
        ]
    elif bucket < 6:
        opps = [
            V2ScoreDPAgent('P1_V2DP', verbose=False),
            V2FastGreedyAgent('P2_V2Greedy', verbose=False),
            Eval2PlusMeldV2('P3_Eval2PlusV2', verbose=False),
        ]
        rng.shuffle(opps)
        for k, ag in enumerate(opps, start=1):
            ag.name = f'P{k}_{ag.name.split("_", 1)[-1]}'
    else:
        opps = [
            _EpsV2ScoreDPAgent('P1_EpsDP', random.Random(seed * 31 + 1), eps=0.15, close_delta=0.25),
            _EpsV2ScoreDPAgent('P2_EpsDP', random.Random(seed * 31 + 2), eps=0.15, close_delta=0.25),
            _EpsV2ScoreDPAgent('P3_EpsDP', random.Random(seed * 31 + 3), eps=0.15, close_delta=0.25),
        ]

    return collector, [collector] + opps, use_2ply


def _run_worker_batch(args: Tuple[int, int, int, float, bool]) -> Dict[str, Any]:
    start_idx, n_games, seed_start, teacher_2ply_frac, verify_parity = args
    fast_core.init()

    st_planes, st_glob, st_legal, st_act = [], [], [], []
    st_ron, st_waits, st_dmk, st_fut, st_hl, st_hsg = [], [], [], [], [], []

    r_planes, r_glob, r_kind, r_label, r_fut = [], [], [], [], []
    r_ron, r_waits, r_dmk, r_hl = [], [], [], []

    stats = {
        'n_games': 0,
        'n_2ply_games': 0,
        'n_parity_checks': 0,
        'n_mask_mismatches': 0,
        'n_wall_mismatches': 0,
        'n_used_mismatches': 0,
        'n_gang_score_checks': 0,
        'n_gang_score_mismatches': 0,
    }

    for off in range(n_games):
        g_idx = start_idx + off
        seed = seed_start + g_idx
        collector, agents, use_2ply = _build_full_action_game_agents(
            g_idx, seed, teacher_2ply_frac, verify_parity
        )

        def _on_start(state, _cfg, _col=collector):
            _col.attach_oracle(state['agents'])
            return state

        hook = RuleHook(name='full_action_oracle_attach', on_game_start=_on_start)
        ruleset = RuleSet(JINBEI_V2, hooks=[hook])
        res = play_game(agents, seed=seed, rules=ruleset)

        my_seat = res['players_order'].index(collector.name)
        total_score = float(res['scores'][my_seat])

        if verify_parity:
            stats['n_gang_score_checks'] += 1
            eng_gs = list(res['gang_scores'])
            trk_gs = [
                collector.tracker.own_gang_score
                if pname == collector.name
                else collector.tracker.get_opp(pname).gang_score
                for pname in res['players_order']
            ]
            if eng_gs != trk_gs:
                stats['n_gang_score_mismatches'] += 1

        stats['n_games'] += 1
        stats['n_2ply_games'] += int(use_2ply)
        stats['n_parity_checks'] += collector.n_parity_checks
        stats['n_mask_mismatches'] += collector.n_mask_mismatches
        stats['n_wall_mismatches'] += collector.n_wall_mismatches
        stats['n_used_mismatches'] += collector.n_used_mismatches

        if collector.buf_st_planes:
            st_planes.extend(collector.buf_st_planes)
            st_glob.extend(collector.buf_st_glob)
            st_legal.extend(collector.buf_st_legal)
            st_act.extend(collector.buf_st_action)
            st_ron.extend(collector.buf_st_aux_ron)
            st_waits.extend(collector.buf_st_aux_waits)
            st_dmk.extend(collector.buf_st_aux_dmk)
            st_fut.extend(total_score - float(gs) for gs in collector.buf_st_sunk_gs)
            st_hl.extend(collector.buf_st_has_locked)
            st_hsg.extend(collector.buf_st_has_sg)

        if collector.buf_r_planes:
            r_planes.extend(collector.buf_r_planes)
            r_glob.extend(collector.buf_r_glob)
            r_kind.extend(collector.buf_r_kind)
            r_label.extend(collector.buf_r_label)
            r_fut.extend(total_score - float(gs) for gs in collector.buf_r_sunk_gs)
            r_ron.extend(collector.buf_r_aux_ron)
            r_waits.extend(collector.buf_r_aux_waits)
            r_dmk.extend(collector.buf_r_aux_dmk)
            r_hl.extend(collector.buf_r_has_locked)

    return {
        'stats': stats,
        'self_turn': {
            'tile_planes': (
                np.stack(st_planes, axis=0)
                if st_planes
                else np.zeros((0, FA_TILE_CHANNELS, 34), dtype=np.float16)
            ),
            'glob_vec': (
                np.stack(st_glob, axis=0)
                if st_glob
                else np.zeros((0, FA_GLOB_DIM), dtype=np.float32)
            ),
            'legal_mask_102': (
                np.stack(st_legal, axis=0)
                if st_legal
                else np.zeros((0, FA_SELF_ACTION_DIM), dtype=np.uint8)
            ),
            'action_102': np.array(st_act, dtype=np.int64),
            'aux_ron': (
                np.stack(st_ron, axis=0) if st_ron else np.zeros((0, 34), dtype=np.uint8)
            ),
            'aux_opp_waits': (
                np.stack(st_waits, axis=0) if st_waits else np.zeros((0, 3, 34), dtype=np.uint8)
            ),
            'aux_dmk': (
                np.stack(st_dmk, axis=0) if st_dmk else np.zeros((0, 34), dtype=np.uint8)
            ),
            'future_score': np.array(st_fut, dtype=np.float32),
            'has_locked': np.array(st_hl, dtype=np.uint8),
            'has_self_gang': np.array(st_hsg, dtype=np.uint8),
        },
        'responses': {
            'tile_planes': (
                np.stack(r_planes, axis=0)
                if r_planes
                else np.zeros((0, FA_TILE_CHANNELS, 34), dtype=np.float16)
            ),
            'glob_vec': (
                np.stack(r_glob, axis=0)
                if r_glob
                else np.zeros((0, FA_GLOB_DIM), dtype=np.float32)
            ),
            'resp_kind': np.array(r_kind, dtype=np.uint8),
            'resp_label': np.array(r_label, dtype=np.uint8),
            'future_score': np.array(r_fut, dtype=np.float32),
            'aux_ron': (
                np.stack(r_ron, axis=0) if r_ron else np.zeros((0, 34), dtype=np.uint8)
            ),
            'aux_opp_waits': (
                np.stack(r_waits, axis=0) if r_waits else np.zeros((0, 3, 34), dtype=np.uint8)
            ),
            'aux_dmk': (
                np.stack(r_dmk, axis=0) if r_dmk else np.zeros((0, 34), dtype=np.uint8)
            ),
            'has_locked': np.array(r_hl, dtype=np.uint8),
        },
    }


def _merge_dicts(parts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = list(parts[0].keys())
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


def _validate_datasets(
    st_data: Dict[str, np.ndarray],
    r_data: Dict[str, np.ndarray],
) -> None:
    for name, ds in (('self_turn', st_data), ('responses', r_data)):
        for k, arr in ds.items():
            if np.issubdtype(arr.dtype, np.floating):
                if not np.all(np.isfinite(arr)):
                    raise AssertionError(f'Non-finite value found in {name}.{k}!')

    n_st = st_data['action_102'].shape[0]
    if n_st > 0:
        acts = st_data['action_102']
        if np.any((acts < 0) | (acts >= FA_SELF_ACTION_DIM)):
            raise AssertionError('action_102 out of [0, 101] range!')
        legal_hit = st_data['legal_mask_102'][np.arange(n_st), acts]
        if not np.all(legal_hit == 1):
            bad = int(np.sum(legal_hit != 1))
            raise AssertionError(f'Found {bad}/{n_st} illegal action_102 labels!')


def generate_full_action_datasets(
    n_games: int = 20000,
    workers: int = 8,
    seed_start: int = 600000,
    out_dir: str = 'output/ml_v2/full_action/train',
    teacher_2ply_frac: float = 0.35,
    verify_parity: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)

    n_workers = max(1, int(workers))
    n_batches = min(n_games, max(n_workers, n_workers * 4))
    base_sz = n_games // n_batches
    rem = n_games % n_batches
    tasks = []
    cursor = 0
    for b in range(n_batches):
        cnt = base_sz + (1 if b < rem else 0)
        if cnt > 0:
            tasks.append((cursor, cnt, seed_start, float(teacher_2ply_frac), bool(verify_parity)))
            cursor += cnt

    results: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
    if n_workers == 1 or len(tasks) == 1:
        for bi, task in enumerate(tasks):
            results[bi] = _run_worker_batch(task)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            fut_map = {pool.submit(_run_worker_batch, task): bi for bi, task in enumerate(tasks)}
            done_games = 0
            for fut in as_completed(fut_map):
                bi = fut_map[fut]
                res = fut.result()
                results[bi] = res
                done_games += res['stats']['n_games']
                if done_games % max(200, n_games // 10) < tasks[bi][1] or done_games == n_games:
                    dt = time.time() - t0
                    print(
                        f'[{done_games}/{n_games} games] {dt:.1f}s ({done_games / max(dt, 1e-6):.1f} games/s)',
                        flush=True,
                    )

    tot_stats: Dict[str, int] = {}
    for r in results:
        assert r is not None
        for k, v in r['stats'].items():
            tot_stats[k] = tot_stats.get(k, 0) + v

    st_data = _merge_dicts([r['self_turn'] for r in results if r is not None])
    r_data = _merge_dicts([r['responses'] for r in results if r is not None])
    _validate_datasets(st_data, r_data)

    st_path = os.path.join(out_dir, 'self_turn.npz')
    r_path = os.path.join(out_dir, 'responses.npz')
    np.savez_compressed(st_path, **st_data)
    np.savez_compressed(r_path, **r_data)

    elapsed = time.time() - t0
    gps = tot_stats['n_games'] / max(elapsed, 1e-6)

    acts = st_data['action_102']
    n_disc = int(np.sum(acts < 34))
    n_ankan = int(np.sum((acts >= 34) & (acts < 68)))
    n_buhang = int(np.sum(acts >= 68))
    n_sg_opps = int(np.sum(st_data['has_self_gang'] > 0))

    rk = r_data['resp_kind']
    rl = r_data['resp_label']
    peng_m = (rk == RESP_KIND_PENG)
    dmk_m = (rk == RESP_KIND_DAIMINKAN)
    tp_m = (rk == RESP_KIND_TENPAI)

    print('\n=== Full-Action Data Generation Summary ===')
    print(
        f'Games: {tot_stats["n_games"]} (2-ply: {tot_stats["n_2ply_games"]}) | '
        f'Time: {elapsed:.2f}s ({gps:.1f} games/s)'
    )
    if verify_parity:
        print(
            f'Parity: mask_mm={tot_stats["n_mask_mismatches"]}/{tot_stats["n_parity_checks"]}, '
            f'wall_mm={tot_stats["n_wall_mismatches"]}, used_mm={tot_stats["n_used_mismatches"]}, '
            f'gang_scores_mm={tot_stats["n_gang_score_mismatches"]}/{tot_stats["n_gang_score_checks"]}'
        )
    print(
        f'self_turn.npz ({os.path.getsize(st_path) / (1024.0 * 1024.0):.2f} MB): '
        f'N={acts.shape[0]} (discard={n_disc}, ankan={n_ankan}, buhang={n_buhang}, '
        f'self_gang_opps={n_sg_opps})'
    )
    print(
        f'responses.npz ({os.path.getsize(r_path) / (1024.0 * 1024.0):.2f} MB): '
        f'M={rk.shape[0]} | '
        f'peng={int(peng_m.sum())} (pos={int(rl[peng_m].sum())}), '
        f'daiminkan={int(dmk_m.sum())} (pos={int(rl[dmk_m].sum())}), '
        f'tenpai={int(tp_m.sum())} (pos={int(rl[tp_m].sum())})'
    )

    return {
        'stats': tot_stats,
        'paths': {'self_turn': st_path, 'responses': r_path},
        'elapsed': elapsed,
        'games_per_sec': gps,
        'counts': {
            'self_turn': int(acts.shape[0]),
            'discard': n_disc,
            'ankan': n_ankan,
            'buhang': n_buhang,
            'self_gang_opps': n_sg_opps,
            'responses': int(rk.shape[0]),
            'peng': int(peng_m.sum()),
            'peng_pos': int(rl[peng_m].sum()),
            'daiminkan': int(dmk_m.sum()),
            'daiminkan_pos': int(rl[dmk_m].sum()),
            'tenpai': int(tp_m.sum()),
            'tenpai_pos': int(rl[tp_m].sum()),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description='Generate Full-Action jinbei_v2 ML datasets (self_turn + responses).'
    )
    parser.add_argument('--n-games', type=int, default=20000, help='Number of games to simulate.')
    parser.add_argument('--workers', type=int, default=8, help='Multiprocessing worker count.')
    parser.add_argument('--seed-start', type=int, default=600000, help='Starting random seed.')
    parser.add_argument(
        '--out-dir',
        type=str,
        default='output/ml_v2/full_action/train',
        help='Output directory for self_turn.npz and responses.npz.',
    )
    parser.add_argument(
        '--teacher-2ply-frac',
        type=float,
        default=0.35,
        help='Fraction of games using V2TwoPlySearchAgent(c_2ply) at Seat 0.',
    )
    parser.add_argument(
        '--no-verify',
        action='store_true',
        help='Disable per-step tracker parity checks.',
    )
    args = parser.parse_args(argv)

    generate_full_action_datasets(
        n_games=args.n_games,
        workers=args.workers,
        seed_start=args.seed_start,
        out_dir=args.out_dir,
        teacher_2ply_frac=args.teacher_2ply_frac,
        verify_parity=(not args.no_verify),
    )


if __name__ == '__main__':
    main()
