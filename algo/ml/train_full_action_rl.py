# -*- coding: utf-8 -*-
"""Apple M3 MPS GPU-Accelerated Full-Action Duplicate-Paired Self-Play PPO Trainer.

Trains `SuitIsolatedFullActionNet` (750,528 params) end-to-end with Duplicate-Paired
Self-Play PPO + KL Anchor + 6x Exact Suit-Permutation Augmentation + God-View Aux Retention
across ALL 4 Mahjong decision heads jointly:
  1. `self_action_logits` (`102`-way masked softmax: `0..33` discard, `34..67` ankan, `68..101` buhang)
  2. `peng_logits`        (`2`-way softmax: `[pass, peng]`)
  3. `dmk_logits`         (`2`-way softmax: `[pass, daiminkan]`)
  4. `tenpai_logits`      (`2`-way softmax: `[skip, declare]`)

Hardware Architecture (Apple Silicon M3):
  - Multiprocess Rollout & Held-Out Eval Workers: ALWAYS `device='cpu'` + `torch.set_num_threads(1)`
    (MPS cannot be forked/shared across processes; CPU B=1 inference across 8 workers is fast!).
  - Main-Process PPO Gradient Updates: defaults `--device auto` -> `'mps'` on Apple Silicon,
    else `'cuda'`, else `'cpu'`.

100% Pure End-to-End Neural Policy (`V2FullActionNNAgent`, ZERO C-core DP anywhere!):
  - Game A (Explorer `pi_theta`): `V2FullActionNNAgent` with controlled exploration
    (`--temp 0.50` on `self_turn`, `--resp-temp 0.50` on `peng`/`daiminkan`/`tenpai`) and
    `trajectory_callback` recording every decision + exact God-view aux labels via `RuleHook`.
  - Game B (Paired Baseline on exact same `(seed, seat, 3-opp lineup)`):
    `--pair-baseline mixed` (50% frozen `pi_ref` + 50% `V2ScoreDPAgent`), or `ref`, or `v2dp`.
  - Diverse Opponent League at seats 1..3:
      * 40% Self-Play (25% `pi_theta` greedy + 15% `pi_prev` greedy)
      * 35% `V2ScoreDPAgent`
      * 15% `V2TwoPlySearchAgent(mode='c_2ply', blend_2ply=0.35, close_gap=0.40, top_k=4)`
      * 10% `V2FastGreedyAgent` (5%) / `Eval2PlusMeldV2` (5%)
  - Variance-reduced credit assignment with chronological 4-head divergence masking/weighting:
      `R_fut(t) = score_A - sunk_gang_score_t`
      `adv_raw(t) = 0.65 * (score_A - score_B) + 0.35 * (R_fut(t) - v_pred(t))`
      identical zero-diff pairs -> `0.0`; pre-divergence -> `0.5x`; post-divergence -> `1.5x`;
      standardized & clipped to `[-3.0, +3.0]`.
  - Cached Fast Held-Out Duplicate Eval Gate after EVERY iteration (`eval_seeds=150` -> 600 pairs)
    comparing pure `V2FullActionNNAgent(aux_guard_beta=2.0)` vs `pi_init` AND vs `V2ScoreDPAgent`.

Safe lazy PyTorch import: never crashes on runtimes without `torch`.

CLI example:
    PYTHONPATH=. /opt/homebrew/bin/python3.13 algo/ml/train_full_action_rl.py \
        --init-ckpt output/ml_v2/models/full_action/fa_pretrain.pt \
        --out-ckpt output/ml_v2/models/full_action/fa_rl_best.pt \
        --iters 10 --pairs-per-iter 320 --workers 8 --eval-seeds 150 \
        --pair-baseline mixed --time-budget-min 8.5 --device auto
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import random
import sys
import tempfile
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
from algo.ml.data_gen import _oracle_opp_waits_and_mults
from algo.ml.features import V2ObservableTracker
from algo.ml.full_action_models import (
    FA_GLOB_DIM,
    FA_SELF_ACTION_DIM,
    FA_TILE_CHANNELS,
    RESP_KIND_DAIMINKAN,
    RESP_KIND_PENG,
    RESP_KIND_TENPAI,
    SuitIsolatedFullActionNet,
    count_parameters,
    load_full_action_checkpoint,
    permute_full_action_batch,
    save_full_action_checkpoint,
)
from algo.ml.search_agent import V2TwoPlySearchAgent
from driver.engine import play_game
from rules.presets import JINBEI_V2
from rules.ruleset import RuleHook, RuleSet, resolve_ruleset

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

_T2I = fast_core.TILE_TO_IDX

_DECISION_KIND_TO_RESP_KIND: Dict[str, int] = {
    'peng': RESP_KIND_PENG,
    'daiminkan': RESP_KIND_DAIMINKAN,
    'tenpai': RESP_KIND_TENPAI,
}


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            'PyTorch is required for algo.ml.train_full_action_rl. '
            'Run with `/opt/homebrew/bin/python3.13` or install torch.'
        )


def resolve_device(device_spec: str = 'auto') -> str:
    """Resolve `'auto'` -> `'mps'` (Apple Silicon) -> `'cuda'` -> `'cpu'`."""
    spec = str(device_spec).strip().lower()
    if spec != 'auto':
        return spec
    if _HAS_TORCH:
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        if torch.cuda.is_available():
            return 'cuda'
    return 'cpu'


def _sync_device(device: str) -> None:
    if not _HAS_TORCH:
        return
    if device == 'mps' and hasattr(torch, 'mps'):
        torch.mps.synchronize()
    elif device.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()


def _set_worker_single_thread() -> None:
    if _HAS_TORCH:
        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass


# Bounded worker-local CPU model cache: (abs_path, mtime_ns) -> SuitIsolatedFullActionNet(cpu)
_WORKER_FA_MODEL_CACHE: Dict[Tuple[str, int], Any] = {}


def _load_worker_fa_model(ckpt_path: str) -> SuitIsolatedFullActionNet:
    _require_torch()
    _set_worker_single_thread()
    abs_p = os.path.abspath(ckpt_path)
    try:
        mtime = os.stat(abs_p).st_mtime_ns
    except OSError:
        mtime = 0
    key = (abs_p, mtime)
    model = _WORKER_FA_MODEL_CACHE.get(key)
    if model is None:
        if len(_WORKER_FA_MODEL_CACHE) >= 6:
            _WORKER_FA_MODEL_CACHE.clear()
        model, _meta = load_full_action_checkpoint(abs_p, device='cpu')
        model.eval()
        _WORKER_FA_MODEL_CACHE[key] = model
    return model


# ---------------------------------------------------------------------------
# Oracle God-View Aux Labels (STRICTLY label-only, zero leakage)
# ---------------------------------------------------------------------------


def _build_oracle_v2_params(ruleset: RuleSet) -> Any:
    cfg = ruleset.config
    is_flat = (cfg.yaku_profile == 'flat')
    return fast_core.make_v2_params(
        n_tiles=len(ruleset.tileset.valid_pyids),
        wall_rem=0,
        opp_hidden_ankans=0,
        allow_7p=cfg.allow_seven_pairs,
        strict_7p=cfg.strict_seven_pairs,
        forbid_false_tenpai=cfg.forbid_false_tenpai,
        mandatory_tenpai=cfg.mandatory_tenpai,
        yibaosan_enabled=cfg.yibaosan_enabled,
        allow_peng=cfg.allow_peng,
        has_chi=False,
        base_win_unit=max(1, cfg.base_win_unit),
        mult_7p=1 if is_flat else cfg.yaku_seven_pairs_mult,
        mult_toitoi=1 if is_flat else cfg.yaku_toitoi_mult,
        mult_qingyise=1 if is_flat else cfg.yaku_qingyise_mult,
        mult_tenpai=1 if is_flat else cfg.tenpai_win_mult,
        max_mult=cfg.max_multiplier or 0,
        assume_locked=True,
        enable_yaku_branches=False,
        expand_improve=0,
    )


def _compute_oracle_aux_labels(
    tracker: V2ObservableTracker,
    oracle_by_name: Dict[str, Any],
    p_ron: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute exact God-view aux targets `(aux_ron_34, aux_opp_waits_3x34, aux_dmk_34, has_locked)`."""
    aux_ron = np.zeros((34,), dtype=np.uint8)
    aux_opp_waits = np.zeros((3, 34), dtype=np.uint8)
    aux_dmk = np.zeros((34,), dtype=np.uint8)

    locked_opps = tracker.locked_opps
    has_locked = 1 if locked_opps else 0
    nt = tracker.n_tiles
    can_dmk_wall = tracker.wall_rem > 0

    opps_ccw = tracker.opponents_ccw()
    for oi, opp_name in enumerate(opps_ccw[:3]):
        opp_ag = oracle_by_name.get(opp_name)
        if opp_ag is None:
            continue
        waits_34, _mults_34, opp_c34 = _oracle_opp_waits_and_mults(opp_ag, p_ron)
        aux_opp_waits[oi] = waits_34
        if opp_name in locked_opps:
            aux_ron |= waits_34
        elif can_dmk_wall:
            for t in range(nt):
                if int(opp_c34[t]) == 3:
                    aux_dmk[t] = 1

    return aux_ron, aux_opp_waits, aux_dmk, has_locked


# ---------------------------------------------------------------------------
# Explorer Agent (`V2FullActionNNAgent` with separate `temp`/`resp_temp`) & Trace Wrapper
# ---------------------------------------------------------------------------


def _make_fa_agent_cls():
    from algo.ml.full_action_agent import V2FullActionNNAgent

    return V2FullActionNNAgent


class _FullActionExplorerFactory:
    """Lazy factory returning a `V2FullActionNNAgent` with independent `self_temp` & `resp_temp`."""

    _CLS_CACHE: Optional[type] = None

    @classmethod
    def create(
        cls,
        *,
        name: str,
        model: Any,
        self_temp: float,
        resp_temp: float,
        seed: int,
        trajectory_callback: Any,
        aux_guard_beta: float = 0.0,
    ) -> Any:
        _require_torch()
        if cls._CLS_CACHE is None:
            V2FullActionNNAgent = _make_fa_agent_cls()

            class _FullActionExplorerAgent(V2FullActionNNAgent):
                def __init__(
                    self,
                    *,
                    name: str,
                    model: Any,
                    self_temp: float,
                    resp_temp: float,
                    seed: int,
                    trajectory_callback: Any,
                    aux_guard_beta: float,
                ) -> None:
                    super().__init__(
                        name=name,
                        model=model,
                        aux_guard_beta=aux_guard_beta,
                        temperature=self_temp,
                        seed=seed,
                        trajectory_callback=trajectory_callback,
                        device='cpu',
                        verbose=False,
                    )
                    self.self_temp: float = float(self_temp)
                    self.resp_temp: float = float(resp_temp)

                def _decide_self_turn(self, candidates=None) -> int:
                    self.temperature = self.self_temp
                    return super()._decide_self_turn(candidates=candidates)

                def _decide_binary_response(
                    self,
                    *,
                    decision_kind: str,
                    head_key: str,
                    target_tile_idx: int,
                    hand_override=None,
                ) -> bool:
                    self.temperature = self.resp_temp
                    return super()._decide_binary_response(
                        decision_kind=decision_kind,
                        head_key=head_key,
                        target_tile_idx=target_tile_idx,
                        hand_override=hand_override,
                    )

            cls._CLS_CACHE = _FullActionExplorerAgent

        return cls._CLS_CACHE(
            name=name,
            model=model,
            self_temp=self_temp,
            resp_temp=resp_temp,
            seed=seed,
            trajectory_callback=trajectory_callback,
            aux_guard_beta=aux_guard_beta,
        )


class _FullActionTraceWrapper(base_agent.Agent):
    """Transparent wrapper around ANY Game B agent recording chronological 4-head decisions."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.name = inner.name
        self.verbose = getattr(inner, 'verbose', False)
        self.action_trace: List[Tuple[str, int]] = []

    @property
    def cur(self):
        return self._inner.cur

    @cur.setter
    def cur(self, value):
        self._inner.cur = value

    @property
    def melds(self):
        return self._inner.melds

    @melds.setter
    def melds(self, value):
        self._inner.melds = value

    @property
    def context(self):
        return getattr(self._inner, 'context', None)

    def set_players_order(self, players_order: Sequence[str]) -> None:
        if hasattr(self._inner, 'set_players_order'):
            self._inner.set_players_order(players_order)
        else:
            trk = getattr(self._inner, 'tracker', None)
            if trk is not None:
                trk.set_players_order(players_order)

    def on_rules(self, ruleset) -> None:
        if hasattr(self._inner, 'on_rules'):
            self._inner.on_rules(ruleset)

    def init_tiles(self, l) -> None:
        self._inner.init_tiles(l)
        self.action_trace = []

    def add(self, t):
        return self._inner.add(t)

    def add_meld(self, mtype, tile_val):
        return self._inner.add_meld(mtype, tile_val)

    def handle_msg(self, msg):
        return self._inner.handle_msg(msg)

    def _can_peng(self, tile_val):
        return self._inner._can_peng(tile_val)

    def _can_gang(self, tile_val):
        return self._inner._can_gang(tile_val)

    def respond_hu(self, tile_val, context=None):
        return self._inner.respond_hu(tile_val, context=context)

    def choose_self_gang(self, candidates, context=None):
        choice = self._inner.choose_self_gang(candidates, context=context)
        if choice is not None:
            gtype, gtile = choice
            t_idx = int(_T2I[gtile])
            a102 = (34 + t_idx) if gtype == 'ankan' else (68 + t_idx)
            self.action_trace.append(('self_turn', a102))
        return choice

    def next(self):
        tile = self._inner.next()
        self.action_trace.append(('self_turn', int(_T2I[tile])))
        return tile

    def respond_peng(self, tile_val, context=None):
        ans = bool(self._inner.respond_peng(tile_val, context=context))
        self.action_trace.append(('peng', 1 if ans else 0))
        return ans

    def respond_gang(self, tile_val, context=None):
        ans = bool(self._inner.respond_gang(tile_val, context=context))
        self.action_trace.append(('daiminkan', 1 if ans else 0))
        return ans

    def declare_tenpai(self, hand, context=None):
        ans = bool(self._inner.declare_tenpai(hand, context=context))
        self.action_trace.append(('tenpai', 1 if ans else 0))
        return ans


# ---------------------------------------------------------------------------
# Diverse Opponent League Builder (shared by Game A and Game B)
# ---------------------------------------------------------------------------


def _sample_opponent_specs(seed: int, pair_idx: int) -> List[str]:
    """Deterministically sample 3 opponent kinds for `(seed, pair_idx)`:

      - 40% Self-Play (`25%` `sp_cur` + `15%` `sp_prev`, greedy `V2FullActionNNAgent`)
      - 35% `v2dp` (`V2ScoreDPAgent`)
      - 15% `twoply` (`V2TwoPlySearchAgent(blend_2ply=0.35)`)
      - 10% `v2greedy` (5%) / `eval2plusv2` (5%)
    """
    rng = random.Random((seed * 1000003) ^ (pair_idx * 9176) ^ 0x51F15E)
    specs: List[str] = []
    for _ in range(3):
        u = rng.random()
        if u < 0.25:
            specs.append('sp_cur')
        elif u < 0.40:
            specs.append('sp_prev')
        elif u < 0.75:
            specs.append('v2dp')
        elif u < 0.90:
            specs.append('twoply')
        elif u < 0.95:
            specs.append('v2greedy')
        else:
            specs.append('eval2plusv2')
    return specs


def _instantiate_opponent(
    spec: str,
    seat_name: str,
    *,
    cur_model: Any,
    prev_model: Any,
    opp_aux_guard_beta: float = 2.0,
) -> Any:
    if spec == 'sp_cur':
        V2FullActionNNAgent = _make_fa_agent_cls()
        return V2FullActionNNAgent(
            name=seat_name,
            model=cur_model,
            aux_guard_beta=opp_aux_guard_beta,
            temperature=0.0,
            device='cpu',
            verbose=False,
        )
    if spec == 'sp_prev':
        V2FullActionNNAgent = _make_fa_agent_cls()
        return V2FullActionNNAgent(
            name=seat_name,
            model=prev_model,
            aux_guard_beta=opp_aux_guard_beta,
            temperature=0.0,
            device='cpu',
            verbose=False,
        )
    if spec == 'v2dp':
        return V2ScoreDPAgent(seat_name, verbose=False)
    if spec == 'twoply':
        return V2TwoPlySearchAgent(
            name=seat_name,
            mode='c_2ply',
            blend_2ply=0.35,
            close_gap=0.40,
            top_k=4,
            verbose=False,
        )
    if spec == 'v2greedy':
        return V2FastGreedyAgent(seat_name, verbose=False)
    if spec == 'eval2plusv2':
        return Eval2PlusMeldV2(seat_name, verbose=False)
    raise ValueError(f'Unknown opponent spec: {spec!r}')


def _place_in_seats(hero_seat: int, hero_agent: Any, opp_agents: Sequence[Any]) -> List[Any]:
    seats: List[Any] = [None, None, None, None]
    seats[hero_seat] = hero_agent
    oi = 0
    for s in range(4):
        if s != hero_seat:
            seats[s] = opp_agents[oi]
            oi += 1
    return seats


# ---------------------------------------------------------------------------
# Multiprocess CPU Rollout Worker (ALWAYS device='cpu', 1 thread/worker)
# ---------------------------------------------------------------------------


def _fa_dup_ppo_rollout_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    _set_worker_single_thread()
    fast_core.init()

    pair_items: List[Tuple[int, int, int]] = task['pair_items']  # [(pair_idx, seed, hero_seat)]
    cur_ckpt: str = task['cur_ckpt']
    prev_ckpt: str = task['prev_ckpt']
    ref_ckpt: str = task['ref_ckpt']
    pair_baseline: str = task['pair_baseline']
    self_temp: float = task['self_temp']
    resp_temp: float = task['resp_temp']
    iter_idx: int = task['iter_idx']
    opp_aux_guard_beta: float = task['opp_aux_guard_beta']

    cur_model = _load_worker_fa_model(cur_ckpt)
    prev_model = _load_worker_fa_model(prev_ckpt)
    ref_model = _load_worker_fa_model(ref_ckpt)
    V2FullActionNNAgent = _make_fa_agent_cls()

    base_ruleset = resolve_ruleset(JINBEI_V2)
    p_ron = _build_oracle_v2_params(base_ruleset)

    # Self-turn buffers
    st_planes: List[np.ndarray] = []
    st_glob: List[np.ndarray] = []
    st_legal: List[np.ndarray] = []
    st_act: List[int] = []
    st_v_pred: List[float] = []
    st_r_fut: List[float] = []
    st_delta_s: List[float] = []
    st_ppo_w: List[float] = []
    st_ron: List[np.ndarray] = []
    st_waits: List[np.ndarray] = []
    st_dmk: List[np.ndarray] = []
    st_hl: List[int] = []
    st_hsg: List[int] = []

    # Response buffers (peng=0, daiminkan=1, tenpai=2)
    r_planes: List[np.ndarray] = []
    r_glob: List[np.ndarray] = []
    r_kind: List[int] = []
    r_act: List[int] = []
    r_v_pred: List[float] = []
    r_r_fut: List[float] = []
    r_delta_s: List[float] = []
    r_ppo_w: List[float] = []

    pair_delta_scores: List[float] = []
    pair_scores_a: List[float] = []
    pair_scores_b: List[float] = []
    pair_is_ref_base: List[int] = []
    n_identical_pairs = 0
    n_diverged_pairs = 0

    for pair_idx, seed, hero_seat in pair_items:
        opp_specs = _sample_opponent_specs(seed, pair_idx)
        hero_name = f'Seat{hero_seat}_Hero'
        opp_names = [f'Seat{s}_Opp' for s in range(4) if s != hero_seat]

        # ---- Game A: Explorer pi_theta (pure V2FullActionNNAgent) ----
        game_events: List[Dict[str, Any]] = []
        trace_a: List[Tuple[str, int]] = []
        oracle_holder: Dict[str, Any] = {'by_name': {}, 'hero': None}

        def _traj_cb(
            payload: Dict[str, Any],
            _events=game_events,
            _trace=trace_a,
            _oh=oracle_holder,
        ) -> None:
            dk = str(payload['decision_kind'])
            act = int(payload['action'])
            _trace.append((dk, act))
            ev: Dict[str, Any] = {
                'decision_kind': dk,
                'tile_planes': payload['tile_planes'].astype(np.float16),
                'glob_vec': payload['glob_vec'].astype(np.float32),
                'action': act,
                'value': float(payload['value']),
                'sunk_gang_score': float(payload['sunk_gang_score']),
                'has_locked': int(payload['has_locked']),
            }
            if dk == 'self_turn':
                ev['legal_mask_102'] = payload['legal_mask_102'].astype(np.uint8)
                ev['has_self_gang'] = int(payload.get('has_self_gang', 0))
                hero_ref = _oh['hero']
                obn = _oh['by_name']
                if hero_ref is not None and obn:
                    a_ron, a_waits, a_dmk, h_lck = _compute_oracle_aux_labels(
                        hero_ref.tracker, obn, p_ron
                    )
                    ev['aux_ron'] = a_ron
                    ev['aux_opp_waits'] = a_waits
                    ev['aux_dmk'] = a_dmk
                    ev['has_locked'] = int(h_lck)
                else:
                    ev['aux_ron'] = np.zeros((34,), dtype=np.uint8)
                    ev['aux_opp_waits'] = np.zeros((3, 34), dtype=np.uint8)
                    ev['aux_dmk'] = np.zeros((34,), dtype=np.uint8)
            _events.append(ev)

        rng_seed_a = (seed * 2654435761 + pair_idx * 31337 + iter_idx * 999983) & 0xFFFFFFFF
        hero_a = _FullActionExplorerFactory.create(
            name=hero_name,
            model=cur_model,
            self_temp=self_temp,
            resp_temp=resp_temp,
            seed=rng_seed_a,
            trajectory_callback=_traj_cb,
            aux_guard_beta=0.0,
        )
        oracle_holder['hero'] = hero_a

        opps_a = [
            _instantiate_opponent(
                sp,
                nm,
                cur_model=cur_model,
                prev_model=prev_model,
                opp_aux_guard_beta=opp_aux_guard_beta,
            )
            for sp, nm in zip(opp_specs, opp_names)
        ]
        seats_a = _place_in_seats(hero_seat, hero_a, opps_a)

        def _on_start_a(state, _cfg, _oh=oracle_holder):
            ags = state['agents']
            _oh['by_name'] = {a.name: a for a in ags}
            names = [a.name for a in ags]
            for ag in ags:
                if hasattr(ag, 'set_players_order'):
                    ag.set_players_order(names)
                elif getattr(ag, 'tracker', None) is not None:
                    ag.tracker.set_players_order(names)
            return state

        rs_a = RuleSet(JINBEI_V2, hooks=[RuleHook(name='fa_rl_a_hook', on_game_start=_on_start_a)])
        res_a = play_game(seats_a, seed=seed, rules=rs_a)
        score_a = float(res_a['scores'][hero_seat])

        # ---- Game B: Paired Baseline on EXACT SAME (seed, seat, 3-opp lineup) ----
        if pair_baseline == 'v2dp':
            use_ref_base = False
        elif pair_baseline == 'ref':
            use_ref_base = True
        else:  # 'mixed': 50% frozen pi_ref + 50% V2ScoreDPAgent
            use_ref_base = (pair_idx % 2 == 0)

        if use_ref_base:
            base_inner = V2FullActionNNAgent(
                name=hero_name,
                model=ref_model,
                aux_guard_beta=0.0,
                temperature=0.0,
                device='cpu',
                verbose=False,
            )
        else:
            base_inner = V2ScoreDPAgent(hero_name, verbose=False)

        hero_b = _FullActionTraceWrapper(base_inner)
        opps_b = [
            _instantiate_opponent(
                sp,
                nm,
                cur_model=cur_model,
                prev_model=prev_model,
                opp_aux_guard_beta=opp_aux_guard_beta,
            )
            for sp, nm in zip(opp_specs, opp_names)
        ]
        seats_b = _place_in_seats(hero_seat, hero_b, opps_b)

        def _on_start_b(state, _cfg):
            ags = state['agents']
            names = [a.name for a in ags]
            for ag in ags:
                if hasattr(ag, 'set_players_order'):
                    ag.set_players_order(names)
                elif getattr(ag, 'tracker', None) is not None:
                    ag.tracker.set_players_order(names)
            return state

        rs_b = RuleSet(JINBEI_V2, hooks=[RuleHook(name='fa_rl_b_hook', on_game_start=_on_start_b)])
        res_b = play_game(seats_b, seed=seed, rules=rs_b)
        score_b = float(res_b['scores'][hero_seat])

        delta_s = score_a - score_b
        pair_delta_scores.append(delta_s)
        pair_scores_a.append(score_a)
        pair_scores_b.append(score_b)
        pair_is_ref_base.append(1 if use_ref_base else 0)

        n_events = len(game_events)
        if n_events == 0:
            continue

        # Chronological 4-head divergence masking/weighting
        trace_b = hero_b.action_trace
        all_matched = (trace_a == trace_b)
        if all_matched and abs(delta_s) < 1e-9:
            n_identical_pairs += 1
            step_weights = [0.0] * n_events
        elif all_matched:
            n_diverged_pairs += 1
            step_weights = [1.0] * n_events
        else:
            n_diverged_pairs += 1
            min_len = min(len(trace_a), len(trace_b))
            t_div = min_len
            for t in range(min_len):
                if trace_a[t] != trace_b[t]:
                    t_div = t
                    break
            step_weights = [0.5 if t < t_div else 1.5 for t in range(n_events)]

        for ev, pw in zip(game_events, step_weights):
            r_fut_val = score_a - ev['sunk_gang_score']
            dk = ev['decision_kind']
            if dk == 'self_turn':
                st_planes.append(ev['tile_planes'])
                st_glob.append(ev['glob_vec'])
                st_legal.append(ev['legal_mask_102'])
                st_act.append(ev['action'])
                st_v_pred.append(ev['value'])
                st_r_fut.append(r_fut_val)
                st_delta_s.append(delta_s)
                st_ppo_w.append(pw)
                st_ron.append(ev['aux_ron'])
                st_waits.append(ev['aux_opp_waits'])
                st_dmk.append(ev['aux_dmk'])
                st_hl.append(ev['has_locked'])
                st_hsg.append(ev['has_self_gang'])
            else:
                rk = _DECISION_KIND_TO_RESP_KIND[dk]
                r_planes.append(ev['tile_planes'])
                r_glob.append(ev['glob_vec'])
                r_kind.append(rk)
                r_act.append(ev['action'])
                r_v_pred.append(ev['value'])
                r_r_fut.append(r_fut_val)
                r_delta_s.append(delta_s)
                r_ppo_w.append(pw)

    n_st = len(st_act)
    n_r = len(r_act)
    return {
        'self_turn': {
            'tile_planes': (
                np.stack(st_planes, axis=0)
                if n_st
                else np.zeros((0, FA_TILE_CHANNELS, 34), dtype=np.float16)
            ),
            'glob_vec': (
                np.stack(st_glob, axis=0)
                if n_st
                else np.zeros((0, FA_GLOB_DIM), dtype=np.float32)
            ),
            'legal_mask_102': (
                np.stack(st_legal, axis=0)
                if n_st
                else np.zeros((0, FA_SELF_ACTION_DIM), dtype=np.uint8)
            ),
            'action': np.array(st_act, dtype=np.int64),
            'v_pred': np.array(st_v_pred, dtype=np.float32),
            'r_fut': np.array(st_r_fut, dtype=np.float32),
            'delta_s': np.array(st_delta_s, dtype=np.float32),
            'ppo_weight': np.array(st_ppo_w, dtype=np.float32),
            'aux_ron': (
                np.stack(st_ron, axis=0) if n_st else np.zeros((0, 34), dtype=np.uint8)
            ),
            'aux_opp_waits': (
                np.stack(st_waits, axis=0) if n_st else np.zeros((0, 3, 34), dtype=np.uint8)
            ),
            'aux_dmk': (
                np.stack(st_dmk, axis=0) if n_st else np.zeros((0, 34), dtype=np.uint8)
            ),
            'has_locked': np.array(st_hl, dtype=np.uint8),
            'has_self_gang': np.array(st_hsg, dtype=np.uint8),
        },
        'responses': {
            'tile_planes': (
                np.stack(r_planes, axis=0)
                if n_r
                else np.zeros((0, FA_TILE_CHANNELS, 34), dtype=np.float16)
            ),
            'glob_vec': (
                np.stack(r_glob, axis=0)
                if n_r
                else np.zeros((0, FA_GLOB_DIM), dtype=np.float32)
            ),
            'resp_kind': np.array(r_kind, dtype=np.uint8),
            'action': np.array(r_act, dtype=np.int64),
            'v_pred': np.array(r_v_pred, dtype=np.float32),
            'r_fut': np.array(r_r_fut, dtype=np.float32),
            'delta_s': np.array(r_delta_s, dtype=np.float32),
            'ppo_weight': np.array(r_ppo_w, dtype=np.float32),
        },
        'pair_delta_scores': np.array(pair_delta_scores, dtype=np.float32),
        'pair_scores_a': np.array(pair_scores_a, dtype=np.float32),
        'pair_scores_b': np.array(pair_scores_b, dtype=np.float32),
        'pair_is_ref_base': np.array(pair_is_ref_base, dtype=np.uint8),
        'n_identical_pairs': n_identical_pairs,
        'n_diverged_pairs': n_diverged_pairs,
    }


def _merge_subdict(parts: List[Dict[str, Any]], section: str) -> Dict[str, np.ndarray]:
    keys = list(parts[0][section].keys())
    return {k: np.concatenate([p[section][k] for p in parts], axis=0) for k in keys}


def collect_fa_dup_ppo_batch(
    *,
    n_pairs: int,
    seed_start: int,
    iter_idx: int,
    cur_ckpt: str,
    prev_ckpt: str,
    ref_ckpt: str,
    pair_baseline: str,
    self_temp: float,
    resp_temp: float,
    opp_aux_guard_beta: float,
    n_workers: int,
) -> Dict[str, Any]:
    """Collect `n_pairs` full-action duplicate-paired games across CPU workers."""
    all_items = [(i, seed_start + i, i % 4) for i in range(n_pairs)]
    n_chunks = max(1, min(n_pairs, n_workers * 2 if n_workers > 1 else 1))
    chunks: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_chunks)]
    for idx, item in enumerate(all_items):
        chunks[idx % n_chunks].append(item)

    tasks = [
        {
            'pair_items': ch,
            'cur_ckpt': cur_ckpt,
            'prev_ckpt': prev_ckpt,
            'ref_ckpt': ref_ckpt,
            'pair_baseline': pair_baseline,
            'self_temp': self_temp,
            'resp_temp': resp_temp,
            'iter_idx': iter_idx,
            'opp_aux_guard_beta': opp_aux_guard_beta,
        }
        for ch in chunks
        if ch
    ]

    parts: List[Dict[str, Any]] = []
    if n_workers <= 1 or len(tasks) == 1:
        for t in tasks:
            parts.append(_fa_dup_ppo_rollout_worker(t))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_fa_dup_ppo_rollout_worker, t) for t in tasks]
            for fut in as_completed(futs):
                parts.append(fut.result())

    return {
        'self_turn': _merge_subdict(parts, 'self_turn'),
        'responses': _merge_subdict(parts, 'responses'),
        'pair_delta_scores': np.concatenate([p['pair_delta_scores'] for p in parts], axis=0),
        'pair_scores_a': np.concatenate([p['pair_scores_a'] for p in parts], axis=0),
        'pair_scores_b': np.concatenate([p['pair_scores_b'] for p in parts], axis=0),
        'pair_is_ref_base': np.concatenate([p['pair_is_ref_base'] for p in parts], axis=0),
        'n_identical_pairs': int(sum(p['n_identical_pairs'] for p in parts)),
        'n_diverged_pairs': int(sum(p['n_diverged_pairs'] for p in parts)),
    }


# ---------------------------------------------------------------------------
# Held-Out Duplicate Eval Gate (CPU workers, pure V2FullActionNNAgent(beta=2.0))
# ---------------------------------------------------------------------------


def _fa_eval_games_worker(task: Dict[str, Any]) -> List[Tuple[int, float, int, int]]:
    """Run deterministic candidate on `(pair_id, seed, seat)` vs 3 `V2ScoreDPAgent`."""
    _set_worker_single_thread()
    fast_core.init()

    items: List[Tuple[int, int, int]] = task['items']
    cand_kind: str = task['cand_kind']  # 'full_action' or 'v2dp'
    ckpt_path: Optional[str] = task['ckpt_path']
    aux_guard_beta: float = task['aux_guard_beta']

    model = None
    V2FullActionNNAgent = None
    if cand_kind == 'full_action':
        assert ckpt_path is not None
        model = _load_worker_fa_model(ckpt_path)
        V2FullActionNNAgent = _make_fa_agent_cls()

    out: List[Tuple[int, float, int, int]] = []
    for pair_id, seed, seat in items:
        cand_name = f'Cand@{seat}'
        if cand_kind == 'full_action':
            cand = V2FullActionNNAgent(
                name=cand_name,
                model=model,
                aux_guard_beta=aux_guard_beta,
                temperature=0.0,
                device='cpu',
                verbose=False,
            )
        else:
            cand = V2ScoreDPAgent(cand_name, verbose=False)

        opps = [
            V2ScoreDPAgent(f'Opp{s}', verbose=False)
            for s in range(4)
            if s != seat
        ]
        seats = _place_in_seats(seat, cand, opps)
        names = [a.name for a in seats]
        if hasattr(cand, 'set_players_order'):
            cand.set_players_order(names)

        res = play_game(seats, seed=seed, rules=JINBEI_V2)
        sc = float(res['scores'][seat])
        won = 1 if res.get('winner') == cand_name else 0
        dealin = 1 if (res.get('win_type') == 'ron' and res.get('dealer') == cand_name) else 0
        out.append((pair_id, sc, won, dealin))
    return out


def run_heldout_eval_table(
    *,
    cand_kind: str,
    ckpt_path: Optional[str],
    eval_seeds: int,
    seed_start: int,
    aux_guard_beta: float,
    n_workers: int,
) -> Dict[str, np.ndarray]:
    """Run deterministic candidate on `eval_seeds * 4` mirrored `(seed, seat)` games on CPU."""
    items: List[Tuple[int, int, int]] = []
    pid = 0
    for s_off in range(eval_seeds):
        seed = seed_start + s_off
        for seat in range(4):
            items.append((pid, seed, seat))
            pid += 1

    n_pairs = len(items)
    n_chunks = max(1, min(n_pairs, n_workers * 2 if n_workers > 1 else 1))
    chunks: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_chunks)]
    for idx, it in enumerate(items):
        chunks[idx % n_chunks].append(it)

    tasks = [
        {
            'items': ch,
            'cand_kind': cand_kind,
            'ckpt_path': ckpt_path,
            'aux_guard_beta': aux_guard_beta,
        }
        for ch in chunks
        if ch
    ]

    scores = np.zeros((n_pairs,), dtype=np.float64)
    wins = np.zeros((n_pairs,), dtype=np.int32)
    dealins = np.zeros((n_pairs,), dtype=np.int32)

    if n_workers <= 1 or len(tasks) == 1:
        results = [_fa_eval_games_worker(t) for t in tasks]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_fa_eval_games_worker, t) for t in tasks]
            for fut in as_completed(futs):
                results.append(fut.result())

    for part in results:
        for pair_id, sc, won, di in part:
            scores[pair_id] = sc
            wins[pair_id] = won
            dealins[pair_id] = di

    return {'scores': scores, 'wins': wins, 'dealins': dealins}


def summarize_paired_eval(
    cand: Dict[str, np.ndarray],
    base: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Compute exact paired score diff, 95% CI, win-rate diff, and deal-in diff."""
    diff = cand['scores'] - base['scores']
    n = int(diff.size)
    if n == 0:
        return {
            'n_pairs': 0,
            'score_diff': 0.0,
            'ci95': 0.0,
            'cand_score': 0.0,
            'base_score': 0.0,
            'win_diff': 0.0,
            'cand_win': 0.0,
            'base_win': 0.0,
            'dealin_diff': 0.0,
        }
    mean_d = float(diff.mean())
    se_d = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    ci95 = 1.96 * se_d
    return {
        'n_pairs': n,
        'score_diff': mean_d,
        'ci95': ci95,
        'cand_score': float(cand['scores'].mean()),
        'base_score': float(base['scores'].mean()),
        'win_diff': float((cand['wins'] - base['wins']).mean()),
        'cand_win': float(cand['wins'].mean()),
        'base_win': float(base['wins'].mean()),
        'dealin_diff': float((cand['dealins'] - base['dealins']).mean()),
    }


# ---------------------------------------------------------------------------
# Joint 4-Head MPS GPU PPO + KL Anchor + God-View Aux Update
# ---------------------------------------------------------------------------


class _CyclicIndexSampler:
    def __init__(self, n: int, rng: np.random.Generator) -> None:
        self.n = int(n)
        self.rng = rng
        self._order = rng.permutation(self.n) if self.n > 0 else np.empty((0,), dtype=np.int64)
        self._pos = 0

    def next_batch(self, batch_size: int) -> np.ndarray:
        if self.n == 0:
            return np.empty((0,), dtype=np.int64)
        bs = min(int(batch_size), self.n)
        if self._pos + bs <= self.n:
            out = self._order[self._pos:self._pos + bs]
            self._pos += bs
            if self._pos >= self.n:
                self._order = self.rng.permutation(self.n)
                self._pos = 0
            return out
        first = self._order[self._pos:]
        rem = bs - first.shape[0]
        self._order = self.rng.permutation(self.n)
        second = self._order[:rem]
        self._pos = rem
        return np.concatenate([first, second], axis=0)


def _clone_model_frozen(model: SuitIsolatedFullActionNet, device: str) -> SuitIsolatedFullActionNet:
    """MPS-safe frozen parameter clone (avoids deepcopy storage quirks on Metal)."""
    cloned = SuitIsolatedFullActionNet(**model.config).to(device)
    cloned.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()})
    cloned.eval()
    for p in cloned.parameters():
        p.requires_grad_(False)
    return cloned


def _select_resp_logits(out_dict: Dict[str, Any], r_kind: Any) -> Any:
    """Gather the active 2-way response logits (`peng`/`dmk`/`tenpai`) per row -> `[B, 2]`."""
    stacked = torch.stack(
        [out_dict['peng_logits'], out_dict['dmk_logits'], out_dict['tenpai_logits']],
        dim=1,
    )  # [B, 3, 2]
    idx = r_kind.long().view(-1, 1, 1).expand(-1, 1, 2)
    return torch.gather(stacked, 1, idx).squeeze(1)


def _compute_masked_kl_and_entropy(
    logits_cur: Any,
    logits_ref: Any,
    legal_bool: Any,
) -> Tuple[Any, Any, Any]:
    """Return `(log_probs_cur, kl_mean, entropy_mean)` strictly over legal actions."""
    masked_cur = logits_cur.masked_fill(~legal_bool, -1e9)
    log_probs_cur = F.log_softmax(masked_cur, dim=-1)
    probs_cur = log_probs_cur.exp()

    zeros = torch.zeros_like(probs_cur)
    ent_per = -(torch.where(legal_bool, probs_cur * log_probs_cur, zeros)).sum(dim=-1)

    masked_ref = logits_ref.masked_fill(~legal_bool, -1e9)
    log_probs_ref = F.log_softmax(masked_ref, dim=-1)
    kl_per = torch.where(
        legal_bool,
        probs_cur * (log_probs_cur - log_probs_ref),
        zeros,
    ).sum(dim=-1)

    return log_probs_cur, kl_per.mean(), ent_per.mean()


def _compute_god_aux_losses(
    out: Dict[str, Any],
    disc_legal_bool: Any,
    a_ron: Any,
    a_waits: Any,
    a_dmk: Any,
    r_fut: Any,
    has_locked: Any,
    *,
    ron_locked_weight: float = 4.0,
    waits_pos_weight: float = 10.0,
    dmk_pos_weight: float = 15.0,
) -> Tuple[Any, Any, Any, Any]:
    """Compute the 4 God-view auxiliary retention losses on `self_turn`."""
    ron_bce = F.binary_cross_entropy_with_logits(
        out['aux_ron_logits'], a_ron.float(), reduction='none'
    )
    row_w = torch.where(has_locked > 0, float(ron_locked_weight), 1.0)
    ron_w = disc_legal_bool.float() * row_w.unsqueeze(1)
    l_ron = (ron_bce * ron_w).sum() / ron_w.sum().clamp_min(1.0)

    pw_waits = out['aux_opp_waits_logits'].new_tensor(float(waits_pos_weight))
    l_waits = F.binary_cross_entropy_with_logits(
        out['aux_opp_waits_logits'], a_waits.float(), pos_weight=pw_waits
    )

    pw_dmk = out['aux_dmk_logits'].new_tensor(float(dmk_pos_weight))
    l_dmk = F.binary_cross_entropy_with_logits(
        out['aux_dmk_logits'], a_dmk.float(), pos_weight=pw_dmk
    )

    l_val = F.smooth_l1_loss(out['aux_value'], r_fut.float(), beta=2.0)
    return l_ron, l_waits, l_dmk, l_val


def full_action_ppo_update_step(
    model: SuitIsolatedFullActionNet,
    model_ref: SuitIsolatedFullActionNet,
    optimizer: Any,
    batch: Dict[str, Any],
    *,
    ppo_epochs: int = 3,
    batch_size: int = 256,
    resp_batch_size: int = 128,
    clip_eps: float = 0.15,
    kl_coef: float = 0.12,
    ent_coef: float = 0.004,
    resp_ppo_weight: float = 1.0,
    resp_kl_weight: float = 1.0,
    resp_ent_weight: float = 0.5,
    w_ron: float = 0.25,
    w_waits: float = 0.10,
    w_dmk: float = 0.10,
    w_val: float = 0.30,
    w_val_r: float = 0.15,
    grad_clip: float = 1.0,
    suit_aug: bool = True,
    device: str = 'mps',
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, float]:
    """Run `ppo_epochs` of Joint 4-Head PPO + KL Anchor + 6x Suit Aug + God-View Aux on `device`."""
    _require_torch()
    st = batch['self_turn']
    resp = batch['responses']
    n_st = int(st['action'].shape[0])
    n_r = int(resp['action'].shape[0])

    if n_st == 0:
        return {
            'n_st_steps': 0,
            'n_resp_steps': n_r,
            'active_frac': 0.0,
            'loss': 0.0,
            'l_ppo': 0.0,
            'l_ppo_st': 0.0,
            'l_ppo_resp': 0.0,
            'kl_to_ref': 0.0,
            'kl_st': 0.0,
            'kl_resp': 0.0,
            'kl_peng': 0.0,
            'kl_dmk': 0.0,
            'kl_tenpai': 0.0,
            'ppo_peng': 0.0,
            'ppo_dmk': 0.0,
            'ppo_tenpai': 0.0,
            'entropy': 0.0,
            'ent_st': 0.0,
            'ent_resp': 0.0,
            'l_ron': 0.0,
            'l_waits': 0.0,
            'l_dmk': 0.0,
            'l_val': 0.0,
            'clip_frac_st': 0.0,
            'clip_frac_resp': 0.0,
        }

    if rng is None:
        rng = np.random.default_rng(0)

    # Jointly standardize variance-reduced advantage across all active 4-head decisions:
    # adv_raw(t) = 0.65 * (score_A - score_B) + 0.35 * (R_fut(t) - v_pred(t))
    st_adv_raw = 0.65 * st['delta_s'].astype(np.float32) + 0.35 * (
        st['r_fut'].astype(np.float32) - st['v_pred'].astype(np.float32)
    )
    st_w_np = st['ppo_weight'].astype(np.float32)

    if n_r > 0:
        r_adv_raw = 0.65 * resp['delta_s'].astype(np.float32) + 0.35 * (
            resp['r_fut'].astype(np.float32) - resp['v_pred'].astype(np.float32)
        )
        r_w_np = resp['ppo_weight'].astype(np.float32)
        all_adv = np.concatenate([st_adv_raw, r_adv_raw], axis=0)
        all_w = np.concatenate([st_w_np, r_w_np], axis=0)
    else:
        r_adv_raw = np.zeros((0,), dtype=np.float32)
        r_w_np = np.zeros((0,), dtype=np.float32)
        all_adv = st_adv_raw
        all_w = st_w_np

    active_all = all_w > 0.0
    active_frac = float(active_all.mean()) if active_all.size > 0 else 0.0
    if bool(active_all.any()):
        a_mean = float(all_adv[active_all].mean())
        a_std = float(all_adv[active_all].std())
        st_adv_norm = np.clip((st_adv_raw - a_mean) / (a_std + 1e-8), -3.0, 3.0).astype(np.float32)
        r_adv_norm = (
            np.clip((r_adv_raw - a_mean) / (a_std + 1e-8), -3.0, 3.0).astype(np.float32)
            if n_r > 0
            else np.zeros((0,), dtype=np.float32)
        )
    else:
        st_adv_norm = np.zeros_like(st_adv_raw, dtype=np.float32)
        r_adv_norm = np.zeros_like(r_adv_raw, dtype=np.float32)

    # Frozen pre-update snapshot for exact PPO ratio (especially under 6x suit aug!)
    model_old = _clone_model_frozen(model, device=device)

    # Keep dropout disabled during PPO (`model.eval()` with autograd enabled) so
    # importance ratio == 1.0 at step 0 and KL == 0.0 when theta == theta_ref!
    model_ref.eval()
    model.eval()

    zero_t = torch.zeros((), dtype=torch.float32, device=device)
    acc = {
        'loss': zero_t.clone(),
        'l_ppo': zero_t.clone(),
        'l_ppo_st': zero_t.clone(),
        'l_ppo_resp': zero_t.clone(),
        'kl_to_ref': zero_t.clone(),
        'kl_st': zero_t.clone(),
        'kl_resp': zero_t.clone(),
        'entropy': zero_t.clone(),
        'ent_st': zero_t.clone(),
        'ent_resp': zero_t.clone(),
        'l_ron': zero_t.clone(),
        'l_waits': zero_t.clone(),
        'l_dmk': zero_t.clone(),
        'l_val': zero_t.clone(),
        'clip_st_num': zero_t.clone(),
        'clip_st_den': zero_t.clone(),
        'clip_r_num': zero_t.clone(),
        'clip_r_den': zero_t.clone(),
        # Per-response-head diagnostics (peng, daiminkan, tenpai)
        'kl_peng_sum': zero_t.clone(),
        'kl_peng_n': zero_t.clone(),
        'kl_dmk_sum': zero_t.clone(),
        'kl_dmk_n': zero_t.clone(),
        'kl_tp_sum': zero_t.clone(),
        'kl_tp_n': zero_t.clone(),
        'ppo_peng_num': zero_t.clone(),
        'ppo_peng_den': zero_t.clone(),
        'ppo_dmk_num': zero_t.clone(),
        'ppo_dmk_den': zero_t.clone(),
        'ppo_tp_num': zero_t.clone(),
        'ppo_tp_den': zero_t.clone(),
    }

    resp_sampler = _CyclicIndexSampler(n_r, rng)
    n_seen = 0

    for _ep in range(ppo_epochs):
        order = rng.permutation(n_st)
        for start in range(0, n_st, batch_size):
            b_idx = order[start:start + batch_size]
            bsz = int(b_idx.shape[0])

            # ---- Stream 1: self_turn (102-way masked PPO + KL + 4 God-view Aux) ----
            st_planes = torch.as_tensor(st['tile_planes'][b_idx], dtype=torch.float32, device=device)
            st_glob = torch.as_tensor(st['glob_vec'][b_idx], dtype=torch.float32, device=device)
            st_legal = torch.as_tensor(st['legal_mask_102'][b_idx], dtype=torch.uint8, device=device)
            st_act = torch.as_tensor(st['action'][b_idx], dtype=torch.long, device=device)
            st_adv = torch.as_tensor(st_adv_norm[b_idx], dtype=torch.float32, device=device)
            st_pw = torch.as_tensor(st_w_np[b_idx], dtype=torch.float32, device=device)
            st_rfut = torch.as_tensor(st['r_fut'][b_idx], dtype=torch.float32, device=device)
            st_ron = torch.as_tensor(st['aux_ron'][b_idx], dtype=torch.uint8, device=device)
            st_waits = torch.as_tensor(st['aux_opp_waits'][b_idx], dtype=torch.uint8, device=device)
            st_dmk = torch.as_tensor(st['aux_dmk'][b_idx], dtype=torch.uint8, device=device)
            st_hl = torch.as_tensor(st['has_locked'][b_idx], dtype=torch.uint8, device=device)

            if suit_aug:
                st_planes, st_legal, st_act, st_ron, st_waits, st_dmk = permute_full_action_batch(
                    st_planes,
                    legal_mask_102=st_legal,
                    action_102=st_act,
                    aux_ron=st_ron,
                    aux_opp_waits=st_waits,
                    aux_dmk=st_dmk,
                )

            legal_bool_st = st_legal > 0
            with torch.no_grad():
                out_ref_st = model_ref(st_planes, st_glob)
                out_old_st = model_old(st_planes, st_glob)
                old_masked_st = out_old_st['self_action_logits'].masked_fill(~legal_bool_st, -1e9)
                old_logp_st = F.log_softmax(old_masked_st, dim=-1).gather(
                    1, st_act.unsqueeze(1)
                ).squeeze(1)

            out_st = model(st_planes, st_glob)
            logp_cur_st, kl_st, ent_st = _compute_masked_kl_and_entropy(
                out_st['self_action_logits'], out_ref_st['self_action_logits'], legal_bool_st
            )
            new_logp_st = logp_cur_st.gather(1, st_act.unsqueeze(1)).squeeze(1)
            ratio_st = torch.exp((new_logp_st - old_logp_st).clamp(-10.0, 10.0))
            surr1_st = ratio_st * st_adv
            surr2_st = torch.clamp(ratio_st, 1.0 - clip_eps, 1.0 + clip_eps) * st_adv
            ppo_per_st = -torch.minimum(surr1_st, surr2_st)
            st_w_sum = st_pw.sum()
            l_ppo_st = (ppo_per_st * st_pw).sum() / st_w_sum.clamp_min(1e-6)

            l_ron, l_waits, l_dmk, l_val = _compute_god_aux_losses(
                out_st,
                legal_bool_st[:, :34],
                st_ron,
                st_waits,
                st_dmk,
                st_rfut,
                st_hl,
            )

            # ---- Stream 2: responses (peng / daiminkan / tenpai 2-way PPO + KL + Value) ----
            if n_r > 0 and resp_batch_size > 0:
                r_idx = resp_sampler.next_batch(resp_batch_size)
                r_planes = torch.as_tensor(resp['tile_planes'][r_idx], dtype=torch.float32, device=device)
                r_glob = torch.as_tensor(resp['glob_vec'][r_idx], dtype=torch.float32, device=device)
                r_kind = torch.as_tensor(resp['resp_kind'][r_idx], dtype=torch.uint8, device=device)
                r_act = torch.as_tensor(resp['action'][r_idx], dtype=torch.long, device=device)
                r_adv = torch.as_tensor(r_adv_norm[r_idx], dtype=torch.float32, device=device)
                r_pw = torch.as_tensor(r_w_np[r_idx], dtype=torch.float32, device=device)
                r_rfut = torch.as_tensor(resp['r_fut'][r_idx], dtype=torch.float32, device=device)

                if suit_aug:
                    r_planes, _, _, _, _, _ = permute_full_action_batch(
                        r_planes, legal_mask_102=None, action_102=None
                    )

                with torch.no_grad():
                    out_ref_r = model_ref(r_planes, r_glob)
                    out_old_r = model_old(r_planes, r_glob)
                    logits_ref_r = _select_resp_logits(out_ref_r, r_kind)
                    logits_old_r = _select_resp_logits(out_old_r, r_kind)
                    logp_ref_r = F.log_softmax(logits_ref_r, dim=-1)
                    old_logp_r = F.log_softmax(logits_old_r, dim=-1).gather(
                        1, r_act.unsqueeze(1)
                    ).squeeze(1)

                out_r = model(r_planes, r_glob)
                logits_cur_r = _select_resp_logits(out_r, r_kind)
                logp_cur_r = F.log_softmax(logits_cur_r, dim=-1)
                probs_cur_r = logp_cur_r.exp()

                kl_per_r = (probs_cur_r * (logp_cur_r - logp_ref_r)).sum(dim=-1)
                ent_per_r = -(probs_cur_r * logp_cur_r).sum(dim=-1)
                kl_r = kl_per_r.mean()
                ent_r = ent_per_r.mean()

                new_logp_r = logp_cur_r.gather(1, r_act.unsqueeze(1)).squeeze(1)
                ratio_r = torch.exp((new_logp_r - old_logp_r).clamp(-10.0, 10.0))
                surr1_r = ratio_r * r_adv
                surr2_r = torch.clamp(ratio_r, 1.0 - clip_eps, 1.0 + clip_eps) * r_adv
                ppo_per_r = -torch.minimum(surr1_r, surr2_r)
                r_w_sum = r_pw.sum()
                l_ppo_r = (ppo_per_r * r_pw).sum() / r_w_sum.clamp_min(1e-6)
                l_val_r = F.smooth_l1_loss(out_r['aux_value'], r_rfut, beta=2.0)

                # Per-head response metrics (detached, zero sync)
                with torch.no_grad():
                    m_peng = (r_kind == RESP_KIND_PENG).float()
                    m_dmk = (r_kind == RESP_KIND_DAIMINKAN).float()
                    m_tp = (r_kind == RESP_KIND_TENPAI).float()
                    acc['kl_peng_sum'] += (kl_per_r * m_peng).sum()
                    acc['kl_peng_n'] += m_peng.sum()
                    acc['kl_dmk_sum'] += (kl_per_r * m_dmk).sum()
                    acc['kl_dmk_n'] += m_dmk.sum()
                    acc['kl_tp_sum'] += (kl_per_r * m_tp).sum()
                    acc['kl_tp_n'] += m_tp.sum()
                    acc['ppo_peng_num'] += (ppo_per_r * r_pw * m_peng).sum()
                    acc['ppo_peng_den'] += (r_pw * m_peng).sum()
                    acc['ppo_dmk_num'] += (ppo_per_r * r_pw * m_dmk).sum()
                    acc['ppo_dmk_den'] += (r_pw * m_dmk).sum()
                    acc['ppo_tp_num'] += (ppo_per_r * r_pw * m_tp).sum()
                    acc['ppo_tp_den'] += (r_pw * m_tp).sum()
                    clipped_r = ((ratio_r - 1.0).abs() > clip_eps).float()
                    acc['clip_r_num'] += (clipped_r * r_pw).sum()
                    acc['clip_r_den'] += r_w_sum
            else:
                l_ppo_r = zero_t
                kl_r = zero_t
                ent_r = zero_t
                l_val_r = zero_t

            l_ppo = l_ppo_st + resp_ppo_weight * l_ppo_r
            l_kl = kl_st + resp_kl_weight * kl_r
            l_ent = ent_st + resp_ent_weight * ent_r

            total_loss = (
                l_ppo
                + kl_coef * l_kl
                - ent_coef * l_ent
                + w_ron * l_ron
                + w_waits * l_waits
                + w_dmk * l_dmk
                + w_val * l_val
                + w_val_r * l_val_r
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            with torch.no_grad():
                clipped_st = ((ratio_st - 1.0).abs() > clip_eps).float()
                acc['clip_st_num'] += (clipped_st * st_pw).sum()
                acc['clip_st_den'] += st_w_sum

                acc['loss'] += total_loss.detach() * bsz
                acc['l_ppo'] += l_ppo.detach() * bsz
                acc['l_ppo_st'] += l_ppo_st.detach() * bsz
                acc['l_ppo_resp'] += l_ppo_r.detach() * bsz
                acc['kl_to_ref'] += l_kl.detach() * bsz
                acc['kl_st'] += kl_st.detach() * bsz
                acc['kl_resp'] += kl_r.detach() * bsz
                acc['entropy'] += l_ent.detach() * bsz
                acc['ent_st'] += ent_st.detach() * bsz
                acc['ent_resp'] += ent_r.detach() * bsz
                acc['l_ron'] += l_ron.detach() * bsz
                acc['l_waits'] += l_waits.detach() * bsz
                acc['l_dmk'] += l_dmk.detach() * bsz
                acc['l_val'] += l_val.detach() * bsz
            n_seen += bsz

    _sync_device(device)
    inv_n = 1.0 / max(1, n_seen)

    def _safe_div(num_k: str, den_k: str) -> float:
        den = float(acc[den_k].item())
        return float(acc[num_k].item()) / den if den > 1e-6 else 0.0

    res = {
        'n_st_steps': n_st,
        'n_resp_steps': n_r,
        'active_frac': active_frac,
        'loss': float(acc['loss'].item()) * inv_n,
        'l_ppo': float(acc['l_ppo'].item()) * inv_n,
        'l_ppo_st': float(acc['l_ppo_st'].item()) * inv_n,
        'l_ppo_resp': float(acc['l_ppo_resp'].item()) * inv_n,
        'kl_to_ref': float(acc['kl_to_ref'].item()) * inv_n,
        'kl_st': float(acc['kl_st'].item()) * inv_n,
        'kl_resp': float(acc['kl_resp'].item()) * inv_n,
        'kl_peng': _safe_div('kl_peng_sum', 'kl_peng_n'),
        'kl_dmk': _safe_div('kl_dmk_sum', 'kl_dmk_n'),
        'kl_tenpai': _safe_div('kl_tp_sum', 'kl_tp_n'),
        'ppo_peng': _safe_div('ppo_peng_num', 'ppo_peng_den'),
        'ppo_dmk': _safe_div('ppo_dmk_num', 'ppo_dmk_den'),
        'ppo_tenpai': _safe_div('ppo_tp_num', 'ppo_tp_den'),
        'entropy': float(acc['entropy'].item()) * inv_n,
        'ent_st': float(acc['ent_st'].item()) * inv_n,
        'ent_resp': float(acc['ent_resp'].item()) * inv_n,
        'l_ron': float(acc['l_ron'].item()) * inv_n,
        'l_waits': float(acc['l_waits'].item()) * inv_n,
        'l_dmk': float(acc['l_dmk'].item()) * inv_n,
        'l_val': float(acc['l_val'].item()) * inv_n,
        'clip_frac_st': _safe_div('clip_st_num', 'clip_st_den'),
        'clip_frac_resp': _safe_div('clip_r_num', 'clip_r_den'),
    }

    for k, v in res.items():
        if isinstance(v, float) and not math.isfinite(v):
            raise FloatingPointError(f'Non-finite PPO metric detected: {k}={v}')
    return res


# ---------------------------------------------------------------------------
# Main RL Loop
# ---------------------------------------------------------------------------


def _param_l2_distance(model_a: Any, model_b: Any) -> float:
    sq = 0.0
    with torch.no_grad():
        for pa, pb in zip(model_a.parameters(), model_b.parameters()):
            d = pa.detach() - pb.detach()
            sq += float(torch.sum(d * d).item())
    return math.sqrt(sq)


def _fmt_diff(mean: float, ci95: float) -> str:
    return f'{mean:+.3f}±{ci95:.3f}'


def run_full_action_rl(args: argparse.Namespace) -> Dict[str, Any]:
    _require_torch()

    train_device = resolve_device(args.device)
    if train_device == 'cpu' and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    init_ckpt = os.path.abspath(args.init_ckpt)
    out_ckpt = os.path.abspath(args.out_ckpt)
    last_ckpt = (
        os.path.abspath(args.last_ckpt)
        if args.last_ckpt
        else os.path.join(os.path.dirname(out_ckpt), 'fa_rl_last.pt')
    )
    metrics_path = os.path.splitext(out_ckpt)[0] + '_metrics.json'

    if not os.path.isfile(init_ckpt):
        raise FileNotFoundError(f'Initial checkpoint not found: {init_ckpt}')

    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    os.makedirs(os.path.dirname(last_ckpt), exist_ok=True)

    model, init_meta = load_full_action_checkpoint(init_ckpt, device=train_device)
    model_ref, _ = load_full_action_checkpoint(init_ckpt, device=train_device)
    model_ref.eval()
    for p in model_ref.parameters():
        p.requires_grad_(False)

    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    t_global = time.time()
    time_budget_s = float(args.time_budget_min) * 60.0 if args.time_budget_min > 0.0 else 0.0

    print(
        f'[FullAction-RL] train_device={train_device} | workers={args.workers} (cpu, 1T/worker) | '
        f'params={n_params:,}\n'
        f'                init={init_ckpt}\n'
        f'                iters={args.iters} pairs/iter={args.pairs_per_iter} pair_base={args.pair_baseline} '
        f'temp={args.temp} resp_temp={args.resp_temp} lr={args.lr} kl={args.kl_coef} '
        f'clip={args.clip_eps} ent={args.ent_coef} eval_seeds={args.eval_seeds} '
        f'eval_beta={args.eval_aux_guard_beta} budget={args.time_budget_min:.1f}m',
        flush=True,
    )

    # Pre-compute cached held-out baseline tables ONCE (100% deterministic on CPU workers)
    t_eval0 = time.time()
    eval_init_tbl = run_heldout_eval_table(
        cand_kind='full_action',
        ckpt_path=init_ckpt,
        eval_seeds=args.eval_seeds,
        seed_start=args.eval_seed_start,
        aux_guard_beta=args.eval_aux_guard_beta,
        n_workers=args.workers,
    )
    eval_v2dp_tbl = run_heldout_eval_table(
        cand_kind='v2dp',
        ckpt_path=None,
        eval_seeds=args.eval_seeds,
        seed_start=args.eval_seed_start,
        aux_guard_beta=0.0,
        n_workers=args.workers,
    )
    init_vs_v2dp = summarize_paired_eval(eval_init_tbl, eval_v2dp_tbl)
    dt_base_eval = time.time() - t_eval0
    print(
        f'[Eval Baseline Cache] {args.eval_seeds} seeds ({args.eval_seeds * 4} pairs) in {dt_base_eval:.1f}s | '
        f'pi_init(beta={args.eval_aux_guard_beta:.1f}) vs V2ScoreDP: '
        f'{_fmt_diff(init_vs_v2dp["score_diff"], init_vs_v2dp["ci95"])} '
        f'(win {init_vs_v2dp["cand_win"]:.1%} vs {init_vs_v2dp["base_win"]:.1%})',
        flush=True,
    )

    best_eval_vs_init = -float('inf')
    best_iter = -1
    history: List[Dict[str, Any]] = []
    iter_durations: List[float] = []

    with tempfile.TemporaryDirectory(prefix='fa_rl_') as tmp_dir:
        cur_snap = os.path.join(tmp_dir, 'iter_000.pt')
        save_full_action_checkpoint(cur_snap, model, meta={'iter': 0})
        prev_snap = init_ckpt

        for it in range(1, args.iters + 1):
            # Budget guard before launching a new iteration (after >= 1 iter has run)
            if time_budget_s > 0.0 and iter_durations:
                elapsed_now = time.time() - t_global
                avg_it = float(np.mean(iter_durations))
                if elapsed_now + 0.85 * avg_it > time_budget_s:
                    print(
                        f'[FullAction-RL] Time budget guard ({elapsed_now:.1f}s + ~{avg_it:.1f}s > '
                        f'{time_budget_s:.1f}s); stopping cleanly before iter {it}.',
                        flush=True,
                    )
                    break

            t_iter = time.time()
            iter_seed_start = args.train_seed_start + (it - 1) * args.pairs_per_iter

            # ---- 1. Parallel CPU Rollout Collection (All 4 Heads + Oracle Aux) ----
            t_roll0 = time.time()
            batch = collect_fa_dup_ppo_batch(
                n_pairs=args.pairs_per_iter,
                seed_start=iter_seed_start,
                iter_idx=it,
                cur_ckpt=cur_snap,
                prev_ckpt=prev_snap,
                ref_ckpt=init_ckpt,
                pair_baseline=args.pair_baseline,
                self_temp=args.temp,
                resp_temp=args.resp_temp,
                opp_aux_guard_beta=args.opp_aux_guard_beta,
                n_workers=args.workers,
            )
            dt_roll = time.time() - t_roll0

            pds = batch['pair_delta_scores']
            train_delta_s = float(pds.mean()) if pds.size else 0.0
            r_kinds = batch['responses']['resp_kind']
            rollout_info = {
                'n_pairs': int(pds.size),
                'n_st_steps': int(batch['self_turn']['action'].shape[0]),
                'n_resp_steps': int(r_kinds.shape[0]),
                'n_peng': int(np.sum(r_kinds == RESP_KIND_PENG)),
                'n_dmk': int(np.sum(r_kinds == RESP_KIND_DAIMINKAN)),
                'n_tenpai': int(np.sum(r_kinds == RESP_KIND_TENPAI)),
                'n_self_gang_opps': int(np.sum(batch['self_turn']['has_self_gang'] > 0)),
                'n_identical': int(batch['n_identical_pairs']),
                'n_diverged': int(batch['n_diverged_pairs']),
                'mean_score_a': float(batch['pair_scores_a'].mean()) if pds.size else 0.0,
                'mean_score_b': float(batch['pair_scores_b'].mean()) if pds.size else 0.0,
            }

            # ---- 2. Joint 4-Head PPO + KL + Aux Update on `train_device` (`mps`) ----
            t_upd0 = time.time()
            upd = full_action_ppo_update_step(
                model,
                model_ref,
                optimizer,
                batch,
                ppo_epochs=args.ppo_epochs,
                batch_size=args.batch_size,
                resp_batch_size=args.resp_batch_size,
                clip_eps=args.clip_eps,
                kl_coef=args.kl_coef,
                ent_coef=args.ent_coef,
                resp_ppo_weight=args.resp_ppo_weight,
                resp_kl_weight=args.resp_kl_weight,
                resp_ent_weight=args.resp_ent_weight,
                w_ron=args.w_ron,
                w_waits=args.w_waits,
                w_dmk=args.w_dmk,
                w_val=args.w_val,
                w_val_r=args.w_val_r,
                grad_clip=args.grad_clip,
                suit_aug=(not args.no_suit_aug),
                device=train_device,
                rng=rng,
            )
            dt_upd = time.time() - t_upd0
            param_delta = _param_l2_distance(model, model_ref)

            # Save CPU-safe snapshot for eval gate & next iter self-play
            prev_snap = cur_snap
            cur_snap = os.path.join(tmp_dir, f'iter_{it:03d}.pt')
            save_full_action_checkpoint(cur_snap, model, meta={'iter': it})

            # ---- 3. Cached Held-Out Duplicate Eval Gate (CPU workers, beta=2.0) ----
            t_ev0 = time.time()
            eval_cur_tbl = run_heldout_eval_table(
                cand_kind='full_action',
                ckpt_path=cur_snap,
                eval_seeds=args.eval_seeds,
                seed_start=args.eval_seed_start,
                aux_guard_beta=args.eval_aux_guard_beta,
                n_workers=args.workers,
            )
            vs_init = summarize_paired_eval(eval_cur_tbl, eval_init_tbl)
            vs_v2dp = summarize_paired_eval(eval_cur_tbl, eval_v2dp_tbl)
            dt_ev = time.time() - t_ev0
            dt_iter = time.time() - t_iter
            iter_durations.append(dt_iter)

            ckpt_meta = {
                'stage': 'rl_dup_ppo',
                'iter': it,
                'train_device': train_device,
                'init_ckpt': init_ckpt,
                'pair_baseline': args.pair_baseline,
                'kl_coef': args.kl_coef,
                'temp': args.temp,
                'resp_temp': args.resp_temp,
                'eval_aux_guard_beta': args.eval_aux_guard_beta,
                'param_l2_from_init': param_delta,
                'train_delta_S': train_delta_s,
                'update': upd,
                'rollout': rollout_info,
                'eval_vs_init': vs_init,
                'eval_vs_v2dp': vs_v2dp,
            }
            save_full_action_checkpoint(last_ckpt, model, meta=ckpt_meta)

            is_best = vs_init['score_diff'] > best_eval_vs_init
            if is_best:
                best_eval_vs_init = float(vs_init['score_diff'])
                best_iter = it
                save_full_action_checkpoint(out_ckpt, model, meta=ckpt_meta)

            rec = {
                'iter': it,
                'train_delta_S': train_delta_s,
                'kl_to_ref': upd['kl_to_ref'],
                'entropy': upd['entropy'],
                'eval_vs_init': vs_init,
                'eval_vs_v2dp': vs_v2dp,
                'update': upd,
                'rollout': rollout_info,
                'param_l2_from_init': param_delta,
                'dt_roll_s': dt_roll,
                'dt_upd_s': dt_upd,
                'dt_eval_s': dt_ev,
                'elapsed_s': dt_iter,
                'total_elapsed_s': time.time() - t_global,
                'is_best': is_best,
            }
            history.append(rec)

            star = ' *BEST*' if is_best else ''
            print(
                f'Iter {it:02d}/{args.iters:02d} ({dt_iter:5.1f}s: roll={dt_roll:.1f}s upd={dt_upd:.1f}s ev={dt_ev:.1f}s) | '
                f'st={rollout_info["n_st_steps"]:4d} r={rollout_info["n_resp_steps"]:4d}'
                f'(p={rollout_info["n_peng"]}/d={rollout_info["n_dmk"]}/t={rollout_info["n_tenpai"]}) '
                f'div={rollout_info["n_diverged"]}/{rollout_info["n_pairs"]} dS={train_delta_s:+.3f} | '
                f'ppo(st/r)={upd["l_ppo_st"]:+.4f}/{upd["l_ppo_resp"]:+.4f} '
                f'KL(st/p/d/t)={upd["kl_st"]:.4f}/{upd["kl_peng"]:.4f}/{upd["kl_dmk"]:.4f}/{upd["kl_tenpai"]:.4f} '
                f'H={upd["entropy"]:.3f} dW={param_delta:.4f} | '
                f'vs_init={_fmt_diff(vs_init["score_diff"], vs_init["ci95"])} '
                f'vs_v2dp={_fmt_diff(vs_v2dp["score_diff"], vs_v2dp["ci95"])}{star}',
                flush=True,
            )

            if time_budget_s > 0.0 and (time.time() - t_global) >= time_budget_s:
                print(
                    f'[FullAction-RL] Time budget reached ({time.time() - t_global:.1f}s >= '
                    f'{time_budget_s:.1f}s); stopping cleanly after iter {it}.',
                    flush=True,
                )
                break

    total_time = time.time() - t_global

    # Summary Table
    print('\n' + '=' * 102)
    print(
        f'{"iter":>4s} | {"dS_train":>9s} | {"KL_st":>7s} | {"KL_resp":>7s} | {"H_tot":>6s} | '
        f'{"dW_L2":>7s} | {"eval_vs_init":>15s} | {"eval_vs_v2dp":>15s} | {"iter_s":>7s}'
    )
    print('-' * 102)
    for r in history:
        vi = r['eval_vs_init']
        vd = r['eval_vs_v2dp']
        u = r['update']
        mark = '*' if r['is_best'] else ' '
        print(
            f'{r["iter"]:3d}{mark} | {r["train_delta_S"]:+9.4f} | {u["kl_st"]:7.4f} | '
            f'{u["kl_resp"]:7.4f} | {u["entropy"]:6.3f} | {r["param_l2_from_init"]:7.4f} | '
            f'{_fmt_diff(vi["score_diff"], vi["ci95"]):>15s} | '
            f'{_fmt_diff(vd["score_diff"], vd["ci95"]):>15s} | {r["elapsed_s"]:7.1f}'
        )
    print('=' * 102)
    print(
        f'[FullAction-RL Done] device={train_device} | best_iter={best_iter} '
        f'(vs_init={best_eval_vs_init:+.4f}) | total={total_time:.1f}s\n'
        f'                     best -> {out_ckpt}\n'
        f'                     last -> {last_ckpt}',
        flush=True,
    )

    summary = {
        'train_device': train_device,
        'init_ckpt': init_ckpt,
        'out_ckpt': out_ckpt,
        'last_ckpt': last_ckpt,
        'n_params': n_params,
        'init_meta': init_meta,
        'init_vs_v2dp': init_vs_v2dp,
        'best_iter': best_iter,
        'best_eval_vs_init': best_eval_vs_init,
        'total_time_s': total_time,
        'args': vars(args),
        'history': history,
    }
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(
            summary,
            f,
            indent=2,
            default=lambda x: None if isinstance(x, float) and not math.isfinite(x) else x,
        )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='MPS GPU-accelerated Full-Action Duplicate-Paired Self-Play PPO trainer.'
    )
    p.add_argument('--init-ckpt', type=str, default='output/ml_v2/models/full_action/fa_pretrain.pt')
    p.add_argument('--out-ckpt', type=str, default='output/ml_v2/models/full_action/fa_rl_best.pt')
    p.add_argument('--last-ckpt', type=str, default='',
                   help='Optional path for latest checkpoint (default: <out_dir>/fa_rl_last.pt).')
    p.add_argument('--iters', type=int, default=10)
    p.add_argument('--pairs-per-iter', type=int, default=320)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--pair-baseline', type=str, default='mixed', choices=['mixed', 'ref', 'v2dp'],
                   help='Paired Game B baseline: mixed (50% ref + 50% v2dp), ref, or v2dp.')
    p.add_argument('--temp', type=float, default=0.50, help='Exploration temperature for self_turn.')
    p.add_argument('--resp-temp', type=float, default=0.50,
                   help='Exploration temperature for peng/daiminkan/tenpai.')
    p.add_argument('--opp-aux-guard-beta', type=float, default=2.0,
                   help='Self-aux defense guard beta for self-play opponents in seats 1..3.')

    # PPO & Optimization
    p.add_argument('--ppo-epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--resp-batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1.0e-4)
    p.add_argument('--weight-decay', type=float, default=1.0e-4)
    p.add_argument('--clip-eps', type=float, default=0.15)
    p.add_argument('--kl-coef', type=float, default=0.12)
    p.add_argument('--ent-coef', type=float, default=0.004)
    p.add_argument('--resp-ppo-weight', type=float, default=1.0)
    p.add_argument('--resp-kl-weight', type=float, default=1.0)
    p.add_argument('--resp-ent-weight', type=float, default=0.5)
    p.add_argument('--w-ron', type=float, default=0.25)
    p.add_argument('--w-waits', type=float, default=0.10)
    p.add_argument('--w-dmk', type=float, default=0.10)
    p.add_argument('--w-val', type=float, default=0.30)
    p.add_argument('--w-val-r', type=float, default=0.15)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--no-suit-aug', action='store_true',
                   help='Disable 6x exact suit-permutation augmentation during PPO.')

    # Eval gate & budget
    p.add_argument('--eval-seeds', type=int, default=150)
    p.add_argument('--eval-seed-start', type=int, default=750000)
    p.add_argument('--eval-aux-guard-beta', type=float, default=2.0)
    p.add_argument('--train-seed-start', type=int, default=800000)
    p.add_argument('--time-budget-min', type=float, default=0.0,
                   help='Graceful wall-clock budget in minutes (0 = unlimited).')
    p.add_argument('--device', type=str, default='auto',
                   help="Gradient update device: 'auto' (mps -> cuda -> cpu), 'mps', 'cuda', or 'cpu'.")
    p.add_argument('--threads', type=int, default=6,
                   help='Main-process CPU thread count if train_device=cpu.')
    p.add_argument('--seed', type=int, default=42)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_full_action_rl(args)


if __name__ == '__main__':
    main()
