# -*- coding: utf-8 -*-
"""Direction C: Self-Play RL & Expert Iteration starting from Route 3 (`SuitIsolatedTileNet`).

Two clean, low-variance, CPU-friendly RL modes on `jinbei_v2`:

  1. `--mode dup_ppo` (Duplicate-Paired Self-Play PPO + KL Anchor + 6x Suit Aug + God-View Aux):
     - Eliminates dealing-luck variance by running paired games on the EXACT same
       `(seed, seat, opponents)`:
         * Game A (Explorer `pi_theta`): controlled temperature / close-top3 sampling
           against a diverse opponent league (50% self-play, 30% V2ScoreDP, 20% V2Greedy/Eval2PlusV2).
         * Game B (Paired Baseline `pi_ref` / `pi_prev` / `V2ScoreDP`): greedy reference.
     - Variance-reduced credit assignment:
         `R_fut(t) = score_A - sunk_gang_score_t`
         `adv_raw(t) = 0.65 * (score_A - score_B) + 0.35 * (R_fut(t) - v_pred(t))`
       with Divergence Masking / Weighting:
         * Identical zero-diff trajectories (`Delta_S == 0` and all actions matched) -> `0.0` PPO weight
         * Pre-divergence steps (`t < t_div`) -> `0.5x`, post-divergence (`t >= t_div`) -> `1.5x`
     - PPO clipped objective + KL-to-anchor penalty + Entropy bonus + 4 God-View Aux heads
       with exact 6x suit-permutation augmentation (`permute_e2e_batch`).
     - Built-in fast held-out Duplicate eval gate (`seeds 750000..750000+eval_seeds-1`, 4 seats)
       comparing `pi_theta` vs `pi_init` AND vs `V2ScoreDP` after every iteration.

  2. `--mode exiter` (AlphaZero-Style Search-Guided Expert Iteration):
     - Collects mixed-pool games using a stronger search teacher
       (`--teacher c_2ply | pimc | r1xgb | v2dp` or `module:ClassName`, lazily imported),
       recording observable E2E tensors, teacher actions (+ optional soft action dist / Q-margins),
       future returns, and exact God-view aux labels via `RuleHook(on_game_start=...)`.
     - Fine-tunes `SuitIsolatedTileNet` with 6x suit-permutation augmentation + KL-to-anchor
       regularization + God-view Aux retention, gated by the same held-out Duplicate eval.

Safe lazy PyTorch import: importing this module on runtimes without PyTorch will NOT crash.
Multiprocess workers always enforce `torch.set_num_threads(1)`; main process uses `--threads 6`
for gradient updates.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import importlib
import json
import math
import os
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure repo root is importable when invoked as a script
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import agent as base_agent
from algo.agents.fast_dp_agent import Eval2PlusMeldV2
from algo.agents.v2_rule_agent import V2FastGreedyAgent, V2ScoreDPAgent
from algo.eval import fast_core
from algo.ml.data_gen import _oracle_opp_waits_and_mults
from algo.ml.features import (
    E2E_GLOB_DIM,
    E2E_TILE_CHANNELS,
    V2ObservableTracker,
    extract_e2e_features,
)
from algo.ml.route3_models import (
    SuitIsolatedTileNet,
    count_parameters,
    load_e2e_checkpoint,
    save_e2e_checkpoint,
)
from algo.ml.train_route3 import _get_perm_tensors, permute_e2e_batch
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
_I2T = fast_core.IDX_TO_TILE


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            'PyTorch is required for algo.ml.rl_selfplay. '
            'Run with `/opt/homebrew/bin/python3.13` or install torch.'
        )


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


# Bounded worker-local model cache: (abs_path, mtime_ns, device) -> SuitIsolatedTileNet
_WORKER_MODEL_CACHE: Dict[Tuple[str, int, str], Any] = {}


def _load_worker_model(ckpt_path: str, device: str = 'cpu') -> SuitIsolatedTileNet:
    _require_torch()
    _set_worker_single_thread()
    abs_p = os.path.abspath(ckpt_path)
    try:
        mtime = os.stat(abs_p).st_mtime_ns
    except OSError:
        mtime = 0
    key = (abs_p, mtime, str(device))
    model = _WORKER_MODEL_CACHE.get(key)
    if model is None:
        if len(_WORKER_MODEL_CACHE) >= 6:
            _WORKER_MODEL_CACHE.clear()
        model, _meta = load_e2e_checkpoint(abs_p, device=device)
        model.eval()
        _WORKER_MODEL_CACHE[key] = model
    return model


# ---------------------------------------------------------------------------
# Oracle God-view aux label computation (STRICTLY label-only, zero leakage)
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
# Agents for Rollout, Paired Reference Tracing, and ExIt Teacher Recording
# ---------------------------------------------------------------------------


def _make_route3_agent_cls():
    """Import `V2Route3E2EAgent` lazily (requires torch)."""
    from algo.ml.route3_agent import V2Route3E2EAgent

    return V2Route3E2EAgent


class _RLExplorerE2EAgent:
    """Factory/builder helper returning an exploring Route 3 E2E agent that records RL trajectories.

    Implemented via dynamic subclassing of `V2Route3E2EAgent` so this module stays
    100% importable even on Python runtimes without PyTorch.
    """

    _CLS_CACHE: Optional[type] = None

    @classmethod
    def create(
        cls,
        *,
        name: str,
        model: Any,
        rng: np.random.Generator,
        temp: float = 0.55,
        eps_explore: float = 0.0,
        close_logit_gap: float = 2.0,
        resp_mode: str = 'v2dp_resp',
        aux_guard_beta: float = 0.0,
        device: str = 'cpu',
    ) -> Any:
        _require_torch()
        if cls._CLS_CACHE is None:
            V2Route3E2EAgent = _make_route3_agent_cls()

            class _ExplorerImpl(V2Route3E2EAgent):
                def __init__(
                    self,
                    name: str,
                    model: Any,
                    rng: np.random.Generator,
                    temp: float,
                    eps_explore: float,
                    close_logit_gap: float,
                    resp_mode: str,
                    aux_guard_beta: float,
                    device: str,
                ) -> None:
                    super().__init__(
                        name=name,
                        model=model,
                        aux_guard_beta=aux_guard_beta,
                        resp_mode=resp_mode,
                        device=device,
                        verbose=False,
                    )
                    self._rng = rng
                    self.temp = float(temp)
                    self.eps_explore = float(eps_explore)
                    self.close_logit_gap = float(close_logit_gap)

                    self._oracle_by_name: Dict[str, Any] = {}
                    self._p_ron = _build_oracle_v2_params(self.ruleset)

                    # Recorded non-locked discard trajectory
                    self.buf_planes: List[np.ndarray] = []
                    self.buf_glob: List[np.ndarray] = []
                    self.buf_legal: List[np.ndarray] = []
                    self.buf_action: List[int] = []
                    self.buf_old_logp: List[float] = []
                    self.buf_v_pred: List[float] = []
                    self.buf_sunk_gang: List[float] = []
                    self.buf_aux_ron: List[np.ndarray] = []
                    self.buf_aux_opp_waits: List[np.ndarray] = []
                    self.buf_aux_dmk: List[np.ndarray] = []
                    self.buf_has_locked: List[int] = []
                    self.action_trace: List[Tuple[int, int]] = []

                def on_rules(self, ruleset) -> None:
                    super().on_rules(ruleset)
                    self._p_ron = _build_oracle_v2_params(self.ruleset)

                def attach_oracle(self, agents_list: Sequence[Any]) -> None:
                    self._oracle_by_name = {a.name: a for a in agents_list}
                    # Public seating order only; tracker never touches oracle hands
                    self.tracker.set_players_order([a.name for a in agents_list])

                def next(self) -> int:
                    assert len(self.cur) >= 1
                    self.tracker.sync_own_state(self.cur, self.melds)

                    own_hand_c34 = self.tracker.own_hand_c34(self.cur)
                    own_melds_c34 = self.tracker.own_melds_c34(self.melds)
                    legal_mask = np.array([1 if c > 0 else 0 for c in own_hand_c34], dtype=np.uint8)
                    planes, glob_vec = extract_e2e_features(
                        self.tracker, own_hand_c34, own_melds_c34, legal_mask
                    )

                    with torch.inference_mode():
                        t_planes = torch.from_numpy(planes).unsqueeze(0).to(self.device)
                        t_glob = torch.from_numpy(glob_vec).unsqueeze(0).to(self.device)
                        out = self.model(t_planes, t_glob)

                    v_pred = float(out['aux_value'][0].item())
                    self._last_v14 = v_pred

                    policy_logits = out['policy_logits'][0]
                    legal_bool = torch.from_numpy(legal_mask > 0).to(policy_logits.device)
                    masked_logits = policy_logits.masked_fill(~legal_bool, -1e9)
                    log_probs_base = F.log_softmax(masked_logits, dim=-1)

                    legal_idxs = np.flatnonzero(legal_mask)
                    chosen_idx = self._select_action(masked_logits, legal_bool, legal_idxs)
                    old_logp = float(log_probs_base[chosen_idx].item())

                    sunk_gang = float(self.tracker.own_gang_score)
                    if self._oracle_by_name:
                        aux_ron, aux_waits, aux_dmk, has_locked = _compute_oracle_aux_labels(
                            self.tracker, self._oracle_by_name, self._p_ron
                        )
                    else:
                        aux_ron = np.zeros((34,), dtype=np.uint8)
                        aux_waits = np.zeros((3, 34), dtype=np.uint8)
                        aux_dmk = np.zeros((34,), dtype=np.uint8)
                        has_locked = 1 if self.tracker.locked_opps else 0

                    self.buf_planes.append(planes.astype(np.float16))
                    self.buf_glob.append(glob_vec.astype(np.float32))
                    self.buf_legal.append(legal_mask)
                    self.buf_action.append(int(chosen_idx))
                    self.buf_old_logp.append(old_logp)
                    self.buf_v_pred.append(v_pred)
                    self.buf_sunk_gang.append(sunk_gang)
                    self.buf_aux_ron.append(aux_ron)
                    self.buf_aux_opp_waits.append(aux_waits)
                    self.buf_aux_dmk.append(aux_dmk)
                    self.buf_has_locked.append(int(has_locked))
                    self.action_trace.append((int(self.tracker.turn_idx), int(chosen_idx)))

                    chosen_tile = _I2T[chosen_idx]
                    if chosen_tile not in self.cur:
                        chosen_tile = self.cur[0]

                    self.cur.remove(chosen_tile)
                    self.tracker.on_self_discard(chosen_tile, cur_after=self.cur)

                    if self._v2dp is not None:
                        self._v2dp._cached_next = None
                        self._v2dp.cur = list(self.cur) + [chosen_tile]
                        self._v2dp.melds = list(self.melds)
                        self._v2dp._record_self_discard(chosen_tile)

                    return chosen_tile

                def _select_action(
                    self,
                    masked_logits: Any,
                    legal_bool: Any,
                    legal_idxs: np.ndarray,
                ) -> int:
                    if legal_idxs.size == 1:
                        return int(legal_idxs[0])

                    logits_np = masked_logits.detach().cpu().numpy()

                    # Optional close-top-3 epsilon exploration
                    if self.eps_explore > 0.0 and float(self._rng.random()) < self.eps_explore:
                        k = min(3, int(legal_idxs.size))
                        leg_vals = logits_np[legal_idxs]
                        order = np.argsort(leg_vals)[::-1][:k]
                        best_v = float(leg_vals[order[0]])
                        cands = [
                            int(legal_idxs[j])
                            for j in order
                            if float(leg_vals[j]) >= best_v - self.close_logit_gap
                        ]
                        if len(cands) > 1:
                            return int(cands[int(self._rng.integers(0, len(cands)))])

                    # Controlled temperature sampling
                    if self.temp > 1e-6:
                        scaled = (logits_np[legal_idxs] / self.temp).astype(np.float64)
                        scaled -= np.max(scaled)
                        probs = np.exp(scaled)
                        p_sum = float(probs.sum())
                        if p_sum > 0.0 and math.isfinite(p_sum):
                            probs /= p_sum
                            choice = int(self._rng.choice(legal_idxs, p=probs))
                            return choice

                    return int(torch.argmax(masked_logits).item())

            cls._CLS_CACHE = _ExplorerImpl

        return cls._CLS_CACHE(
            name=name,
            model=model,
            rng=rng,
            temp=temp,
            eps_explore=eps_explore,
            close_logit_gap=close_logit_gap,
            resp_mode=resp_mode,
            aux_guard_beta=aux_guard_beta,
            device=device,
        )


class _ActionTraceWrapper(base_agent.Agent):
    """Transparent wrapper around ANY agent that records `(turn_idx, discard_tile_idx)`."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.name = inner.name
        self.verbose = getattr(inner, 'verbose', False)
        self.action_trace: List[Tuple[int, int]] = []
        self._step_counter: int = 0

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
        trk = getattr(self._inner, 'tracker', None)
        if trk is not None:
            trk.set_players_order(players_order)

    def on_rules(self, ruleset) -> None:
        if hasattr(self._inner, 'on_rules'):
            self._inner.on_rules(ruleset)

    def init_tiles(self, l) -> None:
        self._inner.init_tiles(l)
        self.action_trace = []
        self._step_counter = 0

    def add(self, t):
        return self._inner.add(t)

    def add_meld(self, mtype, tile_val):
        return self._inner.add_meld(mtype, tile_val)

    def handle_msg(self, msg):
        return self._inner.handle_msg(msg)

    def declare_tenpai(self, hand, context=None):
        return self._inner.declare_tenpai(hand, context=context)

    def choose_self_gang(self, candidates, context=None):
        return self._inner.choose_self_gang(candidates, context=context)

    def respond_gang(self, tile_val, context=None):
        return self._inner.respond_gang(tile_val, context=context)

    def respond_peng(self, tile_val, context=None):
        return self._inner.respond_peng(tile_val, context=context)

    def next(self):
        trk = getattr(self._inner, 'tracker', None)
        turn_i = int(trk.turn_idx) if trk is not None else self._step_counter
        self._step_counter += 1
        tile = self._inner.next()
        self.action_trace.append((turn_i, int(_T2I[tile])))
        return tile


class _ExItTeacherRecorderAgent(base_agent.Agent):
    """Wraps any search/rule teacher agent to collect Route 3 E2E + God-view Aux + optional Q labels."""

    def __init__(self, teacher: Any, ruleset: Optional[RuleSet] = None) -> None:
        self._teacher = teacher
        self.name = teacher.name
        self.verbose = getattr(teacher, 'verbose', False)
        self.ruleset = resolve_ruleset(ruleset if ruleset is not None else JINBEI_V2)
        self.tracker = V2ObservableTracker(self_name=self.name, ruleset=self.ruleset)
        self._oracle_by_name: Dict[str, Any] = {}
        self._p_ron = _build_oracle_v2_params(self.ruleset)

        self.buf_planes: List[np.ndarray] = []
        self.buf_glob: List[np.ndarray] = []
        self.buf_legal: List[np.ndarray] = []
        self.buf_action: List[int] = []
        self.buf_soft_probs: List[np.ndarray] = []
        self.buf_has_soft: List[int] = []
        self.buf_q_margin: List[float] = []
        self.buf_sunk_gang: List[float] = []
        self.buf_aux_ron: List[np.ndarray] = []
        self.buf_aux_opp_waits: List[np.ndarray] = []
        self.buf_aux_dmk: List[np.ndarray] = []
        self.buf_has_locked: List[int] = []

    @property
    def cur(self):
        return self._teacher.cur

    @cur.setter
    def cur(self, value):
        self._teacher.cur = value

    @property
    def melds(self):
        return self._teacher.melds

    @melds.setter
    def melds(self, value):
        self._teacher.melds = value

    @property
    def context(self):
        return getattr(self._teacher, 'context', None)

    def attach_oracle(self, agents_list: Sequence[Any]) -> None:
        self._oracle_by_name = {a.name: a for a in agents_list}
        self.tracker.set_players_order([a.name for a in agents_list])
        trk = getattr(self._teacher, 'tracker', None)
        if trk is not None:
            trk.set_players_order([a.name for a in agents_list])

    def on_rules(self, ruleset) -> None:
        self.ruleset = resolve_ruleset(ruleset)
        self.tracker.on_rules(self.ruleset)
        self._p_ron = _build_oracle_v2_params(self.ruleset)
        if hasattr(self._teacher, 'on_rules'):
            self._teacher.on_rules(self.ruleset)

    def init_tiles(self, l) -> None:
        self._teacher.init_tiles(list(l))
        self.tracker.reset(cur=self._teacher.cur)

    def add(self, t):
        res = self._teacher.add(t)
        self.tracker.on_add(t, cur_after=self._teacher.cur)
        return res

    def add_meld(self, mtype, tile_val):
        return self._teacher.add_meld(mtype, tile_val)

    def handle_msg(self, msg):
        res = self._teacher.handle_msg(msg)
        self.tracker.on_msg(msg, own_melds=self._teacher.melds, cur_now=self._teacher.cur)
        return res

    def declare_tenpai(self, hand, context=None):
        self.tracker.sync_own_state(hand, self._teacher.melds)
        return self._teacher.declare_tenpai(hand, context=context)

    def choose_self_gang(self, candidates, context=None):
        self.tracker.sync_own_state(self._teacher.cur, self._teacher.melds)
        return self._teacher.choose_self_gang(candidates, context=context)

    def respond_gang(self, tile_val, context=None):
        self.tracker.flush_self_discard_safe()
        self.tracker.sync_own_state(self._teacher.cur, self._teacher.melds)
        return self._teacher.respond_gang(tile_val, context=context)

    def respond_peng(self, tile_val, context=None):
        self.tracker.flush_self_discard_safe()
        self.tracker.sync_own_state(self._teacher.cur, self._teacher.melds)
        return self._teacher.respond_peng(tile_val, context=context)

    def _extract_teacher_q_info(
        self, legal_mask: np.ndarray, chosen_idx: int
    ) -> Tuple[np.ndarray, int, float]:
        """Extract optional soft action distribution & Q-margin if teacher exposes Q/EV values."""
        soft = np.zeros((34,), dtype=np.float32)
        soft[chosen_idx] = 1.0
        has_soft = 0
        q_margin = 0.0

        # Check common attribute names search teachers may populate on `next()`
        q_obj = None
        for attr in ('last_action_probs', 'last_policy_probs'):
            val = getattr(self._teacher, attr, None)
            if val is not None:
                arr = np.asarray(val, dtype=np.float32)
                if arr.shape == (34,) and float(arr.sum()) > 1e-6:
                    masked = np.where(legal_mask > 0, np.maximum(0.0, arr), 0.0)
                    s = float(masked.sum())
                    if s > 1e-6:
                        soft = (masked / s).astype(np.float32)
                        has_soft = 1
                        break

        for attr in ('last_discard_evs', 'last_q_values', 'last_action_values', 'last_ev_push'):
            val = getattr(self._teacher, attr, None)
            if val is not None:
                q_obj = val
                break

        if q_obj is not None:
            legal_idxs = np.flatnonzero(legal_mask)
            q_vals: List[Tuple[int, float]] = []
            if isinstance(q_obj, dict):
                for idx in legal_idxs:
                    i = int(idx)
                    if i in q_obj:
                        q_vals.append((i, float(q_obj[i])))
                    elif _I2T[i] in q_obj:
                        q_vals.append((i, float(q_obj[_I2T[i]])))
            else:
                arr = np.asarray(q_obj, dtype=np.float64)
                if arr.shape == (34,):
                    for idx in legal_idxs:
                        v = float(arr[int(idx)])
                        if math.isfinite(v) and v > -1e12:
                            q_vals.append((int(idx), v))

            if len(q_vals) >= 2:
                q_vals.sort(key=lambda kv: kv[1], reverse=True)
                q_margin = max(0.0, q_vals[0][1] - q_vals[1][1])
                if not has_soft:
                    qs = np.array([v for _, v in q_vals], dtype=np.float64)
                    qs -= np.max(qs)
                    exps = np.exp(np.clip(qs, -30.0, 0.0))
                    exps /= max(1e-12, float(exps.sum()))
                    soft = np.zeros((34,), dtype=np.float32)
                    for (idx, _), p in zip(q_vals, exps):
                        soft[idx] = float(p)
                    has_soft = 1

        return soft, has_soft, q_margin

    def next(self) -> int:
        assert len(self._teacher.cur) >= 1
        self.tracker.sync_own_state(self._teacher.cur, self._teacher.melds)

        own_hand_c34 = self.tracker.own_hand_c34(self._teacher.cur)
        own_melds_c34 = self.tracker.own_melds_c34(self._teacher.melds)
        legal_mask = np.array([1 if c > 0 else 0 for c in own_hand_c34], dtype=np.uint8)
        planes, glob_vec = extract_e2e_features(
            self.tracker, own_hand_c34, own_melds_c34, legal_mask
        )
        sunk_gang = float(self.tracker.own_gang_score)

        if self._oracle_by_name:
            aux_ron, aux_waits, aux_dmk, has_locked = _compute_oracle_aux_labels(
                self.tracker, self._oracle_by_name, self._p_ron
            )
        else:
            aux_ron = np.zeros((34,), dtype=np.uint8)
            aux_waits = np.zeros((3, 34), dtype=np.uint8)
            aux_dmk = np.zeros((34,), dtype=np.uint8)
            has_locked = 1 if self.tracker.locked_opps else 0

        chosen_tile = self._teacher.next()
        chosen_idx = int(_T2I[chosen_tile])
        soft_probs, has_soft, q_margin = self._extract_teacher_q_info(legal_mask, chosen_idx)

        self.buf_planes.append(planes.astype(np.float16))
        self.buf_glob.append(glob_vec.astype(np.float32))
        self.buf_legal.append(legal_mask)
        self.buf_action.append(chosen_idx)
        self.buf_soft_probs.append(soft_probs)
        self.buf_has_soft.append(int(has_soft))
        self.buf_q_margin.append(float(q_margin))
        self.buf_sunk_gang.append(sunk_gang)
        self.buf_aux_ron.append(aux_ron)
        self.buf_aux_opp_waits.append(aux_waits)
        self.buf_aux_dmk.append(aux_dmk)
        self.buf_has_locked.append(int(has_locked))

        self.tracker.on_self_discard(chosen_tile, cur_after=self._teacher.cur)
        return chosen_tile


# ---------------------------------------------------------------------------
# Lazy teacher resolver (Mode 2: ExIt)
# ---------------------------------------------------------------------------


def _import_first_symbol(module_candidates: Sequence[str], class_name: str) -> Any:
    last_err: Optional[Exception] = None
    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, class_name):
                return getattr(mod, class_name)
        except Exception as exc:
            last_err = exc
    raise ImportError(
        f'Could not find `{class_name}` in candidate modules {list(module_candidates)}. '
        f'Last error: {last_err}'
    )


def make_teacher_agent(teacher_spec: str, seat_name: str) -> Any:
    """Lazily instantiate a search/rule teacher for Mode 2 (`--mode exiter`)."""
    spec = teacher_spec.strip()
    if spec == 'v2dp':
        return V2ScoreDPAgent(seat_name, verbose=False)
    if spec == 'r1xgb':
        from algo.ml.route1_agent import V2Route1Agent

        return V2Route1Agent(
            seat_name,
            reader_mode='none',
            val_res_mode='xgb',
            val_res_alpha=0.25,
            val_target='fut',
            verbose=False,
        )
    if spec == 'c_2ply':
        cls = _import_first_symbol(
            (
                'algo.agents.v2_twoply_agent',
                'algo.agents.v2_search_agent',
                'algo.search.v2_twoply_agent',
                'algo.search.twoply_agent',
                'algo.agents.v2_rule_agent',
                'algo.ml.search_agent',
            ),
            'V2TwoPlySearchAgent',
        )
        return cls(seat_name, verbose=False)
    if spec == 'pimc':
        cls = _import_first_symbol(
            (
                'algo.agents.v2_pimc_agent',
                'algo.agents.v2_search_agent',
                'algo.search.v2_pimc_agent',
                'algo.search.pimc_agent',
                'algo.agents.v2_rule_agent',
                'algo.ml.search_agent',
            ),
            'V2BeliefPIMCAgent',
        )
        return cls(seat_name, verbose=False)
    if ':' in spec:
        mod_name, cls_name = spec.split(':', 1)
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
        return cls(seat_name, verbose=False)
    raise ValueError(
        f"Unknown --teacher {teacher_spec!r}. Expected 'c_2ply', 'pimc', 'r1xgb', 'v2dp', or 'module:ClassName'."
    )


# ---------------------------------------------------------------------------
# Diverse Opponent League Builder (shared by Game A, Game B, and ExIt)
# ---------------------------------------------------------------------------


def _sample_opponent_specs(seed: int, pair_idx: int) -> List[str]:
    """Deterministically sample 3 opponent kinds for a `(seed, pair_idx)` table.

    Distribution:
      - 50%: Self-play (`sp_cur` 30% + `sp_prev` 20%)
      - 30%: `v2dp` (`V2ScoreDPAgent`)
      - 20%: `v2greedy` (10%) / `eval2plusv2` (10%)
    """
    rng = random.Random((seed * 1000003) ^ (pair_idx * 9176) ^ 0x51F15E)
    specs: List[str] = []
    for _ in range(3):
        u = rng.random()
        if u < 0.30:
            specs.append('sp_cur')
        elif u < 0.50:
            specs.append('sp_prev')
        elif u < 0.80:
            specs.append('v2dp')
        elif u < 0.90:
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
    resp_mode: str,
    device: str = 'cpu',
) -> Any:
    if spec == 'sp_cur':
        V2Route3E2EAgent = _make_route3_agent_cls()
        return V2Route3E2EAgent(
            name=seat_name,
            model=cur_model,
            aux_guard_beta=0.0,
            resp_mode=resp_mode,
            device=device,
            verbose=False,
        )
    if spec == 'sp_prev':
        V2Route3E2EAgent = _make_route3_agent_cls()
        return V2Route3E2EAgent(
            name=seat_name,
            model=prev_model,
            aux_guard_beta=0.0,
            resp_mode=resp_mode,
            device=device,
            verbose=False,
        )
    if spec == 'v2dp':
        return V2ScoreDPAgent(seat_name, verbose=False)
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
# Mode 1 Worker: Duplicate-Paired Rollout Collector
# ---------------------------------------------------------------------------


def _dup_ppo_rollout_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    _set_worker_single_thread()
    fast_core.init()

    pair_items: List[Tuple[int, int, int]] = task['pair_items']  # [(pair_idx, seed, hero_seat)]
    cur_ckpt: str = task['cur_ckpt']
    prev_ckpt: str = task['prev_ckpt']
    ref_ckpt: str = task['ref_ckpt']
    pair_baseline: str = task['pair_baseline']
    resp_mode: str = task['resp_mode']
    temp: float = task['temp']
    eps_explore: float = task['eps_explore']
    close_logit_gap: float = task['close_logit_gap']
    iter_idx: int = task['iter_idx']
    device: str = task['device']

    cur_model = _load_worker_model(cur_ckpt, device=device)
    prev_model = _load_worker_model(prev_ckpt, device=device)
    ref_model = _load_worker_model(ref_ckpt, device=device)
    V2Route3E2EAgent = _make_route3_agent_cls()

    planes_list: List[np.ndarray] = []
    glob_list: List[np.ndarray] = []
    legal_list: List[np.ndarray] = []
    act_list: List[int] = []
    old_logp_list: List[float] = []
    v_pred_list: List[float] = []
    r_fut_list: List[float] = []
    delta_s_step_list: List[float] = []
    ppo_w_list: List[float] = []
    aux_ron_list: List[np.ndarray] = []
    aux_waits_list: List[np.ndarray] = []
    aux_dmk_list: List[np.ndarray] = []
    has_locked_list: List[int] = []

    pair_delta_scores: List[float] = []
    pair_scores_a: List[float] = []
    pair_scores_b: List[float] = []
    n_identical_pairs = 0
    n_diverged_pairs = 0

    for pair_idx, seed, hero_seat in pair_items:
        opp_specs = _sample_opponent_specs(seed, pair_idx)
        hero_name = f'Seat{hero_seat}_Hero'
        opp_names = [f'Seat{s}_Opp' for s in range(4) if s != hero_seat]

        # ---- Game A: Explorer pi_theta ----
        rng_a = np.random.default_rng(
            (seed * 2654435761 + pair_idx * 31337 + iter_idx * 999983) & 0xFFFFFFFF
        )
        hero_a = _RLExplorerE2EAgent.create(
            name=hero_name,
            model=cur_model,
            rng=rng_a,
            temp=temp,
            eps_explore=eps_explore,
            close_logit_gap=close_logit_gap,
            resp_mode=resp_mode,
            aux_guard_beta=0.0,
            device=device,
        )
        opps_a = [
            _instantiate_opponent(
                sp, nm, cur_model=cur_model, prev_model=prev_model,
                resp_mode=resp_mode, device=device,
            )
            for sp, nm in zip(opp_specs, opp_names)
        ]
        seats_a = _place_in_seats(hero_seat, hero_a, opps_a)

        def _on_start_a(state, _cfg, _hero=hero_a):
            _hero.attach_oracle(state['agents'])
            names = [a.name for a in state['agents']]
            for ag in state['agents']:
                if ag is not _hero and hasattr(ag, 'tracker'):
                    ag.tracker.set_players_order(names)
            return state

        rs_a = RuleSet(JINBEI_V2, hooks=[RuleHook(name='rl_a_hook', on_game_start=_on_start_a)])
        res_a = play_game(seats_a, seed=seed, rules=rs_a)
        score_a = float(res_a['scores'][hero_seat])

        # ---- Game B: Paired Baseline on EXACT SAME SEED, SEAT & OPPONENTS ----
        if pair_baseline == 'v2dp':
            base_inner = V2ScoreDPAgent(hero_name, verbose=False)
        elif pair_baseline == 'prev':
            base_inner = V2Route3E2EAgent(
                name=hero_name,
                model=prev_model,
                aux_guard_beta=0.0,
                resp_mode=resp_mode,
                device=device,
                verbose=False,
            )
        else:  # 'ref'
            base_inner = V2Route3E2EAgent(
                name=hero_name,
                model=ref_model,
                aux_guard_beta=0.0,
                resp_mode=resp_mode,
                device=device,
                verbose=False,
            )
        hero_b = _ActionTraceWrapper(base_inner)
        opps_b = [
            _instantiate_opponent(
                sp, nm, cur_model=cur_model, prev_model=prev_model,
                resp_mode=resp_mode, device=device,
            )
            for sp, nm in zip(opp_specs, opp_names)
        ]
        seats_b = _place_in_seats(hero_seat, hero_b, opps_b)

        def _on_start_b(state, _cfg, _hero=hero_b):
            names = [a.name for a in state['agents']]
            _hero.set_players_order(names)
            for ag in state['agents']:
                if ag is not _hero and hasattr(ag, 'tracker'):
                    ag.tracker.set_players_order(names)
            return state

        rs_b = RuleSet(JINBEI_V2, hooks=[RuleHook(name='rl_b_hook', on_game_start=_on_start_b)])
        res_b = play_game(seats_b, seed=seed, rules=rs_b)
        score_b = float(res_b['scores'][hero_seat])

        delta_s = score_a - score_b
        pair_delta_scores.append(delta_s)
        pair_scores_a.append(score_a)
        pair_scores_b.append(score_b)

        n_steps = len(hero_a.buf_action)
        if n_steps == 0:
            continue

        # Divergence detection between Game A and Game B
        trace_a = hero_a.action_trace
        trace_b = hero_b.action_trace
        all_matched = (trace_a == trace_b)

        if all_matched and abs(delta_s) < 1e-9:
            n_identical_pairs += 1
            step_weights = [0.0] * n_steps
        elif all_matched:
            # Discards identical, diverged via non-discard response
            n_diverged_pairs += 1
            step_weights = [1.0] * n_steps
        else:
            n_diverged_pairs += 1
            t_div = n_steps
            min_len = min(len(trace_a), len(trace_b))
            for t in range(min_len):
                if trace_a[t] != trace_b[t]:
                    t_div = t
                    break
            else:
                t_div = min_len
            step_weights = [0.5 if t < t_div else 1.5 for t in range(n_steps)]

        planes_list.extend(hero_a.buf_planes)
        glob_list.extend(hero_a.buf_glob)
        legal_list.extend(hero_a.buf_legal)
        act_list.extend(hero_a.buf_action)
        old_logp_list.extend(hero_a.buf_old_logp)
        v_pred_list.extend(hero_a.buf_v_pred)
        r_fut_list.extend([score_a - sg for sg in hero_a.buf_sunk_gang])
        delta_s_step_list.extend([delta_s] * n_steps)
        ppo_w_list.extend(step_weights)
        aux_ron_list.extend(hero_a.buf_aux_ron)
        aux_waits_list.extend(hero_a.buf_aux_opp_waits)
        aux_dmk_list.extend(hero_a.buf_aux_dmk)
        has_locked_list.extend(hero_a.buf_has_locked)

    n_tot = len(act_list)
    return {
        'tile_planes': np.stack(planes_list, axis=0) if n_tot else np.zeros((0, E2E_TILE_CHANNELS, 34), dtype=np.float16),
        'glob': np.stack(glob_list, axis=0) if n_tot else np.zeros((0, E2E_GLOB_DIM), dtype=np.float32),
        'legal_mask': np.stack(legal_list, axis=0) if n_tot else np.zeros((0, 34), dtype=np.uint8),
        'action': np.array(act_list, dtype=np.int64),
        'old_logp': np.array(old_logp_list, dtype=np.float32),
        'v_pred': np.array(v_pred_list, dtype=np.float32),
        'r_fut': np.array(r_fut_list, dtype=np.float32),
        'delta_s': np.array(delta_s_step_list, dtype=np.float32),
        'ppo_weight': np.array(ppo_w_list, dtype=np.float32),
        'aux_ron': np.stack(aux_ron_list, axis=0) if n_tot else np.zeros((0, 34), dtype=np.uint8),
        'aux_opp_waits': np.stack(aux_waits_list, axis=0) if n_tot else np.zeros((0, 3, 34), dtype=np.uint8),
        'aux_dmk': np.stack(aux_dmk_list, axis=0) if n_tot else np.zeros((0, 34), dtype=np.uint8),
        'has_locked': np.array(has_locked_list, dtype=np.uint8),
        'pair_delta_scores': np.array(pair_delta_scores, dtype=np.float32),
        'pair_scores_a': np.array(pair_scores_a, dtype=np.float32),
        'pair_scores_b': np.array(pair_scores_b, dtype=np.float32),
        'n_identical_pairs': n_identical_pairs,
        'n_diverged_pairs': n_diverged_pairs,
    }


def collect_dup_ppo_batch(
    *,
    n_pairs: int,
    seed_start: int,
    iter_idx: int,
    cur_ckpt: str,
    prev_ckpt: str,
    ref_ckpt: str,
    pair_baseline: str,
    resp_mode: str,
    temp: float,
    eps_explore: float,
    close_logit_gap: float,
    n_workers: int,
    device: str = 'cpu',
) -> Dict[str, Any]:
    """Collect `n_pairs` duplicate-paired games in parallel across `n_workers` processes."""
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
            'resp_mode': resp_mode,
            'temp': temp,
            'eps_explore': eps_explore,
            'close_logit_gap': close_logit_gap,
            'iter_idx': iter_idx,
            'device': device,
        }
        for ch in chunks
        if ch
    ]

    parts: List[Dict[str, Any]] = []
    if n_workers <= 1 or len(tasks) == 1:
        for t in tasks:
            parts.append(_dup_ppo_rollout_worker(t))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_dup_ppo_rollout_worker, t) for t in tasks]
            for fut in as_completed(futs):
                parts.append(fut.result())

    arr_keys = (
        'tile_planes', 'glob', 'legal_mask', 'action', 'old_logp', 'v_pred',
        'r_fut', 'delta_s', 'ppo_weight', 'aux_ron', 'aux_opp_waits',
        'aux_dmk', 'has_locked', 'pair_delta_scores', 'pair_scores_a', 'pair_scores_b',
    )
    merged: Dict[str, Any] = {
        k: np.concatenate([p[k] for p in parts], axis=0) for k in arr_keys
    }
    merged['n_identical_pairs'] = int(sum(p['n_identical_pairs'] for p in parts))
    merged['n_diverged_pairs'] = int(sum(p['n_diverged_pairs'] for p in parts))
    return merged


# ---------------------------------------------------------------------------
# Mode 2 Worker: Search-Guided Expert Iteration (ExIt) Collector
# ---------------------------------------------------------------------------


def _exiter_rollout_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    _set_worker_single_thread()
    fast_core.init()

    game_items: List[Tuple[int, int, int]] = task['game_items']
    teacher_spec: str = task['teacher']
    cur_ckpt: str = task['cur_ckpt']
    prev_ckpt: str = task['prev_ckpt']
    resp_mode: str = task['resp_mode']
    device: str = task['device']

    cur_model = _load_worker_model(cur_ckpt, device=device)
    prev_model = _load_worker_model(prev_ckpt, device=device)

    planes_list: List[np.ndarray] = []
    glob_list: List[np.ndarray] = []
    legal_list: List[np.ndarray] = []
    act_list: List[int] = []
    soft_list: List[np.ndarray] = []
    has_soft_list: List[int] = []
    q_margin_list: List[float] = []
    r_fut_list: List[float] = []
    aux_ron_list: List[np.ndarray] = []
    aux_waits_list: List[np.ndarray] = []
    aux_dmk_list: List[np.ndarray] = []
    has_locked_list: List[int] = []
    game_scores: List[float] = []

    for g_idx, seed, hero_seat in game_items:
        opp_specs = _sample_opponent_specs(seed, g_idx)
        hero_name = f'Seat{hero_seat}_Teacher'
        opp_names = [f'Seat{s}_Opp' for s in range(4) if s != hero_seat]

        teacher_inner = make_teacher_agent(teacher_spec, hero_name)
        hero = _ExItTeacherRecorderAgent(teacher_inner)
        opps = [
            _instantiate_opponent(
                sp, nm, cur_model=cur_model, prev_model=prev_model,
                resp_mode=resp_mode, device=device,
            )
            for sp, nm in zip(opp_specs, opp_names)
        ]
        seats = _place_in_seats(hero_seat, hero, opps)

        def _on_start(state, _cfg, _hero=hero):
            _hero.attach_oracle(state['agents'])
            names = [a.name for a in state['agents']]
            for ag in state['agents']:
                if ag is not _hero and hasattr(ag, 'tracker'):
                    ag.tracker.set_players_order(names)
            return state

        rs = RuleSet(JINBEI_V2, hooks=[RuleHook(name='exiter_hook', on_game_start=_on_start)])
        res = play_game(seats, seed=seed, rules=rs)
        score = float(res['scores'][hero_seat])
        game_scores.append(score)

        n_steps = len(hero.buf_action)
        if n_steps == 0:
            continue

        planes_list.extend(hero.buf_planes)
        glob_list.extend(hero.buf_glob)
        legal_list.extend(hero.buf_legal)
        act_list.extend(hero.buf_action)
        soft_list.extend(hero.buf_soft_probs)
        has_soft_list.extend(hero.buf_has_soft)
        q_margin_list.extend(hero.buf_q_margin)
        r_fut_list.extend([score - sg for sg in hero.buf_sunk_gang])
        aux_ron_list.extend(hero.buf_aux_ron)
        aux_waits_list.extend(hero.buf_aux_opp_waits)
        aux_dmk_list.extend(hero.buf_aux_dmk)
        has_locked_list.extend(hero.buf_has_locked)

    n_tot = len(act_list)
    return {
        'tile_planes': np.stack(planes_list, axis=0) if n_tot else np.zeros((0, E2E_TILE_CHANNELS, 34), dtype=np.float16),
        'glob': np.stack(glob_list, axis=0) if n_tot else np.zeros((0, E2E_GLOB_DIM), dtype=np.float32),
        'legal_mask': np.stack(legal_list, axis=0) if n_tot else np.zeros((0, 34), dtype=np.uint8),
        'action': np.array(act_list, dtype=np.int64),
        'soft_probs': np.stack(soft_list, axis=0) if n_tot else np.zeros((0, 34), dtype=np.float32),
        'has_soft': np.array(has_soft_list, dtype=np.uint8),
        'q_margin': np.array(q_margin_list, dtype=np.float32),
        'r_fut': np.array(r_fut_list, dtype=np.float32),
        'aux_ron': np.stack(aux_ron_list, axis=0) if n_tot else np.zeros((0, 34), dtype=np.uint8),
        'aux_opp_waits': np.stack(aux_waits_list, axis=0) if n_tot else np.zeros((0, 3, 34), dtype=np.uint8),
        'aux_dmk': np.stack(aux_dmk_list, axis=0) if n_tot else np.zeros((0, 34), dtype=np.uint8),
        'has_locked': np.array(has_locked_list, dtype=np.uint8),
        'game_scores': np.array(game_scores, dtype=np.float32),
    }


def collect_exiter_batch(
    *,
    n_games: int,
    seed_start: int,
    teacher: str,
    cur_ckpt: str,
    prev_ckpt: str,
    resp_mode: str,
    n_workers: int,
    device: str = 'cpu',
) -> Dict[str, Any]:
    """Collect `n_games` search-teacher trajectories in parallel across `n_workers` processes."""
    all_items = [(i, seed_start + i, i % 4) for i in range(n_games)]
    n_chunks = max(1, min(n_games, n_workers * 2 if n_workers > 1 else 1))
    chunks: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_chunks)]
    for idx, item in enumerate(all_items):
        chunks[idx % n_chunks].append(item)

    tasks = [
        {
            'game_items': ch,
            'teacher': teacher,
            'cur_ckpt': cur_ckpt,
            'prev_ckpt': prev_ckpt,
            'resp_mode': resp_mode,
            'device': device,
        }
        for ch in chunks
        if ch
    ]

    parts: List[Dict[str, Any]] = []
    if n_workers <= 1 or len(tasks) == 1:
        for t in tasks:
            parts.append(_exiter_rollout_worker(t))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_exiter_rollout_worker, t) for t in tasks]
            for fut in as_completed(futs):
                parts.append(fut.result())

    arr_keys = (
        'tile_planes', 'glob', 'legal_mask', 'action', 'soft_probs', 'has_soft',
        'q_margin', 'r_fut', 'aux_ron', 'aux_opp_waits', 'aux_dmk', 'has_locked',
        'game_scores',
    )
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in arr_keys}


# ---------------------------------------------------------------------------
# Held-Out Duplicate Eval Gate (seeds 750000..750000+eval_seeds-1 × 4 seats)
# ---------------------------------------------------------------------------


def _eval_games_worker(task: Dict[str, Any]) -> List[Tuple[int, float, int, int]]:
    """Run candidate on `(pair_id, seed, seat)` against 3 fixed `V2ScoreDPAgent` opponents."""
    _set_worker_single_thread()
    fast_core.init()

    items: List[Tuple[int, int, int]] = task['items']  # [(pair_id, seed, seat)]
    cand_kind: str = task['cand_kind']  # 'route3' or 'v2dp'
    ckpt_path: Optional[str] = task['ckpt_path']
    resp_mode: str = task['resp_mode']
    aux_guard_beta: float = task['aux_guard_beta']
    device: str = task['device']

    model = None
    V2Route3E2EAgent = None
    if cand_kind == 'route3':
        assert ckpt_path is not None
        model = _load_worker_model(ckpt_path, device=device)
        V2Route3E2EAgent = _make_route3_agent_cls()

    out: List[Tuple[int, float, int, int]] = []
    for pair_id, seed, seat in items:
        cand_name = f'Cand@{seat}'
        if cand_kind == 'route3':
            cand = V2Route3E2EAgent(
                name=cand_name,
                model=model,
                aux_guard_beta=aux_guard_beta,
                resp_mode=resp_mode,
                device=device,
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
    resp_mode: str,
    aux_guard_beta: float,
    n_workers: int,
    device: str = 'cpu',
) -> Dict[str, np.ndarray]:
    """Run deterministic candidate on `eval_seeds * 4` mirrored `(seed, seat)` games."""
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
            'resp_mode': resp_mode,
            'aux_guard_beta': aux_guard_beta,
            'device': device,
        }
        for ch in chunks
        if ch
    ]

    scores = np.zeros((n_pairs,), dtype=np.float64)
    wins = np.zeros((n_pairs,), dtype=np.int32)
    dealins = np.zeros((n_pairs,), dtype=np.int32)

    if n_workers <= 1 or len(tasks) == 1:
        results = [_eval_games_worker(t) for t in tasks]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_eval_games_worker, t) for t in tasks]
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
# PPO + KL Anchor + God-View Aux Update (Mode 1)
# ---------------------------------------------------------------------------


def _compute_masked_kl_and_entropy(
    logits_cur: Any,
    logits_ref: Any,
    legal_bool: Any,
) -> Tuple[Any, Any, Any]:
    """Return `(log_probs_cur, kl_mean, entropy_mean)` strictly over legal tiles (zero NaN risk)."""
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
    legal_bool: Any,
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
    """Compute the 4 God-view auxiliary losses matching Route 3 training semantics."""
    ron_bce = F.binary_cross_entropy_with_logits(
        out['aux_ron_logits'], a_ron.float(), reduction='none'
    )
    row_w = torch.where(has_locked > 0, float(ron_locked_weight), 1.0)
    ron_w = legal_bool.float() * row_w.unsqueeze(1)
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


def ppo_update_step(
    model: SuitIsolatedTileNet,
    model_ref: SuitIsolatedTileNet,
    optimizer: Any,
    batch: Dict[str, Any],
    *,
    ppo_epochs: int = 3,
    batch_size: int = 256,
    clip_eps: float = 0.15,
    kl_coef: float = 0.15,
    ent_coef: float = 0.005,
    w_ron: float = 0.3,
    w_waits: float = 0.1,
    w_dmk: float = 0.1,
    w_val: float = 0.3,
    grad_clip: float = 1.0,
    suit_aug: bool = True,
    device: str = 'cpu',
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, float]:
    """Run `ppo_epochs` of Duplicate-Paired PPO + KL anchor + 6x suit aug + God-view Aux."""
    _require_torch()
    n = int(batch['action'].shape[0])
    if n == 0:
        return {
            'n_steps': 0,
            'active_frac': 0.0,
            'loss': 0.0,
            'l_ppo': 0.0,
            'kl_to_ref': 0.0,
            'entropy': 0.0,
            'l_ron': 0.0,
            'l_waits': 0.0,
            'l_dmk': 0.0,
            'l_val': 0.0,
            'clip_frac': 0.0,
        }

    if rng is None:
        rng = np.random.default_rng(0)

    # Variance-reduced credit assignment:
    # adv_raw(t) = 0.65 * Delta_S + 0.35 * (R_fut(t) - v_pred(t))
    r_fut_np = batch['r_fut'].astype(np.float32)
    v_pred_np = batch['v_pred'].astype(np.float32)
    delta_s_np = batch['delta_s'].astype(np.float32)
    ppo_w_np = batch['ppo_weight'].astype(np.float32)

    adv_raw = 0.65 * delta_s_np + 0.35 * (r_fut_np - v_pred_np)
    active = ppo_w_np > 0.0
    active_frac = float(active.mean())
    if bool(active.any()):
        a_mean = float(adv_raw[active].mean())
        a_std = float(adv_raw[active].std())
        adv_norm = np.clip((adv_raw - a_mean) / (a_std + 1e-8), -3.0, 3.0).astype(np.float32)
    else:
        adv_norm = np.zeros_like(adv_raw, dtype=np.float32)

    # Frozen pre-update snapshot so PPO ratio is exact even under 6x suit permutation
    model_old = copy.deepcopy(model).to(device)
    model_old.eval()
    for p in model_old.parameters():
        p.requires_grad_(False)

    # SuitIsolatedTileNet uses GroupNorm/LayerNorm (no BatchNorm) + Transformer dropout.
    # Disabling dropout during PPO (model.eval() with autograd enabled) ensures exact
    # importance ratios (ratio == 1.0 at step 0) and exact KL == 0 when theta == theta_ref.
    model_ref.eval()
    model.eval()

    sums = {
        'loss': 0.0,
        'l_ppo': 0.0,
        'kl_to_ref': 0.0,
        'entropy': 0.0,
        'l_ron': 0.0,
        'l_waits': 0.0,
        'l_dmk': 0.0,
        'l_val': 0.0,
        'clip_frac': 0.0,
    }
    n_seen = 0

    for _ep in range(ppo_epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            b_idx = order[start:start + batch_size]
            bsz = int(b_idx.shape[0])

            planes = torch.as_tensor(batch['tile_planes'][b_idx], dtype=torch.float32, device=device)
            glob_v = torch.as_tensor(batch['glob'][b_idx], dtype=torch.float32, device=device)
            legal = torch.as_tensor(batch['legal_mask'][b_idx], dtype=torch.uint8, device=device)
            act = torch.as_tensor(batch['action'][b_idx], dtype=torch.long, device=device)
            old_logp_rec = torch.as_tensor(batch['old_logp'][b_idx], dtype=torch.float32, device=device)
            adv = torch.as_tensor(adv_norm[b_idx], dtype=torch.float32, device=device)
            ppo_w = torch.as_tensor(ppo_w_np[b_idx], dtype=torch.float32, device=device)
            r_fut = torch.as_tensor(r_fut_np[b_idx], dtype=torch.float32, device=device)
            a_ron = torch.as_tensor(batch['aux_ron'][b_idx], dtype=torch.uint8, device=device)
            a_waits = torch.as_tensor(batch['aux_opp_waits'][b_idx], dtype=torch.uint8, device=device)
            a_dmk = torch.as_tensor(batch['aux_dmk'][b_idx], dtype=torch.uint8, device=device)
            h_lck = torch.as_tensor(batch['has_locked'][b_idx], dtype=torch.uint8, device=device)

            if suit_aug:
                planes, legal, act, a_ron, a_waits, a_dmk = permute_e2e_batch(
                    planes, legal, act, a_ron, a_waits, a_dmk
                )

            legal_bool = legal > 0

            with torch.no_grad():
                out_ref = model_ref(planes, glob_v)
                if suit_aug:
                    out_old = model_old(planes, glob_v)
                    old_masked = out_old['policy_logits'].masked_fill(~legal_bool, -1e9)
                    old_logp = F.log_softmax(old_masked, dim=-1).gather(1, act.unsqueeze(1)).squeeze(1)
                else:
                    old_logp = old_logp_rec

            out = model(planes, glob_v)
            log_probs_cur, kl_loss, entropy = _compute_masked_kl_and_entropy(
                out['policy_logits'], out_ref['policy_logits'], legal_bool
            )

            new_logp = log_probs_cur.gather(1, act.unsqueeze(1)).squeeze(1)
            ratio = torch.exp((new_logp - old_logp).clamp(-10.0, 10.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            ppo_per = -torch.minimum(surr1, surr2)

            w_sum = ppo_w.sum()
            if float(w_sum.item()) > 1e-6:
                l_ppo = (ppo_per * ppo_w).sum() / w_sum
                clipped = ((ratio - 1.0).abs() > clip_eps).float()
                clip_frac = float(((clipped * ppo_w).sum() / w_sum).item())
            else:
                l_ppo = ppo_per.new_tensor(0.0)
                clip_frac = 0.0

            l_ron, l_waits, l_dmk, l_val = _compute_god_aux_losses(
                out, legal_bool, a_ron, a_waits, a_dmk, r_fut, h_lck
            )

            total_loss = (
                l_ppo
                + kl_coef * kl_loss
                - ent_coef * entropy
                + w_ron * l_ron
                + w_waits * l_waits
                + w_dmk * l_dmk
                + w_val * l_val
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            sums['loss'] += float(total_loss.item()) * bsz
            sums['l_ppo'] += float(l_ppo.item()) * bsz
            sums['kl_to_ref'] += float(kl_loss.item()) * bsz
            sums['entropy'] += float(entropy.item()) * bsz
            sums['l_ron'] += float(l_ron.item()) * bsz
            sums['l_waits'] += float(l_waits.item()) * bsz
            sums['l_dmk'] += float(l_dmk.item()) * bsz
            sums['l_val'] += float(l_val.item()) * bsz
            sums['clip_frac'] += clip_frac * bsz
            n_seen += bsz

    inv_n = 1.0 / max(1, n_seen)
    res = {k: v * inv_n for k, v in sums.items()}
    res['n_steps'] = n
    res['active_frac'] = active_frac
    return res


# ---------------------------------------------------------------------------
# Expert Iteration Update (Mode 2)
# ---------------------------------------------------------------------------


def exiter_update_step(
    model: SuitIsolatedTileNet,
    model_ref: SuitIsolatedTileNet,
    optimizer: Any,
    batch: Dict[str, Any],
    *,
    epochs: int = 3,
    batch_size: int = 256,
    kl_coef: float = 0.15,
    soft_target_alpha: float = 0.0,
    q_margin_weight: float = 0.5,
    w_ron: float = 0.3,
    w_waits: float = 0.1,
    w_dmk: float = 0.1,
    w_val: float = 0.3,
    grad_clip: float = 1.0,
    suit_aug: bool = True,
    device: str = 'cpu',
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, float]:
    """Fine-tune `SuitIsolatedTileNet` on search-teacher trajectories + KL anchor + God-view Aux."""
    _require_torch()
    n = int(batch['action'].shape[0])
    if n == 0:
        return {
            'n_steps': 0,
            'loss': 0.0,
            'l_pol': 0.0,
            'kl_to_ref': 0.0,
            'entropy': 0.0,
            'l_ron': 0.0,
            'l_waits': 0.0,
            'l_dmk': 0.0,
            'l_val': 0.0,
            'teacher_top1': 0.0,
        }

    if rng is None:
        rng = np.random.default_rng(0)

    q_margin_np = batch['q_margin'].astype(np.float32)
    sample_w_np = (1.0 + float(q_margin_weight) * np.clip(q_margin_np, 0.0, 4.0)).astype(np.float32)
    r_fut_np = batch['r_fut'].astype(np.float32)

    model_ref.eval()
    model.train()

    sums = {
        'loss': 0.0,
        'l_pol': 0.0,
        'kl_to_ref': 0.0,
        'entropy': 0.0,
        'l_ron': 0.0,
        'l_waits': 0.0,
        'l_dmk': 0.0,
        'l_val': 0.0,
        'teacher_top1': 0.0,
    }
    n_seen = 0

    for _ep in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            b_idx = order[start:start + batch_size]
            bsz = int(b_idx.shape[0])

            planes = torch.as_tensor(batch['tile_planes'][b_idx], dtype=torch.float32, device=device)
            glob_v = torch.as_tensor(batch['glob'][b_idx], dtype=torch.float32, device=device)
            legal = torch.as_tensor(batch['legal_mask'][b_idx], dtype=torch.uint8, device=device)
            act = torch.as_tensor(batch['action'][b_idx], dtype=torch.long, device=device)
            soft_p = torch.as_tensor(batch['soft_probs'][b_idx], dtype=torch.float32, device=device)
            has_soft = torch.as_tensor(batch['has_soft'][b_idx], dtype=torch.uint8, device=device)
            sw = torch.as_tensor(sample_w_np[b_idx], dtype=torch.float32, device=device)
            r_fut = torch.as_tensor(r_fut_np[b_idx], dtype=torch.float32, device=device)
            a_ron = torch.as_tensor(batch['aux_ron'][b_idx], dtype=torch.uint8, device=device)
            a_waits = torch.as_tensor(batch['aux_opp_waits'][b_idx], dtype=torch.uint8, device=device)
            a_dmk = torch.as_tensor(batch['aux_dmk'][b_idx], dtype=torch.uint8, device=device)
            h_lck = torch.as_tensor(batch['has_locked'][b_idx], dtype=torch.uint8, device=device)

            if suit_aug:
                perm_ids = torch.randint(0, 6, (bsz,), dtype=torch.long, device=device)
                planes, legal, act, a_ron, a_waits, a_dmk = permute_e2e_batch(
                    planes, legal, act, a_ron, a_waits, a_dmk, perm_ids=perm_ids
                )
                gather_tbl, _action_tbl = _get_perm_tensors(device)
                soft_p = torch.gather(soft_p, 1, gather_tbl[perm_ids])

            legal_bool = legal > 0
            with torch.no_grad():
                out_ref = model_ref(planes, glob_v)

            out = model(planes, glob_v)
            log_probs_cur, kl_loss, entropy = _compute_masked_kl_and_entropy(
                out['policy_logits'], out_ref['policy_logits'], legal_bool
            )

            # Hard CE on teacher_action + optional soft-distribution CE blend
            hard_ce = -log_probs_cur.gather(1, act.unsqueeze(1)).squeeze(1)
            if soft_target_alpha > 0.0 and bool((has_soft > 0).any()):
                zeros = torch.zeros_like(soft_p)
                soft_ce = -(torch.where(legal_bool, soft_p * log_probs_cur, zeros)).sum(dim=-1)
                use_soft = (has_soft > 0).float() * float(soft_target_alpha)
                ce_per = (1.0 - use_soft) * hard_ce + use_soft * soft_ce
            else:
                ce_per = hard_ce

            l_pol = (ce_per * sw).sum() / sw.sum().clamp_min(1e-8)

            l_ron, l_waits, l_dmk, l_val = _compute_god_aux_losses(
                out, legal_bool, a_ron, a_waits, a_dmk, r_fut, h_lck
            )

            total_loss = (
                l_pol
                + kl_coef * kl_loss
                + w_ron * l_ron
                + w_waits * l_waits
                + w_dmk * l_dmk
                + w_val * l_val
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            with torch.no_grad():
                pred_top1 = log_probs_cur.argmax(dim=-1)
                top1_acc = float((pred_top1 == act).float().mean().item())

            sums['loss'] += float(total_loss.item()) * bsz
            sums['l_pol'] += float(l_pol.item()) * bsz
            sums['kl_to_ref'] += float(kl_loss.item()) * bsz
            sums['entropy'] += float(entropy.item()) * bsz
            sums['l_ron'] += float(l_ron.item()) * bsz
            sums['l_waits'] += float(l_waits.item()) * bsz
            sums['l_dmk'] += float(l_dmk.item()) * bsz
            sums['l_val'] += float(l_val.item()) * bsz
            sums['teacher_top1'] += top1_acc * bsz
            n_seen += bsz

    inv_n = 1.0 / max(1, n_seen)
    res = {k: v * inv_n for k, v in sums.items()}
    res['n_steps'] = n
    return res


# ---------------------------------------------------------------------------
# Main Training Loop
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


def run_rl_selfplay(args: argparse.Namespace) -> Dict[str, Any]:
    _require_torch()

    if args.device == 'cpu' and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    init_ckpt = os.path.abspath(args.init_ckpt)
    out_ckpt = os.path.abspath(args.out_ckpt)
    if not os.path.isfile(init_ckpt):
        raise FileNotFoundError(f'Initial checkpoint not found: {init_ckpt}')

    model, init_meta = load_e2e_checkpoint(init_ckpt, device=args.device)
    model_ref, _ = load_e2e_checkpoint(init_ckpt, device=args.device)
    model_ref.eval()
    for p in model_ref.parameters():
        p.requires_grad_(False)

    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    print(
        f'[RL-Route3] mode={args.mode} | params={n_params:,} | init={init_ckpt}\n'
        f'            iters={args.iters} pairs/iter={args.pairs_per_iter} workers={args.workers} '
        f'threads={args.threads} lr={args.lr} kl={args.kl_coef} temp={args.temp} '
        f'resp={args.resp_mode} suit_aug={not args.no_suit_aug} eval_seeds={args.eval_seeds}',
        flush=True,
    )

    t_global = time.time()

    # Pre-compute cached held-out baseline tables ONCE (deterministic, 3x faster gate!)
    t_eval0 = time.time()
    eval_init_tbl = run_heldout_eval_table(
        cand_kind='route3',
        ckpt_path=init_ckpt,
        eval_seeds=args.eval_seeds,
        seed_start=args.eval_seed_start,
        resp_mode=args.resp_mode,
        aux_guard_beta=args.eval_aux_guard_beta,
        n_workers=args.workers,
        device=args.device,
    )
    eval_v2dp_tbl = run_heldout_eval_table(
        cand_kind='v2dp',
        ckpt_path=None,
        eval_seeds=args.eval_seeds,
        seed_start=args.eval_seed_start,
        resp_mode=args.resp_mode,
        aux_guard_beta=0.0,
        n_workers=args.workers,
        device=args.device,
    )
    init_vs_v2dp = summarize_paired_eval(eval_init_tbl, eval_v2dp_tbl)
    dt_base_eval = time.time() - t_eval0
    print(
        f'[Eval Baseline Cache] {args.eval_seeds} seeds ({args.eval_seeds * 4} pairs) in {dt_base_eval:.1f}s | '
        f'pi_init vs V2ScoreDP: {_fmt_diff(init_vs_v2dp["score_diff"], init_vs_v2dp["ci95"])} '
        f'(win {init_vs_v2dp["cand_win"]:.1%} vs {init_vs_v2dp["base_win"]:.1%})',
        flush=True,
    )

    best_eval_vs_init = -float('inf')
    best_iter = -1
    history: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix='rl_route3_') as tmp_dir:
        cur_snap = os.path.join(tmp_dir, 'iter_000.pt')
        save_e2e_checkpoint(cur_snap, model, epoch=0)
        prev_snap = init_ckpt

        for it in range(1, args.iters + 1):
            t_iter = time.time()
            iter_seed_start = args.train_seed_start + (it - 1) * max(args.pairs_per_iter, args.exiter_games_per_iter)

            # ---- 1. Parallel Rollout Collection ----
            t_roll0 = time.time()
            if args.mode == 'dup_ppo':
                batch = collect_dup_ppo_batch(
                    n_pairs=args.pairs_per_iter,
                    seed_start=iter_seed_start,
                    iter_idx=it,
                    cur_ckpt=cur_snap,
                    prev_ckpt=prev_snap,
                    ref_ckpt=init_ckpt,
                    pair_baseline=args.pair_baseline,
                    resp_mode=args.resp_mode,
                    temp=args.temp,
                    eps_explore=args.eps_explore,
                    close_logit_gap=args.close_logit_gap,
                    n_workers=args.workers,
                    device=args.device,
                )
                train_delta_s = float(batch['pair_delta_scores'].mean()) if batch['pair_delta_scores'].size else 0.0
                rollout_info = {
                    'n_pairs': int(batch['pair_delta_scores'].size),
                    'n_steps': int(batch['action'].shape[0]),
                    'n_identical': int(batch['n_identical_pairs']),
                    'n_diverged': int(batch['n_diverged_pairs']),
                    'mean_score_a': float(batch['pair_scores_a'].mean()) if batch['pair_scores_a'].size else 0.0,
                    'mean_score_b': float(batch['pair_scores_b'].mean()) if batch['pair_scores_b'].size else 0.0,
                }
            else:  # exiter
                n_games = args.exiter_games_per_iter if args.exiter_games_per_iter > 0 else args.pairs_per_iter
                batch = collect_exiter_batch(
                    n_games=n_games,
                    seed_start=iter_seed_start,
                    teacher=args.teacher,
                    cur_ckpt=cur_snap,
                    prev_ckpt=prev_snap,
                    resp_mode=args.resp_mode,
                    n_workers=args.workers,
                    device=args.device,
                )
                train_delta_s = float(batch['game_scores'].mean()) if batch['game_scores'].size else 0.0
                rollout_info = {
                    'n_games': int(batch['game_scores'].size),
                    'n_steps': int(batch['action'].shape[0]),
                    'teacher': args.teacher,
                }
            dt_roll = time.time() - t_roll0

            # ---- 2. Gradient Update (6x Suit Aug + KL Anchor + God-View Aux) ----
            if args.device == 'cpu' and args.threads > 0:
                torch.set_num_threads(int(args.threads))

            t_upd0 = time.time()
            if args.mode == 'dup_ppo':
                upd = ppo_update_step(
                    model,
                    model_ref,
                    optimizer,
                    batch,
                    ppo_epochs=args.ppo_epochs,
                    batch_size=args.batch_size,
                    clip_eps=args.clip_eps,
                    kl_coef=args.kl_coef,
                    ent_coef=args.ent_coef,
                    w_ron=args.w_ron,
                    w_waits=args.w_waits,
                    w_dmk=args.w_dmk,
                    w_val=args.w_val,
                    grad_clip=args.grad_clip,
                    suit_aug=(not args.no_suit_aug),
                    device=args.device,
                    rng=rng,
                )
            else:
                upd = exiter_update_step(
                    model,
                    model_ref,
                    optimizer,
                    batch,
                    epochs=args.exiter_epochs,
                    batch_size=args.batch_size,
                    kl_coef=args.kl_coef,
                    soft_target_alpha=args.soft_target_alpha,
                    q_margin_weight=args.q_margin_weight,
                    w_ron=args.w_ron,
                    w_waits=args.w_waits,
                    w_dmk=args.w_dmk,
                    w_val=args.w_val,
                    grad_clip=args.grad_clip,
                    suit_aug=(not args.no_suit_aug),
                    device=args.device,
                    rng=rng,
                )
            dt_upd = time.time() - t_upd0
            param_delta = _param_l2_distance(model, model_ref)

            # Save snapshot for eval gate & next iter self-play
            prev_snap = cur_snap
            cur_snap = os.path.join(tmp_dir, f'iter_{it:03d}.pt')
            save_e2e_checkpoint(cur_snap, model, epoch=it)

            # ---- 3. Held-Out Duplicate Eval Gate ----
            t_ev0 = time.time()
            eval_cur_tbl = run_heldout_eval_table(
                cand_kind='route3',
                ckpt_path=cur_snap,
                eval_seeds=args.eval_seeds,
                seed_start=args.eval_seed_start,
                resp_mode=args.resp_mode,
                aux_guard_beta=args.eval_aux_guard_beta,
                n_workers=args.workers,
                device=args.device,
            )
            vs_init = summarize_paired_eval(eval_cur_tbl, eval_init_tbl)
            vs_v2dp = summarize_paired_eval(eval_cur_tbl, eval_v2dp_tbl)
            dt_ev = time.time() - t_ev0
            dt_iter = time.time() - t_iter

            is_best = vs_init['score_diff'] > best_eval_vs_init
            if is_best:
                best_eval_vs_init = vs_init['score_diff']
                best_iter = it
                save_e2e_checkpoint(
                    out_ckpt,
                    model,
                    epoch=it,
                    metrics={
                        'train_delta_S': train_delta_s,
                        'update': upd,
                        'eval_vs_init': vs_init,
                        'eval_vs_v2dp': vs_v2dp,
                    },
                    extra={
                        'mode': args.mode,
                        'init_ckpt': init_ckpt,
                        'resp_mode': args.resp_mode,
                        'kl_coef': args.kl_coef,
                        'temp': args.temp,
                        'param_l2_from_init': param_delta,
                    },
                )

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
                'is_best': is_best,
            }
            history.append(rec)

            star = ' *BEST*' if is_best else ''
            extra_stat = (
                f'div={rollout_info["n_diverged"]}/{rollout_info["n_pairs"]} '
                f'ppo={upd["l_ppo"]:+.4f} clip={upd["clip_frac"]:.2f}'
                if args.mode == 'dup_ppo'
                else f'ce={upd["l_pol"]:.4f} top1={upd["teacher_top1"]:.3f}'
            )
            print(
                f'Iter {it:02d}/{args.iters:02d} ({dt_iter:5.1f}s: roll={dt_roll:.1f}s upd={dt_upd:.1f}s ev={dt_ev:.1f}s) | '
                f'steps={upd["n_steps"]:5d} dS={train_delta_s:+.3f} {extra_stat} '
                f'KL={upd["kl_to_ref"]:.4f} H={upd["entropy"]:.4f} '
                f'aux(r/w/d/v)={upd["l_ron"]:.3f}/{upd["l_waits"]:.3f}/{upd["l_dmk"]:.3f}/{upd["l_val"]:.3f} '
                f'dW={param_delta:.4f} | '
                f'vs_init={_fmt_diff(vs_init["score_diff"], vs_init["ci95"])} '
                f'vs_v2dp={_fmt_diff(vs_v2dp["score_diff"], vs_v2dp["ci95"])}{star}',
                flush=True,
            )

    total_time = time.time() - t_global

    # Print full iteration summary table
    print('\n' + '=' * 92)
    print(
        f'{"iter":>4s} | {"train_delta_S":>13s} | {"kl_to_ref":>9s} | {"entropy":>8s} | '
        f'{"eval_vs_init":>15s} | {"eval_vs_v2dp":>15s} | {"elapsed_s":>9s}'
    )
    print('-' * 92)
    for r in history:
        vi = r['eval_vs_init']
        vd = r['eval_vs_v2dp']
        mark = '*' if r['is_best'] else ' '
        print(
            f'{r["iter"]:3d}{mark} | {r["train_delta_S"]:+13.4f} | {r["kl_to_ref"]:9.5f} | '
            f'{r["entropy"]:8.4f} | {_fmt_diff(vi["score_diff"], vi["ci95"]):>15s} | '
            f'{_fmt_diff(vd["score_diff"], vd["ci95"]):>15s} | {r["elapsed_s"]:9.1f}'
        )
    print('=' * 92)
    print(
        f'[RL-Route3 Done] Best iter={best_iter} (eval_vs_init={best_eval_vs_init:+.4f}) '
        f'| total={total_time:.1f}s -> {out_ckpt}',
        flush=True,
    )

    summary = {
        'mode': args.mode,
        'init_ckpt': init_ckpt,
        'out_ckpt': out_ckpt,
        'n_params': n_params,
        'init_vs_v2dp': init_vs_v2dp,
        'best_iter': best_iter,
        'best_eval_vs_init': best_eval_vs_init,
        'total_time_s': total_time,
        'args': vars(args),
        'history': history,
    }
    metrics_path = os.path.splitext(out_ckpt)[0] + '_metrics.json'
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
        description='Self-Play RL (Duplicate-Paired PPO) & Expert Iteration starting from Route 3 SuitIsolatedTileNet.'
    )
    p.add_argument('--mode', type=str, default='dup_ppo', choices=['dup_ppo', 'exiter'])
    p.add_argument('--init-ckpt', type=str, default='output/ml_v2/models/route3/e2e_aux.pt')
    p.add_argument('--out-ckpt', type=str, default='output/ml_v2/models/route3/e2e_rl_ppo.pt')
    p.add_argument('--iters', type=int, default=5)
    p.add_argument('--pairs-per-iter', type=int, default=400)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--lr', type=float, default=1.5e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--kl-coef', type=float, default=0.15)
    p.add_argument('--ent-coef', type=float, default=0.005)
    p.add_argument('--clip-eps', type=float, default=0.15)
    p.add_argument('--ppo-epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--temp', type=float, default=0.55)
    p.add_argument('--eps-explore', type=float, default=0.0,
                   help='Optional probability of sampling uniformly among close top-3 logits.')
    p.add_argument('--close-logit-gap', type=float, default=2.0)
    p.add_argument('--resp-mode', type=str, default='v2dp_resp', choices=['v2dp_resp', 'simple'])
    p.add_argument('--pair-baseline', type=str, default='ref', choices=['ref', 'prev', 'v2dp'],
                   help='Paired Game B baseline for dup_ppo mode.')
    p.add_argument('--w-ron', type=float, default=0.3)
    p.add_argument('--w-waits', type=float, default=0.1)
    p.add_argument('--w-dmk', type=float, default=0.1)
    p.add_argument('--w-val', type=float, default=0.3)
    p.add_argument('--no-suit-aug', action='store_true',
                   help='Disable 6x exact suit-permutation augmentation.')
    p.add_argument('--eval-seeds', type=int, default=150)
    p.add_argument('--eval-seed-start', type=int, default=750000)
    p.add_argument('--eval-aux-guard-beta', type=float, default=0.0)
    p.add_argument('--train-seed-start', type=int, default=500000)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default='cpu')

    # Mode 2 (exiter) options
    p.add_argument('--teacher', type=str, default='v2dp',
                   help="Teacher for exiter mode: 'c_2ply', 'pimc', 'r1xgb', 'v2dp', or 'module:ClassName'.")
    p.add_argument('--exiter-epochs', type=int, default=3)
    p.add_argument('--exiter-games-per-iter', type=int, default=0,
                   help='Games per iter in exiter mode (0 -> use --pairs-per-iter).')
    p.add_argument('--soft-target-alpha', type=float, default=0.0,
                   help='Blend weight for teacher soft action distribution when exposed (0=hard CE).')
    p.add_argument('--q-margin-weight', type=float, default=0.5,
                   help='Sample weight multiplier for teacher Q-margin when exposed.')
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_rl_selfplay(args)


if __name__ == '__main__':
    main()
