# -*- coding: utf-8 -*-
"""True 100% Full-Action Pure End-to-End Neural Agent (`V2FullActionNNAgent`).

ZERO C-core DP, ZERO `V2ScoreDPAgent`, ZERO heuristic overrides anywhere!
ALL 4 decision types in `jinbei_v2` are made solely by:
  - `V2ObservableTracker` (100% purely observable game-state tracking)
  - `SuitIsolatedFullActionNet` (unified 102-way self-turn + binary response network)

Engine call-order alignment (`driver/engine.py`):
  1. On a turn with legal self-gang candidates (`ankan` / `buhang`), the engine calls
     `choose_self_gang(candidates, context)`. We run ONE forward pass over the
     unified 102-way `self_action_logits` (`0..33` discard, `34..67` ankan,
     `68..101` buhang). If the chosen action is a discard (`0..33`), we cache
     `_cached_discard` and return `None`; the engine immediately calls `next()` on
     the exact same hand, consuming `_cached_discard` with ZERO duplicate forward pass.
  2. `respond_peng(tile_val, context)` -> `decision_kind='peng'`, `target_tile_idx`
  3. `respond_gang(tile_val, context)` -> `decision_kind='daiminkan'`, `target_tile_idx`
  4. `declare_tenpai(hand, context)`   -> `decision_kind='tenpai'`, `last_discarded_idx`

Supports:
  - Optional `aux_guard_beta` (default `2.0`) subtracting
    `aux_guard_beta * sigmoid(aux_ron_logits[t])` from `log_softmax` of discard
    actions `0..33` when opponents are locked (strictly forcing `post_lock_safe`
    tiles to `0.0` ron risk).
  - Stochastic exploration (`temperature > 0.0`) with deterministic `seed` / `rng`.
  - Trajectory recording callback (`trajectory_callback`) for RL self-play.
  - Process-local model cache keyed by `(abs_path, device)` and
    `torch.set_num_threads(1)` when `device == 'cpu'`.
  - Safe lazy PyTorch import so Python runtimes without `torch` never crash on import.
"""

from __future__ import annotations

import os
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import agent
from algo.eval import fast_core
from algo.ml.features import V2ObservableTracker
from algo.ml.full_action_models import (
    FA_SELF_ACTION_DIM,
    SuitIsolatedFullActionNet,
    extract_full_action_features,
    load_full_action_checkpoint,
)
from rules.presets import JINBEI_V2
from rules.ruleset import RuleSet, resolve_ruleset

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

_T2I = fast_core.TILE_TO_IDX
_I2T = fast_core.IDX_TO_TILE

# Process-local model cache keyed by (abs_path, device_str)
_FA_MODEL_CACHE: Dict[Tuple[str, str], Any] = {}
_CPU_THREADS_CONFIGURED: bool = False


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            'PyTorch is required to instantiate V2FullActionNNAgent. '
            'Run with `/opt/homebrew/bin/python3.13` or install torch.'
        )


def _configure_cpu_threads_if_needed(device: str) -> None:
    global _CPU_THREADS_CONFIGURED
    if _HAS_TORCH and str(device) == 'cpu' and not _CPU_THREADS_CONFIGURED:
        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        _CPU_THREADS_CONFIGURED = True


def _get_cached_fa_model(model_path: str, device: str = 'cpu') -> SuitIsolatedFullActionNet:
    _require_torch()
    dev = str(device)
    _configure_cpu_threads_if_needed(dev)
    key = (os.path.abspath(model_path), dev)
    model = _FA_MODEL_CACHE.get(key)
    if model is None:
        model, _meta = load_full_action_checkpoint(key[0], device=dev)
        model.eval()
        _FA_MODEL_CACHE[key] = model
    return model


def clear_full_action_model_cache() -> None:
    """Clear the process-local Full-Action model cache."""
    _FA_MODEL_CACHE.clear()


class V2FullActionNNAgent(agent.Agent):
    """100% Pure End-to-End Full-Action Neural Agent (ZERO C-core DP anywhere)."""

    def __init__(
        self,
        name: str = 'V2FullActionNN',
        model_path: Optional[str] = None,
        *,
        model: Optional[Any] = None,
        aux_guard_beta: float = 2.0,
        temperature: float = 0.0,
        rng: Optional[random.Random] = None,
        seed: Optional[int] = None,
        trajectory_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        device: str = 'cpu',
        verbose: bool = False,
    ) -> None:
        _require_torch()
        super().__init__(name=name, verbose=verbose)

        self.device: str = str(device)
        _configure_cpu_threads_if_needed(self.device)
        self.model_path: Optional[str] = model_path

        if model is not None:
            self.model = model.to(self.device)
            self.model.eval()
        elif model_path is not None:
            self.model = _get_cached_fa_model(model_path, device=self.device)
        else:
            raise ValueError('Either `model_path` or `model` must be provided.')

        self.aux_guard_beta: float = float(aux_guard_beta)
        self.temperature: float = float(temperature)
        self._rng: random.Random = (
            rng if rng is not None else random.Random(0 if seed is None else int(seed))
        )
        self.trajectory_callback = trajectory_callback

        self.ruleset: RuleSet = resolve_ruleset(JINBEI_V2)
        self.tracker = V2ObservableTracker(self_name=name, ruleset=self.ruleset)

        # Single-forward-pass cache from choose_self_gang() -> next()
        self._cached_discard: Optional[int] = None
        self._cached_turn_sig: Optional[Tuple[Tuple[int, ...], int, int, int]] = None
        self._last_discarded_idx: int = -1

        # Lightweight counters for diagnostics / testing
        self.n_forward_passes: int = 0
        self.n_cache_hits: int = 0

    # ------------------------------------------------------------------
    # Engine lifecycle hooks
    # ------------------------------------------------------------------

    def on_rules(self, ruleset) -> None:
        self.ruleset = resolve_ruleset(ruleset)
        self.tracker.on_rules(self.ruleset)

    def set_players_order(self, players_order: Sequence[str]) -> None:
        self.tracker.set_players_order(players_order)

    def init_tiles(self, l) -> None:
        super().init_tiles(list(l))
        self.tracker.reset(cur=self.cur)
        self._cached_discard = None
        self._cached_turn_sig = None
        self._last_discarded_idx = -1

    def add(self, t):
        res = super().add(t)
        self.tracker.on_add(t, cur_after=self.cur)
        self._cached_discard = None
        self._cached_turn_sig = None
        return res

    def handle_msg(self, msg):
        self.tracker.on_msg(msg, own_melds=self.melds, cur_now=self.cur)
        self._cached_discard = None
        self._cached_turn_sig = None
        return agent.Message(self.name, 'no_op', None)

    # ------------------------------------------------------------------
    # Purely observable NN forward & sampling helpers
    # ------------------------------------------------------------------

    def _turn_signature(self) -> Tuple[Tuple[int, ...], int, int, int]:
        return (
            tuple(sorted(self.cur)),
            self.tracker.wall_rem,
            len(self.melds),
            self.tracker.turn_idx,
        )

    def _all_post_lock_safe_mask(self) -> int:
        """Return 34-bit mask of tiles guaranteed 0-ron-risk against ALL locked opps."""
        locked = self.tracker.locked_opps
        if not locked:
            return 0
        cfg = self.tracker.cfg
        if not (cfg.auto_ron and cfg.tenpai_gang_mode == 'none'):
            return 0
        mask = (1 << 34) - 1
        for opp_name in locked:
            mask &= self.tracker.get_opp(opp_name).post_lock_safe_mask
        return mask

    def _forward_full_action(
        self,
        cur_tiles: Sequence[int],
        melds: Sequence[Tuple[str, int]],
        *,
        decision_kind: str,
        target_tile_idx: int = -1,
        ankan_mask_34: Optional[Sequence[int]] = None,
        buhang_mask_34: Optional[Sequence[int]] = None,
    ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        own_hand_c34 = self.tracker.own_hand_c34(cur_tiles)
        own_melds_c34 = self.tracker.own_melds_c34(melds)
        planes, glob_vec = extract_full_action_features(
            self.tracker,
            own_hand_c34,
            own_melds_c34,
            decision_kind=decision_kind,
            target_tile_idx=target_tile_idx,
            ankan_mask_34=ankan_mask_34,
            buhang_mask_34=buhang_mask_34,
        )
        with torch.inference_mode():
            t_planes = torch.from_numpy(planes).unsqueeze(0).to(self.device)
            t_glob = torch.from_numpy(glob_vec).unsqueeze(0).to(self.device)
            out = self.model(t_planes, t_glob)
        self.n_forward_passes += 1
        return out, planes, glob_vec

    def _sample_from_scores(self, scores_1d: Any) -> Tuple[int, float]:
        """Select action index & log_prob from 1D masked scores (`-inf` on illegal)."""
        if self.temperature > 0.0:
            scaled = scores_1d / self.temperature
            log_probs = F.log_softmax(scaled, dim=-1)
            probs = torch.exp(log_probs).detach().cpu().numpy().astype(np.float64)
            # Strictly mask any numerical dust on -inf entries and renormalize
            finite_mask = np.isfinite(scores_1d.detach().cpu().numpy())
            probs = np.where(finite_mask, probs, 0.0)
            p_sum = float(probs.sum())
            if p_sum > 0.0:
                probs /= p_sum
                r = self._rng.random()
                cdf = 0.0
                chosen = int(np.argmax(probs))
                for idx in np.flatnonzero(finite_mask):
                    cdf += float(probs[idx])
                    if r <= cdf:
                        chosen = int(idx)
                        break
            else:
                chosen = int(torch.argmax(scores_1d).item())
            return chosen, float(log_probs[chosen].item())

        log_probs = F.log_softmax(scores_1d, dim=-1)
        chosen = int(torch.argmax(scores_1d).item())
        return chosen, float(log_probs[chosen].item())

    # ------------------------------------------------------------------
    # Unified Self-Turn Decision (`choose_self_gang` + `next`)
    # ------------------------------------------------------------------

    def _decide_self_turn(
        self,
        candidates: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> int:
        """Run ONE forward pass over all 102 self-turn actions and return chosen `0..101`."""
        self.tracker.sync_own_state(self.cur, self.melds)
        own_hand_c34 = self.tracker.own_hand_c34(self.cur)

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

        out, planes, glob_vec = self._forward_full_action(
            self.cur,
            self.melds,
            decision_kind='self_turn',
            target_tile_idx=-1,
            ankan_mask_34=ankan_mask if candidates else None,
            buhang_mask_34=buhang_mask if candidates else None,
        )

        logits_102 = out['self_action_logits'][0]  # [102]
        legal_bool = torch.from_numpy(legal_mask_102 > 0).to(logits_102.device)
        masked_logits = logits_102.masked_fill(~legal_bool, float('-inf'))

        locked_opps = self.tracker.locked_opps
        if self.aux_guard_beta > 0.0 and locked_opps:
            scores = F.log_softmax(masked_logits, dim=-1).clone()
            p_ron = torch.sigmoid(out['aux_ron_logits'][0]).clone()
            all_safe_mask = self._all_post_lock_safe_mask()
            if all_safe_mask:
                for t in range(34):
                    if (all_safe_mask >> t) & 1:
                        p_ron[t] = 0.0
            disc_legal = legal_bool[:34]
            scores[:34] = torch.where(
                disc_legal,
                scores[:34] - self.aux_guard_beta * p_ron,
                scores[:34],
            )
        else:
            scores = masked_logits

        chosen_a, chosen_log_prob = self._sample_from_scores(scores)

        # Defensive legality guard (should never trigger)
        if legal_mask_102[chosen_a] == 0:
            legal_idxs = np.flatnonzero(legal_mask_102)
            chosen_a = int(legal_idxs[0])

        if self.trajectory_callback is not None:
            self.trajectory_callback({
                'decision_kind': 'self_turn',
                'tile_planes': planes,
                'glob_vec': glob_vec,
                'legal_mask_102': legal_mask_102,
                'action': int(chosen_a),
                'log_prob': float(chosen_log_prob),
                'value': float(out['aux_value'][0].item()),
                'sunk_gang_score': int(self.tracker.own_gang_score),
                'has_locked': 1 if locked_opps else 0,
                'has_self_gang': 1 if candidates else 0,
            })

        return chosen_a

    def choose_self_gang(self, candidates, context=None):
        self._cached_discard = None
        self._cached_turn_sig = None
        if not candidates:
            return None

        chosen_a = self._decide_self_turn(candidates=candidates)
        if 34 <= chosen_a < 68:
            choice = ('ankan', _I2T[chosen_a - 34])
            if choice in candidates:
                return choice
        elif 68 <= chosen_a < 102:
            choice = ('buhang', _I2T[chosen_a - 68])
            if choice in candidates:
                return choice

        # Discard chosen -> cache for immediate next() call (ZERO duplicate forward pass!)
        disc_idx = chosen_a if (0 <= chosen_a < 34) else _T2I[self.cur[0]]
        self._cached_discard = _I2T[disc_idx]
        self._cached_turn_sig = self._turn_signature()
        return None

    def next(self) -> int:
        assert len(self.cur) >= 1
        self.tracker.sync_own_state(self.cur, self.melds)

        chosen_tile: Optional[int] = None
        if (
            self._cached_discard is not None
            and self._cached_turn_sig == self._turn_signature()
            and self._cached_discard in self.cur
        ):
            chosen_tile = self._cached_discard
            self.n_cache_hits += 1
        self._cached_discard = None
        self._cached_turn_sig = None

        if chosen_tile is None:
            chosen_a = self._decide_self_turn(candidates=None)
            chosen_tile = _I2T[chosen_a] if (0 <= chosen_a < 34) else self.cur[0]
            if chosen_tile not in self.cur:
                chosen_tile = self.cur[0]

        self.cur.remove(chosen_tile)
        self._last_discarded_idx = _T2I[chosen_tile]
        self.tracker.on_self_discard(chosen_tile, cur_after=self.cur)
        return chosen_tile

    # ------------------------------------------------------------------
    # Pure NN Binary Responses (`respond_peng`, `respond_gang`, `declare_tenpai`)
    # ------------------------------------------------------------------

    def _decide_binary_response(
        self,
        *,
        decision_kind: str,
        head_key: str,
        target_tile_idx: int,
        hand_override: Optional[Sequence[int]] = None,
    ) -> bool:
        cur_src = self.cur if hand_override is None else hand_override
        out, planes, glob_vec = self._forward_full_action(
            cur_src,
            self.melds,
            decision_kind=decision_kind,
            target_tile_idx=target_tile_idx,
        )
        logits_2 = out[head_key][0]  # [2]
        chosen_bin, chosen_log_prob = self._sample_from_scores(logits_2)

        if self.trajectory_callback is not None:
            self.trajectory_callback({
                'decision_kind': decision_kind,
                'tile_planes': planes,
                'glob_vec': glob_vec,
                'action': int(chosen_bin),
                'log_prob': float(chosen_log_prob),
                'value': float(out['aux_value'][0].item()),
                'sunk_gang_score': int(self.tracker.own_gang_score),
                'has_locked': 1 if self.tracker.locked_opps else 0,
                'target_tile_idx': int(target_tile_idx),
            })
        return bool(chosen_bin == 1)

    def respond_peng(self, tile_val, context=None) -> bool:
        self.tracker.flush_self_discard_safe()
        self.tracker.sync_own_state(self.cur, self.melds)
        if not self._can_peng(tile_val):
            return False
        return self._decide_binary_response(
            decision_kind='peng',
            head_key='peng_logits',
            target_tile_idx=_T2I[tile_val],
        )

    def respond_gang(self, tile_val, context=None) -> bool:
        self.tracker.flush_self_discard_safe()
        self.tracker.sync_own_state(self.cur, self.melds)
        if not self._can_gang(tile_val):
            return False
        if self.ruleset.config.forbid_gang_on_empty_wall and self.tracker.wall_rem <= 0:
            return False
        return self._decide_binary_response(
            decision_kind='daiminkan',
            head_key='dmk_logits',
            target_tile_idx=_T2I[tile_val],
        )

    def declare_tenpai(self, hand, context=None) -> bool:
        self.tracker.sync_own_state(hand, self.melds)
        target_idx = self._last_discarded_idx
        if target_idx < 0 and self.tracker.own_discards:
            target_idx = self.tracker.own_discards[-1][0]
        return self._decide_binary_response(
            decision_kind='tenpai',
            head_key='tenpai_logits',
            target_tile_idx=target_idx,
            hand_override=hand,
        )
