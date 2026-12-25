# -*- coding: utf-8 -*-
"""Route 3 End-to-End Neural Policy Agent (`V2Route3E2EAgent`) for `jinbei_v2`.

Discard decisions are made 100% by `V2ObservableTracker` + `SuitIsolatedTileNet`
(ZERO C-core DP used for discards!).

Supports:
  - Inference modes:
      * `aux_guard_beta=0.0` : Pure E2E Policy (`argmax` over legal `policy_logits`)
      * `aux_guard_beta>0.0` : E2E Policy + Self-Aux Defense Guard:
          `log_softmax(policy_logits) - aux_guard_beta * sigmoid(aux_ron_logits) * any_locked`,
          while strictly respecting `post_lock_safe` == 0.0 ron risk!
  - Discrete response modes (`respond_peng`, `respond_gang`, `choose_self_gang`, `declare_tenpai`):
      * `resp_mode='simple'`    : Pure lightweight neural/rule responses (zero DP).
      * `resp_mode='v2dp_resp'` : Ablation mode — pure NN for ALL discards +
                                  `V2ScoreDPAgent`'s response logic for peng/gang/tenpai.

Thread safety & performance:
  - Process-level model cache (`_MODEL_CACHE`) avoids reloading weights per game.
  - Forces `torch.set_num_threads(1)` during inference to avoid CPU contention
    under multiprocess Duplicate benchmarks.
  - Lazy/safe PyTorch import so Python runtimes without torch can safely import
    this module unless `V2Route3E2EAgent` is actually instantiated.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import agent
from algo.eval import fast_core
from algo.ml.features import V2ObservableTracker, extract_e2e_features
from algo.ml.route3_models import SuitIsolatedTileNet, load_e2e_checkpoint
from rules.presets import JINBEI_V2
from rules.ruleset import RuleSet, meld_counts_from_melds, resolve_ruleset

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

# Process-local checkpoint cache: (abs_path, device) -> SuitIsolatedTileNet
_MODEL_CACHE: Dict[Tuple[str, str], Any] = {}
_THREADS_CONFIGURED: bool = False


def _ensure_single_thread() -> None:
    global _THREADS_CONFIGURED
    if _HAS_TORCH and not _THREADS_CONFIGURED:
        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        _THREADS_CONFIGURED = True


def _get_cached_model(model_path: str, device: str = 'cpu') -> SuitIsolatedTileNet:
    if not _HAS_TORCH:
        raise ImportError(
            'PyTorch is required to instantiate V2Route3E2EAgent. '
            'Run with `/opt/homebrew/bin/python3.13` or install torch.'
        )
    _ensure_single_thread()
    key = (os.path.abspath(model_path), str(device))
    model = _MODEL_CACHE.get(key)
    if model is None:
        model, _meta = load_e2e_checkpoint(key[0], device=device)
        model.eval()
        _MODEL_CACHE[key] = model
    return model


def clear_route3_model_cache() -> None:
    """Clear the process-local Route 3 model cache."""
    _MODEL_CACHE.clear()


class V2Route3E2EAgent(agent.Agent):
    """Purely observable End-to-End Neural Policy Agent for `jinbei_v2`."""

    def __init__(
        self,
        name: str = 'V2Route3E2E',
        model_path: Optional[str] = None,
        *,
        model: Optional[Any] = None,
        aux_guard_beta: float = 0.0,
        resp_mode: str = 'simple',
        peng_value_margin: float = 0.35,
        buhang_ron_thresh: float = 0.08,
        device: str = 'cpu',
        verbose: bool = False,
    ) -> None:
        if not _HAS_TORCH:
            raise ImportError(
                'PyTorch is required to instantiate V2Route3E2EAgent. '
                'Run with `/opt/homebrew/bin/python3.13` or install torch.'
            )
        if resp_mode not in ('simple', 'v2dp_resp'):
            raise ValueError(f"resp_mode must be 'simple' or 'v2dp_resp', got {resp_mode!r}")

        super().__init__(name=name, verbose=verbose)
        _ensure_single_thread()

        self.device: str = str(device)
        self.model_path: Optional[str] = model_path
        if model is not None:
            self.model = model.to(self.device)
            self.model.eval()
        elif model_path is not None:
            self.model = _get_cached_model(model_path, device=self.device)
        else:
            raise ValueError('Either `model_path` or `model` must be provided.')

        self.aux_guard_beta: float = float(aux_guard_beta)
        self.resp_mode: str = resp_mode
        self.peng_value_margin: float = float(peng_value_margin)
        self.buhang_ron_thresh: float = float(buhang_ron_thresh)
        self._last_v14: Optional[float] = None

        self.ruleset: RuleSet = resolve_ruleset(JINBEI_V2)
        self.tracker = V2ObservableTracker(self_name=name, ruleset=self.ruleset)

        self._v2dp = None
        if self.resp_mode == 'v2dp_resp':
            from algo.agents.v2_rule_agent import V2ScoreDPAgent

            self._v2dp = V2ScoreDPAgent(name=name, verbose=False)
            self._v2dp.on_rules(self.ruleset)

    # ------------------------------------------------------------------
    # Engine lifecycle hooks
    # ------------------------------------------------------------------

    def on_rules(self, ruleset) -> None:
        self.ruleset = resolve_ruleset(ruleset)
        self.tracker.on_rules(self.ruleset)
        if self._v2dp is not None:
            self._v2dp.on_rules(self.ruleset)

    def init_tiles(self, l) -> None:
        super().init_tiles(list(l))
        self.tracker.reset(cur=self.cur)
        self._last_v14 = None
        if self._v2dp is not None:
            self._v2dp.init_tiles(list(l))

    def add(self, t):
        res = super().add(t)
        self.tracker.on_add(t, cur_after=self.cur)
        if self._v2dp is not None:
            self._v2dp.add(t)
        return res

    def handle_msg(self, msg):
        self.tracker.on_msg(msg, own_melds=self.melds, cur_now=self.cur)
        if self._v2dp is not None:
            if msg.type == 'meld' and msg.sender == self.name:
                self._v2dp.cur = list(self.cur)
                self._v2dp.melds = list(self.melds)
            self._v2dp.handle_msg(msg)
        return agent.Message(self.name, 'no_op', None)

    # ------------------------------------------------------------------
    # Neural inference helpers
    # ------------------------------------------------------------------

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

    def _forward_state(
        self,
        cur_tiles: Sequence[int],
        melds: Sequence[Tuple[str, int]],
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        """Extract purely observable E2E features and run single-sample NN forward."""
        own_hand_c34 = self.tracker.own_hand_c34(cur_tiles)
        own_melds_c34 = self.tracker.own_melds_c34(melds)
        legal_mask = np.array([1 if c > 0 else 0 for c in own_hand_c34], dtype=np.uint8)
        planes, glob_vec = extract_e2e_features(
            self.tracker, own_hand_c34, own_melds_c34, legal_mask
        )

        with torch.inference_mode():
            t_planes = torch.from_numpy(planes).unsqueeze(0).to(self.device)
            t_glob = torch.from_numpy(glob_vec).unsqueeze(0).to(self.device)
            out = self.model(t_planes, t_glob)
        return out, legal_mask

    # ------------------------------------------------------------------
    # Pure NN discard selection (ZERO DP)
    # ------------------------------------------------------------------

    def next(self) -> int:
        assert len(self.cur) >= 1
        self.tracker.sync_own_state(self.cur, self.melds)

        out, legal_mask = self._forward_state(self.cur, self.melds)
        self._last_v14 = float(out['aux_value'][0].item())
        policy_logits = out['policy_logits'][0]  # [34]
        legal_bool = torch.from_numpy(legal_mask > 0).to(policy_logits.device)
        masked_logits = policy_logits.masked_fill(~legal_bool, float('-inf'))

        locked_opps = self.tracker.locked_opps
        if self.aux_guard_beta > 0.0 and locked_opps:
            log_probs = F.log_softmax(masked_logits, dim=-1)
            p_ron = torch.sigmoid(out['aux_ron_logits'][0]).clone()
            all_safe_mask = self._all_post_lock_safe_mask()
            if all_safe_mask:
                for t in range(34):
                    if (all_safe_mask >> t) & 1:
                        p_ron[t] = 0.0
            scores = log_probs - self.aux_guard_beta * p_ron
            chosen_idx = int(torch.argmax(scores).item())
        else:
            chosen_idx = int(torch.argmax(masked_logits).item())

        chosen_tile = _I2T[chosen_idx]
        if chosen_tile not in self.cur:  # Defensive fallback (should never trigger)
            chosen_tile = self.cur[0]

        self.cur.remove(chosen_tile)
        self.tracker.on_self_discard(chosen_tile, cur_after=self.cur)

        if self._v2dp is not None:
            self._v2dp._cached_next = None
            self._v2dp.cur = list(self.cur) + [chosen_tile]
            self._v2dp.melds = list(self.melds)
            self._v2dp._record_self_discard(chosen_tile)

        return chosen_tile

    # ------------------------------------------------------------------
    # Discrete non-discard actions
    # ------------------------------------------------------------------

    def _sync_v2dp_for_response(self) -> None:
        self._v2dp.cur = list(self.cur)
        self._v2dp.melds = list(self.melds)
        self._v2dp._cached_next = None

    def declare_tenpai(self, hand, context=None) -> bool:
        self.tracker.sync_own_state(hand, self.melds)
        if self._v2dp is not None:
            self._sync_v2dp_for_response()
            return bool(self._v2dp.declare_tenpai(hand, context=context))

        # resp_mode == 'simple': declare tenpai iff live waits > 0
        waits = self.ruleset.legal_waits(
            hand, meld_counts_from_melds(self.melds), len(self.melds)
        )
        if not waits:
            return False
        vis = self.tracker.visible_counts(hand)
        live_copies = sum(max(0, 4 - vis[_T2I[w]]) for w in waits)
        if live_copies > 0:
            return True
        if self.ruleset.config.draw_noten_penalty and self.tracker.wall_rem <= 4:
            return True
        return False

    def choose_self_gang(self, candidates, context=None):
        if not candidates:
            return None
        self.tracker.sync_own_state(self.cur, self.melds)
        if self._v2dp is not None:
            self._sync_v2dp_for_response()
            choice = self._v2dp.choose_self_gang(candidates, context=context)
            self._v2dp._cached_next = None
            return choice

        # resp_mode == 'simple': prefer safe ankan (+6), then safe buhang (+3)
        cfg = self.tracker.cfg
        locked = self.tracker.locked_opps
        all_safe_mask = self._all_post_lock_safe_mask()
        cached_ron_probs = None

        # 1. Ankan first (+6 in jinbei_v2; chankan-immune when allow_chankan_ankan=False)
        for gtype, tile_val in candidates:
            if gtype != 'ankan':
                continue
            t_idx = _T2I[tile_val]
            if (not cfg.allow_chankan_ankan) or (not locked) or ((all_safe_mask >> t_idx) & 1):
                return (gtype, tile_val)

        # 2. Buhang (+3 in jinbei_v2; honor buhang always 0 chankan risk)
        for gtype, tile_val in candidates:
            if gtype != 'buhang':
                continue
            t_idx = _T2I[tile_val]
            if (
                t_idx >= 27
                or (not cfg.allow_chankan_buhang)
                or (not locked)
                or ((all_safe_mask >> t_idx) & 1)
            ):
                return (gtype, tile_val)
            if cached_ron_probs is None:
                out, _ = self._forward_state(self.cur, self.melds)
                cached_ron_probs = torch.sigmoid(out['aux_ron_logits'][0]).cpu().numpy()
            if float(cached_ron_probs[t_idx]) < self.buhang_ron_thresh:
                return (gtype, tile_val)

        return None

    def respond_gang(self, tile_val, context=None) -> bool:
        self.tracker.flush_self_discard_safe()
        self.tracker.sync_own_state(self.cur, self.melds)
        if self._v2dp is not None:
            self._sync_v2dp_for_response()
            return bool(self._v2dp.respond_gang(tile_val, context=context))

        if not self._can_gang(tile_val):
            return False
        if self.ruleset.config.forbid_gang_on_empty_wall and self.tracker.wall_rem <= 0:
            return False

        # Safe +3 daiminkan when no opponent is locked
        if not self.tracker.locked_opps:
            return True

        # Against locked opponents, only daiminkan if a post-lock safe discard remains
        all_safe_mask = self._all_post_lock_safe_mask()
        if not all_safe_mask:
            return False
        rem_hand = list(self.cur)
        for _ in range(3):
            rem_hand.remove(tile_val)
        return any(((all_safe_mask >> _T2I[t]) & 1) for t in rem_hand)

    def respond_peng(self, tile_val, context=None) -> bool:
        self.tracker.flush_self_discard_safe()
        self.tracker.sync_own_state(self.cur, self.melds)
        if self._v2dp is not None:
            self._sync_v2dp_for_response()
            return bool(self._v2dp.respond_peng(tile_val, context=context))

        if not self._can_peng(tile_val):
            return False

        cur_after = list(self.cur)
        cur_after.remove(tile_val)
        cur_after.remove(tile_val)
        melds_after = list(self.melds) + [('peng', tile_val)]
        locked = self.tracker.locked_opps
        all_safe_mask = self._all_post_lock_safe_mask()

        # 1. Always peng if it enters live tenpai immediately (with a safe discard if opps locked)
        if self.ruleset.config.tenpai_after_meld:
            own_mc_after = meld_counts_from_melds(melds_after)
            n_melds_after = len(melds_after)
            vis_base = self.tracker.visible_counts(self.cur)
            t_idx = _T2I[tile_val]
            vis_base[t_idx] = min(4, vis_base[t_idx] + 1)
            for d in set(cur_after):
                if locked and not ((all_safe_mask >> _T2I[d]) & 1):
                    continue
                hand13 = list(cur_after)
                hand13.remove(d)
                waits = self.ruleset.legal_waits(hand13, own_mc_after, n_melds_after)
                if waits and any(vis_base[_T2I[w]] < 4 for w in waits):
                    return True

        # 2. Do not sacrifice folding flexibility against locked opponents for non-tenpai peng
        if locked:
            return False

        # 3. Neural aux_value comparison: in-distribution post-peng state (3*(4-m')+2 tiles)
        #    vs last in-distribution pre-discard state value `_last_v14` (avoids 13-tile OOD shift!)
        out_peng, _ = self._forward_state(cur_after, melds_after)
        v_peng = float(out_peng['aux_value'][0].item())
        v_pass = self._last_v14 if self._last_v14 is not None else 0.0
        return (v_peng - v_pass) > self.peng_value_margin
