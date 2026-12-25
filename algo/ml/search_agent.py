# -*- coding: utf-8 -*-
"""Direction B: Neural-Guided Multi-Step Search Agents for `jinbei_v2`.

Implements two strictly observable (ZERO-CHEATING) multi-step search agents:

1. `V2TwoPlySearchAgent(V2ScoreDPAgent)`:
   - `mode='c_2ply'`  : Ultra-fast C-core 2-Ply Expectimax pruned by `V2ScoreDP`
     (and optional Route 3 `SuitIsolatedTileNet` policy prior / value leaf).
     Expands active next-turn draws `t` -> exact `v2_score_discards_c34` 2nd-ply
     discard `d2` + ankan/buhang quad equity + brick-draw continuation.
   - `mode='nn_2ply'` : Pure-NN Batched 2-Ply Search (ZERO C-core DP on discards!).
     Takes Top-K discards from `SuitIsolatedTileNet` -> selects Top-D active
     draws per discard -> packs all `K * D` next-turn 14-tile states into ONE
     batched forward pass -> averages `aux_value` minus `aux_ron` penalty.

2. `V2BeliefPIMCAgent(V2ScoreDPAgent)`:
   - Neural-guided Belief-Consistent PIMC Rollout Search using Common Random
     Numbers (CRN) across `M` determinized belief worlds simulated to game end
     with `cf_data_gen._simulate_from_snapshot` + `V2FastGreedyAgent`.
   - Locked opponents are sampled constructively using `SuitIsolatedTileNet`'s
     `aux_opp_waits_logits` (or heuristic tile hazards when no NN is loaded)
     while respecting `post_lock_safe_mask` and exact tile conservation.

STRICT NO-CHEATING INVARIANT:
  Every agent in this module inspects ONLY observable state (`self.cur`,
  `self.melds`, `self.used`, `self.opp_discards`, `self.opp_open_melds`,
  `self.locked_opps`, `self.post_lock_safe_mask`, `self.wall_rem`, and
  `V2ObservableTracker`). Real opponent hands and real remaining walls are
  NEVER accessed.

Thread safety & portability:
  - Lazy/safe PyTorch import so Python runtimes without `torch` can safely
    import this module and run pure C-core `c_2ply` / heuristic `pimc`.
  - Forces `torch.set_num_threads(1)` and shares process-local model caching
    with `algo.ml.route3_agent` for multiprocess Duplicate benchmarks.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from algo.agents.v2_rule_agent import (
    V2FastGreedyAgent,
    V2ScoreDPAgent,
    _suit_of_idx,
)
from algo.eval import fast_core
from algo.ml.cf_data_gen import (
    _FAST_GREEDY_DEFAULTS,
    _clone_to_fast_greedy,
    _simulate_from_snapshot,
)
from algo.ml.features import (
    V2ObservableTracker,
    extract_e2e_features,
)
from algo.ml.route3_agent import (
    _ensure_single_thread,
    _get_cached_model,
    clear_route3_model_cache,
)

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


def clear_search_model_cache() -> None:
    """Clear the shared process-local Route 3 model cache."""
    clear_route3_model_cache()


# ---------------------------------------------------------------------------
# Shared observable helpers
# ---------------------------------------------------------------------------


def _deterministic_seed(*parts: int) -> int:
    """Process-independent 64-bit FNV-1a mix for reproducible CRN seeding."""
    h = 1469598103934665603
    for x in parts:
        h ^= (int(x) & 0xFFFFFFFFFFFFFFFF)
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def _load_optional_nn(
    model_path: Optional[str],
    model: Optional[Any],
    device: str,
    *,
    required: bool = False,
    caller_name: str = 'SearchAgent',
) -> Optional[Any]:
    """Load/validate optional `SuitIsolatedTileNet` with single-thread enforcement."""
    if model is None and model_path is None:
        if required:
            raise ValueError(f'{caller_name} requires `model_path` or `model`.')
        return None
    if not _HAS_TORCH:
        raise ImportError(
            f'PyTorch is required for neural features in {caller_name}. '
            'Run with `/opt/homebrew/bin/python3.13` or install torch.'
        )
    _ensure_single_thread()
    if model is not None:
        m = model.to(device)
        m.eval()
        return m
    return _get_cached_model(model_path, device=device)


def _active_draw_indices(
    c13: Sequence[int],
    rem: Sequence[int],
    nt: int,
    own_peng_idxs: Optional[set] = None,
) -> List[int]:
    """Return all unseen tile indices `t` active (connected/matching/buhang) for `c13`."""
    active: List[int] = []
    for t in range(nt):
        if rem[t] <= 0:
            continue
        if c13[t] > 0:
            active.append(t)
            continue
        if own_peng_idxs and (t in own_peng_idxs):
            active.append(t)
            continue
        if t < 27:
            r = t % 9
            lo = t - 2 if r >= 2 else (t - r)
            hi = t + 2 if r <= 6 else (t + (8 - r))
            hit = False
            for nb in range(lo, hi + 1):
                if c13[nb] > 0:
                    hit = True
                    break
            if hit:
                active.append(t)
    return active


def _all_post_lock_safe_mask_from_agent(ag: V2ScoreDPAgent) -> int:
    """Return 34-bit mask of tiles guaranteed 0-ron-risk against ALL locked opps."""
    locked = ag.locked_opps
    if not locked:
        return 0
    cfg = ag.cfg
    if not (cfg.auto_ron and cfg.tenpai_gang_mode == 'none'):
        return 0
    mask = (1 << 34) - 1
    for opp_name in locked:
        mask &= ag.post_lock_safe_mask.get(opp_name, 0)
    return mask


# ---------------------------------------------------------------------------
# Agent 1: V2TwoPlySearchAgent (c_2ply & nn_2ply)
# ---------------------------------------------------------------------------


class V2TwoPlySearchAgent(V2ScoreDPAgent):
    """Ultra-fast Neural-Pruned 2-Ply Expectimax Search Agent for `jinbei_v2`.

    Modes:
      - `mode='c_2ply'`  : C-core 2-Ply Expectimax pruned by `V2ScoreDP` (+ optional
                           Route 3 NN policy prior & optional NN value leaf).
      - `mode='nn_2ply'` : Pure-NN batched 2-ply lookahead using ONLY
                           `SuitIsolatedTileNet` for discards (ZERO C-core DP!).
    """

    def __init__(
        self,
        name: str = 'V2TwoPlySearch',
        mode: str = 'c_2ply',
        model_path: Optional[str] = None,
        *,
        model: Optional[Any] = None,
        top_k: Optional[int] = None,
        close_gap: Optional[float] = None,
        blend_2ply: float = 0.60,
        use_nn_prior: Optional[bool] = None,
        nn_prior_w: float = 0.0,
        nn_value_w: float = 0.0,
        nn_top_draws: int = 8,
        aux_guard_beta: float = 1.5,
        inner_expand_improve: int = 0,
        device: str = 'cpu',
        verbose: bool = False,
        **v2dp_kwargs: Any,
    ) -> None:
        if mode not in ('c_2ply', 'nn_2ply'):
            raise ValueError(f"mode must be 'c_2ply' or 'nn_2ply', got {mode!r}")

        super().__init__(name=name, verbose=verbose, **v2dp_kwargs)
        self.mode: str = mode
        self.device: str = str(device)
        self.model_path: Optional[str] = model_path
        self.model = _load_optional_nn(
            model_path,
            model,
            self.device,
            required=(mode == 'nn_2ply'),
            caller_name='V2TwoPlySearchAgent',
        )

        self.top_k: int = int(top_k) if top_k is not None else (3 if mode == 'nn_2ply' else 4)
        self.close_gap: float = (
            float(close_gap) if close_gap is not None else (2.5 if mode == 'nn_2ply' else 0.40)
        )
        self.blend_2ply: float = float(blend_2ply)
        self.use_nn_prior: bool = (
            bool(use_nn_prior) if use_nn_prior is not None else (self.model is not None)
        )
        self.nn_prior_w: float = float(nn_prior_w)
        self.nn_value_w: float = float(nn_value_w)
        self.nn_top_draws: int = int(nn_top_draws)
        self.aux_guard_beta: float = float(aux_guard_beta)
        self.inner_expand_improve: int = int(inner_expand_improve)

        self.tracker: Optional[V2ObservableTracker] = (
            V2ObservableTracker(self_name=name, ruleset=self.ruleset)
            if self.model is not None
            else None
        )

        # Lightweight diagnostics
        self.total_decisions: int = 0
        self.search_calls: int = 0

    # ------------------------------------------------------------------
    # Engine lifecycle hooks (keep V2ObservableTracker strictly synced)
    # ------------------------------------------------------------------

    def on_rules(self, ruleset) -> None:
        super().on_rules(ruleset)
        if self.tracker is not None:
            self.tracker.on_rules(self.ruleset)

    def init_tiles(self, l) -> None:
        super().init_tiles(list(l))
        if self.tracker is not None:
            self.tracker.reset(cur=self.cur)

    def add(self, t):
        res = super().add(t)
        if self.tracker is not None:
            self.tracker.on_add(t, cur_after=self.cur)
        return res

    def handle_msg(self, msg):
        res = super().handle_msg(msg)
        if self.tracker is not None:
            self.tracker.on_msg(msg, own_melds=self.melds, cur_now=self.cur)
        return res

    def _record_self_discard(self, tile_val) -> None:
        super()._record_self_discard(tile_val)
        if self.tracker is not None:
            self.tracker.on_self_discard(tile_val, cur_after=self.cur)

    # ------------------------------------------------------------------
    # Neural inference helpers (strictly observable)
    # ------------------------------------------------------------------

    def _forward_e2e_single(
        self,
        cur_tiles: Sequence[int],
        melds: Sequence[Tuple[str, int]],
    ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        assert self.tracker is not None and self.model is not None
        self.tracker.sync_own_state(cur_tiles, melds)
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
        return out, legal_mask, planes, glob_vec

    def _estimate_all_tile_ron_risks(
        self,
        c14,
    ) -> Tuple[List[float], List[float], bool]:
        """Precompute per-tile `(e_ron_loss_all[34], p_ron_any_all[34], has_risk)` for 2nd ply."""
        nt = self.n_tiles
        e_ron_all = [0.0] * 34
        p_ron_all = [0.0] * 34
        if not self.enable_defense:
            return e_ron_all, p_ron_all, False
        cfg = self.cfg
        if cfg.mandatory_tenpai and not self.locked_opps:
            return e_ron_all, p_ron_all, False

        vis = [c14[i] + self.used[i] for i in range(34)]
        U = float(max(1, cfg.base_win_unit))
        opp_hazards = []
        for p in self._active_opponents_ccw():
            p_tp, _avg_f, probs, exp_f = self._compute_opp_tile_hazards(
                p, vis, sequence_only=False
            )
            if p_tp <= 0.0:
                continue
            is_lck = p in self.locked_opps
            ybs_mult = 3.0 if (cfg.yibaosan_enabled and is_lck) else 1.0
            opp_hazards.append((probs, exp_f, ybs_mult * U))

        if not opp_hazards:
            return e_ron_all, p_ron_all, False

        for i in range(nt):
            surv = 1.0
            loss = 0.0
            for probs, exp_f, cost_scale in opp_hazards:
                pj = probs[i]
                if pj <= 0.0:
                    continue
                loss += surv * pj * (cost_scale * exp_f[i])
                surv *= (1.0 - pj)
            e_ron_all[i] = loss
            p_ron_all[i] = 1.0 - surv
        return e_ron_all, p_ron_all, True

    # ------------------------------------------------------------------
    # Mode 1: C-core Neural-Pruned 2-Ply Expectimax (`c_2ply`)
    # ------------------------------------------------------------------

    def _evaluate_discard_decision(self):
        # For `nn_2ply`, keep `_evaluate_discard_decision` as pure 1-ply DP so
        # inherited `choose_self_gang` operates apples-to-apples; `next()` runs
        # `_nn_2ply_discard()` directly with ZERO C-core DP!
        if self.mode == 'nn_2ply':
            return super()._evaluate_discard_decision()

        # Bit-for-bit fast path matching `V2ScoreDPAgent` when 2-ply & NN weights are zero
        if self.blend_2ply == 0.0 and self.nn_prior_w == 0.0 and self.nn_value_w == 0.0:
            self.total_decisions += 1
            return super()._evaluate_discard_decision()

        self.total_decisions += 1
        self._sync_own_melds()
        c14 = self._cur_c34()
        om34 = self._own_meld_c34()
        u34 = self._used_c34()
        n_melds = len(self.melds)
        nt = self.n_tiles
        cfg = self.cfg
        P = self._build_v2_params(assume_locked=True)

        out_ev, out_has_wait, out_live_waits, out_p_win = fast_core.v2_score_discards_c34(
            c14, om34, u34, n_melds, self.own_meld_suits_mask, P,
        )

        lib = fast_core._get_lib()
        allow_7p_i = 1 if (cfg.allow_seven_pairs and n_melds == 0) else 0
        disc_sh = [99] * 34
        legal_idxs: List[int] = []
        for i in range(nt):
            if c14[i] <= 0:
                continue
            legal_idxs.append(i)
            c14[i] -= 1
            sh_i = int(lib.fc_shanten(c14, n_melds, allow_7p_i))
            disc_sh[i] = sh_i
            if sh_i == 0 and out_live_waits[i] == 0 and self.wall_rem > 0:
                u34[i] += 1
                stay_ev = fast_core.v2_tenpai_stay_eval13_c34(
                    c14, om34, u34, n_melds, self.own_meld_suits_mask, P,
                )
                u34[i] -= 1
                if stay_ev > out_ev[i]:
                    out_ev[i] = stay_ev
            c14[i] += 1

        e_ron_loss, p_ron_any, e_daiminkan, threat = self._estimate_opp_risks(c14, self.used)
        total_p_tp, weighted_push_cost, locked_avg_f_sum = threat
        U = float(max(1, cfg.base_win_unit))

        ev_push = [-1e18] * 34
        best_push_idx = -1
        best_push_val = -1e18
        second_push_val = -1e18

        for i in legal_idxs:
            ev_win = out_ev[i]
            p_win = out_p_win[i]
            surv = 1.0 - p_ron_any[i]

            future_di = 0.0
            opp_tsumo_save = 0.0
            if self.enable_defense and total_p_tp > 0.0:
                if disc_sh[i] == 0 and out_live_waits[i] > 0:
                    future_di = (1.0 - p_win) * 0.22 * U * locked_avg_f_sum
                else:
                    sh_eff = max(1, disc_sh[i])
                    step_prob = min(0.65, 0.14 * sh_eff * total_p_tp)
                    future_di = (1.0 - p_win) * step_prob * (
                        weighted_push_cost / max(1.0, total_p_tp)
                    )
                opp_tsumo_save = p_win * 0.22 * U * locked_avg_f_sum

            val = surv * (ev_win + opp_tsumo_save - future_di) - e_ron_loss[i] - e_daiminkan[i]
            ev_push[i] = val
            if val > best_push_val + 1e-12 or (
                abs(val - best_push_val) <= 1e-12 and i > best_push_idx
            ):
                second_push_val = best_push_val
                best_push_val = val
                best_push_idx = i
            elif val > second_push_val:
                second_push_val = val

        # Strict Betaori check (exact match to V2ScoreDPAgent)
        chosen_idx = best_push_idx
        chosen_val = best_push_val
        is_betaori = False
        if (
            self.enable_defense
            and self.enable_betaori
            and total_p_tp > 0.25
            and best_push_val < self.betaori_threshold * U
        ):
            min_loss = 1e18
            for i in legal_idxs:
                li = e_ron_loss[i] + 0.5 * e_daiminkan[i]
                if li < min_loss:
                    min_loss = li
            best_fold_idx = -1
            best_fold_score = -1e18
            for i in legal_idxs:
                li = e_ron_loss[i] + 0.5 * e_daiminkan[i]
                if li <= min_loss + 0.02 * U:
                    vis_i = c14[i] + self.used[i]
                    sc = -li * 10.0 + 0.25 * out_ev[i] + 0.005 * vis_i
                    if sc > best_fold_score + 1e-12 or (
                        abs(sc - best_fold_score) <= 1e-12 and i > best_fold_idx
                    ):
                        best_fold_score = sc
                        best_fold_idx = i
            if best_fold_idx >= 0:
                is_betaori = True
                chosen_idx = best_fold_idx
                chosen_val = ev_push[chosen_idx]

        # Fast skip: single legal tile, betaori fold, clear gap, or empty/final wall
        if (
            len(legal_idxs) <= 1
            or is_betaori
            or (best_push_val - second_push_val) > self.close_gap
            or self.wall_rem <= 1
        ):
            return _I2T[chosen_idx], chosen_val, (out_ev, e_ron_loss, p_ron_any, threat)

        # Candidate selection: Top-3 from V2ScoreDP + Top-2 from NN policy (if enabled), capped at top_k
        dp_sorted = sorted(legal_idxs, key=lambda idx: (-ev_push[idx], -idx))
        cands: List[int] = []
        seen_cands = set()

        log_prob_nn: Optional[np.ndarray] = None
        base_planes: Optional[np.ndarray] = None
        base_glob: Optional[np.ndarray] = None

        need_nn = (
            self.model is not None
            and (self.use_nn_prior or self.nn_prior_w != 0.0 or self.nn_value_w != 0.0)
        )
        if need_nn:
            out_nn, legal_mask, base_planes, base_glob = self._forward_e2e_single(
                self.cur, self.melds
            )
            pol = out_nn['policy_logits'][0]
            legal_bool = torch.from_numpy(legal_mask > 0).to(pol.device)
            masked_pol = pol.masked_fill(~legal_bool, float('-inf'))
            log_prob_nn = F.log_softmax(masked_pol, dim=-1).cpu().numpy()

            for idx in dp_sorted[:3]:
                if idx not in seen_cands and len(cands) < self.top_k:
                    seen_cands.add(idx)
                    cands.append(idx)
            if self.use_nn_prior:
                nn_sorted = sorted(legal_idxs, key=lambda idx: (-float(log_prob_nn[idx]), -idx))
                for idx in nn_sorted[:2]:
                    if idx not in seen_cands and len(cands) < self.top_k:
                        seen_cands.add(idx)
                        cands.append(idx)
            for idx in dp_sorted:
                if len(cands) >= self.top_k:
                    break
                if idx not in seen_cands:
                    seen_cands.add(idx)
                    cands.append(idx)
        else:
            cands = dp_sorted[: self.top_k]

        # If all candidates are already live tenpai and no NN prior/value weight, skip expansion
        has_non_tenpai = any(
            not (disc_sh[d] == 0 and out_live_waits[d] > 0) for d in cands
        )
        if (not has_non_tenpai) and self.nn_prior_w == 0.0 and self.nn_value_w == 0.0:
            return _I2T[chosen_idx], chosen_val, (out_ev, e_ron_loss, p_ron_any, threat)

        self.search_calls += 1

        # Precompute 2nd-ply params, defense tables, and gang equity constants
        w_next = max(0, self.wall_rem - 4)
        P_next = self._build_v2_params(
            assume_locked=True,
            wall_rem=w_next,
            expand_improve=self.inner_expand_improve,
        )
        # Gate expensive inner yaku branches when hand has no realistic Chinitsu/Toitoi/7p path
        if P_next.enable_yaku_branches:
            hs_now = self._compute_hand_shanten(c14, n_melds)
            if (
                hs_now['chinitsu'] > 3
                and hs_now['toitoi'] > 2
                and hs_now['seven_pairs'] > 2
            ):
                P_next.enable_yaku_branches = 0
        e_ron_next_all, p_ron_next_all, has_ron_risk = self._estimate_all_tile_ron_risks(c14)
        own_peng_idxs = {_T2I[mtile] for mtype, mtile in self.melds if mtype == 'peng'}
        ankan_bonus = (
            0.5 * 3.0 * float(cfg.ankan_score_each)
            if (self.enable_self_gang and cfg.allow_ankan and cfg.ankan_score_each > 0)
            else 0.0
        )
        buhang_bonus = (
            0.5 * 3.0 * float(cfg.buhang_score_each)
            if (self.enable_self_gang and cfg.allow_buhang and cfg.buhang_score_each > 0)
            else 0.0
        )
        gamma_round = self.gamma * (
            max(0.75, 1.0 - 0.06 * total_p_tp) if (self.enable_defense and total_p_tp > 0.0) else 1.0
        )

        # Optional batched NN value leaf evaluation over candidates (if nn_value_w != 0)
        nn_val_by_d: Dict[int, float] = {}
        if (
            self.nn_value_w != 0.0
            and self.model is not None
            and base_planes is not None
            and base_glob is not None
        ):
            # Evaluate expected 1-draw next-turn aux_value on top-4 active draws per cand
            batch_planes_list: List[np.ndarray] = []
            batch_glob_list: List[np.ndarray] = []
            batch_slices: List[Tuple[int, int, int, List[float]]] = []
            w_next_norm = float(w_next) / float(max(1, self._init_wall_rem))
            for d in cands:
                c13_tmp = [c14[k] for k in range(34)]
                c13_tmp[d] -= 1
                rem_tmp = [
                    max(0, 4 - min(4, c13_tmp[k] + self.used[k] + (1 if k == d else 0)))
                    for k in range(nt)
                ]
                act = _active_draw_indices(c13_tmp, rem_tmp, nt, own_peng_idxs)
                act.sort(key=lambda t: (-rem_tmp[t], -c13_tmp[t], t))
                act = act[:4]
                if not act:
                    continue
                start_b = len(batch_planes_list)
                ws = []
                for t in act:
                    pl = base_planes.copy()
                    gl = base_glob.copy()
                    gl[0] = w_next_norm
                    # Remove d from hand planes (vis[d] unchanged: hand -> used)
                    ch_d = c13_tmp[d]
                    for lv in range(4):
                        pl[lv, d] = 1.0 if ch_d >= (lv + 1) else 0.0
                    # Add t to hand planes and update vis[t]
                    ch_t = c13_tmp[t] + 1
                    for lv in range(4):
                        pl[lv, t] = 1.0 if ch_t >= (lv + 1) else 0.0
                    vis_t = min(4, self.used[t] + (1 if t == d else 0) + ch_t)
                    pl[5, t] = (4 - vis_t) * 0.25
                    batch_planes_list.append(pl)
                    batch_glob_list.append(gl)
                    ws.append(float(rem_tmp[t]))
                batch_slices.append((d, start_b, len(batch_planes_list), ws))

            if batch_planes_list:
                with torch.inference_mode():
                    tp = torch.from_numpy(np.stack(batch_planes_list, axis=0)).to(self.device)
                    tg = torch.from_numpy(np.stack(batch_glob_list, axis=0)).to(self.device)
                    vals = self.model(tp, tg)['aux_value'].cpu().numpy()
                for d, st, ed, ws in batch_slices:
                    w_sum = sum(ws)
                    if w_sum > 0.0:
                        nn_val_by_d[d] = float(
                            sum(ws[k] * float(vals[st + k]) for k in range(ed - st)) / w_sum
                        )

        best_d = chosen_idx
        best_score = -1e18
        c13 = fast_core._CInt34()
        u34_next = fast_core._CInt34()
        for k in range(34):
            c13[k] = c14[k]
            u34_next[k] = u34[k]

        for d in cands:
            surv = 1.0 - p_ron_any[d]
            imm_loss = e_ron_loss[d] + e_daiminkan[d]

            # Case A: already live tenpai after cutting d -> locked EV is exact!
            if disc_sh[d] == 0 and out_live_waits[d] > 0:
                v_2ply = ev_push[d]
            else:
                # Case B: not yet live tenpai -> exact 2-ply expectimax over active draws
                c13[d] -= 1
                u34_next[d] += 1

                rem = [0] * nt
                sum_rem = 0
                for t in range(nt):
                    vis_t = c13[t] + u34_next[t]
                    rt = 4 - vis_t
                    if rt > 0:
                        rem[t] = rt
                        sum_rem += rt

                if sum_rem <= 0:
                    v_2ply = ev_push[d]
                else:
                    sh_d = disc_sh[d]
                    v_brick, pw_brick = fast_core.v2_eval13_c34(
                        c13, om34, u34_next, n_melds, self.own_meld_suits_mask, P_next,
                    )
                    # Order `present_13` by 1-ply `ev_push` descending (most-discardable tiles first)
                    present_13 = sorted(
                        (k for k in range(nt) if c13[k] > 0),
                        key=lambda k: (-ev_push[k], -k),
                    )
                    safest_13 = (
                        min(present_13, key=lambda k: e_ron_next_all[k])
                        if (has_ron_risk and present_13)
                        else -1
                    )
                    active_draws = _active_draw_indices(c13, rem, nt, own_peng_idxs)
                    sum_active_w = 0
                    sum_active_v = 0.0
                    sum_active_pw = 0.0

                    for t in active_draws:
                        rt = rem[t]
                        was_present = c13[t] > 0
                        c13[t] += 1
                        sh14 = int(lib.fc_shanten(c13, n_melds, allow_7p_i))

                        if sh14 < sh_d:
                            # Shanten-improving draw: exact over all sh==sh14 when sh14<=1,
                            # top-4 most-discardable sh==sh14 when sh14>=2
                            max_d2 = 14 if sh14 <= 1 else 4
                            best_v2 = -1e18
                            best_pw2 = 0.0
                            checked_safest = False
                            n_eval_d2 = 0
                            for d2 in present_13:
                                c13[d2] -= 1
                                sh_after = int(lib.fc_shanten(c13, n_melds, allow_7p_i))
                                if sh_after == sh14:
                                    u34_next[d2] += 1
                                    ev2, pw2 = fast_core.v2_eval13_c34(
                                        c13, om34, u34_next, n_melds,
                                        self.own_meld_suits_mask, P_next,
                                    )
                                    u34_next[d2] -= 1
                                    v2 = (
                                        (1.0 - p_ron_next_all[d2]) * ev2 - e_ron_next_all[d2]
                                        if has_ron_risk
                                        else ev2
                                    )
                                    if v2 > best_v2:
                                        best_v2 = v2
                                        best_pw2 = pw2
                                    if d2 == safest_13:
                                        checked_safest = True
                                    n_eval_d2 += 1
                                c13[d2] += 1
                                if n_eval_d2 >= max_d2:
                                    break
                            if has_ron_risk and safest_13 >= 0 and not checked_safest:
                                d2 = safest_13
                                c13[d2] -= 1
                                u34_next[d2] += 1
                                ev2, pw2 = fast_core.v2_eval13_c34(
                                    c13, om34, u34_next, n_melds,
                                    self.own_meld_suits_mask, P_next,
                                )
                                u34_next[d2] -= 1
                                c13[d2] += 1
                                v2 = (1.0 - p_ron_next_all[d2]) * ev2 - e_ron_next_all[d2]
                                if v2 > best_v2:
                                    best_v2 = v2
                                    best_pw2 = pw2
                            if best_v2 < -1e17:
                                best_v2 = (
                                    (1.0 - p_ron_next_all[t]) * v_brick - e_ron_next_all[t]
                                    if has_ron_risk
                                    else v_brick
                                )
                                best_pw2 = pw_brick
                        else:
                            # Non-shanten-improving active draw: tsumogiri baseline = v_brick
                            best_v2 = (
                                (1.0 - p_ron_next_all[t]) * v_brick - e_ron_next_all[t]
                                if has_ron_risk
                                else v_brick
                            )
                            best_pw2 = pw_brick

                            # Expand top shape-upgrade discards when sh_d == 1 (key tenpai-shape turns)
                            if sh_d <= 1:
                                is_shape_upgrade = was_present or (t in own_peng_idxs)
                                if (not is_shape_upgrade) and t < 27:
                                    r_t = t % 9
                                    is_shape_upgrade = (
                                        (r_t >= 1 and c13[t - 1] > 0)
                                        or (r_t <= 7 and c13[t + 1] > 0)
                                    )
                                if is_shape_upgrade:
                                    max_upg_d2 = 3
                                    n_upg = 0
                                    for d2 in present_13:
                                        if d2 == t:
                                            continue
                                        c13[d2] -= 1
                                        sh_after = int(lib.fc_shanten(c13, n_melds, allow_7p_i))
                                        if sh_after <= sh_d:
                                            u34_next[d2] += 1
                                            ev2, pw2 = fast_core.v2_eval13_c34(
                                                c13, om34, u34_next, n_melds,
                                                self.own_meld_suits_mask, P_next,
                                            )
                                            u34_next[d2] -= 1
                                            v2 = (
                                                (1.0 - p_ron_next_all[d2]) * ev2 - e_ron_next_all[d2]
                                                if has_ron_risk
                                                else ev2
                                            )
                                            if v2 > best_v2:
                                                best_v2 = v2
                                                best_pw2 = pw2
                                            n_upg += 1
                                        c13[d2] += 1
                                        if n_upg >= max_upg_d2:
                                            break

                        # Exact gang equity when draw t completes ankan or buhang
                        if ankan_bonus > 0.0 and c13[t] == 4:
                            best_v2 += ankan_bonus
                        elif buhang_bonus > 0.0 and t in own_peng_idxs:
                            best_v2 += buhang_bonus

                        c13[t] -= 1
                        sum_active_w += rt
                        sum_active_v += rt * best_v2
                        sum_active_pw += rt * best_pw2

                    # Brick draws (tsumogiri -> c13 one round later at wall_rem - 4)
                    rem_brick = sum_rem - sum_active_w
                    inv_rem = 1.0 / float(sum_rem)
                    e_next = (sum_active_v + rem_brick * v_brick) * inv_rem
                    pw_est = (sum_active_pw + rem_brick * pw_brick) * inv_rem

                    opp_tsumo_save = 0.0
                    future_di_2ply = 0.0
                    if self.enable_defense and total_p_tp > 0.0:
                        sh_eff = max(1, disc_sh[d])
                        step_prob = min(0.65, 0.14 * sh_eff * total_p_tp)
                        future_di_2ply = (1.0 - pw_est) * step_prob * (
                            weighted_push_cost / max(1.0, total_p_tp)
                        )
                        opp_tsumo_save = pw_est * 0.22 * U * locked_avg_f_sum

                    v_2ply = (
                        surv * (gamma_round * e_next + opp_tsumo_save - future_di_2ply)
                        - imm_loss
                    )

                c13[d] += 1
                u34_next[d] -= 1

            score = (1.0 - self.blend_2ply) * ev_push[d] + self.blend_2ply * v_2ply
            if log_prob_nn is not None and self.nn_prior_w != 0.0:
                score += self.nn_prior_w * float(log_prob_nn[d])
            if self.nn_value_w != 0.0 and d in nn_val_by_d:
                score += self.nn_value_w * nn_val_by_d[d]

            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and d > best_d
            ):
                best_score = score
                best_d = d

        return _I2T[best_d], best_score, (out_ev, e_ron_loss, p_ron_any, threat)

    # ------------------------------------------------------------------
    # Mode 2: Pure-NN Batched 2-Ply Search (`nn_2ply`, ZERO C-core DP!)
    # ------------------------------------------------------------------

    def _nn_2ply_discard(self) -> int:
        assert self.model is not None and self.tracker is not None
        self.total_decisions += 1
        out, legal_mask, base_planes, base_glob = self._forward_e2e_single(
            self.cur, self.melds
        )
        policy_logits = out['policy_logits'][0]
        legal_bool = torch.from_numpy(legal_mask > 0).to(policy_logits.device)
        masked_logits = policy_logits.masked_fill(~legal_bool, float('-inf'))
        log_probs_t = F.log_softmax(masked_logits, dim=-1)
        log_probs = log_probs_t.cpu().numpy()

        locked_opps = self.tracker.locked_opps
        p_ron = torch.sigmoid(out['aux_ron_logits'][0]).cpu().numpy()
        if locked_opps:
            all_safe_mask = _all_post_lock_safe_mask_from_agent(self)
            if all_safe_mask:
                for t in range(34):
                    if (all_safe_mask >> t) & 1:
                        p_ron[t] = 0.0

        legal_idxs = [i for i in range(self.n_tiles) if legal_mask[i] > 0]
        if not legal_idxs:
            return self.cur[0]

        base_score = np.full(34, -1e18, dtype=np.float64)
        for i in legal_idxs:
            ron_pen = (self.aux_guard_beta * float(p_ron[i])) if locked_opps else 0.0
            base_score[i] = float(log_probs[i]) - ron_pen

        ranked = sorted(legal_idxs, key=lambda idx: (-base_score[idx], -idx))
        if len(ranked) <= 1 or self.wall_rem <= 1 or self.blend_2ply == 0.0:
            return _I2T[ranked[0]]
        if (base_score[ranked[0]] - base_score[ranked[1]]) > self.close_gap:
            return _I2T[ranked[0]]

        self.search_calls += 1
        cands = ranked[: self.top_k]

        # Build ONE single batched [K * nn_top_draws, 27, 34] tensor of next-turn 14-tile states
        own_hand_c34 = self.tracker.own_hand_c34(self.cur)
        own_peng_idxs = {_T2I[mtile] for mtype, mtile in self.melds if mtype == 'peng'}
        nt = self.n_tiles
        w_next_norm = float(max(0, self.wall_rem - 4)) / float(max(1, self.tracker.init_wall_rem))

        batch_planes: List[np.ndarray] = []
        batch_globs: List[np.ndarray] = []
        cand_slices: List[Tuple[int, int, int, List[float]]] = []

        for d in cands:
            c13 = list(own_hand_c34)
            c13[d] -= 1
            rem = [
                max(0, 4 - min(4, self.tracker.used[t] + (1 if t == d else 0) + c13[t]))
                for t in range(nt)
            ]
            # Rank active draws by connectivity * rem[t], fallback to highest rem[t]
            scored_draws: List[Tuple[int, int]] = []
            for t in range(nt):
                rt = rem[t]
                if rt <= 0:
                    continue
                if c13[t] > 0 or (t in own_peng_idxs):
                    prio = rt * 3
                elif t < 27:
                    r = t % 9
                    adj1 = (r >= 1 and c13[t - 1] > 0) or (r <= 7 and c13[t + 1] > 0)
                    adj2 = (r >= 2 and c13[t - 2] > 0) or (r <= 6 and c13[t + 2] > 0)
                    if adj1:
                        prio = rt * 2
                    elif adj2:
                        prio = rt
                    else:
                        continue
                else:
                    continue
                scored_draws.append((prio, t))

            if not scored_draws:
                scored_draws = [(rem[t], t) for t in range(nt) if rem[t] > 0]
            scored_draws.sort(key=lambda x: (-x[0], x[1]))
            sel_draws = [t for _, t in scored_draws[: self.nn_top_draws]]

            st = len(batch_planes)
            weights: List[float] = []
            for t in sel_draws:
                pl = base_planes.copy()
                gl = base_glob.copy()
                gl[0] = w_next_norm
                # Discard d (hand count decreases by 1; total visible count unchanged)
                ch_d = c13[d]
                for lv in range(4):
                    pl[lv, d] = 1.0 if ch_d >= (lv + 1) else 0.0
                # Draw t (hand count increases by 1; visible count increases by 1)
                ch_t = c13[t] + 1
                for lv in range(4):
                    pl[lv, t] = 1.0 if ch_t >= (lv + 1) else 0.0
                vis_t = min(4, self.tracker.used[t] + (1 if t == d else 0) + ch_t)
                pl[5, t] = (4 - vis_t) * 0.25
                batch_planes.append(pl)
                batch_globs.append(gl)
                weights.append(float(rem[t]))
            cand_slices.append((d, st, len(batch_planes), weights))

        if not batch_planes:
            return _I2T[ranked[0]]

        with torch.inference_mode():
            t_planes = torch.from_numpy(np.stack(batch_planes, axis=0)).to(self.device)
            t_glob = torch.from_numpy(np.stack(batch_globs, axis=0)).to(self.device)
            v_next_all = self.model(t_planes, t_glob)['aux_value'].cpu().numpy()

        best_d = ranked[0]
        best_sc = -1e18
        for d, st, ed, weights in cand_slices:
            w_sum = sum(weights)
            if w_sum > 0.0:
                e_v = sum(weights[k] * float(v_next_all[st + k]) for k in range(ed - st)) / w_sum
            else:
                e_v = 0.0
            if locked_opps:
                pr = float(p_ron[d])
                v_2ply_nn = (1.0 - pr) * e_v - self.aux_guard_beta * pr
            else:
                v_2ply_nn = e_v
            sc = (1.0 - self.blend_2ply) * float(base_score[d]) + self.blend_2ply * v_2ply_nn
            if sc > best_sc + 1e-12 or (abs(sc - best_sc) <= 1e-12 and d > best_d):
                best_sc = sc
                best_d = d

        return _I2T[best_d]

    def choose_self_gang(self, candidates, context=None):
        choice = super().choose_self_gang(candidates, context=context)
        if self.mode == 'nn_2ply':
            # Never let 1-ply DP cache bypass pure-NN 2-ply discard selection
            self._cached_next = None
        return choice

    def next(self) -> int:
        if self.mode == 'nn_2ply':
            self._cached_next = None
            chosen_tile = self._nn_2ply_discard()
            if chosen_tile not in self.cur:
                chosen_tile = self.cur[0]
            self._record_self_discard(chosen_tile)
            return chosen_tile
        return super().next()


# ---------------------------------------------------------------------------
# Agent 2: V2BeliefPIMCAgent (Belief-Consistent PIMC Rollout Search)
# ---------------------------------------------------------------------------


class V2BeliefPIMCAgent(V2ScoreDPAgent):
    """Neural-Guided Belief-Consistent PIMC Rollout Search Agent for `jinbei_v2`.

    Uses strictly observable state + optional Route 3 `SuitIsolatedTileNet`
    (`policy_logits`, `aux_opp_waits_logits`, `aux_ron_logits`) to sample
    belief-consistent opponent hands (constructing legal tenpai hands respecting
    `post_lock_safe_mask` for locked opponents!) and runs Common-Random-Number
    suffix rollouts to game end via `cf_data_gen._simulate_from_snapshot`.
    """

    def __init__(
        self,
        name: str = 'V2BeliefPIMC',
        model_path: Optional[str] = None,
        *,
        model: Optional[Any] = None,
        n_worlds: int = 6,
        top_k: int = 3,
        close_gap: float = 0.25,
        search_when_locked: bool = True,
        max_search_turns: Optional[int] = None,
        pimc_weight: float = 0.50,
        prior_source: str = 'v2dp',
        aux_guard_beta: float = 1.5,
        n_tenpai_tries: int = 25,
        base_seed: int = 20260720,
        device: str = 'cpu',
        verbose: bool = False,
        **v2dp_kwargs: Any,
    ) -> None:
        if prior_source not in ('v2dp', 'nn'):
            raise ValueError(f"prior_source must be 'v2dp' or 'nn', got {prior_source!r}")

        super().__init__(name=name, verbose=verbose, **v2dp_kwargs)
        self.device: str = str(device)
        self.model_path: Optional[str] = model_path
        self.model = _load_optional_nn(
            model_path,
            model,
            self.device,
            required=(prior_source == 'nn'),
            caller_name='V2BeliefPIMCAgent',
        )

        self.n_worlds: int = max(1, int(n_worlds))
        self.top_k: int = max(2, int(top_k))
        self.close_gap: float = float(close_gap)
        self.search_when_locked: bool = bool(search_when_locked)
        self.max_search_turns: Optional[int] = (
            None if max_search_turns is None else int(max_search_turns)
        )
        self.pimc_weight: float = float(pimc_weight)
        self.prior_source: str = prior_source
        self.aux_guard_beta: float = float(aux_guard_beta)
        self.n_tenpai_tries: int = max(1, int(n_tenpai_tries))
        self.base_seed: int = int(base_seed)

        # Always keep tracker synced when model is present (and for own_discards history)
        self.tracker = V2ObservableTracker(self_name=name, ruleset=self.ruleset)

        # Per-game & cumulative diagnostics
        self._game_search_turns: int = 0
        self.total_decisions: int = 0
        self.search_calls: int = 0
        self.worlds_sampled: int = 0
        self.tenpai_attempts: int = 0
        self.tenpai_hits: int = 0

    # ------------------------------------------------------------------
    # Engine lifecycle hooks
    # ------------------------------------------------------------------

    def on_rules(self, ruleset) -> None:
        super().on_rules(ruleset)
        self.tracker.on_rules(self.ruleset)

    def init_tiles(self, l) -> None:
        super().init_tiles(list(l))
        self.tracker.reset(cur=self.cur)
        self._game_search_turns = 0

    def add(self, t):
        res = super().add(t)
        self.tracker.on_add(t, cur_after=self.cur)
        return res

    def handle_msg(self, msg):
        res = super().handle_msg(msg)
        self.tracker.on_msg(msg, own_melds=self.melds, cur_now=self.cur)
        return res

    def _record_self_discard(self, tile_val) -> None:
        super()._record_self_discard(tile_val)
        self.tracker.on_self_discard(tile_val, cur_after=self.cur)

    # ------------------------------------------------------------------
    # Neural inference helper
    # ------------------------------------------------------------------

    def _forward_nn(self) -> Optional[Dict[str, np.ndarray]]:
        if self.model is None:
            return None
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
            pol = out['policy_logits'][0]
            legal_bool = torch.from_numpy(legal_mask > 0).to(pol.device)
            masked_pol = pol.masked_fill(~legal_bool, float('-inf'))
            log_probs = F.log_softmax(masked_pol, dim=-1).cpu().numpy()
            p_ron = torch.sigmoid(out['aux_ron_logits'][0]).cpu().numpy()
            opp_waits = torch.sigmoid(out['aux_opp_waits_logits'][0]).cpu().numpy()  # [3, 34]
        return {
            'log_probs': log_probs,
            'p_ron': p_ron,
            'opp_waits': opp_waits,
        }

    # ------------------------------------------------------------------
    # Belief-Consistent World Sampler (100% Observable State Only!)
    # ------------------------------------------------------------------

    def _weighted_sample_without_replacement(
        self,
        pool_cnt: List[int],
        weights_34: Sequence[float],
        k: int,
        rng: random.Random,
    ) -> List[int]:
        """Sample `k` tile indices from `pool_cnt` without replacement using tile weights."""
        nt = self.n_tiles
        chosen: List[int] = []
        for _ in range(k):
            total_w = 0.0
            for t in range(nt):
                ct = pool_cnt[t]
                if ct > 0:
                    total_w += ct * weights_34[t]
            if total_w <= 0.0:
                # Fallback: uniform over remaining pool
                rem_tiles = [t for t in range(nt) if pool_cnt[t] > 0]
                if not rem_tiles:
                    break
                pick = rng.choice(rem_tiles)
            else:
                r = rng.random() * total_w
                acc = 0.0
                pick = -1
                for t in range(nt):
                    ct = pool_cnt[t]
                    if ct <= 0:
                        continue
                    acc += ct * weights_34[t]
                    if acc >= r:
                        pick = t
                        break
                if pick < 0:
                    for t in range(nt - 1, -1, -1):
                        if pool_cnt[t] > 0:
                            pick = t
                            break
            pool_cnt[pick] -= 1
            chosen.append(pick)
        return chosen

    def _count_safe_mask_violations(
        self,
        cand_c34,
        opp_meld_c34: Sequence[int],
        nm_j: int,
        safe_mask: int,
        allow_7p_i: int,
    ) -> int:
        """Count how many tiles in `safe_mask` would complete a winning hand on `cand_c34`."""
        if not safe_mask:
            return 0
        lib = fast_core._get_lib()
        nt = self.n_tiles
        forbid_ft = self.cfg.forbid_false_tenpai
        n_viol = 0
        for s in range(nt):
            if not ((safe_mask >> s) & 1):
                continue
            if forbid_ft and (cand_c34[s] + opp_meld_c34[s] >= 4):
                continue
            # Quick connectivity filter: s can only win if present in hand or adjacent in suit
            if cand_c34[s] == 0:
                if s >= 27:
                    continue
                r = s % 9
                has_adj = (r >= 1 and cand_c34[s - 1] > 0) or (r <= 7 and cand_c34[s + 1] > 0)
                if not has_adj:
                    continue
            cand_c34[s] += 1
            if lib.fc_is_win(cand_c34, nm_j, allow_7p_i):
                n_viol += 1
            cand_c34[s] -= 1
        return n_viol

    def _sample_locked_opp_hand(
        self,
        opp_name: str,
        nm_j: int,
        h_j: int,
        opp_meld_c34: Sequence[int],
        pool_cnt: List[int],
        wait_probs: Sequence[float],
        rng: random.Random,
    ) -> List[int]:
        """Constructively sample a belief-consistent tenpai hand for a locked opponent.

        Respects:
          - Exact tile availability in `pool_cnt`
          - `aux_opp_waits` / heuristic wait distribution
          - `post_lock_safe_mask[opp_name]` (avoids any wait on known-safe tiles!)
        Returns a list of `h_j` tile indices (and decrements `pool_cnt`).
        """
        self.tenpai_attempts += 1
        nt = self.n_tiles
        cfg = self.cfg
        safe_mask = (
            self.post_lock_safe_mask.get(opp_name, 0)
            if (cfg.auto_ron and cfg.tenpai_gang_mode == 'none')
            else 0
        )
        opp_disc_set = self.opp_discards_set.get(opp_name, ())
        allow_7p_i = 1 if (cfg.allow_seven_pairs and nm_j == 0) else 0
        lib = fast_core._get_lib()

        # Edge case: 4 melds already -> 1-tile tanki wait
        if h_j == 1:
            cands_1 = [
                t for t in range(nt)
                if pool_cnt[t] > 0 and not ((safe_mask >> t) & 1)
            ]
            if not cands_1:
                cands_1 = [t for t in range(nt) if pool_cnt[t] > 0]
            if not cands_1:
                return []
            ws = [max(1e-3, float(wait_probs[t])) * pool_cnt[t] for t in cands_1]
            tot = sum(ws)
            r = rng.random() * tot
            acc = 0.0
            pick = cands_1[-1]
            for t, w in zip(cands_1, ws):
                acc += w
                if acc >= r:
                    pick = t
                    break
            pool_cnt[pick] -= 1
            self.tenpai_hits += 1
            return [pick]

        # Candidate target wait tiles (unsafe under post_lock_safe_mask)
        unsafe_waits = [t for t in range(nt) if not ((safe_mask >> t) & 1)]
        if not unsafe_waits:
            unsafe_waits = list(range(nt))
        wait_w = [max(1e-3, float(wait_probs[t])) for t in unsafe_waits]
        wait_w_sum = sum(wait_w)

        def _pick_wait() -> int:
            r = rng.random() * wait_w_sum
            acc = 0.0
            for t, w in zip(unsafe_waits, wait_w):
                acc += w
                if acc >= r:
                    return t
            return unsafe_waits[-1]

        k_melds = (h_j - 1) // 3
        prefer_triplets = nm_j >= 2

        best_hand: Optional[List[int]] = None
        best_key: Tuple[int, int, float] = (99, 99, 1e9)  # (shanten, n_viol, -wait_logp)

        for _ in range(self.n_tenpai_tries):
            w = _pick_wait()
            tmp = list(pool_cnt)
            hand_idxs: List[int] = []
            ok = False

            # Small probability of constructing a 7-pairs tenpai when nm_j == 0
            if allow_7p_i and rng.random() < 0.06 and tmp[w] >= 1:
                tmp[w] -= 1
                hand_idxs.append(w)
                pair_tiles = [t for t in range(nt) if t != w and tmp[t] >= 2]
                if len(pair_tiles) >= 6:
                    rng.shuffle(pair_tiles)
                    # Prefer tiles not discarded by opp
                    pair_tiles.sort(key=lambda t: (1 if _I2T[t] in opp_disc_set else 0))
                    chosen_pairs = pair_tiles[:6]
                    for pt in chosen_pairs:
                        tmp[pt] -= 2
                        hand_idxs.append(pt)
                        hand_idxs.append(pt)
                    ok = (len(hand_idxs) == h_j)

            if not ok:
                tmp = list(pool_cnt)
                hand_idxs = []
                # 1. Construct the waiting group around w
                shapes: List[Tuple[float, Tuple[int, ...], int, int]] = []
                # Sequence waits (m_rem = k_melds - 1, p_rem = 1)
                if w < 27 and k_melds >= 1:
                    r = w % 9
                    # (w, w+1, w+2)
                    if r <= 6 and tmp[w + 1] >= 1 and tmp[w + 2] >= 1:
                        if not (r <= 5 and ((safe_mask >> (w + 3)) & 1)):
                            wt = 2.5 if r <= 5 else 1.1
                            if _I2T[w + 1] in opp_disc_set or _I2T[w + 2] in opp_disc_set:
                                wt *= 0.4
                            shapes.append((wt, (w + 1, w + 2), k_melds - 1, 1))
                    # (w-1, w, w+1)
                    if 1 <= r <= 7 and tmp[w - 1] >= 1 and tmp[w + 1] >= 1:
                        wt = 1.2
                        if _I2T[w - 1] in opp_disc_set or _I2T[w + 1] in opp_disc_set:
                            wt *= 0.4
                        shapes.append((wt, (w - 1, w + 1), k_melds - 1, 1))
                    # (w-2, w-1, w)
                    if r >= 2 and tmp[w - 2] >= 1 and tmp[w - 1] >= 1:
                        if not (r >= 3 and ((safe_mask >> (w - 3)) & 1)):
                            wt = 2.5 if r >= 3 else 1.1
                            if _I2T[w - 2] in opp_disc_set or _I2T[w - 1] in opp_disc_set:
                                wt *= 0.4
                            shapes.append((wt, (w - 2, w - 1), k_melds - 1, 1))
                # Shanpon wait (w, w) + another pair -> m_rem = k_melds - 1, p_rem = 1
                if k_melds >= 1 and tmp[w] >= 2:
                    wt = 2.2 if prefer_triplets else 1.3
                    shapes.append((wt, (w, w), k_melds - 1, 1))
                # Tanki wait (w,) -> m_rem = k_melds, p_rem = 0
                if tmp[w] >= 1:
                    shapes.append((0.7, (w,), k_melds, 0))

                if not shapes:
                    continue

                tot_s = sum(s[0] for s in shapes)
                rv = rng.random() * tot_s
                acc_s = 0.0
                sel_shape = shapes[-1]
                for sh_item in shapes:
                    acc_s += sh_item[0]
                    if acc_s >= rv:
                        sel_shape = sh_item
                        break

                _, req_tiles, m_rem, p_rem = sel_shape
                is_shanpon = (len(req_tiles) == 2 and req_tiles[0] == req_tiles[1])
                for rt in req_tiles:
                    tmp[rt] -= 1
                    hand_idxs.append(rt)

                # 2. Fill remaining `m_rem` melds from `tmp`
                meld_ok = True
                for _m in range(m_rem):
                    meld_cands: List[Tuple[float, Tuple[int, int, int]]] = []
                    # Sequences
                    for s_idx in range(3):
                        base = s_idx * 9
                        for r in range(7):
                            t0 = base + r
                            if tmp[t0] >= 1 and tmp[t0 + 1] >= 1 and tmp[t0 + 2] >= 1:
                                mw = 1.4 if not prefer_triplets else 0.7
                                if (
                                    _I2T[t0] in opp_disc_set
                                    or _I2T[t0 + 1] in opp_disc_set
                                    or _I2T[t0 + 2] in opp_disc_set
                                ):
                                    mw *= 0.35
                                meld_cands.append((mw, (t0, t0 + 1, t0 + 2)))
                    # Triplets
                    for t0 in range(nt):
                        if tmp[t0] >= 3:
                            mw = 1.6 if prefer_triplets else 0.75
                            if _I2T[t0] in opp_disc_set:
                                mw *= 0.25
                            meld_cands.append((mw, (t0, t0, t0)))

                    if not meld_cands:
                        meld_ok = False
                        break
                    tot_m = sum(x[0] for x in meld_cands)
                    rm = rng.random() * tot_m
                    acc_m = 0.0
                    pick_m = meld_cands[-1][1]
                    for mw, mt in meld_cands:
                        acc_m += mw
                        if acc_m >= rm:
                            pick_m = mt
                            break
                    for t_pick in pick_m:
                        tmp[t_pick] -= 1
                        hand_idxs.append(t_pick)

                if not meld_ok:
                    continue

                # 3. Fill remaining pair if `p_rem == 1`
                if p_rem == 1:
                    pair_cands: List[Tuple[float, int]] = []
                    for t0 in range(nt):
                        if tmp[t0] >= 2:
                            if is_shanpon and ((safe_mask >> t0) & 1):
                                continue
                            pw = 1.0 if _I2T[t0] not in opp_disc_set else 0.30
                            pair_cands.append((pw, t0))
                    if not pair_cands:
                        continue
                    tot_p = sum(x[0] for x in pair_cands)
                    rp = rng.random() * tot_p
                    acc_p = 0.0
                    pick_p = pair_cands[-1][1]
                    for pw, pt in pair_cands:
                        acc_p += pw
                        if acc_p >= rp:
                            pick_p = pt
                            break
                    tmp[pick_p] -= 2
                    hand_idxs.append(pick_p)
                    hand_idxs.append(pick_p)

                ok = (len(hand_idxs) == h_j)

            if not ok:
                continue

            cand_c34 = fast_core._CInt34()
            for ti in hand_idxs:
                cand_c34[ti] += 1
            sh_val = int(lib.fc_shanten(cand_c34, nm_j, allow_7p_i))
            n_viol = self._count_safe_mask_violations(
                cand_c34, opp_meld_c34, nm_j, safe_mask, allow_7p_i
            )
            key = (sh_val, n_viol, -math.log(max(1e-4, float(wait_probs[w]))))
            if key < best_key:
                best_key = key
                best_hand = hand_idxs
                if sh_val == 0 and n_viol == 0:
                    break

        if best_hand is not None and len(best_hand) == h_j:
            for ti in best_hand:
                pool_cnt[ti] -= 1
            if best_key[0] == 0:
                self.tenpai_hits += 1
            return best_hand

        # Fallback if pool is severely constrained: weighted sample of h_j tiles
        weights = [
            1.0 / (1.0 + 3.0 * (1 if _I2T[t] in opp_disc_set else 0))
            for t in range(nt)
        ]
        return self._weighted_sample_without_replacement(pool_cnt, weights, h_j, rng)

    def _build_det_opp_agent(
        self,
        opp_name: str,
        seat_names: Sequence[str],
        sampled_hand_idxs: Sequence[int],
        open_melds_j: Sequence[Tuple[str, int]],
        sampled_ankan_idxs: Sequence[int],
        opp_used_base: Sequence[int],
        self_open_melds: Sequence[Tuple[str, int]],
        self_n_ankan: int,
        self_discards: Sequence[int],
        wall_rem_actual: int,
    ) -> V2FastGreedyAgent:
        """Construct a lightweight determinized `V2FastGreedyAgent` for one opponent."""
        dst = object.__new__(V2FastGreedyAgent)
        d = _FAST_GREEDY_DEFAULTS
        dst.verbose = False
        dst.gamma = d.gamma
        dst.ron_mult_unl_per_opp = d.ron_mult_unl_per_opp
        dst.ron_mult_lck_per_opp = d.ron_mult_lck_per_opp
        dst.ron_mult_dama_per_opp = d.ron_mult_dama_per_opp
        dst.used_alpha = d.used_alpha
        dst.pair_peng_bonus = d.pair_peng_bonus
        dst.toitoi_peng_mult = d.toitoi_peng_mult
        dst.u_avg_step = d.u_avg_step
        dst.branch_opt_beta = d.branch_opt_beta
        dst.expand_improve = d.expand_improve
        dst.betaori_threshold = d.betaori_threshold
        dst.enable_defense = d.enable_defense
        dst.enable_yaku_branches = d.enable_yaku_branches
        dst.enable_betaori = d.enable_betaori
        dst.enable_smart_tenpai = d.enable_smart_tenpai
        dst.enable_meld = d.enable_meld
        dst.enable_self_gang = d.enable_self_gang

        dst.name = opp_name
        dst.ruleset = self.ruleset
        dst.cfg = self.cfg
        dst.n_tiles = self.n_tiles
        dst._init_wall_rem = self._init_wall_rem

        dst.cur = [_I2T[ti] for ti in sampled_hand_idxs]
        dst.melds = list(open_melds_j) + [('ankan', _I2T[ti]) for ti in sampled_ankan_idxs]

        # Opponent's observable `used`: public discards + open melds + own ankans
        u = list(opp_used_base)
        for ti in sampled_ankan_idxs:
            u[ti] = min(4, u[ti] + 4)
        dst.used = u
        dst._sync_own_melds()

        # Other seats in CCW order after `opp_name`
        me_idx = seat_names.index(opp_name)
        others = [seat_names[(me_idx + off) % 4] for off in range(1, 4)]

        dst.opp_open_melds = {}
        dst.opp_n_ankan = {}
        dst.opp_discards = {}
        dst.opp_discards_set = {}
        dst.opp_decl_tile = {}
        hidden_ankans_other = 0

        for other_p in others:
            if other_p == self.name:
                if self_open_melds:
                    dst.opp_open_melds[other_p] = list(self_open_melds)
                if self_n_ankan > 0:
                    dst.opp_n_ankan[other_p] = self_n_ankan
                    if self.cfg.ankan_hidden:
                        hidden_ankans_other += self_n_ankan
                if self_discards:
                    dst.opp_discards[other_p] = list(self_discards)
                    dst.opp_discards_set[other_p] = set(self_discards)
            else:
                om = self.opp_open_melds.get(other_p)
                if om:
                    dst.opp_open_melds[other_p] = list(om)
                na = self.opp_n_ankan.get(other_p, 0)
                if na > 0:
                    dst.opp_n_ankan[other_p] = na
                    if self.cfg.ankan_hidden:
                        hidden_ankans_other += na
                dl = self.opp_discards.get(other_p)
                if dl:
                    dst.opp_discards[other_p] = list(dl)
                    dst.opp_discards_set[other_p] = set(dl)
                dt = self.opp_decl_tile.get(other_p)
                if dt is not None:
                    dst.opp_decl_tile[other_p] = dt

        dst.opp_hidden_ankans = hidden_ankans_other
        dst.locked_opps = {p for p in self.locked_opps if p != opp_name}
        dst.post_lock_safe_mask = {
            k: v for k, v in self.post_lock_safe_mask.items() if k != opp_name
        }
        dst.wall_rem = wall_rem_actual

        dst._seat_order_seen = others
        dst._last_self_discard = None
        dst._is_locked_self = (opp_name in self.locked_opps)
        dst._pending_self_discard_safe = None
        dst._pending_peng_player = None
        dst._pending_decl_player = None
        dst._cached_next = None
        return dst

    def _sample_belief_world(
        self,
        world_idx: int,
        opp_waits_nn: Optional[np.ndarray],
        rng: random.Random,
    ) -> Tuple[List[V2FastGreedyAgent], List[int], List[bool], int]:
        """Sample ONE complete belief-consistent determinized world (ZERO cheating!).

        Returns `(sim_agents_4, wall_tiles, locked_snap_4, total_gangs_snap)`.
        """
        self.worlds_sampled += 1
        nt = self.n_tiles
        cfg = self.cfg

        # 1. Exact unknown tile pool: 4 copies per valid tile minus visible (self.cur + self.used)
        c_self = [0] * 34
        for t in self.cur:
            c_self[_T2I[t]] += 1
        pool_cnt = [max(0, 4 - c_self[i] - self.used[i]) for i in range(nt)]

        # 2. Align 3 opponent seats in CCW order with tracker slots (matching aux_opp_waits_logits!)
        tracker_slots = self.tracker.opponent_slots_ccw()
        opp_names: List[str] = []
        used_names = {self.name}
        for slot in tracker_slots:
            if slot is not None and slot.name not in used_names:
                opp_names.append(slot.name)
                used_names.add(slot.name)
        for p in self._active_opponents_ccw():
            if len(opp_names) >= 3:
                break
            if p not in used_names:
                opp_names.append(p)
                used_names.add(p)
        synth_id = 0
        while len(opp_names) < 3:
            cname = f'__pimc_opp_{synth_id}'
            synth_id += 1
            if cname not in used_names:
                opp_names.append(cname)
                used_names.add(cname)

        seat_names = [self.name] + opp_names

        # 3. Assign hidden opponent ankans FIRST (must be 4-of-a-kind unseen in `pool_cnt`!)
        opp_sampled_ankans: List[List[int]] = [[], [], []]
        for oi, opp_name in enumerate(opp_names):
            n_ank = int(self.opp_n_ankan.get(opp_name, 0))
            for _ in range(n_ank):
                if cfg.ankan_hidden:
                    quads = [t for t in range(nt) if pool_cnt[t] >= 4]
                    if quads:
                        pick_q = rng.choice(quads)
                        pool_cnt[pick_q] -= 4
                        opp_sampled_ankans[oi].append(pick_q)
                    else:
                        # Defensive fallback if pool has no unseen quad
                        pick_q = max(range(nt), key=lambda t: pool_cnt[t])
                        take = min(4, pool_cnt[pick_q])
                        pool_cnt[pick_q] -= take
                        opp_sampled_ankans[oi].append(pick_q)
                else:
                    # Shown ankan already accounted for in self.used; placeholder tile
                    opp_sampled_ankans[oi].append(0)

        # 4. Prepare per-opponent meld counts and sample LOCKED opponents first (most constrained!)
        opp_hands: List[List[int]] = [[], [], []]
        opp_open_melds_list: List[List[Tuple[str, int]]] = []
        opp_nm_list: List[int] = []
        opp_hj_list: List[int] = []
        opp_meld_c34_list: List[List[int]] = []

        vis_cur = [min(4, c_self[i] + self.used[i]) for i in range(34)]

        for oi, opp_name in enumerate(opp_names):
            om_j = list(self.opp_open_melds.get(opp_name, ()))
            n_ank_j = len(opp_sampled_ankans[oi])
            nm_j = len(om_j) + n_ank_j
            h_j = max(1, 13 - 3 * nm_j)
            mc34 = [0] * 34
            for mt, mtile in om_j:
                ti = _T2I[mtile]
                mc34[ti] += 3 if mt == 'peng' else 4
            for ti in opp_sampled_ankans[oi]:
                mc34[ti] += 4
            opp_open_melds_list.append(om_j)
            opp_nm_list.append(nm_j)
            opp_hj_list.append(h_j)
            opp_meld_c34_list.append(mc34)

        # Sample locked opponents first using constructive tenpai sampler
        for oi, opp_name in enumerate(opp_names):
            if opp_name not in self.locked_opps:
                continue
            if opp_waits_nn is not None:
                wait_probs = opp_waits_nn[oi]
            else:
                _, _, wait_probs, _ = self._compute_opp_tile_hazards(
                    opp_name, vis_cur, sequence_only=False
                )
            opp_hands[oi] = self._sample_locked_opp_hand(
                opp_name=opp_name,
                nm_j=opp_nm_list[oi],
                h_j=opp_hj_list[oi],
                opp_meld_c34=opp_meld_c34_list[oi],
                pool_cnt=pool_cnt,
                wait_probs=wait_probs,
                rng=rng,
            )

        # Sample unlocked opponents weighted inversely by their discarded tiles
        for oi, opp_name in enumerate(opp_names):
            if opp_name in self.locked_opps:
                continue
            dlist = self.opp_discards.get(opp_name, ())
            dcnt = [0] * nt
            for t_val in dlist:
                dcnt[_T2I[t_val]] += 1
            open_suits = {_suit_of_idx(_T2I[mtile]) for _, mtile in opp_open_melds_list[oi]}
            weights = [0.0] * nt
            for t in range(nt):
                w = 1.0 / (1.0 + 3.0 * dcnt[t])
                if len(open_suits) == 1 and _suit_of_idx(t) in open_suits and dcnt[t] == 0:
                    w *= 1.35
                weights[t] = w
            opp_hands[oi] = self._weighted_sample_without_replacement(
                pool_cnt, weights, opp_hj_list[oi], rng
            )

        # 5. Remaining tiles in `pool_cnt` form the determinized wall (shuffled with CRN rng!)
        wall_tiles: List[int] = []
        for t in range(nt):
            ct = pool_cnt[t]
            if ct > 0:
                tv = _I2T[t]
                wall_tiles.extend([tv] * ct)
        rng.shuffle(wall_tiles)
        wall_rem_actual = max(0, len(wall_tiles) - int(cfg.dead_wall_size))

        # 6. Build the 4 determinized V2FastGreedyAgent instances
        sim_self = _clone_to_fast_greedy(self)
        sim_self.wall_rem = wall_rem_actual
        sim_self._seat_order_seen = list(opp_names)

        # Compute base `used` visible to opponents (excluding self's hidden ankans)
        opp_used_base = list(self.used)
        self_open_melds: List[Tuple[str, int]] = []
        self_n_ankan = 0
        for mt, mtile in self.melds:
            if mt == 'ankan':
                self_n_ankan += 1
                if cfg.ankan_hidden:
                    ti = _T2I[mtile]
                    opp_used_base[ti] = max(0, opp_used_base[ti] - 4)
            else:
                self_open_melds.append((mt, mtile))
        self_discards = [_I2T[tidx] for tidx, _turn_i in self.tracker.own_discards]

        sim_agents: List[V2FastGreedyAgent] = [sim_self]
        for oi, opp_name in enumerate(opp_names):
            sim_opp = self._build_det_opp_agent(
                opp_name=opp_name,
                seat_names=seat_names,
                sampled_hand_idxs=opp_hands[oi],
                open_melds_j=opp_open_melds_list[oi],
                sampled_ankan_idxs=opp_sampled_ankans[oi],
                opp_used_base=opp_used_base,
                self_open_melds=self_open_melds,
                self_n_ankan=self_n_ankan,
                self_discards=self_discards,
                wall_rem_actual=wall_rem_actual,
            )
            sim_agents.append(sim_opp)

        locked_snap = [False] + [opp_name in self.locked_opps for opp_name in opp_names]

        # Count total observed gangs so `cfg.max_total_gangs` is respected
        total_gangs = sum(
            1 for mt, _ in self.melds if mt in ('ankan', 'buhang', 'daiminkan', 'gang')
        )
        for oi in range(3):
            total_gangs += len(opp_sampled_ankans[oi])
            total_gangs += sum(
                1 for mt, _ in opp_open_melds_list[oi]
                if mt in ('buhang', 'daiminkan', 'gang')
            )

        return sim_agents, wall_tiles, locked_snap, total_gangs

    # ------------------------------------------------------------------
    # PIMC Discard Selection
    # ------------------------------------------------------------------

    def _pimc_choose_discard(self) -> int:
        self.total_decisions += 1
        self._flush_self_discard_safe()
        self._sync_own_melds()

        c14 = self._cur_c34()
        nt = self.n_tiles
        legal_idxs = [i for i in range(nt) if c14[i] > 0]
        if len(legal_idxs) <= 1:
            return _I2T[legal_idxs[0]] if legal_idxs else self.cur[0]

        # 1. Compute 1-ply prior (`V2ScoreDP` or pure `SuitIsolatedTileNet`)
        nn_out: Optional[Dict[str, np.ndarray]] = None
        is_betaori = False
        chosen_idx = legal_idxs[0]
        prior_scores = [-1e18] * 34
        top_gap = 1e9

        if self.prior_source == 'v2dp':
            om34 = self._own_meld_c34()
            u34 = self._used_c34()
            n_melds = len(self.melds)
            cfg = self.cfg
            P = self._build_v2_params(assume_locked=True)
            out_ev, _ohw, out_live_waits, out_p_win = fast_core.v2_score_discards_c34(
                c14, om34, u34, n_melds, self.own_meld_suits_mask, P,
            )
            lib = fast_core._get_lib()
            allow_7p_i = 1 if (cfg.allow_seven_pairs and n_melds == 0) else 0
            disc_sh = [99] * 34
            for i in legal_idxs:
                c14[i] -= 1
                sh_i = int(lib.fc_shanten(c14, n_melds, allow_7p_i))
                disc_sh[i] = sh_i
                if sh_i == 0 and out_live_waits[i] == 0 and self.wall_rem > 0:
                    u34[i] += 1
                    stay_ev = fast_core.v2_tenpai_stay_eval13_c34(
                        c14, om34, u34, n_melds, self.own_meld_suits_mask, P,
                    )
                    u34[i] -= 1
                    if stay_ev > out_ev[i]:
                        out_ev[i] = stay_ev
                c14[i] += 1

            e_ron_loss, p_ron_any, e_daiminkan, threat = self._estimate_opp_risks(c14, self.used)
            total_p_tp, weighted_push_cost, locked_avg_f_sum = threat
            U = float(max(1, cfg.base_win_unit))

            best_push_idx = -1
            best_push_val = -1e18
            second_push_val = -1e18
            for i in legal_idxs:
                ev_win = out_ev[i]
                p_win = out_p_win[i]
                surv = 1.0 - p_ron_any[i]
                future_di = 0.0
                opp_tsumo_save = 0.0
                if self.enable_defense and total_p_tp > 0.0:
                    if disc_sh[i] == 0 and out_live_waits[i] > 0:
                        future_di = (1.0 - p_win) * 0.22 * U * locked_avg_f_sum
                    else:
                        sh_eff = max(1, disc_sh[i])
                        step_prob = min(0.65, 0.14 * sh_eff * total_p_tp)
                        future_di = (1.0 - p_win) * step_prob * (
                            weighted_push_cost / max(1.0, total_p_tp)
                        )
                    opp_tsumo_save = p_win * 0.22 * U * locked_avg_f_sum
                val = surv * (ev_win + opp_tsumo_save - future_di) - e_ron_loss[i] - e_daiminkan[i]
                prior_scores[i] = val
                if val > best_push_val + 1e-12 or (
                    abs(val - best_push_val) <= 1e-12 and i > best_push_idx
                ):
                    second_push_val = best_push_val
                    best_push_val = val
                    best_push_idx = i
                elif val > second_push_val:
                    second_push_val = val

            chosen_idx = best_push_idx
            top_gap = best_push_val - second_push_val

            if (
                self.enable_defense
                and self.enable_betaori
                and total_p_tp > 0.25
                and best_push_val < self.betaori_threshold * U
            ):
                min_loss = min(e_ron_loss[i] + 0.5 * e_daiminkan[i] for i in legal_idxs)
                best_fold_idx = -1
                best_fold_score = -1e18
                for i in legal_idxs:
                    li = e_ron_loss[i] + 0.5 * e_daiminkan[i]
                    if li <= min_loss + 0.02 * U:
                        vis_i = c14[i] + self.used[i]
                        sc = -li * 10.0 + 0.25 * out_ev[i] + 0.005 * vis_i
                        if sc > best_fold_score + 1e-12 or (
                            abs(sc - best_fold_score) <= 1e-12 and i > best_fold_idx
                        ):
                            best_fold_score = sc
                            best_fold_idx = i
                if best_fold_idx >= 0:
                    is_betaori = True
                    chosen_idx = best_fold_idx
        else:
            # Pure NN prior (`prior_source == 'nn'`)
            nn_out = self._forward_nn()
            assert nn_out is not None
            log_probs = nn_out['log_probs']
            p_ron = nn_out['p_ron'].copy()
            locked = self.locked_opps
            if locked:
                all_safe_mask = _all_post_lock_safe_mask_from_agent(self)
                if all_safe_mask:
                    for t in range(34):
                        if (all_safe_mask >> t) & 1:
                            p_ron[t] = 0.0
            for i in legal_idxs:
                ron_pen = (self.aux_guard_beta * float(p_ron[i])) if locked else 0.0
                # Scale log-prob into rough zero-sum point units
                prior_scores[i] = 0.5 * (float(log_probs[i]) - ron_pen)
            ranked_nn = sorted(legal_idxs, key=lambda idx: (-prior_scores[idx], -idx))
            chosen_idx = ranked_nn[0]
            top_gap = prior_scores[ranked_nn[0]] - prior_scores[ranked_nn[1]]

        # 2. Trigger check
        should_search = (
            self.wall_rem > 1
            and self.pimc_weight > 0.0
            and (
                self.max_search_turns is None
                or self._game_search_turns < self.max_search_turns
            )
            and (
                ((not is_betaori) and (top_gap < self.close_gap))
                or (len(self.locked_opps) > 0 and self.search_when_locked)
            )
        )
        if not should_search:
            return _I2T[chosen_idx]

        self.search_calls += 1
        self._game_search_turns += 1

        # 3. Run optional NN forward once for both candidate union & aux_opp_waits belief!
        if nn_out is None and self.model is not None:
            nn_out = self._forward_nn()

        # 4. Select Top-K candidate discards
        cands: List[int] = []
        seen_cands = set()

        def _add_cand(idx: int) -> None:
            if idx not in seen_cands and len(cands) < self.top_k:
                seen_cands.add(idx)
                cands.append(idx)

        if self.prior_source == 'nn':
            ranked_nn = sorted(legal_idxs, key=lambda idx: (-prior_scores[idx], -idx))
            for idx in ranked_nn[: self.top_k]:
                _add_cand(idx)
        else:
            # Always keep 1-ply recommendation (including betaori fold), then top-2 DP + top-2 NN
            _add_cand(chosen_idx)
            dp_sorted = sorted(legal_idxs, key=lambda idx: (-prior_scores[idx], -idx))
            for idx in dp_sorted[:2]:
                _add_cand(idx)
            if nn_out is not None:
                nn_sorted = sorted(
                    legal_idxs, key=lambda idx: (-float(nn_out['log_probs'][idx]), -idx)
                )
                for idx in nn_sorted[:2]:
                    _add_cand(idx)
            for idx in dp_sorted:
                if len(cands) >= self.top_k:
                    break
                _add_cand(idx)

        if len(cands) <= 1:
            return _I2T[chosen_idx]

        # 5. Common-Random-Number Rollouts across `n_worlds` belief-consistent worlds
        opp_waits_nn = nn_out['opp_waits'] if nn_out is not None else None
        hand_hash = _deterministic_seed(
            self.base_seed,
            self.wall_rem,
            self.tracker.turn_idx,
            len(self.melds),
            *sorted(self.cur),
        )
        q_sums = {d: 0.0 for d in cands}

        for m in range(self.n_worlds):
            w_rng = random.Random(_deterministic_seed(hand_hash, m))
            sim_agents, wall_tiles, locked_snap, total_gangs_snap = self._sample_belief_world(
                world_idx=m,
                opp_waits_nn=opp_waits_nn,
                rng=w_rng,
            )
            for d in cands:
                res = _simulate_from_snapshot(
                    sim_agents,
                    wall_tiles,
                    self.ruleset,
                    locked_snap,
                    [0, 0, 0, 0],
                    total_gangs_snap,
                    'discard',
                    turn=0,
                    action_tile=_I2T[d],
                )
                q_sums[d] += float(res['scores'][0])

        inv_m = 1.0 / float(self.n_worlds)
        q_pimc = {d: q_sums[d] * inv_m for d in cands}

        # Center prior across candidates to match Q_pimc mean (purely additive, preserves scale)
        mean_prior = sum(prior_scores[d] for d in cands) / float(len(cands))
        mean_q = sum(q_pimc[d] for d in cands) / float(len(cands))

        best_d = chosen_idx
        best_sc = -1e18
        w_p = self.pimc_weight
        for d in cands:
            ev_prior_norm = (prior_scores[d] - mean_prior) + mean_q
            sc = (1.0 - w_p) * ev_prior_norm + w_p * q_pimc[d]
            if sc > best_sc + 1e-12 or (abs(sc - best_sc) <= 1e-12 and d > best_d):
                best_sc = sc
                best_d = d

        return _I2T[best_d]

    def choose_self_gang(self, candidates, context=None):
        choice = super().choose_self_gang(candidates, context=context)
        # Clear 1-ply cache so next() always evaluates PIMC if we declined self-gang
        self._cached_next = None
        return choice

    def next(self) -> int:
        self._cached_next = None
        chosen_tile = self._pimc_choose_discard()
        if chosen_tile not in self.cur:
            chosen_tile = self.cur[0]
        self._record_self_discard(chosen_tile)
        return chosen_tile
