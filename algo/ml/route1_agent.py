# -*- coding: utf-8 -*-
"""Route 1 Neuro-Symbolic Hybrid Agent (`V2Route1Agent`) for `jinbei_v2`.

Extends `V2ScoreDPAgent` by replacing/blending:
  1. Opponent ron, daiminkan, and optional peng risk estimates in `_estimate_opp_risks`
     via XGBoost (`reader_mode='xgb'`), PyTorch/NumPy GRU (`reader_mode='nn'`), or
     an ensemble blend (`reader_mode='blend'`).
  2. Post-discard 13-tile state value residual in `_evaluate_discard_decision`
     via `val_res_mode='xgb' | 'nn'` scaled by `val_res_alpha`.

Enforces all hard mathematical safety invariants:
  - Post-lock absolute safe (`is_post_lock_safe`) -> `p_ron_j[i] = 0.0` ALWAYS.
  - Mathematically impossible ron (`heur_p_ron_j[i] <= 0.0`, covering post-lock safe,
    honors & 4-meld opps with `rem_i == 0`, and kabe/suji-blocked `rem_i == 0`) -> `0.0` ALWAYS.
  - `rem_i < 3` -> `p_dmk_j[i] = 0.0` ALWAYS; `rem_i < 2` -> `p_peng_j[i] = 0.0` ALWAYS.
  - All ML probabilities safely clipped to `[0.0, 0.95]`.

Uses process-level model caching, `torch.set_num_threads(1)`, XGBoost `nthread=1` +
`inplace_predict`, and zero-overhead NumPy runners for fast multiprocess benchmarks.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from algo.agents.v2_rule_agent import V2ScoreDPAgent
from algo.eval import fast_core

try:
    import numpy as np
    from algo.ml.features import (
        V2ObservableTracker,
        extract_opp_seq_features,
        extract_opp_tile_risk_features,
        extract_post_discard_value_features,
    )
    HAS_ML_FEATURES = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    V2ObservableTracker = None  # type: ignore[assignment]
    extract_opp_seq_features = None  # type: ignore[assignment]
    extract_opp_tile_risk_features = None  # type: ignore[assignment]
    extract_post_discard_value_features = None  # type: ignore[assignment]
    HAS_ML_FEATURES = False

_T2I = fast_core.TILE_TO_IDX
_I2T = fast_core.IDX_TO_TILE

# Module-level process cache: (abs_model_dir, reader_mode, val_res_mode, use_numpy_runner) -> dict
_MODEL_CACHE: Dict[Tuple[str, str, str, bool], Dict[str, Any]] = {}


def clear_route1_model_cache() -> None:
    """Clear the process-level Route 1 model cache."""
    _MODEL_CACHE.clear()


def _load_route1_models(
    model_dir: str,
    reader_mode: str,
    val_res_mode: str,
    val_target: str = 'win',
    *,
    use_numpy_runner: bool = True,
) -> Dict[str, Any]:
    """Load and cache Route 1 models once per process."""
    if reader_mode == 'none' and val_res_mode == 'none':
        return {}

    abs_dir = os.path.abspath(model_dir)
    key = (abs_dir, reader_mode, val_res_mode, val_target, bool(use_numpy_runner))
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    from algo.ml.route1_models import (
        XGBRoute1Bundle,
        configure_single_thread_torch,
        load_opp_seq_model,
        load_value_res_model,
    )

    configure_single_thread_torch()
    bundle: Dict[str, Any] = {}

    need_xgb_reader = reader_mode in ('xgb', 'blend')
    need_nn_reader = reader_mode in ('nn', 'blend')
    need_xgb_val = val_res_mode == 'xgb'
    need_nn_val = val_res_mode == 'nn'

    if need_xgb_reader or (need_xgb_val and val_target != 'fut'):
        bundle['xgb'] = XGBRoute1Bundle(
            abs_dir,
            load_ron=need_xgb_reader,
            load_claim=need_xgb_reader,
            load_val=(need_xgb_val and val_target != 'fut'),
        )

    if need_xgb_val and val_target == 'fut':
        import xgboost as xgb
        bst = xgb.Booster()
        bst.load_model(os.path.join(abs_dir, 'xgb_val_fut_res.json'))
        bst.set_param({'nthread': 1})
        bundle['xgb_fut'] = bst

    if need_nn_reader:
        seq_path = os.path.join(abs_dir, 'opp_seq_reader.pt')
        bundle['nn_seq'] = load_opp_seq_model(
            seq_path, device='cpu', as_numpy=use_numpy_runner
        )

    if need_nn_val:
        if val_target == 'fut':
            val_path = os.path.join(abs_dir, 'nn_val_fut_res.pt')
        else:
            val_path = os.path.join(abs_dir, 'state_value_res.pt')
        bundle['nn_val'] = load_value_res_model(
            val_path, device='cpu', as_numpy=use_numpy_runner
        )

    _MODEL_CACHE[key] = bundle
    return bundle


class V2Route1Agent(V2ScoreDPAgent):
    """Neuro-Symbolic Hybrid v2 Agent (`V2ScoreDPAgent` + ML Opponent Reader & Value Residual)."""

    def __init__(
        self,
        name: str = 'V2Route1',
        model_dir: str = 'output/ml_v2/models/route1',
        reader_mode: str = 'none',
        ron_blend: float = 1.0,
        dmk_scale: float = 1.0,
        peng_penalty: float = 0.0,
        val_res_mode: str = 'none',
        val_res_alpha: float = 0.0,
        val_target: str = 'win',
        ron_scale: float = 1.0,
        nn_blend_weight: float = 0.5,
        max_seq: int = 24,
        use_numpy_runner: bool = True,
        **kwargs: Any,
    ) -> None:
        if reader_mode not in ('none', 'xgb', 'nn', 'blend'):
            raise ValueError(f'Invalid reader_mode={reader_mode!r}; expected none|xgb|nn|blend.')
        if val_res_mode not in ('none', 'xgb', 'nn'):
            raise ValueError(f'Invalid val_res_mode={val_res_mode!r}; expected none|xgb|nn.')

        self.model_dir = str(model_dir)
        self.reader_mode = str(reader_mode)
        self.ron_blend = float(ron_blend)
        self.dmk_scale = float(dmk_scale)
        self.peng_penalty = float(peng_penalty)
        self.val_res_mode = str(val_res_mode)
        self.val_res_alpha = float(val_res_alpha)
        self.val_target = str(val_target)
        self.ron_scale = float(ron_scale)
        self.nn_blend_weight = float(nn_blend_weight)
        self.max_seq = int(max_seq)
        self.use_numpy_runner = bool(use_numpy_runner)

        self.tracker = None
        super().__init__(name=name, **kwargs)

        if self.reader_mode != 'none' or self.val_res_mode != 'none':
            if not HAS_ML_FEATURES:
                raise ImportError(
                    'numpy & algo.ml.features are required when reader_mode or val_res_mode != "none".'
                )

        if HAS_ML_FEATURES:
            self.tracker = V2ObservableTracker(self_name=self.name, ruleset=self.ruleset)

        self._models = _load_route1_models(
            self.model_dir,
            self.reader_mode,
            self.val_res_mode,
            self.val_target,
            use_numpy_runner=self.use_numpy_runner,
        )

    # ------------------------------------------------------------------
    # Lifecycle hooks keeping `V2ObservableTracker` 100% synced
    # ------------------------------------------------------------------

    def on_rules(self, ruleset):
        super().on_rules(ruleset)
        if self.tracker is not None:
            self.tracker.on_rules(ruleset)

    def init_tiles(self, l):
        super().init_tiles(l)
        if self.tracker is not None:
            self.tracker.reset(cur=l)

    def add(self, t):
        res = super().add(t)
        if self.tracker is not None:
            self.tracker.on_add(t, cur_after=self.cur)
        return res

    def add_meld(self, meld_type, tile_val):
        super().add_meld(meld_type, tile_val)
        if self.tracker is not None:
            self.tracker.sync_own_state(self.cur, self.melds)

    def handle_msg(self, msg):
        res = super().handle_msg(msg)
        if self.tracker is not None:
            self.tracker.on_msg(msg, own_melds=self.melds, cur_now=self.cur)
        return res

    def _record_self_discard(self, tile_val):
        super()._record_self_discard(tile_val)
        if self.tracker is not None:
            self.tracker.on_self_discard(tile_val, cur_after=self.cur)

    def respond_peng(self, tile_val, context=None):
        if self.tracker is not None:
            self.tracker.flush_self_discard_safe()
        return super().respond_peng(tile_val, context=context)

    def respond_gang(self, tile_val, context=None):
        if self.tracker is not None:
            self.tracker.flush_self_discard_safe()
        return super().respond_gang(tile_val, context=context)

    # ------------------------------------------------------------------
    # Helper: heuristic daiminkan prior matching `features._compute_heur_priors_for_opp`
    # ------------------------------------------------------------------

    def _heur_dmk_prior_for_opp(self, opp_name: str, vis: List[int], c_hand) -> List[float]:
        p_dmk = [0.0] * 34
        if (opp_name in self.locked_opps) or self.wall_rem <= 0:
            return p_dmk
        nt = self.n_tiles
        rem_total = sum(max(0, 4 - vis[k]) for k in range(nt)) - 4 * self.opp_hidden_ankans
        M = float(max(12, rem_total))
        prog = 1.0 - min(1.0, self.wall_rem / max(1.0, float(self._init_wall_rem)))
        ht_boost = 1.0 + 0.45 * prog
        nm_p = len(self.opp_open_melds.get(opp_name, ())) + self.opp_n_ankan.get(opp_name, 0)
        h_p = max(1, 13 - 3 * nm_p)
        if h_p >= 3 and M >= 3.0:
            pt = (h_p / M) * ((h_p - 1.0) / (M - 1.0)) * ((h_p - 2.0) / (M - 2.0))
            dset = self.opp_discards_set.get(opp_name, ())
            for i in range(nt):
                if _I2T[i] in dset:
                    continue
                if self.used[i] == 0 and c_hand[i] <= 1:
                    boost = ht_boost if (i >= 27 or (i % 9) in (0, 8)) else 1.0
                    p_dmk[i] = min(0.25, pt * boost)
        return p_dmk

    def _run_nn_seq_batch(
        self,
        opp_names: List[str],
        heur_map: Dict[str, Tuple[List[float], List[float], List[float]]],
    ) -> Dict[str, Any]:
        """Run ONE batched forward pass of `OppSeqReaderNet` / `OppSeqReaderNumpy` for active opponents."""
        nn_seq = self._models['nn_seq']
        B = len(opp_names)
        st_list = []
        sm_list = []
        tf_list = []
        gf_list = []
        for p in opp_names:
            st, sm, tf, gf = extract_opp_seq_features(
                self.tracker, p, max_seq=self.max_seq, agent=self, heur_priors=heur_map[p]
            )
            st_list.append(st)
            sm_list.append(sm)
            tf_list.append(tf)
            gf_list.append(gf)

        st_b = np.stack(st_list, axis=0)
        sm_b = np.stack(sm_list, axis=0)
        tf_b = np.stack(tf_list, axis=0)
        gf_b = np.stack(gf_list, axis=0)

        if hasattr(nn_seq, 'predict_probs'):
            probs = nn_seq.predict_probs(st_b, sm_b, tf_b, gf_b)
        else:
            import torch
            torch.set_num_threads(1)
            with torch.no_grad():
                logits = nn_seq(
                    torch.from_numpy(st_b),
                    torch.from_numpy(sm_b),
                    torch.from_numpy(tf_b),
                    torch.from_numpy(gf_b),
                )
                probs = torch.sigmoid(logits).cpu().numpy()

        return {opp_names[bi]: probs[bi] for bi in range(B)}

    # ------------------------------------------------------------------
    # Route 1A: ML Opponent Reader in `_estimate_opp_risks`
    # ------------------------------------------------------------------

    def _estimate_opp_risks(self, c_hand, u_arr):
        """ML-enhanced opponent risk estimator with hard mathematical safety invariants."""
        if (
            (not self.enable_defense)
            or (self.reader_mode == 'none')
            or (self.tracker is None)
            or (u_arr is not self.used)
        ):
            return super()._estimate_opp_risks(c_hand, u_arr)

        self.tracker.sync_own_state(self.cur, self.melds)

        nt = self.n_tiles
        cfg = self.cfg
        U = float(max(1, cfg.base_win_unit))
        e_ron_loss = [0.0] * 34
        p_ron_any = [0.0] * 34
        e_daiminkan = [0.0] * 34

        cands = [i for i in range(nt) if c_hand[i] > 0]
        if not cands:
            return e_ron_loss, p_ron_any, e_daiminkan, (0.0, 0.0, 0.0)

        opps_ccw = self._active_opponents_ccw()
        if not opps_ccw:
            return e_ron_loss, p_ron_any, e_daiminkan, (0.0, 0.0, 0.0)

        vis = [c_hand[i] + u_arr[i] for i in range(34)]
        rem = [max(0, 4 - vis[i]) for i in range(34)]

        locked_ccw = [p for p in opps_ccw if p in self.locked_opps]
        unlocked_ccw = [p for p in opps_ccw if p not in self.locked_opps]

        need_ron_ml = len(locked_ccw) > 0
        has_dmk_cand = any(rem[i] >= 3 for i in cands)
        has_peng_cand = any(rem[i] >= 2 for i in cands)
        need_dmk = bool(
            unlocked_ccw
            and cfg.allow_daiminkan
            and cfg.daiminkan_score > 0
            and self.wall_rem > 0
            and self.dmk_scale > 0.0
            and has_dmk_cand
        )
        need_peng = bool(
            unlocked_ccw
            and cfg.allow_peng
            and self.peng_penalty > 0.0
            and has_peng_cand
        )
        need_claim_ml = need_dmk or need_peng

        # Fast exit if neither locked ron nor any claim candidate is active under mandatory tenpai
        if (not need_ron_ml) and (not need_claim_ml) and cfg.mandatory_tenpai:
            return e_ron_loss, p_ron_any, e_daiminkan, (0.0, 0.0, 0.0)

        # Compute heuristic priors once for active opponents
        opp_meta: Dict[str, Tuple[float, float, List[float], List[float]]] = {}
        heur_map: Dict[str, Tuple[List[float], List[float], List[float]]] = {}
        for p in opps_ccw:
            p_tp, avg_f, heur_probs, exp_f = self._compute_opp_tile_hazards(
                p, vis, sequence_only=False
            )
            heur_dmk = self._heur_dmk_prior_for_opp(p, vis, c_hand) if (p not in self.locked_opps) else [0.0] * 34
            opp_meta[p] = (p_tp, avg_f, heur_probs, exp_f)
            heur_map[p] = (heur_probs, exp_f, heur_dmk)

        use_xgb = self.reader_mode in ('xgb', 'blend')
        use_nn = self.reader_mode in ('nn', 'blend')
        n_cands = len(cands)

        # 1. Batched NN forward pass (ONE call for all active opponents)
        nn_preds: Dict[str, Any] = {}
        if use_nn:
            nn_opps = [
                p for p in opps_ccw
                if (p in self.locked_opps) or (need_claim_ml and p not in self.locked_opps)
            ]
            if nn_opps:
                nn_preds = self._run_nn_seq_batch(nn_opps, heur_map)

        # 2. Batched XGBoost forward passes (ONE inplace_predict for ron, ONE for dmk/peng)
        xgb_ron_map: Dict[str, Any] = {}
        xgb_dmk_map: Dict[str, Any] = {}
        xgb_peng_map: Dict[str, Any] = {}
        if use_xgb:
            xgb_bundle = self._models['xgb']
            if need_ron_ml:
                mats = [
                    extract_opp_tile_risk_features(
                        self.tracker, self, p, cands, heur_priors=heur_map[p]
                    )
                    for p in locked_ccw
                ]
                X_ron = np.concatenate(mats, axis=0)
                p_ron_flat = xgb_bundle.predict_ron(X_ron)
                for li, p in enumerate(locked_ccw):
                    xgb_ron_map[p] = p_ron_flat[li * n_cands: (li + 1) * n_cands]

            if need_claim_ml:
                mats = [
                    extract_opp_tile_risk_features(
                        self.tracker, self, p, cands, heur_priors=heur_map[p]
                    )
                    for p in unlocked_ccw
                ]
                X_clm = np.concatenate(mats, axis=0)
                if need_dmk:
                    p_dmk_flat = xgb_bundle.predict_dmk(X_clm)
                    for ui, p in enumerate(unlocked_ccw):
                        xgb_dmk_map[p] = p_dmk_flat[ui * n_cands: (ui + 1) * n_cands]
                if need_peng:
                    p_peng_flat = xgb_bundle.predict_peng(X_clm)
                    for ui, p in enumerate(unlocked_ccw):
                        xgb_peng_map[p] = p_peng_flat[ui * n_cands: (ui + 1) * n_cands]

        w_nn = self.nn_blend_weight
        w_xgb = 1.0 - w_nn

        # 3. Daiminkan & optional Peng feed penalties (unlocked opponents)
        if need_claim_ml:
            feed_cost = float(cfg.daiminkan_score) + 0.4 * U
            for ci, i in enumerate(cands):
                surv_dmk = 1.0
                surv_peng = 1.0
                ri = rem[i]
                for p in unlocked_ccw:
                    # Hard invariant: rem[i] < 3 -> p_dmk_j[i] = 0.0 ALWAYS (covers rem_i == 0!)
                    if need_dmk and ri >= 3:
                        if self.reader_mode == 'xgb':
                            pd = float(xgb_dmk_map[p][ci])
                        elif self.reader_mode == 'nn':
                            pd = float(nn_preds[p][i, 1])
                        else:
                            pd = w_nn * float(nn_preds[p][i, 1]) + w_xgb * float(xgb_dmk_map[p][ci])
                        if pd < 0.0:
                            pd = 0.0
                        elif pd > 0.95:
                            pd = 0.95
                        surv_dmk *= (1.0 - pd)

                    # Hard invariant: rem[i] < 2 -> p_peng_j[i] = 0.0 ALWAYS
                    if need_peng and ri >= 2:
                        if self.reader_mode == 'xgb':
                            pp = float(xgb_peng_map[p][ci])
                        elif self.reader_mode == 'nn':
                            pp = float(nn_preds[p][i, 2])
                        else:
                            pp = w_nn * float(nn_preds[p][i, 2]) + w_xgb * float(xgb_peng_map[p][ci])
                        if pp < 0.0:
                            pp = 0.0
                        elif pp > 0.95:
                            pp = 0.95
                        surv_peng *= (1.0 - pp)

                p_dmk_any = 1.0 - surv_dmk
                p_peng_any = 1.0 - surv_peng
                e_daiminkan[i] = (
                    self.dmk_scale * p_dmk_any * feed_cost
                    + self.peng_penalty * p_peng_any * U
                )

        # Fast path when mandatory_tenpai=True and no locked opponents
        if cfg.mandatory_tenpai and not locked_ccw:
            return e_ron_loss, p_ron_any, e_daiminkan, (0.0, 0.0, 0.0)

        # 4. Per-opponent ron hazards with hard safety invariants + exact CCW head-bump
        abs_safe_enabled = bool(cfg.auto_ron and cfg.tenpai_gang_mode == 'none')
        opp_hazards = []
        total_p_tp = 0.0
        weighted_push_cost = 0.0
        locked_avg_f_sum = 0.0

        for p in opps_ccw:
            p_tp, avg_f, heur_probs, exp_f = opp_meta[p]
            if p_tp <= 0.0:
                continue
            is_lck = p in self.locked_opps
            if is_lck:
                mask_j = self.post_lock_safe_mask.get(p, 0) if abs_safe_enabled else 0
                nm_j = len(self.opp_open_melds.get(p, ())) + self.opp_n_ankan.get(p, 0)
                probs_j = [0.0] * 34
                for ci, i in enumerate(cands):
                    # Hard Invariant 1: Post-lock absolute safe -> 0.0 ALWAYS
                    if abs_safe_enabled and ((mask_j >> i) & 1):
                        continue
                    # Hard Invariant 2: Mathematically impossible ron -> 0.0 ALWAYS
                    # (covers rem_i == 0 for honors, 4-meld opps, and kabe/suji-blocked suited tiles;
                    # preserves live suited sequence waits when rem_i == 0 and neighbors are open)
                    if heur_probs[i] <= 0.0:
                        continue
                    if rem[i] == 0 and (i >= 27 or nm_j >= 4):
                        continue

                    if self.reader_mode == 'xgb':
                        ml_p = float(xgb_ron_map[p][ci])
                    elif self.reader_mode == 'nn':
                        ml_p = float(nn_preds[p][i, 0])
                    else:
                        ml_p = w_nn * float(nn_preds[p][i, 0]) + w_xgb * float(xgb_ron_map[p][ci])

                    if ml_p < 0.0:
                        ml_p = 0.0
                    elif ml_p > 0.95:
                        ml_p = 0.95

                    blended = self.ron_scale * (
                        self.ron_blend * ml_p + (1.0 - self.ron_blend) * heur_probs[i]
                    )
                    if blended < 0.0:
                        blended = 0.0
                    elif blended > 0.95:
                        blended = 0.95
                    probs_j[i] = blended
            else:
                # Unlocked damaten under mandatory_tenpai=False
                probs_j = heur_probs

            ybs_mult = 3.0 if (cfg.yibaosan_enabled and is_lck) else 1.0
            opp_hazards.append((probs_j, exp_f, ybs_mult * U))
            total_p_tp += p_tp
            weighted_push_cost += p_tp * ybs_mult * U * avg_f
            if is_lck:
                locked_avg_f_sum += avg_f

        if not opp_hazards:
            return e_ron_loss, p_ron_any, e_daiminkan, (0.0, 0.0, 0.0)

        for i in cands:
            surv = 1.0
            loss = 0.0
            for probs_j, exp_f, cost_scale in opp_hazards:
                pj = probs_j[i]
                if pj <= 0.0:
                    continue
                loss += surv * pj * (cost_scale * exp_f[i])
                surv *= (1.0 - pj)
            e_ron_loss[i] = loss
            p_ron_any[i] = 1.0 - surv

        return e_ron_loss, p_ron_any, e_daiminkan, (total_p_tp, weighted_push_cost, locked_avg_f_sum)

    # ------------------------------------------------------------------
    # Route 1B: State Value Residual in `_evaluate_discard_decision`
    # ------------------------------------------------------------------

    def _predict_value_residuals(self, X_val) -> Any:
        if self.val_target == 'fut':
            from algo.ml.features import VALUE_FEAT_NAMES
            X_c = X_val.copy()
            X_c[:, VALUE_FEAT_NAMES.index('gang_score_self')] = 0.0
            X_c[:, VALUE_FEAT_NAMES.index('max_opp_gang_score')] = 0.0
            if self.val_res_mode == 'xgb':
                return self._models['xgb_fut'].inplace_predict(X_c)
            nn_val = self._models['nn_val']
            if hasattr(nn_val, 'predict'):
                return nn_val.predict(X_c)[:, 0]
            import torch
            torch.set_num_threads(1)
            with torch.no_grad():
                out = nn_val(torch.from_numpy(np.ascontiguousarray(X_c, dtype=np.float32)))
                return out[:, 0].cpu().numpy()
        if self.val_res_mode == 'xgb':
            if self.val_target == 'tot':
                return self._models['xgb'].predict_val_tot(X_val)
            return self._models['xgb'].predict_val_res(X_val)
        nn_val = self._models['nn_val']
        col = 1 if self.val_target == 'tot' else 0
        if hasattr(nn_val, 'predict'):
            return nn_val.predict(X_val)[:, col]
        import torch
        torch.set_num_threads(1)
        with torch.no_grad():
            out = nn_val(torch.from_numpy(np.ascontiguousarray(X_val, dtype=np.float32)))
            return out[:, col].cpu().numpy()

    def _evaluate_discard_decision(self):
        """Evaluate all legal discards; optionally adds Route 1B state-value residual to `ev_push`."""
        if (
            self.val_res_mode == 'none'
            or self.val_res_alpha == 0.0
            or self.tracker is None
        ):
            return super()._evaluate_discard_decision()

        self._sync_own_melds()
        self.tracker.sync_own_state(self.cur, self.melds)

        c14 = self._cur_c34()
        om34 = self._own_meld_c34()
        u34 = self._used_c34()
        n_melds = len(self.melds)
        nt = self.n_tiles
        P = self._build_v2_params(assume_locked=True)

        out_ev, _out_has_wait, out_live_waits, out_p_win = fast_core.v2_score_discards_c34(
            c14, om34, u34, n_melds, self.own_meld_suits_mask, P,
        )

        lib = fast_core._get_lib()
        allow_7p_i = 1 if (self.cfg.allow_seven_pairs and n_melds == 0) else 0
        disc_sh = [99] * 34
        in_hand_idxs: List[int] = []
        for i in range(nt):
            if c14[i] <= 0:
                continue
            in_hand_idxs.append(i)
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
        U = float(max(1, self.cfg.base_win_unit))

        ev_push = [-1e18] * 34
        val_rows = []

        for i in in_hand_idxs:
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
                    future_di = (1.0 - p_win) * step_prob * (weighted_push_cost / max(1.0, total_p_tp))
                opp_tsumo_save = p_win * 0.22 * U * locked_avg_f_sum

            base_val = surv * (ev_win + opp_tsumo_save - future_di) - e_ron_loss[i] - e_daiminkan[i]
            ev_push[i] = base_val

            # Build Route 1B feature vector for this post-discard 13-tile state
            c14[i] -= 1
            sh_gen = int(lib.fc_shanten_general(c14, n_melds))
            sh_7p = int(lib.fc_shanten_7p(c14, n_melds)) if allow_7p_i else 99
            sh_min = sh_gen if sh_gen < sh_7p else sh_7p
            sh_tt = int(lib.fc_shanten_toitoi_v2(c14, n_melds, int(bool(self.has_chi)), nt))
            sh_qys = min(
                int(lib.fc_shanten_chinitsu(c14, n_melds, self.own_meld_suits_mask, s, allow_7p_i))
                for s in range(3)
            )
            sh_detail = (sh_min, sh_gen, sh_7p, sh_tt, sh_qys)
            val_rows.append(
                extract_post_discard_value_features(
                    self,
                    c14,
                    self.used,
                    sh_detail,
                    float(out_ev[i]),
                    float(out_p_win[i]),
                    int(out_live_waits[i]),
                    e_ron_loss,
                    p_ron_any,
                    e_daiminkan,
                    threat,
                    tracker=self.tracker,
                    tile_idx=i,
                    ev_push_this=float(base_val),
                )
            )
            c14[i] += 1

        # Batched state-value residual prediction across all candidate discards
        if val_rows:
            X_val = np.stack(val_rows, axis=0)
            pred_res = self._predict_value_residuals(X_val)
            alpha = self.val_res_alpha
            for ci, i in enumerate(in_hand_idxs):
                ev_push[i] += alpha * float(pred_res[ci])

        best_push_idx = -1
        best_push_val = -1e18
        for i in in_hand_idxs:
            val = ev_push[i]
            if val > best_push_val + 1e-12 or (abs(val - best_push_val) <= 1e-12 and i > best_push_idx):
                best_push_val = val
                best_push_idx = i

        chosen_idx = best_push_idx
        chosen_val = best_push_val
        if (
            self.enable_defense
            and self.enable_betaori
            and total_p_tp > 0.25
            and best_push_val < self.betaori_threshold * U
        ):
            min_loss = 1e18
            for i in in_hand_idxs:
                li = e_ron_loss[i] + 0.5 * e_daiminkan[i]
                if li < min_loss:
                    min_loss = li

            best_fold_idx = -1
            best_fold_score = -1e18
            for i in in_hand_idxs:
                li = e_ron_loss[i] + 0.5 * e_daiminkan[i]
                if li <= min_loss + 0.02 * U:
                    vis_i = c14[i] + self.used[i]
                    sc = -li * 10.0 + 0.25 * out_ev[i] + 0.005 * vis_i
                    if sc > best_fold_score + 1e-12 or (abs(sc - best_fold_score) <= 1e-12 and i > best_fold_idx):
                        best_fold_score = sc
                        best_fold_idx = i
            if best_fold_idx >= 0:
                chosen_idx = best_fold_idx
                chosen_val = ev_push[chosen_idx]

        return _I2T[chosen_idx], chosen_val, (out_ev, e_ron_loss, p_ron_any, threat)
