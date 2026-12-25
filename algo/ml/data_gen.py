# -*- coding: utf-8 -*-
"""Fast multiprocess v2 ML data collector on `jinbei_v2`.

Uses `rules.ruleset.RuleHook(on_game_start=...)` so `driver/engine.py` needs ZERO edits.
`V2ObservableTracker` NEVER reads `_oracle_agents` or `_oracle_wall` (zero leakage);
only `DataCollectorV2Agent` reads `_oracle_agents` to compute exact ground-truth labels.

Collects all 3 ML datasets in ONE pass and saves compressed `.npz` files under `--out-dir`:
  - `risk_ron.npz`   (Route 1A tabular: locked-opp per-(opp, tile) ron & mult labels)
  - `risk_claim.npz` (Route 1A tabular: unlocked-opp daiminkan & peng labels)
  - `risk_seq.npz`   (Route 1A-NN: single-pass opponent sequence + 34-tile labels)
  - `state_value.npz`(Route 1B: post-discard 13-tile state value features & terminal outcomes)
  - `e2e_dataset.npz`(Route 3: purely observable 27×34 spatial tensor + policy/aux labels)

CLI:
    PYTHONPATH=. /opt/homebrew/bin/python3.13 algo/ml/data_gen.py \
        --n-games 6000 --workers 8 --seed-start 200000 --out-dir output/ml_v2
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

# Ensure repo root is importable when invoked as a script
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from algo.agents.fast_dp_agent import Eval2PlusMeldV2
from algo.agents.v2_rule_agent import V2FastGreedyAgent, V2ScoreDPAgent
from algo.eval import fast_core
from algo.ml.features import (
    E2E_GLOB_DIM,
    E2E_TILE_CHANNELS,
    OPP_SEQ_GLOB_FEAT_NAMES,
    OPP_SEQ_TILE_FEAT_NAMES,
    TILE_RISK_FEAT_NAMES,
    VALUE_FEAT_NAMES,
    V2ObservableTracker,
    _compute_heur_priors_for_opp,
    _suit_of_idx,
    extract_e2e_features,
    extract_opp_seq_features,
    extract_opp_tile_risk_features,
    extract_post_discard_value_features,
)
from driver.engine import play_game
from rules.presets import JINBEI_V2
from rules.ruleset import RuleHook, RuleSet

_T2I = fast_core.TILE_TO_IDX
_I2T = fast_core.IDX_TO_TILE


# ---------------------------------------------------------------------------
# Light epsilon-exploring opponent for trajectory diversity (20% of games)
# ---------------------------------------------------------------------------


class _EpsV2ScoreDPAgent(V2ScoreDPAgent):
    """V2ScoreDPAgent with light exploration among close-EV discards."""

    def __init__(self, name: str, rng: random.Random, eps: float = 0.15, close_delta: float = 0.25):
        super().__init__(name=name, verbose=False)
        self._rng = rng
        self._eps = eps
        self._close_delta = close_delta

    def next(self):
        if self._rng.random() >= self._eps:
            return super().next()

        self._cached_next = None
        self._sync_own_melds()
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
        for i in range(nt):
            if c14[i] <= 0:
                continue
            c14[i] -= 1
            disc_sh[i] = int(lib.fc_shanten(c14, n_melds, allow_7p_i))
            c14[i] += 1

        e_ron_loss, p_ron_any, e_daiminkan, threat = self._estimate_opp_risks(c14, self.used)
        total_p_tp, weighted_push_cost, locked_avg_f_sum = threat
        U = float(max(1, self.cfg.base_win_unit))

        ev_push = [-1e18] * 34
        best_val = -1e18
        for i in range(nt):
            if c14[i] <= 0:
                continue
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
            val = surv * (ev_win + opp_tsumo_save - future_di) - e_ron_loss[i] - e_daiminkan[i]
            ev_push[i] = val
            if val > best_val:
                best_val = val

        # Do not randomize when folding against locked opponents
        if self.enable_defense and self.enable_betaori and total_p_tp > 0.25 and best_val < self.betaori_threshold * U:
            return super().next()

        close_idxs = [i for i in range(nt) if c14[i] > 0 and ev_push[i] >= best_val - self._close_delta * U]
        if len(close_idxs) > 1:
            chosen_idx = self._rng.choice(close_idxs)
            chosen_tile = _I2T[chosen_idx]
            self._record_self_discard(chosen_tile)
            return chosen_tile
        return super().next()


# ---------------------------------------------------------------------------
# Oracle ground-truth helper (STRICTLY label-only, never touched by tracker)
# ---------------------------------------------------------------------------


def _oracle_opp_hand_info(opp_agent) -> Tuple[Any, Any, int, int]:
    """Build `(c34, om34, n_melds, suits_mask)` for an opponent's true closed hand + melds."""
    c34 = fast_core.tiles_to_c34(opp_agent.cur)
    om34 = fast_core._CInt34()
    suits_mask = 0
    for mtype, mtile in opp_agent.melds:
        idx = _T2I[mtile]
        if mtype == 'peng':
            om34[idx] += 3
            suits_mask |= (1 << _suit_of_idx(idx))
        elif mtype in ('daiminkan', 'buhang', 'ankan', 'gang'):
            om34[idx] += 4
            suits_mask |= (1 << _suit_of_idx(idx))
        elif mtype == 'chi':
            om34[idx] += 1
            om34[idx + 1] += 1
            om34[idx + 2] += 1
            suits_mask |= (1 << _suit_of_idx(idx))
    return c34, om34, len(opp_agent.melds), suits_mask


def _oracle_opp_waits_and_mults(opp_agent, P_ron) -> Tuple[np.ndarray, np.ndarray, Any]:
    """Return `(waits_34 uint8, mults_34 uint8, opp_c34)` for an opponent's true hand."""
    c34, om34, n_melds, suits_mask = _oracle_opp_hand_info(opp_agent)
    waits = np.zeros((34,), dtype=np.uint8)
    mults = np.zeros((34,), dtype=np.uint8)
    lib = fast_core._get_lib()
    allow_7p_i = 1 if (P_ron.allow_7p and n_melds == 0) else 0
    sh = int(lib.fc_shanten(c34, n_melds, allow_7p_i))
    if sh == 0:
        zero_u = fast_core._CInt34()
        W = fast_core.v2_waits_c34(c34, om34, zero_u, n_melds, suits_mask, P_ron)
        for t in range(P_ron.n_tiles):
            wm = int(W.wait_mult[t])
            if wm > 0:
                waits[t] = 1
                mults[t] = wm
    return waits, mults, c34


# ---------------------------------------------------------------------------
# Collector Agent (Seat 0) inheriting V2ScoreDPAgent
# ---------------------------------------------------------------------------


class DataCollectorV2Agent(V2ScoreDPAgent):
    """V2ScoreDPAgent + V2ObservableTracker + single-pass ML dataset recorder.

    Makes 100% identical decisions to `V2ScoreDPAgent` while collecting:
      - Route 1A tabular risk (ron & claim)
      - Route 1A-NN sequence risk
      - Route 1B post-discard state value
      - Route 3 end-to-end spatial + policy + auxiliary labels
    """

    def __init__(
        self,
        name: str = 'CollectorV2',
        rng: Optional[random.Random] = None,
        claim_subsample: float = 0.08,
        seq_unlocked_subsample: float = 0.333,
        max_seq: int = 24,
        verify_parity: bool = True,
    ):
        super().__init__(name=name, verbose=False)
        self.tracker = V2ObservableTracker(self_name=name)
        self._rng = rng if rng is not None else random.Random(0)
        self.claim_subsample = float(claim_subsample)
        self.seq_unlocked_subsample = float(seq_unlocked_subsample)
        self.max_seq = int(max_seq)
        self.verify_parity = bool(verify_parity)

        # Attached strictly by RuleHook(on_game_start=...) for ground-truth LABELS only
        self._oracle_agents: Optional[List[Any]] = None
        self._oracle_by_name: Dict[str, Any] = {}

        # Per-game buffers (flushed & terminal-backfilled after play_game returns)
        self.buf_ron_X: List[np.ndarray] = []
        self.buf_ron_y: List[np.ndarray] = []
        self.buf_ron_mult: List[np.ndarray] = []
        self.buf_ron_heur: List[np.ndarray] = []

        self.buf_claim_X: List[np.ndarray] = []
        self.buf_claim_dmk: List[np.ndarray] = []
        self.buf_claim_peng: List[np.ndarray] = []
        self.buf_claim_heur: List[np.ndarray] = []

        self.buf_seq_tiles: List[np.ndarray] = []
        self.buf_seq_meta: List[np.ndarray] = []
        self.buf_seq_tile_feats: List[np.ndarray] = []
        self.buf_seq_glob: List[np.ndarray] = []
        self.buf_seq_y_ron: List[np.ndarray] = []
        self.buf_seq_y_mult: List[np.ndarray] = []
        self.buf_seq_mask_hand: List[np.ndarray] = []
        self.buf_seq_y_dmk: List[np.ndarray] = []
        self.buf_seq_y_peng: List[np.ndarray] = []
        self.buf_seq_locked: List[int] = []

        self.buf_val_X: List[np.ndarray] = []
        self.buf_val_voff: List[float] = []

        self.buf_e2e_planes: List[np.ndarray] = []
        self.buf_e2e_glob: List[np.ndarray] = []
        self.buf_e2e_legal: List[np.ndarray] = []
        self.buf_e2e_action: List[int] = []
        self.buf_e2e_aux_ron: List[np.ndarray] = []
        self.buf_e2e_aux_opp_waits: List[np.ndarray] = []
        self.buf_e2e_aux_dmk: List[np.ndarray] = []
        self.buf_e2e_has_locked: List[int] = []

        # Verification counters
        self.n_decisions: int = 0
        self.n_mask_checks: int = 0
        self.n_mask_mismatches: int = 0
        self.n_decl_checks: int = 0
        self.n_decl_mismatches: int = 0
        self.n_wall_mismatches: int = 0
        self.n_used_mismatches: int = 0

    def attach_oracle(self, agents_list: Sequence[Any]) -> None:
        """Called by RuleHook(on_game_start); gives public seat names to tracker, oracle refs to self."""
        self._oracle_agents = list(agents_list)
        self._oracle_by_name = {a.name: a for a in agents_list}
        # Only public table seat names are passed to tracker (ZERO secret info!)
        self.tracker.set_players_order([a.name for a in agents_list])

    def on_rules(self, ruleset):
        super().on_rules(ruleset)
        self.tracker.on_rules(ruleset)

    def init_tiles(self, l):
        super().init_tiles(l)
        self.tracker.reset(cur=l)

    def add(self, t):
        res = super().add(t)
        self.tracker.on_add(t, cur_after=self.cur)
        return res

    def handle_msg(self, msg):
        res = super().handle_msg(msg)
        self.tracker.on_msg(msg, own_melds=self.melds, cur_now=self.cur)
        return res

    def respond_peng(self, tile_val, context=None):
        self.tracker.flush_self_discard_safe()
        return super().respond_peng(tile_val, context=context)

    def respond_gang(self, tile_val, context=None):
        self.tracker.flush_self_discard_safe()
        return super().respond_gang(tile_val, context=context)

    def _verify_tracker_parity(self) -> None:
        self.n_mask_checks += 1
        if self.tracker.post_lock_safe_mask != self.post_lock_safe_mask:
            self.n_mask_mismatches += 1
        if self.tracker.wall_rem != self.wall_rem:
            self.n_wall_mismatches += 1
        if self.tracker.used != self.used:
            self.n_used_mismatches += 1
        for opp_name, expected_decl in self.opp_decl_tile.items():
            self.n_decl_checks += 1
            if self.tracker.get_opp(opp_name).decl_tile != expected_decl:
                self.n_decl_mismatches += 1

    def next(self):
        # Always collect on every unlocked discard decision (never skip via _cached_next)
        self._cached_next = None
        self._sync_own_melds()
        self.tracker.sync_own_state(self.cur, self.melds)

        if self.verify_parity:
            self._verify_tracker_parity()

        self.n_decisions += 1
        c14 = self._cur_c34()
        om34 = self._own_meld_c34()
        u34 = self._used_c34()
        n_melds = len(self.melds)
        nt = self.n_tiles
        P = self._build_v2_params(assume_locked=True)

        # ---- 1. Exact V2ScoreDPAgent discard evaluation ----
        out_ev, out_has_wait, out_live_waits, out_p_win = fast_core.v2_score_discards_c34(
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
        best_push_idx = -1
        best_push_val = -1e18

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

            val = surv * (ev_win + opp_tsumo_save - future_di) - e_ron_loss[i] - e_daiminkan[i]
            ev_push[i] = val
            if val > best_push_val + 1e-12 or (abs(val - best_push_val) <= 1e-12 and i > best_push_idx):
                best_push_val = val
                best_push_idx = i

        chosen_idx = best_push_idx
        if (self.enable_defense and self.enable_betaori
                and total_p_tp > 0.25
                and best_push_val < self.betaori_threshold * U):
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

        # ---- 2. Collect Datasets 1, 2, 3 before mutating hand ----
        if self._oracle_agents is not None:
            self._record_decision_samples(
                c14=c14,
                om34=om34,
                in_hand_idxs=in_hand_idxs,
                chosen_idx=chosen_idx,
                out_ev=out_ev,
                out_live_waits=out_live_waits,
                out_p_win=out_p_win,
                e_ron_loss=e_ron_loss,
                p_ron_any=p_ron_any,
                e_daiminkan=e_daiminkan,
                threat=threat,
                ev_push=ev_push,
                P_ron=P,
            )

        chosen_tile = _I2T[chosen_idx]
        self._record_self_discard(chosen_tile)
        self.tracker.on_self_discard(chosen_tile, cur_after=self.cur)
        return chosen_tile

    def _record_decision_samples(
        self,
        *,
        c14,
        om34,
        in_hand_idxs: List[int],
        chosen_idx: int,
        out_ev,
        out_live_waits,
        out_p_win,
        e_ron_loss,
        p_ron_any,
        e_daiminkan,
        threat,
        ev_push,
        P_ron,
    ) -> None:
        nt = self.n_tiles
        n_melds = len(self.melds)
        c_hand_list = [int(c14[i]) for i in range(34)]
        om_list = [int(om34[i]) for i in range(34)]
        vis = self.tracker.visible_counts(self.cur)

        legal_mask = np.zeros((34,), dtype=np.uint8)
        for i in in_hand_idxs:
            legal_mask[i] = 1

        # ---- Oracle labels across 3 CCW opponents ----
        opps_ccw = self.tracker.opponents_ccw()
        aux_ron_34 = np.zeros((34,), dtype=np.uint8)
        aux_opp_waits = np.zeros((3, 34), dtype=np.uint8)
        aux_dmk_34 = np.zeros((34,), dtype=np.uint8)
        has_locked = 1 if self.locked_opps else 0

        for oi, opp_name in enumerate(opps_ccw[:3]):
            opp_ag = self._oracle_by_name.get(opp_name)
            if opp_ag is None:
                continue
            opp_is_locked = opp_name in self.locked_opps

            # Compute exact oracle waits & yaku multipliers
            waits_34, mults_34, opp_c34 = _oracle_opp_waits_and_mults(opp_ag, P_ron)
            aux_opp_waits[oi] = waits_34

            if opp_is_locked:
                y_ron_34 = waits_34
                y_mult_34 = mults_34
                aux_ron_34 |= y_ron_34
                y_dmk_34 = np.zeros((34,), dtype=np.uint8)
                y_peng_34 = np.zeros((34,), dtype=np.uint8)
            else:
                y_ron_34 = np.zeros((34,), dtype=np.uint8)
                y_mult_34 = np.zeros((34,), dtype=np.uint8)
                y_dmk_34 = np.zeros((34,), dtype=np.uint8)
                y_peng_34 = np.zeros((34,), dtype=np.uint8)
                can_dmk_wall = (self.wall_rem > 0)
                for t in range(nt):
                    cnt_t = int(opp_c34[t])
                    if cnt_t >= 2:
                        y_peng_34[t] = 1
                        if cnt_t == 3 and can_dmk_wall:
                            y_dmk_34[t] = 1
                aux_dmk_34 |= y_dmk_34

            # Compute heuristic priors once for this opponent
            want_ron_tab = opp_is_locked
            want_claim_tab = (not opp_is_locked) and (self._rng.random() < self.claim_subsample)
            want_seq = opp_is_locked or (self._rng.random() < self.seq_unlocked_subsample)

            if want_ron_tab or want_claim_tab or want_seq:
                heur_priors = _compute_heur_priors_for_opp(
                    self.tracker, self, opp_name, vis, c_hand_list
                )

                if want_ron_tab:
                    X_r = extract_opp_tile_risk_features(
                        self.tracker, self, opp_name, in_hand_idxs, heur_priors=heur_priors
                    )
                    idx_arr = np.array(in_hand_idxs, dtype=np.int64)
                    self.buf_ron_X.append(X_r)
                    self.buf_ron_y.append(y_ron_34[idx_arr])
                    self.buf_ron_mult.append(y_mult_34[idx_arr])
                    self.buf_ron_heur.append(
                        np.array([heur_priors[0][t] for t in in_hand_idxs], dtype=np.float32)
                    )

                if want_claim_tab:
                    X_c = extract_opp_tile_risk_features(
                        self.tracker, self, opp_name, in_hand_idxs, heur_priors=heur_priors
                    )
                    idx_arr = np.array(in_hand_idxs, dtype=np.int64)
                    self.buf_claim_X.append(X_c)
                    self.buf_claim_dmk.append(y_dmk_34[idx_arr])
                    self.buf_claim_peng.append(y_peng_34[idx_arr])
                    self.buf_claim_heur.append(
                        np.array([heur_priors[2][t] for t in in_hand_idxs], dtype=np.float32)
                    )

                if want_seq:
                    st, sm, tf, gf = extract_opp_seq_features(
                        self.tracker, opp_name, max_seq=self.max_seq,
                        agent=self, heur_priors=heur_priors,
                    )
                    self.buf_seq_tiles.append(st)
                    self.buf_seq_meta.append(sm)
                    self.buf_seq_tile_feats.append(tf.astype(np.float16))
                    self.buf_seq_glob.append(gf)
                    self.buf_seq_y_ron.append(y_ron_34)
                    self.buf_seq_y_mult.append(y_mult_34)
                    self.buf_seq_mask_hand.append(legal_mask.copy())
                    self.buf_seq_y_dmk.append(y_dmk_34)
                    self.buf_seq_y_peng.append(y_peng_34)
                    self.buf_seq_locked.append(1 if opp_is_locked else 0)

        # ---- Dataset 2: Route 1B Post-Discard State Value ----
        lib = fast_core._get_lib()
        allow_7p_i = 1 if (self.cfg.allow_seven_pairs and n_melds == 0) else 0
        c14[chosen_idx] -= 1
        sh_gen = int(lib.fc_shanten_general(c14, n_melds))
        sh_7p = int(lib.fc_shanten_7p(c14, n_melds)) if allow_7p_i else 99
        sh_min = sh_gen if sh_gen < sh_7p else sh_7p
        sh_tt = int(lib.fc_shanten_toitoi_v2(c14, n_melds, int(bool(self.has_chi)), nt))
        sh_qys = min(
            int(lib.fc_shanten_chinitsu(c14, n_melds, self.own_meld_suits_mask, s, allow_7p_i))
            for s in range(3)
        )
        sh_detail = {'min': sh_min, 'gen': sh_gen, '7p': sh_7p, 'tt': sh_tt, 'qys': sh_qys}

        val_feat = extract_post_discard_value_features(
            self,
            c14,
            self.used,
            sh_detail,
            float(out_ev[chosen_idx]),
            float(out_p_win[chosen_idx]),
            int(out_live_waits[chosen_idx]),
            e_ron_loss,
            p_ron_any,
            e_daiminkan,
            threat,
            tracker=self.tracker,
            tile_idx=chosen_idx,
            ev_push_this=float(ev_push[chosen_idx]),
        )
        c14[chosen_idx] += 1

        self.buf_val_X.append(val_feat)
        self.buf_val_voff.append(float(out_ev[chosen_idx]))

        # ---- Dataset 3: Route 3 E2E Spatial Tensor ----
        e2e_planes, e2e_glob = extract_e2e_features(
            self.tracker, c_hand_list, om_list, legal_mask
        )
        self.buf_e2e_planes.append(e2e_planes.astype(np.float16))
        self.buf_e2e_glob.append(e2e_glob)
        self.buf_e2e_legal.append(legal_mask)
        self.buf_e2e_action.append(int(chosen_idx))
        self.buf_e2e_aux_ron.append(aux_ron_34)
        self.buf_e2e_aux_opp_waits.append(aux_opp_waits)
        self.buf_e2e_aux_dmk.append(aux_dmk_34)
        self.buf_e2e_has_locked.append(has_locked)


# ---------------------------------------------------------------------------
# Worker: run a chunk of games and pack into numpy arrays
# ---------------------------------------------------------------------------


def _build_game_agents(
    game_idx: int,
    seed: int,
    claim_subsample: float,
    seq_unlocked_subsample: float,
    max_seq: int,
    verify_parity: bool,
) -> Tuple[DataCollectorV2Agent, List[Any]]:
    rng = random.Random(seed ^ 0x9E3779B9)
    collector = DataCollectorV2Agent(
        name='P0_Collector',
        rng=rng,
        claim_subsample=claim_subsample,
        seq_unlocked_subsample=seq_unlocked_subsample,
        max_seq=max_seq,
        verify_parity=verify_parity,
    )
    # 60% 4x V2ScoreDP, 20% V2ScoreDP + V2Greedy + Eval2PlusV2, 20% Eps-V2ScoreDP
    bucket = game_idx % 10
    if bucket < 6:
        opps = [
            V2ScoreDPAgent('P1_V2DP', verbose=False),
            V2ScoreDPAgent('P2_V2DP', verbose=False),
            V2ScoreDPAgent('P3_V2DP', verbose=False),
        ]
    elif bucket < 8:
        opps = [
            V2ScoreDPAgent('P1_V2DP', verbose=False),
            V2FastGreedyAgent('P2_V2Greedy', verbose=False),
            Eval2PlusMeldV2('P3_Eval2PlusV2', verbose=False),
        ]
        rng.shuffle(opps)
        # Ensure unique names matching shuffled seats
        for k, ag in enumerate(opps, start=1):
            ag.name = f'P{k}_{ag.name.split("_", 1)[-1]}'
    else:
        opps = [
            _EpsV2ScoreDPAgent('P1_EpsDP', random.Random(seed * 31 + 1), eps=0.15, close_delta=0.25),
            _EpsV2ScoreDPAgent('P2_EpsDP', random.Random(seed * 31 + 2), eps=0.15, close_delta=0.25),
            _EpsV2ScoreDPAgent('P3_EpsDP', random.Random(seed * 31 + 3), eps=0.15, close_delta=0.25),
        ]

    return collector, [collector] + opps


def _run_worker_batch(args: Tuple[int, int, int, float, float, int, bool]) -> Dict[str, Any]:
    start_idx, n_games, seed_start, claim_sub, seq_unl_sub, max_seq, verify_parity = args
    fast_core.init()

    # Batch accumulators
    ron_X, ron_y, ron_m, ron_h = [], [], [], []
    claim_X, claim_d, claim_p, claim_h = [], [], [], []

    seq_tiles, seq_meta, seq_tf, seq_glob = [], [], [], []
    seq_yr, seq_ym, seq_mh, seq_yd, seq_yp, seq_lck = [], [], [], [], [], []

    val_X, val_ws, val_ts, val_won, val_di, val_voff = [], [], [], [], [], []

    e2e_planes, e2e_glob, e2e_legal, e2e_act = [], [], [], []
    e2e_ron, e2e_waits, e2e_dmk, e2e_val, e2e_hl = [], [], [], [], []

    stats = {
        'n_games': 0,
        'n_decisions': 0,
        'n_mask_checks': 0,
        'n_mask_mismatches': 0,
        'n_decl_checks': 0,
        'n_decl_mismatches': 0,
        'n_wall_mismatches': 0,
        'n_used_mismatches': 0,
        'n_gang_score_checks': 0,
        'n_gang_score_mismatches': 0,
    }

    for off in range(n_games):
        g_idx = start_idx + off
        seed = seed_start + g_idx
        collector, agents = _build_game_agents(
            g_idx, seed, claim_sub, seq_unl_sub, max_seq, verify_parity
        )

        def _on_start(state, _cfg, _col=collector):
            _col.attach_oracle(state['agents'])
            return state

        hook = RuleHook(name='ml_v2_oracle_attach', on_game_start=_on_start)
        ruleset = RuleSet(JINBEI_V2, hooks=[hook])
        res = play_game(agents, seed=seed, rules=ruleset)

        # Backfill terminal scores for Value & E2E datasets
        my_seat = res['players_order'].index(collector.name)
        win_score = float(res['win_scores'][my_seat])
        total_score = float(res['scores'][my_seat])
        won = 1 if (res['winner'] == collector.name) else 0
        dealin = 1 if (res['win_type'] == 'ron' and res.get('dealer') == collector.name) else 0

        # Verify exact gang score tracking at game end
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
        stats['n_decisions'] += collector.n_decisions
        stats['n_mask_checks'] += collector.n_mask_checks
        stats['n_mask_mismatches'] += collector.n_mask_mismatches
        stats['n_decl_checks'] += collector.n_decl_checks
        stats['n_decl_mismatches'] += collector.n_decl_mismatches
        stats['n_wall_mismatches'] += collector.n_wall_mismatches
        stats['n_used_mismatches'] += collector.n_used_mismatches

        # Append Risk Ron
        if collector.buf_ron_X:
            ron_X.extend(collector.buf_ron_X)
            ron_y.extend(collector.buf_ron_y)
            ron_m.extend(collector.buf_ron_mult)
            ron_h.extend(collector.buf_ron_heur)

        # Append Risk Claim
        if collector.buf_claim_X:
            claim_X.extend(collector.buf_claim_X)
            claim_d.extend(collector.buf_claim_dmk)
            claim_p.extend(collector.buf_claim_peng)
            claim_h.extend(collector.buf_claim_heur)

        # Append Risk Seq
        if collector.buf_seq_tiles:
            seq_tiles.extend(collector.buf_seq_tiles)
            seq_meta.extend(collector.buf_seq_meta)
            seq_tf.extend(collector.buf_seq_tile_feats)
            seq_glob.extend(collector.buf_seq_glob)
            seq_yr.extend(collector.buf_seq_y_ron)
            seq_ym.extend(collector.buf_seq_y_mult)
            seq_mh.extend(collector.buf_seq_mask_hand)
            seq_yd.extend(collector.buf_seq_y_dmk)
            seq_yp.extend(collector.buf_seq_y_peng)
            seq_lck.extend(collector.buf_seq_locked)

        # Append Value
        n_v = len(collector.buf_val_X)
        if n_v > 0:
            val_X.extend(collector.buf_val_X)
            val_voff.extend(collector.buf_val_voff)
            val_ws.extend([win_score] * n_v)
            val_ts.extend([total_score] * n_v)
            val_won.extend([won] * n_v)
            val_di.extend([dealin] * n_v)

        # Append E2E
        n_e = len(collector.buf_e2e_planes)
        if n_e > 0:
            e2e_planes.extend(collector.buf_e2e_planes)
            e2e_glob.extend(collector.buf_e2e_glob)
            e2e_legal.extend(collector.buf_e2e_legal)
            e2e_act.extend(collector.buf_e2e_action)
            e2e_ron.extend(collector.buf_e2e_aux_ron)
            e2e_waits.extend(collector.buf_e2e_aux_opp_waits)
            e2e_dmk.extend(collector.buf_e2e_aux_dmk)
            e2e_val.extend([total_score] * n_e)
            e2e_hl.extend(collector.buf_e2e_has_locked)

    f_risk = len(TILE_RISK_FEAT_NAMES)
    f_val = len(VALUE_FEAT_NAMES)
    f_seq_t = len(OPP_SEQ_TILE_FEAT_NAMES)
    f_seq_g = len(OPP_SEQ_GLOB_FEAT_NAMES)

    return {
        'stats': stats,
        'ron': {
            'X_ron': np.concatenate(ron_X, axis=0) if ron_X else np.zeros((0, f_risk), dtype=np.float32),
            'y_ron': np.concatenate(ron_y, axis=0) if ron_y else np.zeros((0,), dtype=np.uint8),
            'y_ron_mult': np.concatenate(ron_m, axis=0) if ron_m else np.zeros((0,), dtype=np.uint8),
            'heur_ron': np.concatenate(ron_h, axis=0) if ron_h else np.zeros((0,), dtype=np.float32),
        },
        'claim': {
            'X_claim': np.concatenate(claim_X, axis=0) if claim_X else np.zeros((0, f_risk), dtype=np.float32),
            'y_dmk': np.concatenate(claim_d, axis=0) if claim_d else np.zeros((0,), dtype=np.uint8),
            'y_peng': np.concatenate(claim_p, axis=0) if claim_p else np.zeros((0,), dtype=np.uint8),
            'heur_dmk': np.concatenate(claim_h, axis=0) if claim_h else np.zeros((0,), dtype=np.float32),
        },
        'seq': {
            'seq_tiles': np.stack(seq_tiles, axis=0) if seq_tiles else np.zeros((0, max_seq), dtype=np.int64),
            'seq_meta': np.stack(seq_meta, axis=0) if seq_meta else np.zeros((0, max_seq, 5), dtype=np.float32),
            'tile_feats': np.stack(seq_tf, axis=0) if seq_tf else np.zeros((0, 34, f_seq_t), dtype=np.float16),
            'glob_feats': np.stack(seq_glob, axis=0) if seq_glob else np.zeros((0, f_seq_g), dtype=np.float32),
            'y_ron_34': np.stack(seq_yr, axis=0) if seq_yr else np.zeros((0, 34), dtype=np.uint8),
            'y_mult_34': np.stack(seq_ym, axis=0) if seq_ym else np.zeros((0, 34), dtype=np.uint8),
            'mask_in_hand_34': np.stack(seq_mh, axis=0) if seq_mh else np.zeros((0, 34), dtype=np.uint8),
            'y_dmk_34': np.stack(seq_yd, axis=0) if seq_yd else np.zeros((0, 34), dtype=np.uint8),
            'y_peng_34': np.stack(seq_yp, axis=0) if seq_yp else np.zeros((0, 34), dtype=np.uint8),
            'opp_is_locked': np.array(seq_lck, dtype=np.uint8),
        },
        'val': {
            'X_val': np.stack(val_X, axis=0) if val_X else np.zeros((0, f_val), dtype=np.float32),
            'y_win_score': np.array(val_ws, dtype=np.float32),
            'y_total_score': np.array(val_ts, dtype=np.float32),
            'y_won': np.array(val_won, dtype=np.uint8),
            'y_dealin': np.array(val_di, dtype=np.uint8),
            'v_off_dp': np.array(val_voff, dtype=np.float32),
        },
        'e2e': {
            'e2e_tile_planes': np.stack(e2e_planes, axis=0) if e2e_planes else np.zeros((0, E2E_TILE_CHANNELS, 34), dtype=np.float16),
            'e2e_glob': np.stack(e2e_glob, axis=0) if e2e_glob else np.zeros((0, E2E_GLOB_DIM), dtype=np.float32),
            'e2e_legal_mask': np.stack(e2e_legal, axis=0) if e2e_legal else np.zeros((0, 34), dtype=np.uint8),
            'e2e_action': np.array(e2e_act, dtype=np.int64),
            'e2e_aux_ron': np.stack(e2e_ron, axis=0) if e2e_ron else np.zeros((0, 34), dtype=np.uint8),
            'e2e_aux_opp_waits': np.stack(e2e_waits, axis=0) if e2e_waits else np.zeros((0, 3, 34), dtype=np.uint8),
            'e2e_aux_dmk': np.stack(e2e_dmk, axis=0) if e2e_dmk else np.zeros((0, 34), dtype=np.uint8),
            'e2e_aux_value': np.array(e2e_val, dtype=np.float32),
            'e2e_has_locked': np.array(e2e_hl, dtype=np.uint8),
        },
    }


def _merge_dicts(parts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = list(parts[0].keys())
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


def _check_finite(name: str, data: Dict[str, np.ndarray]) -> None:
    for k, arr in data.items():
        if np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                raise AssertionError(f'Non-finite value found in {name}.{k}!')


def generate_datasets(
    n_games: int = 6000,
    workers: int = 8,
    seed_start: int = 200000,
    out_dir: str = 'output/ml_v2',
    claim_subsample: float = 0.08,
    seq_unlocked_subsample: float = 0.333,
    max_seq: int = 24,
    verify_parity: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)

    # Split into balanced worker batches (aim for ~4 batches per worker for load balance)
    n_workers = max(1, int(workers))
    n_batches = min(n_games, max(n_workers, n_workers * 4))
    base_sz = n_games // n_batches
    rem = n_games % n_batches
    tasks = []
    cursor = 0
    for b in range(n_batches):
        cnt = base_sz + (1 if b < rem else 0)
        if cnt > 0:
            tasks.append((cursor, cnt, seed_start, claim_subsample, seq_unlocked_subsample, max_seq, verify_parity))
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

    # Aggregate stats
    tot_stats: Dict[str, int] = {}
    for r in results:
        for k, v in r['stats'].items():
            tot_stats[k] = tot_stats.get(k, 0) + v

    ron_data = _merge_dicts([r['ron'] for r in results])
    claim_data = _merge_dicts([r['claim'] for r in results])
    seq_data = _merge_dicts([r['seq'] for r in results])
    val_data = _merge_dicts([r['val'] for r in results])
    e2e_data = _merge_dicts([r['e2e'] for r in results])

    for ds_name, ds in (
        ('risk_ron', ron_data),
        ('risk_claim', claim_data),
        ('risk_seq', seq_data),
        ('state_value', val_data),
        ('e2e_dataset', e2e_data),
    ):
        _check_finite(ds_name, ds)

    # Save compressed .npz files
    paths = {
        'risk_ron': os.path.join(out_dir, 'risk_ron.npz'),
        'risk_claim': os.path.join(out_dir, 'risk_claim.npz'),
        'risk_seq': os.path.join(out_dir, 'risk_seq.npz'),
        'state_value': os.path.join(out_dir, 'state_value.npz'),
        'e2e_dataset': os.path.join(out_dir, 'e2e_dataset.npz'),
    }

    np.savez_compressed(
        paths['risk_ron'],
        **ron_data,
        feat_names=np.array(TILE_RISK_FEAT_NAMES),
    )
    np.savez_compressed(
        paths['risk_claim'],
        **claim_data,
        feat_names=np.array(TILE_RISK_FEAT_NAMES),
    )
    np.savez_compressed(
        paths['risk_seq'],
        **seq_data,
        tile_feat_names=np.array(OPP_SEQ_TILE_FEAT_NAMES),
        glob_feat_names=np.array(OPP_SEQ_GLOB_FEAT_NAMES),
    )
    np.savez_compressed(
        paths['state_value'],
        **val_data,
        feat_names=np.array(VALUE_FEAT_NAMES),
    )
    np.savez_compressed(paths['e2e_dataset'], **e2e_data)

    elapsed = time.time() - t0
    print('\n=== Data Generation Summary ===')
    print(f'Games: {tot_stats["n_games"]} | Decisions: {tot_stats["n_decisions"]} | Time: {elapsed:.2f}s ({tot_stats["n_games"] / max(elapsed, 1e-6):.1f} games/s)')
    if verify_parity:
        print(
            f'Parity checks: post_lock_safe_mask={tot_stats["n_mask_mismatches"]}/{tot_stats["n_mask_checks"]} mismatches, '
            f'decl_tile={tot_stats["n_decl_mismatches"]}/{tot_stats["n_decl_checks"]} mismatches, '
            f'wall_rem={tot_stats["n_wall_mismatches"]}, used={tot_stats["n_used_mismatches"]}, '
            f'gang_scores={tot_stats["n_gang_score_mismatches"]}/{tot_stats["n_gang_score_checks"]} mismatches'
        )

    for key, p in paths.items():
        sz_mb = os.path.getsize(p) / (1024.0 * 1024.0)
        ds = {'risk_ron': ron_data, 'risk_claim': claim_data, 'risk_seq': seq_data, 'state_value': val_data, 'e2e_dataset': e2e_data}[key]
        shapes = ', '.join(f'{k}:{tuple(v.shape)}({v.dtype})' for k, v in ds.items())
        print(f'  {os.path.basename(p)} ({sz_mb:.2f} MB): {shapes}')

    if ron_data['y_ron'].size > 0:
        print(f'  Ron positive rate: {ron_data["y_ron"].mean():.4f} (N={ron_data["y_ron"].size})')
    if claim_data['y_dmk'].size > 0:
        print(f'  Claim positive rates: dmk={claim_data["y_dmk"].mean():.5f}, peng={claim_data["y_peng"].mean():.4f} (N={claim_data["y_dmk"].size})')
    if val_data['y_total_score'].size > 0:
        print(
            f'  Value stats: mean_total={val_data["y_total_score"].mean():+.4f}, '
            f'won={val_data["y_won"].mean():.4f}, dealin={val_data["y_dealin"].mean():.4f} (N={val_data["y_total_score"].size})'
        )

    return {'stats': tot_stats, 'paths': paths, 'elapsed': elapsed}


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Generate jinbei_v2 ML datasets (Routes 1A, 1A-NN, 1B, 3).')
    parser.add_argument('--n-games', type=int, default=6000, help='Number of games to simulate.')
    parser.add_argument('--workers', type=int, default=8, help='Multiprocessing worker count.')
    parser.add_argument('--seed-start', type=int, default=200000, help='Starting random seed.')
    parser.add_argument('--out-dir', type=str, default='output/ml_v2', help='Output directory for .npz files.')
    parser.add_argument('--claim-subsample', type=float, default=0.08, help='Subsample rate for unlocked claim tabular rows.')
    parser.add_argument('--seq-unlocked-subsample', type=float, default=0.333, help='Subsample rate for unlocked seq rows.')
    parser.add_argument('--max-seq', type=int, default=24, help='Max opponent discard sequence length.')
    parser.add_argument('--no-verify', action='store_true', help='Disable per-step tracker parity checks.')
    args = parser.parse_args(argv)

    generate_datasets(
        n_games=args.n_games,
        workers=args.workers,
        seed_start=args.seed_start,
        out_dir=args.out_dir,
        claim_subsample=args.claim_subsample,
        seq_unlocked_subsample=args.seq_unlocked_subsample,
        max_seq=args.max_seq,
        verify_parity=(not args.no_verify),
    )


if __name__ == '__main__':
    main()
