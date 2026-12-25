# -*- coding: utf-8 -*-
"""Counterfactual Paired Rollout Data Generator for Route 2 (`jinbei_v2`).

Generates low-variance, unbiased POMDP counterfactual advantage datasets by
running Common-Random-Numbers (CRN) paired suffix rollouts across competing
actions from exact mid-game `V2ScoreDPAgent` snapshots using `V2FastGreedyAgent`.

Exports pure, read-only observable feature extractors that can be imported
directly at inference time by `route2_agent.py`:
  - `DISCARD_CF_FEAT_NAMES`, `extract_discard_cand_features(agent, da, cand_row, rank_idx)`
  - `PENG_CF_FEAT_NAMES`, `extract_peng_features(agent, tile_val, pa)`
  - `TENPAI_CF_FEAT_NAMES`, `extract_tenpai_features(agent, hand13, ta)`

Completely independent of `algo/ml/features.py`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from agent import Message
from algo.agents.v2_rule_agent import (
    V2FastGreedyAgent,
    V2ScoreDPAgent,
    _V2TrackedAgent,
    _suit_of_idx,
)
from algo.eval import fast_core
from driver.engine import (
    _Wall,
    _build_result,
    _check_meld_claims,
    _check_ron_claims,
    _claim_ankan,
    _claim_daiminkan,
    _claim_peng,
    _notify_meld,
    _self_gang_candidates,
    _upgrade_peng_to_buhang,
)
from rules.presets import JINBEI_V2
from rules.ruleset import RuleSet, meld_counts_from_melds, resolve_ruleset
from rules.yaku import HandContext

_T2I = fast_core.TILE_TO_IDX
_I2T = fast_core.IDX_TO_TILE


# ---------------------------------------------------------------------------
# Feature schemas (exported for training & inference)
# ---------------------------------------------------------------------------

DISCARD_CF_FEAT_NAMES: Tuple[str, ...] = (
    # Candidate V2ScoreDP breakdown (10)
    'ev_off',
    'p_win',
    'p_ron',
    'e_ron_loss',
    'e_daiminkan',
    'future_di',
    'tsumo_save',
    'ev_push',
    'live_waits',
    'has_legal_wait',
    # Relative to best candidate in this hand (6)
    'rel_ev_push',
    'rel_ev_off',
    'rel_p_win',
    'rel_p_ron',
    'rel_e_ron_loss',
    'rank_idx',
    # Shanten breakdown (6)
    'sh_min',
    'sh_gen',
    'sh_7p',
    'sh_tt',
    'sh_qys',
    'sh_delta_vs_hand',
    # Tile properties (9)
    'is_honor',
    'is_terminal',
    'dist_from_5',
    'copies_in_hand',
    'vis_count',
    'is_abs_safe_all_locked',
    'is_opp_genbutsu_any',
    'is_post_lock_suji_any',
    'kabe_min_adj',
    # Post-discard closed hand shape (6)
    'n_pairs_after',
    'n_triplets_after',
    'n_safe_tiles_remaining',
    'min_p_ron_remaining',
    'max_suit_cnt_after',
    'n_honors_after',
    # Game context (8)
    'wall_rem_norm',
    'n_melds',
    'n_locked_opps',
    'is_betaori_mode',
    'total_p_tp',
    'weighted_push_cost',
    'own_gang_score',
    'max_opp_gang_score',
)

PENG_CF_FEAT_NAMES: Tuple[str, ...] = (
    'ev_pass_net',
    'ev_claim_net',
    'ev_diff',
    'flex_cost',
    'buhang_opt',
    'enters_tenpai',
    'is_honor',
    'is_terminal',
    'dist_from_5',
    'vis_count',
    'wall_rem_norm',
    'n_melds',
    'n_locked_opps',
    'total_p_tp',
    'locked_avg_f_sum',
    'sh_before',
    'sh_tt_before',
    'sh_qys_before',
    'n_pairs_before',
    'n_triplets_before',
    'n_safe_after_peng',
    'own_gang_score',
)

TENPAI_CF_FEAT_NAMES: Tuple[str, ...] = (
    'ev_lock_net',
    'ev_alt_net',
    'ev_diff',
    'ev_fold',
    'live_copies',
    'n_wait_types',
    'avg_wait_mult',
    'max_wait_mult',
    'wall_rem_norm',
    'n_melds',
    'n_locked_opps',
    'total_p_tp',
    'locked_avg_f_sum',
    'n_abs_safe_in_hand',
    'is_7p_wait',
    'is_qys_wait',
    'own_gang_score',
    'max_opp_gang_score',
)


# ---------------------------------------------------------------------------
# Observable feature extraction helpers (100% read-only, zero external state)
# ---------------------------------------------------------------------------

def _observable_gang_scores(agent: _V2TrackedAgent) -> Tuple[float, float]:
    """Compute `(own_gang_score, max_opp_gang_score)` purely from observable melds.

    Ankan (+3*ankan_each / -ankan_each) and buhang (+3*buhang_each / -buhang_each)
    are exact; daiminkan (+daiminkan_score to ganger) distributes its expected
    -daiminkan_score/3 across the other 3 seats so train & inference match 100%.
    """
    cfg = agent.cfg
    ak_each = float(cfg.ankan_score_each)
    bh_each = float(cfg.buhang_score_each)
    dm_pts = float(cfg.daiminkan_score)

    own_ak = 0
    own_bh = 0
    own_dm = 0
    for mtype, _ in agent.melds:
        if mtype == 'ankan':
            own_ak += 1
        elif mtype == 'buhang':
            own_bh += 1
        elif mtype in ('daiminkan', 'gang'):
            own_dm += 1

    opp_names = list(
        set(agent.opp_open_melds.keys())
        | set(agent.opp_n_ankan.keys())
        | set(agent.opp_discards.keys())
        | set(agent.locked_opps)
    )
    opp_names = [p for p in opp_names if p != agent.name]
    while len(opp_names) < 3:
        opp_names.append(f'__unseen_{len(opp_names)}')

    opp_ak: Dict[str, int] = {}
    opp_bh: Dict[str, int] = {}
    opp_dm: Dict[str, int] = {}
    tot_ak = own_ak
    tot_bh = own_bh
    tot_dm = own_dm
    for p in opp_names:
        ak = int(agent.opp_n_ankan.get(p, 0))
        bh = 0
        dm = 0
        for mtype, _ in agent.opp_open_melds.get(p, ()):
            if mtype == 'buhang':
                bh += 1
            elif mtype in ('daiminkan', 'gang'):
                dm += 1
        opp_ak[p] = ak
        opp_bh[p] = bh
        opp_dm[p] = dm
        tot_ak += ak
        tot_bh += bh
        tot_dm += dm

    own_score = (
        3.0 * ak_each * own_ak - ak_each * (tot_ak - own_ak)
        + 3.0 * bh_each * own_bh - bh_each * (tot_bh - own_bh)
        + dm_pts * own_dm - (dm_pts / 3.0) * (tot_dm - own_dm)
    )

    max_opp = -1e9
    for p in opp_names:
        sc = (
            3.0 * ak_each * opp_ak[p] - ak_each * (tot_ak - opp_ak[p])
            + 3.0 * bh_each * opp_bh[p] - bh_each * (tot_bh - opp_bh[p])
            + dm_pts * opp_dm[p] - (dm_pts / 3.0) * (tot_dm - opp_dm[p])
        )
        if sc > max_opp:
            max_opp = sc
    if max_opp < -1e8:
        max_opp = 0.0
    return float(own_score), float(max_opp)


def _post_lock_suji_score(agent: _V2TrackedAgent, t_idx: int) -> float:
    """Return max post-lock suji coverage in [0.0, 1.0] across locked opponents."""
    if t_idx >= 27 or not agent.locked_opps:
        return 0.0
    r = t_idx % 9
    best = 0.0
    for k in agent.locked_opps:
        mask_k = agent.post_lock_safe_mask.get(k, 0)
        if not mask_k:
            continue
        if r < 3:
            s = 1.0 if ((mask_k >> (t_idx + 3)) & 1) else 0.0
        elif r > 5:
            s = 1.0 if ((mask_k >> (t_idx - 3)) & 1) else 0.0
        else:
            lo = 0.5 if ((mask_k >> (t_idx - 3)) & 1) else 0.0
            hi = 0.5 if ((mask_k >> (t_idx + 3)) & 1) else 0.0
            s = lo + hi
        if s > best:
            best = s
    return best


def _kabe_min_adj(vis: Sequence[int], t_idx: int) -> float:
    """Minimum unseen copies among adjacent suited tiles (4.0 for honors)."""
    if t_idx >= 27:
        return 4.0
    r = t_idx % 9
    adj = []
    if r > 0:
        adj.append(max(0, 4 - vis[t_idx - 1]))
    if r < 8:
        adj.append(max(0, 4 - vis[t_idx + 1]))
    return float(min(adj)) if adj else 4.0


def extract_discard_cand_features(
    agent: V2ScoreDPAgent,
    da: dict,
    cand_row: dict,
    rank_idx: int,
) -> np.ndarray:
    """Extract float32 feature vector (len=45) for one discard candidate."""
    cands = da['discard_candidates']
    best_push_ev = max(float(c['ev_push']) for c in cands)
    max_ev_off = max(float(c['ev_off']) for c in cands)
    max_p_win = max(float(c['p_win']) for c in cands)
    min_p_ron = min(float(c['p_ron']) for c in cands)
    min_e_ron_loss = min(float(c['e_ron_loss']) for c in cands)

    p_ron_by_idx = [0.0] * 34
    for c in cands:
        p_ron_by_idx[_T2I[c['tile']]] = float(c['p_ron'])

    tile_val = int(cand_row['tile'])
    t_idx = _T2I[tile_val]

    ev_off = float(cand_row['ev_off'])
    p_win = float(cand_row['p_win'])
    p_ron = float(cand_row['p_ron'])
    e_ron_loss = float(cand_row['e_ron_loss'])
    e_daiminkan = float(cand_row['e_daiminkan'])
    future_di = float(cand_row['future_di'])
    tsumo_save = float(cand_row['tsumo_save'])
    ev_push = float(cand_row['ev_push'])
    live_waits = float(cand_row['live_waits'])
    has_legal_wait = 1.0 if cand_row['has_legal_wait'] else 0.0

    sh = cand_row['shanten']
    hs = da['hand_shanten']
    hand_sh_min = min(int(hs['general']), int(hs['seven_pairs']))
    sh_min = float(min(8, int(sh['min'])))
    sh_gen = float(min(8, int(sh['gen'])))
    sh_7p = float(min(8, int(sh['7p'])))
    sh_tt = float(min(8, int(sh['tt'])))
    sh_qys = float(min(8, int(sh['qys'])))
    sh_delta_vs_hand = float(int(sh['min']) - hand_sh_min)

    c14 = [0] * 34
    for t in agent.cur:
        c14[_T2I[t]] += 1
    vis = [min(4, c14[k] + agent.used[k]) for k in range(34)]

    is_honor = 1.0 if t_idx >= 27 else 0.0
    is_terminal = 1.0 if (t_idx < 27 and (t_idx % 9) in (0, 8)) else 0.0
    dist_from_5 = 5.0 if t_idx >= 27 else float(abs((t_idx % 9) - 4))
    copies_in_hand = float(c14[t_idx])
    vis_count = float(vis[t_idx])

    locked_opps = agent.locked_opps
    is_abs_safe_all_locked = (
        1.0
        if (
            locked_opps
            and all(
                bool((agent.post_lock_safe_mask.get(k, 0) >> t_idx) & 1)
                for k in locked_opps
            )
        )
        else 0.0
    )
    if locked_opps:
        is_opp_genbutsu_any = (
            1.0
            if any(tile_val in agent.opp_discards_set.get(k, ()) for k in locked_opps)
            else 0.0
        )
    else:
        is_opp_genbutsu_any = (
            1.0
            if any(tile_val in dset for dset in agent.opp_discards_set.values())
            else 0.0
        )
    is_post_lock_suji_any = _post_lock_suji_score(agent, t_idx)
    kabe_min_adj = _kabe_min_adj(vis, t_idx)

    # Post-discard closed hand shape
    c14[t_idx] -= 1
    n_pairs_after = 0
    n_triplets_after = 0
    n_safe_tiles_remaining = 0
    min_p_ron_rem = 1.0
    has_rem = False
    suit_cnt = [0, 0, 0]
    n_honors_after = 0

    for k in range(34):
        ck = c14[k]
        if ck <= 0:
            continue
        has_rem = True
        if ck == 2:
            n_pairs_after += 1
        elif ck >= 3:
            n_triplets_after += 1
        pk = p_ron_by_idx[k]
        if pk < 0.015:
            n_safe_tiles_remaining += ck
        if pk < min_p_ron_rem:
            min_p_ron_rem = pk
        if k < 27:
            suit_cnt[k // 9] += ck
        else:
            n_honors_after += ck

    for _, mtile in agent.melds:
        s = _suit_of_idx(_T2I[mtile])
        if s < 3:
            suit_cnt[s] += 3

    if not has_rem:
        min_p_ron_rem = 0.0
    max_suit_cnt_after = float(max(suit_cnt))

    wall_rem_norm = float(agent.wall_rem) / float(max(1, agent._init_wall_rem))
    n_melds = float(len(agent.melds))
    n_locked_opps = float(len(locked_opps))
    is_betaori_mode = 1.0 if da['mode'] == 'BETAORI' else 0.0
    threat = da['threat']
    total_p_tp = float(threat['total_p_tp'])
    weighted_push_cost = float(threat['weighted_push_cost'])
    own_gs, max_opp_gs = _observable_gang_scores(agent)

    return np.array(
        [
            ev_off,
            p_win,
            p_ron,
            e_ron_loss,
            e_daiminkan,
            future_di,
            tsumo_save,
            ev_push,
            live_waits,
            has_legal_wait,
            ev_push - best_push_ev,
            ev_off - max_ev_off,
            p_win - max_p_win,
            p_ron - min_p_ron,
            e_ron_loss - min_e_ron_loss,
            float(rank_idx),
            sh_min,
            sh_gen,
            sh_7p,
            sh_tt,
            sh_qys,
            sh_delta_vs_hand,
            is_honor,
            is_terminal,
            dist_from_5,
            copies_in_hand,
            vis_count,
            is_abs_safe_all_locked,
            is_opp_genbutsu_any,
            is_post_lock_suji_any,
            kabe_min_adj,
            float(n_pairs_after),
            float(n_triplets_after),
            float(n_safe_tiles_remaining),
            float(min_p_ron_rem),
            max_suit_cnt_after,
            float(n_honors_after),
            wall_rem_norm,
            n_melds,
            n_locked_opps,
            is_betaori_mode,
            total_p_tp,
            weighted_push_cost,
            own_gs,
            max_opp_gs,
        ],
        dtype=np.float32,
    )


def extract_peng_features(
    agent: V2ScoreDPAgent,
    tile_val: int,
    pa: dict,
) -> np.ndarray:
    """Extract float32 feature vector (len=22) for a peng decision."""
    saved_pending = agent._pending_self_discard_safe
    saved_mask = dict(agent.post_lock_safe_mask)
    try:
        agent._flush_self_discard_safe()
        agent._sync_own_melds()

        t_idx = _T2I[tile_val]
        n_melds = len(agent.melds)
        c13 = agent._cur_c34()
        hs = agent._compute_hand_shanten(c13, n_melds)

        sh_before = float(min(8, min(int(hs['general']), int(hs['seven_pairs']))))
        sh_tt_before = float(min(8, int(hs['toitoi'])))
        sh_qys_before = float(min(8, int(hs['chinitsu'])))

        n_pairs_before = 0
        n_triplets_before = 0
        for k in range(34):
            ck = c13[k]
            if ck == 2:
                n_pairs_before += 1
            elif ck >= 3:
                n_triplets_before += 1

        c_after = fast_core._CInt34()
        u_after_list = [0] * 34
        for k in range(34):
            c_after[k] = c13[k]
            u_after_list[k] = agent.used[k]
        if c_after[t_idx] >= 2:
            c_after[t_idx] -= 2
        u_after_list[t_idx] = min(4, u_after_list[t_idx] + 3)

        _, p_ron_any, _, threat = agent._estimate_opp_risks(c_after, u_after_list)
        total_p_tp, _, locked_avg_f_sum = threat

        n_safe_after = 0
        for k in range(agent.n_tiles):
            if c_after[k] > 0 and p_ron_any[k] < 0.015:
                n_safe_after += c_after[k]

        ev_pass_net = float(pa['ev_pass_net'])
        ev_claim_net = float(pa['ev_claim_net'])
        ev_diff = ev_claim_net - ev_pass_net
        flex_cost = float(pa['flex_cost'])
        buhang_opt = float(pa['buhang_opt'])
        enters_tenpai = 1.0 if pa['enters_tenpai'] else 0.0

        is_honor = 1.0 if t_idx >= 27 else 0.0
        is_terminal = 1.0 if (t_idx < 27 and (t_idx % 9) in (0, 8)) else 0.0
        dist_from_5 = 5.0 if t_idx >= 27 else float(abs((t_idx % 9) - 4))
        vis_count = float(min(4, c13[t_idx] + agent.used[t_idx] + 1))

        wall_rem_norm = float(agent.wall_rem) / float(max(1, agent._init_wall_rem))
        own_gs, _ = _observable_gang_scores(agent)

        return np.array(
            [
                ev_pass_net,
                ev_claim_net,
                ev_diff,
                flex_cost,
                buhang_opt,
                enters_tenpai,
                is_honor,
                is_terminal,
                dist_from_5,
                vis_count,
                wall_rem_norm,
                float(n_melds),
                float(len(agent.locked_opps)),
                float(total_p_tp),
                float(locked_avg_f_sum),
                sh_before,
                sh_tt_before,
                sh_qys_before,
                float(n_pairs_before),
                float(n_triplets_before),
                float(n_safe_after),
                own_gs,
            ],
            dtype=np.float32,
        )
    finally:
        agent._pending_self_discard_safe = saved_pending
        agent.post_lock_safe_mask = saved_mask


def extract_tenpai_features(
    agent: V2ScoreDPAgent,
    hand13: Sequence[int],
    ta: dict,
) -> np.ndarray:
    """Extract float32 feature vector (len=18) for a tenpai declaration decision."""
    agent._sync_own_melds()
    c13 = fast_core.tiles_to_c34(hand13)
    n_melds = len(agent.melds)

    ev_lock_net = float(ta['ev_lock_net'])
    ev_alt_net = float(ta['ev_alt_net'])
    ev_diff = ev_lock_net - ev_alt_net
    ev_fold = float(ta['ev_fold']) if ta['ev_fold'] is not None else -9.0
    live_copies = float(ta['live_copies'])

    waits = ta['waits']
    n_wait_types = float(len(waits))
    if waits:
        max_wait_mult = float(max(w['mult'] for w in waits))
        if live_copies > 0:
            avg_wait_mult = float(
                sum(w['live'] * w['mult'] for w in waits) / live_copies
            )
        else:
            avg_wait_mult = float(sum(w['mult'] for w in waits) / len(waits))
    else:
        avg_wait_mult = 1.0
        max_wait_mult = 1.0

    total_p_tp = 0.0
    locked_avg_f_sum = 0.0
    for p in agent._active_opponents_ccw():
        p_tp, _, _, _, _, _, avg_f, _ = agent._opp_profile(p)
        total_p_tp += p_tp
        if p in agent.locked_opps:
            locked_avg_f_sum += avg_f

    locked_opps = agent.locked_opps
    if locked_opps:
        n_abs_safe = 0
        for t in hand13:
            ti = _T2I[t]
            if all(
                bool((agent.post_lock_safe_mask.get(k, 0) >> ti) & 1)
                for k in locked_opps
            ):
                n_abs_safe += 1
    else:
        n_abs_safe = 0

    lib = fast_core._get_lib()
    allow_7p_i = 1 if (agent.cfg.allow_seven_pairs and n_melds == 0) else 0
    is_7p_wait = (
        1.0
        if (allow_7p_i and int(lib.fc_shanten_7p(c13, 0)) == 0)
        else 0.0
    )
    min_qys = min(
        int(
            lib.fc_shanten_chinitsu(
                c13, n_melds, agent.own_meld_suits_mask, s, allow_7p_i
            )
        )
        for s in range(3)
    )
    is_qys_wait = 1.0 if min_qys == 0 else 0.0

    wall_rem_norm = float(agent.wall_rem) / float(max(1, agent._init_wall_rem))
    own_gs, max_opp_gs = _observable_gang_scores(agent)

    return np.array(
        [
            ev_lock_net,
            ev_alt_net,
            ev_diff,
            ev_fold,
            live_copies,
            n_wait_types,
            avg_wait_mult,
            max_wait_mult,
            wall_rem_norm,
            float(n_melds),
            float(len(locked_opps)),
            float(total_p_tp),
            float(locked_avg_f_sum),
            float(n_abs_safe),
            is_7p_wait,
            is_qys_wait,
            own_gs,
            max_opp_gs,
        ],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Fast agent cloning & exact jinbei_v2 suffix simulator
# ---------------------------------------------------------------------------

_FAST_GREEDY_DEFAULTS = V2FastGreedyAgent(name='_tmpl', verbose=False)


def _clone_to_fast_greedy(src: _V2TrackedAgent) -> V2FastGreedyAgent:
    """Fast exact snapshot clone of any `_V2TrackedAgent` into `V2FastGreedyAgent`."""
    dst = object.__new__(V2FastGreedyAgent)

    # Constant hyperparameters from V2FastGreedyAgent defaults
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

    # Identity & rules
    dst.name = src.name
    dst.ruleset = src.ruleset
    dst.cfg = src.cfg
    dst.n_tiles = src.n_tiles
    dst._init_wall_rem = src._init_wall_rem

    # Mutable game state (deep-copied cleanly)
    dst.cur = list(src.cur)
    dst.melds = list(src.melds)
    dst.used = list(src.used)
    dst.own_meld_counts = list(src.own_meld_counts)
    dst.own_meld_suits_mask = src.own_meld_suits_mask
    dst.has_chi = src.has_chi

    dst.opp_open_melds = {k: list(v) for k, v in src.opp_open_melds.items()}
    dst.opp_n_ankan = dict(src.opp_n_ankan)
    dst.opp_hidden_ankans = src.opp_hidden_ankans
    dst.opp_discards = {k: list(v) for k, v in src.opp_discards.items()}
    dst.opp_discards_set = {k: set(v) for k, v in src.opp_discards_set.items()}
    dst.opp_decl_tile = dict(src.opp_decl_tile)
    dst.locked_opps = set(src.locked_opps)
    dst.post_lock_safe_mask = dict(src.post_lock_safe_mask)
    dst.wall_rem = src.wall_rem

    dst._seat_order_seen = list(src._seat_order_seen)
    dst._last_self_discard = src._last_self_discard
    dst._is_locked_self = src._is_locked_self
    dst._pending_self_discard_safe = src._pending_self_discard_safe
    dst._pending_peng_player = src._pending_peng_player
    dst._pending_decl_player = src._pending_decl_player
    dst._cached_next = None
    return dst


def _resolve_post_discard_claims(
    agents: List[V2FastGreedyAgent],
    wall: _Wall,
    ruleset: RuleSet,
    turn: int,
    discarded: int,
    pending_tenpai: bool,
    locked: List[bool],
    gang_scores: List[int],
    total_gangs: int,
) -> Tuple[Optional[dict], int, bool, bool, int]:
    """Run exact driver/engine.py steps 5..8 after `discarded` is thrown.

    Returns `(terminal_result_or_None, next_turn, skip_draw, replacement_draw, total_gangs)`.
    """
    cfg = ruleset.config
    num_agents = len(agents)
    current = agents[turn]

    def _commit_tenpai():
        locked[turn] = True
        tenpai_msg = Message(current.name, 'tenpai', None)
        for other in agents:
            other.handle_msg(tenpai_msg)

    if pending_tenpai and not cfg.tenpai_fail_on_ron:
        _commit_tenpai()
        pending_tenpai = False

    # Step 5: Ron claims (head-bump, auto_ron)
    ron_winner = _check_ron_claims(
        agents, discarded, turn, locked, ruleset,
        wall.remaining(), None, False, is_chankan=False,
    )
    if ron_winner is not None:
        w_ag = agents[ron_winner]
        hand_ctx = HandContext(
            closed_tiles=tuple(w_ag.cur),
            melds=tuple(w_ag.melds),
            win_tile=discarded,
            win_type='ron',
            is_locked=locked[ron_winner],
            is_rinshan=False,
            is_chankan=False,
            is_tenhou=False,
        )
        yaku_res = ruleset.evaluate_yaku(hand_ctx)
        res = _build_result(
            agents, 'ron', ron_winner, turn, locked, gang_scores, ruleset,
            yaku_res=yaku_res,
        )
        return res, turn, False, False, total_gangs

    # Step 6: Commit tenpai after surviving ron check
    if pending_tenpai:
        _commit_tenpai()

    # Step 7: Daiminkan > Peng claims
    claim = _check_meld_claims(
        agents, discarded, turn, locked, ruleset,
        wall.remaining(), total_gangs, None, False,
    )
    if claim['type'] == 'gang':
        claimer = claim['claimer']
        delta = ruleset.gang_delta('daiminkan', ganger=claimer, feeder=turn)
        for i in range(num_agents):
            gang_scores[i] += delta[i]
        total_gangs += 1
        return None, claimer, False, True, total_gangs

    if claim['type'] == 'peng':
        return None, claim['claimer'], True, False, total_gangs

    # Step 8: All pass -> notify put, advance CCW
    next_turn = (turn + 1) % num_agents
    msg = Message(current.name, 'put', discarded)
    for other in agents:
        if other.name == current.name:
            continue
        other.handle_msg(msg)
    return None, next_turn, False, False, total_gangs


def _run_suffix_loop(
    agents: List[V2FastGreedyAgent],
    wall: _Wall,
    ruleset: RuleSet,
    start_turn: int,
    locked: List[bool],
    gang_scores: List[int],
    total_gangs: int,
    *,
    skip_draw: bool = False,
    replacement_draw: bool = False,
    initial_draw_already_done: bool = True,
) -> dict:
    """Exact jinbei_v2 game loop mirroring `driver/engine.py::_run_game_loop`."""
    cfg = ruleset.config
    num_agents = len(agents)
    turn = start_turn % num_agents
    n_draws = 0
    just_penged = False
    is_rinshan = False
    drawn = None

    while True:
        current = agents[turn]

        if not skip_draw:
            was_replacement = replacement_draw
            if replacement_draw:
                drawn = wall.draw_tail()
                replacement_draw = False
            else:
                drawn = wall.draw_head()

            if drawn is None:
                tenpai_at_draw = None
                if cfg.draw_noten_penalty:
                    if cfg.mandatory_tenpai:
                        tenpai_at_draw = list(locked)
                    else:
                        tenpai_at_draw = [
                            locked[i] or bool(ruleset.legal_waits(
                                agents[i].cur,
                                meld_counts_from_melds(agents[i].melds),
                                len(agents[i].melds),
                            ))
                            for i in range(num_agents)
                        ]
                return _build_result(
                    agents, 'draw', None, None, locked, gang_scores, ruleset,
                    tenpai_at_draw=tenpai_at_draw,
                )

            n_draws += 1
            is_rinshan = was_replacement
            just_penged = False

            current.add(drawn)
            is_tenhou = (turn == 0 and n_draws == 1 and not initial_draw_already_done)
            if ruleset.can_win(
                current.cur, current.melds, locked[turn], 'self',
                is_tenhou=is_tenhou, is_rinshan=is_rinshan, player_idx=turn,
            ):
                hand_ctx = HandContext(
                    closed_tiles=tuple(current.cur),
                    melds=tuple(current.melds),
                    win_tile=drawn,
                    win_type='self',
                    is_locked=locked[turn],
                    is_rinshan=is_rinshan,
                    is_chankan=False,
                    is_tenhou=is_tenhou,
                )
                yaku_res = ruleset.evaluate_yaku(hand_ctx)
                return _build_result(
                    agents, 'self', turn, None, locked, gang_scores, ruleset,
                    yaku_res=yaku_res, is_rinshan=is_rinshan,
                )
        else:
            skip_draw = False
            just_penged = True
            drawn = None
            is_rinshan = False

        # Self-gang phase (ankan / buhang + chankan on buhang)
        can_self_gang = (
            (cfg.allow_ankan or cfg.allow_buhang)
            and (not locked[turn])
            and (not just_penged or cfg.allow_self_gang_after_peng)
            and (not cfg.forbid_gang_on_empty_wall or wall.remaining() > 0)
            and (cfg.max_total_gangs is None or total_gangs < cfg.max_total_gangs)
        )
        if can_self_gang:
            cands = _self_gang_candidates(current, cfg)
            if cands:
                choice = current.choose_self_gang(cands, getattr(current, 'context', None))
                if choice is not None:
                    if choice not in cands:
                        raise ValueError(f'Illegal self-gang choice {choice} not in {cands}')
                    gtype, gtile = choice
                    if gtype == 'ankan':
                        if cfg.allow_chankan_ankan:
                            chankan_winner = _check_ron_claims(
                                agents, gtile, turn, locked, ruleset,
                                wall.remaining(), None, False, is_chankan=True,
                            )
                            if chankan_winner is not None:
                                current.cur.remove(gtile)
                                w_ag = agents[chankan_winner]
                                hand_ctx = HandContext(
                                    closed_tiles=tuple(w_ag.cur),
                                    melds=tuple(w_ag.melds),
                                    win_tile=gtile,
                                    win_type='ron',
                                    is_locked=locked[chankan_winner],
                                    is_rinshan=False,
                                    is_chankan=True,
                                    is_tenhou=False,
                                )
                                yaku_res = ruleset.evaluate_yaku(hand_ctx)
                                return _build_result(
                                    agents, 'ron', chankan_winner, turn,
                                    locked, gang_scores, ruleset,
                                    yaku_res=yaku_res, is_chankan=True,
                                )
                        _claim_ankan(current, gtile)
                        delta = ruleset.gang_delta('ankan', ganger=turn, feeder=None)
                        for i in range(num_agents):
                            gang_scores[i] += delta[i]
                        total_gangs += 1
                        _notify_meld(
                            agents, current.name, 'ankan', gtile,
                            hidden_for_others=cfg.ankan_hidden,
                        )
                        replacement_draw = True
                        continue

                    elif gtype == 'buhang':
                        if cfg.allow_chankan_buhang:
                            chankan_winner = _check_ron_claims(
                                agents, gtile, turn, locked, ruleset,
                                wall.remaining(), None, False, is_chankan=True,
                            )
                            if chankan_winner is not None:
                                current.cur.remove(gtile)
                                w_ag = agents[chankan_winner]
                                hand_ctx = HandContext(
                                    closed_tiles=tuple(w_ag.cur),
                                    melds=tuple(w_ag.melds),
                                    win_tile=gtile,
                                    win_type='ron',
                                    is_locked=locked[chankan_winner],
                                    is_rinshan=False,
                                    is_chankan=True,
                                    is_tenhou=False,
                                )
                                yaku_res = ruleset.evaluate_yaku(hand_ctx)
                                return _build_result(
                                    agents, 'ron', chankan_winner, turn,
                                    locked, gang_scores, ruleset,
                                    yaku_res=yaku_res, is_chankan=True,
                                )
                        _upgrade_peng_to_buhang(current, gtile)
                        delta = ruleset.gang_delta('buhang', ganger=turn, feeder=None)
                        for i in range(num_agents):
                            gang_scores[i] += delta[i]
                        total_gangs += 1
                        _notify_meld(agents, current.name, 'buhang', gtile)
                        replacement_draw = True
                        continue

        # Discard step
        if locked[turn]:
            discarded = drawn
            current.cur.remove(discarded)
            was_locked_discard = True
        else:
            discarded = current.next()
            was_locked_discard = False
        is_rinshan = False

        # Tenpai declaration step
        pending_tenpai = False
        if not was_locked_discard and not locked[turn]:
            own_meld_cnt = meld_counts_from_melds(current.melds)
            if ruleset.can_declare_tenpai(
                current.cur, own_meld_cnt, len(current.melds), locked[turn],
            ):
                if current.declare_tenpai(current.cur, getattr(current, 'context', None)):
                    pending_tenpai = True

        res, turn, skip_draw, replacement_draw, total_gangs = _resolve_post_discard_claims(
            agents, wall, ruleset, turn, discarded, pending_tenpai,
            locked, gang_scores, total_gangs,
        )
        if res is not None:
            return res


def _simulate_from_snapshot(
    src_agents: Sequence[_V2TrackedAgent],
    wall_tiles: Sequence[int],
    ruleset: RuleSet,
    locked_snap: Sequence[bool],
    gang_scores_snap: Sequence[int],
    total_gangs_snap: int,
    branch_kind: str,
    *,
    turn: int = 0,
    action_tile: Optional[int] = None,
    declare_tenpai: bool = False,
    take_peng: bool = False,
) -> dict:
    """Run one exact `jinbei_v2` suffix rollout from a mid-game snapshot.

    `branch_kind`:
      - `'discard'`: seat `turn` (non-locked) forcibly discards `action_tile`,
        then proceeds through tenpai -> ron -> meld -> rest of game.
      - `'tenpai'`: seat `turn` just discarded `action_tile`; sets
        `pending_tenpai = declare_tenpai` and proceeds through ron -> commit ->
        meld -> rest of game.
      - `'peng'`: seat `turn` (opponent) just discarded `action_tile` (post-ron,
        post-tenpai-commit, post-daiminkan-pass); seat 0 either claims peng
        (`take_peng=True`, followed by `V2FastGreedyAgent`'s discard) or passes
        (`take_peng=False`, put broadcast, advance to `(turn + 1) % 4`).
    """
    sim_agents = [_clone_to_fast_greedy(a) for a in src_agents]
    wall = _Wall(wall_tiles, dead_wall_size=ruleset.config.dead_wall_size)
    locked = list(locked_snap)
    gang_scores = list(gang_scores_snap)
    total_gangs = int(total_gangs_snap)

    if branch_kind == 'discard':
        assert action_tile is not None
        current = sim_agents[turn]
        current._record_self_discard(action_tile)

        pending_tenpai = False
        if not locked[turn]:
            own_meld_cnt = meld_counts_from_melds(current.melds)
            if ruleset.can_declare_tenpai(
                current.cur, own_meld_cnt, len(current.melds), locked[turn],
            ):
                if current.declare_tenpai(current.cur, getattr(current, 'context', None)):
                    pending_tenpai = True

        res, next_turn, skip_draw, repl_draw, total_gangs = _resolve_post_discard_claims(
            sim_agents, wall, ruleset, turn, action_tile, pending_tenpai,
            locked, gang_scores, total_gangs,
        )
        if res is not None:
            return res
        return _run_suffix_loop(
            sim_agents, wall, ruleset, next_turn, locked, gang_scores, total_gangs,
            skip_draw=skip_draw, replacement_draw=repl_draw,
            initial_draw_already_done=True,
        )

    elif branch_kind == 'tenpai':
        assert action_tile is not None
        res, next_turn, skip_draw, repl_draw, total_gangs = _resolve_post_discard_claims(
            sim_agents, wall, ruleset, turn, action_tile, bool(declare_tenpai),
            locked, gang_scores, total_gangs,
        )
        if res is not None:
            return res
        return _run_suffix_loop(
            sim_agents, wall, ruleset, next_turn, locked, gang_scores, total_gangs,
            skip_draw=skip_draw, replacement_draw=repl_draw,
            initial_draw_already_done=True,
        )

    elif branch_kind == 'peng':
        assert action_tile is not None
        if take_peng:
            _claim_peng(sim_agents[0], action_tile)
            _notify_meld(sim_agents, sim_agents[0].name, 'peng', action_tile)
            return _run_suffix_loop(
                sim_agents, wall, ruleset, 0, locked, gang_scores, total_gangs,
                skip_draw=True, replacement_draw=False,
                initial_draw_already_done=True,
            )
        else:
            # Seat 0 held >=2 copies + 1 discarded => no other seat can hold >=2 copies
            discarder_name = sim_agents[turn].name
            msg = Message(discarder_name, 'put', action_tile)
            for other in sim_agents:
                if other.name == discarder_name:
                    continue
                other.handle_msg(msg)
            next_turn = (turn + 1) % len(sim_agents)
            return _run_suffix_loop(
                sim_agents, wall, ruleset, next_turn, locked, gang_scores, total_gangs,
                skip_draw=False, replacement_draw=False,
                initial_draw_already_done=True,
            )

    else:
        raise ValueError(f'Unknown branch_kind: {branch_kind!r}')


# ---------------------------------------------------------------------------
# Single-game counterfactual collector
# ---------------------------------------------------------------------------

def _make_paired_walls(
    rem_slice: Sequence[int],
    k_rollouts: int,
    rng: random.Random,
) -> List[List[int]]:
    """Build K CRN shuffled copies of the remaining wall (or 1 if len <= 1)."""
    base = list(rem_slice)
    if len(base) <= 1:
        return [base]
    walls = []
    for _ in range(k_rollouts):
        w = list(base)
        rng.shuffle(w)
        walls.append(w)
    return walls


def _select_discard_candidates(
    da: dict,
    ev_gap_thresh: float = 0.35,
    max_cands: int = 3,
) -> List[Tuple[int, dict]]:
    """Select `(rank_idx, cand_row)` pairs to evaluate counterfactually.

    Triggers when `len(cands) >= 2` and either:
      - `mode == 'BETAORI'` (always compares best betaori vs best push + up to 3 total)
      - `cands[0]['ev_push'] - cands[1]['ev_push'] < ev_gap_thresh` (top-3 distinct)
    """
    cands = da['discard_candidates']
    if len(cands) < 2:
        return []

    is_betaori = (da['mode'] == 'BETAORI')
    if (not is_betaori) and ((cands[0]['ev_push'] - cands[1]['ev_push']) >= ev_gap_thresh):
        return []

    selected: List[Tuple[int, dict]] = []
    seen_tiles = set()

    def _add(idx: int):
        row = cands[idx]
        t = row['tile']
        if t not in seen_tiles:
            seen_tiles.add(t)
            selected.append((idx, row))

    if is_betaori:
        _add(0)  # best betaori / DP recommendation
        best_push_rank = max(range(len(cands)), key=lambda i: cands[i]['ev_push'])
        _add(best_push_rank)
        for i in range(len(cands)):
            if len(selected) >= max_cands:
                break
            _add(i)
    else:
        for i in range(min(max_cands, len(cands))):
            _add(i)

    return selected if len(selected) >= 2 else []


def collect_game_counterfactuals(
    game_seed: int,
    k_rollouts: int = 8,
    *,
    ruleset: Optional[RuleSet] = None,
    ev_gap_thresh: float = 0.35,
    max_cands: int = 3,
    verify_zero_sum: bool = True,
) -> dict:
    """Play one full `jinbei_v2` game (4× `V2ScoreDPAgent`) and collect seat-0 CFs."""
    if ruleset is None:
        ruleset = resolve_ruleset(JINBEI_V2)
    cfg = ruleset.config

    agents = [V2ScoreDPAgent(name=f'P{i}', verbose=False) for i in range(4)]
    wall = _Wall(ruleset.build_wall(seed=game_seed), dead_wall_size=cfg.dead_wall_size)
    for ag in agents:
        ag.on_rules(ruleset)
        ag.init_tiles(wall.draw_n(13))
    ruleset.run_on_game_start({'agents': agents, 'wall': wall})

    rng = random.Random(game_seed * 1000003 + 17)

    disc_X: List[np.ndarray] = []
    disc_group_id: List[int] = []
    disc_q_mean: List[float] = []
    disc_q_rel: List[float] = []
    disc_dp_ev: List[float] = []
    disc_is_dp_choice: List[int] = []
    local_group_id = 0

    peng_X: List[np.ndarray] = []
    peng_delta: List[float] = []
    peng_dp_choice: List[int] = []

    tenpai_X: List[np.ndarray] = []
    tenpai_delta: List[float] = []
    tenpai_dp_choice: List[int] = []

    n_rollouts_total = 0
    zero_sum_errors = 0

    num_agents = 4
    turn = 0
    locked = [False] * num_agents
    gang_scores = [0] * num_agents
    total_gangs = 0
    n_draws = 0
    skip_draw = False
    just_penged = False
    replacement_draw = False
    is_rinshan = False
    drawn = None

    while True:
        current = agents[turn]

        if not skip_draw:
            was_replacement = replacement_draw
            if replacement_draw:
                drawn = wall.draw_tail()
                replacement_draw = False
            else:
                drawn = wall.draw_head()

            if drawn is None:
                break

            n_draws += 1
            is_rinshan = was_replacement
            just_penged = False

            current.add(drawn)
            is_tenhou = (turn == 0 and n_draws == 1)
            if ruleset.can_win(
                current.cur, current.melds, locked[turn], 'self',
                is_tenhou=is_tenhou, is_rinshan=is_rinshan, player_idx=turn,
            ):
                break
        else:
            skip_draw = False
            just_penged = True
            drawn = None
            is_rinshan = False

        # Self-gang phase
        can_self_gang = (
            (cfg.allow_ankan or cfg.allow_buhang)
            and (not locked[turn])
            and (not just_penged or cfg.allow_self_gang_after_peng)
            and (not cfg.forbid_gang_on_empty_wall or wall.remaining() > 0)
            and (cfg.max_total_gangs is None or total_gangs < cfg.max_total_gangs)
        )
        if can_self_gang:
            cands = _self_gang_candidates(current, cfg)
            if cands:
                choice = current.choose_self_gang(cands, getattr(current, 'context', None))
                if choice is not None:
                    gtype, gtile = choice
                    if gtype == 'ankan':
                        if cfg.allow_chankan_ankan:
                            ck = _check_ron_claims(
                                agents, gtile, turn, locked, ruleset,
                                wall.remaining(), None, False, is_chankan=True,
                            )
                            if ck is not None:
                                break
                        _claim_ankan(current, gtile)
                        delta = ruleset.gang_delta('ankan', ganger=turn, feeder=None)
                        for i in range(num_agents):
                            gang_scores[i] += delta[i]
                        total_gangs += 1
                        _notify_meld(
                            agents, current.name, 'ankan', gtile,
                            hidden_for_others=cfg.ankan_hidden,
                        )
                        replacement_draw = True
                        continue
                    elif gtype == 'buhang':
                        if cfg.allow_chankan_buhang:
                            ck = _check_ron_claims(
                                agents, gtile, turn, locked, ruleset,
                                wall.remaining(), None, False, is_chankan=True,
                            )
                            if ck is not None:
                                break
                        _upgrade_peng_to_buhang(current, gtile)
                        delta = ruleset.gang_delta('buhang', ganger=turn, feeder=None)
                        for i in range(num_agents):
                            gang_scores[i] += delta[i]
                        total_gangs += 1
                        _notify_meld(agents, current.name, 'buhang', gtile)
                        replacement_draw = True
                        continue

        # ---- [CF 1] Seat-0 non-locked discard counterfactual ----
        if turn == 0 and (not locked[0]):
            da = agents[0].debug_discard_analysis()
            sel = _select_discard_candidates(
                da, ev_gap_thresh=ev_gap_thresh, max_cands=max_cands,
            )
            if sel:
                paired_walls = _make_paired_walls(wall.remaining_slice(), k_rollouts, rng)
                q_means: List[float] = []
                feats_grp: List[np.ndarray] = []
                dp_evs_grp: List[float] = []
                is_dp_grp: List[int] = []

                for rank_idx, c_row in sel:
                    feats_grp.append(
                        extract_discard_cand_features(agents[0], da, c_row, rank_idx)
                    )
                    dp_evs_grp.append(float(c_row['ev_push']))
                    is_dp_grp.append(1 if c_row['is_recommended'] else 0)

                    s_acc = 0.0
                    for w_k in paired_walls:
                        res = _simulate_from_snapshot(
                            agents, w_k, ruleset, locked, gang_scores, total_gangs,
                            'discard', turn=0, action_tile=c_row['tile'],
                        )
                        sc = res['scores']
                        if verify_zero_sum and sum(sc) != 0:
                            zero_sum_errors += 1
                        s_acc += float(sc[0])
                        n_rollouts_total += 1
                    q_means.append(s_acc / float(len(paired_walls)))

                grp_mean = sum(q_means) / float(len(q_means))
                for f_vec, qm, dpev, is_dp in zip(
                    feats_grp, q_means, dp_evs_grp, is_dp_grp
                ):
                    disc_X.append(f_vec)
                    disc_group_id.append(local_group_id)
                    disc_q_mean.append(qm)
                    disc_q_rel.append(qm - grp_mean)
                    disc_dp_ev.append(dpev)
                    disc_is_dp_choice.append(is_dp)
                local_group_id += 1

        # Outer-game discard step
        if locked[turn]:
            discarded = drawn
            current.cur.remove(discarded)
            was_locked_discard = True
        else:
            discarded = current.next()
            was_locked_discard = False
        is_rinshan = False

        # ---- [CF 3] Seat-0 tenpai counterfactual & outer-game tenpai step ----
        pending_tenpai = False
        if not was_locked_discard and not locked[turn]:
            own_meld_cnt = meld_counts_from_melds(current.melds)
            if ruleset.can_declare_tenpai(
                current.cur, own_meld_cnt, len(current.melds), locked[turn],
            ):
                if turn == 0:
                    ta = agents[0].debug_tenpai_analysis(agents[0].cur)
                    paired_walls = _make_paired_walls(
                        wall.remaining_slice(), k_rollouts, rng,
                    )
                    delta_acc = 0.0
                    for w_k in paired_walls:
                        r_decl = _simulate_from_snapshot(
                            agents, w_k, ruleset, locked, gang_scores, total_gangs,
                            'tenpai', turn=0, action_tile=discarded, declare_tenpai=True,
                        )
                        r_skip = _simulate_from_snapshot(
                            agents, w_k, ruleset, locked, gang_scores, total_gangs,
                            'tenpai', turn=0, action_tile=discarded, declare_tenpai=False,
                        )
                        if verify_zero_sum:
                            if sum(r_decl['scores']) != 0:
                                zero_sum_errors += 1
                            if sum(r_skip['scores']) != 0:
                                zero_sum_errors += 1
                        delta_acc += float(r_decl['scores'][0] - r_skip['scores'][0])
                        n_rollouts_total += 2

                    tenpai_X.append(extract_tenpai_features(agents[0], agents[0].cur, ta))
                    tenpai_delta.append(delta_acc / float(len(paired_walls)))
                    tenpai_dp_choice.append(1 if ta['recommended_declare'] else 0)

                if current.declare_tenpai(current.cur, getattr(current, 'context', None)):
                    pending_tenpai = True

        def _commit_tenpai_outer():
            locked[turn] = True
            tenpai_msg = Message(current.name, 'tenpai', None)
            for other in agents:
                other.handle_msg(tenpai_msg)

        if pending_tenpai and not cfg.tenpai_fail_on_ron:
            _commit_tenpai_outer()
            pending_tenpai = False

        # Claim Phase 1: Ron
        ron_winner = _check_ron_claims(
            agents, discarded, turn, locked, ruleset,
            wall.remaining(), None, False, is_chankan=False,
        )
        if ron_winner is not None:
            break

        if pending_tenpai:
            _commit_tenpai_outer()

        # Claim Phase 2a: Daiminkan
        can_any_gang = (
            cfg.allow_daiminkan
            and (not cfg.forbid_gang_on_empty_wall or wall.remaining() > 0)
            and (cfg.max_total_gangs is None or total_gangs < cfg.max_total_gangs)
        )
        claimed_gang = False
        if can_any_gang:
            mtype = 'gang' if cfg.name == 'jinbei_v1' else 'daiminkan'
            for offset in range(1, num_agents):
                idx = (turn + offset) % num_agents
                other = agents[idx]
                if locked[idx]:
                    continue
                if other._can_gang(discarded) and other.respond_gang(
                    discarded, getattr(other, 'context', None),
                ):
                    _claim_daiminkan(other, discarded, meld_type=mtype)
                    _notify_meld(agents, other.name, mtype, discarded)
                    delta = ruleset.gang_delta('daiminkan', ganger=idx, feeder=turn)
                    for i in range(num_agents):
                        gang_scores[i] += delta[i]
                    total_gangs += 1
                    turn = idx
                    replacement_draw = True
                    claimed_gang = True
                    break
        if claimed_gang:
            continue

        # Claim Phase 2b: Peng (+ [CF 2] Seat-0 peng counterfactual)
        claimed_peng = False
        if cfg.allow_peng:
            for offset in range(1, num_agents):
                idx = (turn + offset) % num_agents
                other = agents[idx]
                if locked[idx]:
                    continue
                if other._can_peng(discarded):
                    if idx == 0:
                        pa = agents[0].debug_peng_analysis(discarded)
                        paired_walls = _make_paired_walls(
                            wall.remaining_slice(), k_rollouts, rng,
                        )
                        delta_acc = 0.0
                        for w_k in paired_walls:
                            r_peng = _simulate_from_snapshot(
                                agents, w_k, ruleset, locked, gang_scores, total_gangs,
                                'peng', turn=turn, action_tile=discarded, take_peng=True,
                            )
                            r_pass = _simulate_from_snapshot(
                                agents, w_k, ruleset, locked, gang_scores, total_gangs,
                                'peng', turn=turn, action_tile=discarded, take_peng=False,
                            )
                            if verify_zero_sum:
                                if sum(r_peng['scores']) != 0:
                                    zero_sum_errors += 1
                                if sum(r_pass['scores']) != 0:
                                    zero_sum_errors += 1
                            delta_acc += float(r_peng['scores'][0] - r_pass['scores'][0])
                            n_rollouts_total += 2

                        peng_X.append(extract_peng_features(agents[0], discarded, pa))
                        peng_delta.append(delta_acc / float(len(paired_walls)))
                        peng_dp_choice.append(1 if pa['recommended'] else 0)

                    if other.respond_peng(discarded, getattr(other, 'context', None)):
                        _claim_peng(other, discarded)
                        _notify_meld(agents, other.name, 'peng', discarded)
                        turn = idx
                        skip_draw = True
                        claimed_peng = True
                        break
        if claimed_peng:
            continue

        # All pass: broadcast put & advance
        next_turn = (turn + 1) % num_agents
        msg = Message(current.name, 'put', discarded)
        for other in agents:
            if other.name == current.name:
                continue
            other.handle_msg(msg)
        turn = next_turn

    return {
        'disc_X': disc_X,
        'disc_group_id': disc_group_id,
        'disc_q_mean': disc_q_mean,
        'disc_q_rel': disc_q_rel,
        'disc_dp_ev': disc_dp_ev,
        'disc_is_dp_choice': disc_is_dp_choice,
        'n_disc_groups': local_group_id,
        'peng_X': peng_X,
        'peng_delta': peng_delta,
        'peng_dp_choice': peng_dp_choice,
        'tenpai_X': tenpai_X,
        'tenpai_delta': tenpai_delta,
        'tenpai_dp_choice': tenpai_dp_choice,
        'n_rollouts': n_rollouts_total,
        'zero_sum_errors': zero_sum_errors,
    }


# ---------------------------------------------------------------------------
# Multiprocess worker & dataset assembly
# ---------------------------------------------------------------------------

def _worker_chunk(args: Tuple[List[int], int, float, int]) -> dict:
    seeds, k_rollouts, ev_gap_thresh, max_cands = args
    ruleset = resolve_ruleset(JINBEI_V2)

    disc_X: List[np.ndarray] = []
    disc_group_id: List[int] = []
    disc_q_mean: List[float] = []
    disc_q_rel: List[float] = []
    disc_dp_ev: List[float] = []
    disc_is_dp_choice: List[int] = []
    group_offset = 0

    peng_X: List[np.ndarray] = []
    peng_delta: List[float] = []
    peng_dp_choice: List[int] = []

    tenpai_X: List[np.ndarray] = []
    tenpai_delta: List[float] = []
    tenpai_dp_choice: List[int] = []

    n_rollouts = 0
    zero_sum_errors = 0

    for seed in seeds:
        g = collect_game_counterfactuals(
            seed,
            k_rollouts=k_rollouts,
            ruleset=ruleset,
            ev_gap_thresh=ev_gap_thresh,
            max_cands=max_cands,
            verify_zero_sum=True,
        )
        disc_X.extend(g['disc_X'])
        disc_group_id.extend(gid + group_offset for gid in g['disc_group_id'])
        disc_q_mean.extend(g['disc_q_mean'])
        disc_q_rel.extend(g['disc_q_rel'])
        disc_dp_ev.extend(g['disc_dp_ev'])
        disc_is_dp_choice.extend(g['disc_is_dp_choice'])
        group_offset += g['n_disc_groups']

        peng_X.extend(g['peng_X'])
        peng_delta.extend(g['peng_delta'])
        peng_dp_choice.extend(g['peng_dp_choice'])

        tenpai_X.extend(g['tenpai_X'])
        tenpai_delta.extend(g['tenpai_delta'])
        tenpai_dp_choice.extend(g['tenpai_dp_choice'])

        n_rollouts += g['n_rollouts']
        zero_sum_errors += g['zero_sum_errors']

    fd = len(DISCARD_CF_FEAT_NAMES)
    fp = len(PENG_CF_FEAT_NAMES)
    ft = len(TENPAI_CF_FEAT_NAMES)

    return {
        'disc_X': np.asarray(disc_X, dtype=np.float32).reshape(-1, fd),
        'disc_group_id': np.asarray(disc_group_id, dtype=np.int32),
        'disc_q_mean': np.asarray(disc_q_mean, dtype=np.float32),
        'disc_q_rel': np.asarray(disc_q_rel, dtype=np.float32),
        'disc_dp_ev': np.asarray(disc_dp_ev, dtype=np.float32),
        'disc_is_dp_choice': np.asarray(disc_is_dp_choice, dtype=np.uint8),
        'n_disc_groups': group_offset,
        'peng_X': np.asarray(peng_X, dtype=np.float32).reshape(-1, fp),
        'peng_delta': np.asarray(peng_delta, dtype=np.float32),
        'peng_dp_choice': np.asarray(peng_dp_choice, dtype=np.uint8),
        'tenpai_X': np.asarray(tenpai_X, dtype=np.float32).reshape(-1, ft),
        'tenpai_delta': np.asarray(tenpai_delta, dtype=np.float32),
        'tenpai_dp_choice': np.asarray(tenpai_dp_choice, dtype=np.uint8),
        'n_games': len(seeds),
        'n_rollouts': n_rollouts,
        'zero_sum_errors': zero_sum_errors,
    }


def generate_dataset(
    n_games: int = 800,
    k_rollouts: int = 8,
    workers: int = 8,
    seed_start: int = 400000,
    out_path: Optional[str] = None,
    ev_gap_thresh: float = 0.35,
    max_cands: int = 3,
    verbose: bool = True,
) -> dict:
    """Run multiprocess CRN counterfactual data generation and optionally save `.npz`."""
    t0 = time.time()
    all_seeds = [seed_start + i for i in range(n_games)]
    n_workers = max(1, min(int(workers), n_games))

    if n_workers == 1:
        chunk_results = [_worker_chunk((all_seeds, k_rollouts, ev_gap_thresh, max_cands))]
    else:
        chunk_size = max(1, min(16, (n_games + n_workers * 4 - 1) // (n_workers * 4)))
        chunks = [
            all_seeds[i:i + chunk_size]
            for i in range(0, len(all_seeds), chunk_size)
        ]
        chunk_results_indexed: List[Optional[dict]] = [None] * len(chunks)
        done_games = 0
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            fut_to_idx = {
                pool.submit(_worker_chunk, (ch, k_rollouts, ev_gap_thresh, max_cands)): ci
                for ci, ch in enumerate(chunks)
            }
            for fut in as_completed(fut_to_idx):
                ci = fut_to_idx[fut]
                res = fut.result()
                chunk_results_indexed[ci] = res
                done_games += res['n_games']
                if verbose and (done_games == n_games or done_games % max(20, n_games // 5) < chunk_size):
                    dt = time.time() - t0
                    print(
                        f'[{done_games}/{n_games}] elapsed={dt:.1f}s '
                        f'({done_games / max(1e-6, dt):.2f} games/s)',
                        flush=True,
                    )
        chunk_results = [r for r in chunk_results_indexed if r is not None]

    # Merge chunks with deterministic global group IDs
    fd = len(DISCARD_CF_FEAT_NAMES)
    fp = len(PENG_CF_FEAT_NAMES)
    ft = len(TENPAI_CF_FEAT_NAMES)

    disc_X_list = []
    disc_gid_list = []
    disc_qm_list = []
    disc_qr_list = []
    disc_dpev_list = []
    disc_isdp_list = []
    gid_offset = 0

    peng_X_list = []
    peng_d_list = []
    peng_dp_list = []

    tp_X_list = []
    tp_d_list = []
    tp_dp_list = []

    total_rollouts = 0
    total_zs_err = 0

    for cr in chunk_results:
        if len(cr['disc_group_id']) > 0:
            disc_X_list.append(cr['disc_X'])
            disc_gid_list.append(cr['disc_group_id'] + gid_offset)
            disc_qm_list.append(cr['disc_q_mean'])
            disc_qr_list.append(cr['disc_q_rel'])
            disc_dpev_list.append(cr['disc_dp_ev'])
            disc_isdp_list.append(cr['disc_is_dp_choice'])
            gid_offset += cr['n_disc_groups']
        if len(cr['peng_delta']) > 0:
            peng_X_list.append(cr['peng_X'])
            peng_d_list.append(cr['peng_delta'])
            peng_dp_list.append(cr['peng_dp_choice'])
        if len(cr['tenpai_delta']) > 0:
            tp_X_list.append(cr['tenpai_X'])
            tp_d_list.append(cr['tenpai_delta'])
            tp_dp_list.append(cr['tenpai_dp_choice'])
        total_rollouts += cr['n_rollouts']
        total_zs_err += cr['zero_sum_errors']

    dataset = {
        'disc_X': np.concatenate(disc_X_list, axis=0) if disc_X_list else np.zeros((0, fd), dtype=np.float32),
        'disc_group_id': np.concatenate(disc_gid_list, axis=0) if disc_gid_list else np.zeros((0,), dtype=np.int32),
        'disc_q_mean': np.concatenate(disc_qm_list, axis=0) if disc_qm_list else np.zeros((0,), dtype=np.float32),
        'disc_q_rel': np.concatenate(disc_qr_list, axis=0) if disc_qr_list else np.zeros((0,), dtype=np.float32),
        'disc_dp_ev': np.concatenate(disc_dpev_list, axis=0) if disc_dpev_list else np.zeros((0,), dtype=np.float32),
        'disc_is_dp_choice': np.concatenate(disc_isdp_list, axis=0) if disc_isdp_list else np.zeros((0,), dtype=np.uint8),
        'peng_X': np.concatenate(peng_X_list, axis=0) if peng_X_list else np.zeros((0, fp), dtype=np.float32),
        'peng_delta': np.concatenate(peng_d_list, axis=0) if peng_d_list else np.zeros((0,), dtype=np.float32),
        'peng_dp_choice': np.concatenate(peng_dp_list, axis=0) if peng_dp_list else np.zeros((0,), dtype=np.uint8),
        'tenpai_X': np.concatenate(tp_X_list, axis=0) if tp_X_list else np.zeros((0, ft), dtype=np.float32),
        'tenpai_delta': np.concatenate(tp_d_list, axis=0) if tp_d_list else np.zeros((0,), dtype=np.float32),
        'tenpai_dp_choice': np.concatenate(tp_dp_list, axis=0) if tp_dp_list else np.zeros((0,), dtype=np.uint8),
        'disc_feat_names': np.asarray(DISCARD_CF_FEAT_NAMES),
        'peng_feat_names': np.asarray(PENG_CF_FEAT_NAMES),
        'tenpai_feat_names': np.asarray(TENPAI_CF_FEAT_NAMES),
    }

    elapsed = time.time() - t0

    if out_path:
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.savez_compressed(out_path, **dataset)

    if verbose:
        print_summary(dataset, n_games=n_games, k_rollouts=k_rollouts,
                      total_rollouts=total_rollouts, zero_sum_errors=total_zs_err,
                      elapsed=elapsed, out_path=out_path)

    return dataset


def print_summary(
    ds: dict,
    *,
    n_games: int,
    k_rollouts: int,
    total_rollouts: int,
    zero_sum_errors: int,
    elapsed: float,
    out_path: Optional[str] = None,
) -> None:
    """Print diagnostic summary & integrity checks for a generated CF dataset."""
    disc_X = ds['disc_X']
    disc_gid = ds['disc_group_id']
    disc_qm = ds['disc_q_mean']
    disc_qr = ds['disc_q_rel']
    disc_isdp = ds['disc_is_dp_choice']
    peng_X = ds['peng_X']
    peng_d = ds['peng_delta']
    peng_dp = ds['peng_dp_choice']
    tp_X = ds['tenpai_X']
    tp_d = ds['tenpai_delta']
    tp_dp = ds['tenpai_dp_choice']

    nan_cnt = sum(
        int(np.isnan(arr).sum() + np.isinf(arr).sum())
        for arr in (disc_X, disc_qm, disc_qr, ds['disc_dp_ev'], peng_X, peng_d, tp_X, tp_d)
    )

    print('=' * 72)
    print(
        f'CF Data Gen Summary: games={n_games}, K={k_rollouts}, '
        f'suffix_rollouts={total_rollouts}, elapsed={elapsed:.2f}s '
        f'({n_games / max(1e-6, elapsed):.2f} games/s, '
        f'{total_rollouts / max(1e-6, elapsed):.1f} rollouts/s)'
    )
    print(f'Integrity: zero_sum_errors={zero_sum_errors}, nan_or_inf={nan_cnt}')
    if out_path:
        print(f'Saved to: {out_path}')

    # Discard stats
    n_groups = int(disc_gid.max()) + 1 if len(disc_gid) > 0 else 0
    diff_cnt = 0
    strict_diff_cnt = 0
    best_minus_dp = []
    if n_groups > 0:
        # Group rows are contiguous by construction
        starts = np.flatnonzero(np.r_[True, disc_gid[1:] != disc_gid[:-1]])
        ends = np.r_[starts[1:], len(disc_gid)]
        for s, e in zip(starts, ends):
            qm = disc_qm[s:e]
            dp_mask = disc_isdp[s:e]
            dp_pos = int(np.argmax(dp_mask))
            best_pos = int(np.argmax(qm))
            if best_pos != dp_pos:
                diff_cnt += 1
                if qm[best_pos] > qm[dp_pos] + 1e-6:
                    strict_diff_cnt += 1
            best_minus_dp.append(float(qm[best_pos] - qm[dp_pos]))

    print(
        f'Discard CFs: rows={len(disc_X)}, groups={n_groups}, F_d={disc_X.shape[1]}, '
        f'rollout_prefers_non_DP={strict_diff_cnt}/{n_groups} '
        f'({100.0 * strict_diff_cnt / max(1, n_groups):.1f}%), '
        f'mean(best_Q - DP_Q)={np.mean(best_minus_dp) if best_minus_dp else 0.0:+.4f}, '
        f'std(q_rel)={float(np.std(disc_qr)) if len(disc_qr) else 0.0:.4f}'
    )

    # Peng stats
    n_peng = len(peng_d)
    take_m = (peng_dp == 1)
    pass_m = (peng_dp == 0)
    mean_take = float(np.mean(peng_d[take_m])) if np.any(take_m) else 0.0
    mean_pass = float(np.mean(peng_d[pass_m])) if np.any(pass_m) else 0.0
    print(
        f'Peng CFs:    rows={n_peng}, F_p={peng_X.shape[1]}, '
        f'DP_take={int(take_m.sum())} (mean_delta={mean_take:+.4f}), '
        f'DP_pass={int(pass_m.sum())} (mean_delta={mean_pass:+.4f}), '
        f'overall_mean_delta={float(np.mean(peng_d)) if n_peng else 0.0:+.4f}'
    )

    # Tenpai stats
    n_tp = len(tp_d)
    decl_m = (tp_dp == 1)
    skip_m = (tp_dp == 0)
    mean_decl = float(np.mean(tp_d[decl_m])) if np.any(decl_m) else 0.0
    mean_skip = float(np.mean(tp_d[skip_m])) if np.any(skip_m) else 0.0
    # Tricky subset: live_copies <= 4 or n_locked_opps > 0
    if n_tp > 0:
        live_idx = TENPAI_CF_FEAT_NAMES.index('live_copies')
        lck_idx = TENPAI_CF_FEAT_NAMES.index('n_locked_opps')
        tricky_m = (tp_X[:, live_idx] <= 4.0) | (tp_X[:, lck_idx] > 0.0)
        tricky_mean = float(np.mean(tp_d[tricky_m])) if np.any(tricky_m) else 0.0
        n_tricky = int(tricky_m.sum())
    else:
        tricky_mean = 0.0
        n_tricky = 0
    print(
        f'Tenpai CFs:  rows={n_tp}, F_t={tp_X.shape[1]}, '
        f'DP_decl={int(decl_m.sum())} (mean_delta={mean_decl:+.4f}), '
        f'DP_skip={int(skip_m.sum())} (mean_delta={mean_skip:+.4f}), '
        f'overall_mean_delta={float(np.mean(tp_d)) if n_tp else 0.0:+.4f}, '
        f'tricky(live<=4|lck>0)={n_tricky} (mean_delta={tricky_mean:+.4f})'
    )
    print('=' * 72)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description='Generate CRN paired counterfactual rollout dataset on jinbei_v2.'
    )
    parser.add_argument('--n-games', type=int, default=800)
    parser.add_argument('--k-rollouts', type=int, default=8)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed-start', type=int, default=400000)
    parser.add_argument('--out', type=str, default='output/ml_v2/cf_data.npz')
    parser.add_argument('--ev-gap', type=float, default=0.35)
    parser.add_argument('--max-cands', type=int, default=3)
    args = parser.parse_args(argv)

    generate_dataset(
        n_games=args.n_games,
        k_rollouts=args.k_rollouts,
        workers=args.workers,
        seed_start=args.seed_start,
        out_path=args.out,
        ev_gap_thresh=args.ev_gap,
        max_cands=args.max_cands,
        verbose=True,
    )


if __name__ == '__main__':
    main()
