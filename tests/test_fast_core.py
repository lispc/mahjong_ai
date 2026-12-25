#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for pure-C fast_core lookup tables and rule-based New Baselines."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import context
from algo.eval import fast_core, legacy, v2
from algo.agents.fast_dp_agent import FastEval2Agent, Eval2PlusAgent, FastRaceDPAgent
from driver import engine

TIDS = fast_core.TILE_IDS


def test_eval2_bit_parity():
    """fast_core.eval2_tiles matches pure Python eval_rec (<1e-12) with used tiles."""
    rng = random.Random(42)
    for _ in range(40):
        deck = TIDS * 4
        rng.shuffle(deck)
        h13 = deck[:13]
        used_d = {}
        for t in deck[13:35]:
            used_d[t] = used_d.get(t, 0) + 1
        ctx = context.Context()
        ctx.used = dict(used_d)
        py_v = legacy.eval_rec(list(h13), legacy.eval1_counts, ctx)
        c_v = fast_core.eval2_tiles(h13, used_d, pair_coef=0.6)
        assert abs(py_v - c_v) < 1e-12, f'py={py_v} vs c={c_v}'
    print('eval2 bit parity ok (40 random hands)')


def test_is_win_parity():
    """fast_core.is_win_tiles matches v2.is_win_with_melds across n_melds=0..3."""
    rng = random.Random(7)
    for n_melds in (0, 1, 2, 3):
        k = 14 - 3 * n_melds
        for _ in range(300):
            deck = TIDS * 4
            rng.shuffle(deck)
            h = deck[:k]
            assert fast_core.is_win_tiles(h, n_melds) == v2.is_win_with_melds(h, n_melds)
    # Explicit seven pairs vs non-strict 4-of-a-kind
    seven_p = [1, 1, 3, 3, 5, 5, 12, 12, 18, 18, 24, 24, 31, 31]
    assert fast_core.is_win_tiles(seven_p, 0, allow_7p=True)
    assert not fast_core.is_win_tiles(seven_p, 0, allow_7p=False)
    four_kind = [1, 1, 1, 1, 5, 5, 12, 12, 18, 18, 24, 24, 31, 31]
    assert not fast_core.is_win_tiles(four_kind, 0, allow_7p=True)
    print('is_win parity ok')


def test_exact_shanten_edge_cases():
    """Exact general shanten properly handles 0-pair multi-taatsu hands."""
    # 5 taatsu + 0 pairs -> true shanten is 4 (not 3!)
    h_5t = [1, 2, 4, 5, 7, 8, 11, 12, 14, 15, 21, 25, 29]
    assert fast_core.shanten_tiles(h_5t) == 4
    # 3 melds + 2 taatsu + 0 pairs -> true shanten is 1 (not 0!)
    h_3m2t = [1, 1, 1, 2, 2, 2, 3, 3, 3, 14, 15, 27, 28]
    assert fast_core.shanten_tiles(h_3m2t) == 1
    # 3 melds + 1 pair + 1 taatsu -> true shanten is 0
    h_tp = [1, 1, 1, 2, 2, 2, 3, 3, 3, 14, 15, 27, 27]
    assert fast_core.shanten_tiles(h_tp) == 0
    # 6 pairs -> 7-pairs tenpai (0)
    h_6p = [1, 1, 3, 3, 5, 5, 12, 12, 18, 18, 24, 24, 31]
    assert fast_core.shanten_tiles(h_6p, 0, allow_7p=True) == 0
    # 1 meld + 3 melds equivalent (10 closed tiles: 2 melds + 1 pair + 1 taatsu -> 0)
    h_m1 = [1, 2, 3, 11, 12, 13, 22, 22, 25, 26]
    assert fast_core.shanten_tiles(h_m1, n_melds=1) == 0
    print('exact shanten edge cases ok')


def test_new_baselines_smoke():
    """Smoke test full games with FastEval2, Eval2Plus, Eval2PlusMeld, RaceMeld."""
    for seed in range(12):
        agents = [
            FastEval2Agent('Base@0'),
            Eval2PlusAgent('E2P@1', allow_meld=False),
            Eval2PlusAgent('E2PM@2', allow_meld=True, allow_gang=True),
            FastRaceDPAgent('RaceM@3', v_tenpai_avg=0.0, allow_meld=True, allow_gang=True),
        ]
        res = engine.play_game(agents, seed=seed)
        assert res['win_type'] in ('self', 'ron', 'draw')
        # Verify tile accounting invariant: never negative remaining
        for ag in agents:
            assert all(0 <= u <= 4 for u in ag.used), f'seed={seed} bad used in {ag.name}: {ag.used}'
    print('new baselines smoke ok (12 games)')


if __name__ == '__main__':
    fast_core.init()
    test_eval2_bit_parity()
    test_is_win_parity()
    test_exact_shanten_edge_cases()
    test_new_baselines_smoke()
    print('All fast_core tests passed.')
