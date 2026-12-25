#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprehensive v2 rules & engine edge-case test suite (docs/rules-v2.md).

Pure Python stdlib + project modules only (zero third-party dependencies).
Run via:
    PYTHONPATH=. python3 tests/test_rules_v2.py
"""

from collections import Counter
import dataclasses
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent
from algo.agents.fast_dp_agent import Eval2PlusAgent, FastEval2Agent, FastRaceDPAgent
from algo.eval import fast_core
from driver import engine
from rules import (
    DATONG_108,
    HOOKS,
    JINBEI_V2,
    JINBEI_V2_RIICHI_LITE,
    NO_HONORS_PYIDS,
    PRESETS,
    HandContext,
    RuleConfig,
    get_tileset,
    meld_counts_from_melds,
    register_hook,
    resolve_ruleset,
)
from rules.ruleset import _is_physical_win_python
import tile_pool


# ---------------------------------------------------------------------------
# Deterministic Wall & Scripted Agent Test Infrastructure
# ---------------------------------------------------------------------------

# Spread-out padding order so auto-padded dummy hands never accidentally form
# winning shapes or unintended pairs/triplets.
_SPREAD_ORDER_136 = (
    [1, 4, 7, 11, 14, 17, 21, 24, 27, 31, 32, 33, 34]
    + [2, 5, 8, 12, 15, 18, 22, 25, 28, 35, 36, 37]
    + [3, 6, 9, 13, 16, 19, 23, 26, 29]
)
_SPREAD_ORDER_108 = [t for t in _SPREAD_ORDER_136 if t < 30]


def make_fixed_pool_cls(wall_tiles):
    """Return a tile_pool_cls factory yielding an exact predetermined wall."""
    tiles_snapshot = list(wall_tiles)

    class _FixedPool:
        def __init__(self, seed=None):
            self.tiles = list(tiles_snapshot)

    return _FixedPool


def build_valid_wall(hands_spec, head_draws=(), tail_draws=(), tile_set='standard_136'):
    """Build a physically valid full wall (136 or 108 tiles) with exact conservation.

    - `hands_spec`: sequence of 4 lists (each <= 13 tiles; padded to 13 with safe
      spread-out tiles if shorter).
    - `head_draws`: tiles drawn sequentially from wall head (index 52, 53, ...).
    - `tail_draws`: tiles drawn sequentially from wall tail (index -1, -2, ...).
    """
    assert len(hands_spec) == 4
    ts = get_tileset(tile_set)
    remaining = Counter({t: 4 for t in ts.valid_pyids})

    hands = [list(h) for h in hands_spec]
    for h in hands:
        assert len(h) <= 13, f'Starting hand exceeds 13 tiles: {len(h)}'
        for t in h:
            assert ts.contains(t), f'Tile {t} not in tileset {tile_set}'
            remaining[t] -= 1
            assert remaining[t] >= 0, f'Over-allocated tile {t} in hands'

    for t in head_draws:
        assert ts.contains(t), f'Head draw {t} not in tileset {tile_set}'
        remaining[t] -= 1
        assert remaining[t] >= 0, f'Over-allocated tile {t} in head_draws'

    for t in tail_draws:
        assert ts.contains(t), f'Tail draw {t} not in tileset {tile_set}'
        remaining[t] -= 1
        assert remaining[t] >= 0, f'Over-allocated tile {t} in tail_draws'

    # Pad any partial hands up to 13 tiles using spread-out tiles
    spread = _SPREAD_ORDER_136 if tile_set == 'standard_136' else _SPREAD_ORDER_108
    for i in range(4):
        need = 13 - len(hands[i])
        if need <= 0:
            continue
        # Prefer tiles not yet in hands[i] to keep dummy hands non-winning
        for pass_idx in range(4):
            for t in spread:
                if need == 0:
                    break
                if remaining[t] > 0 and hands[i].count(t) <= pass_idx:
                    hands[i].append(t)
                    remaining[t] -= 1
                    need -= 1
            if need == 0:
                break
        assert len(hands[i]) == 13, f'Failed to pad hand {i}'

    middle = []
    for t in sorted(remaining.keys()):
        if remaining[t] > 0:
            middle.extend([t] * remaining[t])

    wall = (
        hands[0] + hands[1] + hands[2] + hands[3]
        + list(head_draws)
        + middle
        + list(reversed(tail_draws))
    )
    assert len(wall) == ts.wall_size, f'Wall size {len(wall)} != {ts.wall_size}'
    expected = Counter({t: 4 for t in ts.valid_pyids})
    assert Counter(wall) == expected, 'Wall multiset does not match tileset'
    return wall


class ScriptedAgent(agent.Agent):
    """Deterministic scripted agent with full call/message instrumentation."""

    def __init__(
        self,
        name,
        discards=(),
        tenpai=False,
        peng=False,
        gang=False,
        self_gang=None,
        hu=True,
        default_tsumogiri=True,
    ):
        super().__init__(name, verbose=False)
        self._discards = list(discards)
        self._tenpai = tenpai
        self._peng = peng
        self._gang = gang
        self._self_gang = list(self_gang) if isinstance(self_gang, list) else self_gang
        self._hu = hu
        self._default_tsumogiri = default_tsumogiri
        self._last_drawn = None

        # Instrumentation logs
        self.discard_calls = 0
        self.tenpai_calls = []
        self.peng_calls = []
        self.gang_calls = []
        self.self_gang_calls = []
        self.hu_calls = []
        self.received_msgs = []
        self.tenpai_seen_at_peng = []
        self.tenpai_seen_at_gang = []

    def init_tiles(self, l):
        super().init_tiles(list(l))
        self._last_drawn = None

    def add(self, t):
        self._last_drawn = t
        return super().add(t)

    def handle_msg(self, msg):
        self.received_msgs.append((msg.sender, msg.type, msg.data))
        return super().handle_msg(msg)

    def next(self):
        self.discard_calls += 1
        if self._discards:
            t = self._discards.pop(0)
            assert t in self.cur, f'{self.name}: scripted discard {t} not in cur={sorted(self.cur)}'
        elif self._default_tsumogiri and self._last_drawn in self.cur:
            t = self._last_drawn
        else:
            t = self.cur[-1]
        self.cur.remove(t)
        self._last_drawn = None
        return t

    def declare_tenpai(self, hand, context=None):
        self.tenpai_calls.append((sorted(hand), len(self.melds)))
        if callable(self._tenpai):
            return bool(self._tenpai(hand, context))
        if isinstance(self._tenpai, list):
            return bool(self._tenpai.pop(0)) if self._tenpai else False
        return bool(self._tenpai)

    def respond_peng(self, tile_val, context=None):
        self.peng_calls.append(tile_val)
        self.tenpai_seen_at_peng.append(
            [s for s, mtype, _ in self.received_msgs if mtype == 'tenpai']
        )
        if callable(self._peng):
            return bool(self._peng(tile_val, context))
        if isinstance(self._peng, (set, frozenset)):
            return tile_val in self._peng
        if isinstance(self._peng, list):
            return bool(self._peng.pop(0)) if self._peng else False
        return bool(self._peng)

    def respond_gang(self, tile_val, context=None):
        self.gang_calls.append(tile_val)
        self.tenpai_seen_at_gang.append(
            [s for s, mtype, _ in self.received_msgs if mtype == 'tenpai']
        )
        if callable(self._gang):
            return bool(self._gang(tile_val, context))
        if isinstance(self._gang, (set, frozenset)):
            return tile_val in self._gang
        if isinstance(self._gang, list):
            return bool(self._gang.pop(0)) if self._gang else False
        return bool(self._gang)

    def choose_self_gang(self, candidates, context=None):
        self.self_gang_calls.append(list(candidates))
        if callable(self._self_gang):
            return self._self_gang(candidates, context)
        if isinstance(self._self_gang, tuple):
            return self._self_gang if self._self_gang in candidates else None
        if isinstance(self._self_gang, list):
            while self._self_gang:
                choice = self._self_gang.pop(0)
                if choice is None or choice in candidates:
                    return choice
            return None
        return None

    def respond_hu(self, tile_val, context=None):
        self.hu_calls.append(tile_val)
        if callable(self._hu):
            return bool(self._hu(tile_val, context))
        return bool(self._hu)


class V2StressAgent(agent.Agent):
    """Fast randomized/shanten-guided v2 agent exercising all actions & visibility."""

    def __init__(
        self,
        name,
        seed=0,
        tenpai_prob=1.0,
        peng_prob=0.45,
        gang_prob=0.80,
        self_gang_prob=0.85,
        noise_prob=0.15,
    ):
        super().__init__(name, verbose=False)
        self._rng = random.Random(seed)
        self._tenpai_prob = tenpai_prob
        self._peng_prob = peng_prob
        self._gang_prob = gang_prob
        self._self_gang_prob = self_gang_prob
        self._noise_prob = noise_prob
        self.ankan_msgs_other = []
        self.ankan_msgs_self = []

    def handle_msg(self, msg):
        if msg.type == 'meld' and msg.data['type'] == 'ankan':
            if msg.sender == self.name:
                self.ankan_msgs_self.append(msg.data['tile'])
            else:
                self.ankan_msgs_other.append(msg.data['tile'])
        return super().handle_msg(msg)

    def next(self):
        # Fast C shanten-guided discard with occasional exploration
        n_melds = len(self.melds)
        uniq = sorted(set(self.cur))
        if self._rng.random() < self._noise_prob or len(uniq) == 1:
            choice = self._rng.choice(uniq)
        else:
            best_sh = 99
            best_tiles = []
            c34 = fast_core.tiles_to_c34(self.cur)
            lib = fast_core._get_lib()
            t2i = fast_core.TILE_TO_IDX
            for t in uniq:
                idx = t2i[t]
                c34[idx] -= 1
                sh = int(lib.fc_shanten(c34, n_melds, 1 if n_melds == 0 else 0))
                c34[idx] += 1
                if sh < best_sh:
                    best_sh = sh
                    best_tiles = [t]
                elif sh == best_sh:
                    best_tiles.append(t)
            choice = self._rng.choice(best_tiles)
        self.cur.remove(choice)
        return choice

    def declare_tenpai(self, hand, context=None):
        return self._rng.random() < self._tenpai_prob

    def respond_peng(self, tile_val, context=None):
        return self._rng.random() < self._peng_prob

    def respond_gang(self, tile_val, context=None):
        return self._rng.random() < self._gang_prob

    def choose_self_gang(self, candidates, context=None):
        if candidates and self._rng.random() < self._self_gang_prob:
            return self._rng.choice(candidates)
        return None


def verify_game_invariants(agents, res, initial_wall=None, check_zero_sum=True):
    """Assert strict tile-count, hand-size, score-sum, and conservation invariants."""
    assert res['win_type'] in ('self', 'ron', 'draw'), f'Bad win_type: {res["win_type"]}'
    winner_name = res['winner']
    if res['win_type'] == 'draw':
        assert winner_name is None
    else:
        assert winner_name in [a.name for a in agents]

    # Per-agent closed hand & meld counts
    for ag in agents:
        assert 0 <= len(ag.melds) <= 4, f'{ag.name}: invalid meld count {len(ag.melds)}'
        expected_cur = 3 * (4 - len(ag.melds)) + (2 if ag.name == winner_name else 1)
        assert len(ag.cur) == expected_cur, (
            f'{ag.name}: len(cur)={len(ag.cur)} != expected {expected_cur} '
            f'(melds={ag.melds}, win_type={res["win_type"]}, winner={winner_name})'
        )

    # Zero-sum score accounting (v2 presets)
    if check_zero_sum:
        scores = res['scores']
        ws = res['win_scores']
        gs = res['gang_scores']
        ns = res['noten_scores']
        assert len(scores) == 4
        assert sum(scores) == 0, f'Non-zero-sum scores: {scores}'
        assert sum(ws) == 0, f'Non-zero-sum win_scores: {ws}'
        assert sum(gs) == 0, f'Non-zero-sum gang_scores: {gs}'
        assert sum(ns) == 0, f'Non-zero-sum noten_scores: {ns}'
        for i in range(4):
            assert scores[i] == ws[i] + gs[i] + ns[i], (
                f'Seat {i}: {scores[i]} != {ws[i]} + {gs[i]} + {ns[i]}'
            )

    # Exact tile multiset conservation (when full initial wall & event_log are provided)
    if initial_wall is not None and 'event_log' in res:
        log = res['event_log']
        accounted = []
        for ag in agents:
            accounted.extend(ag.cur)
            for mtype, mtile in ag.melds:
                copies = 3 if mtype == 'peng' else 4
                accounted.extend([mtile] * copies)

        head_drawn = sum(1 for e in log if e['type'] == 'draw' and not e['rinshan'])
        tail_drawn = sum(1 for e in log if e['type'] == 'draw' and e['rinshan'])
        rem_wall = initial_wall[52 + head_drawn : len(initial_wall) - tail_drawn]
        assert len(rem_wall) == log[-1]['wall_remaining'], (
            f'Remaining wall mismatch: {len(rem_wall)} vs logged {log[-1]["wall_remaining"]}'
        )
        accounted.extend(rem_wall)

        # Unclaimed discards: any 'discard' whose next non-'tenpai' event is not a claim
        n_ev = len(log)
        for i, ev in enumerate(log):
            if ev['type'] != 'discard':
                continue
            j = i + 1
            while j < n_ev and log[j]['type'] == 'tenpai':
                j += 1
            claimed = (
                j < n_ev
                and log[j]['type'] == 'claim'
                and log[j]['claim_type'] in ('hu', 'peng', 'daiminkan', 'gang')
            )
            if not claimed:
                accounted.append(ev['tile'])

        assert len(accounted) == len(initial_wall), (
            f'Total tile count {len(accounted)} != {len(initial_wall)}'
        )
        assert Counter(accounted) == Counter(initial_wall), (
            f'Tile multiset mismatch: diff='
            f'{Counter(accounted) - Counter(initial_wall)} / '
            f'{Counter(initial_wall) - Counter(accounted)}'
        )


def _strip_decision_times(event_log):
    """Strip timing jitter so two deterministic logs can be compared for equality."""
    return [{k: v for k, v in ev.items() if k != 'decision_time'} for ev in event_log]


# ---------------------------------------------------------------------------
# 0. RuleConfig & Preset Sanity (Serialization / Hashability / Python Parity)
# ---------------------------------------------------------------------------

def test_rule_config_and_python_parity():
    for name, cfg in PRESETS.items():
        # Hashable (JAX pytree static field requirement)
        assert hash(cfg) == hash(RuleConfig.from_json(cfg.to_json()))
        assert RuleConfig.from_json(cfg.to_json()) == cfg
        assert RuleConfig.from_dict(cfg.to_dict()) == cfg
        rs = resolve_ruleset(name)
        assert rs.config == cfg

    # Verify C fast_core and pure-Python fallback agree on strict/non-strict 7p & n_melds=0..4
    rs_strict = resolve_ruleset('jinbei_v2')
    rs_nonstrict = resolve_ruleset(dataclasses.replace(JINBEI_V2, strict_seven_pairs=False))
    cases = [
        ([1, 1, 3, 3, 5, 5, 11, 11, 13, 13, 21, 21, 31, 31], 0),  # strict 7 pairs
        ([1, 1, 1, 1, 5, 5, 11, 11, 13, 13, 21, 21, 31, 31], 0),  # 4-of-a-kind 7p
        ([35, 35], 4),                                            # n_melds = 4
        ([35, 36], 4),                                            # n_melds = 4 non-win
        ([1, 2, 3, 35, 35], 3),                                   # n_melds = 3
    ]
    for tiles, nm in cases:
        assert rs_strict.is_physical_win(tiles, nm) == _is_physical_win_python(tiles, nm, True, True)
        assert rs_nonstrict.is_physical_win(tiles, nm) == _is_physical_win_python(tiles, nm, True, False)
    print('  [PASS] test_rule_config_and_python_parity')


# ---------------------------------------------------------------------------
# 1. v1 Backward Compatibility
# ---------------------------------------------------------------------------

class _TenpaiFastEval2(FastEval2Agent):
    """Deterministic v1 agent that also declares tenpai when offered."""

    def declare_tenpai(self, hand, context=None):
        return True


def test_v1_backward_compatibility():
    for seed in range(15):
        def _make_agents():
            return [
                FastEval2Agent('Base@0'),
                Eval2PlusAgent('E2P@1', allow_meld=True, allow_gang=True),
                FastRaceDPAgent('Race@2', v_tenpai_avg=0.0, allow_meld=True, allow_gang=True),
                _TenpaiFastEval2('TenpaiBase@3'),
            ]

        res_none = engine.play_game(_make_agents(), seed=seed, rules=None, record_log=True)
        res_v1 = engine.play_game(_make_agents(), seed=seed, rules='jinbei_v1', record_log=True)
        res_pool = engine.play_game(
            _make_agents(), tile_pool_cls=tile_pool.Pool, seed=seed, rules=None, record_log=True
        )

        # No v2 scoring keys on v1
        for res in (res_none, res_v1, res_pool):
            assert 'scores' not in res, f'v1 result should not contain scores: {res.keys()}'
            assert 'win_scores' not in res
            assert 'gang_scores' not in res
            assert 'yaku' not in res

        # Identical outcomes & event traces across rules=None, rules='jinbei_v1', and legacy Pool
        for other in (res_v1, res_pool):
            assert res_none['winner'] == other['winner'], f'seed={seed}'
            assert res_none['win_type'] == other['win_type'], f'seed={seed}'
            assert res_none.get('dealer') == other.get('dealer'), f'seed={seed}'
            assert res_none['players_order'] == other['players_order'], f'seed={seed}'
            assert _strip_decision_times(res_none['event_log']) == _strip_decision_times(
                other['event_log']
            ), f'seed={seed} event_log diverged'

    print('  [PASS] test_v1_backward_compatibility (15 seeds)')


# ---------------------------------------------------------------------------
# 2. jinbei_v2 Mandatory Tenpai, Tenhou & Rinshan
# ---------------------------------------------------------------------------

def test_v2_mandatory_tenpai_unlocked_vs_locked():
    # Case A: Unlocked player CANNOT ron and CANNOT tsumo; once locked, CAN ron (yibaosan).
    h0 = [1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 31, 35, 36]
    # Round 1:
    #   P0 draws 35, discards 36 (declines tenpai -> unlocked, waiting on 31/35!)
    #   P1 draws 31, discards 31 -> P0 is unlocked so CANNOT ron!
    #   P2 draws 9, discards 9
    #   P3 draws 19, discards 19
    # Round 2:
    #   P0 draws 31 (completes 14-tile winning hand!) -> unlocked & not tenhou -> CANNOT tsumo!
    #   P0 discards 31, NOW declares tenpai -> locked[0] = True!
    #   P1 draws 35, discards 35 -> P0 (locked!) rons P1 (unlocked) -> yibaosan +3/-3!
    head = [35, 31, 9, 19, 31, 35]
    wall = build_valid_wall([h0, [], [], []], head_draws=head)

    p0 = ScriptedAgent('P0', discards=[36, 31], tenpai=[False, True])
    p1 = ScriptedAgent('P1', discards=[31, 35])
    p2 = ScriptedAgent('P2')
    p3 = ScriptedAgent('P3')
    agents = [p0, p1, p2, p3]

    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)

    assert res['win_type'] == 'ron'
    assert res['winner'] == 'P0'
    assert res['dealer'] == 'P1'
    assert res['multiplier'] == 1
    assert res['yaku'] == ['平胡']
    assert res['win_scores'] == [3, -3, 0, 0]
    assert res['scores'] == [3, -3, 0, 0]
    # Confirm P0 really went through both missed ron and missed tsumo before locking
    assert p0.discard_calls == 2
    assert len(p0.tenpai_calls) == 2

    # Case B: Locked player CAN tsumo (+3F / -1F x 3)
    h0_b = [1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 31, 35, 35]
    head_b = [37, 9, 19, 29, 31]
    wall_b = build_valid_wall([h0_b, [], [], []], head_draws=head_b)
    agents_b = [
        ScriptedAgent('P0', discards=[37], tenpai=True),
        ScriptedAgent('P1'),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res_b = engine.play_game(
        agents_b, tile_pool_cls=make_fixed_pool_cls(wall_b), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents_b, res_b, initial_wall=wall_b)
    assert res_b['win_type'] == 'self'
    assert res_b['winner'] == 'P0'
    assert res_b['multiplier'] == 1
    assert res_b['yaku'] == ['平胡']
    assert res_b['win_scores'] == [3, -1, -1, -1]
    assert res_b['scores'] == [3, -1, -1, -1]
    print('  [PASS] test_v2_mandatory_tenpai_unlocked_vs_locked')


def test_v2_tenhou_bypasses_mandatory_tenpai():
    # Seat 0 draws 35 on turn==0, n_draws==1 -> auto-wins immediately (Tenhou)
    h0 = [1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 31, 31, 35]
    wall = build_valid_wall([h0, [], [], []], head_draws=[35])
    agents = [ScriptedAgent(f'P{i}') for i in range(4)]

    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)
    assert res['win_type'] == 'self'
    assert res['winner'] == 'P0'
    assert res['multiplier'] == 1
    assert res['yaku'] == ['平胡']
    assert res['scores'] == [3, -1, -1, -1]
    assert agents[0].discard_calls == 0

    # Seat 1 first draw (turn==1, n_draws==2) is NOT Tenhou -> unlocked P1 must NOT auto-win!
    h1 = [1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 31, 31, 35]
    # P0 draws 9 & discards 9; P1 draws 35 (physical win, NOT tenhou!) -> must discard 35,
    # then declares tenpai; P2/P3/P0 pass; P1 draws 35 again -> NOW locked tsumo!
    wall2 = build_valid_wall([[], h1, [], []], head_draws=[9, 35, 19, 29, 8, 35])
    agents2 = [
        ScriptedAgent('P0'),
        ScriptedAgent('P1', discards=[35], tenpai=True),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res2 = engine.play_game(
        agents2, tile_pool_cls=make_fixed_pool_cls(wall2), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents2, res2, initial_wall=wall2)
    assert res2['win_type'] == 'self'
    assert res2['winner'] == 'P1'
    assert agents2[1].discard_calls == 1  # proved it did NOT win on first draw
    print('  [PASS] test_v2_tenhou_bypasses_mandatory_tenpai')


def test_v2_rinshan_bypasses_mandatory_tenpai_and_mult_2x():
    # Case A: Single ankan -> tail replacement draw completes 平胡 -> bypasses mandatory tenpai & ×2
    # P0 starts [1,1,1,1, 11,12,13, 21,22,23, 35,35,35], head draw 37, ankans 1 -> tail draw 37 -> WIN!
    h0 = [1, 1, 1, 1, 11, 12, 13, 21, 22, 23, 35, 35, 35]
    wall = build_valid_wall([h0, [], [], []], head_draws=[37], tail_draws=[37])
    agents = [
        ScriptedAgent('P0', self_gang=('ankan', 1)),
        ScriptedAgent('P1'),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)
    assert res['win_type'] == 'self'
    assert res['winner'] == 'P0'
    assert res['is_rinshan'] is True
    assert res['multiplier'] == 2
    assert res['yaku'] == ['杠上开花']
    assert res['win_scores'] == [6, -2, -2, -2]   # 平胡杠开 = +6 / -2x3
    assert res['gang_scores'] == [6, -2, -2, -2]  # ankan = +6 / -2x3
    assert res['scores'] == [12, -4, -4, -4]

    # Case B: Consecutive gangs (杠上杠) -> rinshan multiplier still applied ONLY once (×2, not ×4)
    h0_2 = [1, 1, 1, 1, 2, 2, 2, 11, 12, 13, 21, 22, 23]
    wall2 = build_valid_wall([h0_2, [], [], []], head_draws=[37], tail_draws=[2, 37])
    agents2 = [
        ScriptedAgent('P0', self_gang=[('ankan', 1), ('ankan', 2)]),
        ScriptedAgent('P1'),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res2 = engine.play_game(
        agents2, tile_pool_cls=make_fixed_pool_cls(wall2), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents2, res2, initial_wall=wall2)
    assert res2['win_type'] == 'self'
    assert res2['is_rinshan'] is True
    assert res2['multiplier'] == 2
    assert res2['yaku'] == ['杠上开花']
    assert res2['win_scores'] == [6, -2, -2, -2]
    assert res2['gang_scores'] == [12, -4, -4, -4]
    assert res2['scores'] == [18, -6, -6, -6]

    # Case C: Daiminkan rinshan (P0 feeds 1m to P1 -> P1 daiminkans -> tail draw completes 平胡 -> ×2)
    h0_3 = [1]
    h1_3 = [1, 1, 1, 11, 12, 13, 21, 22, 23, 35, 35, 35, 37]
    wall3 = build_valid_wall([h0_3, h1_3, [], []], head_draws=[9], tail_draws=[37])
    agents3 = [
        ScriptedAgent('P0', discards=[1]),
        ScriptedAgent('P1', gang={1}),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res3 = engine.play_game(
        agents3, tile_pool_cls=make_fixed_pool_cls(wall3), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents3, res3, initial_wall=wall3)
    assert res3['win_type'] == 'self'
    assert res3['winner'] == 'P1'
    assert res3['is_rinshan'] is True
    assert res3['multiplier'] == 2
    assert res3['win_scores'] == [-2, 6, -2, -2]
    assert res3['gang_scores'] == [-3, 3, 0, 0]
    assert res3['scores'] == [-5, 9, -2, -2]

    # Case D: Buhang rinshan (P0 pengs 1m, discards 37 -> closed has 4th 1m; next turn draws 18,
    # buhangs 1m -> closed wait 18 -> tail draw 18 completes 平胡 -> bypasses tenpai & ×2)
    h0_4 = [1, 1, 1, 11, 12, 13, 21, 22, 23, 35, 35, 35, 37]
    wall4 = build_valid_wall(
        [h0_4, [], [], []], head_draws=[9, 1, 19, 29, 8, 18], tail_draws=[18]
    )
    agents4 = [
        ScriptedAgent('P0', discards=[9, 37], peng={1}, self_gang=('buhang', 1), tenpai=False),
        ScriptedAgent('P1', discards=[1]),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res4 = engine.play_game(
        agents4, tile_pool_cls=make_fixed_pool_cls(wall4), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents4, res4, initial_wall=wall4)
    assert res4['win_type'] == 'self'
    assert res4['winner'] == 'P0'
    assert res4['is_rinshan'] is True
    assert res4['multiplier'] == 2
    assert res4['win_scores'] == [6, -2, -2, -2]
    assert res4['gang_scores'] == [3, -1, -1, -1]
    assert res4['scores'] == [9, -3, -3, -3]

    # Case E: is_rinshan resets to False once player discards after non-winning tail draw
    h0_5 = [1, 1, 1, 1, 11, 12, 13, 21, 22, 23, 35, 35, 35]
    # P0 draws 37 -> ankans 1 -> tail draw 9 (non-win!) -> discards 9 & declares tenpai ->
    # P1/P2/P3 discard junk -> P0 draws 37 on normal head draw -> normal 1x tsumo (NOT rinshan!)
    wall5 = build_valid_wall([h0_5, [], [], []], head_draws=[37, 19, 29, 8, 37], tail_draws=[9])
    agents5 = [
        ScriptedAgent('P0', discards=[9], self_gang=('ankan', 1), tenpai=True),
        ScriptedAgent('P1'),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res5 = engine.play_game(
        agents5, tile_pool_cls=make_fixed_pool_cls(wall5), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents5, res5, initial_wall=wall5)
    assert res5['win_type'] == 'self'
    assert res5['is_rinshan'] is False
    assert res5['multiplier'] == 1
    assert res5['yaku'] == ['平胡']
    assert res5['win_scores'] == [3, -1, -1, -1]
    assert res5['gang_scores'] == [6, -2, -2, -2]
    assert res5['scores'] == [9, -3, -3, -3]
    print('  [PASS] test_v2_rinshan_bypasses_mandatory_tenpai_and_mult_2x')


# ---------------------------------------------------------------------------
# 3. Tenpai Edge Cases
# ---------------------------------------------------------------------------

def test_v2_tenpai_after_melds_1_2_3_and_4():
    # Test n_melds = 1, 2, 3 in full play_game runs (peng -> discard -> declare tenpai -> win)
    for n_pengs in (1, 2, 3):
        peng_tiles = [1, 4, 7][:n_pengs]  # non-adjacent so pairs never form sequences
        h0 = []
        for pt in peng_tiles:
            h0.extend([pt, pt])
        if n_pengs == 1:
            h0.extend([11, 12, 13, 21, 22, 23, 35, 35, 35, 37, 29])
            p0_discards = [9, 29]
        elif n_pengs == 2:
            h0.extend([11, 12, 13, 21, 22, 23, 37, 26, 29])
            p0_discards = [9, 26, 29]
        else:  # n_pengs == 3
            h0.extend([11, 12, 13, 37, 22, 26, 29])
            p0_discards = [9, 22, 26, 29]
        assert len(h0) == 13

        # Sequence:
        #   P0 draws 9, discards 9.
        #   For each pt in peng_tiles: P1 draws pt, discards pt -> P0 pengs pt, discards next junk.
        #   After final peng + discard, P0 declares tenpai (n_melds == n_pengs)!
        #   Then P1 draws 37, discards 37 -> P0 (locked!) rons!
        head = [9] + peng_tiles + [37]
        wall = build_valid_wall([h0, [], [], []], head_draws=head)

        p0 = ScriptedAgent('P0', discards=p0_discards, peng=set(peng_tiles), tenpai=True)
        p1 = ScriptedAgent('P1', discards=peng_tiles + [37])
        p2 = ScriptedAgent('P2')
        p3 = ScriptedAgent('P3')
        agents = [p0, p1, p2, p3]

        res = engine.play_game(
            agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
        )
        verify_game_invariants(agents, res, initial_wall=wall)
        assert len(p0.melds) == n_pengs, f'Expected {n_pengs} melds, got {p0.melds}'
        assert len(p0.tenpai_calls) == 1 and p0.tenpai_calls[0][1] == n_pengs
        assert res['win_type'] == 'ron'
        assert res['winner'] == 'P0'
        assert res['dealer'] == 'P1'
        assert res['scores'] == [3, -3, 0, 0]

    # Also verify n_melds = 4 (single tile closed hand waiting on its pair)
    rs = resolve_ruleset('jinbei_v2')
    melds4 = [('peng', 1), ('peng', 2), ('peng', 3), ('peng', 4)]
    assert rs.legal_waits([37], meld_counts_from_melds(melds4), 4) == [37]
    assert rs.can_declare_tenpai([37], meld_counts_from_melds(melds4), 4, False) is True
    print('  [PASS] test_v2_tenpai_after_melds_1_2_3_and_4')


def test_v2_false_tenpai_banned_and_empty_wait_allowed():
    rs = resolve_ruleset('jinbei_v2')

    # 1a. Unit check: 虚听 via 4-in-hand (1111m as only wait) -> banned
    h_4inhand = [1, 1, 1, 1, 11, 12, 13, 21, 22, 23, 35, 35, 35]
    assert rs.legal_waits(h_4inhand, {}, 0) == []
    assert rs.can_declare_tenpai(h_4inhand, {}, 0, False) is False

    # 1b. Engine check: P0 draws 37, discards 37 leaving 1111m as only wait -> declare_tenpai NOT called
    wall_a = build_valid_wall([h_4inhand, [], [], []], head_draws=[37])
    p0_a = ScriptedAgent('P0', discards=[37], tenpai=True)
    agents_a = [p0_a, ScriptedAgent('P1'), ScriptedAgent('P2'), ScriptedAgent('P3')]
    res_a = engine.play_game(
        agents_a, tile_pool_cls=make_fixed_pool_cls(wall_a), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents_a, res_a, initial_wall=wall_a)
    assert len(p0_a.tenpai_calls) == 0, f'虚听 (4-in-hand) should never offer tenpai: {p0_a.tenpai_calls}'

    # 2a. Unit check: 虚听 via peng(1m) + 1m as only wait -> banned (own_total[1] = 3 + 1 = 4)
    h_peng1 = [1, 11, 12, 13, 21, 22, 23, 35, 35, 35]
    assert rs.legal_waits(h_peng1, {1: 3}, 1) == []
    assert rs.can_declare_tenpai(h_peng1, {1: 3}, 1, False) is False

    # 2b. Unit check: peng(1m) + [1,2,3,4,...] waits on 1 (blocked) AND 4 (allowed) -> legal_waits == [4]
    h_peng1_plus4 = [1, 2, 3, 4, 11, 12, 13, 21, 22, 23]
    assert rs.legal_waits(h_peng1_plus4, {1: 3}, 1) == [4]
    assert rs.can_declare_tenpai(h_peng1_plus4, {1: 3}, 1, False) is True

    # 2c. Engine check: P0 pengs 1m, later completes 11-12-13 and discards 37 ->
    # closed=[1, 11,12,13, 21,22,23, 35,35,35] + melds=[('peng', 1)] ->
    # own_total[1] == 4 -> 虚听, declare_tenpai NEVER called!
    h0_b = [1, 1, 1, 11, 12, 14, 21, 22, 23, 35, 35, 35, 37]
    wall_b = build_valid_wall([h0_b, [], [], []], head_draws=[9, 1, 19, 29, 8, 13])
    p0_b = ScriptedAgent('P0', discards=[9, 14, 37], peng={1}, tenpai=True)
    p1_b = ScriptedAgent('P1', discards=[1])
    agents_b = [p0_b, p1_b, ScriptedAgent('P2'), ScriptedAgent('P3')]
    res_b = engine.play_game(
        agents_b, tile_pool_cls=make_fixed_pool_cls(wall_b), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents_b, res_b, initial_wall=wall_b)
    assert p0_b.melds == [('peng', 1)]
    assert len(p0_b.tenpai_calls) == 0, f'虚听 (peng+1) should never offer tenpai: {p0_b.tenpai_calls}'

    # 3a. 空听 allowed (case 1: kanchan wait on 2m where all 4 copies of 2m are outside
    # own hand/melds — 3 already discarded by P1, and P0 discards the 4th 2m as declaration discard!):
    # Closed [1, 3, 11, 12, 13, 21, 22, 23, 35, 35, 35, 37, 37] has STRICTLY ONE wait: [2]!
    h_empty = [1, 3, 11, 12, 13, 21, 22, 23, 35, 35, 35, 37, 37]
    assert rs.legal_waits(h_empty, {}, 0) == [2]
    assert rs.can_declare_tenpai(h_empty, {}, 0, False) is True

    h1_c = [2, 2, 2]
    # Round 1..3: P0 declines tenpai while P1 discards three 2m;
    # Round 4: P0 (unlocked!) draws the 4th 2m (cannot tsumo), discards 2m -> declares 空听!
    wall_c = build_valid_wall(
        [h_empty, h1_c, [], []],
        head_draws=[9, 8, 18, 28, 7, 17, 27, 6, 16, 26, 5, 15, 2],
    )
    p0_c = ScriptedAgent('P0', discards=[9, 7, 16, 2], tenpai=[False, False, False, True])
    p1_c = ScriptedAgent('P1', discards=[2, 2, 2])
    agents_c = [p0_c, p1_c, ScriptedAgent('P2'), ScriptedAgent('P3')]
    res_c = engine.play_game(
        agents_c, tile_pool_cls=make_fixed_pool_cls(wall_c), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents_c, res_c, initial_wall=wall_c)
    assert len(p0_c.tenpai_calls) == 4
    assert p0_c.discard_calls == 4  # locked on round 4 -> forced tsumogiri for rest of game
    tenpai_evs = [e for e in res_c['event_log'] if e['type'] == 'tenpai' and e['player'] == 'P0']
    assert len(tenpai_evs) == 1

    # 3b. 空听 allowed (case 2: opponent already discarded/penged all 3 other copies of wait 31):
    h0_d = [1, 2, 3, 11, 12, 13, 21, 22, 23, 35, 35, 35, 31]  # only wait: 31
    h1_d = [31, 31, 31]
    # Round 1: P0 draws 9, discards 9 (declines tenpai); P1 discards 31; P2/P3 discard junk;
    # Round 2: P0 discards draw (declines); P1 discards 31; ... Round 3: P1 discards 3rd 31;
    # Round 4: P0 draws 29, discards 29 -> ALL 3 other 31s are already in discard pile -> P0 declares 空听!
    wall_d = build_valid_wall(
        [h0_d, h1_d, [], []],
        head_draws=[9, 8, 18, 28, 7, 17, 27, 6, 16, 26, 5, 15, 29],
    )
    p0_d = ScriptedAgent('P0', tenpai=[False, False, False, True])
    p1_d = ScriptedAgent('P1', discards=[31, 31, 31])
    agents_d = [p0_d, p1_d, ScriptedAgent('P2'), ScriptedAgent('P3')]
    res_d = engine.play_game(
        agents_d, tile_pool_cls=make_fixed_pool_cls(wall_d), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents_d, res_d, initial_wall=wall_d)
    assert len(p0_d.tenpai_calls) == 4
    tenpai_evs_d = [e for e in res_d['event_log'] if e['type'] == 'tenpai' and e['player'] == 'P0']
    assert len(tenpai_evs_d) == 1
    print('  [PASS] test_v2_false_tenpai_banned_and_empty_wait_allowed')


def test_v2_declaration_discard_ronned_fails_tenpai_yibaosan():
    # P1 locks first (waiting on 37). Then P0 reaches tenpai by discarding 37 and declares tenpai.
    # P1 rons P0's declaration discard 37 -> P0's tenpai FAILS -> unlocked dealer -> yibaosan -3F/+3F!
    h0 = [1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 31, 35, 37]  # draws 35, discards 37 -> wait 31/35
    h1 = [4, 5, 6, 14, 15, 16, 24, 25, 26, 32, 32, 32, 37]  # waits on 37
    # Round 1:
    #   P0 draws 9, discards 9 (not tenpai)
    #   P1 draws 19, discards 19 -> declares tenpai (locked[1] = True!)
    #   P2 draws 29, discards 29
    #   P3 draws 8, discards 8
    # Round 2:
    #   P0 draws 35, discards 37 AND declares tenpai -> P1 rons 37!
    wall = build_valid_wall([h0, h1, [], []], head_draws=[9, 19, 29, 8, 35])
    p0 = ScriptedAgent('P0', discards=[9, 37], tenpai=True)
    p1 = ScriptedAgent('P1', discards=[19], tenpai=True)
    p2 = ScriptedAgent('P2')
    p3 = ScriptedAgent('P3')
    agents = [p0, p1, p2, p3]

    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)
    assert res['win_type'] == 'ron'
    assert res['winner'] == 'P1'
    assert res['dealer'] == 'P0'
    assert len(p0.tenpai_calls) == 1  # P0 attempted to declare tenpai on 37
    # P0's tenpai MUST NOT have committed
    p0_tenpai_events = [e for e in res['event_log'] if e['type'] == 'tenpai' and e['player'] == 'P0']
    assert len(p0_tenpai_events) == 0, 'Declaration discard ronned must NOT commit tenpai'
    assert all(not (s == 'P0' and t == 'tenpai') for s, t, _ in p1.received_msgs)
    # Un-tenpai dealer into locked winner => yibaosan -3F / +3F!
    assert res['win_scores'] == [-3, 3, 0, 0]
    assert res['scores'] == [-3, 3, 0, 0]
    print('  [PASS] test_v2_declaration_discard_ronned_fails_tenpai_yibaosan')


def test_v2_declaration_discard_pass_peng_daiminkan_commits_tenpai():
    # Three scenarios where P0 declares tenpai on discard 37:
    #   (A) All pass -> locked[0]=True -> later P0 tsumogiris 29 into locked P1 -> pays only -1/+1!
    #   (B) P2 pengs 37 -> locked[0]=True (visible to P2 BEFORE respond_peng) -> later P0 deals 29 to P1 -> -1/+1!
    #   (C) P2 daiminkans 37 -> locked[0]=True (visible to P2 BEFORE respond_gang) -> gang_scores [-3,0,+3,0],
    #       later P0 deals 29 to P1 -> win_scores [-1,+1,0,0], total [-4,+1,+3,0]!
    for mode in ('pass', 'peng', 'daiminkan'):
        h0 = [1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 31, 31, 35]  # waits on 35
        h1 = [4, 5, 6, 14, 15, 16, 24, 25, 26, 32, 32, 32, 29]  # waits on 29
        h2 = [37, 37, 37] if mode == 'daiminkan' else ([37, 37] if mode == 'peng' else [])

        if mode == 'pass':
            # P0 draws 37, discards 37 (declares tenpai -> all pass, commits!).
            # P1 draws 19, discards 19 (declares tenpai -> commits!).
            # P2 draws 18, discards 18; P3 draws 28, discards 28.
            # P0 draws 29 -> forced tsumogiri 29 -> P1 rons!
            head = [37, 19, 18, 28, 29]
            tail = []
        elif mode == 'peng':
            # Round 1: P0 draws 9 (declines? No, P0 isn't tenpai yet if starts with junk 37? Let's put 37 in head!)
            # Wait: let P1 lock first? Or P0 locks first on 37 -> P2 pengs 37 -> P2 discards 18 ->
            # P3 draws 28, discards 28 -> P0 draws 8 (tsumogiri 8) -> P1 draws 19, discards 19 (locks!) ->
            # P2 draws 17, discards 17 -> P3 draws 27, discards 27 -> P0 draws 29 (tsumogiri 29) -> P1 rons!
            head = [37, 28, 8, 19, 17, 27, 29]
            tail = []
        else:  # daiminkan
            # P0 draws 37, discards 37 (declares tenpai -> commits -> P2 daiminkans 37!).
            # P2 tail-draws 18, discards 18 -> P3 draws 28, discards 28 -> P0 draws 8 (tsumogiri 8) ->
            # P1 draws 19, discards 19 (locks!) -> P2 draws 17, discards 17 -> P3 draws 27, discards 27 ->
            # P0 draws 29 (tsumogiri 29) -> P1 rons!
            head = [37, 28, 8, 19, 17, 27, 29]
            tail = [18]

        wall = build_valid_wall([h0, h1, h2, []], head_draws=head, tail_draws=tail)
        p0 = ScriptedAgent('P0', discards=[37], tenpai=True)
        p1 = ScriptedAgent('P1', discards=[19], tenpai=True)
        p2 = ScriptedAgent(
            'P2',
            peng=(mode == 'peng'),
            gang=(mode == 'daiminkan'),
        )
        p3 = ScriptedAgent('P3')
        agents = [p0, p1, p2, p3]

        res = engine.play_game(
            agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
        )
        verify_game_invariants(agents, res, initial_wall=wall)

        assert res['win_type'] == 'ron', f'mode={mode}: {res}'
        assert res['winner'] == 'P1', f'mode={mode}: {res}'
        assert res['dealer'] == 'P0', f'mode={mode}: {res}'
        # P0 committed tenpai on 37 -> never called next() again!
        assert p0.discard_calls == 1, f'mode={mode}: P0 should be locked after turn 0'
        assert any(e['type'] == 'tenpai' and e['player'] == 'P0' for e in res['event_log'])
        # Both P0 and P1 locked => ONLY -1F / +1F (no yibaosan!)
        assert res['win_scores'] == [-1, 1, 0, 0], f'mode={mode}: {res["win_scores"]}'

        if mode == 'pass':
            assert res['gang_scores'] == [0, 0, 0, 0]
            assert res['scores'] == [-1, 1, 0, 0]
        elif mode == 'peng':
            assert p2.melds == [('peng', 37)]
            assert 'P0' in p2.tenpai_seen_at_peng[0], 'P2 must see P0 tenpai before respond_peng'
            assert res['gang_scores'] == [0, 0, 0, 0]
            assert res['scores'] == [-1, 1, 0, 0]
        else:
            assert p2.melds == [('daiminkan', 37)]
            assert 'P0' in p2.tenpai_seen_at_gang[0], 'P2 must see P0 tenpai before respond_gang'
            assert res['gang_scores'] == [-3, 0, 3, 0]
            assert res['scores'] == [-4, 1, 3, 0]

    print('  [PASS] test_v2_declaration_discard_pass_peng_daiminkan_commits_tenpai')


def test_v2_locked_player_restrictions_and_forced_tsumogiri():
    # P0 pengs 11, then declares tenpai holding:
    #   melds=[('peng', 11)], closed=[1, 1, 1, 21, 22, 23, 35, 35, 35, 37] (wait: 37).
    # While locked:
    #   1. P1 discards 1 (P0 has 3 copies -> would be peng/daiminkan) -> NOT offered!
    #   2. P0 draws 1 (4 copies -> would be ankan) -> choose_self_gang NOT called, forced tsumogiri 1!
    #   3. P0 draws 11 (matches peng(11) -> would be buhang) -> choose_self_gang NOT called, forced tsumogiri 11!
    #   4. P0 draws 37 -> auto-tsumo!
    h0 = [1, 1, 1, 11, 11, 21, 22, 23, 35, 35, 35, 37, 29]
    # Round 1:
    #   P0 draws 9, discards 9 (not tenpai)
    #   P1 draws 11, discards 11 -> P0 pengs 11, discards 29 -> declares tenpai (locked[0] = True!)
    #   P1 draws 1, discards 1 (P0 locked -> no peng, no daiminkan!)
    #   P2 draws 18, discards 18
    #   P3 draws 28, discards 28
    # Round 2:
    #   P0 draws 1 -> forced tsumogiri 1 (no ankan, no next()!)
    #   P1 draws 17, discards 17; P2 draws 27, discards 27; P3 draws 8, discards 8
    # Round 3:
    #   P0 draws 11 -> forced tsumogiri 11 (no buhang, no next()!)
    #   P1 draws 16, discards 16; P2 draws 26, discards 26; P3 draws 7, discards 7
    # Round 4:
    #   P0 draws 37 -> auto-tsumo!
    # Note: after P0 pengs 11 and discards 29, next turn is P1!
    # Make sure we don't allocate > 4 copies of 1 or 11:
    #   h0 has three 1s, head has one 1 (P1 discards 1) -> oops, then P0 can't also draw 1!
    #   Fix: use 35 for P1's discard (P0 has three 35s, 4th 35 drawn & discarded by P1)
    #   and 1 for P0's ankan attempt (P0 has three 1s, 4th 1 drawn by P0)!
    #   And for 11: h0 has two 11s, P1 draws/discards 3rd 11 (peng'd by P0), P0 draws 4th 11 (buhang attempt)!
    head = [9, 11, 35, 18, 28, 1, 17, 27, 8, 11, 16, 26, 7, 37]
    wall = build_valid_wall([h0, [], [], []], head_draws=head)

    p0 = ScriptedAgent(
        'P0',
        discards=[9, 29],
        peng=True,
        gang=True,
        self_gang=lambda cands, ctx: cands[0],
        tenpai=True,
    )
    p1 = ScriptedAgent('P1', discards=[11, 35, 17, 16])
    p2 = ScriptedAgent('P2')
    p3 = ScriptedAgent('P3')
    agents = [p0, p1, p2, p3]

    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)

    assert res['win_type'] == 'self'
    assert res['winner'] == 'P0'
    assert p0.melds == [('peng', 11)]  # unchanged (no buhang, no ankan, no daiminkan)
    assert p0.peng_calls == [11]       # never offered peng after locking
    assert p0.gang_calls == []         # never offered daiminkan after locking
    assert p0.self_gang_calls == []    # never offered ankan or buhang after locking
    assert p0.discard_calls == 2       # only the 2 unlocked discards (9, 29)

    locked_discards = [
        e['tile'] for e in res['event_log']
        if e['type'] == 'discard' and e['player'] == 'P0' and e['locked']
    ]
    assert locked_discards == [1, 11], f'Expected forced tsumogiri [1, 11], got {locked_discards}'
    print('  [PASS] test_v2_locked_player_restrictions_and_forced_tsumogiri')


# ---------------------------------------------------------------------------
# 4. Gang, Chankan & Wall Exhaustion
# ---------------------------------------------------------------------------

def test_v2_daiminkan_scoring_and_tail_draw():
    # P0 discards 31 -> P2 holds [31, 31, 31] -> daiminkan (+3 P2 / -3 P0) -> tail replacement draw!
    h0 = [31]
    h2 = [31, 31, 31]
    tail_tile = 29
    wall = build_valid_wall([h0, [], h2, []], head_draws=[9], tail_draws=[tail_tile])

    p0 = ScriptedAgent('P0', discards=[31])
    p1 = ScriptedAgent('P1')
    p2 = ScriptedAgent('P2', gang={31})
    p3 = ScriptedAgent('P3')
    agents = [p0, p1, p2, p3]

    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)

    assert p2.melds == [('daiminkan', 31)]
    # All 4 players received public daiminkan notification with tile=31
    for ag in agents:
        assert ('P2', 'meld', {'type': 'daiminkan', 'tile': 31}) in ag.received_msgs

    # Replacement draw came from wall tail (tail_tile) with rinshan=True
    rinshan_draws = [e for e in res['event_log'] if e['type'] == 'draw' and e['rinshan']]
    assert len(rinshan_draws) == 1
    assert rinshan_draws[0]['player'] == 'P2'
    assert rinshan_draws[0]['tile'] == tail_tile

    # Game ended in draw (nobody declares tenpai) -> gang score survives: +3 P2 / -3 P0
    assert res['win_type'] == 'draw'
    assert res['gang_scores'] == [-3, 0, 3, 0]
    assert res['scores'] == [-3, 0, 3, 0]
    print('  [PASS] test_v2_daiminkan_scoring_and_tail_draw')


def test_v2_ankan_scoring_hidden_visibility_and_no_chankan():
    # P1 locks waiting on 31? Wait: if P0 holds four 31s, P1 can't wait on 31 as a pair,
    # wait — P1 CAN wait on 31 via suited sequence! Use suited tile 5m (5) instead of 31!
    # P1 has [4, 6, 11, 12, 13, 21, 22, 23, 32, 32, 32, 35, 35] -> locked waiting on 5m!
    # Wait: if P0 holds four 5m, P1 holds 0 copies of 5m -> own_total_P1[5m] = 0 < 4 -> P1 CAN legally
    # declare tenpai waiting on 5m (空听!), AND then P0 ankans 5m!
    # Verify: P1 CANNOT chankan P0's ankan(5m)!
    h0 = [5, 5, 5, 5]
    h1 = [4, 6, 11, 12, 13, 21, 22, 23, 32, 32, 32, 35, 35]  # waits on 5m!
    tail_tile = 29
    # Round 1: P0 draws 9, declines self_gang on turn 0, discards 9;
    #   P1 draws 19, discards 19, declares tenpai (locked[1]=True waiting on 5m!);
    #   P2/P3 discard junk;
    # Round 2: P0 draws 8, executes ankan(5) -> NOT chankan'd by locked P1!
    wall = build_valid_wall(
        [h0, h1, [], []], head_draws=[9, 19, 18, 28, 8], tail_draws=[tail_tile]
    )
    p0 = ScriptedAgent('P0', self_gang=[None, ('ankan', 5)])
    p1 = ScriptedAgent('P1', discards=[19], tenpai=True)
    p2 = ScriptedAgent('P2')
    p3 = ScriptedAgent('P3')
    agents = [p0, p1, p2, p3]

    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)

    assert p0.melds == [('ankan', 5)]
    assert res['is_chankan'] is False
    assert res['win_type'] == 'draw'  # P1 could NOT chankan ankan(5) and no 5m remains in wall!
    assert res['gang_scores'] == [6, -2, -2, -2]
    assert res['scores'] == [6, -2, -2, -2]

    # Hidden visibility: ganger sees real tile 5, others see tile=None!
    assert ('P0', 'meld', {'type': 'ankan', 'tile': 5}) in p0.received_msgs
    for other in (p1, p2, p3):
        assert ('P0', 'meld', {'type': 'ankan', 'tile': None}) in other.received_msgs
        assert ('P0', 'meld', {'type': 'ankan', 'tile': 5}) not in other.received_msgs

    # Replacement draw came from wall tail
    rinshan_draws = [e for e in res['event_log'] if e['type'] == 'draw' and e['rinshan']]
    assert len(rinshan_draws) == 1 and rinshan_draws[0]['tile'] == tail_tile
    print('  [PASS] test_v2_ankan_scoring_hidden_visibility_and_no_chankan')


def test_v2_buhang_in_place_upgrade_and_scoring():
    # P0 pengs 1m -> later (delayed buhang, holding 4th 1m while drawing junk 8) upgrades in-place!
    h0 = [1, 1, 1]
    tail_tile = 29
    # Round 1: P0 draws 9, discards 9; P1 draws 1, discards 1 -> P0 pengs 1 (melds=[('peng', 1)]),
    #   discards 28 (from padding or initial? put 28 in h0!);
    #   P1, P2, P3 discard junk;
    # Round 2: P0 draws 8 (NOT 1m — tests delayed buhang too!) -> chooses ('buhang', 1)!
    h0 = [1, 1, 1, 28]
    wall = build_valid_wall(
        [h0, [], [], []], head_draws=[9, 1, 19, 18, 27, 8], tail_draws=[tail_tile]
    )
    p0 = ScriptedAgent('P0', discards=[9, 28], peng={1}, self_gang=('buhang', 1))
    p1 = ScriptedAgent('P1', discards=[1])
    p2 = ScriptedAgent('P2')
    p3 = ScriptedAgent('P3')
    agents = [p0, p1, p2, p3]

    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)

    # Upgraded in-place: len(melds) == 1 and entry is ('buhang', 1)
    assert len(p0.melds) == 1
    assert p0.melds == [('buhang', 1)]
    assert 1 not in p0.cur
    for ag in agents:
        assert ('P0', 'meld', {'type': 'buhang', 'tile': 1}) in ag.received_msgs

    rinshan_draws = [e for e in res['event_log'] if e['type'] == 'draw' and e['rinshan']]
    assert len(rinshan_draws) == 1 and rinshan_draws[0]['tile'] == tail_tile

    assert res['win_type'] == 'draw'
    assert res['gang_scores'] == [3, -1, -1, -1]
    assert res['scores'] == [3, -1, -1, -1]
    print('  [PASS] test_v2_buhang_in_place_upgrade_and_scoring')


def test_v2_chankan_on_buhang_voids_gang_and_yibaosan_and_head_bump():
    # Case A: Single locked winner (P2) chankans P0's buhang(5m) -> voids gang score, yibaosan -3F/+3F!
    h0 = [5, 5, 5, 28]
    h2 = [4, 6, 11, 12, 13, 21, 22, 23, 32, 32, 32, 35, 35]  # waits on 5m
    # Round 1:
    #   P0 draws 9, discards 9
    #   P1 draws 5, discards 5 -> P0 pengs 5 (melds=[('peng', 5)]), discards 28
    #   P1 draws 19, discards 19
    #   P2 draws 29, discards 29 -> declares tenpai (locked[2] = True waiting on 5m!)
    #   P3 draws 18, discards 18
    # Round 2:
    #   P0 draws 8, attempts ('buhang', 5) -> P2 CHANKANS 5!
    wall = build_valid_wall([h0, [], h2, []], head_draws=[9, 5, 19, 29, 18, 8])
    p0 = ScriptedAgent('P0', discards=[9, 28], peng={5}, self_gang=('buhang', 5))
    p1 = ScriptedAgent('P1', discards=[5])
    p2 = ScriptedAgent('P2', discards=[29], tenpai=True)
    p3 = ScriptedAgent('P3')
    agents = [p0, p1, p2, p3]

    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)

    assert res['win_type'] == 'ron'
    assert res['is_chankan'] is True
    assert res['winner'] == 'P2'
    assert res['dealer'] == 'P0'
    assert p0.melds == [('peng', 5)]          # buhang voided, meld stays peng
    assert res['gang_scores'] == [0, 0, 0, 0] # 0 gang score!
    assert res['win_scores'] == [-3, 0, 3, 0] # P0 unlocked -> yibaosan -3F/+3F!
    assert res['scores'] == [-3, 0, 3, 0]

    # Case B: Head bump (截胡) on chankan — BOTH P1 (offset 1) and P2 (offset 2) locked waiting on 5m!
    h1_b = [4, 6, 14, 15, 16, 24, 25, 26, 33, 33, 33, 36, 36]  # waits on 5m
    h2_b = [4, 6, 11, 12, 13, 21, 22, 23, 32, 32, 32, 35, 35]  # waits on 5m
    wall_b = build_valid_wall([h0, h1_b, h2_b, []], head_draws=[9, 5, 19, 29, 18, 8])
    agents_b = [
        ScriptedAgent('P0', discards=[9, 28], peng={5}, self_gang=('buhang', 5)),
        ScriptedAgent('P1', discards=[5, 19], tenpai=True),
        ScriptedAgent('P2', discards=[29], tenpai=True),
        ScriptedAgent('P3'),
    ]
    res_b = engine.play_game(
        agents_b, tile_pool_cls=make_fixed_pool_cls(wall_b), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents_b, res_b, initial_wall=wall_b)
    assert res_b['is_chankan'] is True
    assert res_b['winner'] == 'P1'  # offset 1 beats offset 2 (截胡)
    assert res_b['dealer'] == 'P0'
    assert res_b['gang_scores'] == [0, 0, 0, 0]
    assert res_b['scores'] == [-3, 3, 0, 0]

    # Case C: Earlier completed ankan score SURVIVES when a later buhang is chankan'd!
    h0_c = [5, 5, 5, 31, 31, 31, 31, 28]
    h2_c = [4, 6, 11, 12, 13, 21, 22, 23, 32, 32, 32, 35, 35]  # waits on 5m
    # Round 1:
    #   P0 draws 9 -> ankans 31 (+6/-2x3, tail draw 37) -> discards 9
    #   P1 draws 5, discards 5 -> P0 pengs 5, discards 28
    #   P1 draws 19, discards 19; P2 draws 29, discards 29 (locks on 5m!); P3 draws 18, discards 18
    # Round 2:
    #   P0 draws 8, attempts buhang(5) -> P2 chankans 5!
    wall_c = build_valid_wall(
        [h0_c, [], h2_c, []], head_draws=[9, 5, 19, 29, 18, 8], tail_draws=[37]
    )
    agents_c = [
        ScriptedAgent('P0', discards=[9, 28], peng={5}, self_gang=[('ankan', 31), ('buhang', 5)]),
        ScriptedAgent('P1', discards=[5]),
        ScriptedAgent('P2', discards=[29], tenpai=True),
        ScriptedAgent('P3'),
    ]
    res_c = engine.play_game(
        agents_c, tile_pool_cls=make_fixed_pool_cls(wall_c), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents_c, res_c, initial_wall=wall_c)
    assert res_c['is_chankan'] is True
    assert res_c['winner'] == 'P2'
    assert res_c['gang_scores'] == [6, -2, -2, -2]   # earlier ankan preserved, voided buhang = 0
    assert res_c['win_scores'] == [-3, 0, 3, 0]      # yibaosan
    assert res_c['scores'] == [3, -2, 1, -2]

    # Case D: Unlocked player CANNOT chankan under jinbei_v2, CAN chankan under jinbei_v2_riichi_lite (1x, no yibaosan).
    # Give P2 [4, 7, ...] initially so P2 doesn't ron P1's 5m before P0 pengs it; P2 draws 6 & discards 7 to wait on 5m!
    h2_d = [4, 7, 11, 12, 13, 21, 22, 23, 32, 32, 32, 35, 35]
    wall_d = build_valid_wall([h0, [], h2_d, []], head_draws=[9, 5, 19, 6, 18, 8], tail_draws=[37])
    agents_d1 = [
        ScriptedAgent('P0', discards=[9, 28], peng={5}, self_gang=('buhang', 5)),
        ScriptedAgent('P1', discards=[5]),
        ScriptedAgent('P2', discards=[7], tenpai=False),  # UNLOCKED!
        ScriptedAgent('P3'),
    ]
    res_d1 = engine.play_game(
        agents_d1, tile_pool_cls=make_fixed_pool_cls(wall_d), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents_d1, res_d1, initial_wall=wall_d)
    assert res_d1['win_type'] == 'draw'              # P2 unlocked -> buhang NOT chankan'd!
    assert agents_d1[0].melds == [('buhang', 5)]
    assert res_d1['gang_scores'] == [3, -1, -1, -1]

    agents_d2 = [
        ScriptedAgent('P0', discards=[9, 28], peng={5}, self_gang=('buhang', 5)),
        ScriptedAgent('P1', discards=[5]),
        ScriptedAgent('P2', discards=[7], tenpai=False),  # UNLOCKED!
        ScriptedAgent('P3'),
    ]
    res_d2 = engine.play_game(
        agents_d2,
        tile_pool_cls=make_fixed_pool_cls(wall_d),
        rules='jinbei_v2_riichi_lite',
        record_log=True,
    )
    verify_game_invariants(agents_d2, res_d2, initial_wall=wall_d)
    assert res_d2['win_type'] == 'ron' and res_d2['is_chankan'] is True
    assert res_d2['winner'] == 'P2' and res_d2['dealer'] == 'P0'
    assert res_d2['gang_scores'] == [0, 0, 0, 0]
    assert res_d2['scores'] == [-1, 0, 1, 0]  # unlocked winner -> 1x, NO yibaosan!
    print('  [PASS] test_v2_chankan_on_buhang_voids_gang_and_yibaosan_and_head_bump')


def test_v2_claim_priority_head_bump_and_auto_ron():
    # 1. Claim priority 胡 > 点杠 (offset 2 ron beats offset 1 daiminkan; respond_gang NOT called)
    #    AND auto_ron=True ignores respond_hu=False!
    h0 = [5]
    h1 = [5, 5, 5]                                              # offset 1 wants daiminkan(5)
    h2 = [4, 6, 11, 12, 13, 21, 22, 23, 32, 32, 32, 35, 35]     # offset 2 locked waiting on 5m
    # Round 1: P0 draws 9, discards 9; P1 draws 19, discards 19; P2 draws 29, discards 29 (locks!);
    #          P3 draws 18, discards 18
    # Round 2: P0 draws 8, discards 5 -> P2 auto-rons 5 even with hu=False; P1 daiminkan NEVER called!
    wall = build_valid_wall([h0, h1, h2, []], head_draws=[9, 19, 29, 18, 8])
    p0 = ScriptedAgent('P0', discards=[9, 5])
    p1 = ScriptedAgent('P1', discards=[19], gang={5})
    p2 = ScriptedAgent('P2', discards=[29], tenpai=True, hu=False)  # auto_ron overrides hu=False
    p3 = ScriptedAgent('P3')
    agents = [p0, p1, p2, p3]
    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)
    assert res['win_type'] == 'ron' and res['winner'] == 'P2' and res['dealer'] == 'P0'
    assert p1.gang_calls == []      # ron preempted daiminkan
    assert p2.hu_calls == []        # auto_ron=True never calls respond_hu
    assert res['scores'] == [-3, 0, 3, 0]

    # 2. Normal ron head bump (截胡): P2 discards 5m, BOTH P3 (offset 1) and P0 (offset 2) locked on 5m -> P3 wins!
    h0_hb = [4, 6, 11, 12, 13, 21, 22, 23, 32, 32, 32, 35, 35]
    h3_hb = [4, 6, 14, 15, 16, 24, 25, 26, 33, 33, 33, 36, 36]
    # Round 1: P0 draws 9, discards 9 (locks!); P1 draws 19, discards 19; P2 draws 29, discards 29;
    #          P3 draws 18, discards 18 (locks!)
    # Round 2: P0 draws 8 (tsumogiri); P1 draws 7, discards 7; P2 draws 5, discards 5 -> P3 beats P0!
    wall_hb = build_valid_wall([h0_hb, [], [], h3_hb], head_draws=[9, 19, 29, 18, 8, 7, 5])
    agents_hb = [
        ScriptedAgent('P0', discards=[9], tenpai=True),
        ScriptedAgent('P1'),
        ScriptedAgent('P2', discards=[29, 5]),
        ScriptedAgent('P3', discards=[18], tenpai=True),
    ]
    res_hb = engine.play_game(
        agents_hb, tile_pool_cls=make_fixed_pool_cls(wall_hb), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents_hb, res_hb, initial_wall=wall_hb)
    assert res_hb['win_type'] == 'ron'
    assert res_hb['winner'] == 'P3'  # offset 1 from P2 beats offset 2 (P0)
    assert res_hb['dealer'] == 'P2'
    assert res_hb['scores'] == [0, 0, -3, 3]
    print('  [PASS] test_v2_claim_priority_head_bump_and_auto_ron')


def test_v2_empty_wall_forbids_all_gangs():
    # Start from a 1-tile wall: after P0 draws that final tile, W == 0!
    # P0 holds four 1s (ankan candidate) AND peng(2) + 2 (buhang candidate) -> NEITHER offered!
    # Then P0 discards 31 while P1 holds three 31s (daiminkan candidate) -> NOT offered!
    p0 = ScriptedAgent('P0', discards=[31], self_gang=lambda cands, ctx: cands[0])
    p0.cur = [1, 1, 1, 1, 11, 12, 13, 21, 22, 31]  # 10 tiles + 1 peng = 13-equiv
    p0.melds = [('peng', 2)]

    p1 = ScriptedAgent('P1', gang=True, peng=False)
    p1.cur = [31, 31, 31, 4, 5, 7, 14, 15, 17, 24, 25, 27, 32]

    p2 = ScriptedAgent('P2')
    p2.cur = [3, 6, 9, 13, 16, 19, 23, 26, 29, 33, 34, 35, 36]

    p3 = ScriptedAgent('P3')
    p3.cur = [3, 6, 9, 13, 16, 19, 23, 26, 29, 33, 34, 35, 36]

    agents = [p0, p1, p2, p3]
    res = engine.play_game_from_state(
        agents, wall=[2], start_turn=0, rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res)

    assert res['win_type'] == 'draw'
    assert p0.self_gang_calls == [], f'ankan/buhang must not be offered when W==0: {p0.self_gang_calls}'
    assert p1.gang_calls == [], f'daiminkan must not be offered when W==0: {p1.gang_calls}'
    assert p0.melds == [('peng', 2)]
    assert p1.melds == []
    assert res['scores'] == [0, 0, 0, 0]
    print('  [PASS] test_v2_empty_wall_forbids_all_gangs')


def test_v2_no_self_gang_right_after_peng():
    # P0 already has peng(1) + 4th 1 (buhang ready) + four 2s (ankan ready) + two 11s.
    # P1 discards 11 -> P0 pengs 11 (just_penged=True, W > 0)!
    # Right after peng: choose_self_gang MUST NOT be called!
    # On P0's next normal draw turn (just_penged=False): choose_self_gang IS called with both ankan & buhang!
    h0 = [1, 1, 1, 2, 2, 2, 2, 11, 11, 21, 22, 23, 28]
    # Round 1:
    #   P0 draws 9, declines self_gang (ankan 2), discards 9
    #   P1 draws 1, discards 1 -> P0 pengs 1 (just_penged=True -> NO self_gang call!), discards 28
    #   P1 draws 11, discards 11 -> P0 pengs 11 (just_penged=True -> STILL NO self_gang call!), discards 23
    #   P1 draws 19, discards 19; P2 draws 29, discards 29; P3 draws 8, discards 8
    # Round 2:
    #   P0 draws 18 (normal draw, just_penged=False!) -> self_gang IS offered with BOTH ('ankan', 2) & ('buhang', 1)!
    wall = build_valid_wall(
        [h0, [], [], []], head_draws=[9, 1, 11, 19, 29, 8, 18], tail_draws=[37]
    )
    p0 = ScriptedAgent('P0', discards=[9, 28, 23], peng={1, 11}, self_gang=[None, ('buhang', 1)])
    p1 = ScriptedAgent('P1', discards=[1, 11])
    p2 = ScriptedAgent('P2')
    p3 = ScriptedAgent('P3')
    agents = [p0, p1, p2, p3]

    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)

    # First call was turn 0 (only ankan 2); NO calls right after peng(1) or peng(11);
    # Second call was on round 2 draw with BOTH ('ankan', 2) and ('buhang', 1)!
    assert len(p0.self_gang_calls) >= 2
    assert p0.self_gang_calls[0] == [('ankan', 2)]
    assert set(p0.self_gang_calls[1]) == {('ankan', 2), ('buhang', 1)}

    # Double-check via event_log: immediately after each peng, next event is P0's discard (never self-gang)
    log = res['event_log']
    for i, ev in enumerate(log):
        if ev['type'] == 'claim' and ev['claim_type'] == 'peng' and ev['player'] == 'P0':
            assert log[i + 1]['type'] == 'discard' and log[i + 1]['player'] == 'P0'
    print('  [PASS] test_v2_no_self_gang_right_after_peng')


# ---------------------------------------------------------------------------
# 5. Yaku, High-Point & Stacking
# ---------------------------------------------------------------------------

def test_v2_yaku_high_point_and_stacking():
    rs = resolve_ruleset('jinbei_v2')

    def _eval(closed, melds=(), win_type='self', is_rinshan=False, is_locked=True):
        assert rs.is_physical_win(closed, len(melds)), f'Not a physical win: {closed}, {melds}'
        ctx = HandContext(
            closed_tiles=tuple(closed),
            melds=tuple(melds),
            win_tile=closed[-1],
            win_type=win_type,
            is_locked=is_locked,
            is_rinshan=is_rinshan,
        )
        return rs.evaluate_yaku(ctx)

    # 1. 平胡 1x
    r = _eval([1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 31, 31, 35, 35])
    assert r.multiplier == 1 and r.yaku_names == ('平胡',)

    # 2. 七对子 2x (strict 7 distinct pairs; 4-of-a-kind rejected!)
    seven_p = [1, 1, 3, 3, 5, 5, 11, 11, 13, 13, 21, 21, 31, 31]
    r = _eval(seven_p)
    assert r.multiplier == 2 and r.yaku_names == ('七对子',)

    four_kind_7p = [1, 1, 1, 1, 5, 5, 11, 11, 13, 13, 21, 21, 31, 31]
    assert rs.is_physical_win(four_kind_7p, 0) is False, '4-of-a-kind must be rejected under strict 7p'

    # Engine check: 4-of-a-kind pseudo-7p CANNOT win even on Tenhou!
    wall_4k = build_valid_wall(
        [[1, 1, 1, 1, 5, 5, 11, 11, 13, 13, 21, 21, 31], [], [], []], head_draws=[31]
    )
    ag_4k = [ScriptedAgent(f'P{i}') for i in range(4)]
    res_4k = engine.play_game(
        ag_4k, tile_pool_cls=make_fixed_pool_cls(wall_4k), rules='jinbei_v2', record_log=True
    )
    assert res_4k['win_type'] == 'draw' and ag_4k[0].discard_calls >= 1

    # 3. 碰碰胡 2x (including ambiguous 三连刻 111222333m high-point!)
    r = _eval([21, 21, 21, 31, 31, 31, 35, 35], melds=[('peng', 1), ('daiminkan', 11)])
    assert r.multiplier == 2 and r.yaku_names == ('碰碰胡',)

    sanrenko = [1, 1, 1, 2, 2, 2, 3, 3, 3, 11, 11, 11, 35, 35]
    r = _eval(sanrenko)
    assert r.multiplier == 2 and r.yaku_names == ('碰碰胡',), f'High-point failed on 111222333m: {r}'

    # 4. 清一色 2x (and honors reject 清一色 in both closed hand and melds)
    r = _eval([1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 8, 8, 9, 9])
    assert r.multiplier == 2 and r.yaku_names == ('清一色',)

    r = _eval([2, 3, 4, 5, 6, 7, 8, 8], melds=[('peng', 1), ('ankan', 9)])
    assert r.multiplier == 2 and r.yaku_names == ('清一色',)

    # 混一色 (honor in closed hand) -> NOT 清一色 (1x 平胡)
    r = _eval([1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 31, 31, 9, 9])
    assert r.multiplier == 1 and r.yaku_names == ('平胡',)

    # 混一色 (honor in meld, closed hand all wan) -> NOT 清一色 (1x 平胡)
    r = _eval([1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9], melds=[('peng', 31)])
    assert r.multiplier == 1 and r.yaku_names == ('平胡',)

    # 5. 清七对 4x (including high-point 11223344556699m where 7p beats 2x sequence 清一色!)
    r = _eval([1, 1, 2, 2, 3, 3, 5, 5, 6, 6, 8, 8, 9, 9])
    assert r.multiplier == 4 and set(r.yaku_names) == {'七对子', '清一色'}

    r = _eval([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 9, 9])
    assert r.multiplier == 4 and set(r.yaku_names) == {'七对子', '清一色'}

    # 6. 清碰 4x
    r = _eval([1, 1, 1, 2, 2, 2, 3, 3, 3, 5, 5, 5, 9, 9])
    assert r.multiplier == 4 and set(r.yaku_names) == {'碰碰胡', '清一色'}

    # 7. 清碰杠开 8x — end-to-end engine test (both 1-meld ankan and 4-meld buhang!)
    # P0 starts [1,1,1,1, 3,3,3, 5,5,5, 7,7,7], head draw 9 -> ankan(1) -> tail draw 9 -> 清碰杠开 8x!
    h0_8x = [1, 1, 1, 1, 3, 3, 3, 5, 5, 5, 7, 7, 7]
    wall_8x = build_valid_wall([h0_8x, [], [], []], head_draws=[9], tail_draws=[9])
    agents_8x = [
        ScriptedAgent('P0', self_gang=('ankan', 1)),
        ScriptedAgent('P1'),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res_8x = engine.play_game(
        agents_8x, tile_pool_cls=make_fixed_pool_cls(wall_8x), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents_8x, res_8x, initial_wall=wall_8x)
    assert res_8x['win_type'] == 'self'
    assert res_8x['winner'] == 'P0'
    assert res_8x['is_rinshan'] is True
    assert res_8x['multiplier'] == 8
    assert set(res_8x['yaku']) == {'碰碰胡', '清一色', '杠上开花'}
    assert res_8x['win_scores'] == [24, -8, -8, -8]   # +3*8 / -8x3
    assert res_8x['gang_scores'] == [6, -2, -2, -2]   # ankan +6 / -2x3
    assert res_8x['scores'] == [30, -10, -10, -10]

    # 8. n_melds == 4 buhang -> tail draw completes single-tile pair -> 清碰杠开 8x!
    p0_m4 = ScriptedAgent('P0', self_gang=('buhang', 1))
    p0_m4.cur = [9]
    p0_m4.melds = [('peng', 1), ('daiminkan', 3), ('buhang', 5), ('ankan', 7)]
    others_m4 = []
    for i in range(1, 4):
        ag = ScriptedAgent(f'P{i}')
        ag.cur = [11, 14, 17, 21, 24, 27, 31, 32, 33, 34, 35, 36, 37]
        others_m4.append(ag)
    ags_m4 = [p0_m4] + others_m4
    res_m4 = engine.play_game_from_state(
        ags_m4, wall=[1, 9], start_turn=0, rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(ags_m4, res_m4)
    assert len(p0_m4.melds) == 4 and p0_m4.melds[0] == ('buhang', 1)
    assert res_m4['win_type'] == 'self' and res_m4['is_rinshan'] is True
    assert res_m4['multiplier'] == 8
    assert set(res_m4['yaku']) == {'碰碰胡', '清一色', '杠上开花'}
    assert res_m4['win_scores'] == [24, -8, -8, -8]
    assert res_m4['gang_scores'] == [3, -1, -1, -1]
    assert res_m4['scores'] == [27, -9, -9, -9]
    print('  [PASS] test_v2_yaku_high_point_and_stacking')


# ---------------------------------------------------------------------------
# 6. Draw Settlement (荒庄不荒杠 & draw_noten_penalty)
# ---------------------------------------------------------------------------

def test_v2_draw_settlement_gangs_survive_and_noten_penalty():
    # Part A: 荒庄不荒杠 — ankan (P0: +6/-2x3), daiminkan (P1 off P2: +3/-3), buhang (P3: +3/-1x3)
    # Combined gang_scores = [+6+0-1, -2+3-1, -2-3-1, -2+0+3] = [+5, 0, -6, +1] (zero-sum!)
    h0 = [1, 1, 1, 1]              # P0 ankans 1 on turn 0
    h1 = [11, 11, 11]              # P1 daiminkans 11 from P2
    h2 = [11, 21]                  # P2 discards 21 (P3 pengs 21), later discards 11 (P1 daiminkans 11)
    h3 = [21, 21, 21, 28]          # P3 pengs 21 from P2, next turn buhangs 21
    # Trace:
    #   T0 P0 draws 9 -> ankans 1 (tail draw 37) -> discards 9
    #   T1 P1 draws 19 -> discards 19
    #   T2 P2 draws 29 -> discards 21 -> P3 pengs 21, discards 28
    #   T3 P0 draws 8 -> discards 8
    #   T4 P1 draws 18 -> discards 18
    #   T5 P2 draws 27 -> discards 11 -> P1 daiminkans 11 (tail draw 36) -> discards 36
    #   T6 P2 draws 26 -> discards 26
    #   T7 P3 draws 7 -> buhangs 21 (tail draw 35) -> discards 35
    #   Rest of wall plays out to draw (no one declares tenpai).
    wall = build_valid_wall(
        [h0, h1, h2, h3],
        head_draws=[9, 19, 29, 8, 18, 27, 26, 7],
        tail_draws=[37, 36, 35],
    )
    p0 = ScriptedAgent('P0', discards=[9], self_gang=('ankan', 1))
    p1 = ScriptedAgent('P1', discards=[19, 18, 36], gang={11})
    p2 = ScriptedAgent('P2', discards=[21, 11])
    p3 = ScriptedAgent('P3', discards=[28, 35], peng={21}, self_gang=('buhang', 21))
    agents = [p0, p1, p2, p3]

    res = engine.play_game(
        agents, tile_pool_cls=make_fixed_pool_cls(wall), rules='jinbei_v2', record_log=True
    )
    verify_game_invariants(agents, res, initial_wall=wall)
    assert res['win_type'] == 'draw'
    assert res['winner'] is None
    assert res['win_scores'] == [0, 0, 0, 0]
    assert res['noten_scores'] == [0, 0, 0, 0]
    assert res['gang_scores'] == [5, 0, -6, 1]
    assert res['scores'] == [5, 0, -6, 1]

    # Part B: draw_noten_penalty=True with RuleConfig override for k = 0, 1, 2, 3, 4
    cfg_noten = dataclasses.replace(JINBEI_V2, draw_noten_penalty=True)
    expected_by_locked = [
        (set(),              [0, 0, 0, 0]),    # k = 0
        ({'P0'},             [6, -2, -2, -2]), # k = 1: +6 / -2x3
        ({'P0', 'P2'},       [3, -3, 3, -3]),  # k = 2: +3x2 / -3x2
        ({'P0', 'P1', 'P2'}, [2, 2, 2, -6]),   # k = 3: +2x3 / -6
        ({'P0', 'P1', 'P2', 'P3'}, [0, 0, 0, 0]),  # k = 4
    ]
    base_hand = [1, 4, 7, 11, 14, 17, 21, 24, 27, 31, 32, 33, 34]
    for locked_names, expected_noten in expected_by_locked:
        ags = []
        for i in range(4):
            ag = ScriptedAgent(f'P{i}')
            ag.cur = list(base_hand)
            ags.append(ag)
        res_n = engine.play_game_from_state(
            ags, wall=[], start_turn=0, locked_names=locked_names, rules=cfg_noten
        )
        verify_game_invariants(ags, res_n)
        assert res_n['win_type'] == 'draw'
        assert res_n['noten_scores'] == expected_noten, (
            f'locked={locked_names}: got {res_n["noten_scores"]} != {expected_noten}'
        )
        assert res_n['scores'] == expected_noten

    # Part C: draw_noten_penalty=True under jinbei_v2_riichi_lite (mandatory_tenpai=False):
    # unlocked damaten waiting hand counts as tenpai, while 虚听 (1111m) does NOT!
    cfg_noten_rl = dataclasses.replace(JINBEI_V2_RIICHI_LITE, draw_noten_penalty=True)
    ags_rl = [ScriptedAgent(f'P{i}') for i in range(4)]
    ags_rl[0].cur = [1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 31, 31, 35]  # unlocked valid wait (35) -> tenpai!
    ags_rl[1].cur = [1, 1, 1, 1, 11, 12, 13, 21, 22, 23, 35, 35, 35]   # 虚听 (only wait 1m, 4 in hand) -> NOT tenpai!
    ags_rl[2].cur = list(base_hand)
    ags_rl[3].cur = list(base_hand)
    res_rl = engine.play_game_from_state(ags_rl, wall=[], start_turn=0, rules=cfg_noten_rl)
    verify_game_invariants(ags_rl, res_rl)
    assert res_rl['noten_scores'] == [6, -2, -2, -2]
    assert res_rl['scores'] == [6, -2, -2, -2]
    print('  [PASS] test_v2_draw_settlement_gangs_survive_and_noten_penalty')


# ---------------------------------------------------------------------------
# 7. jinbei_v2_riichi_lite (Option B)
# ---------------------------------------------------------------------------

def test_v2_riichi_lite_option_b():
    # Case A: Damaten (unlocked) player CAN tsumo at 1x
    h0 = [1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 31, 31, 35]
    # Round 1: P0 draws 9, discards 9 (declines tenpai); P1/P2/P3 discard junk; Round 2: P0 draws 35 -> damaten tsumo!
    wall_a = build_valid_wall([h0, [], [], []], head_draws=[9, 19, 29, 8, 35])
    agents_a = [
        ScriptedAgent('P0', discards=[9], tenpai=False),
        ScriptedAgent('P1'),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res_a = engine.play_game(
        agents_a,
        tile_pool_cls=make_fixed_pool_cls(wall_a),
        rules='jinbei_v2_riichi_lite',
        record_log=True,
    )
    verify_game_invariants(agents_a, res_a, initial_wall=wall_a)
    assert res_a['win_type'] == 'self'
    assert res_a['winner'] == 'P0'
    assert res_a['multiplier'] == 1
    assert res_a['yaku'] == ['平胡']
    assert res_a['scores'] == [3, -1, -1, -1]

    # Case B: Damaten (unlocked) winner rons unlocked dealer -> 1x, -1F/+1F (NO yibaosan!)
    wall_b = build_valid_wall([h0, [], [], []], head_draws=[9, 35])
    agents_b = [
        ScriptedAgent('P0', discards=[9], tenpai=False),
        ScriptedAgent('P1', discards=[35], tenpai=False),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res_b = engine.play_game(
        agents_b,
        tile_pool_cls=make_fixed_pool_cls(wall_b),
        rules='jinbei_v2_riichi_lite',
        record_log=True,
    )
    verify_game_invariants(agents_b, res_b, initial_wall=wall_b)
    assert res_b['win_type'] == 'ron'
    assert res_b['winner'] == 'P0'
    assert res_b['dealer'] == 'P1'
    assert res_b['multiplier'] == 1
    assert res_b['yaku'] == ['平胡']
    assert res_b['scores'] == [1, -1, 0, 0]

    # Case C: Locked winner rons UNLOCKED dealer -> 2x AND yibaosan (-3 * 2 = -6 / +6)
    wall_c = build_valid_wall([h0, [], [], []], head_draws=[9, 35])
    agents_c = [
        ScriptedAgent('P0', discards=[9], tenpai=True),
        ScriptedAgent('P1', discards=[35], tenpai=False),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res_c = engine.play_game(
        agents_c,
        tile_pool_cls=make_fixed_pool_cls(wall_c),
        rules='jinbei_v2_riichi_lite',
        record_log=True,
    )
    verify_game_invariants(agents_c, res_c, initial_wall=wall_c)
    assert res_c['win_type'] == 'ron'
    assert res_c['winner'] == 'P0'
    assert res_c['dealer'] == 'P1'
    assert res_c['multiplier'] == 2
    assert res_c['yaku'] == ['报听胡']
    assert res_c['scores'] == [6, -6, 0, 0]

    # Case D: Locked winner rons LOCKED dealer -> 2x WITHOUT yibaosan (-1 * 2 = -2 / +2)
    h1_d = [4, 5, 6, 14, 15, 16, 24, 25, 26, 32, 32, 32, 36]  # waits on 36
    # Round 1: P0 draws 9, discards 9 (locks!); P1 draws 19, discards 19 (locks!);
    #          P2/P3 discard junk;
    # Round 2: P0 draws 8 (tsumogiri 8); P1 draws 35 (tsumogiri 35) -> P0 rons!
    wall_d = build_valid_wall([h0, h1_d, [], []], head_draws=[9, 19, 29, 28, 8, 35])
    agents_d = [
        ScriptedAgent('P0', discards=[9], tenpai=True),
        ScriptedAgent('P1', discards=[19], tenpai=True),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res_d = engine.play_game(
        agents_d,
        tile_pool_cls=make_fixed_pool_cls(wall_d),
        rules='jinbei_v2_riichi_lite',
        record_log=True,
    )
    verify_game_invariants(agents_d, res_d, initial_wall=wall_d)
    assert res_d['win_type'] == 'ron'
    assert res_d['winner'] == 'P0'
    assert res_d['dealer'] == 'P1'
    assert res_d['multiplier'] == 2
    assert res_d['yaku'] == ['报听胡']
    assert res_d['scores'] == [2, -2, 0, 0]

    # Case E: Locked winner tsumo -> 2x (+6 / -2x3)
    wall_e = build_valid_wall([h0, [], [], []], head_draws=[9, 19, 29, 8, 35])
    agents_e = [
        ScriptedAgent('P0', discards=[9], tenpai=True),
        ScriptedAgent('P1'),
        ScriptedAgent('P2'),
        ScriptedAgent('P3'),
    ]
    res_e = engine.play_game(
        agents_e,
        tile_pool_cls=make_fixed_pool_cls(wall_e),
        rules='jinbei_v2_riichi_lite',
        record_log=True,
    )
    verify_game_invariants(agents_e, res_e, initial_wall=wall_e)
    assert res_e['win_type'] == 'self'
    assert res_e['multiplier'] == 2
    assert res_e['yaku'] == ['报听胡']
    assert res_e['scores'] == [6, -2, -2, -2]
    print('  [PASS] test_v2_riichi_lite_option_b')


# ---------------------------------------------------------------------------
# 8. datong_108 Preset (108-tile wall, zero honors, 50 randomized games)
# ---------------------------------------------------------------------------

def test_datong_108_preset_and_50_games():
    rs = resolve_ruleset('datong_108')
    assert rs.config == DATONG_108
    sample_wall = rs.build_wall(seed=123)
    assert len(sample_wall) == 108
    assert all(t < 30 for t in sample_wall), 'datong_108 wall must contain zero honors'
    assert Counter(sample_wall) == Counter({t: 4 for t in NO_HONORS_PYIDS})
    # Honors must be rejected by tileset & physical win check
    assert not rs.tileset.contains(31)
    assert not rs.is_physical_win([1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 31, 31, 35, 35], 0)

    outcomes = Counter()
    for seed in range(1000, 1050):
        expected_wall = rs.build_wall(seed=seed)
        agents = [V2StressAgent(f'D{i}', seed=seed * 10 + i) for i in range(4)]
        res = engine.play_game(agents, seed=seed, rules='datong_108', record_log=True)
        assert res['rules'] == 'datong_108'
        verify_game_invariants(agents, res, initial_wall=expected_wall)

        # Assert zero honors anywhere in final hands, melds, or event log
        for ag in agents:
            assert all(t < 30 for t in ag.cur), f'Honor tile in {ag.name}.cur: {ag.cur}'
            assert all(mt < 30 for _, mt in ag.melds), f'Honor tile in {ag.name}.melds: {ag.melds}'
        for ev in res['event_log']:
            if 'tile' in ev and ev['tile'] is not None:
                assert ev['tile'] < 30, f'Honor tile in event_log: {ev}'

        outcomes[res['win_type']] += 1

    assert sum(outcomes.values()) == 50
    print(f'  [PASS] test_datong_108_preset_and_50_games (outcomes={dict(outcomes)})')


# ---------------------------------------------------------------------------
# 9. Extensible Hook Smoke Test (can_win_extra blocking honor tiles)
# ---------------------------------------------------------------------------

def test_extensible_can_win_extra_hook():
    hook_name = '_test_tmp_no_honors_win'
    hook_calls = []

    def _no_honors_can_win(state, player_idx, hand_ctx, cfg):
        has_honor = (
            any(t >= 31 for t in hand_ctx.closed_tiles)
            or any(mt >= 31 for _, mt in hand_ctx.melds)
        )
        hook_calls.append((player_idx, hand_ctx.win_type, not has_honor))
        return not has_honor

    assert hook_name not in HOOKS
    register_hook(hook_name, can_win_extra=_no_honors_can_win)
    try:
        cfg_hook = dataclasses.replace(JINBEI_V2, extra_hooks=(hook_name,))
        rs_hook = resolve_ruleset(cfg_hook)

        # Direct unit check: honor in meld also blocked
        assert rs_hook.can_win(
            [1, 2, 3, 11, 12, 13, 21, 22, 23, 28, 28], [('peng', 31)], True, 'self'
        ) is False
        assert rs_hook.can_win(
            [1, 2, 3, 11, 12, 13, 21, 22, 23, 28, 28], [('peng', 9)], True, 'self'
        ) is True

        # Scripted game:
        #   P0 has locked hand WITH honor 31 waiting on 29 -> BOTH ron (P1 discards 29)
        #      AND tsumo (P0 draws 29) MUST be blocked by the hook!
        #   P2 has locked hand with ZERO honors waiting on 28 -> P2 draws 28 -> hook ALLOWS win!
        h0 = [1, 2, 3, 11, 12, 13, 21, 22, 23, 31, 31, 31, 29]  # contains honor 31, wait 29
        h2 = [1, 2, 3, 4, 5, 6, 11, 12, 13, 21, 22, 23, 28]     # zero honors, wait 28
        # Round 1:
        #   P0 draws 9, discards 9 (locks!)
        #   P1 draws 29, discards 29 -> P0's ron BLOCKED by hook!
        #   P2 draws 19, discards 19 (locks!)
        #   P3 draws 8, discards 8
        # Round 2:
        #   P0 draws 29 -> P0's tsumo BLOCKED by hook -> forced tsumogiri 29!
        #   P1 draws 18, discards 18
        #   P2 draws 28 -> P2 has zero honors -> hook ALLOWS tsumo!
        wall = build_valid_wall([h0, [], h2, []], head_draws=[9, 29, 19, 8, 29, 18, 28])
        agents = [
            ScriptedAgent('P0', discards=[9], tenpai=True),
            ScriptedAgent('P1', discards=[29, 18]),
            ScriptedAgent('P2', discards=[19], tenpai=True),
            ScriptedAgent('P3'),
        ]
        res = engine.play_game(
            agents, tile_pool_cls=make_fixed_pool_cls(wall), rules=cfg_hook, record_log=True
        )
        verify_game_invariants(agents, res, initial_wall=wall)

        assert res['win_type'] == 'self'
        assert res['winner'] == 'P2'
        assert res['scores'] == [-1, -1, 3, -1]
        # Verify hook actively blocked P0's ron and P0's tsumo, and allowed P2's tsumo
        assert (0, 'ron', False) in hook_calls
        assert (0, 'self', False) in hook_calls
        assert (2, 'self', True) in hook_calls
    finally:
        HOOKS.pop(hook_name, None)

    assert hook_name not in HOOKS, 'Global HOOKS registry must remain clean after test'
    print('  [PASS] test_extensible_can_win_extra_hook')


# ---------------------------------------------------------------------------
# 10. Randomized 100-Game Stress Test (jinbei_v2 + jinbei_v2_riichi_lite)
# ---------------------------------------------------------------------------

def test_stress_100_games_v2_and_riichi_lite():
    total_games = 0
    outcomes = Counter()
    gang_counts = Counter()

    for preset_name, seed_base, n_games, tenpai_prob in (
        ('jinbei_v2', 2000, 50, 1.0),
        ('jinbei_v2_riichi_lite', 3000, 50, 0.55),
    ):
        rs = resolve_ruleset(preset_name)
        for offset in range(n_games):
            seed = seed_base + offset
            expected_wall = rs.build_wall(seed=seed)
            agents = [
                V2StressAgent(
                    f'S{i}',
                    seed=seed * 100 + i,
                    tenpai_prob=tenpai_prob,
                    peng_prob=0.45,
                    gang_prob=0.80,
                    self_gang_prob=0.85,
                    noise_prob=0.12,
                )
                for i in range(4)
            ]
            res = engine.play_game(agents, seed=seed, rules=preset_name, record_log=True)
            assert res['rules'] == preset_name
            verify_game_invariants(agents, res, initial_wall=expected_wall)

            # Verify ankan hidden-visibility invariant on every single game
            for ag in agents:
                assert all(t is None for t in ag.ankan_msgs_other), (
                    f'seed={seed}: opponent saw non-None ankan tile: {ag.ankan_msgs_other}'
                )
                assert all(t is not None for t in ag.ankan_msgs_self), (
                    f'seed={seed}: self saw None ankan tile: {ag.ankan_msgs_self}'
                )

            outcomes[(preset_name, res['win_type'])] += 1
            for ev in res['event_log']:
                if ev['type'] == 'claim' and ev['claim_type'] in (
                    'daiminkan', 'buhang', 'ankan', 'chankan'
                ):
                    gang_counts[ev['claim_type']] += 1
            total_games += 1

    assert total_games == 100
    # Ensure stress test actually exercised real wins (both self and ron) across both presets
    for preset_name in ('jinbei_v2', 'jinbei_v2_riichi_lite'):
        assert outcomes[(preset_name, 'self')] + outcomes[(preset_name, 'ron')] > 0, (
            f'No wins occurred under {preset_name}: {outcomes}'
        )
    print(
        f'  [PASS] test_stress_100_games_v2_and_riichi_lite '
        f'(100 games, outcomes={dict(outcomes)}, gangs={dict(gang_counts)})'
    )


def main():
    fast_core.init()
    print('Running comprehensive v2 rules & engine edge-case test suite...')
    tests = [
        test_rule_config_and_python_parity,
        test_v1_backward_compatibility,
        test_v2_mandatory_tenpai_unlocked_vs_locked,
        test_v2_tenhou_bypasses_mandatory_tenpai,
        test_v2_rinshan_bypasses_mandatory_tenpai_and_mult_2x,
        test_v2_tenpai_after_melds_1_2_3_and_4,
        test_v2_false_tenpai_banned_and_empty_wait_allowed,
        test_v2_declaration_discard_ronned_fails_tenpai_yibaosan,
        test_v2_declaration_discard_pass_peng_daiminkan_commits_tenpai,
        test_v2_locked_player_restrictions_and_forced_tsumogiri,
        test_v2_daiminkan_scoring_and_tail_draw,
        test_v2_ankan_scoring_hidden_visibility_and_no_chankan,
        test_v2_buhang_in_place_upgrade_and_scoring,
        test_v2_chankan_on_buhang_voids_gang_and_yibaosan_and_head_bump,
        test_v2_claim_priority_head_bump_and_auto_ron,
        test_v2_empty_wall_forbids_all_gangs,
        test_v2_no_self_gang_right_after_peng,
        test_v2_yaku_high_point_and_stacking,
        test_v2_draw_settlement_gangs_survive_and_noten_penalty,
        test_v2_riichi_lite_option_b,
        test_datong_108_preset_and_50_games,
        test_extensible_can_win_extra_hook,
        test_stress_100_games_v2_and_riichi_lite,
    ]
    for fn in tests:
        fn()
    print(f'All {len(tests)} v2 rule & engine test suites passed!')


if __name__ == '__main__':
    main()
