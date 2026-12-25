# -*- coding: utf-8 -*-
"""Comprehensive tests for V2ScoreDPAgent debug introspection, GameSession, and Web server."""

from __future__ import annotations

import copy
import io
import json
import os
import sys
import tempfile
import unittest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from agent import Message
from algo.agents.v2_rule_agent import V2FastGreedyAgent, V2ScoreDPAgent
from driver.engine import play_game
from rules.ruleset import resolve_ruleset
from ui.game_session import GameSession, SUPPORTED_RULES
from ui.server import MahjongRequestHandler, SessionManager


def _check_tile_conservation(sess: GameSession) -> None:
    """Assert exact conservation of all tiles across wall, hands, melds, discards, and in-flight tile."""
    wall_size = sess.ruleset.tileset.wall_size
    in_wall = sess.wall.remaining() + sess.cfg.dead_wall_size
    in_hands = sum(len(ag.cur) for ag in sess.agents)
    in_melds = sum(
        (3 if mt == 'peng' else 4)
        for ag in sess.agents
        for mt, _ in ag.melds
    )
    in_discards = sum(1 for dlist in sess.discards for d in dlist if not d['claimed'])

    total = in_wall + in_hands + in_melds + in_discards
    assert total == wall_size, (
        f'Tile conservation violated: {total} != {wall_size} '
        f'(wall={in_wall}, hands={in_hands}, melds={in_melds}, '
        f'discards={in_discards}, pending={sess.pending})'
    )


def _check_coach_sync(sess: GameSession) -> None:
    """Assert shadow coach hand, melds, and lock flag match human seat exactly."""
    human = sess.agents[sess.human_seat]
    assert sorted(sess.coach.cur) == sorted(human.cur), (
        f'Coach cur mismatch: {sorted(sess.coach.cur)} vs {sorted(human.cur)}'
    )
    assert sess.coach.melds == human.melds, (
        f'Coach melds mismatch: {sess.coach.melds} vs {human.melds}'
    )
    assert sess.coach._is_locked_self == sess.locked[sess.human_seat], (
        f'Coach lock mismatch: {sess.coach._is_locked_self} vs {sess.locked[sess.human_seat]}'
    )


class _FakeServer:
    def __init__(self, manager: SessionManager) -> None:
        self.manager = manager
        self.quiet = True


class _FakeRequest:
    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        if 'r' in mode:
            return self._rfile
        return self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        pass


def _dispatch_http(manager: SessionManager, method: str, target: str, body: bytes = b''):
    """Exercise `MahjongRequestHandler` end-to-end in memory with zero socket binding."""
    headers = [f'{method} {target} HTTP/1.1', 'Host: localhost']
    if body:
        headers.append('Content-Type: application/json')
        headers.append(f'Content-Length: {len(body)}')
    raw = ('\r\n'.join(headers) + '\r\n\r\n').encode('utf-8') + body
    req = _FakeRequest(raw)
    srv = _FakeServer(manager)
    MahjongRequestHandler(req, ('127.0.0.1', 0), srv)  # type: ignore[arg-type]
    resp_bytes = req._wfile.getvalue()
    head_bytes, _, body_bytes = resp_bytes.partition(b'\r\n\r\n')
    head_lines = head_bytes.decode('utf-8').split('\r\n')
    status_code = int(head_lines[0].split(' ', 2)[1])
    resp_headers = {}
    for line in head_lines[1:]:
        if ':' in line:
            k, v = line.split(':', 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status_code, resp_headers, body_bytes


class TestV2DebugIntrospection(unittest.TestCase):
    """Verify V2ScoreDPAgent read-only debug methods match real decisions & never mutate state."""

    def test_discard_analysis_push_and_betaori_and_immutability(self):
        # 1. Normal PUSH mode (no locked opponents)
        ag = V2ScoreDPAgent('Me', verbose=False)
        ag.on_rules(resolve_ruleset('jinbei_v2'))
        hand14 = [1, 2, 3, 4, 5, 6, 11, 12, 13, 25, 25, 31, 35, 37]
        ag.init_tiles(hand14[:-1])
        ag.add(hand14[-1])

        snap_cur = list(ag.cur)
        snap_used = list(ag.used)
        snap_melds = list(ag.melds)

        da = ag.debug_discard_analysis()
        self.assertEqual(ag.cur, snap_cur)
        self.assertEqual(ag.used, snap_used)
        self.assertEqual(ag.melds, snap_melds)
        self.assertEqual(da['mode'], 'PUSH')
        self.assertIn('hand_shanten', da)
        self.assertIn('threat', da)
        self.assertEqual(da['discard_candidates'][0]['tile'], da['recommended_tile'])
        self.assertTrue(da['discard_candidates'][0]['is_recommended'])
        self.assertIn('推荐', da['discard_candidates'][0]['tags'])

        # Must agree with actual next() decision
        actual = ag.next()
        self.assertEqual(da['recommended_tile'], actual)

        # 2. BETAORI mode with locked opponent and absolute safe tile
        ag2 = V2ScoreDPAgent('Me', verbose=False)
        ag2.on_rules(resolve_ruleset('jinbei_v2'))
        # Bad 3-shanten hand late in game facing locked opponent who passed 31 (east)
        bad_hand13 = [1, 4, 8, 12, 15, 19, 21, 24, 28, 31, 32, 33, 35]
        ag2.init_tiles(bad_hand13)
        ag2.wall_rem = 12
        # Opponent declares tenpai and discards 31 after locking -> 31 is post-lock absolute safe!
        ag2.handle_msg(Message('Opp1', 'tenpai', None))
        ag2.handle_msg(Message('Opp1', 'put', 36))  # decl tile
        ag2.handle_msg(Message('Opp2', 'put', 31))  # passed Opp1 auto_ron -> absolute safe!
        ag2.add(37)  # now 14 tiles

        snap_cur2 = list(ag2.cur)
        snap_used2 = list(ag2.used)
        da2 = ag2.debug_discard_analysis()
        self.assertEqual(ag2.cur, snap_cur2)
        self.assertEqual(ag2.used, snap_used2)
        self.assertEqual(da2['mode'], 'BETAORI')
        self.assertEqual(da2['recommended_tile'], 31)
        self.assertEqual(da2['discard_candidates'][0]['tile'], 31)
        self.assertIn('绝对安牌', da2['discard_candidates'][0]['tags'])
        self.assertIn('安全', da2['discard_candidates'][0]['tags'])
        self.assertIn('推荐', da2['discard_candidates'][0]['tags'])

        actual2 = ag2.next()
        self.assertEqual(da2['recommended_tile'], actual2)

        # Opponents summary check
        opps = ag2.debug_opponents_summary(seat_map={'Opp1': 1, 'Opp2': 2, 'Opp3': 3})
        self.assertEqual(len(opps), 3)
        opp1 = next(o for o in opps if o['name'] == 'Opp1')
        self.assertTrue(opp1['locked'])
        self.assertEqual(opp1['p_tp'], 1.0)
        self.assertEqual(opp1['seat'], 1)
        self.assertIn(31, opp1['post_lock_safe_tiles'])

    def test_self_gang_analysis_matches_choose_self_gang(self):
        # Ankan case
        ag = V2ScoreDPAgent('Me', verbose=False)
        ag.on_rules(resolve_ruleset('jinbei_v2'))
        ag.init_tiles([1, 2, 3, 4, 5, 6, 11, 12, 13, 35, 35, 35, 22])
        ag.add(35)
        cands = [('ankan', 35)]
        snap_cur = list(ag.cur)
        snap_used = list(ag.used)

        sg = ag.debug_self_gang_analysis(cands)
        self.assertEqual(ag.cur, snap_cur)
        self.assertEqual(ag.used, snap_used)
        self.assertEqual(len(sg), 1)
        self.assertEqual(sg[0]['type'], 'ankan')
        self.assertEqual(sg[0]['tile'], 35)
        self.assertEqual(sg[0]['gang_pts'], 6.0)
        self.assertEqual(sg[0]['p_chankan'], 0.0)
        self.assertEqual(sg[0]['e_chankan_loss'], 0.0)

        actual = ag.choose_self_gang(cands)
        self.assertEqual(sg[0]['recommended'], actual == ('ankan', 35))

        # Buhang case (with locked opponent -> suited buhang has chankan risk check)
        ag2 = V2ScoreDPAgent('Me', verbose=False)
        ag2.on_rules(resolve_ruleset('jinbei_v2'))
        ag2.init_tiles([1, 2, 3, 11, 12, 13, 21, 22, 23, 29])
        ag2.add_meld('peng', 5)
        ag2._sync_own_melds()
        ag2.used[4] = 3  # 5m peng visible
        ag2.handle_msg(Message('Opp1', 'tenpai', None))
        ag2.handle_msg(Message('Opp1', 'put', 37))
        ag2.add(5)
        cands2 = [('buhang', 5)]
        sg2 = ag2.debug_self_gang_analysis(cands2)
        self.assertEqual(len(sg2), 1)
        self.assertEqual(sg2[0]['gang_pts'], 3.0)
        self.assertGreaterEqual(sg2[0]['p_chankan'], 0.0)
        actual2 = ag2.choose_self_gang(cands2)
        self.assertEqual(sg2[0]['recommended'], actual2 == ('buhang', 5))

    def test_tenpai_analysis_mandatory_and_riichi_lite(self):
        # Mandatory tenpai (jinbei_v2): healthy ryanmen wait
        ag = V2ScoreDPAgent('Me', verbose=False)
        ag.on_rules(resolve_ruleset('jinbei_v2'))
        hand13 = [1, 2, 3, 4, 5, 6, 11, 12, 13, 22, 23, 35, 35]
        ag.init_tiles(hand13)
        ta = ag.debug_tenpai_analysis(hand13)
        self.assertEqual(ta['ev_alt_label'], '继续改听(EV_upgrade)')
        self.assertEqual(sorted(w['tile'] for w in ta['waits']), [21, 24])
        self.assertEqual(ta['live_copies'], 8)
        self.assertEqual(ta['recommended_declare'], ag.declare_tenpai(hand13))
        self.assertTrue(ta['recommended_declare'])

        # Dead wait (空听: 0 live copies)
        ag_dead = V2ScoreDPAgent('Me', verbose=False)
        ag_dead.on_rules(resolve_ruleset('jinbei_v2'))
        hand_tanki = [1, 2, 3, 4, 5, 6, 11, 12, 13, 21, 22, 23, 35]
        ag_dead.init_tiles(hand_tanki)
        # 3 copies of red dragon (idx 31) already discarded on table -> 0 live!
        ag_dead.used[31] = 3
        ta_dead = ag_dead.debug_tenpai_analysis(hand_tanki)
        self.assertEqual(ta_dead['live_copies'], 0)
        self.assertFalse(ta_dead['recommended_declare'])
        self.assertEqual(ta_dead['recommended_declare'], ag_dead.declare_tenpai(hand_tanki))

        # Optional tenpai (jinbei_v2_riichi_lite) with locked opponent
        ag_rl = V2ScoreDPAgent('Me', verbose=False)
        ag_rl.on_rules(resolve_ruleset('jinbei_v2_riichi_lite'))
        ag_rl.init_tiles(hand13)
        ag_rl.handle_msg(Message('Opp1', 'tenpai', None))
        ag_rl.handle_msg(Message('Opp1', 'put', 37))
        ta_rl = ag_rl.debug_tenpai_analysis(hand13)
        self.assertEqual(ta_rl['ev_alt_label'], '默听(EV_damaten)')
        self.assertIsNotNone(ta_rl['ev_fold'])
        self.assertEqual(ta_rl['recommended_declare'], ag_rl.declare_tenpai(hand13))

    def test_peng_and_gang_analysis_matches_respond_and_preserves_pending_safe(self):
        ag = V2ScoreDPAgent('Me', verbose=False)
        ag.on_rules(resolve_ruleset('jinbei_v2'))
        # Hand that enters tenpai on peng of 35
        ag.init_tiles([1, 2, 3, 4, 5, 6, 11, 12, 13, 25, 35, 35, 37])
        ag.handle_msg(Message('Opp1', 'tenpai', None))
        ag.handle_msg(Message('Opp1', 'put', 36))
        # Simulate pending self discard safe state (must NOT be mutated by debug call!)
        ag._pending_self_discard_safe = (0, frozenset({'Opp1'}))
        saved_mask = dict(ag.post_lock_safe_mask)

        pa = ag.debug_peng_analysis(35)
        self.assertEqual(ag._pending_self_discard_safe, (0, frozenset({'Opp1'})))
        self.assertEqual(ag.post_lock_safe_mask, saved_mask)
        self.assertEqual(pa['kind'], 'peng')
        self.assertEqual(pa['tile'], 35)
        self.assertTrue(pa['enters_tenpai'])
        actual_peng = ag.respond_peng(35)
        self.assertEqual(pa['recommended'], actual_peng)

        # Daiminkan analysis
        ag2 = V2ScoreDPAgent('Me', verbose=False)
        ag2.on_rules(resolve_ruleset('jinbei_v2'))
        ag2.init_tiles([1, 2, 3, 4, 5, 6, 11, 12, 13, 25, 35, 35, 35])
        ga = ag2.debug_gang_analysis(35)
        self.assertEqual(ga['kind'], 'gang')
        self.assertEqual(ga['tile'], 35)
        actual_gang = ag2.respond_gang(35)
        self.assertEqual(ga['recommended'], actual_gang)


class TestGameSession(unittest.TestCase):
    """Verify GameSession across all 4 rulesets, debug/god security, and parity with engine."""

    def test_full_auto_step_all_4_presets_and_invariants(self):
        for preset in SUPPORTED_RULES:
            for seed in (101, 202, 303):
                sess = GameSession(
                    rules=preset,
                    opponents=['v2dp', 'v2greedy', 'eval2plusv2'],
                    seed=seed,
                    human_seat=seed % 4,
                )
                steps = 0
                while not sess.done:
                    steps += 1
                    self.assertLess(steps, 400, f'Game did not terminate ({preset}, seed={seed})')
                    _check_tile_conservation(sess)
                    _check_coach_sync(sess)

                    state = sess.to_dict(debug=True, god=False)
                    # Valid JSON serializable at every step
                    raw = json.dumps(state, ensure_ascii=False)
                    self.assertIsInstance(raw, str)

                    # Top-level schema keys
                    for k in (
                        'game_id', 'rules', 'rules_meta', 'seed', 'human_seat',
                        'turn', 'wall_remaining', 'done', 'pending', 'players',
                        'last_action', 'events', 'result', 'debug',
                    ):
                        self.assertIn(k, state)

                    # Coach debug schema
                    coach = state['debug']['coach']
                    for k in (
                        'decision_kind', 'recommended_action', 'mode',
                        'best_push_ev', 'betaori_threshold', 'threat',
                        'hand_shanten', 'discard_candidates', 'self_gang_analysis',
                        'tenpai_analysis', 'claim_analysis', 'opponents',
                        'wall_rem_tracked', 'opp_hidden_ankans',
                    ):
                        self.assertIn(k, coach)
                    self.assertIsNotNone(coach['recommended_action'])
                    self.assertIn('label', coach['recommended_action'])
                    self.assertEqual(len(coach['opponents']), 3)
                    for o in coach['opponents']:
                        self.assertIn(o['rel'], ('right', 'across', 'left'))
                    for p in state['players']:
                        for d in p['discards']:
                            self.assertIsInstance(d, dict)
                            self.assertIn('tile', d)
                            self.assertIn('is_decl', d)
                            self.assertIn('claimed', d)
                            self.assertIn('locked', d)

                    sess.step_action({'type': 'auto_step'})

                # Game finished invariants
                _check_tile_conservation(sess)
                final_state = sess.to_dict(debug=True, god=False)
                json.dumps(final_state, ensure_ascii=False)
                self.assertTrue(final_state['done'])
                self.assertIsNone(final_state['pending'])
                res = final_state['result']
                self.assertIsNotNone(res)
                self.assertIn(res['win_type'], ('self', 'ron', 'draw'))
                self.assertEqual(len(res['scores']), 4)

                # Strict zero-sum on all v2 presets!
                if preset != 'jinbei_v1':
                    self.assertEqual(
                        sum(res['scores']), 0,
                        f'Non-zero-sum scores on {preset} seed={seed}: {res}',
                    )

                # All hands revealed when done == True
                for p in final_state['players']:
                    self.assertEqual(len(p['hand']), p['hand_count'])
                    for m in p['melds']:
                        self.assertFalse(m['hidden'])
                        self.assertIsNotNone(m['tile'])

    def test_visibility_security_debug_and_god_modes(self):
        # Find a seed that isn't an instant tenhou so we have an active mid-game state
        sess = GameSession(
            rules='jinbei_v2',
            opponents=['v2dp', 'v2dp', 'v2dp'],
            seed=42,
            human_seat=1,
        )
        # Advance 1 step so AI opponents have acted and populated ai_trace
        if not sess.done:
            sess.step_action({'type': 'auto_step'})
        self.assertFalse(sess.done)

        # Inject a fake ankan on a non-human player to verify hidden ankan masking
        opp_seat = (sess.human_seat + 1) % 4
        opp_ag = sess.agents[opp_seat]
        orig_melds = list(opp_ag.melds)
        opp_ag.melds.append(('ankan', 35))
        try:
            # 1. debug=False, god=False -> debug is None, opponents hidden
            s0 = sess.to_dict(debug=False, god=False)
            self.assertIsNone(s0['debug'])
            for p in s0['players']:
                if p['is_human']:
                    self.assertEqual(p['rel'], 'self')
                    self.assertEqual(len(p['hand']), p['hand_count'])
                else:
                    self.assertEqual(p['hand'], [])
                    self.assertIsNone(p['drawn'])
                    self.assertEqual(p['real_waits'], [])
            opp_p0 = s0['players'][opp_seat]
            self.assertTrue(any(m['type'] == 'ankan' and m['hidden'] and m['tile'] is None for m in opp_p0['melds']))

            # Also verify debug=False, god=True still does NOT leak god view!
            s0_god = sess.to_dict(debug=False, god=True)
            self.assertIsNone(s0_god['debug'])
            for p in s0_god['players']:
                if not p['is_human']:
                    self.assertEqual(p['hand'], [])

            # 2. debug=True, god=False -> coach & ai_trace present, opponents STILL hidden
            s1 = sess.to_dict(debug=True, god=False)
            self.assertIsNotNone(s1['debug'])
            self.assertFalse(s1['debug']['god_view'])
            self.assertGreater(len(s1['debug']['ai_trace']), 0)
            for p in s1['players']:
                if not p['is_human']:
                    self.assertEqual(p['hand'], [])
                    self.assertIsNone(p['drawn'])
                    self.assertEqual(p['real_waits'], [])
            opp_p1 = s1['players'][opp_seat]
            self.assertTrue(any(m['type'] == 'ankan' and m['hidden'] and m['tile'] is None for m in opp_p1['melds']))

            # 3. debug=True, god=True -> reveals opponents' real hands & ankan tile
            s2 = sess.to_dict(debug=True, god=True)
            self.assertIsNotNone(s2['debug'])
            self.assertTrue(s2['debug']['god_view'])
            for p in s2['players']:
                self.assertEqual(len(p['hand']), p['hand_count'])
            opp_p2 = s2['players'][opp_seat]
            self.assertTrue(any(m['type'] == 'ankan' and (not m['hidden']) and m['tile'] == 35 for m in opp_p2['melds']))
        finally:
            opp_ag.melds = orig_melds

    def test_exact_parity_with_driver_engine_play_game(self):
        """Auto-stepping GameSession with shadow coach must match `driver/engine.py::play_game` exactly!"""
        for preset in ('jinbei_v2', 'jinbei_v2_riichi_lite', 'datong_108'):
            for seed in (7, 19, 88):
                # Run engine with 4 V2ScoreDPAgents
                eng_agents = [
                    V2ScoreDPAgent('你', verbose=False),
                    V2ScoreDPAgent('V2ScoreDP@1', verbose=False),
                    V2ScoreDPAgent('V2ScoreDP@2', verbose=False),
                    V2ScoreDPAgent('V2ScoreDP@3', verbose=False),
                ]
                eng_res = play_game(eng_agents, seed=seed, rules=preset)

                # Run GameSession with human_seat=0 driven by auto_step (shadow V2ScoreDPAgent)
                sess = GameSession(
                    rules=preset,
                    opponents=['v2dp', 'v2dp', 'v2dp'],
                    seed=seed,
                    human_seat=0,
                )
                while not sess.done:
                    sess.step_action({'type': 'auto_step'})

                self.assertEqual(sess.result['win_type'], eng_res['win_type'])
                self.assertEqual(sess.result['winner'], eng_res['winner'])
                self.assertEqual(sess.result['scores'], eng_res['scores'])
                self.assertEqual(sess.result['yaku'], eng_res['yaku'])
                self.assertEqual(sess.result['multiplier'], eng_res['multiplier'])

    def test_relative_seat_labels_for_all_human_seats(self):
        for hs in range(4):
            sess = GameSession(rules='jinbei_v2', seed=1234, human_seat=hs)
            st = sess.to_dict(debug=False, god=False)
            self.assertEqual(st['players'][hs]['rel'], 'self')
            self.assertEqual(st['players'][(hs + 1) % 4]['rel'], 'right')
            self.assertEqual(st['players'][(hs + 2) % 4]['rel'], 'across')
            self.assertEqual(st['players'][(hs + 3) % 4]['rel'], 'left')

    def test_invalid_actions_raise_value_error(self):
        sess = GameSession(rules='jinbei_v2', seed=55, human_seat=0)
        self.assertFalse(sess.done)
        self.assertEqual(sess.pending['kind'], 'discard')
        with self.assertRaises(ValueError):
            sess.step_action({'type': 'discard', 'tile': 999})
        with self.assertRaises(ValueError):
            sess.step_action({'type': 'tenpai', 'declare': True})
        with self.assertRaises(ValueError):
            sess.step_action({'type': 'claim', 'decision': 'peng'})


class TestWebServer(unittest.TestCase):
    """Verify HTTP routing, API endpoints, error handling, and static path security."""

    def test_http_endpoints_and_static_security(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, 'index.html'), 'w', encoding='utf-8') as f:
                f.write('<!doctype html><title>Mahjong</title>')
            with open(os.path.join(tmpdir, 'app.js'), 'w', encoding='utf-8') as f:
                f.write('console.log("ok");')

            mgr = SessionManager(static_dir=tmpdir)

            # 1. GET / -> index.html
            code, hdrs, body = _dispatch_http(mgr, 'GET', '/')
            self.assertEqual(code, 200)
            self.assertIn('text/html', hdrs['content-type'])
            self.assertIn(b'Mahjong', body)

            # 2. GET /static/app.js -> javascript
            code, hdrs, body = _dispatch_http(mgr, 'GET', '/static/app.js')
            self.assertEqual(code, 200)
            self.assertIn('javascript', hdrs['content-type'])

            # 3. Path traversal blocked
            code, _, _ = _dispatch_http(mgr, 'GET', '/static/../../etc/passwd')
            self.assertEqual(code, 403)

            # 4. GET /api/state auto-creates jinbei_v2 game
            code, hdrs, body = _dispatch_http(mgr, 'GET', '/api/state?debug=1&god=0')
            self.assertEqual(code, 200)
            self.assertIn('application/json', hdrs['content-type'])
            st = json.loads(body.decode('utf-8'))
            self.assertEqual(st['rules'], 'jinbei_v2')
            self.assertIsNotNone(st['debug'])
            self.assertFalse(st['debug']['god_view'])

            # 5. POST /api/new_game with datong_108
            req_body = json.dumps({
                'rules': 'datong_108',
                'opponents': ['v2dp', 'v2greedy', 'eval2v2'],
                'seed': 77,
                'human_seat': 0,
                'debug': True,
                'god': True,
            }).encode('utf-8')
            code, _, body = _dispatch_http(mgr, 'POST', '/api/new_game', req_body)
            self.assertEqual(code, 200)
            st2 = json.loads(body.decode('utf-8'))
            self.assertEqual(st2['rules'], 'datong_108')
            self.assertEqual(st2['seed'], 77)
            self.assertTrue(st2['debug']['god_view'])

            # 6. POST /api/action auto_step
            act_body = json.dumps({'type': 'auto_step', 'debug': True}).encode('utf-8')
            code, _, body = _dispatch_http(mgr, 'POST', '/api/action', act_body)
            self.assertEqual(code, 200)
            st3 = json.loads(body.decode('utf-8'))
            self.assertEqual(st3['game_id'], st2['game_id'])

            # 7. Invalid action returns clean HTTP 400 JSON
            bad_act = json.dumps({'type': 'discard', 'tile': 9999}).encode('utf-8')
            code, _, body = _dispatch_http(mgr, 'POST', '/api/action', bad_act)
            self.assertEqual(code, 400)
            self.assertIn('error', json.loads(body.decode('utf-8')))

            # 8. Invalid JSON body returns clean HTTP 400
            code, _, body = _dispatch_http(mgr, 'POST', '/api/action', b'{not-json')
            self.assertEqual(code, 400)
            self.assertIn('error', json.loads(body.decode('utf-8')))

            # 9. Invalid rules returns clean HTTP 400
            bad_new = json.dumps({'rules': 'unknown_rule'}).encode('utf-8')
            code, _, body = _dispatch_http(mgr, 'POST', '/api/new_game', bad_new)
            self.assertEqual(code, 400)
            self.assertIn('error', json.loads(body.decode('utf-8')))

            # 10. Unknown endpoint returns 404
            code, _, _ = _dispatch_http(mgr, 'GET', '/api/does_not_exist')
            self.assertEqual(code, 404)


if __name__ == '__main__':
    unittest.main()
