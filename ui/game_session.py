# -*- coding: utf-8 -*-
"""Interactive Mahjong GameSession state machine with live shadow V2ScoreDP coach.

Strictly mirrors `driver/engine.py` and `rules/` (`resolve_ruleset`, `HandContext`,
`meld_counts_from_melds`, `RuleSet`). Pure Python stdlib + project modules.
"""

from __future__ import annotations

import random
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import agent
from agent import Message
from algo.agents.fast_dp_agent import Eval2PlusMeldV2, Eval2V2Baseline
from algo.agents.v2_rule_agent import V2FastGreedyAgent, V2ScoreDPAgent
from rules.ruleset import RuleSet, meld_counts_from_melds, resolve_ruleset
from rules.yaku import HandContext


SUPPORTED_RULES = (
    'jinbei_v2',
    'jinbei_v2_riichi_lite',
    'datong_108',
    'jinbei_v1',
)

SUPPORTED_OPPONENTS = (
    'v2dp',
    'c2ply',
    'farl',
    'v2greedy',
    'eval2plusv2',
    'eval2v2',
    'r1xgb',
    'r1nn',
    'r2nn',
    'r3e2e',
)

_OPP_LABELS = {
    'v2dp': 'V2ScoreDP',
    'c2ply': 'V2-2Ply搜索',
    'farl': '全动作纯NN(RL)',
    'v2greedy': 'V2Greedy',
    'eval2plusv2': 'Eval2PlusV2',
    'eval2v2': 'Eval2V2',
    'r1xgb': 'R1-XGB混合',
    'r1nn': 'R1-NN混合',
    'r2nn': 'R2-反事实重排',
    'r3e2e': 'R3-RL端到端NN',
}

_REL_NAMES = ('self', 'right', 'across', 'left')

_CN_NUMS = ('', '一', '二', '三', '四', '五', '六', '七', '八', '九')
_HONOR_NAMES = {
    31: '东风',
    32: '西风',
    33: '南风',
    34: '北风',
    35: '红中',
    36: '白板',
    37: '发财',
}


def _tile_name(pyid: Optional[int]) -> str:
    if pyid is None:
        return '暗牌'
    tid = int(pyid)
    if 1 <= tid <= 9:
        return f'{_CN_NUMS[tid]}万'
    if 11 <= tid <= 19:
        return f'{_CN_NUMS[tid - 10]}条'
    if 21 <= tid <= 29:
        return f'{_CN_NUMS[tid - 20]}筒'
    return _HONOR_NAMES.get(tid, f'#{tid}')


class _Wall:
    """Two-ended wall matching `driver/engine.py::_Wall` exactly."""

    def __init__(self, tiles: Sequence[int], dead_wall_size: int = 0) -> None:
        self.tiles = list(tiles)
        self.head = 0
        self.tail = len(self.tiles) - 1
        self.dead_wall_size = int(dead_wall_size)

    def remaining(self) -> int:
        return max(0, (self.tail - self.head + 1) - self.dead_wall_size)

    def draw_head(self) -> Optional[int]:
        if self.remaining() <= 0:
            return None
        t = self.tiles[self.head]
        self.head += 1
        return t

    def draw_n(self, n: int) -> List[int]:
        out = self.tiles[self.head:self.head + n]
        assert len(out) == n
        self.head += n
        return out

    def draw_tail(self) -> Optional[int]:
        if self.remaining() <= 0:
            return None
        t = self.tiles[self.tail]
        self.tail -= 1
        return t


class _HumanAgent(agent.Agent):
    """Passive seat holder for the human player."""

    def __init__(self, name: str = '你') -> None:
        super().__init__(name, verbose=False)


def _make_opponent(token: str, seat: int) -> agent.Agent:
    if token not in SUPPORTED_OPPONENTS:
        raise ValueError(
            f"Unsupported opponent token {token!r}. Allowed: {SUPPORTED_OPPONENTS}"
        )
    name = f'{_OPP_LABELS[token]}@{seat}'
    if token == 'v2dp':
        return V2ScoreDPAgent(name, verbose=False)
    if token == 'c2ply':
        from algo.ml.search_agent import V2TwoPlySearchAgent
        return V2TwoPlySearchAgent(
            name, mode='c_2ply', use_nn_prior=False,
            blend_2ply=0.35, close_gap=0.40, top_k=4, verbose=False,
        )
    if token == 'farl':
        import os
        from algo.ml.full_action_agent import V2FullActionNNAgent
        rl_path = 'output/ml_v2/models/full_action/fa_rl_best.pt'
        ckpt = rl_path if os.path.exists(rl_path) else 'output/ml_v2/models/full_action/fa_pretrain.pt'
        return V2FullActionNNAgent(
            name, model_path=ckpt, aux_guard_beta=2.0, verbose=False,
        )
    if token == 'v2greedy':
        return V2FastGreedyAgent(name, verbose=False)
    if token == 'eval2plusv2':
        return Eval2PlusMeldV2(name, verbose=False)
    if token == 'eval2v2':
        return Eval2V2Baseline(name, verbose=False)
    if token == 'r1xgb':
        from algo.ml.route1_agent import V2Route1Agent
        return V2Route1Agent(
            name, reader_mode='none', val_res_mode='xgb',
            val_res_alpha=0.25, val_target='fut', verbose=False,
        )
    if token == 'r1nn':
        from algo.ml.route1_agent import V2Route1Agent
        return V2Route1Agent(
            name, reader_mode='nn', ron_blend=1.0, ron_scale=0.88, dmk_scale=0.0,
            val_res_mode='nn', val_res_alpha=0.15, val_target='tot', verbose=False,
        )
    if token == 'r2nn':
        from algo.ml.route2_agent import V2Route2Agent
        return V2Route2Agent(
            name, disc_mode='nn', disc_alpha=1.0, close_gap=0.35,
            rerank_betaori=False, peng_mode='none', tenpai_mode='none', verbose=False,
        )
    if token == 'r3e2e':
        import os
        from algo.ml.route3_agent import V2Route3E2EAgent
        rl_path = 'output/ml_v2/models/route3/e2e_rl_v2.pt'
        ckpt = rl_path if os.path.exists(rl_path) else 'output/ml_v2/models/route3/e2e_aux.pt'
        return V2Route3E2EAgent(
            name, model_path=ckpt,
            aux_guard_beta=4.0, resp_mode='v2dp_resp', verbose=False,
        )
    raise ValueError(f"Unsupported opponent token {token!r}")


def _claim_peng(ag: agent.Agent, tile_val: int) -> None:
    for _ in range(2):
        ag.cur.remove(tile_val)
    ag.add_meld('peng', tile_val)


def _claim_daiminkan(ag: agent.Agent, tile_val: int, meld_type: str = 'daiminkan') -> None:
    for _ in range(3):
        ag.cur.remove(tile_val)
    ag.add_meld(meld_type, tile_val)


def _claim_ankan(ag: agent.Agent, tile_val: int) -> None:
    for _ in range(4):
        ag.cur.remove(tile_val)
    ag.add_meld('ankan', tile_val)


def _upgrade_peng_to_buhang(ag: agent.Agent, tile_val: int) -> None:
    ag.cur.remove(tile_val)
    for i, (mtype, mtile) in enumerate(ag.melds):
        if mtype == 'peng' and mtile == tile_val:
            ag.melds[i] = ('buhang', tile_val)
            return
    raise ValueError(f'{ag.name} has no peng({tile_val}) to upgrade to buhang')


def _self_gang_candidates(ag: agent.Agent, cfg) -> List[Tuple[str, int]]:
    """Return legal self-gang candidates [('ankan'|'buhang', tile_val), ...]."""
    cands: List[Tuple[str, int]] = []
    if cfg.allow_ankan:
        seen = set()
        for t in ag.cur:
            if t not in seen:
                seen.add(t)
                if ag.cur.count(t) == 4:
                    cands.append(('ankan', t))
    if cfg.allow_buhang:
        peng_tiles = {mtile for mtype, mtile in ag.melds if mtype == 'peng'}
        for t in sorted(peng_tiles):
            if t in ag.cur:
                cands.append(('buhang', t))
    return cands


class GameSession:
    """Stateful single-hand interactive Mahjong session with live algorithm coach."""

    def __init__(
        self,
        rules: Any = 'jinbei_v2',
        opponents: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        human_seat: int = 0,
    ) -> None:
        if isinstance(rules, str) and rules not in SUPPORTED_RULES:
            raise ValueError(
                f"Unsupported rules preset {rules!r}. Allowed: {SUPPORTED_RULES}"
            )
        self.ruleset: RuleSet = resolve_ruleset(rules)
        self.cfg = self.ruleset.config
        self.rules_name: str = self.cfg.name

        if not isinstance(human_seat, int) or not (0 <= human_seat < 4):
            raise ValueError(f"human_seat must be int in 0..3, got {human_seat!r}")
        self.human_seat: int = human_seat

        if opponents is None:
            opp_list = ['v2dp', 'v2dp', 'v2dp']
        else:
            opp_list = list(opponents)
        if len(opp_list) != 3:
            raise ValueError(f"opponents must have length 3, got {len(opp_list)}")
        for tok in opp_list:
            if tok not in SUPPORTED_OPPONENTS:
                raise ValueError(
                    f"Unsupported opponent {tok!r}. Allowed: {SUPPORTED_OPPONENTS}"
                )
        self.opponent_specs: List[str] = opp_list

        if seed is None:
            self.seed = random.SystemRandom().randint(0, 2**31 - 1)
        else:
            self.seed = int(seed)

        self.game_id: str = uuid.uuid4().hex[:12]

        # Build 4 seats (human at human_seat; opponents CCW at +1, +2, +3)
        self.agents: List[agent.Agent] = [None] * 4  # type: ignore[list-item]
        self.agent_kinds: List[str] = [''] * 4
        human_ag = _HumanAgent(name='你')
        self.agents[self.human_seat] = human_ag
        self.agent_kinds[self.human_seat] = 'human'
        for offset, tok in enumerate(opp_list, start=1):
            seat = (self.human_seat + offset) % 4
            self.agents[seat] = _make_opponent(tok, seat)
            self.agent_kinds[seat] = tok

        # Shadow V2ScoreDPAgent coach mirroring human seat's exact observations
        self.coach = V2ScoreDPAgent(name=human_ag.name, verbose=False)
        self.coach.on_rules(self.ruleset)

        # Build wall & deal 13 tiles per seat (exact order as driver/engine.py)
        self.wall = _Wall(
            self.ruleset.build_wall(seed=self.seed),
            dead_wall_size=self.cfg.dead_wall_size,
        )
        for seat, ag in enumerate(self.agents):
            if hasattr(ag, 'on_rules'):
                ag.on_rules(self.ruleset)
            hand13 = self.wall.draw_n(13)
            ag.init_tiles(list(hand13))
            if seat == self.human_seat:
                self.coach.init_tiles(list(hand13))

        self.ruleset.run_on_game_start({'agents': self.agents, 'wall': self.wall})

        # Core engine state
        self.turn: int = 0
        self.locked: List[bool] = [False, False, False, False]
        self.gang_scores: List[int] = [0, 0, 0, 0]
        self.total_gangs: int = 0
        self.n_draws: int = 0
        self.skip_draw: bool = False
        self.just_penged: bool = False
        self.replacement_draw: bool = False
        self.is_rinshan: bool = False
        self.drawn: Optional[int] = None

        self.discards: List[List[Dict[str, Any]]] = [[], [], [], []]
        self.events: List[Dict[str, Any]] = []
        self.last_action: Optional[Dict[str, Any]] = None
        self.ai_trace: List[Dict[str, Any]] = []
        self._step_counter: int = 0
        self._last_ai_note: Optional[str] = None

        self.done: bool = False
        self.result: Optional[Dict[str, Any]] = None
        self.pending: Optional[Dict[str, Any]] = None

        # Internal state machine cursors
        self._phase: str = 'turn_start'
        self._discard_ctx: Optional[Dict[str, Any]] = None
        self._self_gang_ctx: Optional[Dict[str, Any]] = None
        self._ron_offset: int = 1
        self._claim_offset: int = 1

        self._record_event({
            'type': 'init',
            'rules': self.rules_name,
            'seed': self.seed,
            'players': [a.name for a in self.agents],
            'wall_remaining': self.wall.remaining(),
        })

        # Advance until first human decision or game end
        self._advance()

    # ------------------------------------------------------------------
    # Internal event, message & AI trace helpers
    # ------------------------------------------------------------------

    def _record_event(self, ev: Dict[str, Any]) -> None:
        ev = dict(ev)
        ev.setdefault('step', len(self.events) + 1)
        ev.setdefault('wall', ev.get('wall_remaining', self.wall.remaining()))

        etype = ev.get('type', '')
        tile_val = ev.get('tile')
        tname = _tile_name(tile_val) if tile_val is not None else ''
        player = ev.get('player', '')

        if 'action' not in ev or 'text' not in ev:
            if etype == 'init':
                ev.setdefault('action', '开局')
                ev.setdefault('text', f"开局 ({ev.get('rules', self.rules_name)} · Seed #{ev.get('seed', self.seed)})")
            elif etype == 'draw':
                verb = '岭上摸牌' if ev.get('rinshan') else '摸牌'
                ev.setdefault('action', verb)
                ev.setdefault('text', f'{verb} {tname}' if tname else verb)
            elif etype == 'discard':
                verb = '模切' if ev.get('locked') else '打出'
                ev.setdefault('action', verb)
                ev.setdefault('text', f'{verb} {tname}')
            elif etype == 'tenpai':
                ev.setdefault('action', '报听')
                ev.setdefault('text', '宣告报听（锁定手牌）')
            elif etype == 'claim':
                ct = ev.get('claim_type', '')
                cmap = {
                    'peng': '碰',
                    'daiminkan': '点杠',
                    'gang': '点杠',
                    'ankan': '暗杠',
                    'buhang': '补杠',
                    'hu': '荣和',
                    'chankan': '抢杠胡',
                }
                verb = cmap.get(ct, ct or '鸣牌')
                ev.setdefault('action', verb)
                ev.setdefault('text', f'{verb} {tname}' if tname else verb)
            elif etype == 'win':
                wt = ev.get('win_type', '')
                if wt == 'self':
                    verb = '岭上自摸' if ev.get('rinshan') else '自摸和牌'
                else:
                    verb = '抢杠胡' if ev.get('chankan') else '荣和'
                ev.setdefault('action', verb)
                yaku_str = ' / '.join(ev.get('yaku') or [])
                ev.setdefault('text', f'{verb} {tname}' + (f'（{yaku_str}）' if yaku_str else ''))
            elif etype == 'draw_end':
                ev.setdefault('action', '流局')
                ev.setdefault('text', '牌山耗尽，流局荒庄')
            else:
                ev.setdefault('action', etype)
                ev.setdefault('text', f'{player} {etype}')

        if 'ai_note' not in ev and self._last_ai_note is not None:
            if etype in ('discard', 'tenpai', 'claim'):
                ev['ai_note'] = self._last_ai_note
                self._last_ai_note = None

        self.events.append(ev)
        self.last_action = ev

    def _record_ai_trace(
        self,
        seat: int,
        action: str,
        tile_val: Optional[int],
        mode: str,
        best_push_ev: Optional[float],
        chosen_ev: Optional[float],
        p_ron: float,
        note: str,
    ) -> None:
        self._step_counter += 1
        self.ai_trace.append({
            'step': self._step_counter,
            'seat': int(seat),
            'player': self.agents[seat].name,
            'action': action,
            'tile': int(tile_val) if tile_val is not None else None,
            'mode': mode,
            'best_push_ev': float(best_push_ev) if best_push_ev is not None else None,
            'chosen_ev': float(chosen_ev) if chosen_ev is not None else None,
            'p_ron': float(p_ron),
            'note': note,
        })
        self._last_ai_note = note
        if len(self.ai_trace) > 80:
            self.ai_trace = self.ai_trace[-80:]

    def _send_msg_to_seat(self, seat_idx: int, msg: Message) -> None:
        self.agents[seat_idx].handle_msg(msg)
        if seat_idx == self.human_seat:
            self.coach.handle_msg(msg)

    def _notify_meld(
        self,
        claimer_name: str,
        meld_type: str,
        tile_val: int,
        hidden_for_others: bool = False,
    ) -> None:
        for seat_idx, ag in enumerate(self.agents):
            shown = tile_val if (not hidden_for_others or ag.name == claimer_name) else None
            msg = Message(claimer_name, 'meld', {'type': meld_type, 'tile': shown})
            self._send_msg_to_seat(seat_idx, msg)

    def _commit_tenpai(self, seat_idx: int) -> None:
        self.locked[seat_idx] = True
        if self.discards[seat_idx]:
            self.discards[seat_idx][-1]['is_decl'] = True
        self._record_event({
            'type': 'tenpai',
            'seat': seat_idx,
            'player': self.agents[seat_idx].name,
            'wall_remaining': self.wall.remaining(),
        })
        msg = Message(self.agents[seat_idx].name, 'tenpai', None)
        for i in range(4):
            self._send_msg_to_seat(i, msg)

    def _finish_game(
        self,
        win_type: str,
        winner_idx: Optional[int],
        dealer_idx: Optional[int],
        *,
        yaku_res=None,
        tenpai_at_draw: Optional[List[bool]] = None,
        win_tile: Optional[int] = None,
        is_rinshan: bool = False,
        is_chankan: bool = False,
    ) -> None:
        self.done = True
        self.pending = None
        self._phase = 'done'

        settlement = self.ruleset.settle(
            win_type=win_type,
            winner=winner_idx,
            dealer=dealer_idx,
            locked=self.locked,
            gang_scores=self.gang_scores,
            yaku_result=yaku_res,
            tenpai_at_draw=tenpai_at_draw,
        )
        winner_name = self.agents[winner_idx].name if winner_idx is not None else None
        dealer_name = self.agents[dealer_idx].name if dealer_idx is not None else None
        res: Dict[str, Any] = {
            'winner': winner_name,
            'winner_name': winner_name,
            'winner_seat': winner_idx,
            'win_type': win_type,
            'dealer': dealer_name,
            'dealer_name': dealer_name,
            'dealer_seat': dealer_idx,
            'win_tile': int(win_tile) if win_tile is not None else None,
            'players_order': [a.name for a in self.agents],
            'scores': list(settlement.scores),
            'win_scores': list(settlement.win_scores),
            'gang_scores': list(settlement.gang_scores),
            'noten_scores': list(settlement.noten_scores),
            'yaku': list(settlement.yaku_names),
            'multiplier': int(settlement.multiplier),
            'is_rinshan': bool(is_rinshan),
            'is_chankan': bool(is_chankan),
            'rules': self.rules_name,
        }
        self.result = res

    def _resolve_ron_win(
        self,
        winner_idx: int,
        source_seat: int,
        tile_val: int,
        *,
        is_chankan: bool,
    ) -> None:
        w_ag = self.agents[winner_idx]
        if is_chankan:
            self.agents[source_seat].cur.remove(tile_val)
            if source_seat == self.human_seat:
                self.coach.cur.remove(tile_val)
        elif self.discards[source_seat]:
            self.discards[source_seat][-1]['claimed'] = True
        w_ag.cur.append(tile_val)
        if winner_idx == self.human_seat:
            self.coach.cur.append(tile_val)

        self._record_event({
            'type': 'claim',
            'seat': winner_idx,
            'player': w_ag.name,
            'claim_type': 'chankan' if is_chankan else 'hu',
            'tile': int(tile_val),
            'from_seat': source_seat,
            'wall_remaining': self.wall.remaining(),
        })
        hand_ctx = HandContext(
            closed_tiles=tuple(w_ag.cur),
            melds=tuple(w_ag.melds),
            win_tile=tile_val,
            win_type='ron',
            is_locked=self.locked[winner_idx],
            is_rinshan=False,
            is_chankan=is_chankan,
            is_tenhou=False,
        )
        yaku_res = self.ruleset.evaluate_yaku(hand_ctx)
        self._record_event({
            'type': 'win',
            'seat': winner_idx,
            'player': w_ag.name,
            'win_type': 'ron',
            'tile': int(tile_val),
            'dealer': self.agents[source_seat].name,
            'dealer_seat': source_seat,
            'chankan': bool(is_chankan),
            'yaku': list(yaku_res.yaku_names),
            'multiplier': int(yaku_res.multiplier),
            'wall_remaining': self.wall.remaining(),
        })
        self._finish_game(
            'ron',
            winner_idx,
            source_seat,
            yaku_res=yaku_res,
            win_tile=tile_val,
            is_chankan=is_chankan,
        )

    def _complete_self_gang(self, seat_idx: int, gtype: str, gtile: int) -> None:
        ag = self.agents[seat_idx]
        if gtype == 'ankan':
            _claim_ankan(ag, gtile)
            if seat_idx == self.human_seat:
                _claim_ankan(self.coach, gtile)
            delta = self.ruleset.gang_delta('ankan', ganger=seat_idx, feeder=None)
            for i in range(4):
                self.gang_scores[i] += delta[i]
            self.total_gangs += 1
            self._notify_meld(
                ag.name, 'ankan', gtile, hidden_for_others=self.cfg.ankan_hidden,
            )
            self._record_event({
                'type': 'claim',
                'seat': seat_idx,
                'player': ag.name,
                'claim_type': 'ankan',
                'tile': int(gtile),
                'wall_remaining': self.wall.remaining(),
            })
        elif gtype == 'buhang':
            _upgrade_peng_to_buhang(ag, gtile)
            if seat_idx == self.human_seat:
                _upgrade_peng_to_buhang(self.coach, gtile)
            delta = self.ruleset.gang_delta('buhang', ganger=seat_idx, feeder=None)
            for i in range(4):
                self.gang_scores[i] += delta[i]
            self.total_gangs += 1
            self._notify_meld(ag.name, 'buhang', gtile)
            self._record_event({
                'type': 'claim',
                'seat': seat_idx,
                'player': ag.name,
                'claim_type': 'buhang',
                'tile': int(gtile),
                'wall_remaining': self.wall.remaining(),
            })
        else:
            raise ValueError(f"Unknown self-gang type: {gtype!r}")

        self.drawn = None
        self.replacement_draw = True
        self._self_gang_ctx = None
        self._phase = 'turn_start'

    def _begin_self_gang(self, seat_idx: int, gtype: str, gtile: int) -> None:
        check_chankan = (
            (gtype == 'ankan' and self.cfg.allow_chankan_ankan)
            or (gtype == 'buhang' and self.cfg.allow_chankan_buhang)
        )
        if check_chankan:
            self._self_gang_ctx = {'seat': seat_idx, 'gtype': gtype, 'tile': gtile}
            self._ron_offset = 1
            self._phase = 'post_self_gang_chankan'
        else:
            self._complete_self_gang(seat_idx, gtype, gtile)

    def _execute_daiminkan(self, claimer: int, discarder: int, tile_val: int) -> None:
        mtype = 'gang' if self.cfg.name == 'jinbei_v1' else 'daiminkan'
        if self.discards[discarder]:
            self.discards[discarder][-1]['claimed'] = True
        ag = self.agents[claimer]
        _claim_daiminkan(ag, tile_val, meld_type=mtype)
        if claimer == self.human_seat:
            _claim_daiminkan(self.coach, tile_val, meld_type=mtype)
        self._notify_meld(ag.name, mtype, tile_val)
        delta = self.ruleset.gang_delta('daiminkan', ganger=claimer, feeder=discarder)
        for i in range(4):
            self.gang_scores[i] += delta[i]
        self.total_gangs += 1
        self._record_event({
            'type': 'claim',
            'seat': claimer,
            'player': ag.name,
            'claim_type': mtype,
            'tile': int(tile_val),
            'from_seat': discarder,
            'wall_remaining': self.wall.remaining(),
        })
        self._discard_ctx = None
        self.turn = claimer
        self.drawn = None
        self.replacement_draw = True
        self._phase = 'turn_start'

    def _execute_peng(self, claimer: int, discarder: int, tile_val: int) -> None:
        if self.discards[discarder]:
            self.discards[discarder][-1]['claimed'] = True
        ag = self.agents[claimer]
        _claim_peng(ag, tile_val)
        if claimer == self.human_seat:
            _claim_peng(self.coach, tile_val)
        self._notify_meld(ag.name, 'peng', tile_val)
        self._record_event({
            'type': 'claim',
            'seat': claimer,
            'player': ag.name,
            'claim_type': 'peng',
            'tile': int(tile_val),
            'from_seat': discarder,
            'wall_remaining': self.wall.remaining(),
        })
        self._discard_ctx = None
        self.turn = claimer
        self.drawn = None
        self.skip_draw = True
        self._phase = 'turn_start'

    # ------------------------------------------------------------------
    # Main state-machine driver
    # ------------------------------------------------------------------

    def _advance(self) -> None:
        cfg = self.cfg

        while not self.done:
            if self._phase == 'turn_start':
                current = self.agents[self.turn]

                if not self.skip_draw:
                    was_replacement = self.replacement_draw
                    if self.replacement_draw:
                        drawn = self.wall.draw_tail()
                        self.replacement_draw = False
                    else:
                        drawn = self.wall.draw_head()

                    if drawn is None:
                        tenpai_at_draw = None
                        if cfg.draw_noten_penalty:
                            if cfg.mandatory_tenpai:
                                tenpai_at_draw = list(self.locked)
                            else:
                                tenpai_at_draw = [
                                    self.locked[i] or bool(self.ruleset.legal_waits(
                                        self.agents[i].cur,
                                        meld_counts_from_melds(self.agents[i].melds),
                                        len(self.agents[i].melds),
                                    ))
                                    for i in range(4)
                                ]
                        self._record_event({
                            'type': 'draw_end',
                            'wall_remaining': self.wall.remaining(),
                        })
                        self._finish_game(
                            'draw', None, None, tenpai_at_draw=tenpai_at_draw,
                        )
                        return

                    self.n_draws += 1
                    self.is_rinshan = was_replacement
                    self.just_penged = False
                    self.drawn = drawn

                    self._record_event({
                        'type': 'draw',
                        'seat': self.turn,
                        'player': current.name,
                        'tile': int(drawn),
                        'rinshan': bool(self.is_rinshan),
                        'wall_remaining': self.wall.remaining(),
                    })

                    current.add(drawn)
                    if self.turn == self.human_seat:
                        self.coach.add(drawn)

                    is_tenhou = (self.turn == 0 and self.n_draws == 1)
                    if self.ruleset.can_win(
                        current.cur, current.melds, self.locked[self.turn], 'self',
                        is_tenhou=is_tenhou, is_rinshan=self.is_rinshan,
                        player_idx=self.turn,
                    ):
                        hand_ctx = HandContext(
                            closed_tiles=tuple(current.cur),
                            melds=tuple(current.melds),
                            win_tile=drawn,
                            win_type='self',
                            is_locked=self.locked[self.turn],
                            is_rinshan=self.is_rinshan,
                            is_chankan=False,
                            is_tenhou=is_tenhou,
                        )
                        yaku_res = self.ruleset.evaluate_yaku(hand_ctx)
                        self._record_event({
                            'type': 'win',
                            'seat': self.turn,
                            'player': current.name,
                            'win_type': 'self',
                            'tile': int(drawn),
                            'yaku': list(yaku_res.yaku_names),
                            'multiplier': int(yaku_res.multiplier),
                            'wall_remaining': self.wall.remaining(),
                        })
                        self._finish_game(
                            'self', self.turn, None,
                            yaku_res=yaku_res,
                            win_tile=drawn,
                            is_rinshan=self.is_rinshan,
                        )
                        return
                else:
                    self.skip_draw = False
                    self.just_penged = True
                    self.drawn = None
                    self.is_rinshan = False

                self._phase = 'self_action'

            elif self._phase == 'self_action':
                current = self.agents[self.turn]
                can_self_gang = (
                    (cfg.allow_ankan or cfg.allow_buhang)
                    and (not self.locked[self.turn])
                    and (not self.just_penged or cfg.allow_self_gang_after_peng)
                    and (not cfg.forbid_gang_on_empty_wall or self.wall.remaining() > 0)
                    and (cfg.max_total_gangs is None or self.total_gangs < cfg.max_total_gangs)
                )
                cands = _self_gang_candidates(current, cfg) if can_self_gang else []

                if self.turn == self.human_seat:
                    if self.locked[self.human_seat]:
                        # Seamless forced tsumogiri when human is locked
                        discarded = self.drawn
                        assert discarded is not None
                        current.cur.remove(discarded)
                        self.coach.cur.remove(discarded)
                        self.is_rinshan = False
                        self.discards[self.turn].append({
                            'tile': int(discarded),
                            'is_decl': False,
                            'claimed': False,
                            'locked': True,
                        })
                        self._record_event({
                            'type': 'discard',
                            'seat': self.turn,
                            'player': current.name,
                            'tile': int(discarded),
                            'locked': True,
                            'wall_remaining': self.wall.remaining(),
                        })
                        self._discard_ctx = {
                            'discarded': discarded,
                            'discarder': self.turn,
                            'was_locked': True,
                            'pending_tenpai': False,
                        }
                        self._ron_offset = 1
                        self._phase = 'post_discard_ron'
                        continue

                    # Pause for human discard / self-gang
                    self.pending = {
                        'kind': 'discard',
                        'seat': self.human_seat,
                        'drawn': int(self.drawn) if self.drawn is not None else None,
                        'can_discard': sorted({int(t) for t in current.cur}),
                        'self_gangs': [
                            {'type': gt, 'tile': int(t)} for gt, t in cands
                        ],
                    }
                    return

                # AI turn: optional self-gang first
                if cands:
                    sg_debug = (
                        current.debug_self_gang_analysis(cands)
                        if isinstance(current, V2ScoreDPAgent)
                        else None
                    )
                    choice = current.choose_self_gang(cands, getattr(current, 'context', None))
                    if choice is not None:
                        if choice not in cands:
                            raise ValueError(
                                f'Illegal self-gang choice {choice} not in {cands}'
                            )
                        gtype, gtile = choice
                        if sg_debug is not None:
                            row = next(
                                (r for r in sg_debug if r['type'] == gtype and r['tile'] == gtile),
                                None,
                            )
                            if row is not None:
                                self._record_ai_trace(
                                    self.turn,
                                    gtype,
                                    gtile,
                                    'SELF_GANG',
                                    row['ev_no_gang'],
                                    row['ev_total'],
                                    row['p_chankan'],
                                    f"杠分+{row['gang_pts']:.0f} EV={row['ev_total']:.2f} vs 不杠={row['ev_no_gang']:.2f}",
                                )
                        self._begin_self_gang(self.turn, gtype, gtile)
                        continue

                # AI discard step
                if self.locked[self.turn]:
                    discarded = self.drawn
                    assert discarded is not None
                    current.cur.remove(discarded)
                    was_locked = True
                else:
                    da = (
                        current.debug_discard_analysis()
                        if isinstance(current, V2ScoreDPAgent)
                        else None
                    )
                    discarded = current.next()
                    was_locked = False
                    if da is not None:
                        cand_row = next(
                            (c for c in da['discard_candidates'] if c['tile'] == discarded),
                            None,
                        )
                        chosen_ev = cand_row['ev_push'] if cand_row else da['best_push_ev']
                        p_ron = cand_row['p_ron'] if cand_row else 0.0
                        tags_str = '/'.join(cand_row['tags']) if cand_row else ''
                        mode = da['mode']
                        note = (
                            f"BETAORI避炮({tags_str})"
                            if mode == 'BETAORI'
                            else f"进攻({tags_str})" if tags_str else '进攻'
                        )
                        self._record_ai_trace(
                            self.turn,
                            'discard',
                            discarded,
                            mode,
                            da['best_push_ev'],
                            chosen_ev,
                            p_ron,
                            note,
                        )

                self.is_rinshan = False
                self.discards[self.turn].append({
                    'tile': int(discarded),
                    'is_decl': False,
                    'claimed': False,
                    'locked': bool(was_locked),
                })
                self._record_event({
                    'type': 'discard',
                    'seat': self.turn,
                    'player': current.name,
                    'tile': int(discarded),
                    'locked': was_locked,
                    'wall_remaining': self.wall.remaining(),
                })

                # AI tenpai check
                pending_tenpai = False
                if not was_locked and not self.locked[self.turn]:
                    own_meld_cnt = meld_counts_from_melds(current.melds)
                    if self.ruleset.can_declare_tenpai(
                        current.cur, own_meld_cnt, len(current.melds), self.locked[self.turn],
                    ):
                        ta = (
                            current.debug_tenpai_analysis(current.cur)
                            if isinstance(current, V2ScoreDPAgent)
                            else None
                        )
                        decl = bool(current.declare_tenpai(
                            current.cur, getattr(current, 'context', None),
                        ))
                        if ta is not None:
                            self._record_ai_trace(
                                self.turn,
                                'tenpai' if decl else 'skip_tenpai',
                                discarded,
                                'TENPAI' if decl else 'SKIP_TENPAI',
                                ta['ev_alt_net'],
                                ta['ev_lock_net'] if decl else ta['ev_alt_net'],
                                0.0,
                                f"{'报听' if decl else '放弃报听'} 活张={ta['live_copies']} "
                                f"EV_lock={ta['ev_lock_net']:.2f} vs {ta['ev_alt_label']}={ta['ev_alt_net']:.2f}",
                            )
                        pending_tenpai = decl

                if pending_tenpai and not cfg.tenpai_fail_on_ron:
                    self._commit_tenpai(self.turn)
                    pending_tenpai = False

                self._discard_ctx = {
                    'discarded': discarded,
                    'discarder': self.turn,
                    'was_locked': was_locked,
                    'pending_tenpai': pending_tenpai,
                }
                self._ron_offset = 1
                self._phase = 'post_discard_ron'

            elif self._phase == 'post_self_gang_chankan':
                assert self._self_gang_ctx is not None
                ganger = self._self_gang_ctx['seat']
                gtype = self._self_gang_ctx['gtype']
                gtile = self._self_gang_ctx['tile']

                paused = False
                won = False
                while self._ron_offset < 4:
                    idx = (ganger + self._ron_offset) % 4
                    self._ron_offset += 1
                    other = self.agents[idx]
                    test_hand = list(other.cur) + [gtile]
                    if not self.ruleset.can_win(
                        test_hand, other.melds, self.locked[idx], 'ron',
                        is_chankan=True, player_idx=idx,
                    ):
                        continue
                    if cfg.auto_ron:
                        self._resolve_ron_win(idx, ganger, gtile, is_chankan=True)
                        won = True
                        break
                    if idx == self.human_seat:
                        self.pending = {
                            'kind': 'claim_hu',
                            'seat': self.human_seat,
                            'tile': int(gtile),
                            'from_seat': ganger,
                            'from_player': self.agents[ganger].name,
                            'is_chankan': True,
                            'options': ['hu', 'pass'],
                        }
                        paused = True
                        break
                    if other.respond_hu(gtile, getattr(other, 'context', None)):
                        self._resolve_ron_win(idx, ganger, gtile, is_chankan=True)
                        won = True
                        break

                if won or paused:
                    return
                self._complete_self_gang(ganger, gtype, gtile)

            elif self._phase == 'post_discard_ron':
                assert self._discard_ctx is not None
                discarded = self._discard_ctx['discarded']
                discarder = self._discard_ctx['discarder']

                paused = False
                won = False
                while self._ron_offset < 4:
                    idx = (discarder + self._ron_offset) % 4
                    self._ron_offset += 1
                    other = self.agents[idx]
                    test_hand = list(other.cur) + [discarded]
                    if not self.ruleset.can_win(
                        test_hand, other.melds, self.locked[idx], 'ron',
                        is_chankan=False, player_idx=idx,
                    ):
                        continue
                    if cfg.auto_ron:
                        self._resolve_ron_win(idx, discarder, discarded, is_chankan=False)
                        won = True
                        break
                    if idx == self.human_seat:
                        self.pending = {
                            'kind': 'claim_hu',
                            'seat': self.human_seat,
                            'tile': int(discarded),
                            'from_seat': discarder,
                            'from_player': self.agents[discarder].name,
                            'is_chankan': False,
                            'options': ['hu', 'pass'],
                        }
                        paused = True
                        break
                    if other.respond_hu(discarded, getattr(other, 'context', None)):
                        self._resolve_ron_win(idx, discarder, discarded, is_chankan=False)
                        won = True
                        break

                if won or paused:
                    return

                if self._discard_ctx['pending_tenpai']:
                    self._commit_tenpai(discarder)
                    self._discard_ctx['pending_tenpai'] = False

                self._claim_offset = 1
                self._phase = 'post_discard_gang'

            elif self._phase == 'post_discard_gang':
                assert self._discard_ctx is not None
                discarded = self._discard_ctx['discarded']
                discarder = self._discard_ctx['discarder']

                can_any_gang = (
                    cfg.allow_daiminkan
                    and (not cfg.forbid_gang_on_empty_wall or self.wall.remaining() > 0)
                    and (cfg.max_total_gangs is None or self.total_gangs < cfg.max_total_gangs)
                )

                claimed = False
                if can_any_gang:
                    while self._claim_offset < 4:
                        idx = (discarder + self._claim_offset) % 4
                        self._claim_offset += 1
                        if self.locked[idx]:
                            continue
                        other = self.agents[idx]
                        if not other._can_gang(discarded):
                            continue
                        if idx == self.human_seat:
                            self.pending = {
                                'kind': 'claim_gang',
                                'seat': self.human_seat,
                                'tile': int(discarded),
                                'from_seat': discarder,
                                'from_player': self.agents[discarder].name,
                                'options': ['gang', 'pass'],
                            }
                            return
                        ga = (
                            other.debug_gang_analysis(discarded)
                            if isinstance(other, V2ScoreDPAgent)
                            else None
                        )
                        if other.respond_gang(discarded, getattr(other, 'context', None)):
                            if ga is not None:
                                self._record_ai_trace(
                                    idx,
                                    'daiminkan',
                                    discarded,
                                    'CLAIM',
                                    ga['ev_pass_net'],
                                    ga['ev_claim_net'],
                                    0.0,
                                    f"点杠 EV={ga['ev_claim_net']:.2f} > 过={ga['ev_pass_net']:.2f}",
                                )
                            self._execute_daiminkan(idx, discarder, discarded)
                            claimed = True
                            break

                if not claimed:
                    self._claim_offset = 1
                    self._phase = 'post_discard_peng'

            elif self._phase == 'post_discard_peng':
                assert self._discard_ctx is not None
                discarded = self._discard_ctx['discarded']
                discarder = self._discard_ctx['discarder']

                claimed = False
                if cfg.allow_peng:
                    while self._claim_offset < 4:
                        idx = (discarder + self._claim_offset) % 4
                        self._claim_offset += 1
                        if self.locked[idx]:
                            continue
                        other = self.agents[idx]
                        if not other._can_peng(discarded):
                            continue
                        if idx == self.human_seat:
                            self.pending = {
                                'kind': 'claim_peng',
                                'seat': self.human_seat,
                                'tile': int(discarded),
                                'from_seat': discarder,
                                'from_player': self.agents[discarder].name,
                                'options': ['peng', 'pass'],
                            }
                            return
                        pa = (
                            other.debug_peng_analysis(discarded)
                            if isinstance(other, V2ScoreDPAgent)
                            else None
                        )
                        if other.respond_peng(discarded, getattr(other, 'context', None)):
                            if pa is not None:
                                note = (
                                    f"碰 EV={pa['ev_claim_net']:.2f} > 过={pa['ev_pass_net']:.2f}"
                                    + (' (直接听牌)' if pa['enters_tenpai'] else '')
                                )
                                self._record_ai_trace(
                                    idx,
                                    'peng',
                                    discarded,
                                    'CLAIM',
                                    pa['ev_pass_net'],
                                    pa['ev_claim_net'],
                                    0.0,
                                    note,
                                )
                            self._execute_peng(idx, discarder, discarded)
                            claimed = True
                            break

                if not claimed:
                    # Unclaimed discard stays in discarder's river and broadcasts 'put'
                    self._discard_ctx = None
                    self.turn = (discarder + 1) % 4
                    self.drawn = None
                    msg = Message(self.agents[discarder].name, 'put', discarded)
                    for i in range(4):
                        if i == discarder:
                            continue
                        self._send_msg_to_seat(i, msg)
                    self._phase = 'turn_start'

            else:
                raise RuntimeError(f"Invalid session phase: {self._phase!r}")

    # ------------------------------------------------------------------
    # Coach recommendation & Human action handler
    # ------------------------------------------------------------------

    def _recommended_coach_action(self) -> Optional[Dict[str, Any]]:
        """Compute shadow coach's exact recommended action for current `self.pending`."""
        if self.done or self.pending is None:
            return None

        kind = self.pending['kind']
        if kind == 'discard':
            cands = [(sg['type'], sg['tile']) for sg in self.pending['self_gangs']]
            if cands:
                sg_rows = self.coach.debug_self_gang_analysis(cands)
                for row in sg_rows:
                    if row['recommended']:
                        return {'type': row['type'], 'tile': int(row['tile'])}
            da = self.coach.debug_discard_analysis()
            return {'type': 'discard', 'tile': int(da['recommended_tile'])}

        if kind == 'tenpai':
            ta = self.coach.debug_tenpai_analysis(self.agents[self.human_seat].cur)
            return {'type': 'tenpai', 'declare': bool(ta['recommended_declare'])}

        if kind == 'claim_peng':
            pa = self.coach.debug_peng_analysis(self.pending['tile'])
            return {'type': 'claim', 'decision': 'peng' if pa['recommended'] else 'pass'}

        if kind == 'claim_gang':
            ga = self.coach.debug_gang_analysis(self.pending['tile'])
            return {'type': 'claim', 'decision': 'gang' if ga['recommended'] else 'pass'}

        if kind == 'claim_hu':
            rec = bool(self.coach.respond_hu(self.pending['tile']))
            return {'type': 'claim', 'decision': 'hu' if rec else 'pass'}

        return None

    def step_action(self, action_dict: Dict[str, Any]) -> None:
        """Apply one human action (or `auto_step`) and advance until next prompt/end."""
        if not isinstance(action_dict, dict):
            raise ValueError("action must be a JSON object")
        if self.done or self.pending is None:
            raise ValueError("Game is already finished")

        atype = action_dict.get('type')
        if atype == 'auto_step':
            rec = self._recommended_coach_action()
            if rec is None:
                raise ValueError("No pending action available for auto_step")
            action_dict = rec
            atype = action_dict['type']

        kind = self.pending['kind']
        human = self.agents[self.human_seat]

        if kind == 'discard':
            if atype == 'discard':
                tile_val = action_dict.get('tile')
                if not isinstance(tile_val, int) or tile_val not in human.cur:
                    raise ValueError(f"Illegal discard tile: {tile_val!r}")

                human.cur.remove(tile_val)
                self.coach._record_self_discard(tile_val)
                self.is_rinshan = False
                self.pending = None
                self.discards[self.human_seat].append({
                    'tile': int(tile_val),
                    'is_decl': False,
                    'claimed': False,
                    'locked': False,
                })
                self._record_event({
                    'type': 'discard',
                    'seat': self.human_seat,
                    'player': human.name,
                    'tile': int(tile_val),
                    'locked': False,
                    'wall_remaining': self.wall.remaining(),
                })

                own_meld_cnt = meld_counts_from_melds(human.melds)
                if (not self.locked[self.human_seat]
                        and self.ruleset.can_declare_tenpai(
                            human.cur, own_meld_cnt, len(human.melds),
                            self.locked[self.human_seat],
                        )):
                    waits = self.ruleset.legal_waits(
                        human.cur, own_meld_cnt, len(human.melds),
                    )
                    self._discard_ctx = {
                        'discarded': tile_val,
                        'discarder': self.human_seat,
                        'was_locked': False,
                        'pending_tenpai': False,
                    }
                    self.pending = {
                        'kind': 'tenpai',
                        'seat': self.human_seat,
                        'discarded': int(tile_val),
                        'legal_waits': [int(w) for w in waits],
                    }
                    self._phase = 'await_human_tenpai'
                    return

                self._discard_ctx = {
                    'discarded': tile_val,
                    'discarder': self.human_seat,
                    'was_locked': False,
                    'pending_tenpai': False,
                }
                self._ron_offset = 1
                self._phase = 'post_discard_ron'
                self._advance()
                return

            if atype in ('ankan', 'buhang', 'self_gang'):
                gtype = action_dict.get('gang_type', atype) if atype == 'self_gang' else atype
                tile_val = action_dict.get('tile')
                legal = {(sg['type'], sg['tile']) for sg in self.pending['self_gangs']}
                if not isinstance(tile_val, int) or (gtype, tile_val) not in legal:
                    raise ValueError(
                        f"Illegal self-gang ({gtype!r}, {tile_val!r}); legal={sorted(legal)}"
                    )
                self.pending = None
                self._begin_self_gang(self.human_seat, gtype, tile_val)
                self._advance()
                return

            raise ValueError(
                f"Expected action type 'discard', 'ankan', or 'buhang' during discard prompt, got {atype!r}"
            )

        if kind == 'tenpai':
            if atype != 'tenpai':
                raise ValueError(f"Expected action type 'tenpai', got {atype!r}")
            declare = action_dict.get('declare')
            if not isinstance(declare, bool):
                raise ValueError(f"'declare' must be boolean, got {declare!r}")
            assert self._discard_ctx is not None
            self.pending = None
            if declare and not self.cfg.tenpai_fail_on_ron:
                self._commit_tenpai(self.human_seat)
                self._discard_ctx['pending_tenpai'] = False
            else:
                self._discard_ctx['pending_tenpai'] = declare
            self._ron_offset = 1
            self._phase = 'post_discard_ron'
            self._advance()
            return

        if kind == 'claim_hu':
            if atype != 'claim':
                raise ValueError(f"Expected action type 'claim', got {atype!r}")
            decision = action_dict.get('decision', action_dict.get('action'))
            if decision not in ('hu', 'pass'):
                raise ValueError(f"Expected claim decision 'hu' or 'pass', got {decision!r}")
            is_chankan = bool(self.pending['is_chankan'])
            tile_val = int(self.pending['tile'])
            from_seat = int(self.pending['from_seat'])
            self.pending = None
            if decision == 'hu':
                self._resolve_ron_win(
                    self.human_seat, from_seat, tile_val, is_chankan=is_chankan,
                )
                return
            self._advance()
            return

        if kind == 'claim_gang':
            if atype != 'claim':
                raise ValueError(f"Expected action type 'claim', got {atype!r}")
            decision = action_dict.get('decision', action_dict.get('action'))
            tile_val = int(self.pending['tile'])
            discarder = int(self.pending['from_seat'])
            if decision == 'gang':
                self.pending = None
                self._execute_daiminkan(self.human_seat, discarder, tile_val)
                self._advance()
                return
            if decision == 'peng' and self.cfg.allow_peng and human._can_peng(tile_val):
                self.pending = None
                self._execute_peng(self.human_seat, discarder, tile_val)
                self._advance()
                return
            if decision == 'pass':
                self.pending = None
                self._advance()
                return
            raise ValueError(f"Expected claim decision 'gang' or 'pass', got {decision!r}")

        if kind == 'claim_peng':
            if atype != 'claim':
                raise ValueError(f"Expected action type 'claim', got {atype!r}")
            decision = action_dict.get('decision', action_dict.get('action'))
            tile_val = int(self.pending['tile'])
            discarder = int(self.pending['from_seat'])
            if decision == 'peng':
                self.pending = None
                self._execute_peng(self.human_seat, discarder, tile_val)
                self._advance()
                return
            if decision == 'pass':
                self.pending = None
                self._advance()
                return
            raise ValueError(f"Expected claim decision 'peng' or 'pass', got {decision!r}")

        raise RuntimeError(f"Unhandled pending kind: {kind!r}")

    # ------------------------------------------------------------------
    # JSON serialization (`to_dict`)
    # ------------------------------------------------------------------

    def _build_coach_debug(self) -> Dict[str, Any]:
        seat_map = {
            self.agents[(self.human_seat + off) % 4].name: (self.human_seat + off) % 4
            for off in (1, 2, 3)
        }
        opponents_summary = self.coach.debug_opponents_summary(seat_map=seat_map)
        for opp_row in opponents_summary:
            s_idx = opp_row.get('seat')
            opp_row['rel'] = (
                _REL_NAMES[(s_idx - self.human_seat) % 4]
                if s_idx is not None
                else None
            )

        base: Dict[str, Any] = {
            'decision_kind': self.pending['kind'] if self.pending is not None else 'done',
            'recommended_action': None,
            'mode': None,
            'best_push_ev': None,
            'betaori_threshold': float(
                self.coach.betaori_threshold * max(1, self.cfg.base_win_unit)
            ),
            'threat': None,
            'hand_shanten': None,
            'discard_candidates': [],
            'self_gang_analysis': [],
            'tenpai_analysis': None,
            'claim_analysis': None,
            'opponents': opponents_summary,
            'wall_rem_tracked': int(self.coach.wall_rem),
            'opp_hidden_ankans': int(self.coach.opp_hidden_ankans),
        }

        if self.done or self.pending is None:
            return base

        kind = self.pending['kind']
        if kind == 'discard':
            da = self.coach.debug_discard_analysis()
            cands = [(sg['type'], sg['tile']) for sg in self.pending['self_gangs']]
            sg_rows = self.coach.debug_self_gang_analysis(cands) if cands else []
            rec_sg = next((r for r in sg_rows if r['recommended']), None)
            if rec_sg is not None:
                sg_verb = '暗杠' if rec_sg['type'] == 'ankan' else '补杠'
                rec_action = {
                    'type': rec_sg['type'],
                    'tile': int(rec_sg['tile']),
                    'label': f"{sg_verb} {_tile_name(rec_sg['tile'])}",
                }
            else:
                rec_t = int(da['recommended_tile'])
                rec_action = {
                    'type': 'discard',
                    'tile': rec_t,
                    'label': f"打出 {_tile_name(rec_t)}",
                }
            base.update({
                'recommended_action': rec_action,
                'mode': da['mode'],
                'best_push_ev': da['best_push_ev'],
                'betaori_threshold': da['betaori_threshold'],
                'threat': da['threat'],
                'hand_shanten': da['hand_shanten'],
                'discard_candidates': da['discard_candidates'],
                'self_gang_analysis': sg_rows,
            })
        elif kind == 'tenpai':
            human_cur = self.agents[self.human_seat].cur
            ta = self.coach.debug_tenpai_analysis(human_cur)
            self.coach._sync_own_melds()
            c13 = self.coach._cur_c34()
            base.update({
                'recommended_action': {
                    'type': 'tenpai',
                    'declare': bool(ta['recommended_declare']),
                    'label': '报听 (锁牌)' if ta['recommended_declare'] else '暂不报听',
                },
                'hand_shanten': self.coach._compute_hand_shanten(
                    c13, len(self.coach.melds),
                ),
                'tenpai_analysis': ta,
            })
        elif kind == 'claim_peng':
            pa = self.coach.debug_peng_analysis(self.pending['tile'])
            ptile = int(self.pending['tile'])
            base.update({
                'recommended_action': {
                    'type': 'claim',
                    'decision': 'peng' if pa['recommended'] else 'pass',
                    'tile': ptile if pa['recommended'] else None,
                    'label': f'碰 {_tile_name(ptile)}' if pa['recommended'] else '过 (Pass)',
                },
                'claim_analysis': pa,
            })
        elif kind == 'claim_gang':
            ga = self.coach.debug_gang_analysis(self.pending['tile'])
            gtile = int(self.pending['tile'])
            base.update({
                'recommended_action': {
                    'type': 'claim',
                    'decision': 'gang' if ga['recommended'] else 'pass',
                    'tile': gtile if ga['recommended'] else None,
                    'label': f'点杠 {_tile_name(gtile)}' if ga['recommended'] else '过 (Pass)',
                },
                'claim_analysis': ga,
            })
        elif kind == 'claim_hu':
            rec_hu = bool(self.coach.respond_hu(self.pending['tile']))
            htile = int(self.pending['tile'])
            base.update({
                'recommended_action': {
                    'type': 'claim',
                    'decision': 'hu' if rec_hu else 'pass',
                    'tile': htile if rec_hu else None,
                    'label': f'荣和 {_tile_name(htile)}！' if rec_hu else '过 (Pass)',
                },
                'claim_analysis': {
                    'kind': 'hu',
                    'tile': int(self.pending['tile']),
                    'ev_pass_net': 0.0,
                    'ev_claim_net': float(3 * max(1, self.cfg.base_win_unit)),
                    'flex_cost': 0.0,
                    'buhang_opt': 0.0,
                    'enters_tenpai': False,
                    'recommended': rec_hu,
                },
            })

        return base

    def _sanitize_event(self, ev: Dict[str, Any], reveal_all: bool) -> Dict[str, Any]:
        if reveal_all:
            return dict(ev)
        seat = ev.get('seat')
        if seat is None or seat == self.human_seat:
            return dict(ev)
        etype = ev.get('type')
        if etype == 'draw':
            out = dict(ev)
            out['tile'] = None
            out['text'] = '岭上摸牌' if out.get('rinshan') else '摸牌'
            return out
        if (etype == 'claim'
                and ev.get('claim_type') == 'ankan'
                and self.cfg.ankan_hidden):
            out = dict(ev)
            out['tile'] = None
            out['text'] = '暗杠'
            return out
        return dict(ev)

    def to_dict(self, debug: bool = False, god: bool = False) -> Dict[str, Any]:
        """Serialize complete game state to exact frontend JSON schema."""
        debug_flag = bool(debug)
        god_flag = bool(debug_flag and god)
        reveal_all = bool(self.done or god_flag)
        cfg = self.cfg

        players_out = []
        for seat in range(4):
            ag = self.agents[seat]
            is_human = (seat == self.human_seat)
            reveal = bool(is_human or reveal_all)
            rel = _REL_NAMES[(seat - self.human_seat) % 4]

            melds_out = []
            for mtype, mtile in ag.melds:
                if mtype == 'ankan' and (not reveal) and cfg.ankan_hidden:
                    melds_out.append({'type': 'ankan', 'tile': None, 'hidden': True})
                else:
                    melds_out.append({'type': mtype, 'tile': int(mtile), 'hidden': False})

            if reveal:
                hand_out = sorted(int(t) for t in ag.cur)
                drawn_out = (
                    int(self.drawn)
                    if (not self.done and seat == self.turn
                        and self.drawn is not None and self.drawn in ag.cur)
                    else None
                )
                if len(ag.cur) == 3 * (4 - len(ag.melds)) + 1:
                    real_waits = [
                        int(w) for w in self.ruleset.legal_waits(
                            ag.cur,
                            meld_counts_from_melds(ag.melds),
                            len(ag.melds),
                        )
                    ]
                else:
                    real_waits = []
            else:
                hand_out = []
                drawn_out = None
                real_waits = []

            players_out.append({
                'seat': seat,
                'rel': rel,
                'name': ag.name,
                'kind': self.agent_kinds[seat],
                'is_human': is_human,
                'locked': bool(self.locked[seat]),
                'gang_score': int(self.gang_scores[seat]),
                'hand_count': len(ag.cur),
                'hand': hand_out,
                'drawn': drawn_out,
                'melds': melds_out,
                'discards': [dict(d) for d in self.discards[seat]],
                'real_waits': real_waits,
            })

        events_out = [self._sanitize_event(e, reveal_all) for e in self.events]
        last_action_out = (
            self._sanitize_event(self.last_action, reveal_all)
            if self.last_action is not None
            else None
        )

        debug_out: Optional[Dict[str, Any]] = None
        if debug_flag:
            debug_out = {
                'god_view': god_flag,
                'coach': self._build_coach_debug(),
                'ai_trace': list(self.ai_trace),
            }

        rules_meta = {
            'name': cfg.name,
            'tile_set': cfg.tile_set,
            'wall_size': self.ruleset.tileset.wall_size,
            'mandatory_tenpai': cfg.mandatory_tenpai,
            'enable_tenpai': cfg.enable_tenpai,
            'tenpai_win_mult': cfg.tenpai_win_mult,
            'yibaosan_enabled': cfg.yibaosan_enabled,
            'allow_peng': cfg.allow_peng,
            'allow_daiminkan': cfg.allow_daiminkan,
            'allow_buhang': cfg.allow_buhang,
            'allow_ankan': cfg.allow_ankan,
            'auto_ron': cfg.auto_ron,
            'yaku_profile': cfg.yaku_profile,
            'scorer_profile': cfg.scorer_profile,
            'daiminkan_score': cfg.daiminkan_score,
            'buhang_score_each': cfg.buhang_score_each,
            'ankan_score_each': cfg.ankan_score_each,
            'gang_survives_draw': cfg.gang_survives_draw,
        }

        return {
            'game_id': self.game_id,
            'rules': self.rules_name,
            'rules_meta': rules_meta,
            'seed': self.seed,
            'human_seat': self.human_seat,
            'turn': self.turn,
            'n_draws': self.n_draws,
            'wall_remaining': self.wall.remaining(),
            'done': self.done,
            'pending': dict(self.pending) if self.pending is not None else None,
            'players': players_out,
            'last_action': last_action_out,
            'events': events_out,
            'result': dict(self.result) if self.result is not None else None,
            'debug': debug_out,
        }
