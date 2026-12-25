# -*- coding: utf-8 -*-
"""Self-contained Mahjong game driver supporting extensible RuleSet (v1 & v2+).

支持完整动作空间与多规则配置（默认 `rules=None` 完全兼容 `jinbei_v1`）：
- 摸牌后自摸 / 暗杠 / 补杠（含抢杠胡）/ 打牌
- 打牌后合法报听检测（允许副露后报听、禁虚听、宣言牌被胡则报听失败）
- 打牌后声明：胡（截胡/自动胡或可选胡）> 点杠 > 碰
- 杠后从牌山尾部补牌（支持杠上开花、牌山耗尽禁杠）
- 报听后锁手（摸啥打啥）
- 严格零和计分与荒庄不荒杠结算（由 `rules/` 规则包统一裁决）
"""

import time

from agent import Message
import tile_pool
from rules.ruleset import meld_counts_from_melds, resolve_ruleset
from rules.yaku import HandContext


class _Wall:
    """双端牌山：head 正向摸牌，tail 杠后尾部补牌，支持 dead_wall_size。"""

    def __init__(self, tiles, dead_wall_size=0):
        self.tiles = list(tiles)
        self.head = 0
        self.tail = len(self.tiles) - 1
        self.dead_wall_size = int(dead_wall_size)

    def remaining(self):
        return max(0, (self.tail - self.head + 1) - self.dead_wall_size)

    def draw_head(self):
        if self.remaining() <= 0:
            return None
        t = self.tiles[self.head]
        self.head += 1
        return t

    def draw_n(self, n):
        out = self.tiles[self.head:self.head + n]
        assert len(out) == n
        self.head += n
        return out

    def draw_tail(self):
        if self.remaining() <= 0:
            return None
        t = self.tiles[self.tail]
        self.tail -= 1
        return t

    def remaining_slice(self):
        end = self.tail + 1 - self.dead_wall_size
        if self.head >= end:
            return []
        return self.tiles[self.head:end]


def _notify_meld(agents, claimer_name, meld_type, tile_val, hidden_for_others=False):
    """通知所有玩家有副露发生；暗杠对非本人隐藏具体牌种。"""
    for ag in agents:
        shown = tile_val if (not hidden_for_others or ag.name == claimer_name) else None
        ag.handle_msg(Message(claimer_name, 'meld', {'type': meld_type, 'tile': shown}))


def _claim_peng(agent, tile_val):
    for _ in range(2):
        agent.cur.remove(tile_val)
    agent.add_meld('peng', tile_val)


def _claim_daiminkan(agent, tile_val, meld_type='daiminkan'):
    for _ in range(3):
        agent.cur.remove(tile_val)
    agent.add_meld(meld_type, tile_val)


def _claim_ankan(agent, tile_val):
    for _ in range(4):
        agent.cur.remove(tile_val)
    agent.add_meld('ankan', tile_val)


def _upgrade_peng_to_buhang(agent, tile_val):
    agent.cur.remove(tile_val)
    for i, (mtype, mtile) in enumerate(agent.melds):
        if mtype == 'peng' and mtile == tile_val:
            agent.melds[i] = ('buhang', tile_val)
            return
    raise ValueError(f'{agent.name} has no peng({tile_val}) to upgrade to buhang')


def _self_gang_candidates(agent, cfg):
    """返回当前玩家本回合合法的自主杠候选列表 [('ankan'|'buhang', tile_val), ...]。"""
    cands = []
    if cfg.allow_ankan:
        seen = set()
        for t in agent.cur:
            if t not in seen:
                seen.add(t)
                if agent.cur.count(t) == 4:
                    cands.append(('ankan', t))
    if cfg.allow_buhang:
        peng_tiles = {mtile for mtype, mtile in agent.melds if mtype == 'peng'}
        for t in sorted(peng_tiles):
            if t in agent.cur:
                cands.append(('buhang', t))
    return cands


def _check_ron_claims(agents, tile_val, source_turn, locked, ruleset, wall_rem,
                      event_log, record_log, is_chankan=False):
    """按逆时针顺序（截胡）检测其他玩家能否以 tile_val 荣和/抢杠胡。"""
    n = len(agents)
    cfg = ruleset.config
    for offset in range(1, n):
        idx = (source_turn + offset) % n
        other = agents[idx]
        test_hand = list(other.cur) + [tile_val]
        if not ruleset.can_win(test_hand, other.melds, locked[idx], 'ron',
                               is_chankan=is_chankan, player_idx=idx):
            continue
        if cfg.auto_ron:
            accepted = True
        else:
            accepted = bool(other.respond_hu(tile_val, getattr(other, 'context', None)))
        if accepted:
            other.cur.append(tile_val)
            if record_log:
                event_log.append({
                    'type': 'claim',
                    'player': other.name,
                    'claim_type': 'chankan' if is_chankan else 'hu',
                    'tile': tile_val,
                    'wall_remaining': wall_rem,
                })
            return idx
    return None


def _check_meld_claims(agents, discarded, discarder_turn, locked, ruleset,
                       wall_rem, total_gangs, event_log, record_log):
    """检测点杠 > 碰声明。返回 {'type': 'gang'/'peng'/'pass', 'claimer': idx}。"""
    n = len(agents)
    cfg = ruleset.config
    can_any_gang = (
        cfg.allow_daiminkan
        and (not cfg.forbid_gang_on_empty_wall or wall_rem > 0)
        and (cfg.max_total_gangs is None or total_gangs < cfg.max_total_gangs)
    )

    if can_any_gang:
        mtype = 'gang' if cfg.name == 'jinbei_v1' else 'daiminkan'
        for offset in range(1, n):
            idx = (discarder_turn + offset) % n
            other = agents[idx]
            if locked[idx]:
                continue
            if other._can_gang(discarded) and \
                    other.respond_gang(discarded, getattr(other, 'context', None)):
                _claim_daiminkan(other, discarded, meld_type=mtype)
                _notify_meld(agents, other.name, mtype, discarded)
                if record_log:
                    event_log.append({
                        'type': 'claim',
                        'player': other.name,
                        'claim_type': mtype,
                        'tile': discarded,
                        'wall_remaining': wall_rem,
                    })
                return {'type': 'gang', 'claimer': idx}

    if cfg.allow_peng:
        for offset in range(1, n):
            idx = (discarder_turn + offset) % n
            other = agents[idx]
            if locked[idx]:
                continue
            if other._can_peng(discarded) and \
                    other.respond_peng(discarded, getattr(other, 'context', None)):
                _claim_peng(other, discarded)
                _notify_meld(agents, other.name, 'peng', discarded)
                if record_log:
                    event_log.append({
                        'type': 'claim',
                        'player': other.name,
                        'claim_type': 'peng',
                        'tile': discarded,
                        'wall_remaining': wall_rem,
                    })
                return {'type': 'peng', 'claimer': idx}

    return {'type': 'pass'}


def _discard_step(current, drawn, is_locked, record_time, decision_times,
                  record_log, event_log, wall_rem):
    """处理当前玩家的出牌阶段。返回 (discarded, dt, locked_discard)。"""
    if is_locked:
        discarded = drawn
        current.cur.remove(discarded)
        dt = 0.0
        locked_discard = True
    else:
        t0 = time.time()
        discarded = current.next()
        dt = time.time() - t0
        if record_time:
            bn = current.name.split('@')[0]
            decision_times.setdefault(bn, []).append(dt)
        locked_discard = False

    if record_log:
        event_log.append({
            'type': 'discard',
            'player': current.name,
            'tile': discarded,
            'locked': locked_discard,
            'decision_time': round(dt, 4),
            'wall_remaining': wall_rem,
        })
    return discarded, dt, locked_discard


def _build_result(agents, win_type, winner_idx, dealer_idx, locked, gang_scores,
                  ruleset, yaku_res=None, tenpai_at_draw=None,
                  is_rinshan=False, is_chankan=False,
                  record_time=False, decision_times=None,
                  record_log=False, event_log=None):
    result = {
        'winner': agents[winner_idx].name if winner_idx is not None else None,
        'win_type': win_type,
        'players_order': [a.name for a in agents],
    }
    if win_type == 'ron' and dealer_idx is not None:
        result['dealer'] = agents[dealer_idx].name

    if ruleset.config.scorer_profile != 'v1_proxy':
        settlement = ruleset.settle(
            win_type=win_type,
            winner=winner_idx,
            dealer=dealer_idx,
            locked=locked,
            gang_scores=gang_scores,
            yaku_result=yaku_res,
            tenpai_at_draw=tenpai_at_draw,
        )
        result['scores'] = list(settlement.scores)
        result['win_scores'] = list(settlement.win_scores)
        result['gang_scores'] = list(settlement.gang_scores)
        result['noten_scores'] = list(settlement.noten_scores)
        result['yaku'] = list(settlement.yaku_names)
        result['multiplier'] = settlement.multiplier
        result['is_rinshan'] = bool(is_rinshan)
        result['is_chankan'] = bool(is_chankan)
        result['rules'] = ruleset.config.name

    if record_time:
        result['decision_times'] = decision_times
    if record_log:
        result['event_log'] = event_log
    return result


def _run_game_loop(agents, wall, ruleset, start_turn=0, locked=None,
                   initial_draw_already_done=False,
                   verbose=False, record_time=False, record_log=False,
                   state_callback=None, event_log=None):
    cfg = ruleset.config
    num_agents = len(agents)
    turn = start_turn % num_agents
    decision_times = {}
    if locked is None:
        locked = [False] * num_agents
    else:
        locked = list(locked)
    gang_scores = [0] * num_agents
    total_gangs = 0
    n_draws = 0
    skip_draw = False
    just_penged = False
    replacement_draw = False
    is_rinshan = False
    drawn = None
    if event_log is None:
        event_log = []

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
                if record_log:
                    event_log.append({
                        'type': 'draw_end',
                        'wall_remaining': wall.remaining(),
                    })
                return _build_result(
                    agents, 'draw', None, None, locked, gang_scores, ruleset,
                    tenpai_at_draw=tenpai_at_draw,
                    record_time=record_time, decision_times=decision_times,
                    record_log=record_log, event_log=event_log,
                )

            n_draws += 1
            is_rinshan = was_replacement
            just_penged = False

            if record_log:
                event_log.append({
                    'type': 'draw',
                    'player': current.name,
                    'tile': drawn,
                    'rinshan': is_rinshan,
                    'wall_remaining': wall.remaining(),
                })

            # 调用 current.add(drawn) 保持对自定义 add() 子类的兼容，但和牌由 RuleSet 裁决
            current.add(drawn)
            is_tenhou = (turn == 0 and n_draws == 1 and not initial_draw_already_done)
            if ruleset.can_win(current.cur, current.melds, locked[turn], 'self',
                               is_tenhou=is_tenhou, is_rinshan=is_rinshan,
                               player_idx=turn):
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
                if record_log:
                    event_log.append({
                        'type': 'win',
                        'player': current.name,
                        'win_type': 'self',
                        'tile': drawn,
                        'yaku': list(yaku_res.yaku_names),
                        'multiplier': yaku_res.multiplier,
                        'wall_remaining': wall.remaining(),
                    })
                return _build_result(
                    agents, 'self', turn, None, locked, gang_scores, ruleset,
                    yaku_res=yaku_res, is_rinshan=is_rinshan,
                    record_time=record_time, decision_times=decision_times,
                    record_log=record_log, event_log=event_log,
                )
        else:
            skip_draw = False
            just_penged = True
            drawn = None
            is_rinshan = False

        # ---- 自主暗杠 / 补杠阶段（v2）----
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
                                wall.remaining(), event_log, record_log,
                                is_chankan=True,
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
                                if record_log:
                                    event_log.append({
                                        'type': 'win',
                                        'player': w_ag.name,
                                        'win_type': 'ron',
                                        'tile': gtile,
                                        'dealer': current.name,
                                        'chankan': True,
                                        'yaku': list(yaku_res.yaku_names),
                                        'multiplier': yaku_res.multiplier,
                                        'wall_remaining': wall.remaining(),
                                    })
                                return _build_result(
                                    agents, 'ron', chankan_winner, turn,
                                    locked, gang_scores, ruleset,
                                    yaku_res=yaku_res, is_chankan=True,
                                    record_time=record_time, decision_times=decision_times,
                                    record_log=record_log, event_log=event_log,
                                )
                        _claim_ankan(current, gtile)
                        delta = ruleset.gang_delta('ankan', ganger=turn, feeder=None)
                        for i in range(num_agents):
                            gang_scores[i] += delta[i]
                        total_gangs += 1
                        _notify_meld(agents, current.name, 'ankan', gtile,
                                     hidden_for_others=cfg.ankan_hidden)
                        if record_log:
                            event_log.append({
                                'type': 'claim',
                                'player': current.name,
                                'claim_type': 'ankan',
                                'tile': gtile,
                                'wall_remaining': wall.remaining(),
                            })
                        replacement_draw = True
                        continue
                    elif gtype == 'buhang':
                        # 抢杠胡检测（仅补杠，发生于补杠生效之前）
                        if cfg.allow_chankan_buhang:
                            chankan_winner = _check_ron_claims(
                                agents, gtile, turn, locked, ruleset,
                                wall.remaining(), event_log, record_log,
                                is_chankan=True,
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
                                if record_log:
                                    event_log.append({
                                        'type': 'win',
                                        'player': w_ag.name,
                                        'win_type': 'ron',
                                        'tile': gtile,
                                        'dealer': current.name,
                                        'chankan': True,
                                        'yaku': list(yaku_res.yaku_names),
                                        'multiplier': yaku_res.multiplier,
                                        'wall_remaining': wall.remaining(),
                                    })
                                return _build_result(
                                    agents, 'ron', chankan_winner, turn,
                                    locked, gang_scores, ruleset,
                                    yaku_res=yaku_res, is_chankan=True,
                                    record_time=record_time, decision_times=decision_times,
                                    record_log=record_log, event_log=event_log,
                                )

                        _upgrade_peng_to_buhang(current, gtile)
                        delta = ruleset.gang_delta('buhang', ganger=turn, feeder=None)
                        for i in range(num_agents):
                            gang_scores[i] += delta[i]
                        total_gangs += 1
                        _notify_meld(agents, current.name, 'buhang', gtile)
                        if record_log:
                            event_log.append({
                                'type': 'claim',
                                'player': current.name,
                                'claim_type': 'buhang',
                                'tile': gtile,
                                'wall_remaining': wall.remaining(),
                            })
                        replacement_draw = True
                        continue

        if state_callback is not None:
            state_callback(agents, turn, 'decision', {
                'drawn': drawn,
                'skip_draw': just_penged,
                'locked_names': {agents[i].name for i in range(num_agents) if locked[i]},
                'wall_remaining': wall.remaining(),
                'wall': wall.remaining_slice(),
            })

        discarded, dt, was_locked_discard = _discard_step(
            current, drawn, locked[turn],
            record_time, decision_times, record_log, event_log, wall.remaining(),
        )
        is_rinshan = False

        # ---- 报听宣言检测 ----
        pending_tenpai = False
        if not was_locked_discard and not locked[turn]:
            own_meld_cnt = meld_counts_from_melds(current.melds)
            if ruleset.can_declare_tenpai(current.cur, own_meld_cnt,
                                          len(current.melds), locked[turn]):
                if current.declare_tenpai(current.cur, getattr(current, 'context', None)):
                    pending_tenpai = True

        def _commit_tenpai():
            locked[turn] = True
            if record_log:
                event_log.append({
                    'type': 'tenpai',
                    'player': current.name,
                    'wall_remaining': wall.remaining(),
                })
            tenpai_msg = Message(current.name, 'tenpai', None)
            for other in agents:
                other.handle_msg(tenpai_msg)

        # v1 兼容模式（tenpai_fail_on_ron=False）：先提交报听再判胡
        if pending_tenpai and not cfg.tenpai_fail_on_ron:
            _commit_tenpai()
            pending_tenpai = False

        # ---- 声明阶段 1：胡（截胡；v2 下宣言牌被胡则报听失败 → 未报听一包三）----
        ron_winner = _check_ron_claims(
            agents, discarded, turn, locked, ruleset,
            wall.remaining(), event_log, record_log, is_chankan=False,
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
            if record_log:
                event_log.append({
                    'type': 'win',
                    'player': w_ag.name,
                    'win_type': 'ron',
                    'tile': discarded,
                    'dealer': current.name,
                    'yaku': list(yaku_res.yaku_names),
                    'multiplier': yaku_res.multiplier,
                    'wall_remaining': wall.remaining(),
                })
            return _build_result(
                agents, 'ron', ron_winner, turn, locked, gang_scores, ruleset,
                yaku_res=yaku_res,
                record_time=record_time, decision_times=decision_times,
                record_log=record_log, event_log=event_log,
            )

        # 无人胡牌 → 提交报听（对手在决定点杠/碰之前已可见报听状态）
        if pending_tenpai:
            _commit_tenpai()

        # ---- 声明阶段 2：点杠 > 碰 ----
        claim = _check_meld_claims(
            agents, discarded, turn, locked, ruleset,
            wall.remaining(), total_gangs, event_log, record_log,
        )
        if claim['type'] == 'gang':
            claimer = claim['claimer']
            delta = ruleset.gang_delta('daiminkan', ganger=claimer, feeder=turn)
            for i in range(num_agents):
                gang_scores[i] += delta[i]
            total_gangs += 1
            turn = claimer
            replacement_draw = True
            continue

        if claim['type'] == 'peng':
            turn = claim['claimer']
            skip_draw = True
            continue

        # 无人声明：弃牌入弃牌堆，通知其他玩家
        turn = (turn + 1) % num_agents
        msg = Message(current.name, 'put', discarded)
        for other in agents:
            if other.name == current.name:
                continue
            other.handle_msg(msg)


def play_game(agents, tile_pool_cls=None, seed=None, verbose=False, record_time=False,
              record_log=False, state_callback=None, rules=None):
    """Play one game with four agents under the given `rules` (default: `jinbei_v1`).

    `rules`: None | preset str ('jinbei_v1', 'jinbei_v2', 'jinbei_v2_riichi_lite',
             'datong_108') | RuleConfig | RuleSet.
    """
    ruleset = resolve_ruleset(rules)
    cfg = ruleset.config

    if tile_pool_cls is not None:
        pool = tile_pool_cls(seed=seed)
        wall = _Wall(pool.tiles, dead_wall_size=cfg.dead_wall_size)
    else:
        wall = _Wall(ruleset.build_wall(seed=seed), dead_wall_size=cfg.dead_wall_size)

    for ag in agents:
        if hasattr(ag, 'on_rules'):
            ag.on_rules(ruleset)
        ag.init_tiles(wall.draw_n(13))

    ruleset.run_on_game_start({'agents': agents, 'wall': wall})

    event_log = []
    if record_log:
        event_log.append({
            'type': 'init',
            'rules': cfg.name,
            'players': [a.name for a in agents],
            'hands': {a.name: sorted(a.cur) for a in agents},
            'wall_remaining': wall.remaining(),
        })

    return _run_game_loop(
        agents, wall, ruleset,
        start_turn=0, locked=[False] * len(agents),
        initial_draw_already_done=False,
        verbose=verbose, record_time=record_time, record_log=record_log,
        state_callback=state_callback, event_log=event_log,
    )


def play_game_from_state(agents, wall, start_turn=0, locked_names=None,
                         verbose=False, record_time=False, record_log=False,
                         rules=None):
    """从指定状态继续模拟一局（保持旧接口兼容，并支持 `rules` 参数）。"""
    ruleset = resolve_ruleset(rules)
    locked_set = set(locked_names) if locked_names else set()
    locked = [a.name in locked_set for a in agents]
    w = _Wall(wall, dead_wall_size=ruleset.config.dead_wall_size)

    for ag in agents:
        if hasattr(ag, 'on_rules'):
            ag.on_rules(ruleset)

    event_log = []
    if record_log:
        event_log.append({
            'type': 'state',
            'rules': ruleset.config.name,
            'players': [a.name for a in agents],
            'hands': {a.name: sorted(a.cur) for a in agents},
            'wall_remaining': w.remaining(),
        })

    return _run_game_loop(
        agents, w, ruleset,
        start_turn=start_turn, locked=locked,
        initial_draw_already_done=True,
        verbose=verbose, record_time=record_time, record_log=record_log,
        event_log=event_log,
    )
