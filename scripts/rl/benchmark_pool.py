# -*- coding: utf-8 -*-
"""通用 pool benchmark：把任意 4 个 agent 放同一 tournament，避免跨 run 的 Elo 漂移。

座位通过环境变量 SEATS 指定，逗号分隔，支持的核心 token：
    baseline | fasteval2 | eval2plus | eval2plusmeld | racedp | racemeld
    | eval2v2 | eval2plusv2 | v2greedy | v2dp
    | beliefexp | beliefexpused | beliefexp-fast2 | be-nn:<k>:<model_path>
    | v3nnpc | v3nnpck:<k> | v3deep:<depth-leaf[-cand]>:<model_path>
    | v3rlcand:<label>:<model_path> | v3rlunion:<label>:<model_path>
    | ppo:<label>:<model_path> | autohu:<label>:<model_path>
    | hybrid:<label>:<model_path>[:<belief_kind>]
    | hybridt:<label>:<model_path>:<threshold>
    | hybridnm:<label>:<model_path>
    | hybridheur:<label>:<model_path>[:<belief_kind>]

例：
    SEATS="eval2plusmeld,eval2plus,racemeld,fasteval2" \
    PYTHONPATH=. python3 scripts/rl/benchmark_pool.py 400 8
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import agent
from algo.agents.belief_expectimax import BeliefExpectimaxAgent
from algo.agents.fast_dp_agent import (
    FastEval2Agent, Eval2PlusAgent, FastRaceDPAgent,
    Eval2V2Baseline, Eval2PlusMeldV2,
)
from algo.agents.v2_rule_agent import V2FastGreedyAgent, V2ScoreDPAgent
from driver.tournament import run_tournament
from checker.report import compute_metrics, compute_elo

DEFAULT_SEATS = 'eval2plusmeld,eval2plus,racemeld,fasteval2'


class AgentFactory:
    """picklable 工厂（ProcessPoolExecutor 需要顶层可 pickle 对象）。"""
    def __init__(self, kind, label=None, path=None):
        self.kind = kind
        self.label = label
        self.path = path

    def __call__(self):
        if self.kind == 'baseline':
            return agent.Agent('Baseline', verbose=False)
        if self.kind == 'fasteval2':
            return FastEval2Agent('FastEval2', verbose=False)
        if self.kind == 'eval2plus':
            return Eval2PlusAgent('Eval2Plus', allow_meld=False, allow_gang=False,
                                  win1_bonus=3.0, ron_bonus=2.0, verbose=False)
        if self.kind == 'eval2plusmeld':
            return Eval2PlusAgent('Eval2PlusMeld', allow_meld=True, allow_gang=True,
                                  win1_bonus=3.0, ron_bonus=2.0,
                                  peng_margin=0.25, peng_margin_per_meld=0.12,
                                  verbose=False)
        if self.kind == 'racedp':
            return FastRaceDPAgent('RaceDP', v_tenpai_avg=0.0, ron_mult=1.5,
                                   allow_meld=False, allow_gang=False, verbose=False)
        if self.kind == 'racemeld':
            return FastRaceDPAgent('RaceMeld', v_tenpai_avg=0.0, ron_mult=1.5,
                                   allow_meld=True, allow_gang=True, pair_peng_bonus=1.5,
                                   peng_flex_base=0.020, peng_flex_per_meld=0.020,
                                   verbose=False)
        if self.kind == 'eval2v2':
            return Eval2V2Baseline('Eval2V2', verbose=False)
        if self.kind == 'eval2plusv2':
            return Eval2PlusMeldV2('Eval2PlusV2', verbose=False)
        if self.kind == 'v2greedy':
            return V2FastGreedyAgent('V2Greedy', verbose=False)
        if self.kind == 'v2dp':
            return V2ScoreDPAgent('V2ScoreDP', verbose=False)
        if self.kind == 'r1xgb':
            from algo.ml.route1_agent import V2Route1Agent
            return V2Route1Agent('R1-XGB', reader_mode='none', val_res_mode='xgb',
                                 val_res_alpha=0.25, val_target='fut', verbose=False)
        if self.kind == 'r1nn':
            from algo.ml.route1_agent import V2Route1Agent
            return V2Route1Agent('R1-NN', reader_mode='nn', ron_blend=1.0, ron_scale=0.88,
                                 dmk_scale=0.0, val_res_mode='nn', val_res_alpha=0.15,
                                 val_target='tot', verbose=False)
        if self.kind == 'r2nn':
            from algo.ml.route2_agent import V2Route2Agent
            return V2Route2Agent('R2-NN', disc_mode='nn', disc_alpha=1.0, close_gap=0.35,
                                 rerank_betaori=False, peng_mode='none', tenpai_mode='none',
                                 verbose=False)
        if self.kind == 'r3pure':
            from algo.ml.route3_agent import V2Route3E2EAgent
            return V2Route3E2EAgent('R3-PureNN', model_path='output/ml_v2/models/route3/e2e_aux.pt',
                                    aux_guard_beta=4.0, resp_mode='simple', verbose=False)
        if self.kind == 'r3v2resp':
            from algo.ml.route3_agent import V2Route3E2EAgent
            return V2Route3E2EAgent('R3-E2E', model_path='output/ml_v2/models/route3/e2e_aux.pt',
                                    aux_guard_beta=4.0, resp_mode='v2dp_resp', verbose=False)
        if self.kind == 'r3rl':
            from algo.ml.route3_agent import V2Route3E2EAgent
            return V2Route3E2EAgent('R3-RLv2', model_path='output/ml_v2/models/route3/e2e_rl_v2.pt',
                                    aux_guard_beta=4.0, resp_mode='v2dp_resp', verbose=False)
        if self.kind == 'c2ply':
            from algo.ml.search_agent import V2TwoPlySearchAgent
            return V2TwoPlySearchAgent('V2-2Ply', mode='c_2ply', use_nn_prior=False,
                                       blend_2ply=0.35, close_gap=0.40, top_k=4, verbose=False)
        if self.kind == 'nn2ply':
            from algo.ml.search_agent import V2TwoPlySearchAgent
            return V2TwoPlySearchAgent('NN-2Ply', mode='nn_2ply',
                                       model_path='output/ml_v2/models/route3/e2e_rl_v2.pt',
                                       blend_2ply=0.5, top_k=3, verbose=False)
        if self.kind == 'pimc':
            from algo.ml.search_agent import V2BeliefPIMCAgent
            return V2BeliefPIMCAgent('NN-PIMC', model_path='output/ml_v2/models/route3/e2e_rl_v2.pt',
                                     prior_source='nn', n_worlds=6, top_k=3, pimc_weight=0.5,
                                     close_gap=0.25, verbose=False)
        if self.kind == 'fapre':
            from algo.ml.full_action_agent import V2FullActionNNAgent
            return V2FullActionNNAgent('FA-Pretrain', model_path='output/ml_v2/models/full_action/fa_pretrain.pt',
                                      aux_guard_beta=2.0, verbose=False)
        if self.kind == 'farl':
            from algo.ml.full_action_agent import V2FullActionNNAgent
            return V2FullActionNNAgent('FA-PureNN-RL', model_path='output/ml_v2/models/full_action/fa_rl_best.pt',
                                      aux_guard_beta=2.0, verbose=False)
        if self.kind == 'farlraw':
            from algo.ml.full_action_agent import V2FullActionNNAgent
            return V2FullActionNNAgent('FA-PureNN-Raw', model_path='output/ml_v2/models/full_action/fa_rl_best.pt',
                                      aux_guard_beta=0.0, verbose=False)
        if self.kind == 'beliefexp':
            return BeliefExpectimaxAgent('BeliefExp', verbose=False)
        if self.kind == 'beliefexpused':
            return BeliefExpectimaxAgent('BeliefExpUsed', verbose=False,
                                         used_aware_eval2=True)
        if self.kind == 'beliefexp-fast2':
            return BeliefExpectimaxAgent('BeliefExp-fast2', verbose=False,
                                         eval_backend='fast2')
        if self.kind == 'be-nn':
            k = int(self.label)
            return BeliefExpectimaxAgent(f'BE-NN-{k}', verbose=False,
                                         nn_model_path=self.path, nn_top_k=k, device='cpu')
        if self.kind == 'v3nnpc':
            from algo.agents.belief_expectimax_v3 import BeliefExpectimaxV3Agent
            return BeliefExpectimaxV3Agent('V3-NN-PC', expectimax_depth=1,
                                           max_candidates=5, leaf_evaluator='nn',
                                           candidate_policy='nn')
        if self.kind == 'v3nnpck':
            from algo.agents.belief_expectimax_v3 import BeliefExpectimaxV3Agent
            k = int(self.label)
            return BeliefExpectimaxV3Agent(f'V3-NN-PC{k}', expectimax_depth=1,
                                           max_candidates=k, leaf_evaluator='nn',
                                           candidate_policy='nn')
        if self.kind == 'ppo':
            from algo.agents.ppo_agent import PPOAgent
            return PPOAgent(f'PPO-{self.label}', model_path=self.path,
                            device='cpu', temperature=0.0)
        if self.kind == 'autohu':
            from algo.agents.auto_hu_ppo_agent import AutoHuPPOAgent
            return AutoHuPPOAgent(f'AutoHu-{self.label}', model_path=self.path,
                                  device='cpu', temperature=0.0)
        if self.kind == 'hybrid':
            from algo.agents.hybrid_nn_belief_agent import HybridNNBeliefAgent
            if ':' in self.path:
                model_path, belief_kind = self.path.split(':', 1)
            else:
                model_path, belief_kind = self.path, 'beliefexp'
            return HybridNNBeliefAgent(f'Hybrid-{self.label}', nn_model_path=model_path,
                                       belief_kind=belief_kind, device='cpu',
                                       temperature=0.0)
        if self.kind == 'hybridt':
            from algo.agents.hybrid_nn_belief_agent import HybridNNBeliefAgent
            model_path, belief_kind, thr = self.path.rsplit(':', 2)
            return HybridNNBeliefAgent(f'HybridT-{self.label}', nn_model_path=model_path,
                                       belief_kind=belief_kind, device='cpu',
                                       temperature=0.0, tenpai_threshold=int(thr))
        if self.kind == 'hybridnm':
            from algo.agents.hybrid_nn_belief_nomeld_agent import HybridNNBeliefNoMeldAgent
            return HybridNNBeliefNoMeldAgent(
                f'HybridNM-{self.label}', nn_model_path=self.path,
                belief_kind='beliefexp', device='cpu', temperature=0.0)
        if self.kind == 'hybridheur':
            from algo.agents.hybrid_nn_belief_agent import HybridNNBeliefAgent
            from algo.agents.ppo_agent import HeuristicResponsePPOAgent
            if ':' in self.path:
                model_path, belief_kind = self.path.split(':', 1)
            else:
                model_path, belief_kind = self.path, 'beliefexp'
            return HybridNNBeliefAgent(f'HybridHeur-{self.label}', nn_model_path=model_path,
                                       belief_kind=belief_kind, device='cpu',
                                       temperature=0.0, nn_agent_class=HeuristicResponsePPOAgent)
        if self.kind == 'v3deep':
            from algo.agents.belief_expectimax_v3 import BeliefExpectimaxV3Agent
            parts = self.label.split('-')
            depth_s, leaf = parts[0], parts[1]
            cand_policy = parts[2] if len(parts) > 2 else 'nn'
            return BeliefExpectimaxV3Agent(f'V3d-{self.label}', expectimax_depth=int(depth_s),
                                           max_candidates=5, leaf_evaluator=leaf,
                                           candidate_policy=cand_policy,
                                           candidate_model_path=self.path)
        if self.kind == 'v3rlcand':
            from algo.agents.belief_expectimax_v3 import BeliefExpectimaxV3Agent
            return BeliefExpectimaxV3Agent(f'V3-RLcand-{self.label}', expectimax_depth=1,
                                           max_candidates=5, leaf_evaluator='nn',
                                           candidate_policy='nn',
                                           candidate_model_path=self.path)
        if self.kind == 'v3rlunion':
            from algo.agents.belief_expectimax_v3 import BeliefExpectimaxV3Agent
            return BeliefExpectimaxV3Agent(f'V3-RLunion-{self.label}', expectimax_depth=1,
                                           max_candidates=5, leaf_evaluator='nn',
                                           candidate_policy='nn',
                                           candidate_model_path=self.path,
                                           candidate_union=True)
        raise ValueError(f'Unknown agent kind: {self.kind}')


_SIMPLE_TOKENS = {
    'baseline': 'Baseline',
    'fasteval2': 'FastEval2',
    'eval2plus': 'Eval2Plus',
    'eval2plusmeld': 'Eval2PlusMeld',
    'racedp': 'RaceDP',
    'racemeld': 'RaceMeld',
    'eval2v2': 'Eval2V2',
    'eval2plusv2': 'Eval2PlusV2',
    'v2greedy': 'V2Greedy',
    'v2dp': 'V2ScoreDP',
    'r1xgb': 'R1-XGB',
    'r1nn': 'R1-NN',
    'r2nn': 'R2-NN',
    'r3pure': 'R3-PureNN',
    'r3v2resp': 'R3-E2E',
    'r3rl': 'R3-RLv2',
    'c2ply': 'V2-2Ply',
    'nn2ply': 'NN-2Ply',
    'pimc': 'NN-PIMC',
    'fapre': 'FA-Pretrain',
    'farl': 'FA-PureNN-RL',
    'farlraw': 'FA-PureNN-Raw',
    'beliefexp': 'BeliefExp',
    'beliefexpused': 'BeliefExpUsed',
    'beliefexp-fast2': 'BeliefExp-fast2',
    'v3nnpc': 'V3-NN-PC',
}


def _make_factory(token):
    if token in _SIMPLE_TOKENS:
        return AgentFactory(token), _SIMPLE_TOKENS[token]
    if token.startswith('v3nnpck:'):
        k = token.split(':', 1)[1]
        return AgentFactory('v3nnpck', label=k), f'V3-NN-PC{k}'
    for kind, prefix in (('ppo', 'PPO-'), ('autohu', 'AutoHu-'),
                         ('v3rlcand', 'V3-RLcand-'), ('v3rlunion', 'V3-RLunion-'),
                         ('v3deep', 'V3d-'), ('hybrid', 'Hybrid-'),
                         ('hybridt', 'HybridT-'), ('hybridnm', 'HybridNM-'),
                         ('hybridheur', 'HybridHeur-'), ('be-nn', 'BE-NN-')):
        if token.startswith(kind + ':'):
            if kind == 'hybridt':
                parts = token.split(':')
                if len(parts) != 4:
                    raise ValueError(f'hybridt token needs 4 parts: {token}')
                _, label, path, thr = parts
                return AgentFactory(kind, label=label,
                                    path=f'{path}:beliefexp:{thr}'), f'{prefix}{label}'
            _, label, path = token.split(':', 2)
            return AgentFactory(kind, label=label, path=path), f'{prefix}{label}'
    raise ValueError(f'Unknown benchmark token: {token}')


def main():
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()
    rules_name = os.environ.get('RULES', None)
    seats = os.environ.get('SEATS', DEFAULT_SEATS).split(',')
    factories, names = [], []
    for tok in seats:
        f, n = _make_factory(tok.strip())
        factories.append(f)
        names.append(n)
    print(f'seats: {names} (rules={rules_name or "jinbei_v1"})')
    print(f'Running {n_games} games with {workers} workers ...')
    t0 = time.time()
    results = run_tournament(factories, n_games=n_games, verbose=False,
                             n_workers=workers, rules=rules_name)
    dt = time.time() - t0
    metrics = compute_metrics(results, names)
    elo = compute_elo(results, names)
    print(f'\nTotal {dt:.1f}s')
    has_scores = any(metrics[n]['has_scores'] for n in names)
    ranked = sorted(names, key=lambda n: metrics[n]['avg_score'] if has_scores else metrics[n]['win_rate'], reverse=True)
    for name in ranked:
        m = metrics[name]
        score_str = f', avg_score {m["avg_score"]:+.3f}' if has_scores else ''
        print('  {:14s}: win {:.1%}, self {:.1%}, ron {:.1%}, deal-in {:.1%}, '
              'draw {:.1%}{}, Elo {:.0f}'.format(
                  name, m['win_rate'], m['self_rate'], m['ron_rate'],
                  m['deal_in_rate'], m['draw_rate'], score_str, elo[name]))


if __name__ == '__main__':
    main()
