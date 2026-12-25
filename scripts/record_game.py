#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Record a single game with full event log for replay."""

import sys
import os
import json
import argparse
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from driver.engine import play_game
from scripts.rl.benchmark_pool import _make_factory


def main():
    parser = argparse.ArgumentParser(description='Record one mahjong game as JSON log.')
    parser.add_argument('-o', '--output', default=None,
                        help='Output JSON path. Default: output/replay_<timestamp>.json')
    parser.add_argument('-s', '--seed', type=int, default=None,
                        help='Random seed for reproducibility.')
    parser.add_argument('--agents', nargs=4,
                        default=['eval2plusmeld', 'eval2plus', 'racemeld', 'fasteval2'],
                        help='Four agent tokens accepted by scripts/rl/benchmark_pool.py')
    parser.add_argument('--rules', default=None,
                        help='Rule preset name (e.g. jinbei_v1, jinbei_v2, jinbei_v2_riichi_lite, datong_108)')
    args = parser.parse_args()

    if args.seed is not None:
        import random
        random.seed(args.seed)

    agents = []
    for i, tok in enumerate(args.agents):
        factory, _ = _make_factory(tok)
        ag = factory()
        ag.name = f'{ag.name}@{i}'
        agents.append(ag)

    result = play_game(agents, seed=args.seed, verbose=False, record_time=True,
                       record_log=True, rules=args.rules)

    output_path = args.output
    if output_path is None:
        ts = int(time.time())
        output_path = f'output/replay_{ts}.json'
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print('Saved replay to:', output_path)
    print('Winner:', result.get('winner'), 'Type:', result.get('win_type'))
    print('Events:', len(result.get('event_log', [])))


if __name__ == '__main__':
    main()
