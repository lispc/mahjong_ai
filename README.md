# 晋北麻将 AI 研究与对战平台

本项目是一个用于研究和 benchmark 晋北麻将（及可扩展多规则麻将）AI 的代码库，提供纯 Python 引擎、纯 C 高速查表与精确 DP 核心、JAX 向量化高速环境（`jaxenv/`）以及复式（Duplicate）评测协议。

## 最新进展（2026-12）

- **v2 规则引擎 & 可扩展多规则架构已落地**：
  - 规范见 [`docs/rules-v2.md`](docs/rules-v2.md)，核心实现见 [`rules/`](rules/__init__.py)（`TileSet` / `RuleConfig` / `YakuEvaluator` / `Scorer` / 4 预设 `jinbei_v1, jinbei_v2, jinbei_v2_riichi_lite, datong_108` / 4 生命周期钩子）与升级后的 [`driver/engine.py`](driver/engine.py)（默认 `rules=None` 100% 向后兼容 v1，全 23 项边界与压力测试在 [`tests/test_rules_v2.py`](tests/test_rules_v2.py) 全绿）。
- **v2 规则版 New Baselines（已全面碾压 `eval2`）**：
  - [`algo/agents/v2_rule_agent.py`](algo/agents/v2_rule_agent.py) 实现 `V2ScoreDPAgent`（多番型 1-ply 零和 DP + 报听后绝对安牌/绝对筋 + Betaori 弃和 + 精确碰/点杠/暗杠/补杠抢杠 EV，单步 ~0.5–1.1 ms）与 `V2FastGreedyAgent`（0-ply ~0.2 ms，与 `eval2` 同速）。
  - 经一轮 LLM 双法医子代理战败解剖迭代后，样本外 3000p 复式净分差（混合对手池）：
    - `jinbei_v2`：`V2ScoreDP` vs `Eval2V2` **+1.105/局**（胜率 31.5% vs 21.5%，点炮 11.2% vs 21.4%），vs `Eval2PlusV2` **+0.362/局**；`V2Greedy` vs `Eval2V2` **+1.030/局**；
    - `jinbei_v2_riichi_lite`：`V2ScoreDP` vs `Eval2V2` **+1.689/局**，vs `Eval2PlusV2` **+0.455/局**；
    - `datong_108`：`V2ScoreDP` vs `Eval2V2` **+0.867/局**，vs `Eval2PlusV2` **+0.301/局**。
- **v1 破案与规则基线**：[`algo/eval/_fast_core.c`](algo/eval/_fast_core.c) + [`algo/agents/fast_dp_agent.py`](algo/agents/fast_dp_agent.py) 在旧 v1 规则下亦已稳胜 `eval2`（纯闭手 `Eval2Plus` 10000p **+1.12%**，全动作 `Eval2PlusMeld` 0.16 ms **+11.98%**）。
- **互动 Web UI + 实时开发调试模式已上线**：[`ui/server.py`](ui/server.py) 提供零依赖本地对战台，支持 4 套规则与全部规则/搜索/ML/RL 对手（含 `V2-2Ply搜索`、`RL-路线3 端到端NN`、路线 1/2 混合模型）；打开右上角 **开发调试模式** 可实时查看 `V2ScoreDP` 的进攻/弃和（PUSH/BETAORI）切换、每张手牌 EV/P_win/P_ron 候选表、开杠/报听/鸣牌公式对比、对手读牌与绝对安牌，以及可选 **上帝视角**。
- **ML / 神经网络三路线 + 多步搜索 + 复式 Self-Play RL 已落地（[`algo/ml/`](algo/ml/__init__.py)，详报见 [`docs/reports/ml-routes-v2.md`](docs/reports/ml-routes-v2.md)）**：
  - **新最强 Agent（方向 B：2-Ply Expectimax）**：[`V2TwoPlySearchAgent`](algo/ml/search_agent.py)（`c2ply`，单步 `4.1 ms`）在 `jinbei_v2` 独立样本外 5,200 pairs 复式评测中首次统计学显著超越 `V2ScoreDP`：**`+0.034 [+0.002, +0.065] ***`**（胜率 `+0.6% ~ +0.8%` 且点炮持平）。
  - **真·全动作 100% 纯端到端神经网络（M3 MPS GPU 15 分钟冲刺）**：[`SuitIsolatedFullActionNet`](algo/ml/full_action_models.py)（**75 万参数**，覆盖打牌/暗杠/补杠/碰/点杠/报听全部动作，**全程零 C 核心 DP、零规则公式**），经 Apple M3 `mps` GPU 预训练（6.4 min）+ 18 轮全动作 4 头联合复式 Self-Play PPO（8.8 min，[`train_full_action_rl.py`](algo/ml/train_full_action_rl.py)）后，相对预训练显著提分 **`+0.080 [+0.038, +0.121] ***`**，在 **8,000 pairs 双独立种子块复验**中以单步 **`1.9 ms`** 与 `V2ScoreDP` 战成统计平手（`-0.010 [-0.052, +0.032]`，领先原始 `eval2` **`+1.01/局`**）；同架构亦已移植至 [`jaxenv/model_flax.py`](jaxenv/model_flax.py)（`--arch suit_isolated`）。
  - **路线 1 / 路线 2 混合模型**：XGB/GRU 序列读牌 + 去沉没未来零和价值残差（`r1xgb` `+0.010`，点炮降 `-1.4%`）与反事实配对重排（`r2nn` `-0.001`，胜率微升）均与 `V2ScoreDP` 位于同一实力前沿。
- **仓库已瘦身归档**：历史已结案实验 agent 与脚本统一归档至 [`archive/`](archive/README.md)，主线目录保持精简。

## 目录结构

```text
.
├── agent.py                 # Agent 基类与消息机制
├── context.py               # 牌山概率上下文
├── tile.py / tile_pool.py   # 牌 ID、显示、洗牌发牌
├── run_tests.py             # 统一测试入口（零第三方依赖即可全绿）
│
├── rules/                   # 可扩展多规则包（TileSet / RuleConfig / Yaku / Scorer / Presets）
├── algo/
│   ├── eval/
│   │   ├── _fast_core.c     # 纯 C 5^9/5^7 查表 + eval2 / Eval2Plus / v1&v2 精确 DP 核心
│   │   ├── fast_core.py     # ctypes 封装（首次加载自动用 cc -O3 编译）
│   │   ├── legacy.py        # 历史 eval0/eval1/eval2
│   │   ├── v2.py / v3.py    # 向听/胡牌与评估模块
│   │   └── opponent.py      # 对手危险度建模
│   ├── agents/
│   │   ├── v2_rule_agent.py             # V2ScoreDP / V2FastGreedy（v2 规则基线）
│   │   ├── fast_dp_agent.py             # FastEval2 / Eval2Plus / FastRaceDP / Eval2V2 / Eval2PlusMeldV2
│   │   ├── belief_expectimax.py         # BeliefExp
│   │   ├── belief_expectimax_v3.py      # V3 骨架（PPOAgent 基类）
│   │   ├── ppo_agent.py / auto_hu_ppo_agent.py
│   │   └── hybrid_nn_belief_agent.py / hybrid_nn_belief_nomeld_agent.py
│   ├── nn/                  # 旧版 TileConvNet 与特征编码
│   └── ml/                  # v2 机器学习/神经网络/搜索/RL 完整套件（路线 1/2/3 + 2-Ply/Belief-PIMC + 复式 PPO/ExIt）
│
├── driver/                  # 对局引擎（engine.py）与多进程复式/池赛（tournament.py）
├── ui/                      # 零依赖本地 Web UI 对战台 + 实时开发调试模式（server.py / game_session.py / static/）
├── checker/                 # 统计与 Elo 计算
├── jaxenv/                  # JAX 向量化高速对局与 RL 基础设施（547k steps/s@3090）
├── scripts/
│   ├── record_game.py       # 录制对局 JSON
│   ├── replay_gui.py        # 桌面复盘 GUI
│   └── rl/
│       ├── benchmark_pool.py            # 4 人公平池评测
│       ├── benchmark_duplicate.py       # 复式（Duplicate）评测（主考场）
│       └── benchmark_duplicate_jax.py   # JAX 复式评测
├── tests/                   # 单元测试套件
├── docs/                    # 规则规范（rules-v2.md）、handoff、评测协议与历史报告
└── archive/                 # 历史实验归档（agents/scripts/tests/tmp）
```

## 快速开始（Mac / Linux 零第三方依赖即可运行核心测试、Web 对战与评测）

```bash
# 启动本地 Web UI 人机对战台（零依赖规则对战；用含 torch/xgboost 的 python3.13 可额外对战 ML/RL/2-Ply）
PYTHONPATH=. python3 ui/server.py --port 8765
# 然后浏览器打开 http://127.0.0.1:8765

# 运行全部核心单元测试（含 23 项 v2 规则测试与 UI 端到端测试，自动编译 _fast_core.so）
PYTHONPATH=. python3 run_tests.py

# v2 规则 4 人公平池评测（支持 c2ply / r3rl / r1xgb / r1nn / r2nn / v2dp / v2greedy / eval2plusv2 / eval2v2）
RULES="jinbei_v2" SEATS="c2ply,v2dp,r3rl,r1xgb" \
    PYTHONPATH=. python3 scripts/rl/benchmark_pool.py 400 8

# v2 规则 Duplicate 复式评测（输出精确零和净分差；可切换 jinbei_v2_riichi_lite / datong_108）
PYTHONPATH=. python3 scripts/rl/benchmark_duplicate.py \
    --rules jinbei_v2 --a c2ply --b v2dp \
    --opponents v2dp,v2greedy,eval2plusv2 \
    --n-seeds 1000 --workers 8

# 复现路线 3 复式 Self-Play PPO + 2-Ply 搜索蒸馏（Apple M3 CPU 仅需几分钟）
PYTHONPATH=. /opt/homebrew/bin/python3.13 algo/ml/rl_selfplay.py \
    --mode exiter --teacher c_2ply --init-ckpt output/ml_v2/models/route3/e2e_aux.pt \
    --out-ckpt output/ml_v2/models/route3/e2e_exiter.pt --iters 3 --pairs-per-iter 400 --workers 8

# 录制与复盘一局（支持 --rules）
PYTHONPATH=. python3 scripts/record_game.py --rules jinbei_v2 --agents v2dp v2greedy eval2plusv2 eval2v2 -s 42 -o output/replay_v2.json
PYTHONPATH=. python3 scripts/replay_gui.py output/replay_v2.json
```

## 必读文档

- [`docs/rules-v2.md`](docs/rules-v2.md)：晋北麻将 v2 规则规范与可扩展多规则架构
- [`docs/reports/ml-routes-v2.md`](docs/reports/ml-routes-v2.md)：`jinbei_v2` 机器学习/神经网络三路线 + 多步搜索 + 复式 Self-Play RL 实验报告
- [`docs/handoff.md`](docs/handoff.md)：项目最新状态、New Baselines 评测结果与演进路线
- [`docs/eval-protocol.md`](docs/eval-protocol.md)：Duplicate 复式评测协议与晋升门限
- [`docs/README.md`](docs/README.md)：全部历史实验报告索引
