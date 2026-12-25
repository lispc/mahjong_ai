# Handoff：换机器继续工作的指南

> 本文档是项目状态的**精简版快速入口**。完整实验历史见 `docs/reports/project_history.md`。

---

## 1. 当前最强配置

> **✨ 2026-12 破案与 New Baselines 晋升（纯 C 规则基线，零 NN / 零 GPU）**：
> 深度代码考古发现旧 `eval2` 存在 5 面子=和牌幻觉、无视七对子、无视 `used`/自弃牌、无 1 摸胡牌速度加权与 3× 荣和供应、放弃副露等硬伤；历史 `BeliefExpUsed`（−2.6%）的阴性实为捆绑自杀报听锁手 + top-8 剪枝 + 过早防守让步所致。
>
> 新增零依赖纯 C 查表与 DP 核心 [`algo/eval/_fast_core.c`](../algo/eval/_fast_core.c)（`fast_core.py`）及新规则基线 [`algo/agents/fast_dp_agent.py`](../algo/agents/fast_dp_agent.py)，按 `docs/eval-protocol.md` 通过 **5000p + 独立 5000p 复跑 + 主动副露混合池** 全部晋升门限：
>
> - **v1 完整动作 New Baseline = `eval2plusmeld`（`Eval2PlusAgent(allow_meld=True, allow_gang=True)`，0.16 ms/步，与 C 版 `eval2` 同速）**
>   - vs `Baseline`（3×Base，5000p s=0 / 5000p s=10k）：**+11.74% [+10.37,+13.11]** / **+12.22% [+10.87,+13.57]**（合并 10000p **+11.98%**，24.5×SE）；`score-proxy` **+0.213**；点炮率低 1.9–2.8pp；
>   - vs `Baseline`（主动副露混合池 `Base,Eval2Plus,Eval2PlusMeld`，3000p）：**+11.77% [+10.02,+13.51]**，`score-proxy` **+0.211**，点炮 **16.0% vs 19.4%**（−3.4pp）；
>   - 2000 局 4 人池（`Eval2PlusMeld / RaceMeld / Base / Eval2Plus`）：胜率 **31.6% / 30.2% / 19.4% / 18.6%**，点炮 **17.0% / 18.1% / 21.5% / 19.4%**。
> - **v1 纯闭手 New Baseline = `eval2plus`（`Eval2PlusAgent(allow_meld=False)`，0.19 ms/步）**
>   - vs `Baseline`（5000p s=0 / 5000p s=10k / 3000p 混合池）：**+1.18% [+0.32,+2.04]** / **+1.06% [+0.19,+1.93]** / **+1.23% [+0.09,+2.38]**（合并 10000p **+1.12%**，双独立种子显著，点炮更低）。
> - **概率 DP 基线 = `racemeld`（`FastRaceDPAgent(allow_meld=True, allow_gang=True)`，~2.0 ms/步）**
>   - 主动副露混合池 vs `Baseline` 2000p：**+12.85% [+10.56,+15.14]**，`score-proxy` **+0.227**，点炮 −3.7pp；与 `Eval2PlusMeld` 平局（−0.15%），为 v2 多番型/零和攻守 EV 引擎底座。
> - **v2 规则引擎与可扩展 `rules/` 包已落地（2026-12）**：
>   - 新增零依赖 [`rules/`](../rules/__init__.py)（`TileSet` / 冻结 `RuleConfig` / `YakuEvaluator` / `Scorer` / 4 预设 `jinbei_v1, jinbei_v2, jinbei_v2_riichi_lite, datong_108` / 4 生命周期钩子），升级 [`driver/engine.py`](../driver/engine.py)（默认 `rules=None` 100% 兼容 v1），全 23 项边界与 100 局压力测试通过（[`tests/test_rules_v2.py`](../tests/test_rules_v2.py)）。
>   - 新增 v2 多番型+攻守 EV 规则基线 [`algo/agents/v2_rule_agent.py`](../algo/agents/v2_rule_agent.py)（`V2ScoreDPAgent` / `V2FastGreedyAgent`），经一轮 LLM 双法医子代理战败解剖 + 6 项处方迭代后，在**样本外 3000 pairs 复式评测**（主动混合对手 `Eval2V2, Eval2PlusV2, V2ScoreDP`）全面碾压旧 `eval2` 与 `Eval2PlusV2`：
>     - **`jinbei_v2`（必报听 + 一包三）**：`V2ScoreDP` vs `Eval2V2` **Δscore = +1.105 [+1.009, +1.201]**（22.6×SE，胜率 31.5% vs 21.5%，点炮 11.2% vs 21.4%）；vs `Eval2PlusV2` **+0.362 [+0.276, +0.448]**；`V2Greedy`（0.21 ms 与 `eval2` 同速）vs `Eval2V2` **+1.030 [+0.935, +1.126]**；`V2ScoreDP` vs `V2Greedy` **+0.075 [+0.017, +0.133]**。
>     - **`jinbei_v2_riichi_lite`（自选报听 ×2）**：`V2ScoreDP` vs `Eval2V2` **+1.689 [+1.518, +1.859]**；vs `Eval2PlusV2` **+0.455 [+0.303, +0.607]**。
>     - **`datong_108`（108 张无字）**：`V2ScoreDP` vs `Eval2V2` **+0.867 [+0.774, +0.960]**；vs `Eval2PlusV2` **+0.301 [+0.223, +0.379]**；vs `V2Greedy` **+0.091 [+0.035, +0.148]**。
>     - **4 人池 2000 局（`jinbei_v2`）**：`V2ScoreDP` **+0.484/局**（win 27.5%, di 11.6%）> `V2Greedy` **+0.346/局** > `Eval2PlusV2` **−0.029/局** > `Eval2V2` **−0.801/局**（win 18.1%, di 25.4%）。
>   - **✨ 2026-12-25 ML/NN 三路线 + 多步搜索 + 复式 Self-Play RL 突破（[`algo/ml/`](../algo/ml/__init__.py)，详报见 [`docs/reports/ml-routes-v2.md`](reports/ml-routes-v2.md)）**：
>     - **当前 `jinbei_v2` 最强配置 = `c2ply`（`V2TwoPlySearchAgent(mode='c_2ply', blend_2ply=0.35)`，4.1 ms/步）**：精确活跃摸牌 2-Ply Expectimax + 暗杠/补杠期权，独立样本外 5,200 pairs vs `V2ScoreDP` 达到 **`+0.034 [+0.002, +0.065] ***`**（胜率 `+0.6% ~ +0.8%` 且点炮持平）。
>     - **最强真·全动作 100% 纯神经网络 = `farl`（`SuitIsolatedFullActionNet` 750k 参数 `output/ml_v2/models/full_action/fa_rl_best.pt`，1.9 ms/步，打牌/暗杠/补杠/碰/点杠/报听全程零 C 核心 DP）**：在 Apple M3 `mps` GPU 上 15 分钟完成预训练 + 18 轮全动作 4 头联合复式 Self-Play PPO（相对预训练 **`+0.080 [+0.038, +0.121] ***`**），8,000 pairs 双块复验与 `V2ScoreDP` 统计平局（`-0.010 [-0.052, +0.032]`，领先旧 `eval2` **`+1.01/局`**）；同架构已移植至 `jaxenv/model_flax.py`（`--arch suit_isolated`）。
>     - **轻量出牌纯 NN = `r3rl`（`SuitIsolatedTileNet` 196k 参数 `e2e_rl_v2.pt`，1.15 ms/步）**：经复式 PPO + `c_2ply` ExIt 相对起点提升 **`+0.050 [+0.003, +0.097] ***`**，追平 `V2ScoreDP`（`-0.014`）。
>     - **路线 1（Neuro-Symbolic XGB/GRU）& 路线 2（反事实配对重排）**：`r1xgb`（`+0.010`，点炮 −1.4%）/`r1nn`（`+0.008`）/`r2nn`（`-0.001`，胜率微升）与 `V2ScoreDP` 处于同一实力前沿；Oracle 上界探针证实全知即时读牌天花板为 `+0.415/局`。
>     - **Web UI 对战与调试台**：[`ui/server.py`](../ui/server.py) 已上线，支持全部规则、开发调试模式、上帝视角，以及 `c2ply` / `farl` / `r3e2e` / `r1xgb` / `r1nn` / `r2nn` 在线对战。
>     - **阶段结案与下一步建议（2026-12-25）**：`jinbei_v2` 规则下（必报听、无吃、3 番型），规则（`V2-2Ply` / `V2ScoreDP`）与纯全动作神经网络（`farl`）均已逼近该规则的理论上限（全知作弊读牌上限仅 `+0.415/局`，全动作 PPO 11–18 轮已横盘），**不建议在 `jinbei_v2` + M3 本机继续堆 RL**。下一步高性价比方向：① 切到 **`jinbei_v2_riichi_lite`**（默听博弈）或扩展吃牌/顺位制规则再跑全动作 RL（或上 4×3090 将 `jaxenv/` 升级至 v2 规则配合 `SuitIsolatedTileNetFlax`）；② 升级 Web UI 增加「多 AI 同屏分歧对比 + 多局计分 + 局后失误复盘」。
>   - 详细规范见 [`docs/rules-v2.md`](rules-v2.md)；旧实验代码已归档至 `archive/`。

<details><summary>2026-07-19 规则断代重锚存档（旧 Baseline 时代）</summary>

> **⚠️ 2026-07-19 规则断代**：arena 修复副露和牌/七对子判负后，断代前所有
> benchmark（含本节历史数字）不可与断代后直接比较。断代后重锚结论（duplicate）：
>
> - **旧 best（anchor）= `baseline`**（纯 eval2 贪心，无 NN、无搜索）
>   - Baseline vs BeliefExp 5000p：+2.5% [+1.5,+3.4]
>   - Baseline vs hybridnm:NM:jax_gumbel_iter92 5000p：+2.1% [+0.9,+3.4]
> - **最强 NN 权重 = `output/nn_full_action_best.pt`**，以 `hybridnm`（禁碰杠
>   Hybrid，`HybridNNBeliefNoMeldAgent`）形态部署；顶层实为五和局：
>   Baseline ≈ BeliefExp ≈ NM(old) ≈ Full(old) ≈ NM(distill)
> - 旧 Hybrid（可碰杠形态）在真规则下死刑（vs NM −18.4%）：NN response 头碰牌 +
>   搜索层对压缩副露表示误判 = 僵尸 meta artifact（详见 §4 C5 节）
> - 断代前晋升链（含 1b AZ +2.0%）全部作废，勿再引用断代前数字作强度依据

</details>

断代前最强配置（存档，勿用）：`HybridNNBeliefAgent('Hybrid-FullAction-Gumbel92',
nn_model_path='output/jax_gumbel_iter92.pt', belief_kind='beliefexp',
tenpai_threshold=28, device='cpu')`——断代后用 `hybridnm` 变体替代。

<details><summary>断代前 400 局参考（存档）</summary>

| Agent | win | self | ron | deal-in | draw | Elo |
|---|---|---|---|---|---|---|
| Hybrid-newbest (SoupDist.) | 34.2% | 7.5% | 26.8% | 15.5% | 0.5% | 1629 |
| Hybrid-oldbest | 28.2% | 8.2% | 20.0% | 19.5% | 0.5% | 1519 |
| BeliefExp | 19.2% | 6.0% | 13.2% | 16.0% | 0.5% | 1502 |
| Baseline | 17.8% | 5.8% | 12.0% | 21.0% | 0.5% | 1350 |

</details>

---

## 2. 环境与依赖

当前机器 base 环境即可：
- Python 3.13 + torch 2.12+cu126 + CUDA + 4×RTX3090
- 旧 conda 环境 `mahjong`/`pypy39` 已不存在

```bash
PYTHONPATH=. python3 run_tests.py
PYTHONPATH=. python3 tmp/benchmark_new_models.py 100 4
```

关键依赖：`torch`, `numba`, `numpy`, `cython`。

---

## 3. 常用命令速查

```bash
# 测试
PYTHONPATH=. python3 run_tests.py

# 4 GPU benchmark
bash scripts/benchmark_4gpu.sh 400 4

# 任意 4 agent 同一 pool
SEATS="hybrid:newbest:output/nn_full_action_best.pt:beliefexp,beliefexp,baseline,v3nnpc" \
    PYTHONPATH=. python3 scripts/rl/benchmark_pool.py 400 16

# Duplicate（复式）评测
PYTHONPATH=. python3 scripts/rl/benchmark_duplicate.py \
    --a hybrid:Best:output/nn_full_action_best.pt \
    --b baseline \
    --opponents baseline,beliefexp,hybrid:Base:output/nn_full_action_best.pt \
    --n-seeds 400 --workers 32
```

---

## 4. 项目状态（2026-07-20）——**断代重锚完成：anchor = baseline，顶层五和局**

> 最新判决见最上一节；历史节按时间倒序保留（含断代前存档，数字勿跨断代引用）。

### JAX 复式评测 arena（2026-07-20，多后端第二考场，交付）

- **新增** `jaxenv/duplicate_arena.py` + `scripts/rl/benchmark_duplicate_jax.py` +
  `test_duplicate_arena.py`（独立测试，未入 run_tests），**纯增量、Python 考场零改动**。
- 座位类型：`baseline`(=eval2jax) / `beliefexp`(=beliefjax) / `greedy` /
  `nn:LABEL:PATH`（flax masked argmax，AutoHu 风格：能胡必胡、恒不报听）；
  配对统计公式逐行镜像 Python 版，pkl schema 一致（可复用重算工具）。
- 门禁全过：deal identity 逐 bit；确定性（baseline vs baseline 500/500 ties、
  score-proxy 恰 0）；跨后端 sanity 500 seeds（|Δ|=3.6pp ≤ 4pp，CI 重叠，
  残差来自 beliefjax ~98% parity + 两端同 seed 牌墙不同）；paired 公式与
  Python 自算 10 字段逐位相等。
- 速度：暖缓存 1000 seeds ~29s vs Python ~64s（**~2.2×**，未达 10×——一次性
  XLA trace ~13s + eval2 查表展开编译开销；冷编译 ~2.5min 一次性落盘缓存）。
  适合**同配置反复 A/B**（暖缓存甜区），不适合取代 Python 考场作协议裁决。
- **已知限制**：无 hybridnm 座位（搜索层未移植）——断代后标准三件套只能近似
  （beliefexp 或 NN argmax 顶替），协议级晋升判决仍走 Python 考场。

### used 修复 + pair_coef A/B（2026-07-20，双阴性，结案）——详见 `docs/reports/used-paircoef-ab-0720.md`

- **used 修复（§7.18 后续）**：`beliefexpused`（UsedAwareContext，eval2 真正
  条件化已见牌）1000p duplicate vs Baseline **−2.6% [−5.0,−0.2]**——点炮
  −2.6pp（防守变好）但胜率显著负，「更守但不更强」第四次同构阴性（route-a
  BaseDef / Baseline+ / Eval2Ctx+BD 之后）。**不修复即现状语义，jax 侧无需同步**。
- **pair_coef A/B**：Cython de-facto 1.0 vs config 0.6 = −1.0% [−2.5,+0.5]
  （94.2% 平局）→ 历史不一致**无需修复**，维持 1.0。
- 推论：「Baseline ≈ BeliefExp 因进攻同构（used 被忽略）」的假说被削弱——
  used 通道本身不是强度杠杆，与 god-mode 上界 +1.2% 互洽。
- 附带考古：route-a 的 Eval2Ctx 同样被 Cython 迁移静默回退——used-aware
  eval2 在 Cython 时代从未上过场，本次是其首次功率充分测量。
- 资产：`UsedAwareContext`、`used_aware_eval2` 开关、`eval2(..., pair_coef=)`、
  `beliefexpused`/`baselinepc06` token、Cython↔Python eval2 逐值 parity 测试套件。

### 方向 1b（Gumbel 搜索目标 AZ 闭环）：~~**晋升**~~（**断代后已反转**，存档）

> ⚠️ 本节 +2.0% 晋升证据产生于僵尸 meta（副露判负），真规则下 NM 形态重测
> 反转（NM(jaxg) vs NM(old) −2.8%）。结论与数字仅存档，见下方「C5 meta 翻转」节。

- `jaxenv/` 全管线（JAX 引擎 547k steps/s + Flax 移植 + obs 对齐 + PPO+KL 锚 +
  Gumbel-top-k 1-ply 搜索目标）。β=32 校准（子任务默认 β=8 翻不动 prior）。
- pilot 12M searched decisions / 3.7h：训练健康（agree 0.58→0.65、KL ~0.45、
  流局 <1%）；in-env margin +5.3pp（outcome pilot 同口径 +3.0pp）。
- **晋升链**：1000-pair +1.6% → 5000-pair +2.8% [+1.5,+4.2]（4×SE）→ 独立复跑
  +1.2%（符号一致）；**合并 11000 pairs +2.0% [+1.1,+2.9]**，score-proxy
  +0.054 [+0.023,+0.084]。guardrail 点炮 +2.3pp（<+3pp 线）。
- **新 best：`output/jax_gumbel_iter92.pt`**（arena anchor 已切换，见
  `docs/eval-protocol.md` §2.1）。机制结论：密集搜索目标绕开了 outcome 信号的
  内在 SNR 天花板（方向 2 判词对该形态不成立）。
- **二代（移动锚）收敛判死（07-18）**：in-env +1~2pp 看似正，5000-pair 独立种子
  **−2.9% [−4.2,−1.7]** 显著倒退——自蒸馏回声室，与历史「二代递减」同构。
  AZ 迭代在当前形态下一代收敛；in-env eval 对二代是误导信号，arena paired 才是
  唯一可靠裁决。
- **plan-0718 批次（2-ply 搜索目标 + 对手池，07-18 晚，零晋升）**：
  A（2-ply）+0.9% [−1.7,+3.5]、B（对手池）−0.2% [−2.9,+2.5]，均未过 +1.0% 线。
  一代的 gumbel 改进是「一次性收割」，后续旋钮（更深搜索/多样化/自迭代）全部
  落在噪声带内。详见 `docs/plan-0718.md` §4。
- 详见 `docs/reports/jax-rl-0717.md` 附录。

### eval2 调研 + C1（2026-07-19，结案）——详见 `docs/reports/eval2-alternatives-0719.md`

- **代码考古**：eval2 不是启发式，是手牌效率子问题的**精确 2 步随机 DP**
  （`legacy.py`：eval_naive 精确组合分解 → 两层 draw 期望）。「无法超越」
  是因为一直用带噪近似打精确解的主场；立直系 AI（Suphx/LuckyJ/NAGA）无手工
  eval 是因为立直计分让手工评估组合不可行，不是手工函数弱。
- **C1（更深 DP，1000-pair 功率充分重审）**：depth-2 vs depth-1 = +1.2%
  [−1.0,+3.4] 不显著；同池 BeliefExp ≈ depth-2 档、均远低于 Hybrid。
  **eval2 家族深度饱和，替代方向全灭**；当年 80 局否决在充分功率下成立。
- 剩余强度路线只有 C5（规则/meta 修复：副露判负、报听收益接入）。

### π' 部署（S1）+ NN 叶 A/B（2026-07-19，双证伪）——详见 `docs/reports/gumbel-deploy-0719.md`

- **NN 叶 A/B**：同 V3 骨架只换叶，JAXG 叶 ≤ eval0 叶（×100 平；×300 **−4.6%
  [−7.4,−1.8]** 显著）。「搜索强度=叶值质量」铁律在 JAXG 上依然成立；
  **S4（eval2-free Hybrid）判死**，「NN 叶换 eval2」变体勿再开。
- **S1（GumbelSearchAgent，π' 每步部署）**：pool 400 仅 **0.5%**（纯 prior 对照
  7.2–14.7%）。消融：β=0→8→32 单调恶化；4× 采样更差（偏差非方差）；β=−32 为 0
  （Q 非倒置）。根因=防守通道部署不可用：真实手牌胡牌掩码缺失（均匀 belief
  胡概率恒 0）+ **dealin 头因 JAX 训练从未监督、trunk 漂移已死（输出恒 ≈0.31）**，
  Q 退化为纯进攻 1-ply 重排，覆盖 prior 蒸馏好的防守 → 点炮 27%。
  **「NN+每步轻搜索」象限证伪；Hybrid 仍是强度/简洁最优折中。**
- 复用资产：`algo/agents/gumbel_search_agent.py`（accounting 已修，可作 belief
  类 agent 模板）+ `gumbel:` token；平台 accounting 五条规则（被 claim 牌不广播
  'put' 等）见报告 §3 / AGENTS.md §7.15–7.17。

### arena `is_succ` quirk 量化与修复（2026-07-19，**已修**）

- 量化：120 局 / 27,962 次和牌判定：漏判 64 起（0.229%），全部为有副露手牌
  物理成和判负；七对子 0 起。副露判负是 arena「无人敢碰」元游戏的规则级成因。
- **修复（C5）**：`Agent.add`/`respond_hu`/`AutoHuPPOAgent`/`GumbelSearchAgent`
  改用 `algo.eval.v2.is_win_with_melds`（副露计面子 + 七对），与 jaxenv/真实
  规则（`docs/rules.md`「四个组合加一对将」）对齐。验证：单测 6/6、全测试套件绿、
  探针漏判归零（`tmp/is_succ_quirk_probe.py`）。
- **规则断代**：修复后所有 benchmark 与修复前不可直接比较（meta 偏移）；
  修复后首批数字见 `output/pool400_rules_fix.log`。报听收益未接入
  （`docs/rules.md` 的报听机制只有锁手，无计分收益——C5 的「报听接入」一项
  无规则依据，不做）。

### C5 meta 翻转与 HybridNM 处方（2026-07-19，断代重锚）

- **meta 翻转（pool 400 同座位前后）**：BeliefExp 27.3→**35.0**、Baseline
  26.5→**34.5**、Gumbel 0.5→15.2、**Hybrid-JAXG 43.8→10.8**。
- **机制**（64 局 record_log）：Hybrid 的 NN response 头（jaxenv 副露可胡环境
  训练）碰/杠 0.97 次/局，但 BeliefExp 搜索层用 `full_hand()`（副露只记 1 张）
  评估副露手牌 → 副露局 0 胜、点炮 26.8%。旧 meta 这些是僵尸局无成本（且
  僵尸对手是残局养料）——**arena 霸权有相当成分是僵尸 meta artifact**。
- **处方**：`hybridnm`（禁碰杠 Hybrid，`algo/agents/hybrid_nn_belief_nomeld_agent.py`）
  pool 29.8%/点炮 12.2%（全场最佳防守）。token：`hybridnm:LABEL:PATH`。
- **重锚（终局判决，duplicate）**：
  | 对局 | pairs | paired diff | 判定 |
  |---|---|---|---|
  | Baseline vs BeliefExp | 5000 | **+2.5% [+1.5,+3.4]** | Baseline 显著 |
  | Baseline vs NM(jaxg) | 5000 | **+2.1% [+0.9,+3.4]** | Baseline 显著（1000p +3.3% 符号一致）|
  | NM(jaxg) vs NM(old best) | 1000 | **−2.8% [−5.4,−0.2]** | **1b AZ 晋升反转**，old soup 更强 |
  | NM vs 旧 Hybrid | 1000 | +18.4% [+16.0,+20.8] | 旧形态死刑 |
  | NM vs BeliefExp / Baseline | 1000 | −1.7% / −3.3% | 见上两行 5000p 终裁 |
- **新强度序（真规则，断代后）**：**Baseline > BeliefExp > NM(old best) >
  NM(jaxg) ≫ Hybrid（旧形态）**。**新 anchor = baseline**（纯 eval2 贪心）；
  最强 NN 权重 = `output/nn_full_action_best.pt`（`hybridnm` 形态部署）；
  三件套 `hybrid:Base` → `hybridnm:Base`（eval-protocol §2.1 已更新）。
- **项目叙事级教训**：1b AZ 闭环的 +2.0% 晋升（11000 pairs）产生在僵尸 meta，
  真规则下反转——断代前所有晋升证据（含 NN 谱系内部排序）都需以 NM 形态重测
  才可信；jaxenv 训练环规则本就正确（副露可胡），错的是 arena 裁判与
  Hybrid 的搜索层副露表示。

### gen4（eval2 对手池 AZ）+ beliefjax 管线（2026-07-20，全部结案）

- **移植基建（可复用）**：`jaxenv/eval2jax.py`（arena Baseline 完整移植，eval0
  6000/6000 逐值 parity）、`jaxenv/beliefjax.py`（BeliefExpectimaxAgent 移植，
  2186 快照 top-1 98.03%/danger 1e-9）、对手池 `OPP_EVAL2/OPP_BELIEF`、
  3M belief 标签数据（`output/belief_labels_shard_*.npz`，12.6k rows/s）。
- **gen4**：gen1 配方（固定锚、gumbel k8/D2/β32、from old-best）+ 对手池
  CUR0.4/BC0.2/GREEDY0.1/EVAL2 0.3，92 iters/12.1M decisions/3.3h。in-env 形态
  健康（vs_eval2 每席位 +13~20pp）。**arena 裁决（1000p duplicate vs NM(old)）：
  −1.5% [−3.6,+0.6]，不晋升**。pkl：`output/dup_g4_vs_old_1000.pkl`。
- **AZ 谱系终审**：gen2 移动锚 −2.9%、gen3 固定锚 2×算力 −1.6%（真规则重审）、
  gen4 eval2 对手池 −1.5%——锚型/算力/**对手分布**三个假说全部证伪，
  AZ 闭环对 arena 的增益为零，谱系彻底收官。old soup 网仍是 NN 冠军。
- **P2（BeliefExp 防守知识蒸馏）**：danger 头重训成功（tau 0.156→0.565，
  旧头死亡量化：排序 3.6×差、防守命中率 45.8% vs 80.3%）；
  但 Gumbel+新 danger 头 pool 4.5% 依然垫底（**S1 双根因盖棺**：防守通道
  + 进攻重排都断，π' 部署永久关闭）；BeliefExp 蒸馏网 NM vs Baseline
  −0.3% [−2.1,+1.5] 平局。
- **顶层均衡（终局）**：Baseline ≈ BeliefExp ≈ NM(old) ≈ Full(old) ≈ NM(distill)
  **五和局**；anchor=baseline。防守知识可蒸馏，但不改变均衡。
- **平台级发现（本次）**：BeliefExp 的 eval2 实为「空 Context」（Cython 快路径
  静默忽略 used，AGENTS §7.18）；Cython eval0 实际 pair_coef=1.0 ≠ config 0.6。

### 断代后重建：①谱系重排 ②完全体修复（2026-07-19，均结案）

- **① NM(old) 位置**：vs Baseline **+0.0%**（48-48 平局）、vs BeliefExp **+0.0%**
  （51-51 平局）——顶层是**四和局：Baseline ≈ BeliefExp ≈ NM(old) ≈ Full(old)**，
  Baseline 凭 5000p 胜 BeliefExp/NM(jaxg) 保持 anchor。
- **② 完全体修复**（HybridNNBeliefAgent 原地修复）：
  a. `melds` 三重复制 quirk（§7.13 本尊：共享列表被追加 3 次）→ 只追加一次，
     副露表示与和牌裁判 n_melds 归一；
  b. BeliefExp 搜索层用「闭手 + 副露×3」合成标准 13 张喂 eval0/eval2
     （副露计为已完成面子，expectimax 零改动）。
  判决（1000p duplicate）：Full(old) vs Baseline **−0.1%**（135-136 平局）、
  vs NM(old) +0.3% n.s.——**修复正确必要但无增量**（副露速度收益与点炮成本
  19.2%↔13.2% 恰好抵消）。pool +7.3pp 又是非配对错觉。
- **gen3 真规则重审**（NM 形态，权重复用不重训）：vs NM(old) **−1.6% [−3.9,+0.7]**
  ——AZ 谱系确认不超 old soup 网；其问题不是规则而是**对手分布**
  （环内只有自己克隆，无 eval2 系对手），与 M2 同课。④（1b 公平复审）就此结案。
- **③ 数据重生成需求降级**：BC 教师数据来自从不副露的 eval2 系 agent 自对弈，
  僵尸 bug 几乎未触及（无副露则裁判正确）——**BC 数据基本干净**；
  受污染的是会碰牌的 NN 系自对弈数据（V3-NN/PPO self-play）。
- 剩余未试的实质选项：jaxenv 训练环加入 eval2 系对手（greedy 镜像）修对手分布
  （M2' 思路）；或接受顶层四和局收敛。

### Gumbel gen3（2026-07-19，**不晋升**——固定锚 AZ 迭代到头）

- gen1 配方复刻：固定 KL 锚 0.2，init=`jax_gumbel_pilot/iter92.msgpack`，
  k=8/D=2/β=32，184 iters = **24.1M decisions / 6.3h**（gen1 的 2 倍算力），seed 20。
- 训练健康（agree 0.61、KL 0.09 锚定、流局 <1%）；in-env 末段温和正
  （final 1v3 每席位 +1.4pp / 3v1 +0.7pp）——再次印证 in-env 不可作裁决依据。
- **arena 筛查（1000-pair duplicate vs iter92 best）：−2.4% [−5.0,+0.2]**，
  中心负侧 → 按协议不晋升、不进 5000-pair。
  pkl：`output/duplicate_g3_vs_jaxg_1000.pkl`；权重 `output/jax_gumbel_gen3_iter184.pt`（保留）。
- **结论**：1b 的 +2.0% 是「换目标形态」（outcome→搜索蒸馏）的一次性收益，
  不是可重复的迭代杠杆；固定锚 AZ 自迭代在 gen1 即达定点。gen2（移动锚 −2.9%）
  与 gen3（固定锚 2× 算力 −2.4% 噪声）共同判死 AZ 迭代路线。
  强度路线的剩余选项见 `docs/reports/gumbel-deploy-0719.md` 与本文件 §4 各判词。

### From-scratch 优雅管线（plan-scratch-0718，2026-07-19，M1 过 / M2 败）

- **M1（通过）**：随机初始化 + gumbel 搜索目标 + NPG 移动锚 + draw −0.25，
  12M 决策从零学会牌效+防守（流局率 97.9%→1.8%，vs shanten-greedy 37.9%）。
  冷启动可行性论证（精确声明/自摸真值从第一步免费）成立。
- **M2（失败）**：50M 续训后 in-env vs greedy 50.8%，但 arena pool 400 仅
  **2.5% 胜率 / 30.2% 点炮**（vs 3×Baseline/3×BeliefExp 各 4.8%）。
  根因：训练分布不含 eval2 系对手 + 报听特征 OOD（训练恒否、arena 报听常见）。
  **in-env 强度 ≠ arena 强度**第二次实证。M2'（修分布再战）列为可选，见
  `docs/plan-scratch-0718.md` §5。

### 方向 0/2（god-mode 上界 + PTIE critic，2026-07-17 下午，双关闭）

- **方向 0**：完美隐藏手牌信息（精确剩余分布 + 精确点炮规避）在 BeliefExp 结构内
  仅值 **+1.2% [+0.3,+2.1]** 胜率（2000 pairs）；god-mode BeliefExp 仍比 best 低
  7.5pp——信息通道已榨干，剩余空间不在「知道更多」。
- **方向 2**：完美信息 critic（PTIE）val corr 0.2525 ≈ v1 的 0.231——**信用分配
  SNR 根因 = 游戏内在随机性（未来牌山），非隐藏信息**；确认性 AWBC +0.3%
  [−0.8,+1.4] 未过线，关闭。
- 详见 `docs/reports/godmode-ptie-0717.md`。方向 1（JAX 引擎 + KL 锚 PPO）按
  证据门执行中，见 `docs/reports/web-research-directions-0717.md` §5。

### 方向 1（JAX 引擎 + KL 锚 PPO，2026-07-17 晚，已关闭：不晋升）

- `jaxenv/` 管线交付：JAX 晋北引擎（**547k steps/s**@batch4096 单 3090 ≈ Python
  自对弈 68×；is_win/shanten 各 100k 例 0 失配、场景 9/9、不变量 260 局、
  分布对比容差内）、Flax 移植（全 head 对齐 <1e-4）、obs 对齐（1200 状态
  <1e-6）、PPO+KL 锚脚本（Mahjax 配方）。
- pilot（49.8M decisions，2.16h）**全程无坍缩**（KL 0.038、流局 ~1%）——
  项目史上首个稳定在线 RL；in-env margin vs 纯 NN ref +3pp（plateau）。
- **arena 裁决**：1000-pair 筛查 +1.2% 过线 → 5000-pair 独立种子确认
  **+0.2% [−0.5,+0.9]**，winner's curse（协议第三次实战拦截），**不晋升，关闭**。
- 归因：PPO 改进的状态类与搜索层高度重叠，不穿透部署结构；与方向 0/2 共同
  构成「在位者近可达上界」完整证据链。`jaxenv/` 留存为基础设施。
- 详见 `docs/reports/jax-rl-0717.md`。

### 方向 E（RL/NN/bootstrap 冲刺）：15 候选零晋升，证据定级判死

- 一晚上按 eval-protocol 筛查 **15 个候选**（1000-pair duplicate arena 各一次），
  无一达到 +1.0% 预登记线：弃牌 AWBC×3、响应头 AWR×2、tenpai 阈值×5、
  成对 rollout 标签×4、tenpai 死代码修复×1。两个「少碰」候选显著为负。
- **新增铁证**：12,000 状态 god-mode 成对 rollout（同牌山洗牌，Hybrid 续打）
  测得碰的配对因果效应 mean Δ=+0.117——响应头的高碰 take 率是对的；
  此前 AWR 的「碰 advantage 为负」是选择偏差混杂。outcome 级 RL 与
  配对因果标签 RL 均无法改进当前 best：信用分配 SNR + 特征不可分 + 在位者近最优。
- 剩余未证伪方向：~~特征扩容~~（2026-07-17 探针判死：belief 特征对坏碰可分性
  AUC 仅 0.638，<0.75 门槛，`scripts/rl/belief_feature_probe.py`）；
  只剩引擎接入真实计分后的报听类结论重估（产品向）。
- 详见 `docs/reports/selfplay-bootstrap-0717.md`（含全部候选登记与资产清单）。

### 方向 0：评测校准（完成，结论重大）

- **fable-5 的「duplicate 下 Baseline 强于 best」是 benchmark bug**（同名前缀匹配误计），
  非事实。重算全部历史 pkl：**Hybrid-Best − Baseline = +9.4% [+8.0,+10.9]（5000 pairs）、
  − BeliefExp = +10.4% [+9.0,+11.8]**，best 链条有效。
- soup→蒸馏最后一环证伪：NewBest − OldBest = +0.2% [−0.5,+0.9]（5000 pairs），同强。
- **晋升/放弃决策一律按 `docs/eval-protocol.md`**（5000-pair duplicate arena、paired win
  diff CI 不含 0 + 独立种子复跑、score-proxy 辅指标；Elo 不作依据）。
- 详见 `docs/reports/duplicate-reanalysis-0716.md`。

### 方向 A/B：终盘精确求解 + 待牌分布（已判死，证据链完整）

- hybridend（Hybrid 接 exact solver 搜索层）vs hybrid：5000 pairs 统计无差异（99.9% ties）。
- **oracle gate（完美待牌上界）：2000 pairs −0.1%，仅 1 局差异**——信息完美也无增量，
  待牌预测质量不是瓶颈，方向 B 前提不成立。
- 机制分析：exact solver 触发 ~0.16 次/agent-game，BeliefExp 首选落入真实待牌集合
  仅 1/120 agent-games——**对已报听者的防守 BeliefExp 已接近最优**。
- 误差分解（200 局 event_log）：**82% 点炮送给默听（未报听）玩家**；
  BeliefExp 对已报听者 0 失误。防守前沿在**中盘默听检测**（方向 D 接手）。
- 详见 `docs/reports/endgame-solver-ab-0716.md`。

### 方向 C/D：探索收尾（2026-07-16）

- **C（外部数据）判死**：公开牌谱仅天凤（日麻）/MCR 自对弈，无晋北同规则数据，
  跨规则迁移目标函数冲突。
- **D（默听检测 + 序列特征）**：离线检测已解决（GRU 序列编码 + 混合池数据，
  silent AUC 0.919，seq 稳定优于纯计数特征 +0.09~0.18），但在线接入经
  `_danger_signal` + wait-danger 不转化为胜率：唯一 1000-pair 筛查命中
  （+1.0%）在 5000-pair 独立种子复跑中消失（+0.1% [−0.4,+0.5]），
  阈值趋势非单调。**协议的多重比较防护首次实战拦截 winner's curse**。
  方向关闭，详见 `docs/reports/silent-tenpai-d-0716.md`。
- 「教师更强则 trace 蒸馏」：A/B/D 均未产出更强教师，跳过。

### 此前状态（2026-07-08，暂停时记录）

已验证成功：NN + BeliefExp Hybrid（当前最强框架）；Model Soup + 蒸馏回单一模型。
已验证失败：Path A（nnpolicy MC rollout value labels）、Path B（exact depth-2 search
distillation）、Cython 化 eval2/expectimax（提速 6.8× 但 teacher 不强）、exact endgame
defensive head（standalone 弱，val MSE 0.054 但 100 局仅 11% win）。

详细历史记录、所有实验数据与产物见 `docs/reports/project_history.md`。

---

## 5. 文档索引

| 文件 | 内容 |
|---|---|
| `docs/handoff.md` | 本文件：当前状态与快速入口 |
| `docs/reports/project_history.md` | 按时间线的完整实验日志 |
| `docs/reports/search_distillation_report.md` | Path A/B 详细结果 |
| `docs/reports/rl-ppo-report.md` | PPO 端到端 RL 实验报告 |
| `docs/reports/ablation_report.md` | Hybrid-FullAction 减法消融 |
| `docs/reports/future_directions_analysis.md` | 未来方向分析 |
| `docs/reports/gumbel-deploy-0719.md` | π' 部署（S1）+ NN 叶 A/B 双证伪；平台 accounting 规则 |
| `docs/expectimax-todos.md` | ExpectiMax 相关 TODO |
| `docs/rules.md` | 晋北麻将规则 |
| `AGENTS.md` | Agent 工作守则与项目约定 |

---

## 6. 已 push 的数据与 Checkpoint

以下文件已加入 git（模型权重 `.pt`/`.npz` 默认被 `.gitignore` 忽略，config json 被跟踪）：

| 文件 | 说明 |
|---|---|
| `output/nn_model_config.json` | policy net 配置 |
| `output/nn_value_model_mc_config.json` | value net 配置 |
| `output/nn_full_action_best_config.json` | 当前 best 配置 |

模型权重与数据文件较大，未入 git，详见 `docs/reports/project_history.md` §2。
