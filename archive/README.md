# Archive（历史实验归档）

本目录保存 2026-07 规则断代（副露和牌修复）与架构演进前后的历史实验代码，便于追溯与复现，但**不再属于主线依赖**：

- `archive/agents/`：35 个历史实验 agent（早期 MCTS、ExpectiMax 变体、旧版防守/待牌头实验、Gumbel 部署等）。
- `archive/scripts/`：54 个早期 MC rollout / TD(λ) / 调参 / 4-GPU 批处理脚本。
- `archive/scripts/rl/`：76 个已结案的 RL / BC / DPO / KTO / 自对弈 bootstrap / 探针脚本。
- `archive/tests/`：已废弃的 `test_shanten_ukeire.py`（依赖已移除符号）。
- `archive/tmp/`：早期本地临时 benchmark 脚本（被 `.gitignore` 忽略）。

主线保留的核心模块见根目录 `README.md` 与 `docs/handoff.md`。
`output/` 下的历史权重与日志原样保留，未做任何删除。
