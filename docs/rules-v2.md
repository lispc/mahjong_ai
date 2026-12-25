# 晋北麻将·极简平衡版（v2 规则规范与多规则扩展架构）

> **定位**：本项目 v2 世代对局引擎（`driver/engine.py` 与 `jaxenv/`）的**唯一事实来源（Single Source of Truth）**。
> 任何实现（Python 引擎、JAX 环境、Agent 合法动作判定、评测脚本）均须与本文档逐条一致，并通过双后端逐态一致性测试（parity test）。
>
> **设计原则**：
> 1. **规则无歧义**：所有边界情况（天胡、抢杠胡、虚听/空听、宣言牌被胡、暗杠可见性、高点法）均给出确定性裁决。
> 2. **严格零和**：单局四家净得分总和恒为 `0`，无庄家连庄/外部抽水，适配复式评测（duplicate）与博弈均衡训练。
> 3. **多规则可扩展**：通过数据驱动的 `RuleConfig` + 轻量可插拔组件（`rules/`），同时兼容旧版 `jinbei_v1`、新版 `jinbei_v2` / `jinbei_v2_riichi_lite` / `datong_108`，并为四川/广东/日麻等规则预留无侵入扩展点。

---

## 1. 牌组、牌山与开局

### 1.1 牌组编码（`standard_136`）

共 **136 张**（34 种 × 4 张），无花牌、无百搭：

| 类别 | 牌种 | 数量 | Python 引擎 ID（`tile.py`） | 内部索引（`0..33`） |
|---|---|---:|---|---|
| 万子（数牌） | 一万 ~ 九万 | 36 | `1..9` | `0..8` |
| 条子（数牌） | 一条 ~ 九条 | 36 | `11..19` | `9..17` |
| 筒子（数牌） | 一筒 ~ 九筒 | 36 | `21..29` | `18..26` |
| 字牌（无风圈/场风区分） | 东、西、南、北、中、白、发 | 28 | `31..37`（按 `tile.py` 定义） | `27..33` |

> 注：v2 无场风、自风、三元牌独立加番，字牌 7 种地位完全等价；索引顺序与 `tile.py` / `jaxenv/rules.py` 保持一致。

### 1.2 座位、发牌与牌山

- **4 名玩家**：座位 `0, 1, 2, 3`，逆时针轮转（座位 `p` 的下家为 `(p + 1) % 4`）。
- **单局制（无庄家加倍、无连庄）**：座位 0 仅为起手先手（首轮多摸 1 张），多局评测中由座位轮换或复式镜像消除先手偏差。
- **洗牌与发牌**：
  - 牌山 `wall[0..135]` 洗匀后，依次给座位 `0, 1, 2, 3` 各发 13 张（消耗 `wall[0..51]`）。
  - 牌山双指针：`wall_head = 52`（正向摸牌递增），`wall_tail = 135`（杠后尾部补牌递减）。
  - 剩余牌山张数：`W = max(0, wall_tail - wall_head + 1)`。发牌后 `W = 84`；座位 0 摸第 1 张（`wall[52]`）后 `W = 83`。
- **无王牌 / 无留墩**：`dead_wall_size = 0`，牌山可摸至最后一张（`W == 0`）。
- **无四杠流局**：全桌杠牌总数无上限（仅受各家最多 4 副露及 `W > 0` 约束）。

---

## 2. 回合状态机与动作规则

### 2.1 回合流程总览

```text
                    ┌──────────────────────────────────────────────┐
                    ▼                                              │
  [摸牌阶段] ──(W==0)──► 流局结算 (DRAW)                            │
      │ (head正常摸 / tail杠后补牌)                                 │
      ▼                                                            │
  [自摸判定] ──(满足和牌条件 & auto_tsumo)──► 自摸结算 (WIN_SELF)    │
      │ 否                                                         │
      ▼                                                            │
  [出牌阶段 PHASE_DISCARD]                                         │
      ├─ (已锁手 locked[p]) ──► 强制打出刚摸的牌 drawn              │
      ├─ (未锁手 & 摸牌后 & W>0) 可选：                             │
      │     ├─ 暗杠(t) ──► 记暗杠分 ──► 尾部补牌 (is_rinshan=True) ─┘
      │     └─ 补杠(t) ──► [抢杠胡检测]                             │
      │                     ├─ 有人胡(截胡) ──► 补杠作废, 抢杠结算  │
      │                     └─ 无人胡 ──► 记补杠分 ──► 尾部补牌 ────┘
      └─ 打出一张闭手牌 d (is_rinshan 重置为 False)                 │
            │                                                      │
            ▼                                                      │
  [报听阶段 PHASE_TENPAI] (若 !locked[p] 且存在合法听口)            │
      ├─ 报听 YES ──► pending_tenpai = True (尚未写 locked)         │
      └─ 报听 NO  ──► pending_tenpai = False                        │
            │                                                      │
            ▼                                                      │
  [声明阶段 PHASE_CLAIM] (牌 d 明打公开，优先级: 胡 > 点杠 > 碰)    │
      ├─ 1. 有人胡 (逆时针截胡, auto_ron) ──► 宣言牌报听失败, 结算  │
      ├─ (以下均先提交 pending_tenpai -> locked[p] = True)          │
      ├─ 2. 有人点杠 (未锁手 & W>0) ──► 记点杠分 ──► 杠家尾部补牌 ──┘
      ├─ 3. 有人碰   (未锁手)       ──► 碰家进入 PHASE_DISCARD(不摸牌)
      └─ 4. 全 Pass  ──► d 入弃牌堆 ──► 下家 (p+1)%4 正常摸牌 ──────┘
```

### 2.2 吃 / 碰 / 杠（副露规则）

| 动作 | 许可 | 触发条件 | 牌张变化 | 后续行动 |
|---|---|---|---|---|
| **吃（Chi）** | **禁止** | — | — | — |
| **碰（Peng）** | 允许 | 未锁手；他人弃牌 `d`；闭手至少 2 张 `d` | 闭手移除 2 张 `d`，形成公开副露 `PENG(d)`（记 3 张） | 轮到碰家**不摸牌直接出牌**（不可在本巡紧接暗杠/补杠） |
| **点杠（Daiminkan）** | 允许 | 未锁手；他人弃牌 `d`；闭手 3 张 `d`；**`W > 0`** | 闭手移除 3 张 `d`，形成公开副露 `DAIMINKAN(d, from=弃牌者)`（记 4 张） | 立即记录点杠分；杠家从牌山**尾部补 1 张**（`is_rinshan=True`） |
| **补杠（Buhang）** | 允许 | 未锁手；本回合经摸牌/补牌进入出牌阶段；已有公开 `PENG(t)` 且闭手含 1 张 `t`（允许延后补杠，不限刚摸之牌）；**`W > 0`** | 先接受**抢杠胡**检测；无人胡则从闭手移除 1 张 `t`，`PENG(t)` 升级为 `BUHANG(t)`（副露组数不变，记 4 张） | 若未被抢杠，记录补杠分并从牌山**尾部补 1 张**（`is_rinshan=True`） |
| **暗杠（Ankan）** | 允许 | 未锁手；本回合经摸牌/补牌进入出牌阶段；闭手有 4 张 `t`（不限刚摸之牌）；**`W > 0`** | 闭手移除 4 张 `t`，形成暗杠副露 `ANKAN(t)`（记 4 张）；**不可被抢杠胡** | 立即记录暗杠分；杠家从牌山**尾部补 1 张**（`is_rinshan=True`） |

**补充约定**：
1. **牌山耗尽禁杠**：`W == 0` 时，点杠、补杠、暗杠**全部禁止**。由此保证所有合法杠牌的尾部补牌必然成功，永不会在补牌处发生流局。
2. **连续杠（杠上杠）**：补牌后若未自摸且仍满足 `W > 0`，可继续声明暗杠或补杠，`is_rinshan` 保持 `True`；若最终在补牌上自摸，杠上开花仅计一次（`×2`，不叠加）。
3. **暗杠可见性（隐藏牌种）**：暗杠发生时，其他玩家仅获知「玩家 `p` 完成 1 次暗杠」（即 `p` 的副露数 +1、暗杠计数 +1、牌山尾少 1 张、暗杠分已结算），**不可见暗杠的具体牌种 `t`**，直至终局摊牌计番（或仅对 `p` 本人可见）。
4. **碰后不可紧接自杠**：碰牌后 `drawn = -1`，该出牌步骤禁止暗杠与补杠（`allow_self_gang_after_peng = False`），必须先出一张牌，下一轮摸牌后方可延后暗杠/补杠。

### 2.3 抢杠胡（Chankan）

- **仅允许抢补杠**：当玩家 `p` 声明补杠 `t` 时，在补杠生效前，按逆时针顺序（`offset = 1, 2, 3`）检测其他玩家能否以 `t` 和牌。
- **不允许抢暗杠**（`allow_chankan_ankan = False`）。
- **抢杠成功裁决**：
  1. 按**截胡**规则，逆时针最近的可和牌玩家胜出（`win_type = RON`，`is_chankan = True`，`auto_ron = True` 必胡）；
  2. 该次补杠**立即作废**（不计补杠分，副露仍维持 `PENG(t)`，牌 `t` 归入和牌者手牌计番）；
  3. 补杠者 `p` 作为放炮者（`dealer = p`），按其报听状态结算点炮（v2 默认报听后禁杠，故 `p` 必为未报听，触发一包三 `-3F`）；
  4. v2 默认抢杠胡**不另加番**（`yaku_chankan_mult = 1`），正常按和牌手牌计番。

---

## 3. 报听（Tenpai）与锁手规则

### 3.1 报听模式开关：`mandatory_tenpai`

| 模式 | `mandatory_tenpai` | `tenpai_win_mult` | 未报听能否胡 | 已报听胡牌番数 |
|---|---:|---:|---|---|
| **Option A：`jinbei_v2`（默认）** | `True` | `1` | **不能**（天胡与杠上开花除外，见 §3.4） | 正常 `F` |
| **Option B：`jinbei_v2_riichi_lite`** | `False` | `2` | **可以**（默听胡） | 额外 **`×2`** |

### 3.2 合法听牌判定（允许副露后报听、禁虚听、允许空听）

玩家 `p` 在未锁手（`!locked[p]`）且打出一张牌 `d` 后，满足以下全部条件时获得报听机会（`PHASE_TENPAI`，可选报听或不报听）：

1. **允许副露后报听**：`n_melds[p] ∈ {0, 1, 2, 3, 4}` 均可报听（`tenpai_after_meld = True`）。
2. **禁止虚听（至少存在 1 张合法待牌）**：记弃牌 `d` 后玩家 `p` 自身持有各牌总张数为：
   $$\text{own\_total}_p[t] = \text{closed\_hand}_p[t] + \text{own\_meld\_counts}_p[t]$$
   （其中 `own_meld_counts` 包含 `p` 自己的碰=3、点杠=4、补杠=4、暗杠=4，**不含**弃牌堆）。
   必须存在至少一种牌组内合法牌种 `t`，同时满足：
   - $\text{own\_total}_p[t] < 4$；且
   - 将 `t` 加入 `p` 闭手后构成合法和牌型（`is_win_with_melds(closed_hand_p + [t], n_melds[p]) == True`）。
3. **允许空听**：只要满足上述 `own_total_p[t] < 4`，即使剩余张数已全部出现在场上弃牌或他家副露中（牌山与他家手中 0 张），仍允许报听。

> 示例：闭手 `1m 1m 1m 1m` + 3 组副露，仅数学待牌 `1m` 且 `own_total[1m] = 4` → **虚听，禁止报听**；闭手 `1m 1m 1m` + 3 组副露并刚把第 4 张 `1m` 打出作为宣言牌，此时 `own_total[1m] = 3 < 4` → **空听，允许报听**。

### 3.3 宣言牌、锁手与宣言失败

- **明打宣言牌**：报听时打出的牌 `d` 公开明打，与其他弃牌一样接受 胡 / 点杠 / 碰 声明（对手在决定是否碰/杠时**已知** `p` 声明了报听）。
- **宣言牌被胡 → 报听失败**：若他家在 `d` 上和牌，则 `p` 的报听宣言**作废**（`locked[p]` 保持 `False`），`p` 视作**未报听点炮**（对已报听和牌者触发一包三 `-3F`）。
- **宣言牌被碰 / 点杠 / 全 Pass → 报听成立**：提交 `locked[p] = True`。
- **锁手后行为（`tenpai_gang_mode = "none"`）**：
  - 摸到可和牌张 → 立即自摸（`auto_tsumo = True`）；
  - 摸到非和牌张 → **必须原样打出刚摸的牌**（摸啥打啥）；
  - **禁止碰、点杠、补杠、暗杠**，仍可正常胡他家弃牌或抢补杠。

### 3.4 `mandatory_tenpai = True` 的豁免条款

1. **天胡（`tenhou_bypasses_tenpai = True`）**：座位 0 起手摸第 1 张（`turn == 0` 且 `n_draws == 1`）即成和牌型时，无需报听直接自摸和牌（按正常手牌番型计分，不设额外天胡倍番）。
2. **杠上开花（`rinshan_bypasses_tenpai = True`）**：因报听后严格禁杠（`tenpai_gang_mode = "none"`），且成杠本身不降向听数，为保证杠上开花在 Option A 中可达且保持锁手极简，未报听玩家在杠后补牌（`is_rinshan == True`）恰好成和牌型时，豁免报听限制直接自摸和牌并计杠上开花（`×2`）。
   - *注*：仅当玩家在杠前本身已达 0 向听（如刻意延后报听或天听点杠）时才可能触发；若未来改为 `tenpai_gang_mode = "no_wait_change"`（允许报听后不改听暗杠/补杠），可将本项设为 `False`。

---

## 4. 和牌型、番型与响应裁决

### 4.1 合法和牌型

闭手牌张数须满足 $3(4 - m) + 2$（其中 $m = \text{n\_melds} \in \{0,1,2,3,4\}$），符合以下任一即构成物理和牌：

1. **一般型**：闭手可拆分为 $(4 - m)$ 组面子（同花色连续 3 张数牌顺子，或 3 张相同牌刻子）+ 1 对将牌（2 张相同牌）。
2. **严格七对子**：仅当 $m = 0$（无任何副露，含暗杠）且 14 张闭手恰为 **7 种不同牌种各 2 张**（禁止将 4 张相同牌视为 2 对，即无龙七对）。

### 4.2 番型倍率表（高点法、乘法叠加）

基础平胡倍率 $F_0 = 1$（无任何名目番型亦可和牌）。满足多项番型时**乘法叠加**；存在多种合法拆解时采用**高点法**（取倍率 $F$ 最大者）：

| 番型 | 倍率 | 判定条件 | 可叠加说明 |
|---|---:|---|---|
| **平胡（底和）** | `×1` | 任意合法和牌型 | 基础倍率 |
| **七对子** | `×2` | 严格 7 种不同对子（`n_melds == 0`） | 可叠清一色（`4×`）；与碰碰胡、杠上开花互斥 |
| **碰碰胡** | `×2` | 一般型且全部 4 组面子均为刻子或杠（含碰/点杠/补杠/暗杠，0 顺子） | 可叠清一色、杠上开花；三连刻等二义手牌按高点法计碰碰胡 |
| **清一色** | `×2` | 全部手牌与副露（含暗杠）仅含**单一数牌花色**（全万 / 全条 / 全筒），**零字牌** | 可叠七对子、碰碰胡、杠上开花 |
| **杠上开花** | `×2` | 杠后尾部补牌当巡**自摸**（`win_type == SELF` 且 `is_rinshan == True`） | 可叠碰碰胡、清一色；连续杠仅计 1 次 `×2` |
| **报听胡**（仅 Option B） | `×2` | `mandatory_tenpai == False` 且和牌者 `locked[w] == True` | 乘在总倍率上（Option A 中此项固定为 `×1`） |

**封顶与无递归等价定理**：
- `jinbei_v2` 默认不设人为封顶（`max_multiplier = None`）：自然最大倍率为 **清一色 + 碰碰胡 + 杠上开花 = `8×`**（`jinbei_v2_riichi_lite` 自然上限为 `16×`）。
- 在 v2 番种集下，清一色/杠上开花/报听与拆解无关，七对子与碰碰胡互斥，且闭手存在全刻子拆解当且仅当闭手计数恰为「$(4-m)$ 个 3、1 个 2、其余为 0」——因此 O(34) 无分支判定与完备高点法**严格数学等价**。

### 4.3 截胡与有胡必胡

- **截胡（Head Bump，`head_bump = True`）**：多名玩家同时可胡同一张弃牌（或补杠牌）时，从弃牌者/补杠者起按**逆时针顺序**（`offset = 1 → 2 → 3`）最近者独和，其余玩家不和。
- **有胡必胡（`auto_tsumo = True`, `auto_ron = True`）**：v2 默认不提供「过胡/拒胡」选项——凡满足和牌条件（含天胡、自摸、点炮、抢杠）立即和牌，彻底消除过水与振听状态复杂度。

---

## 5. 严格零和计分体系

所有分值均为**整数**，以基础单位 `base_win_unit = 1` 计；记最终番型总倍率为 $F$（$F \in \{1, 2, 4, 8\}$）。单局四家最终净得分 `scores[0..3]` 恒满足 $\sum_{i=0}^{3} \text{scores}[i] = 0$。

### 5.1 和牌得分（Win Score）

| 情形 | 和牌者 `w` | 放炮者 `d` | 其余各家 | 触发条件（统一公式） |
|---|---:|---:|---:|---|
| **自摸（含天胡/杠开）** | `+3F` | — | 每家 `-1F` | `win_type == SELF` |
| **已报听点炮 / 默听点炮** | `+1F` | `-1F` | `0` | `win_type == RON` 且不满足一包三 |
| **未报听点炮（一包三）** | `+3F` | `-3F` | `0` | `win_type == RON` 且 `yibaosan_enabled` 且 **`locked[w] == True` 且 `locked[d] == False`** |

### 5.2 杠牌得分（Gang Score，荒庄不荒杠）

杠牌在**成杠完成时**（补杠须通过抢杠胡检测后）记入运行中零和账本 `gang_scores[0..3]`，**终局统一结算且不因流局作废**（`gang_survives_draw = True`），也不受和牌倍率 $F$ 影响：

| 杠型 | 杠家 | 支付方 | 零和校验 | 备注 |
|---|---:|---|---|---|
| **点杠（Daiminkan）** | `+3` | 放牌者一家 `-3` | `+3 - 3 = 0` | 与一包三对称：明杠总值 `+3`，放牌者包付 |
| **补杠（Buhang）** | `+3` | 其余三家各 `-1` | `+3 - 1×3 = 0` | 被抢杠胡时**作废（0 分）** |
| **暗杠（Ankan）** | `+6` | 其余三家各 `-2` | `+6 - 2×3 = 0` | 2× 明杠分；不可被抢杠胡 |

> 注：所有分值（`base_win_unit`、`daiminkan_score`、`buhang_score_each`、`ankan_score_each`）均在 `RuleConfig` 中参数化，若首批自对弈统计发现杠分占比偏高，可直接调整配置而无需改引擎代码。

### 5.3 流局结算（Draw）

- **和牌分**：全员 `0`；**杠牌分**：`gang_scores[0..3]` 照常生效（荒庄不荒杠）。
- **查叫（`draw_noten_penalty`，默认 `False`）**：
  - 关闭（`jinbei_v2` 默认）：流局仅结算杠分，`scores = gang_scores`。
  - 开启（可选开关，`draw_noten_pool = 6`）：设听牌人数为 $k$：$k \in \{0,4\} \Rightarrow 0$；$k=1 \Rightarrow +6/-2\times3$；$k=2 \Rightarrow +3\times2/-3\times2$；$k=3 \Rightarrow +2\times3/-6$（严格整数零和）。

### 5.4 单局总得分

$$\text{scores}[i] = \text{win\_score}[i] + \text{gang\_scores}[i] + \text{noten\_score}[i], \quad i \in \{0,1,2,3\}$$

---

## 6. 可扩展多规则架构设计（`rules/`）

为支持长期演进至其他地方麻将或日麻变体，规则系统采用**数据驱动配置 + 轻量可插拔组件**设计，保持纯 Python 零第三方依赖，同时适配 JAX 静态编译零开销。

### 6.1 包结构（`rules/`）

```text
rules/
├── __init__.py     # 导出 RuleConfig, TileSet, RuleSet, get_preset, PRESETS
├── tileset.py      # TileSet 描述符（牌组、长度、34维合法牌掩码、花色切片、构墙）
├── config.py       # 冻结数据类 @dataclass(frozen=True) RuleConfig（可哈希、可 JSON 序列化）
├── yaku.py         # HandContext / YakuResult / YakuEvaluator 协议与注册表（flat, jinbei_v2, ...）
├── scoring.py      # SettlementResult / Scorer 协议与注册表（v1_proxy, jinbei_v2, ...）
└── presets.py      # 内置预设：jinbei_v1, jinbei_v2, jinbei_v2_riichi_lite, datong_108
```

### 6.2 `RuleConfig` 字段定义

```python
from dataclasses import dataclass
from typing import Optional, Tuple

@dataclass(frozen=True)
class RuleConfig:
    name: str = "jinbei_v2"

    # 1. 牌组与牌山
    tile_set: str = "standard_136"          # "standard_136" | "no_honors_108"
    dead_wall_size: int = 0                 # 王牌留墩数（日麻=14）
    forbid_gang_on_empty_wall: bool = True  # W==0 禁一切杠
    max_total_gangs: Optional[int] = None   # None=无四杠流局；日麻=4

    # 2. 动作与副露
    allow_chi: bool = False
    allow_peng: bool = True
    allow_daiminkan: bool = True            # 点杠
    allow_buhang: bool = True               # 补杠
    allow_ankan: bool = True                # 暗杠
    allow_self_gang_after_peng: bool = False
    ankan_hidden: bool = True               # 暗杠牌种对对手隐藏

    # 3. 抢杠胡
    allow_chankan_buhang: bool = True
    allow_chankan_ankan: bool = False

    # 4. 报听与锁手
    enable_tenpai: bool = True
    mandatory_tenpai: bool = True           # True=Option A；False=Option B
    tenpai_after_meld: bool = True          # False=仅门清可报听（v1/日麻）
    forbid_false_tenpai: bool = True        # True=禁虚听（own_total[t]<4）
    tenpai_gang_mode: str = "none"          # "none" | "buhang_only" | "no_wait_change"
    tenpai_win_mult: int = 1                # Option A=1, Option B=2
    tenpai_fail_on_ron: bool = True         # 宣言牌被胡→报听失败
    tenhou_bypasses_tenpai: bool = True     # 天胡免报听
    rinshan_bypasses_tenpai: bool = True    # 杠上开花免报听

    # 5. 和牌与响应
    allow_seven_pairs: bool = True
    strict_seven_pairs: bool = True         # True=7种不同对；False=允许龙七对
    head_bump: bool = True                  # True=截胡；False=一炮多响
    auto_tsumo: bool = True
    auto_ron: bool = True                   # False=可选胡 + 过水/振听
    furiten_mode: str = "none"              # "none" | "same_turn" | "riichi_full"

    # 6. 番型与计分
    yaku_profile: str = "jinbei_v2"         # 注册表 key："flat" | "jinbei_v2" | ...
    scorer_profile: str = "jinbei_v2"       # 注册表 key："v1_proxy" | "jinbei_v2" | ...
    base_win_unit: int = 1
    yaku_seven_pairs_mult: int = 2
    yaku_toitoi_mult: int = 2
    yaku_qingyise_mult: int = 2
    yaku_rinshan_mult: int = 2
    yaku_chankan_mult: int = 1
    max_multiplier: Optional[int] = None
    yibaosan_enabled: bool = True
    daiminkan_score: int = 3
    buhang_score_each: int = 1
    ankan_score_each: int = 2
    gang_survives_draw: bool = True
    draw_noten_penalty: bool = False
    draw_noten_pool: int = 6

    # 7. 扩展生命周期钩子（默认空，供未来特殊规则挂载）
    extra_hooks: Tuple[str, ...] = ()
```

### 6.3 内置预设对比表

| 字段 | `jinbei_v1`（旧兼容） | `jinbei_v2`（默认主规则） | `jinbei_v2_riichi_lite`（Option B） | `datong_108`（108 张无字） |
|---|---|---|---|---|
| `tile_set` | `standard_136` | `standard_136` | `standard_136` | **`no_honors_108`** |
| `forbid_gang_on_empty_wall` | `False` | `True` | `True` | `True` |
| `allow_buhang / allow_ankan` | `False / False` | `True / True` | `True / True` | `True / True` |
| `allow_chankan_buhang` | `False` | `True` | `True` | `True` |
| `mandatory_tenpai` | `False` | **`True`** | **`False`** | `True` |
| `tenpai_after_meld` | `False`（v1 quirk） | `True` | `True` | `True` |
| `forbid_false_tenpai` | `False` | `True` | `True` | `True` |
| `tenpai_win_mult` | `1` | `1` | **`2`** | `1` |
| `tenpai_fail_on_ron` | `False` | `True` | `True` | `True` |
| `auto_ron` | `False`（询问 `CLAIM_HU`） | `True` | `True`（可按需置 `False`） | `True` |
| `yaku_profile` | `flat` | `jinbei_v2` | `jinbei_v2` | `jinbei_v2` |
| `scorer_profile` | `v1_proxy` | `jinbei_v2` | `jinbei_v2` | `jinbei_v2` |
| `yibaosan_enabled` | `False` | `True` | `True` | `True` |
| `gang scores (点/补/暗)` | `0 / 0 / 0` | `3 / 1×3 / 2×3` | `3 / 1×3 / 2×3` | `3 / 1×3 / 2×3` |

### 6.4 未来规则接入点（不重写主循环）

核心引擎循环通过 **4 个极简钩子位点**（默认均为 no-op）支持未来异构麻将家族：

| 钩子位点 | 签名（概念） | 默认行为（v1/v2） | 未来规则示例 |
|---|---|---|---|
| `on_game_start` | `(state, cfg) -> state` | 无操作 | **四川**：开局定缺；**日麻**：翻 1 张宝牌指示牌 |
| `legal_action_filter` | `(state, mask, cfg) -> mask` | 原样返回 | **四川**：有缺门牌必先打缺门；**日麻**：食替禁止、立直振听过滤 |
| `can_win_extra` | `(state, p, hand, cfg) -> bool` | 返回 `True` | **四川**：手牌+副露含 0 张缺门牌；**日麻**：一翻缚り、振听禁荣和 |
| `on_win_resolved` | `(state, winners, cfg) -> (state, done)` | 结算并返回 `done=True` | **四川血战到底**：标记和牌者离场直至 3 家和牌或 `W==0` |

- **广东推倒胡**：零引擎改动 —— 新增预设（`enable_tenpai=False, yaku_chankan_mult=2`）+ 注册广东番型与买马计分器。
- **四川血战到底**：`tile_set="no_honors_108"`、`strict_seven_pairs=False`、`head_bump=False`、`draw_noten_penalty=True` + 挂载 `sichuan_dingque` 与 `sichuan_xuezhan` 钩子。
- **日麻简化版**：`dead_wall_size=14`、`max_total_gangs=4`、`allow_chi=True`（开启 `STAGE_CHI` 与动作槽 `74..76`）、`tenpai_after_meld=False`、`tenpai_gang_mode="no_wait_change"`、`auto_ron=False`、`furiten_mode="riichi_full"` + 挂载 `riichi_dora` 与日麻番型/立直棒计分器。

---

## 7. 双后端映射（Python 引擎 & JAX `jaxenv`）

### 7.1 统一动作空间（向后兼容 v1）

| 动作 ID | 数量 | 含义 | 生效阶段 | 备注 |
|---|---:|---|---|---|
| `0..33` | 34 | `DISCARD(t)` | `PHASE_DISCARD` | 锁手时仅 `drawn` 为合法 |
| `34` | 1 | `PASS` | `PHASE_CLAIM` | 放弃声明 |
| `35` | 1 | `PENG` | `PHASE_CLAIM` | 与 v1 一致 |
| `36` | 1 | `DAIMINKAN`（点杠） | `PHASE_CLAIM` | 与 v1 `A_GANG` 一致 |
| `37` | 1 | `HU`（荣和 / 抢杠） | `PHASE_CLAIM` | `auto_ron=True` 时引擎自动结算，不进入询问 |
| `38` | 1 | `TENPAI_YES` | `PHASE_TENPAI` | 与 v1 一致 |
| `39` | 1 | `TENPAI_NO` | `PHASE_TENPAI` | 与 v1 一致 |
| `40..73` | 34 | `SELF_GANG(t)` | `PHASE_DISCARD` | 同一牌种上暗杠（`hands[p,t]==4`）与补杠（`open_peng(t) & hands[p,t]>=1`）互斥，无歧义 |
| *(预留 `74..76`)* | *(3)* | *`CHI_LOW / MID / HIGH`* | *`PHASE_CLAIM`* | *`allow_chi=True` 时启用* |

### 7.2 JAX（`jaxenv`）与 Python 引擎对齐要点

- **静态 Pytree 注入**：`jaxenv.State` 持有 `cfg: RuleConfig = struct.field(pytree_node=False, default=JINBEI_V2)`，所有规则分支在 XLA trace 期静态折叠（零运行时开销）。
- **108/136 张兼容**：`hands` / `own_meld_counts` / `open_meld_counts` 保持固定 `(4, 34)` + `valid_tile_mask`，无缝复用现有 `5^9/5^7` 查找表。
- **可见性隔离**：`own_meld_counts`（含暗杠，用于禁虚听与终局计番）与 `open_meld_counts` + `n_ankan`（对对手隐藏暗杠牌种）严格分离；`pending_tenpai` 延迟到 `PHASE_CLAIM` 无胡后才提交 `locked`。
- **终局零和奖励**：运行中累计 `gang_scores: int16[4]`，终局统一输出严格零和 `scores = win_scores + gang_scores + noten_scores`。
- **评测主指标升级**：v2 下 `docs/eval-protocol.md` 的主指标从 `paired win diff` 升级为 **复式净分差（`paired score diff`）**，与真实零和博弈目标严格一致。
