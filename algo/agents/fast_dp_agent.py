# -*- coding: utf-8 -*-
"""Fast rule-based agents backed by pure-C lookup & exact DP core (`fast_core`).

Includes:
  - FastEval2Agent: Bit-exact C-accelerated Baseline (eval2), plus clean
    single-variable ablation flags (`use_used`, `deduct_self`, `cap_melds_4`,
    `include_7p`) for forensic benchmarking.
  - FastRaceDPAgent: Clean rule-based New Baseline using true 1-ply
    discard-after-draw survival-win-rate DP (no 15-tile/5-meld hallucination,
    unified general + 7-pairs, exact used-aware waits, 3x opponent ron supply),
    with optional exact-EV peng/gang (`allow_meld`) and lightweight
    survival-weighted defense (`def_weight`).
"""

import agent
from algo.eval import fast_core

_T2I = fast_core.TILE_TO_IDX
_I2T = fast_core.IDX_TO_TILE


class _TrackedAgent(agent.Agent):
    """Base agent with exact visible-tile accounting (discards + melds + wall)."""

    def __init__(self, name, verbose=False):
        super().__init__(name, verbose=verbose)
        self.ruleset = None
        self.used = [0] * 34
        self.opp_discards = {}
        self.opp_meld_counts = {}
        self.tenpai_players = set()
        self.wall_rem = 84
        self._last_self_discard = None
        self._is_locked_self = False
        self._just_penged = False
        self._pending_peng_player = None

    def on_rules(self, ruleset):
        self.ruleset = ruleset

    def init_tiles(self, l):
        super().init_tiles(l)
        self.used = [0] * 34
        if self.ruleset is not None:
            ts = self.ruleset.tileset
            self.wall_rem = max(0, ts.wall_size - 52 - self.ruleset.config.dead_wall_size)
            mask = ts.valid_tile_mask
            for i in range(34):
                if not mask[i]:
                    self.used[i] = 4
        else:
            self.wall_rem = 84
        self.opp_discards = {}
        self.opp_meld_counts = {}
        self.tenpai_players = set()
        self._last_self_discard = None
        self._is_locked_self = False
        self._just_penged = False
        self._pending_peng_player = None

    def add(self, t):
        self.wall_rem = max(0, self.wall_rem - 1)
        if self._is_locked_self:
            self._last_self_discard = t
            self.used[_T2I[t]] += 1
        else:
            self._last_self_discard = None
        return super().add(t)

    def handle_msg(self, msg):
        if msg.type == 'put':
            t = msg.data
            idx = _T2I[t]
            self.used[idx] += 1
            self.opp_discards.setdefault(msg.sender, []).append(t)
            if self._pending_peng_player == msg.sender:
                self._pending_peng_player = None
            else:
                self.wall_rem = max(0, self.wall_rem - 1)
            self._last_self_discard = None
        elif msg.type == 'meld':
            mtype = msg.data['type']
            t = msg.data['tile']
            if mtype == 'peng':
                idx = _T2I[t]
                if msg.sender == self.name:
                    self.used[idx] += 3
                    self._just_penged = True
                    if self._pending_peng_player is None:
                        self.wall_rem = max(0, self.wall_rem - 1)
                else:
                    self.opp_meld_counts[msg.sender] = self.opp_meld_counts.get(msg.sender, 0) + 1
                    if self._last_self_discard == t:
                        self.used[idx] += 2
                    else:
                        self.used[idx] += 3
                        if self._pending_peng_player is None:
                            self.wall_rem = max(0, self.wall_rem - 1)
                self._pending_peng_player = msg.sender
                self._last_self_discard = None
            elif mtype in ('gang', 'daiminkan'):
                idx = _T2I[t]
                if msg.sender == self.name:
                    self.used[idx] += 4
                    if self._pending_peng_player is None:
                        self.wall_rem = max(0, self.wall_rem - 1)
                else:
                    self.opp_meld_counts[msg.sender] = self.opp_meld_counts.get(msg.sender, 0) + 1
                    if self._last_self_discard == t:
                        self.used[idx] += 3
                    else:
                        self.used[idx] += 4
                        if self._pending_peng_player is None:
                            self.wall_rem = max(0, self.wall_rem - 1)
                self._pending_peng_player = None
                self._last_self_discard = None
            elif mtype == 'buhang':
                idx = _T2I[t]
                self.used[idx] += 1
                if msg.sender != self.name:
                    self.wall_rem = max(0, self.wall_rem - 1)
                self._pending_peng_player = None
                self._last_self_discard = None
            elif mtype == 'ankan':
                if msg.sender == self.name:
                    if t is not None:
                        self.used[_T2I[t]] += 4
                else:
                    self.opp_meld_counts[msg.sender] = self.opp_meld_counts.get(msg.sender, 0) + 1
                    if t is not None:
                        self.used[_T2I[t]] += 4
                    self.wall_rem = max(0, self.wall_rem - 1)
                self._pending_peng_player = None
                self._last_self_discard = None
        elif msg.type == 'tenpai':
            self.tenpai_players.add(msg.sender)
            if msg.sender == self.name:
                self._is_locked_self = True
        return super().handle_msg(msg)

    def _record_self_discard(self, tile_val):
        self.cur.remove(tile_val)
        self.used[_T2I[tile_val]] += 1
        self._last_self_discard = tile_val
        self._just_penged = False
        if self._pending_peng_player == self.name:
            self._pending_peng_player = None

    def _used_c34(self):
        arr = fast_core._CInt34()
        u = self.used
        for i in range(34):
            arr[i] = u[i]
        return arr

    def _cur_c34(self):
        return fast_core.tiles_to_c34(self.cur)


class FastEval2Agent(_TrackedAgent):
    """C-accelerated bit-exact Baseline (eval2) + single-variable forensic switches."""

    def __init__(self, name='FastEval2', pair_coef=1.0,
                 use_used=False, deduct_self=False,
                 cap_melds_4=False, include_7p=False,
                 auto_tenpai=False, verbose=False):
        super().__init__(name, verbose=verbose)
        self.pair_coef = pair_coef
        self.use_used = use_used
        self.deduct_self = deduct_self
        self.cap_melds_4 = cap_melds_4
        self.include_7p = include_7p
        self.auto_tenpai = auto_tenpai

    def declare_tenpai(self, hand, context=None):
        return bool(self.auto_tenpai)

    def next(self):
        c14 = self._cur_c34()
        if self.use_used:
            u34 = self._used_c34()
        elif self.ruleset is not None and len(self.ruleset.tileset.valid_pyids) < 34:
            u34 = fast_core._CInt34()
            mask = self.ruleset.tileset.valid_tile_mask
            for i in range(34):
                if not mask[i]:
                    u34[i] = 4
        else:
            u34 = None
        scores = fast_core.eval2_score_discards_c34(
            c14, u34,
            pair_coef=self.pair_coef,
            cap_melds_4=self.cap_melds_4,
            include_7p=self.include_7p,
            deduct_self_discard=self.deduct_self,
        )
        # Tie-break matches algo.select: highest score, then highest tile id (= highest idx).
        best_idx = -1
        best_val = -1e18
        for i in range(34):
            if c14[i] <= 0:
                continue
            v = scores[i]
            if v > best_val + 1e-15 or (abs(v - best_val) <= 1e-15 and i > best_idx):
                best_val = v
                best_idx = i
        result = _I2T[best_idx]
        self._record_self_discard(result)
        return result


class FastRaceDPAgent(_TrackedAgent):
    """Rule-based New Baseline using exact C lookup + true discard-after-draw DP.

    Features:
      - Exact 1-ply discard-after-draw survival-win-rate DP (zero 15-tile/5-meld bug)
      - Unified general + seven-pairs shanten & waits
      - Exact visible-tile tracking (including opponent melds & self-discard)
      - Opponent ron-supply modeling (honors/terminals/seen tiles > middle tiles)
      - Optional exact-EV peng & gang (`allow_meld=True`) on the same calibrated V scale
      - Optional survival-weighted lightweight defense (`def_weight > 0`)
    """

    def __init__(self, name='FastRaceDP',
                 gamma=0.88, ron_mult=1.5, used_alpha=0.0,
                 allow_7p=True, pair_peng_bonus=0.0,
                 v_tenpai_avg=0.45, u_avg_step=14.0,
                 expand_improve=True,
                 allow_meld=False,
                 peng_flex_base=0.035, peng_flex_per_meld=0.030,
                 allow_gang=False, gang_min_shanten=1,
                 def_weight=0.0,
                 verbose=False):
        super().__init__(name, verbose=verbose)
        self.gamma = gamma
        self.ron_mult = ron_mult
        self.used_alpha = used_alpha
        self.allow_7p = allow_7p
        self.pair_peng_bonus = pair_peng_bonus
        self.v_tenpai_avg = v_tenpai_avg
        self.u_avg_step = u_avg_step
        self.expand_improve = expand_improve
        self.allow_meld = allow_meld
        self.peng_flex_base = peng_flex_base
        self.peng_flex_per_meld = peng_flex_per_meld
        self.allow_gang = allow_gang
        self.gang_min_shanten = gang_min_shanten
        self.def_weight = def_weight

    def _estimate_dealin_probs(self, c14):
        """Lightweight Bayesian per-tile deal-in probability estimate in [0, 0.5]."""
        probs = [0.0] * 34
        if self.def_weight <= 0.0:
            return probs

        # Gather active opponent names (up to 3)
        opps = set(self.opp_discards.keys()) | set(self.opp_meld_counts.keys()) | (self.tenpai_players - {self.name})
        if not opps:
            return probs

        # Total discards roughly measures game stage
        progress = max(0.0, min(1.0, (84.0 - self.wall_rem) / 70.0))
        if progress < 0.25 and not (self.tenpai_players - {self.name}) and not self.opp_meld_counts:
            return probs

        # Precompute per-opponent discard sets & tenpai probability
        opp_info = []
        for p in opps:
            dlist = self.opp_discards.get(p, ())
            dset = set(dlist)
            nm = self.opp_meld_counts.get(p, 0)
            if p in self.tenpai_players:
                p_tp = 1.0
            else:
                n_d = len(dlist)
                # Empirical tenpai curve by discard count + melds
                if n_d < 6 and nm == 0:
                    p_tp = 0.02
                else:
                    p_tp = min(0.85, max(0.0, (n_d - 5) * 0.055) + 0.14 * nm)
                    # Recent middle-tile discards signal approach to tenpai
                    if n_d >= 4:
                        recent_mid = sum(1 for x in dlist[-3:] if x < 30 and 3 <= (x % 10) <= 7)
                        if recent_mid >= 2:
                            p_tp = min(0.90, p_tp + 0.12)
            if p_tp > 0.03:
                opp_info.append((dset, p_tp))

        if not opp_info:
            return probs

        u = self.used
        for i in range(34):
            if c14[i] <= 0:
                continue
            t = _I2T[i]
            vis = c14[i] + u[i]
            # 4th visible honor cannot complete any wait (only pair/triplet possible)
            if i >= 27 and vis >= 4:
                probs[i] = 0.0
                continue

            if i >= 27:
                base_w = 0.012 if vis >= 3 else 0.028
            else:
                r = i % 9
                if r == 0 or r == 8:
                    base_w = 0.040
                elif r == 1 or r == 7:
                    base_w = 0.058
                elif r == 2 or r == 6:
                    base_w = 0.072
                else:
                    base_w = 0.088
                # Kabe (wall) discount when adjacent tile has 4 visible copies
                if r >= 1 and (c14[i - 1] + u[i - 1]) >= 4:
                    base_w *= 0.65
                if r <= 7 and (c14[i + 1] + u[i + 1]) >= 4:
                    base_w *= 0.65

            surv = 1.0
            for dset, p_tp in opp_info:
                w = base_w
                if t in dset:
                    w *= 0.22  # No furiten in v1, but strongly unlikely
                elif i < 27:
                    r = i % 9
                    # Suji check
                    lo_ok = (r >= 3 and _I2T[i - 3] in dset)
                    hi_ok = (r <= 5 and _I2T[i + 3] in dset)
                    if (r <= 2 and hi_ok) or (r >= 6 and lo_ok) or (lo_ok and hi_ok):
                        w *= 0.55
                    elif lo_ok or hi_ok:
                        w *= 0.78
                surv *= (1.0 - p_tp * w)
            probs[i] = 1.0 - surv
        return probs

    def next(self):
        c14 = self._cur_c34()
        u34 = self._used_c34()
        n_melds = len(self.melds)
        scores = fast_core.dp_score_discards_c34(
            c14, u34, n_melds=n_melds, wall_rem=self.wall_rem,
            gamma=self.gamma, ron_mult=self.ron_mult,
            used_alpha=self.used_alpha, allow_7p=self.allow_7p,
            pair_peng_bonus=self.pair_peng_bonus if self.allow_meld else 0.0,
            v_tenpai_avg=self.v_tenpai_avg, u_avg_step=self.u_avg_step,
            expand_improve=self.expand_improve,
        )
        dealin = self._estimate_dealin_probs(c14) if self.def_weight > 0.0 else None

        best_idx = -1
        best_val = -1e18
        dw = self.def_weight
        for i in range(34):
            if c14[i] <= 0:
                continue
            v = scores[i]
            if dealin is not None:
                v *= max(0.0, 1.0 - dw * dealin[i])
            if v > best_val + 1e-15 or (abs(v - best_val) <= 1e-15 and i > best_idx):
                best_val = v
                best_idx = i
        result = _I2T[best_idx]
        self._record_self_discard(result)
        return result

    def respond_peng(self, tile_val, context=None):
        if not self.allow_meld:
            return False
        if not self._can_peng(tile_val):
            return False

        n_melds = len(self.melds)
        c13 = self._cur_c34()
        u34 = self._used_c34()
        t_idx = _T2I[tile_val]

        # Value if we PASS (offered tile becomes discarded -> u34[t_idx] + 1)
        u34[t_idx] += 1
        v_pass = fast_core.dp_eval13_c34(
            c13, u34, n_melds=n_melds, wall_rem=self.wall_rem,
            gamma=self.gamma, ron_mult=self.ron_mult,
            used_alpha=self.used_alpha, allow_7p=self.allow_7p,
            pair_peng_bonus=self.pair_peng_bonus,
            v_tenpai_avg=self.v_tenpai_avg, u_avg_step=self.u_avg_step,
            expand_improve=self.expand_improve,
        )
        u34[t_idx] -= 1

        # Value if we PENG (remove 2 copies from closed hand, add 3 to used, n_melds+1, then pick best discard)
        c_after = fast_core._CInt34()
        for i in range(34):
            c_after[i] = c13[i]
        c_after[t_idx] -= 2
        u_after = fast_core._CInt34()
        for i in range(34):
            u_after[i] = u34[i]
        u_after[t_idx] += 3

        scores_after = fast_core.dp_score_discards_c34(
            c_after, u_after, n_melds=n_melds + 1, wall_rem=self.wall_rem,
            gamma=self.gamma, ron_mult=self.ron_mult,
            used_alpha=self.used_alpha, allow_7p=False,
            pair_peng_bonus=self.pair_peng_bonus,
            v_tenpai_avg=self.v_tenpai_avg, u_avg_step=self.u_avg_step,
            expand_improve=self.expand_improve,
        )
        dealin = self._estimate_dealin_probs(c_after) if self.def_weight > 0.0 else None
        best_peng = -1.0
        dw = self.def_weight
        for i in range(34):
            if c_after[i] <= 0:
                continue
            v = scores_after[i]
            if dealin is not None:
                v *= max(0.0, 1.0 - dw * dealin[i])
            if v > best_peng:
                best_peng = v

        # Flexibility cost: losing closed tiles hurts future wait changes & defense,
        # reduced late game (fewer rounds left to need flexibility) or when entering tenpai.
        rem_frac = min(1.0, self.wall_rem / 72.0)
        flex_cost = (self.peng_flex_base + self.peng_flex_per_meld * n_melds) * (0.4 + 0.6 * rem_frac)
        return (best_peng - flex_cost) > v_pass

    def respond_gang(self, tile_val, context=None):
        if not (self.allow_meld and self.allow_gang):
            return False
        if not self._can_gang(tile_val):
            return False
        if self.wall_rem <= 1:
            return False

        # Gang gives a free replacement draw + skips opponents, without changing shanten
        # IF the 3 closed copies were purely a triplet (not needed for sequences).
        n_melds = len(self.melds)
        c13 = self._cur_c34()
        sh_before = fast_core.shanten_tiles(self.cur, n_melds=n_melds, allow_7p=self.allow_7p)
        if sh_before > self.gang_min_shanten:
            return False

        t_idx = _T2I[tile_val]
        c_after = fast_core._CInt34()
        for i in range(34):
            c_after[i] = c13[i]
        c_after[t_idx] -= 3
        sh_after = int(fast_core._get_lib().fc_shanten(c_after, n_melds + 1, 0))
        if sh_after > sh_before:
            return False

        # Compare V_after vs V_pass (replacement draw is roughly +1 free draw step ≈ 1/gamma boost)
        u34 = self._used_c34()
        u34[t_idx] += 1
        v_pass = fast_core.dp_eval13_c34(
            c13, u34, n_melds=n_melds, wall_rem=self.wall_rem,
            gamma=self.gamma, ron_mult=self.ron_mult,
            used_alpha=self.used_alpha, allow_7p=self.allow_7p,
            pair_peng_bonus=self.pair_peng_bonus,
            v_tenpai_avg=self.v_tenpai_avg, u_avg_step=self.u_avg_step,
            expand_improve=self.expand_improve,
        )
        u34[t_idx] -= 1
        u_after = fast_core._CInt34()
        for i in range(34):
            u_after[i] = u34[i]
        u_after[t_idx] += 4
        v_gang = fast_core.dp_eval13_c34(
            c_after, u_after, n_melds=n_melds + 1, wall_rem=max(1, self.wall_rem - 1),
            gamma=self.gamma, ron_mult=self.ron_mult,
            used_alpha=self.used_alpha, allow_7p=False,
            pair_peng_bonus=self.pair_peng_bonus,
            v_tenpai_avg=self.v_tenpai_avg, u_avg_step=self.u_avg_step,
            expand_improve=self.expand_improve,
        )
        # Immediate replacement draw grants ~1/gamma boost in race speed
        return (v_gang / max(0.5, self.gamma)) > (v_pass + 0.02)


class Eval2PlusAgent(_TrackedAgent):
    """Ultra-fast (~0.25 ms/step) rule-based upgrade of eval2 (same complexity!).

    Fixes eval2's core structural flaws without leaving the ~0.2ms speed budget:
      1. Exact visible-tile `used` tracking (including opponent melds & self-discard)
      2. Caps melds at 4 (eliminates 5-meld = winning hand hallucination)
      3. Seven-pairs awareness
      4. Explicit 1st-draw win bonus + opponent ron-supply weighting
      5. Native n_melds support + optional exact-EV peng/gang (`allow_meld=True`)
    """

    def __init__(self, name='Eval2Plus', pair_coef=1.0, allow_7p=True,
                 win1_bonus=3.0, ron_bonus=2.0,
                 allow_meld=False, peng_margin=0.45, peng_margin_per_meld=0.18,
                 allow_gang=False, gang_min_shanten=1,
                 auto_tenpai=False, auto_self_gang=False,
                 verbose=False):
        super().__init__(name, verbose=verbose)
        self.pair_coef = pair_coef
        self.allow_7p = allow_7p
        self.win1_bonus = win1_bonus
        self.ron_bonus = ron_bonus
        self.allow_meld = allow_meld
        self.peng_margin = peng_margin
        self.peng_margin_per_meld = peng_margin_per_meld
        self.allow_gang = allow_gang
        self.gang_min_shanten = gang_min_shanten
        self.auto_tenpai = auto_tenpai
        self.auto_self_gang = auto_self_gang

    def declare_tenpai(self, hand, context=None):
        return bool(self.auto_tenpai)

    def choose_self_gang(self, candidates, context=None):
        if not self.auto_self_gang or not candidates:
            return None
        lib = fast_core._get_lib()
        n_melds = len(self.melds)
        c14 = self._cur_c34()
        allow_7p_i = 1 if (self.allow_7p and n_melds == 0) else 0

        # Best shanten achievable by normal discard (without ganging)
        min_sh = 99
        for i in range(34):
            if c14[i] <= 0:
                continue
            c14[i] -= 1
            sh = int(lib.fc_shanten(c14, n_melds, allow_7p_i))
            if sh < min_sh:
                min_sh = sh
            c14[i] += 1

        # Prefer safe ankan (+6, chankan-immune), then safe buhang (+3)
        for gtype, tile_val in candidates:
            if gtype != 'ankan':
                continue
            idx = _T2I[tile_val]
            if c14[idx] < 4:
                continue
            c14[idx] -= 4
            sh_after = int(lib.fc_shanten(c14, n_melds + 1, 0))
            c14[idx] += 4
            if sh_after <= min_sh:
                return ('ankan', tile_val)

        for gtype, tile_val in candidates:
            if gtype != 'buhang':
                continue
            idx = _T2I[tile_val]
            if c14[idx] < 1:
                continue
            c14[idx] -= 1
            sh_after = int(lib.fc_shanten(c14, n_melds, 0))
            c14[idx] += 1
            if sh_after <= min_sh:
                return ('buhang', tile_val)
        return None

    def next(self):
        c14 = self._cur_c34()
        u34 = self._used_c34()
        n_melds = len(self.melds)
        scores = fast_core.eval2_plus_score_discards_c34(
            c14, u34, n_melds=n_melds, pair_coef=self.pair_coef,
            allow_7p=self.allow_7p, win1_bonus=self.win1_bonus,
            ron_bonus=self.ron_bonus,
        )
        best_idx = -1
        best_val = -1e18
        for i in range(34):
            if c14[i] <= 0:
                continue
            v = scores[i]
            if v > best_val + 1e-15 or (abs(v - best_val) <= 1e-15 and i > best_idx):
                best_val = v
                best_idx = i
        result = _I2T[best_idx]
        self._record_self_discard(result)
        return result

    def respond_peng(self, tile_val, context=None):
        if not self.allow_meld or not self._can_peng(tile_val):
            return False
        n_melds = len(self.melds)
        c13 = self._cur_c34()
        u34 = self._used_c34()
        t_idx = _T2I[tile_val]

        u34[t_idx] += 1
        v_pass = fast_core.eval2_plus_c34(
            c13, u34, n_melds=n_melds, pair_coef=self.pair_coef,
            allow_7p=self.allow_7p, win1_bonus=self.win1_bonus,
            ron_bonus=self.ron_bonus,
        )
        u34[t_idx] -= 1

        c_after = fast_core._CInt34()
        u_after = fast_core._CInt34()
        for i in range(34):
            c_after[i] = c13[i]
            u_after[i] = u34[i]
        c_after[t_idx] -= 2
        u_after[t_idx] += 3

        scores_after = fast_core.eval2_plus_score_discards_c34(
            c_after, u_after, n_melds=n_melds + 1, pair_coef=self.pair_coef,
            allow_7p=False, win1_bonus=self.win1_bonus, ron_bonus=self.ron_bonus,
        )
        best_peng = max(scores_after[i] for i in range(34) if c_after[i] > 0)

        rem_frac = min(1.0, self.wall_rem / 72.0)
        margin = (self.peng_margin + self.peng_margin_per_meld * n_melds) * (0.45 + 0.55 * rem_frac)
        return (best_peng - margin) > v_pass

    def respond_gang(self, tile_val, context=None):
        if not (self.allow_meld and self.allow_gang):
            return False
        if not self._can_gang(tile_val) or self.wall_rem <= 1:
            return False
        n_melds = len(self.melds)
        sh_before = fast_core.shanten_tiles(self.cur, n_melds=n_melds, allow_7p=self.allow_7p)
        if sh_before > self.gang_min_shanten:
            return False
        c_after = self._cur_c34()
        c_after[_T2I[tile_val]] -= 3
        sh_after = int(fast_core._get_lib().fc_shanten(c_after, n_melds + 1, 0))
        return sh_after <= sh_before


class Eval2V2Baseline(FastEval2Agent):
    """Fair v2 reference baseline: eval2 discards + always declare tenpai when offered."""

    def __init__(self, name='Eval2V2Baseline', pair_coef=1.0,
                 use_used=False, deduct_self=False,
                 cap_melds_4=False, include_7p=False, verbose=False):
        super().__init__(
            name=name, pair_coef=pair_coef, use_used=use_used,
            deduct_self=deduct_self, cap_melds_4=cap_melds_4,
            include_7p=include_7p, auto_tenpai=True, verbose=verbose,
        )


class Eval2PlusMeldV2(Eval2PlusAgent):
    """Fair v1-champion adapted to v2: Eval2Plus + peng/daiminkan + auto-tenpai + safe self-gang."""

    def __init__(self, name='Eval2PlusMeldV2', pair_coef=1.0, allow_7p=True,
                 win1_bonus=3.0, ron_bonus=2.0,
                 peng_margin=0.45, peng_margin_per_meld=0.18,
                 gang_min_shanten=1, verbose=False):
        super().__init__(
            name=name, pair_coef=pair_coef, allow_7p=allow_7p,
            win1_bonus=win1_bonus, ron_bonus=ron_bonus,
            allow_meld=True, peng_margin=peng_margin,
            peng_margin_per_meld=peng_margin_per_meld,
            allow_gang=True, gang_min_shanten=gang_min_shanten,
            auto_tenpai=True, auto_self_gang=True, verbose=verbose,
        )
