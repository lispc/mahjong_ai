# -*- coding: utf-8 -*-
"""Rule-based v2 Zero-Sum Expected-Value Agents (`_V2TrackedAgent`, `V2ScoreDPAgent`, `V2FastGreedyAgent`).

Pure Python stdlib + `algo.eval.fast_core` C core. Automatically adapts to any
`RuleSet` / `RuleConfig` via `on_rules(ruleset)` (defaulting to `JINBEI_V2`):
  - `jinbei_v2` (136-tile, mandatory tenpai, 一包三, v2 yaku, gang scores)
  - `jinbei_v2_riichi_lite` (optional tenpai / damaten vs ×2 locked tenpai)
  - `datong_108` (108-tile no-honors deck)
  - `jinbei_v1` / custom `RuleConfig` presets
"""

from __future__ import annotations

import agent
from algo.eval import fast_core
from rules.presets import JINBEI_V2
from rules.ruleset import RuleSet, resolve_ruleset

_T2I = fast_core.TILE_TO_IDX
_I2T = fast_core.IDX_TO_TILE
_SUIT_NAMES = ('万', '条', '筒')


def _suit_of_idx(idx: int) -> int:
    """Return 0 (万), 1 (条), 2 (筒), or 3 (字)."""
    return idx // 9 if idx < 27 else 3


class _V2TrackedAgent(agent.Agent):
    """Base v2 agent with exact visible-tile, meld, wall, and post-lock safety tracking.

    Implements the Post-Lock Absolute Safe (`post_lock_safe_mask[j]`) and
    Post-Lock Absolute Suji theorems under `cfg.auto_ron` & `cfg.tenpai_gang_mode == 'none'`.
    """

    def __init__(self, name='V2Tracked', verbose=False):
        super().__init__(name, verbose=verbose)
        self.ruleset = RuleSet(JINBEI_V2)
        self.cfg = self.ruleset.config
        self.n_tiles = len(self.ruleset.tileset.valid_pyids)
        self._init_wall_rem = max(
            0, self.ruleset.tileset.wall_size - 52 - self.cfg.dead_wall_size
        )
        self._reset_tracking()

    def _reset_tracking(self):
        self.used = [0] * 34
        mask = self.ruleset.tileset.valid_tile_mask
        for i in range(34):
            if not mask[i]:
                self.used[i] = 4
        self.own_meld_counts = [0] * 34
        self.own_meld_suits_mask = 0
        self.has_chi = False

        self.opp_open_melds = {}      # {opp_name: [(mtype, tile_val), ...]}
        self.opp_n_ankan = {}         # {opp_name: int}
        self.opp_hidden_ankans = 0
        self.opp_discards = {}        # {opp_name: [tile_val, ...]}
        self.opp_discards_set = {}    # {opp_name: set(tile_val)}
        self.opp_decl_tile = {}       # {opp_name: tile_idx}
        self.locked_opps = set()      # locked opponent names (excludes self.name)
        self.post_lock_safe_mask = {} # {opp_name: int bitmask of 0..33}
        self.wall_rem = self._init_wall_rem

        self._seat_order_seen = []    # observed opponent turn order after us
        self._last_self_discard = None
        self._is_locked_self = False
        self._pending_self_discard_safe = None
        self._pending_peng_player = None
        self._pending_decl_player = None
        self._cached_next = None

    def on_rules(self, ruleset):
        self.ruleset = resolve_ruleset(ruleset)
        self.cfg = self.ruleset.config
        self.n_tiles = len(self.ruleset.tileset.valid_pyids)
        self._init_wall_rem = max(
            0, self.ruleset.tileset.wall_size - 52 - self.cfg.dead_wall_size
        )

    def init_tiles(self, l):
        super().init_tiles(l)
        self._reset_tracking()

    def _note_opp_seen(self, opp_name):
        if opp_name != self.name and opp_name not in self._seat_order_seen:
            self._seat_order_seen.append(opp_name)

    def _flush_self_discard_safe(self):
        """If our previous discard survived without any ron, mark it post-lock safe."""
        if self._pending_self_discard_safe is None:
            return
        idx, locked_snap = self._pending_self_discard_safe
        self._pending_self_discard_safe = None
        if self.cfg.auto_ron and self.cfg.tenpai_gang_mode == 'none':
            bit = 1 << idx
            for k in locked_snap:
                self.post_lock_safe_mask[k] = self.post_lock_safe_mask.get(k, 0) | bit

    def _mark_post_lock_safe_for_discard(self, discarder, idx, is_decl):
        cfg = self.cfg
        if not (cfg.auto_ron and cfg.tenpai_gang_mode == 'none'):
            return
        bit = 1 << idx
        if is_decl:
            # Passed auto_ron for all previously locked opponents k != discarder
            for k in self.locked_opps:
                if k != discarder:
                    self.post_lock_safe_mask[k] = self.post_lock_safe_mask.get(k, 0) | bit
            # For discarder themselves: bitmask-safe ONLY when not mandatory_tenpai
            # (under mandatory_tenpai=True, discarder could break a 14-tile winning hand
            # and wait on d_decl, so keep d_decl as soft-safe x0.15 only!).
            if (discarder != self.name
                    and (not cfg.mandatory_tenpai)
                    and cfg.auto_tsumo):
                self.post_lock_safe_mask[discarder] = (
                    self.post_lock_safe_mask.get(discarder, 0) | bit
                )
        else:
            for k in self.locked_opps:
                if k != discarder:
                    self.post_lock_safe_mask[k] = self.post_lock_safe_mask.get(k, 0) | bit
                elif cfg.auto_tsumo:
                    # Already-locked player tsumogiri'd idx without auto-tsumo -> 100% safe!
                    self.post_lock_safe_mask[k] = self.post_lock_safe_mask.get(k, 0) | bit

    def _sync_own_melds(self):
        """Synchronize own_meld_counts, own_meld_suits_mask, has_chi from self.melds."""
        cnt = [0] * 34
        smask = 0
        hchi = False
        for mtype, mtile in self.melds:
            idx = _T2I[mtile]
            if mtype == 'peng':
                cnt[idx] += 3
                smask |= (1 << _suit_of_idx(idx))
            elif mtype in ('daiminkan', 'buhang', 'ankan', 'gang'):
                cnt[idx] += 4
                smask |= (1 << _suit_of_idx(idx))
            elif mtype == 'chi':
                cnt[idx] += 1
                cnt[idx + 1] += 1
                cnt[idx + 2] += 1
                smask |= (1 << _suit_of_idx(idx))
                hchi = True
        self.own_meld_counts = cnt
        self.own_meld_suits_mask = smask
        self.has_chi = hchi

    def add(self, t):
        self._flush_self_discard_safe()
        self.wall_rem = max(0, self.wall_rem - 1)
        if self._is_locked_self:
            self._last_self_discard = t
            self.used[_T2I[t]] += 1
        else:
            self._last_self_discard = None
        self._cached_next = None
        return super().add(t)

    def handle_msg(self, msg):
        mtype_outer = msg.type
        if mtype_outer == 'put':
            self._flush_self_discard_safe()
            self._cached_next = None
            sender = msg.sender
            t = msg.data
            idx = _T2I[t]
            self._note_opp_seen(sender)
            self.used[idx] += 1
            self.opp_discards.setdefault(sender, []).append(t)
            self.opp_discards_set.setdefault(sender, set()).add(t)

            if self._pending_peng_player == sender:
                self._pending_peng_player = None
            else:
                self.wall_rem = max(0, self.wall_rem - 1)

            is_decl = (self._pending_decl_player == sender)
            if is_decl:
                self._pending_decl_player = None
                self.opp_decl_tile[sender] = idx
            self._mark_post_lock_safe_for_discard(sender, idx, is_decl=is_decl)
            self._last_self_discard = None

        elif mtype_outer == 'meld':
            self._flush_self_discard_safe()
            self._cached_next = None
            sender = msg.sender
            mtype = msg.data['type']
            t = msg.data['tile']
            self._note_opp_seen(sender)

            if mtype == 'peng':
                idx = _T2I[t]
                decl_p = self._pending_decl_player
                self._pending_decl_player = None
                if decl_p is not None and decl_p != self.name:
                    self.opp_decl_tile[decl_p] = idx
                    self.opp_discards.setdefault(decl_p, []).append(t)
                    self.opp_discards_set.setdefault(decl_p, set()).add(t)
                    self._mark_post_lock_safe_for_discard(decl_p, idx, is_decl=True)
                else:
                    # Claimed normal discard passed auto_ron (and auto_tsumo if discarder was locked)
                    if self.cfg.auto_ron and self.cfg.auto_tsumo and self.cfg.tenpai_gang_mode == 'none':
                        bit = 1 << idx
                        for k in self.locked_opps:
                            self.post_lock_safe_mask[k] = self.post_lock_safe_mask.get(k, 0) | bit

                if sender == self.name:
                    self.used[idx] += 3
                    if self._pending_peng_player is None:
                        self.wall_rem = max(0, self.wall_rem - 1)
                    self._sync_own_melds()
                else:
                    self.opp_open_melds.setdefault(sender, []).append(('peng', t))
                    if self._last_self_discard == t:
                        self.used[idx] += 2
                    else:
                        self.used[idx] += 3
                        if self._pending_peng_player is None:
                            self.wall_rem = max(0, self.wall_rem - 1)
                self._pending_peng_player = sender
                self._last_self_discard = None

            elif mtype in ('daiminkan', 'gang'):
                idx = _T2I[t]
                decl_p = self._pending_decl_player
                self._pending_decl_player = None
                if decl_p is not None and decl_p != self.name:
                    self.opp_decl_tile[decl_p] = idx
                    self.opp_discards.setdefault(decl_p, []).append(t)
                    self.opp_discards_set.setdefault(decl_p, set()).add(t)
                    self._mark_post_lock_safe_for_discard(decl_p, idx, is_decl=True)
                else:
                    if self.cfg.auto_ron and self.cfg.auto_tsumo and self.cfg.tenpai_gang_mode == 'none':
                        bit = 1 << idx
                        for k in self.locked_opps:
                            self.post_lock_safe_mask[k] = self.post_lock_safe_mask.get(k, 0) | bit

                if sender == self.name:
                    self.used[idx] += 4
                    if self._pending_peng_player is None:
                        self.wall_rem = max(0, self.wall_rem - 1)
                    self._sync_own_melds()
                else:
                    self.opp_open_melds.setdefault(sender, []).append(('daiminkan', t))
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
                # Passed chankan check -> 100% safe for all locked opponents!
                if (self.cfg.allow_chankan_buhang
                        and self.cfg.auto_ron
                        and self.cfg.tenpai_gang_mode == 'none'):
                    bit = 1 << idx
                    for k in self.locked_opps:
                        if k != sender:
                            self.post_lock_safe_mask[k] = self.post_lock_safe_mask.get(k, 0) | bit

                self.used[idx] += 1
                if sender == self.name:
                    self._sync_own_melds()
                else:
                    self.wall_rem = max(0, self.wall_rem - 1)
                    mlist = self.opp_open_melds.setdefault(sender, [])
                    upgraded = False
                    for mi, (mt, mtile) in enumerate(mlist):
                        if mt == 'peng' and mtile == t:
                            mlist[mi] = ('buhang', t)
                            upgraded = True
                            break
                    if not upgraded:
                        mlist.append(('buhang', t))
                self._pending_peng_player = None
                self._last_self_discard = None

            elif mtype == 'ankan':
                if sender == self.name:
                    if t is not None:
                        self.used[_T2I[t]] += 4
                    self._sync_own_melds()
                else:
                    self.opp_n_ankan[sender] = self.opp_n_ankan.get(sender, 0) + 1
                    if t is not None:
                        self.used[_T2I[t]] += 4
                    else:
                        self.opp_hidden_ankans += 1
                    self.wall_rem = max(0, self.wall_rem - 1)
                self._pending_peng_player = None
                self._last_self_discard = None

        elif mtype_outer == 'tenpai':
            self._flush_self_discard_safe()
            self._cached_next = None
            sender = msg.sender
            if sender != self.name:
                self._note_opp_seen(sender)
                self.locked_opps.add(sender)
                self.post_lock_safe_mask.setdefault(sender, 0)
                self._pending_decl_player = sender
            else:
                self._is_locked_self = True
                self._pending_decl_player = None

        return super().handle_msg(msg)

    def _record_self_discard(self, tile_val):
        idx = _T2I[tile_val]
        self.cur.remove(tile_val)
        self.used[idx] += 1
        self._last_self_discard = tile_val
        if self.locked_opps:
            self._pending_self_discard_safe = (idx, frozenset(self.locked_opps))
        else:
            self._pending_self_discard_safe = None
        if self._pending_peng_player == self.name:
            self._pending_peng_player = None
        self._cached_next = None

    def _used_c34(self):
        arr = fast_core._CInt34()
        u = self.used
        for i in range(34):
            arr[i] = u[i]
        return arr

    def _own_meld_c34(self):
        arr = fast_core._CInt34()
        om = self.own_meld_counts
        for i in range(34):
            arr[i] = om[i]
        return arr

    def _cur_c34(self):
        return fast_core.tiles_to_c34(self.cur)


class V2ScoreDPAgent(_V2TrackedAgent):
    """Flagship v2 RuleConfig-adaptive zero-sum expected-value agent (~0.4-0.8 ms/decision).

    Features:
      - Multi-target 1-ply zero-sum DP (General, 7-Pairs, Toitoi, Chinitsu, Chinitsu+7p/Toitoi)
      - Exact locked-tenpai EV with 一包三 & locked/unlocked ron separation & high-point waits
      - Post-Lock Absolute Safe + Post-Lock Absolute Suji + Bayes-renormalized opponent risk
      - Tile/suit-conditioned opponent E[F_j(d)], head-bump loss, -3 daiminkan-feed penalty
      - Push vs Strict Betaori fold mode
      - Smart `declare_tenpai` (lock vs upgrade vs damaten vs fold)
      - Exact-EV `respond_peng`, `respond_gang` (daiminkan +3 + rinshan), `choose_self_gang`
        (+6 ankan chankan-immune & +3 buhang with exact rem[t]==0 chankan analysis + best_d cache)
    """

    def __init__(
        self,
        name='V2ScoreDP',
        gamma=0.88,
        ron_mult_unl_per_opp=0.65,
        ron_mult_lck_per_opp=0.85,
        ron_mult_dama_per_opp=0.70,
        used_alpha=0.0,
        pair_peng_bonus=0.85,
        toitoi_peng_mult=1.15,
        u_avg_step=14.0,
        branch_opt_beta=0.15,
        expand_improve=1,
        betaori_threshold=0.15,
        enable_defense=True,
        enable_yaku_branches=True,
        enable_betaori=True,
        enable_smart_tenpai=True,
        enable_meld=True,
        enable_self_gang=True,
        verbose=False,
    ):
        super().__init__(name=name, verbose=verbose)
        self.gamma = gamma
        self.ron_mult_unl_per_opp = ron_mult_unl_per_opp
        self.ron_mult_lck_per_opp = ron_mult_lck_per_opp
        self.ron_mult_dama_per_opp = ron_mult_dama_per_opp
        self.used_alpha = used_alpha
        self.pair_peng_bonus = pair_peng_bonus
        self.toitoi_peng_mult = toitoi_peng_mult
        self.u_avg_step = u_avg_step
        self.branch_opt_beta = branch_opt_beta
        self.expand_improve = expand_improve
        self.betaori_threshold = betaori_threshold

        # Clean ablation switches
        self.enable_defense = enable_defense
        self.enable_yaku_branches = enable_yaku_branches
        self.enable_betaori = enable_betaori
        self.enable_smart_tenpai = enable_smart_tenpai
        self.enable_meld = enable_meld
        self.enable_self_gang = enable_self_gang

    def _build_v2_params(self, *, assume_locked=True, wall_rem=None,
                         expand_improve=None, allow_7p_override=None):
        cfg = self.cfg
        is_flat = (cfg.yaku_profile == 'flat')
        n_lck = len(self.locked_opps)
        n_unl = max(0, 3 - n_lck)
        per_unl = self.ron_mult_unl_per_opp if assume_locked else self.ron_mult_dama_per_opp
        allow_7p = cfg.allow_seven_pairs if allow_7p_override is None else bool(allow_7p_override)
        ankan_ev = (
            float(3 * cfg.ankan_score_each)
            if (self.enable_self_gang and cfg.allow_ankan and cfg.ankan_score_each > 0)
            else 0.0
        )
        daiminkan_ev = (
            float(cfg.daiminkan_score)
            if (self.enable_meld and cfg.allow_daiminkan and cfg.daiminkan_score > 0)
            else 0.0
        )
        return fast_core.make_v2_params(
            n_tiles=self.n_tiles,
            wall_rem=self.wall_rem if wall_rem is None else int(wall_rem),
            opp_hidden_ankans=self.opp_hidden_ankans,
            allow_7p=allow_7p,
            strict_7p=cfg.strict_seven_pairs,
            forbid_false_tenpai=cfg.forbid_false_tenpai,
            mandatory_tenpai=cfg.mandatory_tenpai,
            yibaosan_enabled=cfg.yibaosan_enabled,
            allow_peng=(cfg.allow_peng and self.enable_meld),
            has_chi=self.has_chi,
            base_win_unit=max(1, cfg.base_win_unit),
            mult_7p=1 if is_flat else cfg.yaku_seven_pairs_mult,
            mult_toitoi=1 if is_flat else cfg.yaku_toitoi_mult,
            mult_qingyise=1 if is_flat else cfg.yaku_qingyise_mult,
            mult_tenpai=1 if is_flat else cfg.tenpai_win_mult,
            max_mult=cfg.max_multiplier or 0,
            assume_locked=assume_locked,
            enable_yaku_branches=(self.enable_yaku_branches and not is_flat),
            expand_improve=self.expand_improve if expand_improve is None else int(expand_improve),
            gamma=self.gamma,
            ron_mult_unl=n_unl * per_unl,
            ron_mult_lck=n_lck * self.ron_mult_lck_per_opp,
            used_alpha=self.used_alpha,
            pair_peng_bonus=self.pair_peng_bonus,
            toitoi_peng_mult=self.toitoi_peng_mult,
            u_avg_step=self.u_avg_step,
            branch_opt_beta=self.branch_opt_beta,
            ankan_ev_val=ankan_ev,
            daiminkan_ev_val=daiminkan_ev,
        )

    def _active_opponents_ccw(self):
        """Return known opponents in observed counterclockwise order."""
        all_opps = (
            set(self.opp_discards.keys())
            | set(self.opp_open_melds.keys())
            | set(self.opp_n_ankan.keys())
            | set(self.locked_opps)
        )
        all_opps.discard(self.name)
        ordered = [p for p in self._seat_order_seen if p in all_opps]
        for p in all_opps:
            if p not in ordered:
                ordered.append(p)
        return ordered

    def _opp_profile(self, opp_name):
        """Return (p_tp, nm_j, p_qys_by_suit, open_suit_mask, p_tt_base, p_7p_base, avg_F)."""
        cfg = self.cfg
        is_locked = opp_name in self.locked_opps
        dlist = self.opp_discards.get(opp_name, ())
        open_melds = self.opp_open_melds.get(opp_name, ())
        n_ankan = self.opp_n_ankan.get(opp_name, 0)
        nm_j = len(open_melds) + n_ankan

        if is_locked:
            p_tp = 1.0
        elif cfg.mandatory_tenpai:
            p_tp = 0.0
        else:
            n_d = len(dlist)
            if n_d < 5 and nm_j == 0:
                p_tp = 0.02
            else:
                p_tp = min(0.85, max(0.0, (n_d - 4) * 0.055) + 0.14 * nm_j)
                if n_d >= 4:
                    recent_mid = sum(
                        1 for x in dlist[-3:] if x < 30 and 3 <= (x % 10) <= 7
                    )
                    if recent_mid >= 2:
                        p_tp = min(0.90, p_tp + 0.10)
            if cfg.enable_tenpai and cfg.tenpai_win_mult > 1:
                # Under riichi_lite most tenpai hands lock for 2x + 一包三
                p_tp *= 0.55

        is_flat = (cfg.yaku_profile == 'flat')
        open_suit_mask = 0
        for _, mtile in open_melds:
            open_suit_mask |= (1 << _suit_of_idx(_T2I[mtile]))

        p_qys = [0.0, 0.0, 0.0]
        p_tt_base = 0.0
        p_7p_base = 0.0
        lock_mult = (
            float(cfg.tenpai_win_mult)
            if (not is_flat and not cfg.mandatory_tenpai and is_locked and cfg.tenpai_win_mult > 1)
            else 1.0
        )

        if not is_flat:
            # Chinitsu inference from open melds + discard river
            if cfg.yaku_qingyise_mult > 1:
                suit_disc = [0, 0, 0, 0]
                for t in dlist:
                    suit_disc[_suit_of_idx(_T2I[t])] += 1
                n_d = len(dlist)
                for s in range(3):
                    if (open_suit_mask & ~(1 << s)) != 0:
                        continue
                    n_open_s = len(open_melds)
                    if n_open_s >= 2 and suit_disc[s] <= 2:
                        p_qys[s] = 0.78 if suit_disc[s] == 0 else (0.58 if suit_disc[s] == 1 else 0.35)
                    elif n_open_s == 1 and n_d >= 7 and suit_disc[s] <= 1:
                        p_qys[s] = 0.30 if suit_disc[s] == 0 else 0.15
                    elif n_open_s == 0 and n_d >= 9 and suit_disc[s] <= 1:
                        other_d = n_d - suit_disc[s]
                        if other_d >= 7:
                            p_qys[s] = 0.18 if suit_disc[s] == 0 else 0.08

            # Toitoi & 7-pairs base inference
            if nm_j == 4:
                p_tt_base = 1.0 if cfg.yaku_toitoi_mult > 1 else 0.0
            elif nm_j == 3:
                p_tt_base = 0.58 if cfg.yaku_toitoi_mult > 1 else 0.0
            elif nm_j == 2:
                p_tt_base = 0.28 if cfg.yaku_toitoi_mult > 1 else 0.0
            elif nm_j == 1:
                p_tt_base = 0.04 if cfg.yaku_toitoi_mult > 1 else 0.0
            else:
                p_tt_base = 0.02 if cfg.yaku_toitoi_mult > 1 else 0.0
                if cfg.allow_seven_pairs and cfg.yaku_seven_pairs_mult > 1:
                    p_7p_base = 0.03

        max_qys = max(p_qys)
        avg_f = lock_mult
        if not is_flat:
            avg_f *= (1.0 + max_qys * 0.5 * (cfg.yaku_qingyise_mult - 1.0))
            avg_f *= (1.0 + p_tt_base * 0.6 * (cfg.yaku_toitoi_mult - 1.0)
                      + p_7p_base * (cfg.yaku_seven_pairs_mult - 1.0))
            if cfg.max_multiplier is not None and avg_f > cfg.max_multiplier:
                avg_f = float(cfg.max_multiplier)

        return p_tp, nm_j, p_qys, open_suit_mask, p_tt_base, p_7p_base, avg_f, lock_mult

    def _compute_opp_tile_hazards(self, opp_name, vis, *, sequence_only=False):
        """Compute Bayes-renormalized per-tile deal-in prob & expected F_j(d) for one opponent."""
        cfg = self.cfg
        nt = self.n_tiles
        p_tp, nm_j, p_qys, _osmask, p_tt_base, p_7p_base, avg_f, lock_mult = self._opp_profile(opp_name)

        probs = [0.0] * 34
        exp_f = [1.0] * 34
        if p_tp <= 0.0:
            return p_tp, avg_f, probs, exp_f

        is_locked = opp_name in self.locked_opps
        abs_safe_active = (is_locked and cfg.auto_ron and cfg.tenpai_gang_mode == 'none')
        mask_j = self.post_lock_safe_mask.get(opp_name, 0) if abs_safe_active else 0
        dset = self.opp_discards_set.get(opp_name, ())
        decl_idx = self.opp_decl_tile.get(opp_name, -1)
        is_flat = (cfg.yaku_profile == 'flat')
        max_qys_s = max(range(3), key=lambda s: p_qys[s])
        max_qys_v = p_qys[max_qys_s]

        rem = [max(0, 4 - vis[k]) for k in range(34)]
        w_raw = [0.0] * 34
        w_sum = 0.0

        for i in range(nt):
            # Hard zero 1: Post-lock absolute safe
            if abs_safe_active and ((mask_j >> i) & 1):
                continue

            ri = rem[i]
            h_ts = 0.0
            h_seq = 0.0
            # Hard zero 2: 4-meld opponent can only wait on tanki (h_seq == 0 always)
            if nm_j >= 4:
                if ri > 0:
                    h_ts = 0.14 * ri
                    if i >= 27 and cfg.yaku_profile != 'riichi':
                        h_ts *= 0.30
            else:
                # Tanki (requires >=1 unseen copy)
                if ri > 0:
                    h_ts += 0.14 * ri
                # Shanpon (requires >=2 unseen copies)
                if ri >= 2:
                    sh_w = 0.24 * (ri - 1)
                    if i < 27 and (i % 9) in (0, 8):
                        sh_w *= 1.18
                    if p_tt_base > 0.2:
                        sh_w *= (1.0 + 1.1 * p_tt_base)
                    h_ts += sh_w
                if i >= 27 and cfg.yaku_profile != 'riichi':
                    h_ts *= 0.30

                # Suited sequence wait components (checked against Post-Lock Absolute Suji & Dead Kabe)
                if i < 27:
                    r = i % 9
                    lo_abs_suji = abs_safe_active and (r >= 3) and bool((mask_j >> (i - 3)) & 1)
                    hi_abs_suji = abs_safe_active and (r <= 5) and bool((mask_j >> (i + 3)) & 1)

                    # Ryanmen low: (i-2, i-1) paired with i-3 (ranks 4..9 -> r >= 3)
                    if r >= 3 and (not lo_abs_suji) and rem[i - 2] > 0 and rem[i - 1] > 0:
                        h_seq += 0.10 * rem[i - 2] * rem[i - 1]
                    # Ryanmen high: (i+1, i+2) paired with i+3 (ranks 1..6 -> r <= 5)
                    if r <= 5 and (not hi_abs_suji) and rem[i + 1] > 0 and rem[i + 2] > 0:
                        h_seq += 0.10 * rem[i + 1] * rem[i + 2]
                    # Kanchan: (i-1, i+1)
                    if 1 <= r <= 7 and rem[i - 1] > 0 and rem[i + 1] > 0:
                        h_seq += 0.035 * rem[i - 1] * rem[i + 1]
                    # Penchan low: (1, 2) waiting on 3 (r == 2)
                    if r == 2 and rem[i - 2] > 0 and rem[i - 1] > 0:
                        h_seq += 0.032 * rem[i - 2] * rem[i - 1]
                    # Penchan high: (8, 9) waiting on 7 (r == 6)
                    if r == 6 and rem[i + 1] > 0 and rem[i + 2] > 0:
                        h_seq += 0.032 * rem[i + 1] * rem[i + 2]

            h_tot = h_ts + h_seq
            if h_tot <= 0.0:
                continue

            # Soft multipliers (never zero out a live wait)
            mult = 1.0
            if is_locked and cfg.mandatory_tenpai and i == decl_idx:
                mult *= 0.15
            elif _I2T[i] in dset:
                mult *= 0.25

            if i < 27 and dset:
                r = i % 9
                lo_abs_suji = abs_safe_active and (r >= 3) and bool((mask_j >> (i - 3)) & 1)
                hi_abs_suji = abs_safe_active and (r <= 5) and bool((mask_j >> (i + 3)) & 1)
                if r >= 3 and (not lo_abs_suji) and (_I2T[i - 3] in dset):
                    mult *= 0.72
                if r <= 5 and (not hi_abs_suji) and (_I2T[i + 3] in dset):
                    mult *= 0.72

            # Chinitsu suit concentration bias
            if max_qys_v > 0.12:
                si = _suit_of_idx(i)
                if si == max_qys_s:
                    mult *= (1.0 + 1.4 * max_qys_v)
                else:
                    mult *= max(0.20, 1.0 - 0.60 * max_qys_v)

            h_tot *= mult
            h_seq *= mult
            w_sum += h_tot
            w_raw[i] = h_seq if sequence_only else h_tot

        # Bayes renormalization over remaining live unsafe tiles
        if nm_j >= 4:
            e_waits = 1.0
        elif nm_j == 3:
            e_waits = 1.55
        else:
            e_waits = 1.70

        if w_sum > 1e-9:
            denom = w_sum if w_sum > 1.5 else 1.5
            scale = e_waits / denom
            for i in range(nt):
                wi = w_raw[i]
                if wi <= 0.0:
                    continue
                p_cond = wi * scale
                if p_cond > 0.85:
                    p_cond = 0.85
                probs[i] = p_tp * p_cond

                # Tile/suit-conditioned expected multiplier E[F_j(d)]
                ef = lock_mult
                if not is_flat:
                    si = _suit_of_idx(i)
                    if si < 3 and p_qys[si] > 0.0:
                        ef *= (1.0 + p_qys[si] * (cfg.yaku_qingyise_mult - 1.0))
                    # Toitoi & 7-pairs require tanki/shanpon -> impossible when sequence_only or rem[i]==0
                    if (not sequence_only) and rem[i] > 0:
                        tt_f = p_tt_base * (cfg.yaku_toitoi_mult - 1.0)
                        s7_f = p_7p_base * (cfg.yaku_seven_pairs_mult - 1.0)
                        ef *= (1.0 + tt_f + s7_f)
                    if cfg.max_multiplier is not None and ef > cfg.max_multiplier:
                        ef = float(cfg.max_multiplier)
                exp_f[i] = ef

        return p_tp, avg_f, probs, exp_f

    def _estimate_opp_risks(self, c_hand, u_arr):
        """Estimate per-tile head-bump ron loss, ron prob, daiminkan-feed loss, and threat stats."""
        nt = self.n_tiles
        e_ron_loss = [0.0] * 34
        p_ron_any = [0.0] * 34
        e_daiminkan = [0.0] * 34

        if not self.enable_defense:
            return e_ron_loss, p_ron_any, e_daiminkan, (0.0, 0.0, 0.0)

        cfg = self.cfg
        U = float(max(1, cfg.base_win_unit))
        vis = [c_hand[i] + u_arr[i] for i in range(34)]
        opps_ccw = self._active_opponents_ccw()
        prog = 1.0 - min(1.0, self.wall_rem / max(1.0, float(self._init_wall_rem)))

        # 1. Expected -3 daiminkan-feed penalty (gated to mid/late game to avoid early honor-hoarding)
        if (cfg.allow_daiminkan and cfg.daiminkan_score > 0
                and self.wall_rem > 0
                and self.wall_rem <= int(self._init_wall_rem * 0.62)):
            unl_opps = [p for p in opps_ccw if p not in self.locked_opps]
            if unl_opps:
                rem_total = sum(max(0, 4 - vis[k]) for k in range(nt)) - 4 * self.opp_hidden_ankans
                M = float(max(12, rem_total))
                feed_cost = float(cfg.daiminkan_score) + 0.4 * U
                ht_boost = 1.0 + 0.45 * prog
                for i in range(nt):
                    if c_hand[i] != 1 or u_arr[i] != 0:
                        continue
                    t_val = _I2T[i]
                    honor_term_boost = ht_boost if (i >= 27 or (i % 9) in (0, 8)) else 1.0
                    p_feed = 0.0
                    for p in unl_opps:
                        if t_val in self.opp_discards_set.get(p, ()):
                            continue
                        nm_p = len(self.opp_open_melds.get(p, ())) + self.opp_n_ankan.get(p, 0)
                        h_p = max(1, 13 - 3 * nm_p)
                        if h_p >= 3 and M >= 3.0:
                            pt = (h_p / M) * ((h_p - 1.0) / (M - 1.0)) * ((h_p - 2.0) / (M - 2.0))
                            p_feed += pt * honor_term_boost
                    if p_feed > 0.25:
                        p_feed = 0.25
                    e_daiminkan[i] = p_feed * feed_cost

        # Fast path: under mandatory_tenpai with zero locked opps, ron risk is identically 0!
        if cfg.mandatory_tenpai and not self.locked_opps:
            return e_ron_loss, p_ron_any, e_daiminkan, (0.0, 0.0, 0.0)

        # 2. Per-opponent ron hazards & exact 一包三 costs
        opp_hazards = []
        total_p_tp = 0.0
        weighted_push_cost = 0.0   # sum over opps of p_tp * Cost_ron_base (for future_di)
        locked_avg_f_sum = 0.0     # sum over locked opps of avg_F

        for p in opps_ccw:
            p_tp, avg_f, probs, exp_f = self._compute_opp_tile_hazards(p, vis, sequence_only=False)
            if p_tp <= 0.0:
                continue
            is_lck = p in self.locked_opps
            ybs_mult = 3.0 if (cfg.yibaosan_enabled and is_lck) else 1.0
            opp_hazards.append((probs, exp_f, ybs_mult * U))
            total_p_tp += p_tp
            weighted_push_cost += p_tp * ybs_mult * U * avg_f
            if is_lck:
                locked_avg_f_sum += avg_f

        if not opp_hazards:
            return e_ron_loss, p_ron_any, e_daiminkan, (0.0, 0.0, 0.0)

        # 3. Exact counterclockwise head-bump expected ron loss
        for i in range(nt):
            if c_hand[i] <= 0:
                continue
            surv = 1.0
            loss = 0.0
            for probs, exp_f, cost_scale in opp_hazards:
                pj = probs[i]
                if pj <= 0.0:
                    continue
                loss += surv * pj * (cost_scale * exp_f[i])
                surv *= (1.0 - pj)
            e_ron_loss[i] = loss
            p_ron_any[i] = 1.0 - surv

        return e_ron_loss, p_ron_any, e_daiminkan, (total_p_tp, weighted_push_cost, locked_avg_f_sum)

    def estimate_buhang_chankan_risk(self, tile_val, c_hand=None, u_arr=None):
        """Return `(p_chankan, e_chankan_loss)` for buhang on `tile_val`.

        Theorem: Since buhang holds all 4 copies of `tile_val` (`rem[t] == 0`),
        honor buhang ALWAYS has `P_chankan == 0.0`, and suited buhang ONLY faces
        live sequence waits (no tanki, no shanpon, no Toitoi, no 7-Pairs) × 一包三.
        """
        cfg = self.cfg
        if (not self.enable_defense) or (not cfg.allow_chankan_buhang):
            return 0.0, 0.0
        t_idx = _T2I[tile_val]
        # Honor tile: CANNOT form sequences and rem[t] == 0 -> P_chankan == 0.0 ALWAYS!
        if t_idx >= 27:
            return 0.0, 0.0
        if cfg.mandatory_tenpai and not self.locked_opps:
            return 0.0, 0.0

        if c_hand is None:
            c_hand = self._cur_c34()
        if u_arr is None:
            u_arr = self.used
        vis = [c_hand[k] + u_arr[k] for k in range(34)]
        vis[t_idx] = 4  # All 4 copies accounted for by peng(3) + hand(1)

        U = float(max(1, cfg.base_win_unit))
        is_flat = (cfg.yaku_profile == 'flat')
        ck_mult = 1.0 if is_flat else float(max(1, cfg.yaku_chankan_mult))
        opps_ccw = self._active_opponents_ccw()

        surv = 1.0
        e_loss = 0.0
        for p in opps_ccw:
            p_tp, _avg_f, probs, exp_f = self._compute_opp_tile_hazards(p, vis, sequence_only=True)
            if p_tp <= 0.0:
                continue
            pj = probs[t_idx]
            if pj <= 0.0:
                continue
            is_lck = p in self.locked_opps
            ybs_mult = 3.0 if (cfg.yibaosan_enabled and is_lck) else 1.0
            ef = exp_f[t_idx] * ck_mult
            if cfg.max_multiplier is not None and ef > cfg.max_multiplier:
                ef = float(cfg.max_multiplier)
            e_loss += surv * pj * (ybs_mult * U * ef)
            surv *= (1.0 - pj)

        return 1.0 - surv, e_loss

    def _evaluate_discard_decision(self):
        """Evaluate all legal discards on current hand; return (best_tile, best_ev, info)."""
        self._sync_own_melds()
        c14 = self._cur_c34()
        om34 = self._own_meld_c34()
        u34 = self._used_c34()
        n_melds = len(self.melds)
        nt = self.n_tiles
        P = self._build_v2_params(assume_locked=True)

        out_ev, out_has_wait, out_live_waits, out_p_win = fast_core.v2_score_discards_c34(
            c14, om34, u34, n_melds, self.own_meld_suits_mask, P,
        )

        # Reshape dead tenpai / false tenpai (sh==0 with 0 live waits) via 1-ply stay EV
        # so a dead tanki doesn't needlessly smash 4 completed melds!
        lib = fast_core._get_lib()
        allow_7p_i = 1 if (self.cfg.allow_seven_pairs and n_melds == 0) else 0
        disc_sh = [99] * 34
        for i in range(nt):
            if c14[i] <= 0:
                continue
            c14[i] -= 1
            sh_i = int(lib.fc_shanten(c14, n_melds, allow_7p_i))
            disc_sh[i] = sh_i
            if sh_i == 0 and out_live_waits[i] == 0 and self.wall_rem > 0:
                u34[i] += 1
                stay_ev = fast_core.v2_tenpai_stay_eval13_c34(
                    c14, om34, u34, n_melds, self.own_meld_suits_mask, P,
                )
                u34[i] -= 1
                if stay_ev > out_ev[i]:
                    out_ev[i] = stay_ev
            c14[i] += 1

        e_ron_loss, p_ron_any, e_daiminkan, threat = self._estimate_opp_risks(c14, self.used)
        total_p_tp, weighted_push_cost, locked_avg_f_sum = threat
        U = float(max(1, self.cfg.base_win_unit))

        ev_push = [-1e18] * 34
        best_push_idx = -1
        best_push_val = -1e18

        for i in range(nt):
            if c14[i] <= 0:
                continue
            ev_win = out_ev[i]
            p_win = out_p_win[i]
            surv = 1.0 - p_ron_any[i]

            # Future deal-in risk of continuing to push against active threats
            future_di = 0.0
            opp_tsumo_save = 0.0
            if self.enable_defense and total_p_tp > 0.0:
                if disc_sh[i] == 0 and out_live_waits[i] > 0:
                    # Locking immediately removes 一包三 exposure (only -1F if dealing in locked)
                    future_di = (1.0 - p_win) * 0.22 * U * locked_avg_f_sum
                else:
                    sh_eff = max(1, disc_sh[i])
                    step_prob = min(0.65, 0.14 * sh_eff * total_p_tp)
                    future_di = (1.0 - p_win) * step_prob * (weighted_push_cost / max(1.0, total_p_tp))
                opp_tsumo_save = p_win * 0.22 * U * locked_avg_f_sum

            val = surv * (ev_win + opp_tsumo_save - future_di) - e_ron_loss[i] - e_daiminkan[i]
            ev_push[i] = val
            if val > best_push_val + 1e-12 or (abs(val - best_push_val) <= 1e-12 and i > best_push_idx):
                best_push_val = val
                best_push_idx = i

        # Strict Betaori fold mode when opponent threat is active & max EV_push < threshold
        chosen_idx = best_push_idx
        chosen_val = best_push_val
        if (self.enable_defense and self.enable_betaori
                and total_p_tp > 0.25
                and best_push_val < self.betaori_threshold * U):
            min_loss = 1e18
            for i in range(nt):
                if c14[i] <= 0:
                    continue
                li = e_ron_loss[i] + 0.5 * e_daiminkan[i]
                if li < min_loss:
                    min_loss = li

            best_fold_idx = -1
            best_fold_score = -1e18
            for i in range(nt):
                if c14[i] <= 0:
                    continue
                li = e_ron_loss[i] + 0.5 * e_daiminkan[i]
                if li <= min_loss + 0.02 * U:
                    # Among near-equally safest tiles (e.g. multiple 0.0 absolute-safe tiles),
                    # pivot defensively (preserve highest hand EV) + slight preference for shedding singles
                    vis_i = c14[i] + self.used[i]
                    sc = -li * 10.0 + 0.25 * out_ev[i] + 0.005 * vis_i
                    if sc > best_fold_score + 1e-12 or (abs(sc - best_fold_score) <= 1e-12 and i > best_fold_idx):
                        best_fold_score = sc
                        best_fold_idx = i
            if best_fold_idx >= 0:
                chosen_idx = best_fold_idx
                chosen_val = ev_push[chosen_idx]

        return _I2T[chosen_idx], chosen_val, (out_ev, e_ron_loss, p_ron_any, threat)

    def next(self):
        # Zero duplicate work when choose_self_gang returned None on the exact same hand
        if self._cached_next is not None:
            c_hand, c_wall, c_nmelds, cached_d = self._cached_next
            self._cached_next = None
            if (c_wall == self.wall_rem
                    and c_nmelds == len(self.melds)
                    and c_hand == tuple(sorted(self.cur))
                    and cached_d in self.cur):
                self._record_self_discard(cached_d)
                return cached_d

        best_d, _, _ = self._evaluate_discard_decision()
        self._record_self_discard(best_d)
        return best_d

    def declare_tenpai(self, hand, context=None):
        """Smart tenpai decision: compares EV_lock vs EV_upgrade / EV_damaten / EV_fold."""
        if not self.enable_smart_tenpai:
            return True

        self._sync_own_melds()
        c13 = fast_core.tiles_to_c34(hand)
        om34 = self._own_meld_c34()
        u34 = self._used_c34()
        n_melds = len(self.melds)
        cfg = self.cfg
        U = float(max(1, cfg.base_win_unit))

        P_lock = self._build_v2_params(assume_locked=True)
        W = fast_core.v2_waits_c34(c13, om34, u34, n_melds, self.own_meld_suits_mask, P_lock)

        # Never lock a dead wait (空听: 0 live copies) unless draw_noten_penalty at final turn
        if W.live_copies <= 0:
            if cfg.draw_noten_penalty and self.wall_rem <= 4:
                return True
            return False

        # Fast-path lock: healthy >=3 live wait under mandatory tenpai with no locked threats
        if cfg.mandatory_tenpai and W.live_copies >= 3 and len(self.locked_opps) == 0:
            return True

        ev_lock, p_win_lock = fast_core.v2_eval13_c34(
            c13, om34, u34, n_melds, self.own_meld_suits_mask, P_lock,
        )

        # Locked deal-in risk against already-locked opponents (no 一包三 once locked!)
        locked_avg_f_sum = 0.0
        if self.enable_defense and self.locked_opps:
            for p in self.locked_opps:
                _, _, _, _, _, _, avg_f, _ = self._opp_profile(p)
                locked_avg_f_sum += avg_f

        locked_di = (1.0 - p_win_lock) * 0.22 * U * locked_avg_f_sum
        tsumo_save = p_win_lock * 0.22 * U * locked_avg_f_sum
        noten_bonus = (0.8 * U) if (cfg.draw_noten_penalty and self.wall_rem <= 8) else 0.0
        ev_lock_net = ev_lock + tsumo_save - locked_di + noten_bonus

        # Threshold vs folding completely when opponents are already locked (folding still eats tsumo loss)
        ev_fold = (-0.15 * U) if (self.enable_defense and self.enable_betaori and self.locked_opps) else -1e9

        if cfg.mandatory_tenpai:
            # Option A (jinbei_v2 / datong_108): compare EV_lock vs EV_upgrade & EV_fold
            if W.live_copies >= 3 and ev_lock_net >= -0.05 * U:
                return True
            if ev_lock_net < ev_fold:
                return False
            if self.wall_rem <= 4:
                return True
            ev_upgrade = fast_core.v2_tenpai_stay_eval13_c34(
                c13, om34, u34, n_melds, self.own_meld_suits_mask, P_lock,
            )
            stay_di = 0.14 * (3.0 if cfg.yibaosan_enabled else 1.0) * U * locked_avg_f_sum
            ev_upgrade_net = ev_upgrade - stay_di
            return (ev_lock_net + 0.08 * U) >= ev_upgrade_net
        else:
            # Option B (jinbei_v2_riichi_lite): compare EV_lock vs EV_damaten & EV_fold
            P_dama = self._build_v2_params(assume_locked=False)
            ev_dama, p_win_dama = fast_core.v2_eval13_c34(
                c13, om34, u34, n_melds, self.own_meld_suits_mask, P_dama,
            )
            # Damaten retains folding flexibility & wait-upgrade option (+small flex value)
            dama_flex = 0.08 * U + (0.15 * U if self.locked_opps else 0.0)
            ev_dama_net = ev_dama + p_win_dama * 0.22 * U * locked_avg_f_sum + dama_flex
            return ev_lock_net >= max(ev_dama_net, ev_fold)

    def _rinshan_and_cont_ev(self, c_after, om_after, u_after, n_melds_after, suits_mask_after,
                             threat=None, u_after_list=None):
        """Compute (ev_rinshan_win, p_rinshan, ev_cont_net) after a gang replacement draw."""
        cfg = self.cfg
        U = float(max(1, cfg.base_win_unit))
        is_flat = (cfg.yaku_profile == 'flat')
        w_after = max(0, self.wall_rem - 1)
        P_after = self._build_v2_params(
            assume_locked=True, wall_rem=w_after, allow_7p_override=False,
        )

        # Check immediate rinshan tsumo win on replacement draw
        lib = fast_core._get_lib()
        sh_after = int(lib.fc_shanten_general(c_after, n_melds_after))
        p_rinshan = 0.0
        ev_rinshan = 0.0
        live_waits_after = 0
        if sh_after == 0:
            W = fast_core.v2_waits_c34(
                c_after, om_after, u_after, n_melds_after, suits_mask_after, P_after,
            )
            live_waits_after = W.live_copies
            if W.live_copies > 0 and ((not cfg.mandatory_tenpai) or cfg.rinshan_bypasses_tenpai):
                nt = self.n_tiles
                rem_sum = sum(
                    max(0, 4 - max(u_after[k], om_after[k]) - c_after[k])
                    for k in range(nt)
                ) - 4 * self.opp_hidden_ankans
                denom = float(max(W.live_copies, max(1, rem_sum)))
                p_rinshan = min(1.0, W.live_copies / denom)
                r_mult = 1.0 if is_flat else float(max(1, cfg.yaku_rinshan_mult))
                eff_f = W.weighted_mult_draw * r_mult
                if cfg.max_multiplier is not None and eff_f > cfg.max_multiplier:
                    eff_f = float(cfg.max_multiplier)
                ev_rinshan = p_rinshan * 3.0 * U * eff_f

        ev_after, p_win_after = fast_core.v2_eval13_c34(
            c_after, om_after, u_after, n_melds_after, suits_mask_after, P_after,
        )

        # Apples-to-apples risk adjustment against active opponent threats (matching ev_no_gang!)
        # Only divide by gamma when sh_after >= 1 (0-shanten v2_locked_tenpai_ev has no leading gamma)
        cont_net = (ev_after / max(0.78, self.gamma)) if sh_after >= 1 else ev_after
        if self.enable_defense and threat is not None:
            total_p_tp, weighted_push_cost, locked_avg_f_sum = threat
            if total_p_tp > 0.0:
                if sh_after == 0 and live_waits_after > 0:
                    cont_future_di = (1.0 - p_win_after) * 0.22 * U * locked_avg_f_sum
                else:
                    sh_eff = max(1, sh_after)
                    step_prob = min(0.65, 0.14 * sh_eff * total_p_tp)
                    cont_future_di = (1.0 - p_win_after) * step_prob * (
                        weighted_push_cost / max(1.0, total_p_tp)
                    )
                cont_tsumo_save = p_win_after * 0.22 * U * locked_avg_f_sum
                # Forced discard risk after drawing replacement tile
                disc_risk = 0.0
                if u_after_list is not None:
                    e_rl, _, _, _ = self._estimate_opp_risks(c_after, u_after_list)
                    live_losses = [e_rl[i] for i in range(self.n_tiles) if c_after[i] > 0]
                    if live_losses:
                        disc_risk = min(live_losses)
                cont_net = cont_net + cont_tsumo_save - cont_future_di - disc_risk

        ev_cont = (1.0 - p_rinshan) * cont_net
        return ev_rinshan, p_rinshan, ev_cont

    def respond_peng(self, tile_val, context=None):
        """Exact zero-sum EV peng decision (yaku synergy, post-meld defense, low tenpai flex)."""
        self._flush_self_discard_safe()
        if (not self.enable_meld) or (not self._can_peng(tile_val)):
            return False

        self._sync_own_melds()
        n_melds = len(self.melds)
        c13 = self._cur_c34()
        om34 = self._own_meld_c34()
        u34 = self._used_c34()
        t_idx = _T2I[tile_val]
        nt = self.n_tiles
        U = float(max(1, self.cfg.base_win_unit))

        # 1. EV if we PASS (offered tile joins table discards)
        u34[t_idx] += 1
        P_pass = self._build_v2_params(assume_locked=True)
        ev_pass, pw_pass = fast_core.v2_eval13_c34(
            c13, om34, u34, n_melds, self.own_meld_suits_mask, P_pass,
        )
        u34[t_idx] -= 1

        # 2. EV if we PENG (remove 2 from closed hand, add 3 to melds & used, pick best discard)
        c_after = fast_core._CInt34()
        om_after = fast_core._CInt34()
        u_after = fast_core._CInt34()
        u_after_list = [0] * 34
        for i in range(34):
            c_after[i] = c13[i]
            om_after[i] = om34[i]
            u_after[i] = u34[i]
            u_after_list[i] = self.used[i]
        c_after[t_idx] -= 2
        om_after[t_idx] += 3
        u_after[t_idx] += 3
        u_after_list[t_idx] += 3
        new_suits_mask = self.own_meld_suits_mask | (1 << _suit_of_idx(t_idx))

        P_peng = self._build_v2_params(assume_locked=True, allow_7p_override=False)
        out_ev, _out_has_w, out_live_w, out_p_win = fast_core.v2_score_discards_c34(
            c_after, om_after, u_after, n_melds + 1, new_suits_mask, P_peng,
        )
        e_ron_loss, p_ron_any, _e_daiminkan, threat = self._estimate_opp_risks(c_after, u_after_list)
        total_p_tp, weighted_push_cost, locked_avg_f_sum = threat

        # Apples-to-apples locked defense adjustment on PASS (floored at 0.0 for fold option)
        ev_pass_net = ev_pass
        if self.enable_defense and total_p_tp > 0.0:
            lib = fast_core._get_lib()
            allow_7p_i = 1 if (self.cfg.allow_seven_pairs and n_melds == 0) else 0
            sh_pass = max(1, int(lib.fc_shanten(c13, n_melds, allow_7p_i)))
            step_prob_pass = min(0.65, 0.14 * sh_pass * total_p_tp)
            pass_future_di = (1.0 - pw_pass) * step_prob_pass * (
                weighted_push_cost / max(1.0, total_p_tp)
            )
            ev_pass_net = max(
                0.0,
                ev_pass + pw_pass * 0.22 * U * locked_avg_f_sum - pass_future_di,
            )

        best_peng = -1e18
        best_enters_tenpai = False
        for i in range(nt):
            if c_after[i] <= 0:
                continue
            surv = 1.0 - p_ron_any[i]
            enters_tp = (out_live_w[i] > 0)
            future_di = 0.0
            tsumo_save = 0.0
            if self.enable_defense and total_p_tp > 0.0:
                if enters_tp:
                    future_di = (1.0 - out_p_win[i]) * 0.22 * U * locked_avg_f_sum
                else:
                    future_di = (1.0 - out_p_win[i]) * min(0.50, 0.16 * total_p_tp) * (
                        weighted_push_cost / max(1.0, total_p_tp)
                    )
                tsumo_save = out_p_win[i] * 0.22 * U * locked_avg_f_sum
            val = surv * (out_ev[i] + tsumo_save - future_di) - e_ron_loss[i]
            if val > best_peng:
                best_peng = val
                best_enters_tenpai = enters_tp

        # Low flexibility cost when penging straight into live tenpai!
        if best_enters_tenpai:
            flex_cost = 0.05 * U
        else:
            rem_frac = min(1.0, self.wall_rem / max(1.0, float(self._init_wall_rem)))
            flex_cost = U * (0.11 + 0.10 * n_melds) * (0.45 + 0.55 * rem_frac)
            if self.enable_defense and self.locked_opps:
                flex_cost += 0.08 * len(self.locked_opps) * U

        # Live-buhang option value when 4th copy is still unseen before penging
        buhang_opt = 0.0
        can_buhang_later = (
            (not best_enters_tenpai)
            or (not self.cfg.mandatory_tenpai)
            or (self.cfg.tenpai_gang_mode != 'none')
        )
        if (self.cfg.allow_buhang and self.cfg.buhang_score_each > 0
                and self.enable_self_gang and can_buhang_later
                and self.used[t_idx] == 0 and c13[t_idx] == 2 and self.wall_rem > 0):
            rem_after = (
                sum(max(0, 4 - c_after[k] - u_after_list[k]) for k in range(nt))
                - 4 * self.opp_hidden_ankans
            )
            p_1 = min(1.0, 1.0 / float(max(1, rem_after)))
            q_1 = 1.0 - p_1
            denom_s = p_1 + q_1 * (1.0 - self.gamma)
            if denom_s > 0.0:
                rounds = max(1, self.wall_rem // 4)
                hit_1 = (p_1 / denom_s) * (1.0 - (self.gamma * q_1) ** rounds)
                buhang_opt = 0.40 * hit_1 * float(3 * self.cfg.buhang_score_each)

        return (best_peng + buhang_opt - flex_cost) > ev_pass_net

    def respond_gang(self, tile_val, context=None):
        """Exact zero-sum EV daiminkan decision (+3 gang score, rinshan EV, post-meld risk)."""
        self._flush_self_discard_safe()
        if (not self.enable_meld) or (not self._can_gang(tile_val)):
            return False
        cfg = self.cfg
        if cfg.forbid_gang_on_empty_wall and self.wall_rem <= 0:
            return False

        self._sync_own_melds()
        n_melds = len(self.melds)
        c13 = self._cur_c34()
        om34 = self._own_meld_c34()
        u34 = self._used_c34()
        t_idx = _T2I[tile_val]
        U = float(max(1, cfg.base_win_unit))

        # 1. EV if we PASS
        u34[t_idx] += 1
        P_pass = self._build_v2_params(assume_locked=True)
        ev_pass, _ = fast_core.v2_eval13_c34(
            c13, om34, u34, n_melds, self.own_meld_suits_mask, P_pass,
        )
        u34[t_idx] -= 1

        # 2. EV if we DAIMINKAN
        c_after = fast_core._CInt34()
        om_after = fast_core._CInt34()
        u_after = fast_core._CInt34()
        u_after_list = [0] * 34
        for i in range(34):
            c_after[i] = c13[i]
            om_after[i] = om34[i]
            u_after[i] = u34[i]
            u_after_list[i] = self.used[i]
        c_after[t_idx] -= 3
        om_after[t_idx] += 4
        u_after[t_idx] += 4
        u_after_list[t_idx] += 4
        new_suits_mask = self.own_meld_suits_mask | (1 << _suit_of_idx(t_idx))

        ev_rinshan, _p_r, ev_cont = self._rinshan_and_cont_ev(
            c_after, om_after, u_after, n_melds + 1, new_suits_mask,
        )

        # Post-replacement forced discard risk if opponents are locked
        disc_risk = 0.0
        if self.enable_defense and (self.locked_opps or not cfg.mandatory_tenpai):
            e_rl, _, _, (tot_tp, _, _) = self._estimate_opp_risks(c_after, u_after_list)
            if tot_tp > 0.25:
                live_losses = [e_rl[i] for i in range(self.n_tiles) if c_after[i] > 0]
                if live_losses:
                    disc_risk = min(live_losses)

        lib = fast_core._get_lib()
        sh_after = int(lib.fc_shanten_general(c_after, n_melds + 1))
        flex_cost = (0.08 * U) if sh_after == 0 else (U * (0.18 + 0.10 * n_melds))
        gang_pts = float(cfg.daiminkan_score)

        ev_gang = gang_pts + ev_rinshan + ev_cont - disc_risk - flex_cost
        return ev_gang > ev_pass

    def choose_self_gang(self, candidates, context=None):
        """Exact zero-sum EV ankan (+6) & buhang (+3 with exact rem[t]==0 chankan) + best_d cache."""
        self._cached_next = None
        if (not self.enable_self_gang) or (not candidates):
            return None

        best_d, ev_no_gang, (_, e_ron_loss, _, threat) = self._evaluate_discard_decision()
        # Cache best_d so next() does zero duplicate work if we decline ganging!
        self._cached_next = (tuple(sorted(self.cur)), self.wall_rem, len(self.melds), best_d)

        cfg = self.cfg
        U = float(max(1, cfg.base_win_unit))
        n_melds = len(self.melds)
        c14 = self._cur_c34()
        om34 = self._own_meld_c34()
        u34 = self._used_c34()
        nt = self.n_tiles
        total_p_tp, _, _ = threat

        best_cand = None
        best_cand_ev = ev_no_gang

        for gtype, tile_val in candidates:
            t_idx = _T2I[tile_val]

            if gtype == 'ankan':
                if c14[t_idx] < 4:
                    continue
                gang_pts = float(3 * cfg.ankan_score_each)  # +6 in jinbei_v2

                # Safe-tile loss check when folding against locked opponent(s)
                safe_loss_pen = 0.0
                if self.enable_defense and total_p_tp > 0.25 and ev_no_gang < self.betaori_threshold * U:
                    if e_ron_loss[t_idx] < 0.05 * U:
                        other_safe = sum(
                            c14[i] for i in range(nt)
                            if i != t_idx and c14[i] > 0 and e_ron_loss[i] < 0.05 * U
                        )
                        if other_safe == 0:
                            safe_loss_pen = 2.5 * total_p_tp * U
                        elif other_safe == 1:
                            safe_loss_pen = 1.0 * total_p_tp * U

                c_after = fast_core._CInt34()
                om_after = fast_core._CInt34()
                u_after = fast_core._CInt34()
                u_after_list = [0] * 34
                for i in range(34):
                    c_after[i] = c14[i]
                    om_after[i] = om34[i]
                    u_after[i] = u34[i]
                    u_after_list[i] = self.used[i]
                c_after[t_idx] -= 4
                om_after[t_idx] += 4
                u_after[t_idx] += 4
                u_after_list[t_idx] += 4
                new_suits_mask = self.own_meld_suits_mask | (1 << _suit_of_idx(t_idx))

                ev_rinshan, _p_r, ev_cont = self._rinshan_and_cont_ev(
                    c_after, om_after, u_after, n_melds + 1, new_suits_mask,
                    threat=threat, u_after_list=u_after_list,
                )
                # Ankan is chankan-immune in v2 (allow_chankan_ankan=False) and hidden
                ev_cand = gang_pts + ev_rinshan + ev_cont - safe_loss_pen - 0.10 * U

            elif gtype == 'buhang':
                if c14[t_idx] < 1:
                    continue
                gang_pts = float(3 * cfg.buhang_score_each)  # +3 in jinbei_v2
                p_chankan, e_chankan_loss = self.estimate_buhang_chankan_risk(
                    tile_val, c_hand=c14, u_arr=self.used,
                )

                c_after = fast_core._CInt34()
                om_after = fast_core._CInt34()
                u_after = fast_core._CInt34()
                u_after_list = [0] * 34
                for i in range(34):
                    c_after[i] = c14[i]
                    om_after[i] = om34[i]
                    u_after[i] = u34[i]
                    u_after_list[i] = self.used[i]
                c_after[t_idx] -= 1
                om_after[t_idx] += 1
                u_after[t_idx] += 1
                u_after_list[t_idx] += 1

                ev_rinshan, _p_r, ev_cont = self._rinshan_and_cont_ev(
                    c_after, om_after, u_after, n_melds, self.own_meld_suits_mask,
                    threat=threat, u_after_list=u_after_list,
                )
                # If chankan occurs, buhang is voided (0 gang pts) and we pay -e_chankan_loss!
                ev_cand = (
                    (1.0 - p_chankan) * (gang_pts + ev_rinshan + ev_cont)
                    - e_chankan_loss
                    - 0.05 * U
                )
            else:
                continue

            if ev_cand > best_cand_ev + 1e-12:
                best_cand_ev = ev_cand
                best_cand = (gtype, tile_val)

        if best_cand is not None:
            self._cached_next = None
        return best_cand

    # ------------------------------------------------------------------
    # Read-only debug introspection (zero overhead when not called)
    # ------------------------------------------------------------------

    def _compute_hand_shanten(self, c_arr, n_melds):
        """Return multi-target shanten breakdown for closed tile counts `c_arr`."""
        lib = fast_core._get_lib()
        allow_7p_i = 1 if (self.cfg.allow_seven_pairs and n_melds == 0) else 0
        sh_gen = int(lib.fc_shanten_general(c_arr, n_melds))
        sh_7p = int(lib.fc_shanten_7p(c_arr, n_melds)) if allow_7p_i else 99
        sh_tt = int(lib.fc_shanten_toitoi_v2(
            c_arr, n_melds, int(bool(self.has_chi)), self.n_tiles,
        ))
        best_qys = 99
        best_qys_s = None
        for s in range(3):
            q = int(lib.fc_shanten_chinitsu(
                c_arr, n_melds, self.own_meld_suits_mask, s, allow_7p_i,
            ))
            if q < best_qys:
                best_qys = q
                best_qys_s = s
        qys_suit = (
            _SUIT_NAMES[best_qys_s]
            if (best_qys_s is not None and best_qys < 99)
            else None
        )
        return {
            'general': sh_gen,
            'seven_pairs': sh_7p,
            'toitoi': sh_tt,
            'chinitsu': best_qys,
            'chinitsu_suit': qys_suit,
        }

    def debug_discard_analysis(self):
        """Read-only full breakdown mirroring `_evaluate_discard_decision()` exactly."""
        self._sync_own_melds()
        c14 = self._cur_c34()
        om34 = self._own_meld_c34()
        u34 = self._used_c34()
        n_melds = len(self.melds)
        nt = self.n_tiles
        P = self._build_v2_params(assume_locked=True)

        hand_shanten = self._compute_hand_shanten(c14, n_melds)

        out_ev, out_has_wait, out_live_waits, out_p_win = fast_core.v2_score_discards_c34(
            c14, om34, u34, n_melds, self.own_meld_suits_mask, P,
        )

        lib = fast_core._get_lib()
        allow_7p_i = 1 if (self.cfg.allow_seven_pairs and n_melds == 0) else 0
        disc_sh = [99] * 34
        disc_sh_detail = [None] * 34
        for i in range(nt):
            if c14[i] <= 0:
                continue
            c14[i] -= 1
            sh_gen_i = int(lib.fc_shanten_general(c14, n_melds))
            sh_7p_i = int(lib.fc_shanten_7p(c14, n_melds)) if allow_7p_i else 99
            sh_i = sh_gen_i if sh_gen_i < sh_7p_i else sh_7p_i
            sh_tt_i = int(lib.fc_shanten_toitoi_v2(
                c14, n_melds, int(bool(self.has_chi)), nt,
            ))
            sh_qys_i = min(
                int(lib.fc_shanten_chinitsu(
                    c14, n_melds, self.own_meld_suits_mask, s, allow_7p_i,
                ))
                for s in range(3)
            )
            disc_sh[i] = sh_i
            disc_sh_detail[i] = {
                'min': sh_i,
                'gen': sh_gen_i,
                '7p': sh_7p_i,
                'tt': sh_tt_i,
                'qys': sh_qys_i,
            }
            if sh_i == 0 and out_live_waits[i] == 0 and self.wall_rem > 0:
                u34[i] += 1
                stay_ev = fast_core.v2_tenpai_stay_eval13_c34(
                    c14, om34, u34, n_melds, self.own_meld_suits_mask, P,
                )
                u34[i] -= 1
                if stay_ev > out_ev[i]:
                    out_ev[i] = stay_ev
            c14[i] += 1

        e_ron_loss, p_ron_any, e_daiminkan, threat = self._estimate_opp_risks(c14, self.used)
        total_p_tp, weighted_push_cost, locked_avg_f_sum = threat
        U = float(max(1, self.cfg.base_win_unit))

        ev_push = [-1e18] * 34
        future_di_arr = [0.0] * 34
        tsumo_save_arr = [0.0] * 34
        best_push_idx = -1
        best_push_val = -1e18

        for i in range(nt):
            if c14[i] <= 0:
                continue
            ev_win = out_ev[i]
            p_win = out_p_win[i]
            surv = 1.0 - p_ron_any[i]

            future_di = 0.0
            opp_tsumo_save = 0.0
            if self.enable_defense and total_p_tp > 0.0:
                if disc_sh[i] == 0 and out_live_waits[i] > 0:
                    future_di = (1.0 - p_win) * 0.22 * U * locked_avg_f_sum
                else:
                    sh_eff = max(1, disc_sh[i])
                    step_prob = min(0.65, 0.14 * sh_eff * total_p_tp)
                    future_di = (1.0 - p_win) * step_prob * (
                        weighted_push_cost / max(1.0, total_p_tp)
                    )
                opp_tsumo_save = p_win * 0.22 * U * locked_avg_f_sum

            future_di_arr[i] = future_di
            tsumo_save_arr[i] = opp_tsumo_save
            val = surv * (ev_win + opp_tsumo_save - future_di) - e_ron_loss[i] - e_daiminkan[i]
            ev_push[i] = val
            if val > best_push_val + 1e-12 or (abs(val - best_push_val) <= 1e-12 and i > best_push_idx):
                best_push_val = val
                best_push_idx = i

        chosen_idx = best_push_idx
        is_betaori = False
        min_loss = 1e18
        betaori_scores = {}
        betaori_losses = {}
        if (self.enable_defense and self.enable_betaori
                and total_p_tp > 0.25
                and best_push_val < self.betaori_threshold * U):
            for i in range(nt):
                if c14[i] <= 0:
                    continue
                li = e_ron_loss[i] + 0.5 * e_daiminkan[i]
                betaori_losses[i] = li
                if li < min_loss:
                    min_loss = li

            best_fold_idx = -1
            best_fold_score = -1e18
            for i in range(nt):
                if c14[i] <= 0:
                    continue
                li = betaori_losses[i]
                if li <= min_loss + 0.02 * U:
                    vis_i = c14[i] + self.used[i]
                    sc = -li * 10.0 + 0.25 * out_ev[i] + 0.005 * vis_i
                    betaori_scores[i] = sc
                    if sc > best_fold_score + 1e-12 or (abs(sc - best_fold_score) <= 1e-12 and i > best_fold_idx):
                        best_fold_score = sc
                        best_fold_idx = i
            if best_fold_idx >= 0:
                is_betaori = True
                chosen_idx = best_fold_idx

        present_idxs = [i for i in range(nt) if c14[i] > 0]
        if is_betaori:
            def _rank_key(idx):
                if idx == chosen_idx:
                    return (0, 0.0, 0.0, -idx)
                if idx in betaori_scores:
                    return (1, -betaori_scores[idx], 0.0, -idx)
                return (2, betaori_losses[idx], -ev_push[idx], -idx)
        else:
            def _rank_key(idx):
                return (0 if idx == chosen_idx else 1, -ev_push[idx], -idx)

        present_idxs.sort(key=_rank_key)

        has_locked = bool(self.locked_opps)
        candidates = []
        for i in present_idxs:
            is_rec = (i == chosen_idx)
            tags = []
            if is_rec:
                tags.append('推荐')
            if has_locked and all(
                bool((self.post_lock_safe_mask.get(k, 0) >> i) & 1)
                for k in self.locked_opps
            ):
                tags.append('绝对安牌')
            if total_p_tp > 0.0 and p_ron_any[i] < 0.015:
                tags.append('安全')
            if p_ron_any[i] >= 0.12:
                tags.append('高危')
            if disc_sh[i] == 0 and out_live_waits[i] > 0:
                tags.append('听牌')
            elif disc_sh[i] == 0 and bool(out_has_wait[i]) and out_live_waits[i] == 0:
                tags.append('空听')

            candidates.append({
                'tile': int(_I2T[i]),
                'shanten': disc_sh_detail[i],
                'ev_off': float(out_ev[i]),
                'p_win': float(out_p_win[i]),
                'p_ron': float(p_ron_any[i]),
                'e_ron_loss': float(e_ron_loss[i]),
                'e_daiminkan': float(e_daiminkan[i]),
                'future_di': float(future_di_arr[i]),
                'tsumo_save': float(tsumo_save_arr[i]),
                'ev_push': float(ev_push[i]),
                'live_waits': int(out_live_waits[i]),
                'has_legal_wait': bool(out_has_wait[i]),
                'tags': tags,
                'is_recommended': is_rec,
            })

        return {
            'mode': 'BETAORI' if is_betaori else 'PUSH',
            'best_push_ev': float(best_push_val) if best_push_idx >= 0 else 0.0,
            'betaori_threshold': float(self.betaori_threshold * U),
            'recommended_tile': int(_I2T[chosen_idx]) if chosen_idx >= 0 else None,
            'threat': {
                'total_p_tp': float(total_p_tp),
                'weighted_push_cost': float(weighted_push_cost),
                'locked_avg_f_sum': float(locked_avg_f_sum),
            },
            'hand_shanten': hand_shanten,
            'discard_candidates': candidates,
        }

    def debug_self_gang_analysis(self, candidates):
        """Read-only full breakdown mirroring `choose_self_gang()` exactly."""
        if not candidates:
            return []

        _best_d, ev_no_gang, (_, e_ron_loss, _, threat) = self._evaluate_discard_decision()

        cfg = self.cfg
        U = float(max(1, cfg.base_win_unit))
        n_melds = len(self.melds)
        c14 = self._cur_c34()
        om34 = self._own_meld_c34()
        u34 = self._used_c34()
        nt = self.n_tiles
        total_p_tp, _, _ = threat

        best_cand = None
        best_cand_ev = ev_no_gang
        rows = []

        for gtype, tile_val in candidates:
            t_idx = _T2I[tile_val]

            if gtype == 'ankan':
                if c14[t_idx] < 4:
                    continue
                gang_pts = float(3 * cfg.ankan_score_each)
                p_chankan = 0.0
                e_chankan_loss = 0.0

                safe_loss_pen = 0.0
                if self.enable_defense and total_p_tp > 0.25 and ev_no_gang < self.betaori_threshold * U:
                    if e_ron_loss[t_idx] < 0.05 * U:
                        other_safe = sum(
                            c14[i] for i in range(nt)
                            if i != t_idx and c14[i] > 0 and e_ron_loss[i] < 0.05 * U
                        )
                        if other_safe == 0:
                            safe_loss_pen = 2.5 * total_p_tp * U
                        elif other_safe == 1:
                            safe_loss_pen = 1.0 * total_p_tp * U

                c_after = fast_core._CInt34()
                om_after = fast_core._CInt34()
                u_after = fast_core._CInt34()
                u_after_list = [0] * 34
                for i in range(34):
                    c_after[i] = c14[i]
                    om_after[i] = om34[i]
                    u_after[i] = u34[i]
                    u_after_list[i] = self.used[i]
                c_after[t_idx] -= 4
                om_after[t_idx] += 4
                u_after[t_idx] += 4
                u_after_list[t_idx] += 4
                new_suits_mask = self.own_meld_suits_mask | (1 << _suit_of_idx(t_idx))

                ev_rinshan, _p_r, ev_cont = self._rinshan_and_cont_ev(
                    c_after, om_after, u_after, n_melds + 1, new_suits_mask,
                    threat=threat, u_after_list=u_after_list,
                )
                ev_cand = gang_pts + ev_rinshan + ev_cont - safe_loss_pen - 0.10 * U

            elif gtype == 'buhang':
                if c14[t_idx] < 1:
                    continue
                gang_pts = float(3 * cfg.buhang_score_each)
                p_chankan, e_chankan_loss = self.estimate_buhang_chankan_risk(
                    tile_val, c_hand=c14, u_arr=self.used,
                )

                c_after = fast_core._CInt34()
                om_after = fast_core._CInt34()
                u_after = fast_core._CInt34()
                u_after_list = [0] * 34
                for i in range(34):
                    c_after[i] = c14[i]
                    om_after[i] = om34[i]
                    u_after[i] = u34[i]
                    u_after_list[i] = self.used[i]
                c_after[t_idx] -= 1
                om_after[t_idx] += 1
                u_after[t_idx] += 1
                u_after_list[t_idx] += 1

                ev_rinshan, _p_r, ev_cont = self._rinshan_and_cont_ev(
                    c_after, om_after, u_after, n_melds, self.own_meld_suits_mask,
                    threat=threat, u_after_list=u_after_list,
                )
                ev_cand = (
                    (1.0 - p_chankan) * (gang_pts + ev_rinshan + ev_cont)
                    - e_chankan_loss
                    - 0.05 * U
                )
            else:
                continue

            if self.enable_self_gang and ev_cand > best_cand_ev + 1e-12:
                best_cand_ev = ev_cand
                best_cand = (gtype, tile_val)

            rows.append({
                'type': gtype,
                'tile': int(tile_val),
                'gang_pts': float(gang_pts),
                'p_chankan': float(p_chankan),
                'e_chankan_loss': float(e_chankan_loss),
                'ev_rinshan': float(ev_rinshan),
                'ev_cont': float(ev_cont),
                'ev_total': float(ev_cand),
                'ev_no_gang': float(ev_no_gang),
                'recommended': False,
            })

        if best_cand is not None:
            for row in rows:
                if (row['type'], row['tile']) == best_cand:
                    row['recommended'] = True
                    break

        return rows

    def debug_tenpai_analysis(self, hand):
        """Read-only full breakdown mirroring `declare_tenpai()` exactly."""
        self._sync_own_melds()
        c13 = fast_core.tiles_to_c34(hand)
        om34 = self._own_meld_c34()
        u34 = self._used_c34()
        n_melds = len(self.melds)
        cfg = self.cfg
        U = float(max(1, cfg.base_win_unit))

        P_lock = self._build_v2_params(assume_locked=True)
        W = fast_core.v2_waits_c34(
            c13, om34, u34, n_melds, self.own_meld_suits_mask, P_lock,
        )

        waits = []
        for t in range(self.n_tiles):
            if W.wait_mult[t] > 0:
                own_m = om34[t]
                vis_ext = u34[t] if u34[t] > own_m else own_m
                live = max(0, 4 - vis_ext - c13[t])
                waits.append({
                    'tile': int(_I2T[t]),
                    'live': int(live),
                    'mult': int(W.wait_mult[t]),
                })

        ev_lock, p_win_lock = fast_core.v2_eval13_c34(
            c13, om34, u34, n_melds, self.own_meld_suits_mask, P_lock,
        )

        locked_avg_f_sum = 0.0
        if self.enable_defense and self.locked_opps:
            for p in self.locked_opps:
                _, _, _, _, _, _, avg_f, _ = self._opp_profile(p)
                locked_avg_f_sum += avg_f

        locked_di = (1.0 - p_win_lock) * 0.22 * U * locked_avg_f_sum
        tsumo_save = p_win_lock * 0.22 * U * locked_avg_f_sum
        noten_bonus = (0.8 * U) if (cfg.draw_noten_penalty and self.wall_rem <= 8) else 0.0
        ev_lock_net = ev_lock + tsumo_save - locked_di + noten_bonus

        has_fold = bool(self.enable_defense and self.enable_betaori and self.locked_opps)
        ev_fold_val = (-0.15 * U) if has_fold else -1e9
        ev_fold_out = float(-0.15 * U) if has_fold else None

        if cfg.mandatory_tenpai:
            ev_alt_label = '继续改听(EV_upgrade)'
            ev_upgrade = fast_core.v2_tenpai_stay_eval13_c34(
                c13, om34, u34, n_melds, self.own_meld_suits_mask, P_lock,
            )
            stay_di = 0.14 * (3.0 if cfg.yibaosan_enabled else 1.0) * U * locked_avg_f_sum
            ev_alt_net = float(ev_upgrade - stay_di)
        else:
            ev_alt_label = '默听(EV_damaten)'
            P_dama = self._build_v2_params(assume_locked=False)
            ev_dama, p_win_dama = fast_core.v2_eval13_c34(
                c13, om34, u34, n_melds, self.own_meld_suits_mask, P_dama,
            )
            dama_flex = 0.08 * U + (0.15 * U if self.locked_opps else 0.0)
            ev_alt_net = float(
                ev_dama + p_win_dama * 0.22 * U * locked_avg_f_sum + dama_flex
            )

        # Exact recommendation matching declare_tenpai()
        if not self.enable_smart_tenpai:
            rec = True
        elif W.live_copies <= 0:
            rec = bool(cfg.draw_noten_penalty and self.wall_rem <= 4)
        elif cfg.mandatory_tenpai and W.live_copies >= 3 and len(self.locked_opps) == 0:
            rec = True
        elif cfg.mandatory_tenpai:
            if W.live_copies >= 3 and ev_lock_net >= -0.05 * U:
                rec = True
            elif ev_lock_net < ev_fold_val:
                rec = False
            elif self.wall_rem <= 4:
                rec = True
            else:
                rec = bool((ev_lock_net + 0.08 * U) >= ev_alt_net)
        else:
            rec = bool(ev_lock_net >= max(ev_alt_net, ev_fold_val))

        return {
            'waits': waits,
            'live_copies': int(W.live_copies),
            'ev_lock_net': float(ev_lock_net),
            'ev_alt_label': ev_alt_label,
            'ev_alt_net': float(ev_alt_net),
            'ev_fold': ev_fold_out,
            'recommended_declare': rec,
        }

    def debug_peng_analysis(self, tile_val):
        """Read-only full breakdown mirroring `respond_peng()` exactly."""
        saved_pending = self._pending_self_discard_safe
        saved_mask = dict(self.post_lock_safe_mask)
        try:
            self._flush_self_discard_safe()
            if (not self.enable_meld) or (not self._can_peng(tile_val)):
                return {
                    'kind': 'peng',
                    'tile': int(tile_val),
                    'ev_pass_net': 0.0,
                    'ev_claim_net': 0.0,
                    'flex_cost': 0.0,
                    'buhang_opt': 0.0,
                    'enters_tenpai': False,
                    'recommended': False,
                }

            self._sync_own_melds()
            n_melds = len(self.melds)
            c13 = self._cur_c34()
            om34 = self._own_meld_c34()
            u34 = self._used_c34()
            t_idx = _T2I[tile_val]
            nt = self.n_tiles
            U = float(max(1, self.cfg.base_win_unit))

            u34[t_idx] += 1
            P_pass = self._build_v2_params(assume_locked=True)
            ev_pass, pw_pass = fast_core.v2_eval13_c34(
                c13, om34, u34, n_melds, self.own_meld_suits_mask, P_pass,
            )
            u34[t_idx] -= 1

            c_after = fast_core._CInt34()
            om_after = fast_core._CInt34()
            u_after = fast_core._CInt34()
            u_after_list = [0] * 34
            for i in range(34):
                c_after[i] = c13[i]
                om_after[i] = om34[i]
                u_after[i] = u34[i]
                u_after_list[i] = self.used[i]
            c_after[t_idx] -= 2
            om_after[t_idx] += 3
            u_after[t_idx] += 3
            u_after_list[t_idx] += 3
            new_suits_mask = self.own_meld_suits_mask | (1 << _suit_of_idx(t_idx))

            P_peng = self._build_v2_params(assume_locked=True, allow_7p_override=False)
            out_ev, _out_has_w, out_live_w, out_p_win = fast_core.v2_score_discards_c34(
                c_after, om_after, u_after, n_melds + 1, new_suits_mask, P_peng,
            )
            e_ron_loss, p_ron_any, _e_daiminkan, threat = self._estimate_opp_risks(
                c_after, u_after_list,
            )
            total_p_tp, weighted_push_cost, locked_avg_f_sum = threat

            ev_pass_net = ev_pass
            if self.enable_defense and total_p_tp > 0.0:
                lib = fast_core._get_lib()
                allow_7p_i = 1 if (self.cfg.allow_seven_pairs and n_melds == 0) else 0
                sh_pass = max(1, int(lib.fc_shanten(c13, n_melds, allow_7p_i)))
                step_prob_pass = min(0.65, 0.14 * sh_pass * total_p_tp)
                pass_future_di = (1.0 - pw_pass) * step_prob_pass * (
                    weighted_push_cost / max(1.0, total_p_tp)
                )
                ev_pass_net = max(
                    0.0,
                    ev_pass + pw_pass * 0.22 * U * locked_avg_f_sum - pass_future_di,
                )

            best_peng = -1e18
            best_enters_tenpai = False
            for i in range(nt):
                if c_after[i] <= 0:
                    continue
                surv = 1.0 - p_ron_any[i]
                enters_tp = (out_live_w[i] > 0)
                future_di = 0.0
                tsumo_save = 0.0
                if self.enable_defense and total_p_tp > 0.0:
                    if enters_tp:
                        future_di = (1.0 - out_p_win[i]) * 0.22 * U * locked_avg_f_sum
                    else:
                        future_di = (1.0 - out_p_win[i]) * min(0.50, 0.16 * total_p_tp) * (
                            weighted_push_cost / max(1.0, total_p_tp)
                        )
                    tsumo_save = out_p_win[i] * 0.22 * U * locked_avg_f_sum
                val = surv * (out_ev[i] + tsumo_save - future_di) - e_ron_loss[i]
                if val > best_peng:
                    best_peng = val
                    best_enters_tenpai = enters_tp

            if best_enters_tenpai:
                flex_cost = 0.05 * U
            else:
                rem_frac = min(1.0, self.wall_rem / max(1.0, float(self._init_wall_rem)))
                flex_cost = U * (0.11 + 0.10 * n_melds) * (0.45 + 0.55 * rem_frac)
                if self.enable_defense and self.locked_opps:
                    flex_cost += 0.08 * len(self.locked_opps) * U

            buhang_opt = 0.0
            can_buhang_later = (
                (not best_enters_tenpai)
                or (not self.cfg.mandatory_tenpai)
                or (self.cfg.tenpai_gang_mode != 'none')
            )
            if (self.cfg.allow_buhang and self.cfg.buhang_score_each > 0
                    and self.enable_self_gang and can_buhang_later
                    and self.used[t_idx] == 0 and c13[t_idx] == 2 and self.wall_rem > 0):
                rem_after = (
                    sum(max(0, 4 - c_after[k] - u_after_list[k]) for k in range(nt))
                    - 4 * self.opp_hidden_ankans
                )
                p_1 = min(1.0, 1.0 / float(max(1, rem_after)))
                q_1 = 1.0 - p_1
                denom_s = p_1 + q_1 * (1.0 - self.gamma)
                if denom_s > 0.0:
                    rounds = max(1, self.wall_rem // 4)
                    hit_1 = (p_1 / denom_s) * (1.0 - (self.gamma * q_1) ** rounds)
                    buhang_opt = 0.40 * hit_1 * float(3 * self.cfg.buhang_score_each)

            ev_claim_net = best_peng + buhang_opt - flex_cost
            return {
                'kind': 'peng',
                'tile': int(tile_val),
                'ev_pass_net': float(ev_pass_net),
                'ev_claim_net': float(ev_claim_net),
                'flex_cost': float(flex_cost),
                'buhang_opt': float(buhang_opt),
                'enters_tenpai': bool(best_enters_tenpai),
                'recommended': bool(ev_claim_net > ev_pass_net),
            }
        finally:
            self._pending_self_discard_safe = saved_pending
            self.post_lock_safe_mask = saved_mask

    def debug_gang_analysis(self, tile_val):
        """Read-only full breakdown mirroring `respond_gang()` exactly."""
        saved_pending = self._pending_self_discard_safe
        saved_mask = dict(self.post_lock_safe_mask)
        try:
            self._flush_self_discard_safe()
            cfg = self.cfg
            if ((not self.enable_meld)
                    or (not self._can_gang(tile_val))
                    or (cfg.forbid_gang_on_empty_wall and self.wall_rem <= 0)):
                return {
                    'kind': 'gang',
                    'tile': int(tile_val),
                    'ev_pass_net': 0.0,
                    'ev_claim_net': 0.0,
                    'flex_cost': 0.0,
                    'buhang_opt': 0.0,
                    'enters_tenpai': False,
                    'recommended': False,
                }

            self._sync_own_melds()
            n_melds = len(self.melds)
            c13 = self._cur_c34()
            om34 = self._own_meld_c34()
            u34 = self._used_c34()
            t_idx = _T2I[tile_val]
            U = float(max(1, cfg.base_win_unit))

            u34[t_idx] += 1
            P_pass = self._build_v2_params(assume_locked=True)
            ev_pass, _ = fast_core.v2_eval13_c34(
                c13, om34, u34, n_melds, self.own_meld_suits_mask, P_pass,
            )
            u34[t_idx] -= 1

            c_after = fast_core._CInt34()
            om_after = fast_core._CInt34()
            u_after = fast_core._CInt34()
            u_after_list = [0] * 34
            for i in range(34):
                c_after[i] = c13[i]
                om_after[i] = om34[i]
                u_after[i] = u34[i]
                u_after_list[i] = self.used[i]
            c_after[t_idx] -= 3
            om_after[t_idx] += 4
            u_after[t_idx] += 4
            u_after_list[t_idx] += 4
            new_suits_mask = self.own_meld_suits_mask | (1 << _suit_of_idx(t_idx))

            ev_rinshan, _p_r, ev_cont = self._rinshan_and_cont_ev(
                c_after, om_after, u_after, n_melds + 1, new_suits_mask,
            )

            disc_risk = 0.0
            if self.enable_defense and (self.locked_opps or not cfg.mandatory_tenpai):
                e_rl, _, _, (tot_tp, _, _) = self._estimate_opp_risks(c_after, u_after_list)
                if tot_tp > 0.25:
                    live_losses = [e_rl[i] for i in range(self.n_tiles) if c_after[i] > 0]
                    if live_losses:
                        disc_risk = min(live_losses)

            lib = fast_core._get_lib()
            sh_after = int(lib.fc_shanten_general(c_after, n_melds + 1))
            flex_cost = (0.08 * U) if sh_after == 0 else (U * (0.18 + 0.10 * n_melds))
            gang_pts = float(cfg.daiminkan_score)

            ev_gang = gang_pts + ev_rinshan + ev_cont - disc_risk - flex_cost
            return {
                'kind': 'gang',
                'tile': int(tile_val),
                'ev_pass_net': float(ev_pass),
                'ev_claim_net': float(ev_gang),
                'flex_cost': float(flex_cost),
                'buhang_opt': 0.0,
                'enters_tenpai': bool(sh_after == 0),
                'recommended': bool(ev_gang > ev_pass),
            }
        finally:
            self._pending_self_discard_safe = saved_pending
            self.post_lock_safe_mask = saved_mask

    def debug_opponents_summary(self, seat_map=None):
        """Read-only belief summary for each opponent."""
        ordered = []
        if isinstance(seat_map, dict):
            for p in seat_map.keys():
                if p != self.name and p not in ordered:
                    ordered.append(p)
        for p in self._active_opponents_ccw():
            if p != self.name and p not in ordered:
                ordered.append(p)

        out = []
        for opp in ordered:
            p_tp, _nm_j, p_qys, _osmask, p_tt_base, _p_7p_base, avg_f, _lm = self._opp_profile(opp)
            best_s = max(range(3), key=lambda s: p_qys[s])
            qys_prob = float(p_qys[best_s])
            qys_suit = _SUIT_NAMES[best_s] if qys_prob > 0.0 else None
            mask_j = self.post_lock_safe_mask.get(opp, 0)
            safe_tiles = [
                int(_I2T[i]) for i in range(self.n_tiles)
                if (mask_j >> i) & 1
            ]
            out.append({
                'name': opp,
                'seat': seat_map.get(opp) if isinstance(seat_map, dict) else None,
                'locked': bool(opp in self.locked_opps),
                'p_tp': float(p_tp),
                'avg_f': float(avg_f),
                'qys_suit': qys_suit,
                'qys_prob': qys_prob,
                'tt_prob': float(p_tt_base),
                'n_open_melds': len(self.opp_open_melds.get(opp, ())),
                'n_ankan': int(self.opp_n_ankan.get(opp, 0)),
                'post_lock_safe_tiles': safe_tiles,
            })
        return out


class V2FastGreedyAgent(V2ScoreDPAgent):
    """Fast 0-ply multi-target leaf v2 sparring baseline (~0.15 ms/decision)."""

    def __init__(
        self,
        name='V2FastGreedy',
        expand_improve=-1,
        **kwargs,
    ):
        super().__init__(name=name, expand_improve=expand_improve, **kwargs)
