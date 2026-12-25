# -*- coding: utf-8 -*-
"""Pure-C ultra-fast Mahjong lookup tables & exact DP core (ctypes wrapper).

Zero third-party dependencies (works on Python 3.9–3.15 and PyPy).
Builds ~27 MB of 5^9 suited / 5^7 honor lookup tables in ~60 ms at first load.
Auto-compiles `algo/eval/_fast_core.so` from `_fast_core.c` if missing.
"""

import ctypes
import os
import subprocess

_DIR = os.path.dirname(os.path.abspath(__file__))
_C_PATH = os.path.join(_DIR, '_fast_core.c')
_SO_PATH = os.path.join(_DIR, '_fast_core.so')

TILE_IDS = (
    list(range(1, 10))
    + list(range(11, 20))
    + list(range(21, 30))
    + list(range(31, 38))
)
TILE_TO_IDX = {t: i for i, t in enumerate(TILE_IDS)}
IDX_TO_TILE = tuple(TILE_IDS)

_CInt34 = ctypes.c_int * 34
_CDbl34 = ctypes.c_double * 34


class V2Params(ctypes.Structure):
    """Exact ctypes mirror of C `V2Params` struct in `_fast_core.c`."""
    _fields_ = [
        ('n_tiles', ctypes.c_int),
        ('wall_rem', ctypes.c_int),
        ('opp_hidden_ankans', ctypes.c_int),
        ('allow_7p', ctypes.c_int),
        ('strict_7p', ctypes.c_int),
        ('forbid_false_tenpai', ctypes.c_int),
        ('mandatory_tenpai', ctypes.c_int),
        ('yibaosan_enabled', ctypes.c_int),
        ('allow_peng', ctypes.c_int),
        ('has_chi', ctypes.c_int),
        ('base_win_unit', ctypes.c_int),
        ('mult_7p', ctypes.c_int),
        ('mult_toitoi', ctypes.c_int),
        ('mult_qingyise', ctypes.c_int),
        ('mult_tenpai', ctypes.c_int),
        ('max_mult', ctypes.c_int),
        ('assume_locked', ctypes.c_int),
        ('enable_yaku_branches', ctypes.c_int),
        ('expand_improve', ctypes.c_int),
        ('gamma', ctypes.c_double),
        ('ron_mult_unl', ctypes.c_double),
        ('ron_mult_lck', ctypes.c_double),
        ('used_alpha', ctypes.c_double),
        ('pair_peng_bonus', ctypes.c_double),
        ('toitoi_peng_mult', ctypes.c_double),
        ('u_avg_step', ctypes.c_double),
        ('branch_opt_beta', ctypes.c_double),
        ('ankan_ev_val', ctypes.c_double),
        ('daiminkan_ev_val', ctypes.c_double),
    ]


class V2WaitInfo(ctypes.Structure):
    """Exact ctypes mirror of C `V2WaitInfo` struct in `_fast_core.c`."""
    _fields_ = [
        ('has_legal_wait', ctypes.c_int),
        ('n_wait_types', ctypes.c_int),
        ('live_copies', ctypes.c_int),
        ('min_mult', ctypes.c_int),
        ('max_mult', ctypes.c_int),
        ('ron_supply_sum', ctypes.c_double),
        ('weighted_mult_draw', ctypes.c_double),
        ('weighted_mult_ron', ctypes.c_double),
        ('wait_mult', _CInt34),
    ]


_LIB = None


def _ensure_compiled():
    if os.path.exists(_SO_PATH):
        if os.path.getmtime(_SO_PATH) >= os.path.getmtime(_C_PATH):
            return
    cmd = ['cc', '-O3', '-shared', '-fPIC', _C_PATH, '-lm', '-o', _SO_PATH]
    subprocess.check_call(cmd)


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    _ensure_compiled()
    lib = ctypes.CDLL(_SO_PATH)

    int_p = ctypes.POINTER(ctypes.c_int)
    dbl_p = ctypes.POINTER(ctypes.c_double)

    lib.fc_init.argtypes = []
    lib.fc_init.restype = ctypes.c_int

    lib.fc_eval0.argtypes = [int_p, ctypes.c_double, ctypes.c_int]
    lib.fc_eval0.restype = ctypes.c_double

    lib.fc_eval2.argtypes = [int_p, int_p, ctypes.c_double, ctypes.c_int, ctypes.c_int]
    lib.fc_eval2.restype = ctypes.c_double

    lib.fc_is_win.argtypes = [int_p, ctypes.c_int, ctypes.c_int]
    lib.fc_is_win.restype = ctypes.c_int

    lib.fc_shanten_general.argtypes = [int_p, ctypes.c_int]
    lib.fc_shanten_general.restype = ctypes.c_int

    lib.fc_shanten_7p.argtypes = [int_p, ctypes.c_int]
    lib.fc_shanten_7p.restype = ctypes.c_int

    lib.fc_shanten.argtypes = [int_p, ctypes.c_int, ctypes.c_int]
    lib.fc_shanten.restype = ctypes.c_int

    lib.fc_shanten_toitoi.argtypes = [int_p, ctypes.c_int]
    lib.fc_shanten_toitoi.restype = ctypes.c_int

    lib.fc_dp_eval13.argtypes = [
        int_p, int_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_int,
    ]
    lib.fc_dp_eval13.restype = ctypes.c_double

    lib.fc_dp_score_discards.argtypes = [
        int_p, int_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_int,
        dbl_p,
    ]
    lib.fc_dp_score_discards.restype = None

    lib.fc_eval2_score_discards.argtypes = [
        int_p, int_p, ctypes.c_double, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, dbl_p,
    ]
    lib.fc_eval2_score_discards.restype = None

    lib.fc_eval2_plus.argtypes = [
        int_p, int_p, ctypes.c_int, ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_double,
    ]
    lib.fc_eval2_plus.restype = ctypes.c_double

    lib.fc_eval2_plus_score_discards.argtypes = [
        int_p, int_p, ctypes.c_int, ctypes.c_double, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, dbl_p,
    ]
    lib.fc_eval2_plus_score_discards.restype = None

    # ---- v2 zero-sum rule-aware exports ----
    v2p_p = ctypes.POINTER(V2Params)
    v2w_p = ctypes.POINTER(V2WaitInfo)

    lib.fc_shanten_chinitsu.argtypes = [
        int_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.fc_shanten_chinitsu.restype = ctypes.c_int

    lib.fc_shanten_toitoi_v2.argtypes = [
        int_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.fc_shanten_toitoi_v2.restype = ctypes.c_int

    lib.fc_v2_waits.argtypes = [
        int_p, int_p, int_p, ctypes.c_int, ctypes.c_int, v2p_p, v2w_p,
    ]
    lib.fc_v2_waits.restype = None

    lib.fc_v2_eval13.argtypes = [
        int_p, int_p, int_p, ctypes.c_int, ctypes.c_int, v2p_p, dbl_p,
    ]
    lib.fc_v2_eval13.restype = ctypes.c_double

    lib.fc_v2_score_discards.argtypes = [
        int_p, int_p, int_p, ctypes.c_int, ctypes.c_int, v2p_p,
        dbl_p, int_p, int_p, dbl_p,
    ]
    lib.fc_v2_score_discards.restype = None

    lib.fc_v2_tenpai_stay_eval13.argtypes = [
        int_p, int_p, int_p, ctypes.c_int, ctypes.c_int, v2p_p,
    ]
    lib.fc_v2_tenpai_stay_eval13.restype = ctypes.c_double

    rc = lib.fc_init()
    if rc != 0:
        raise RuntimeError(f'fc_init failed with code {rc}')
    _LIB = lib
    return _LIB


def init():
    """Explicitly pre-initialize tables (call before fork to share pages)."""
    _get_lib()


def tiles_to_c34(tiles):
    arr = _CInt34()
    t2i = TILE_TO_IDX
    for t in tiles:
        arr[t2i[t]] += 1
    return arr


def used_dict_to_c34(used_dict):
    arr = _CInt34()
    if not used_dict:
        return arr
    t2i = TILE_TO_IDX
    for t, cnt in used_dict.items():
        if cnt:
            arr[t2i[t]] = int(cnt)
    return arr


def eval0_tiles(tiles, pair_coef=1.0, cap_melds_4=False):
    lib = _get_lib()
    return float(lib.fc_eval0(tiles_to_c34(tiles), float(pair_coef), int(cap_melds_4)))


def eval2_tiles(tiles, used_dict=None, pair_coef=1.0, cap_melds_4=False, include_7p=False):
    lib = _get_lib()
    c = tiles_to_c34(tiles)
    u = used_dict_to_c34(used_dict) if used_dict else None
    return float(lib.fc_eval2(c, u, float(pair_coef), int(cap_melds_4), int(include_7p)))


def is_win_tiles(tiles, n_melds=0, allow_7p=True):
    lib = _get_lib()
    return bool(lib.fc_is_win(tiles_to_c34(tiles), int(n_melds), int(allow_7p)))


def shanten_tiles(tiles, n_melds=0, allow_7p=True):
    lib = _get_lib()
    return int(lib.fc_shanten(tiles_to_c34(tiles), int(n_melds), int(allow_7p)))


def shanten_general_tiles(tiles, n_melds=0):
    lib = _get_lib()
    return int(lib.fc_shanten_general(tiles_to_c34(tiles), int(n_melds)))


def shanten_toitoi_tiles(tiles, n_melds=0):
    lib = _get_lib()
    return int(lib.fc_shanten_toitoi(tiles_to_c34(tiles), int(n_melds)))


def dp_eval13_c34(c13, u34, n_melds=0, wall_rem=60,
                  gamma=0.88, ron_mult=1.5, used_alpha=0.0,
                  allow_7p=True, pair_peng_bonus=0.0,
                  v_tenpai_avg=0.45, u_avg_step=14.0,
                  expand_improve=True):
    lib = _get_lib()
    return float(lib.fc_dp_eval13(
        c13, u34, int(n_melds), int(wall_rem),
        float(gamma), float(ron_mult), float(used_alpha),
        int(allow_7p), float(pair_peng_bonus),
        float(v_tenpai_avg), float(u_avg_step), int(expand_improve),
    ))


def dp_score_discards_c34(c14, u34, n_melds=0, wall_rem=60,
                          gamma=0.88, ron_mult=1.5, used_alpha=0.0,
                          allow_7p=True, pair_peng_bonus=0.0,
                          v_tenpai_avg=0.45, u_avg_step=14.0,
                          expand_improve=True):
    lib = _get_lib()
    out = _CDbl34()
    lib.fc_dp_score_discards(
        c14, u34, int(n_melds), int(wall_rem),
        float(gamma), float(ron_mult), float(used_alpha),
        int(allow_7p), float(pair_peng_bonus),
        float(v_tenpai_avg), float(u_avg_step), int(expand_improve),
        out,
    )
    return out


def eval2_score_discards_c34(c14, u34=None, pair_coef=1.0,
                             cap_melds_4=False, include_7p=False,
                             deduct_self_discard=False):
    lib = _get_lib()
    out = _CDbl34()
    lib.fc_eval2_score_discards(
        c14, u34, float(pair_coef), int(cap_melds_4),
        int(include_7p), int(deduct_self_discard), out,
    )
    return out


def eval2_plus_c34(c13, u34=None, n_melds=0, pair_coef=1.0, allow_7p=True,
                   win1_bonus=2.5, ron_bonus=1.5):
    lib = _get_lib()
    return float(lib.fc_eval2_plus(
        c13, u34, int(n_melds), float(pair_coef), int(allow_7p),
        float(win1_bonus), float(ron_bonus),
    ))


def eval2_plus_score_discards_c34(c14, u34=None, n_melds=0, pair_coef=1.0, allow_7p=True,
                                  win1_bonus=2.5, ron_bonus=1.5):
    lib = _get_lib()
    out = _CDbl34()
    lib.fc_eval2_plus_score_discards(
        c14, u34, int(n_melds), float(pair_coef), int(allow_7p),
        float(win1_bonus), float(ron_bonus), out,
    )
    return out


# ---- v2 zero-sum rule-aware Python wrappers ----

def make_v2_params(
    *,
    n_tiles=34,
    wall_rem=60,
    opp_hidden_ankans=0,
    allow_7p=True,
    strict_7p=True,
    forbid_false_tenpai=True,
    mandatory_tenpai=True,
    yibaosan_enabled=True,
    allow_peng=True,
    has_chi=False,
    base_win_unit=1,
    mult_7p=2,
    mult_toitoi=2,
    mult_qingyise=2,
    mult_tenpai=1,
    max_mult=0,
    assume_locked=True,
    enable_yaku_branches=True,
    expand_improve=1,
    gamma=0.88,
    ron_mult_unl=1.95,
    ron_mult_lck=0.0,
    used_alpha=0.0,
    pair_peng_bonus=0.85,
    toitoi_peng_mult=1.15,
    u_avg_step=14.0,
    branch_opt_beta=0.15,
    ankan_ev_val=0.0,
    daiminkan_ev_val=0.0,
):
    """Build a `V2Params` ctypes struct with sensible v2 defaults."""
    return V2Params(
        n_tiles=int(n_tiles),
        wall_rem=int(wall_rem),
        opp_hidden_ankans=int(opp_hidden_ankans),
        allow_7p=int(bool(allow_7p)),
        strict_7p=int(bool(strict_7p)),
        forbid_false_tenpai=int(bool(forbid_false_tenpai)),
        mandatory_tenpai=int(bool(mandatory_tenpai)),
        yibaosan_enabled=int(bool(yibaosan_enabled)),
        allow_peng=int(bool(allow_peng)),
        has_chi=int(bool(has_chi)),
        base_win_unit=int(base_win_unit),
        mult_7p=int(mult_7p),
        mult_toitoi=int(mult_toitoi),
        mult_qingyise=int(mult_qingyise),
        mult_tenpai=int(mult_tenpai),
        max_mult=int(max_mult) if max_mult else 0,
        assume_locked=int(bool(assume_locked)),
        enable_yaku_branches=int(bool(enable_yaku_branches)),
        expand_improve=int(expand_improve),
        gamma=float(gamma),
        ron_mult_unl=float(ron_mult_unl),
        ron_mult_lck=float(ron_mult_lck),
        used_alpha=float(used_alpha),
        pair_peng_bonus=float(pair_peng_bonus),
        toitoi_peng_mult=float(toitoi_peng_mult),
        u_avg_step=float(u_avg_step),
        branch_opt_beta=float(branch_opt_beta),
        ankan_ev_val=float(ankan_ev_val),
        daiminkan_ev_val=float(daiminkan_ev_val),
    )


def shanten_chinitsu_c34(c34, n_melds=0, own_meld_suits_mask=0, suit=0, allow_7p=True):
    lib = _get_lib()
    return int(lib.fc_shanten_chinitsu(
        c34, int(n_melds), int(own_meld_suits_mask), int(suit), int(bool(allow_7p)),
    ))


def shanten_chinitsu_tiles(tiles, n_melds=0, own_meld_suits_mask=0, suit=0, allow_7p=True):
    return shanten_chinitsu_c34(
        tiles_to_c34(tiles), n_melds=n_melds,
        own_meld_suits_mask=own_meld_suits_mask, suit=suit, allow_7p=allow_7p,
    )


def shanten_toitoi_v2_c34(c34, n_melds=0, has_chi=False, n_tiles=34):
    lib = _get_lib()
    return int(lib.fc_shanten_toitoi_v2(
        c34, int(n_melds), int(bool(has_chi)), int(n_tiles),
    ))


def shanten_toitoi_v2_tiles(tiles, n_melds=0, has_chi=False, n_tiles=34):
    return shanten_toitoi_v2_c34(
        tiles_to_c34(tiles), n_melds=n_melds, has_chi=has_chi, n_tiles=n_tiles,
    )


def v2_waits_c34(c13, own_meld_c34, u34, n_melds, own_meld_suits_mask, params):
    lib = _get_lib()
    out = V2WaitInfo()
    lib.fc_v2_waits(
        c13, own_meld_c34, u34,
        int(n_melds), int(own_meld_suits_mask),
        ctypes.byref(params), ctypes.byref(out),
    )
    return out


def v2_eval13_c34(c13, own_meld_c34, u34, n_melds, own_meld_suits_mask, params):
    lib = _get_lib()
    out_pw = ctypes.c_double(0.0)
    ev = float(lib.fc_v2_eval13(
        c13, own_meld_c34, u34,
        int(n_melds), int(own_meld_suits_mask),
        ctypes.byref(params), ctypes.byref(out_pw),
    ))
    return ev, float(out_pw.value)


def v2_score_discards_c34(c14, own_meld_c34, u34, n_melds, own_meld_suits_mask, params):
    lib = _get_lib()
    out_ev = _CDbl34()
    out_has_wait = _CInt34()
    out_live_waits = _CInt34()
    out_p_win = _CDbl34()
    lib.fc_v2_score_discards(
        c14, own_meld_c34, u34,
        int(n_melds), int(own_meld_suits_mask),
        ctypes.byref(params),
        out_ev, out_has_wait, out_live_waits, out_p_win,
    )
    return out_ev, out_has_wait, out_live_waits, out_p_win


def v2_tenpai_stay_eval13_c34(c13, own_meld_c34, u34, n_melds, own_meld_suits_mask, params):
    lib = _get_lib()
    return float(lib.fc_v2_tenpai_stay_eval13(
        c13, own_meld_c34, u34,
        int(n_melds), int(own_meld_suits_mask),
        ctypes.byref(params),
    ))
