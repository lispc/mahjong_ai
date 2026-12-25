# -*- coding: utf-8 -*-
"""Train and evaluate all Route 2 Counterfactual Residual Action Reranker models.

Trains:
  - Discard rerankers: `xgb_disc_reg`, `xgb_disc_rank`, `nn_disc`
  - Peng delta models: `xgb_peng`, `nn_peng`
  - Tenpai delta models: `xgb_tenpai`, `nn_tenpai`

CLI example:
    /opt/homebrew/bin/python3.13 -m algo.ml.train_route2 \
        --train output/ml_v2/cf_train.npz \
        --val output/ml_v2/cf_val.npz \
        --out-dir output/ml_v2/models/route2
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from algo.ml.cf_data_gen import (
    DISCARD_CF_FEAT_NAMES,
    PENG_CF_FEAT_NAMES,
    TENPAI_CF_FEAT_NAMES,
)
from algo.ml.route2_models import (
    MODEL_FILES,
    predict_nn,
    predict_xgb,
    save_nn_checkpoint,
    save_xgb_model,
    sort_by_group,
    train_nn_binary_delta,
    train_nn_discard_reranker,
    train_xgb_binary_delta,
    train_xgb_disc_rank,
    train_xgb_disc_reg,
    xgb_top_importances,
)


# ---------------------------------------------------------------------------
# Pure-numpy evaluation metrics
# ---------------------------------------------------------------------------

def _rankdata(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    n = len(a)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    order = np.argsort(a, kind='mergesort')
    sorted_a = a[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    rt = _rankdata(y_true)
    rp = _rankdata(y_pred)
    rt -= rt.mean()
    rp -= rp.mean()
    denom = float(np.sqrt(np.sum(rt * rt) * np.sum(rp * rp)))
    return float(np.sum(rt * rp) / denom) if denom > 1e-12 else 0.0


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


# ---------------------------------------------------------------------------
# Dataset loading & optional group-safe split
# ---------------------------------------------------------------------------

def _load_npz(path: str) -> Dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def _split_dataset_group_safe(
    ds: Dict[str, np.ndarray],
    val_frac: float = 0.2,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Split a single CF `.npz` into disjoint train/val splits (group-level for discard)."""
    rng = np.random.default_rng(int(seed))
    tr: Dict[str, np.ndarray] = {}
    va: Dict[str, np.ndarray] = {}

    # Discard: split strictly by disc_group_id
    gid = ds['disc_group_id']
    if len(gid) > 0:
        ug = np.unique(gid)
        perm = rng.permutation(ug)
        n_val_g = max(1, int(round(len(ug) * float(val_frac)))) if len(ug) >= 2 else 0
        val_g_set = set(perm[:n_val_g].tolist())
        va_mask = np.array([int(g) in val_g_set for g in gid], dtype=bool)
        tr_mask = ~va_mask
    else:
        tr_mask = np.zeros((0,), dtype=bool)
        va_mask = np.zeros((0,), dtype=bool)

    for k in ('disc_X', 'disc_group_id', 'disc_q_mean', 'disc_q_rel', 'disc_dp_ev', 'disc_is_dp_choice'):
        tr[k] = ds[k][tr_mask]
        va[k] = ds[k][va_mask]

    # Binary datasets (peng, tenpai): split by sample index
    for prefix, keys in (
        ('peng', ('peng_X', 'peng_delta', 'peng_dp_choice')),
        ('tenpai', ('tenpai_X', 'tenpai_delta', 'tenpai_dp_choice')),
    ):
        n = len(ds[keys[0]])
        if n >= 2:
            idx = rng.permutation(n)
            n_val = max(1, int(round(n * float(val_frac))))
            va_i = np.sort(idx[:n_val])
            tr_i = np.sort(idx[n_val:])
        else:
            tr_i = np.arange(n)
            va_i = np.arange(0)
        for k in keys:
            tr[k] = ds[k][tr_i]
            va[k] = ds[k][va_i]

    for k in ('disc_feat_names', 'peng_feat_names', 'tenpai_feat_names'):
        if k in ds:
            tr[k] = ds[k]
            va[k] = ds[k]

    return tr, va


# ---------------------------------------------------------------------------
# Discard reranking evaluation
# ---------------------------------------------------------------------------

def evaluate_discard_reranker(
    scores: np.ndarray,
    q_mean: np.ndarray,
    q_rel: np.ndarray,
    group_id: np.ndarray,
    is_dp_choice: np.ndarray,
    is_betaori: np.ndarray,
    *,
    compute_r2: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Compute grouped held-out discard reranking metrics overall and split by PUSH / BETAORI."""
    # Stable sort all arrays together by group_id
    gid = np.asarray(group_id, dtype=np.int64)
    if len(gid) == 0:
        empty = {
            'n_groups': 0,
            'oracle_q_gain': 0.0,
            'oracle_q_gain_se': 0.0,
            'override_rate': 0.0,
            'override_win_rate': 0.0,
            'concordance': 0.0,
            'spearman': 0.0,
            'r2': float('nan'),
        }
        return {'ALL': empty, 'PUSH': empty, 'BETAORI': empty}

    order = np.argsort(gid, kind='mergesort')
    g_s = gid[order]
    sc_s = np.asarray(scores, dtype=np.float64)[order]
    qm_s = np.asarray(q_mean, dtype=np.float64)[order]
    qr_s = np.asarray(q_rel, dtype=np.float64)[order]
    dp_s = np.asarray(is_dp_choice, dtype=np.int64)[order]
    bo_s = np.asarray(is_betaori, dtype=np.float64)[order]

    starts = np.flatnonzero(np.r_[True, g_s[1:] != g_s[:-1]])
    ends = np.r_[starts[1:], len(g_s)]

    def _compute_subset(subset_name: str) -> Dict[str, float]:
        gains: List[float] = []
        n_override = 0
        n_override_win = 0
        n_override_strict = 0
        n_pairs = 0
        n_concord = 0.0
        row_mask = np.zeros(len(g_s), dtype=bool)

        for s, e in zip(starts, ends):
            is_bo = bool(bo_s[s] > 0.5)
            if subset_name == 'PUSH' and is_bo:
                continue
            if subset_name == 'BETAORI' and not is_bo:
                continue
            row_mask[s:e] = True

            qg = qm_s[s:e]
            sg = sc_s[s:e]
            dpg = dp_s[s:e]
            dp_idx = int(np.argmax(dpg))
            pred_idx = int(np.argmax(sg))
            gain = float(qg[pred_idx] - qg[dp_idx])
            gains.append(gain)

            if pred_idx != dp_idx:
                n_override += 1
                if abs(gain) > 1e-6:
                    n_override_strict += 1
                    if gain > 0.0:
                        n_override_win += 1

            k = int(e - s)
            for i in range(k):
                for j in range(k):
                    if qg[i] > qg[j] + 1e-6:
                        n_pairs += 1
                        if sg[i] > sg[j] + 1e-12:
                            n_concord += 1.0
                        elif abs(sg[i] - sg[j]) <= 1e-12:
                            n_concord += 0.5

        ng = len(gains)
        if ng == 0:
            return {
                'n_groups': 0,
                'oracle_q_gain': 0.0,
                'oracle_q_gain_se': 0.0,
                'override_rate': 0.0,
                'override_win_rate': 0.0,
                'concordance': 0.0,
                'spearman': 0.0,
                'r2': float('nan'),
            }

        g_arr = np.asarray(gains, dtype=np.float64)
        mean_gain = float(g_arr.mean())
        se_gain = float(g_arr.std(ddof=1) / np.sqrt(ng)) if ng > 1 else 0.0
        r_true = qr_s[row_mask]
        r_pred = sc_s[row_mask]
        return {
            'n_groups': int(ng),
            'oracle_q_gain': mean_gain,
            'oracle_q_gain_se': se_gain,
            'override_rate': float(n_override / ng),
            'override_win_rate': float(n_override_win / n_override_strict) if n_override_strict > 0 else 0.0,
            'concordance': float(n_concord / n_pairs) if n_pairs > 0 else 0.0,
            'spearman': _spearman(r_true, r_pred),
            'r2': _r2_score(r_true, r_pred) if compute_r2 else float('nan'),
        }

    return {
        'ALL': _compute_subset('ALL'),
        'PUSH': _compute_subset('PUSH'),
        'BETAORI': _compute_subset('BETAORI'),
    }


def _center_by_group(vals: np.ndarray, group_id: np.ndarray) -> np.ndarray:
    """Center a 1D array by subtracting each group's mean (preserving input row order)."""
    out = np.asarray(vals, dtype=np.float64).copy()
    gid = np.asarray(group_id, dtype=np.int64)
    if len(gid) == 0:
        return out.astype(np.float32)
    order = np.argsort(gid, kind='mergesort')
    g_s = gid[order]
    starts = np.flatnonzero(np.r_[True, g_s[1:] != g_s[:-1]])
    ends = np.r_[starts[1:], len(g_s)]
    for s, e in zip(starts, ends):
        idx = order[s:e]
        out[idx] -= out[idx].mean()
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Binary policy evaluation (Peng & Tenpai)
# ---------------------------------------------------------------------------

def evaluate_binary_policy(
    choice: np.ndarray,
    delta: np.ndarray,
    dp_choice: np.ndarray,
) -> Dict[str, float]:
    """Evaluate a binary policy `choice in {0, 1}` against realized `delta` and `V2ScoreDP`."""
    n = len(delta)
    if n == 0:
        return {
            'n': 0,
            'act_rate': 0.0,
            'mean_realized_delta': 0.0,
            'gain_vs_dp': 0.0,
            'gain_vs_dp_se': 0.0,
            'disagree_rate': 0.0,
        }
    c = np.asarray(choice, dtype=np.float64)
    d = np.asarray(delta, dtype=np.float64)
    dp = np.asarray(dp_choice, dtype=np.float64)
    realized = c * d
    diff_dp = (c - dp) * d
    se = float(diff_dp.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {
        'n': int(n),
        'act_rate': float(c.mean()),
        'mean_realized_delta': float(realized.mean()),
        'gain_vs_dp': float(diff_dp.mean()),
        'gain_vs_dp_se': se,
        'disagree_rate': float(np.mean(c != dp)),
    }


# ---------------------------------------------------------------------------
# Pretty printers
# ---------------------------------------------------------------------------

def _print_discard_table(title: str, rows: List[Tuple[str, Dict[str, float]]]) -> None:
    print(f'\n--- {title} ---')
    print(
        f'{"Model":<24} {"Groups":>6} {"Q-Gain vs DP":>18} '
        f'{"Ovr%":>6} {"OvrWin":>7} {"Concord":>8} {"Spear":>7} {"R2":>7}'
    )
    print('-' * 91)
    for label, m in rows:
        r2_str = f'{m["r2"]:+7.4f}' if not np.isnan(m['r2']) else '    N/A'
        gain_str = f'{m["oracle_q_gain"]:+.4f} +/- {m["oracle_q_gain_se"]:.4f}'
        print(
            f'{label:<24} {m["n_groups"]:>6d} {gain_str:>18} '
            f'{100.0 * m["override_rate"]:>5.1f}% {100.0 * m["override_win_rate"]:>6.1f}% '
            f'{m["concordance"]:>8.4f} {m["spearman"]:>+7.4f} {r2_str}'
        )


def _print_binary_table(
    title: str,
    act_col: str,
    rows: List[Tuple[str, Dict[str, float]]],
) -> None:
    print(f'\n--- {title} ---')
    print(
        f'{"Policy":<34} {"N":>6} {act_col:>7} {"Disagr%":>8} '
        f'{"Realized dQ":>12} {"Gain vs DP":>19}'
    )
    print('-' * 91)
    for label, m in rows:
        g_str = f'{m["gain_vs_dp"]:+.4f} +/- {m["gain_vs_dp_se"]:.4f}'
        print(
            f'{label:<34} {m["n"]:>6d} {100.0 * m["act_rate"]:>6.1f}% '
            f'{100.0 * m["disagree_rate"]:>7.1f}% {m["mean_realized_delta"]:>+12.4f} {g_str:>19}'
        )


def _print_importances(title: str, items: List[Tuple[str, float]]) -> None:
    print(f'\n--- {title} ---')
    if not items:
        print('  (no splits)')
        return
    tot = sum(v for _, v in items)
    for rank, (name, val) in enumerate(items, 1):
        pct = 100.0 * val / tot if tot > 0 else 0.0
        print(f'  {rank:>2d}. {name:<26} gain={val:>10.4f} ({pct:>5.1f}% of top-10)')


# ---------------------------------------------------------------------------
# Main training & evaluation pipeline
# ---------------------------------------------------------------------------

def train_and_evaluate(
    train_path: str,
    val_path: Optional[str],
    out_dir: str,
    *,
    val_frac: float = 0.2,
    seed: int = 42,
    xgb_threads: int = 4,
    nn_epochs: int = 60,
    nn_patience: int = 12,
) -> dict:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)

    same_file = (
        val_path is None
        or os.path.abspath(train_path) == os.path.abspath(val_path)
    )
    if same_file:
        full_ds = _load_npz(train_path)
        tr, va = _split_dataset_group_safe(full_ds, val_frac=val_frac, seed=seed)
        split_desc = f'auto group-split ({1.0 - val_frac:.0%}/{val_frac:.0%}) from {train_path}'
    else:
        tr = _load_npz(train_path)
        va = _load_npz(val_path)
        split_desc = f'train={train_path}, val={val_path}'

    print('=' * 91)
    print(f'Route 2 Training & Validation ({split_desc})')
    print(
        f'Shapes -> '
        f'disc: tr={tr["disc_X"].shape} / va={va["disc_X"].shape} | '
        f'peng: tr={tr["peng_X"].shape} / va={va["peng_X"].shape} | '
        f'tenpai: tr={tr["tenpai_X"].shape} / va={va["tenpai_X"].shape}'
    )
    print('=' * 91)

    disc_fnames = list(DISCARD_CF_FEAT_NAMES)
    peng_fnames = list(PENG_CF_FEAT_NAMES)
    tp_fnames = list(TENPAI_CF_FEAT_NAMES)

    meta: dict = {
        'train_path': train_path,
        'val_path': val_path,
        'seed': int(seed),
        'shapes': {
            'disc_train': list(tr['disc_X'].shape),
            'disc_val': list(va['disc_X'].shape),
            'peng_train': list(tr['peng_X'].shape),
            'peng_val': list(va['peng_X'].shape),
            'tenpai_train': list(tr['tenpai_X'].shape),
            'tenpai_val': list(va['tenpai_X'].shape),
        },
        'train_info': {},
        'val_metrics': {},
    }

    # =======================================================================
    # 1. DISCARD RERANKERS (xgb_disc_reg, xgb_disc_rank, nn_disc)
    # =======================================================================
    if len(tr['disc_X']) > 0:
        print('\n[1/3] Training Discard Rerankers (xgb_disc_reg, xgb_disc_rank, nn_disc)...')
        # 1a. XGBoost Regressor
        bst_disc_reg, info_reg = train_xgb_disc_reg(
            tr['disc_X'], tr['disc_q_rel'],
            va['disc_X'], va['disc_q_rel'],
            feat_names=disc_fnames,
            seed=seed,
            nthread=xgb_threads,
        )
        save_xgb_model(os.path.join(out_dir, MODEL_FILES['xgb_disc_reg']), bst_disc_reg)
        meta['train_info']['xgb_disc_reg'] = info_reg

        # 1b. XGBoost LambdaMART / Pairwise Ranker
        bst_disc_rank, info_rank = train_xgb_disc_rank(
            tr['disc_X'], tr['disc_q_rel'], tr['disc_group_id'],
            va['disc_X'], va['disc_q_rel'], va['disc_group_id'],
            feat_names=disc_fnames,
            seed=seed,
            nthread=xgb_threads,
        )
        save_xgb_model(os.path.join(out_dir, MODEL_FILES['xgb_disc_rank']), bst_disc_rank)
        meta['train_info']['xgb_disc_rank'] = info_rank

        # 1c. PyTorch DiscardRerankNet
        nn_disc, sc_disc, info_nn_d = train_nn_discard_reranker(
            tr['disc_X'], tr['disc_q_rel'], tr['disc_group_id'],
            va['disc_X'], va['disc_q_rel'], va['disc_group_id'],
            hidden=96,
            dropout=0.15,
            epochs=nn_epochs,
            patience=nn_patience,
            seed=seed,
        )
        save_nn_checkpoint(
            os.path.join(out_dir, MODEL_FILES['nn_disc']),
            nn_disc, sc_disc, model_kind='discard', feat_names=disc_fnames,
        )
        meta['train_info']['nn_disc'] = info_nn_d

        # Evaluate on held-out validation groups
        if len(va['disc_X']) > 0:
            bo_idx = disc_fnames.index('is_betaori_mode')
            is_bo_va = va['disc_X'][:, bo_idx]
            ev_rel_va = _center_by_group(va['disc_dp_ev'], va['disc_group_id'])

            p_reg = predict_xgb(bst_disc_reg, va['disc_X'])
            p_rank = predict_xgb(bst_disc_rank, va['disc_X'])
            p_nn = predict_nn(nn_disc, sc_disc.mean, sc_disc.std, va['disc_X'])

            rank_col = disc_fnames.index('rank_idx')
            dp_rank_score = (
                va['disc_is_dp_choice'].astype(np.float32) * 100.0
                - va['disc_X'][:, rank_col]
            )
            oracle_sc = va['disc_q_mean']

            eval_map = [
                ('V2ScoreDP (baseline)', dp_rank_score, False),
                ('Oracle (upper bound)', oracle_sc, False),
                ('xgb_disc_reg', p_reg, True),
                ('xgb_disc_rank (pair)', p_rank, False),
                ('nn_disc (hybrid)', p_nn, True),
                ('0.5*xgb_reg + 0.5*ev', 0.5 * p_reg + 0.5 * ev_rel_va, True),
                ('0.5*nn_disc + 0.5*ev', 0.5 * p_nn + 0.5 * ev_rel_va, True),
            ]
            disc_results: Dict[str, Dict[str, Dict[str, float]]] = {}
            for name, sc, do_r2 in eval_map:
                disc_results[name] = evaluate_discard_reranker(
                    sc, va['disc_q_mean'], va['disc_q_rel'],
                    va['disc_group_id'], va['disc_is_dp_choice'], is_bo_va,
                    compute_r2=do_r2,
                )
            meta['val_metrics']['discard'] = disc_results

            for split_key in ('ALL', 'PUSH', 'BETAORI'):
                _print_discard_table(
                    f'Discard Reranking Validation [{split_key}]',
                    [(name, disc_results[name][split_key]) for name, _, _ in eval_map],
                )

        imp_disc_reg = xgb_top_importances(bst_disc_reg, disc_fnames, top_k=10)
        imp_disc_rank = xgb_top_importances(bst_disc_rank, disc_fnames, top_k=10)
        _print_importances('Top-10 Feature Importances: xgb_disc_reg (gain)', imp_disc_reg)
        _print_importances('Top-10 Feature Importances: xgb_disc_rank (gain)', imp_disc_rank)
        meta['importances_xgb_disc_reg'] = imp_disc_reg
    else:
        print('\n[1/3] Skipping Discard Rerankers (0 training rows).')

    # =======================================================================
    # 2. PENG DELTA MODELS (xgb_peng, nn_peng)
    # =======================================================================
    if len(tr['peng_X']) > 0:
        print('\n[2/3] Training Peng Delta Models (xgb_peng, nn_peng)...')
        bst_peng, info_xp = train_xgb_binary_delta(
            tr['peng_X'], tr['peng_delta'],
            va['peng_X'], va['peng_delta'],
            feat_names=peng_fnames,
            seed=seed,
            nthread=xgb_threads,
        )
        save_xgb_model(os.path.join(out_dir, MODEL_FILES['xgb_peng']), bst_peng)
        meta['train_info']['xgb_peng'] = info_xp

        nn_peng, sc_peng, info_np = train_nn_binary_delta(
            tr['peng_X'], tr['peng_delta'],
            va['peng_X'], va['peng_delta'],
            hidden=64,
            dropout=0.15,
            epochs=nn_epochs,
            patience=nn_patience,
            seed=seed,
        )
        save_nn_checkpoint(
            os.path.join(out_dir, MODEL_FILES['nn_peng']),
            nn_peng, sc_peng, model_kind='binary', feat_names=peng_fnames,
        )
        meta['train_info']['nn_peng'] = info_np

        if len(va['peng_X']) > 0:
            ev_diff_idx = peng_fnames.index('ev_diff')
            ev_diff_va = va['peng_X'][:, ev_diff_idx]
            y_va = va['peng_delta']
            dp_va = va['peng_dp_choice']

            p_xgb = predict_xgb(bst_peng, va['peng_X'])
            p_nn = predict_nn(nn_peng, sc_peng.mean, sc_peng.std, va['peng_X'])

            peng_policies = [
                ('V2ScoreDP rule', dp_va),
                ('Oracle (peng_delta > 0)', (y_va > 0.0).astype(np.uint8)),
                ('XGB_peng > 0', (p_xgb > 0.0).astype(np.uint8)),
                ('NN_peng > 0', (p_nn > 0.0).astype(np.uint8)),
                ('Blend 0.75*XGB + 0.25*ev_diff > 0', ((0.75 * p_xgb + 0.25 * ev_diff_va) > 0.0).astype(np.uint8)),
                ('Blend 0.50*XGB + 0.50*ev_diff > 0', ((0.50 * p_xgb + 0.50 * ev_diff_va) > 0.0).astype(np.uint8)),
                ('Blend 0.25*XGB + 0.75*ev_diff > 0', ((0.25 * p_xgb + 0.75 * ev_diff_va) > 0.0).astype(np.uint8)),
                ('Blend 0.50*NN  + 0.50*ev_diff > 0', ((0.50 * p_nn + 0.50 * ev_diff_va) > 0.0).astype(np.uint8)),
            ]
            peng_eval = [
                (label, evaluate_binary_policy(ch, y_va, dp_va))
                for label, ch in peng_policies
            ]
            _print_binary_table('Peng Decision Validation', 'Peng%', peng_eval)
            print(
                f'  Peng regression -> '
                f'XGB: RMSE={_rmse(y_va, p_xgb):.4f}, R2={_r2_score(y_va, p_xgb):+.4f}, '
                f'Spearman={_spearman(y_va, p_xgb):+.4f} | '
                f'NN: RMSE={_rmse(y_va, p_nn):.4f}, R2={_r2_score(y_va, p_nn):+.4f}, '
                f'Spearman={_spearman(y_va, p_nn):+.4f}'
            )
            meta['val_metrics']['peng'] = {label: m for label, m in peng_eval}

        imp_peng = xgb_top_importances(bst_peng, peng_fnames, top_k=10)
        _print_importances('Top-10 Feature Importances: xgb_peng (gain)', imp_peng)
        meta['importances_xgb_peng'] = imp_peng
    else:
        print('\n[2/3] Skipping Peng Delta Models (0 training rows).')

    # =======================================================================
    # 3. TENPAI DELTA MODELS (xgb_tenpai, nn_tenpai)
    # =======================================================================
    if len(tr['tenpai_X']) > 0:
        print('\n[3/3] Training Tenpai Delta Models (xgb_tenpai, nn_tenpai)...')
        bst_tp, info_xt = train_xgb_binary_delta(
            tr['tenpai_X'], tr['tenpai_delta'],
            va['tenpai_X'], va['tenpai_delta'],
            feat_names=tp_fnames,
            seed=seed,
            nthread=xgb_threads,
        )
        save_xgb_model(os.path.join(out_dir, MODEL_FILES['xgb_tenpai']), bst_tp)
        meta['train_info']['xgb_tenpai'] = info_xt

        nn_tp, sc_tp, info_nt = train_nn_binary_delta(
            tr['tenpai_X'], tr['tenpai_delta'],
            va['tenpai_X'], va['tenpai_delta'],
            hidden=64,
            dropout=0.15,
            epochs=nn_epochs,
            patience=nn_patience,
            seed=seed,
        )
        save_nn_checkpoint(
            os.path.join(out_dir, MODEL_FILES['nn_tenpai']),
            nn_tp, sc_tp, model_kind='binary', feat_names=tp_fnames,
        )
        meta['train_info']['nn_tenpai'] = info_nt

        if len(va['tenpai_X']) > 0:
            ev_diff_idx = tp_fnames.index('ev_diff')
            ev_diff_va = va['tenpai_X'][:, ev_diff_idx]
            y_va = va['tenpai_delta']
            dp_va = va['tenpai_dp_choice']

            p_xgb = predict_xgb(bst_tp, va['tenpai_X'])
            p_nn = predict_nn(nn_tp, sc_tp.mean, sc_tp.std, va['tenpai_X'])

            tp_policies = [
                ('V2ScoreDP rule', dp_va),
                ('Oracle (tenpai_delta > 0)', (y_va > 0.0).astype(np.uint8)),
                ('XGB_tenpai > 0', (p_xgb > 0.0).astype(np.uint8)),
                ('NN_tenpai > 0', (p_nn > 0.0).astype(np.uint8)),
                ('Blend 0.50*XGB + 0.50*ev_diff > 0', ((0.50 * p_xgb + 0.50 * ev_diff_va) > 0.0).astype(np.uint8)),
                ('Blend 0.50*NN  + 0.50*ev_diff > 0', ((0.50 * p_nn + 0.50 * ev_diff_va) > 0.0).astype(np.uint8)),
            ]
            tp_eval = [
                (label, evaluate_binary_policy(ch, y_va, dp_va))
                for label, ch in tp_policies
            ]
            _print_binary_table('Tenpai Decision Validation [ALL]', 'Decl%', tp_eval)

            # Tricky subset: live_copies <= 4 or n_locked_opps > 0
            live_idx = tp_fnames.index('live_copies')
            lck_idx = tp_fnames.index('n_locked_opps')
            tricky = (va['tenpai_X'][:, live_idx] <= 4.0) | (va['tenpai_X'][:, lck_idx] > 0.0)
            if np.any(tricky):
                tp_tricky_eval = [
                    (label, evaluate_binary_policy(ch[tricky], y_va[tricky], dp_va[tricky]))
                    for label, ch in tp_policies
                ]
                _print_binary_table('Tenpai Decision Validation [TRICKY: live<=4 | locked>0]', 'Decl%', tp_tricky_eval)

            print(
                f'  Tenpai regression -> '
                f'XGB: RMSE={_rmse(y_va, p_xgb):.4f}, R2={_r2_score(y_va, p_xgb):+.4f}, '
                f'Spearman={_spearman(y_va, p_xgb):+.4f} | '
                f'NN: RMSE={_rmse(y_va, p_nn):.4f}, R2={_r2_score(y_va, p_nn):+.4f}, '
                f'Spearman={_spearman(y_va, p_nn):+.4f}'
            )
            meta['val_metrics']['tenpai'] = {label: m for label, m in tp_eval}
    else:
        print('\n[3/3] Skipping Tenpai Delta Models (0 training rows).')

    elapsed = time.time() - t0
    meta['elapsed_sec'] = round(elapsed, 2)
    meta_path = os.path.join(out_dir, 'metadata.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else o)

    print('\n' + '=' * 91)
    print(f'Saved Route 2 models & metadata to: {out_dir} (elapsed={elapsed:.2f}s)')
    print('=' * 91)
    return meta


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description='Train & validate Route 2 Counterfactual Residual Action Reranker (XGBoost & PyTorch).'
    )
    parser.add_argument('--train', type=str, required=True, help='Training CF .npz path')
    parser.add_argument('--val', type=str, default=None, help='Validation CF .npz path (omit to auto group-split --train)')
    parser.add_argument('--out-dir', type=str, default='output/ml_v2/models/route2', help='Output directory for models')
    parser.add_argument('--val-frac', type=float, default=0.2, help='Validation fraction if --val is omitted')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--xgb-threads', type=int, default=4)
    parser.add_argument('--nn-epochs', type=int, default=60)
    parser.add_argument('--nn-patience', type=int, default=12)
    args = parser.parse_args(argv)

    train_and_evaluate(
        train_path=args.train,
        val_path=args.val,
        out_dir=args.out_dir,
        val_frac=args.val_frac,
        seed=args.seed,
        xgb_threads=args.xgb_threads,
        nn_epochs=args.nn_epochs,
        nn_patience=args.nn_patience,
    )


if __name__ == '__main__':
    main()
