# -*- coding: utf-8 -*-
"""CLI training & held-out validation comparison for Route 1 (Neuro-Symbolic Hybrid).

Trains:
  - XGBoost models (`--train-xgb`): `xgb_ron.json`, `xgb_dmk.json`, `xgb_peng.json`,
    `xgb_val_res.json`, `xgb_val_tot.json`
  - PyTorch models (`--train-nn`): `opp_seq_reader.pt` (`OppSeqReaderNet`),
    `state_value_res.pt` (`StateValueResidualNet`)

Prints a crisp side-by-side held-out validation comparison table across:
  1. `P(ron | locked_opp, tile)`: Heuristic V2ScoreDP vs XGB-Ron vs NN-SeqRon
     (both non-post-lock-safe in-hand tiles AND all in-hand tiles)
  2. `P(daiminkan | unlocked_opp, tile)`: Heuristic vs XGB-Dmk vs NN-SeqDmk
  3. `P(peng | unlocked_opp, tile)`: XGB-Peng vs NN-SeqPeng
  4. `State Value Residual`: V_off_dp vs V_off_dp + XGB_res vs V_off_dp + NN_res
  5. Top-10 most important features (by gain) for `xgb_ron` and `xgb_dmk`.

Usage:
    PYTHONPATH=. /opt/homebrew/bin/python3.13 algo/ml/train_route1.py \
        --train-dir output/ml_v2/train \
        --val-dir output/ml_v2/val \
        --out-dir output/ml_v2/models/route1 \
        --train-xgb --train-nn
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from algo.ml.features import OPP_SEQ_TILE_FEAT_NAMES, TILE_RISK_FEAT_NAMES
from algo.ml.route1_models import (
    HAS_TORCH,
    HAS_XGBOOST,
    OppSeqReaderNet,
    StateValueResidualNet,
    XGBRoute1Bundle,
    load_opp_seq_model,
    load_value_res_model,
    save_opp_seq_model,
    save_value_res_model,
    train_xgb_risk_models,
)

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

try:
    from sklearn.metrics import brier_score_loss, log_loss, r2_score, roc_auc_score
    HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    HAS_SKLEARN = False


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _cls_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    n = int(y.size)
    if n == 0:
        return {'n': 0, 'pos_rate': float('nan'), 'auc': float('nan'), 'logloss': float('nan'), 'brier': float('nan'), 'calib': float('nan')}

    p_clip = np.clip(p, 1e-7, 1.0 - 1e-7)
    pos_rate = float(y.mean())
    pred_mean = float(p.mean())
    calib = (pred_mean / pos_rate) if pos_rate > 1e-12 else float('nan')

    if HAS_SKLEARN:
        brier = float(brier_score_loss(y, np.clip(p, 0.0, 1.0)))
        ll = float(log_loss(y, p_clip, labels=[0.0, 1.0]))
        if 0.0 < pos_rate < 1.0:
            auc = float(roc_auc_score(y, p))
        else:
            auc = float('nan')
    else:
        brier = float(np.mean((np.clip(p, 0.0, 1.0) - y) ** 2))
        ll = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
        auc = float('nan')

    return {
        'n': n,
        'pos_rate': pos_rate,
        'auc': auc,
        'logloss': ll,
        'brier': brier,
        'calib': calib,
    }


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    if y.size == 0:
        return {'rmse': float('nan'), 'r2': float('nan'), 'corr': float('nan')}
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    if HAS_SKLEARN and y.size >= 2:
        r2 = float(r2_score(y, p))
    else:
        ss_res = float(np.sum((y - p) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float('nan')
    if y.std() > 1e-12 and p.std() > 1e-12:
        corr = float(np.corrcoef(y, p)[0, 1])
    else:
        corr = float('nan')
    return {'rmse': rmse, 'r2': r2, 'corr': corr}


def _fmt(val: float, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return '   N/A'
    return f'{val:.{digits}f}'


# ---------------------------------------------------------------------------
# PyTorch Training: Model 1A-NN (`OppSeqReaderNet`)
# ---------------------------------------------------------------------------


def _masked_bce_weighted(logits, targets, weights):
    w_sum = weights.sum()
    if float(w_sum.item()) <= 0.0:
        return logits.sum() * 0.0, 0.0
    per_elem = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    return (per_elem * weights).sum() / w_sum, float(w_sum.item())


def _predict_opp_seq_batched(model: OppSeqReaderNet, data: Dict[str, np.ndarray], batch_size: int = 1024, device: str = 'cpu') -> np.ndarray:
    """Return float32 `[N, 34, 3]` probabilities `[p_ron, p_dmk, p_peng]`."""
    model.eval()
    N = int(data['seq_tiles'].shape[0])
    out = np.zeros((N, 34, 3), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            st = torch.from_numpy(data['seq_tiles'][start:end]).to(device=device, dtype=torch.long)
            sm = torch.from_numpy(data['seq_meta'][start:end]).to(device=device, dtype=torch.float32)
            tf = torch.from_numpy(data['tile_feats'][start:end].astype(np.float32)).to(device=device)
            gf = torch.from_numpy(data['glob_feats'][start:end]).to(device=device, dtype=torch.float32)
            logits = model(st, sm, tf, gf)
            out[start:end] = torch.sigmoid(logits).cpu().numpy()
    return out


def train_opp_seq_nn(
    train_dir: str,
    val_dir: str,
    out_dir: str,
    *,
    epochs: int = 25,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 6,
    device: str = 'cpu',
    seed: int = 42,
) -> Dict[str, Any]:
    if not HAS_TORCH:
        raise ImportError('PyTorch is required for --train-nn.')

    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.time()
    tr_npz = np.load(os.path.join(train_dir, 'risk_seq.npz'), allow_pickle=False)
    va_npz = np.load(os.path.join(val_dir, 'risk_seq.npz'), allow_pickle=False)
    tr = {k: tr_npz[k] for k in tr_npz.files}
    va = {k: va_npz[k] for k in va_npz.files}

    tile_fnames = [str(x) for x in tr['tile_feat_names'].tolist()] if 'tile_feat_names' in tr else OPP_SEQ_TILE_FEAT_NAMES
    idx_rem = tile_fnames.index('rem_copies_norm')
    idx_pl_safe = tile_fnames.index('is_post_lock_safe')

    N_tr = int(tr['seq_tiles'].shape[0])
    N_va = int(va['seq_tiles'].shape[0])
    tile_feat_dim = int(tr['tile_feats'].shape[-1])
    glob_feat_dim = int(tr['glob_feats'].shape[-1])

    model = OppSeqReaderNet(tile_feat_dim=tile_feat_dim, glob_feat_dim=glob_feat_dim).to(device)
    n_params = model.count_parameters()
    print(
        f'[NN-Seq] Training OppSeqReaderNet ({n_params:,} params, device={device}, '
        f'train={N_tr}, val={N_va}, epochs={epochs})...',
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    rng = np.random.default_rng(seed)
    best_score = float('inf')
    best_state = None
    best_epoch = 0
    bad_epochs = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(N_tr)
        tr_loss_sum = 0.0
        n_batches = 0

        for start in range(0, N_tr, batch_size):
            idx = perm[start: start + batch_size]
            st = torch.from_numpy(tr['seq_tiles'][idx]).to(device=device, dtype=torch.long)
            sm = torch.from_numpy(tr['seq_meta'][idx]).to(device=device, dtype=torch.float32)
            tf = torch.from_numpy(tr['tile_feats'][idx].astype(np.float32)).to(device=device)
            gf = torch.from_numpy(tr['glob_feats'][idx]).to(device=device, dtype=torch.float32)

            yr = torch.from_numpy(tr['y_ron_34'][idx]).to(device=device, dtype=torch.float32)
            yd = torch.from_numpy(tr['y_dmk_34'][idx]).to(device=device, dtype=torch.float32)
            yp = torch.from_numpy(tr['y_peng_34'][idx]).to(device=device, dtype=torch.float32)
            mh = torch.from_numpy(tr['mask_in_hand_34'][idx]).to(device=device, dtype=torch.bool)
            lck = torch.from_numpy(tr['opp_is_locked'][idx]).to(device=device, dtype=torch.bool).unsqueeze(1)
            unl = ~lck

            # Weight in-hand tiles at 1.0 and off-hand tiles at 0.35 for rich GRU representation
            # while maintaining sharp calibration on actual discard candidates.
            w_tile = torch.where(mh, 1.0, 0.35)
            not_pl_safe = tf[:, :, idx_pl_safe] < 0.5
            rem_ge3 = tf[:, :, idx_rem] >= 0.74
            rem_ge2 = tf[:, :, idx_rem] >= 0.49

            w_ron = (lck & not_pl_safe).to(torch.float32) * w_tile
            w_dmk = (unl & rem_ge3).to(torch.float32) * w_tile
            w_peng = (unl & rem_ge2).to(torch.float32) * w_tile

            logits = model(st, sm, tf, gf)  # [B, 34, 3]
            loss_r, cr = _masked_bce_weighted(logits[:, :, 0], yr, w_ron)
            loss_d, cd = _masked_bce_weighted(logits[:, :, 1], yd, w_dmk)
            loss_p, cp = _masked_bce_weighted(logits[:, :, 2], yp, w_peng)

            loss = (loss_r if cr > 0 else 0.0) + 0.5 * (loss_d if cd > 0 else 0.0) + 0.5 * (loss_p if cp > 0 else 0.0)
            if not isinstance(loss, torch.Tensor):
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()

        # Validation evaluation (exact in-hand metrics)
        va_probs = _predict_opp_seq_batched(model, va, batch_size=max(batch_size, 1024), device=device)
        va_lck = va['opp_is_locked'].astype(bool)[:, None]
        va_mh = va['mask_in_hand_34'].astype(bool)
        va_tf_pl = va['tile_feats'][:, :, idx_pl_safe] < 0.5
        va_tf_rem = va['tile_feats'][:, :, idx_rem]

        m_ron = va_lck & va_mh & va_tf_pl
        m_dmk = (~va_lck) & va_mh & (va_tf_rem >= 0.74)
        m_peng = (~va_lck) & va_mh & (va_tf_rem >= 0.49)

        ron_m = _cls_metrics(va['y_ron_34'][m_ron], np.clip(va_probs[:, :, 0][m_ron], 0.0, 0.95))
        dmk_m = _cls_metrics(va['y_dmk_34'][m_dmk], np.clip(va_probs[:, :, 1][m_dmk], 0.0, 0.95))
        peng_m = _cls_metrics(va['y_peng_34'][m_peng], np.clip(va_probs[:, :, 2][m_peng], 0.0, 0.95))

        val_score = (
            (ron_m['logloss'] if not math.isnan(ron_m['logloss']) else 0.0)
            + 0.25 * (dmk_m['logloss'] if not math.isnan(dmk_m['logloss']) else 0.0)
            + 0.25 * (peng_m['logloss'] if not math.isnan(peng_m['logloss']) else 0.0)
        )

        improved = val_score < best_score - 1e-5
        if improved:
            best_score = val_score
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        print(
            f'  ep {ep:02d}/{epochs} | tr_loss={tr_loss_sum / max(1, n_batches):.4f} '
            f'| val_ron_ll={_fmt(ron_m["logloss"])} (auc={_fmt(ron_m["auc"])}) '
            f'| val_dmk_ll={_fmt(dmk_m["logloss"])} | val_peng_ll={_fmt(peng_m["logloss"])} '
            f'{"*" if improved else ""}',
            flush=True,
        )

        if bad_epochs >= patience:
            print(f'  Early stopping at epoch {ep} (best epoch {best_epoch}).', flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    save_path = os.path.join(out_dir, 'opp_seq_reader.pt')
    meta = {
        'best_epoch': best_epoch,
        'best_val_score': float(best_score),
        'n_params': int(n_params),
        'train_time_sec': float(time.time() - t0),
    }
    save_opp_seq_model(model, save_path, meta=meta)
    print(f'[NN-Seq] Saved {save_path} ({time.time() - t0:.1f}s)', flush=True)
    return meta


# ---------------------------------------------------------------------------
# PyTorch Training: Model 1B-NN (`StateValueResidualNet`)
# ---------------------------------------------------------------------------


def _predict_value_res_batched(model: StateValueResidualNet, X: np.ndarray, batch_size: int = 2048, device: str = 'cpu') -> np.ndarray:
    model.eval()
    N = int(X.shape[0])
    out = np.zeros((N, 2), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            xb = torch.from_numpy(np.ascontiguousarray(X[start:end], dtype=np.float32)).to(device)
            out[start:end] = model(xb).cpu().numpy()
    return out


def train_value_res_nn(
    train_dir: str,
    val_dir: str,
    out_dir: str,
    *,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 6,
    device: str = 'cpu',
    seed: int = 42,
) -> Dict[str, Any]:
    if not HAS_TORCH:
        raise ImportError('PyTorch is required for --train-nn.')

    torch.manual_seed(seed + 100)
    np.random.seed(seed + 100)

    t0 = time.time()
    tr = np.load(os.path.join(train_dir, 'state_value.npz'), allow_pickle=False)
    va = np.load(os.path.join(val_dir, 'state_value.npz'), allow_pickle=False)

    X_tr = np.ascontiguousarray(tr['X_val'], dtype=np.float32)
    X_va = np.ascontiguousarray(va['X_val'], dtype=np.float32)
    y_tr = np.stack(
        [
            tr['y_win_score'].astype(np.float32) - tr['v_off_dp'].astype(np.float32),
            tr['y_total_score'].astype(np.float32),
        ],
        axis=1,
    )
    y_va = np.stack(
        [
            va['y_win_score'].astype(np.float32) - va['v_off_dp'].astype(np.float32),
            va['y_total_score'].astype(np.float32),
        ],
        axis=1,
    )

    mean = X_tr.mean(axis=0)
    std = np.maximum(X_tr.std(axis=0), 1e-6)

    model = StateValueResidualNet(in_dim=int(X_tr.shape[1])).to(device)
    model.set_norm_stats(mean, std)
    n_params = model.count_parameters()
    print(
        f'[NN-Val] Training StateValueResidualNet ({n_params:,} params, device={device}, '
        f'train={len(X_tr)}, val={len(X_va)}, epochs={epochs})...',
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    rng = np.random.default_rng(seed + 100)
    best_rmse = float('inf')
    best_state = None
    best_epoch = 0
    bad_epochs = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(X_tr))
        tr_loss_sum = 0.0
        n_batches = 0

        for start in range(0, len(X_tr), batch_size):
            idx = perm[start: start + batch_size]
            xb = torch.from_numpy(X_tr[idx]).to(device)
            yb = torch.from_numpy(y_tr[idx]).to(device)
            pred = model(xb)
            loss_res = F.mse_loss(pred[:, 0], yb[:, 0])
            loss_tot = F.mse_loss(pred[:, 1], yb[:, 1])
            loss = loss_res + 0.5 * loss_tot

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()

        va_pred = _predict_value_res_batched(model, X_va, batch_size=2048, device=device)
        rmse_res = float(np.sqrt(np.mean((va_pred[:, 0] - y_va[:, 0]) ** 2)))
        rmse_tot = float(np.sqrt(np.mean((va_pred[:, 1] - y_va[:, 1]) ** 2)))

        improved = rmse_res < best_rmse - 1e-5
        if improved:
            best_rmse = rmse_res
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        print(
            f'  ep {ep:02d}/{epochs} | tr_loss={tr_loss_sum / max(1, n_batches):.4f} '
            f'| val_res_rmse={rmse_res:.4f} | val_tot_rmse={rmse_tot:.4f} '
            f'{"*" if improved else ""}',
            flush=True,
        )

        if bad_epochs >= patience:
            print(f'  Early stopping at epoch {ep} (best epoch {best_epoch}).', flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    save_path = os.path.join(out_dir, 'state_value_res.pt')
    meta = {
        'best_epoch': best_epoch,
        'best_val_res_rmse': float(best_rmse),
        'n_params': int(n_params),
        'train_time_sec': float(time.time() - t0),
    }
    save_value_res_model(model, save_path, meta=meta)
    print(f'[NN-Val] Saved {save_path} ({time.time() - t0:.1f}s)', flush=True)
    return meta


# ---------------------------------------------------------------------------
# Held-Out Validation Comparison Table
# ---------------------------------------------------------------------------


def evaluate_and_print_report(val_dir: str, out_dir: str, device: str = 'cpu') -> Dict[str, Any]:
    """Load available XGBoost and PyTorch Route 1 models and print side-by-side val metrics."""
    summary: Dict[str, Any] = {}

    # Load available models
    xgb_bundle = None
    if HAS_XGBOOST and os.path.exists(os.path.join(out_dir, 'xgb_ron.json')):
        xgb_bundle = XGBRoute1Bundle(out_dir, load_ron=True, load_claim=True, load_val=True)

    nn_seq = None
    seq_ckpt = os.path.join(out_dir, 'opp_seq_reader.pt')
    if HAS_TORCH and os.path.exists(seq_ckpt):
        nn_seq = load_opp_seq_model(seq_ckpt, device=device, as_numpy=False)

    nn_val = None
    val_ckpt = os.path.join(out_dir, 'state_value_res.pt')
    if HAS_TORCH and os.path.exists(val_ckpt):
        nn_val = load_value_res_model(val_ckpt, device=device, as_numpy=False)

    print('\n' + '=' * 86)
    print('  ROUTE 1 HELD-OUT VALIDATION COMPARISON')
    print('=' * 86)

    # ------------------------------------------------------------------
    # 1. P(ron | locked_opp, tile)
    # ------------------------------------------------------------------
    ron_path = os.path.join(val_dir, 'risk_ron.npz')
    seq_path = os.path.join(val_dir, 'risk_seq.npz')
    va_seq_probs = None
    va_seq = None

    if nn_seq is not None and os.path.exists(seq_path):
        va_seq_npz = np.load(seq_path, allow_pickle=False)
        va_seq = {k: va_seq_npz[k] for k in va_seq_npz.files}
        va_seq_probs = _predict_opp_seq_batched(nn_seq, va_seq, batch_size=1024, device=device)

    if os.path.exists(ron_path):
        va_ron = np.load(ron_path, allow_pickle=False)
        X_ron = va_ron['X_ron']
        y_ron = va_ron['y_ron']
        heur_ron = va_ron['heur_ron']
        rfnames = [str(x) for x in va_ron['feat_names'].tolist()] if 'feat_names' in va_ron else TILE_RISK_FEAT_NAMES
        idx_pl_tab = rfnames.index('is_post_lock_safe')
        not_safe_tab = X_ron[:, idx_pl_tab] < 0.5

        p_xgb_ron = None
        if xgb_bundle is not None and xgb_bundle.bst_ron is not None:
            p_xgb_ron = np.clip(xgb_bundle.predict_ron(X_ron), 0.0, 0.95)
            p_xgb_ron[~not_safe_tab] = 0.0

        p_nn_ron_all = None
        y_nn_ron_all = None
        not_safe_seq = None
        if va_seq_probs is not None and va_seq is not None:
            sfnames = [str(x) for x in va_seq['tile_feat_names'].tolist()] if 'tile_feat_names' in va_seq else OPP_SEQ_TILE_FEAT_NAMES
            idx_pl_seq = sfnames.index('is_post_lock_safe')
            lck_mask = va_seq['opp_is_locked'].astype(bool)[:, None]
            mh_mask = va_seq['mask_in_hand_34'].astype(bool)
            in_hand_lck = lck_mask & mh_mask
            pl_safe_seq = va_seq['tile_feats'][:, :, idx_pl_seq] >= 0.5

            p_raw = np.clip(va_seq_probs[:, :, 0], 0.0, 0.95).copy()
            p_raw[pl_safe_seq] = 0.0
            p_nn_ron_all = p_raw[in_hand_lck]
            y_nn_ron_all = va_seq['y_ron_34'][in_hand_lck]
            not_safe_seq = (~pl_safe_seq)[in_hand_lck]

        print('\n[1A] P(ron | locked_opp, tile) — Non-Post-Lock-Safe In-Hand Tiles')
        print(f'  {"Model":<22} {"N":>9} {"PosRate":>8} {"ROC-AUC":>8} {"LogLoss":>9} {"Brier":>8} {"Calib":>7}')
        print('  ' + '-' * 75)
        rows_ron_ns: Dict[str, Dict[str, float]] = {}
        m_h_ns = _cls_metrics(y_ron[not_safe_tab], heur_ron[not_safe_tab])
        rows_ron_ns['Heuristic V2ScoreDP'] = m_h_ns
        if p_xgb_ron is not None:
            rows_ron_ns['XGB-Ron'] = _cls_metrics(y_ron[not_safe_tab], p_xgb_ron[not_safe_tab])
        if p_nn_ron_all is not None:
            rows_ron_ns['NN-SeqRon'] = _cls_metrics(y_nn_ron_all[not_safe_seq], p_nn_ron_all[not_safe_seq])
        if p_xgb_ron is not None and p_nn_ron_all is not None and p_nn_ron_all.shape == p_xgb_ron.shape:
            p_bl = 0.5 * p_xgb_ron + 0.5 * p_nn_ron_all
            rows_ron_ns['Blend (0.5 XGB+NN)'] = _cls_metrics(y_ron[not_safe_tab], p_bl[not_safe_tab])

        for name, m in rows_ron_ns.items():
            print(
                f'  {name:<22} {m["n"]:>9d} {_fmt(m["pos_rate"]):>8} {_fmt(m["auc"]):>8} '
                f'{_fmt(m["logloss"]):>9} {_fmt(m["brier"]):>8} {_fmt(m["calib"], 3):>7}'
            )
        summary['ron_non_safe'] = rows_ron_ns

        print('\n[1A-all] P(ron | locked_opp, tile) — All In-Hand Tiles (incl. Post-Lock-Safe)')
        print(f'  {"Model":<22} {"N":>9} {"PosRate":>8} {"ROC-AUC":>8} {"LogLoss":>9} {"Brier":>8} {"Calib":>7}')
        print('  ' + '-' * 75)
        rows_ron_all: Dict[str, Dict[str, float]] = {}
        rows_ron_all['Heuristic V2ScoreDP'] = _cls_metrics(y_ron, heur_ron)
        if p_xgb_ron is not None:
            rows_ron_all['XGB-Ron'] = _cls_metrics(y_ron, p_xgb_ron)
        if p_nn_ron_all is not None:
            rows_ron_all['NN-SeqRon'] = _cls_metrics(y_nn_ron_all, p_nn_ron_all)
        if p_xgb_ron is not None and p_nn_ron_all is not None and p_nn_ron_all.shape == p_xgb_ron.shape:
            p_bl = 0.5 * p_xgb_ron + 0.5 * p_nn_ron_all
            rows_ron_all['Blend (0.5 XGB+NN)'] = _cls_metrics(y_ron, p_bl)

        for name, m in rows_ron_all.items():
            print(
                f'  {name:<22} {m["n"]:>9d} {_fmt(m["pos_rate"]):>8} {_fmt(m["auc"]):>8} '
                f'{_fmt(m["logloss"]):>9} {_fmt(m["brier"]):>8} {_fmt(m["calib"], 3):>7}'
            )
        summary['ron_all_in_hand'] = rows_ron_all

    # ------------------------------------------------------------------
    # 2. P(daiminkan | unlocked_opp, tile) & 3. P(peng | unlocked_opp, tile)
    # ------------------------------------------------------------------
    claim_path = os.path.join(val_dir, 'risk_claim.npz')
    if os.path.exists(claim_path):
        va_clm = np.load(claim_path, allow_pickle=False)
        X_clm = va_clm['X_claim']
        y_dmk = va_clm['y_dmk']
        y_peng = va_clm['y_peng']
        heur_dmk = va_clm['heur_dmk']
        cfnames = [str(x) for x in va_clm['feat_names'].tolist()] if 'feat_names' in va_clm else TILE_RISK_FEAT_NAMES
        idx_rem_tab = cfnames.index('rem_copies_est')
        rem_tab = X_clm[:, idx_rem_tab]

        rows_dmk: Dict[str, Dict[str, float]] = {}
        rows_dmk['Heuristic V2ScoreDP'] = _cls_metrics(y_dmk, heur_dmk)
        if xgb_bundle is not None and xgb_bundle.bst_dmk is not None:
            p_xgb_dmk = np.clip(xgb_bundle.predict_dmk(X_clm), 0.0, 0.95)
            p_xgb_dmk[rem_tab < 2.5] = 0.0
            rows_dmk['XGB-Dmk'] = _cls_metrics(y_dmk, p_xgb_dmk)

        rows_peng: Dict[str, Dict[str, float]] = {}
        if xgb_bundle is not None and xgb_bundle.bst_peng is not None:
            p_xgb_peng = np.clip(xgb_bundle.predict_peng(X_clm), 0.0, 0.95)
            p_xgb_peng[rem_tab < 1.5] = 0.0
            rows_peng['XGB-Peng'] = _cls_metrics(y_peng, p_xgb_peng)

        if va_seq_probs is not None and va_seq is not None:
            sfnames = [str(x) for x in va_seq['tile_feat_names'].tolist()] if 'tile_feat_names' in va_seq else OPP_SEQ_TILE_FEAT_NAMES
            idx_rem_seq = sfnames.index('rem_copies_norm')
            unl_mask = (~va_seq['opp_is_locked'].astype(bool))[:, None]
            mh_mask = va_seq['mask_in_hand_34'].astype(bool)
            in_hand_unl = unl_mask & mh_mask
            rem_seq = va_seq['tile_feats'][:, :, idx_rem_seq]

            p_nn_dmk = np.clip(va_seq_probs[:, :, 1], 0.0, 0.95).copy()
            p_nn_dmk[rem_seq < 0.74] = 0.0
            rows_dmk['NN-SeqDmk'] = _cls_metrics(va_seq['y_dmk_34'][in_hand_unl], p_nn_dmk[in_hand_unl])

            p_nn_peng = np.clip(va_seq_probs[:, :, 2], 0.0, 0.95).copy()
            p_nn_peng[rem_seq < 0.49] = 0.0
            rows_peng['NN-SeqPeng'] = _cls_metrics(va_seq['y_peng_34'][in_hand_unl], p_nn_peng[in_hand_unl])

        print('\n[1A-dmk] P(daiminkan | unlocked_opp, tile) — In-Hand Tiles')
        print(f'  {"Model":<22} {"N":>9} {"PosRate":>8} {"ROC-AUC":>8} {"LogLoss":>9} {"Brier":>8} {"Calib":>7}')
        print('  ' + '-' * 75)
        for name, m in rows_dmk.items():
            print(
                f'  {name:<22} {m["n"]:>9d} {_fmt(m["pos_rate"], 5):>8} {_fmt(m["auc"]):>8} '
                f'{_fmt(m["logloss"]):>9} {_fmt(m["brier"], 5):>8} {_fmt(m["calib"], 3):>7}'
            )
        summary['daiminkan'] = rows_dmk

        print('\n[1A-peng] P(peng | unlocked_opp, tile) — In-Hand Tiles')
        print(f'  {"Model":<22} {"N":>9} {"PosRate":>8} {"ROC-AUC":>8} {"LogLoss":>9} {"Brier":>8} {"Calib":>7}')
        print('  ' + '-' * 75)
        for name, m in rows_peng.items():
            print(
                f'  {name:<22} {m["n"]:>9d} {_fmt(m["pos_rate"]):>8} {_fmt(m["auc"]):>8} '
                f'{_fmt(m["logloss"]):>9} {_fmt(m["brier"]):>8} {_fmt(m["calib"], 3):>7}'
            )
        summary['peng'] = rows_peng

    # ------------------------------------------------------------------
    # 4. State Value Residual (1B)
    # ------------------------------------------------------------------
    val_path = os.path.join(val_dir, 'state_value.npz')
    if os.path.exists(val_path):
        va_val = np.load(val_path, allow_pickle=False)
        X_val = va_val['X_val']
        y_ws = va_val['y_win_score'].astype(np.float64)
        y_ts = va_val['y_total_score'].astype(np.float64)
        v_off = va_val['v_off_dp'].astype(np.float64)

        val_rows: Dict[str, Dict[str, float]] = {}

        def _add_val_row(label: str, pred: np.ndarray) -> None:
            mw = _reg_metrics(y_ws, pred)
            mt = _reg_metrics(y_ts, pred)
            val_rows[label] = {
                'rmse_win': mw['rmse'],
                'r2_win': mw['r2'],
                'corr_win': mw['corr'],
                'rmse_tot': mt['rmse'],
                'r2_tot': mt['r2'],
                'corr_tot': mt['corr'],
            }

        _add_val_row('V_off_dp (baseline)', v_off)

        if xgb_bundle is not None and xgb_bundle.bst_val_res is not None:
            p_xgb_res = xgb_bundle.predict_val_res(X_val).astype(np.float64)
            _add_val_row('V_off_dp + XGB_res', v_off + p_xgb_res)
        if xgb_bundle is not None and xgb_bundle.bst_val_tot is not None:
            p_xgb_tot = xgb_bundle.predict_val_tot(X_val).astype(np.float64)
            _add_val_row('XGB_tot (direct)', p_xgb_tot)

        if nn_val is not None:
            p_nn = _predict_value_res_batched(nn_val, X_val, batch_size=2048, device=device).astype(np.float64)
            _add_val_row('V_off_dp + NN_res', v_off + p_nn[:, 0])
            _add_val_row('NN_tot (direct)', p_nn[:, 1])

        print(f'\n[1B] State Value Residual (N={len(y_ws)})')
        print(
            f'  {"Model":<22} {"RMSE(win)":>10} {"R2(win)":>8} {"r(win)":>8} '
            f'{"RMSE(tot)":>10} {"R2(tot)":>8} {"r(tot)":>8}'
        )
        print('  ' + '-' * 78)
        for name, m in val_rows.items():
            print(
                f'  {name:<22} {_fmt(m["rmse_win"]):>10} {_fmt(m["r2_win"]):>8} {_fmt(m["corr_win"]):>8} '
                f'{_fmt(m["rmse_tot"]):>10} {_fmt(m["r2_tot"]):>8} {_fmt(m["corr_tot"]):>8}'
            )
        summary['state_value'] = val_rows

    # ------------------------------------------------------------------
    # 5. Top-10 Feature Importances (Gain) for xgb_ron and xgb_dmk
    # ------------------------------------------------------------------
    if xgb_bundle is not None:
        print('\n[Insight] Top-10 Feature Importances (Gain)')
        top_feats: Dict[str, List[Tuple[str, float]]] = {}
        for key, bst in (('xgb_ron', xgb_bundle.bst_ron), ('xgb_dmk', xgb_bundle.bst_dmk)):
            if bst is None:
                continue
            gains = sorted(bst.get_score(importance_type='gain').items(), key=lambda kv: -kv[1])[:10]
            top_feats[key] = [(k, float(v)) for k, v in gains]
            print(f'  {key}:')
            for rank, (fname, gval) in enumerate(gains, start=1):
                print(f'    {rank:2d}. {fname:<28} gain={gval:10.2f}')
        summary['top_features_gain'] = top_feats

    print('=' * 86 + '\n', flush=True)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'eval_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Train & evaluate Route 1 (Neuro-Symbolic Hybrid) models.')
    parser.add_argument('--train-dir', type=str, default='output/ml_v2/train', help='Training dataset directory.')
    parser.add_argument('--val-dir', type=str, default='output/ml_v2/val', help='Validation dataset directory.')
    parser.add_argument('--out-dir', type=str, default='output/ml_v2/models/route1', help='Model output directory.')
    parser.add_argument('--train-xgb', action='store_true', help='Train XGBoost models (ron, dmk, peng, val_res, val_tot).')
    parser.add_argument('--train-nn', action='store_true', help='Train PyTorch models (OppSeqReaderNet, StateValueResidualNet).')
    parser.add_argument('--eval-only', action='store_true', help='Skip training and print held-out validation report.')
    parser.add_argument('--epochs-seq', type=int, default=25, help='Max epochs for OppSeqReaderNet.')
    parser.add_argument('--epochs-val', type=int, default=30, help='Max epochs for StateValueResidualNet.')
    parser.add_argument('--batch-size', type=int, default=512, help='Minibatch size for PyTorch training.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate for PyTorch models.')
    parser.add_argument('--xgb-estimators', type=int, default=400, help='Max boosting rounds for XGBoost.')
    parser.add_argument('--xgb-early-stop', type=int, default=30, help='Early stopping rounds for XGBoost.')
    parser.add_argument('--xgb-threads', type=int, default=0, help='XGBoost training thread count (0=auto).')
    parser.add_argument('--device', type=str, default='cpu', help='PyTorch device (cpu, cuda, mps).')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    args = parser.parse_args(argv)

    do_xgb = args.train_xgb
    do_nn = args.train_nn
    if not args.eval_only and (not do_xgb) and (not do_nn):
        do_xgb = True
        do_nn = True

    os.makedirs(args.out_dir, exist_ok=True)

    if do_xgb:
        t0 = time.time()
        train_xgb_risk_models(
            args.train_dir,
            args.val_dir,
            args.out_dir,
            n_estimators=args.xgb_estimators,
            early_stopping_rounds=args.xgb_early_stop,
            seed=args.seed,
            nthread=args.xgb_threads,
            verbose=True,
        )
        print(f'[XGB] All 5 XGBoost models trained & saved in {time.time() - t0:.1f}s\n', flush=True)

    if do_nn:
        train_opp_seq_nn(
            args.train_dir,
            args.val_dir,
            args.out_dir,
            epochs=args.epochs_seq,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            seed=args.seed,
        )
        train_value_res_nn(
            args.train_dir,
            args.val_dir,
            args.out_dir,
            epochs=args.epochs_val,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            seed=args.seed,
        )

    evaluate_and_print_report(args.val_dir, args.out_dir, device=args.device)


if __name__ == '__main__':
    main()
