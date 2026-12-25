# -*- coding: utf-8 -*-
"""Route 3 trainer: SuitIsolatedTileNet with 6x suit-permutation augmentation & God-view aux heads.

Supports:
  - Standard Behavioral Cloning + Multi-Task God-View Aux Heads (default)
  - Ablation `--no-aux` (pure masked policy CE, zero aux gradient)
  - Advantage-Weighted fine-tuning (`--init-ckpt` + optional `--sample-weights` or
    `sample_weight` / `e2e_sample_weight` array inside `e2e_dataset.npz`)

CLI example:
    PYTHONPATH=. /opt/homebrew/bin/python3.13 algo/ml/train_route3.py \
        --train-dir output/ml_v2/train \
        --val-dir output/ml_v2/val \
        --out output/ml_v2/route3_best.pt \
        --epochs 18 --batch-size 256 --threads 6
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure repo root is importable when invoked directly
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from algo.ml.features import E2E_GLOB_DIM, E2E_TILE_CHANNELS
from algo.ml.route3_models import (
    SuitIsolatedTileNet,
    count_parameters,
    load_e2e_checkpoint,
    save_e2e_checkpoint,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Exact 6x Suit-Permutation Symmetry Tables (Wan=0, Tiao=1, Tong=2; Honors=27..33 fixed)
# ---------------------------------------------------------------------------

SUIT_PERMS: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


def build_suit_perm_tables() -> Tuple[np.ndarray, np.ndarray]:
    """Build exact `(gather_idx [6, 34], action_map [6, 34])` int64 tables.

    For permutation `p = SUIT_PERMS[pid]`:
      - New suit `s` receives old suit `p[s]`, so for any tile-indexed array `A[..., 34]`:
            `A_new[..., new_t] = A[..., gather_idx[pid, new_t]]`
      - Old tile index `old_t` moves to `new_t = action_map[pid, old_t]`, satisfying:
            `gather_idx[pid, action_map[pid, t]] == t`
            `action_map[pid, gather_idx[pid, t]] == t`
        for every `pid in 0..5` and every `t in 0..33`.
      - Honor tiles `27..33` are invariant under all 6 permutations.
    """
    gather_idx = np.zeros((6, 34), dtype=np.int64)
    action_map = np.zeros((6, 34), dtype=np.int64)
    for pid, perm in enumerate(SUIT_PERMS):
        inv_perm = [0, 0, 0]
        for new_s, old_s in enumerate(perm):
            inv_perm[old_s] = new_s
        for new_s in range(3):
            old_s = perm[new_s]
            for r in range(9):
                gather_idx[pid, new_s * 9 + r] = old_s * 9 + r
        for old_s in range(3):
            new_s = inv_perm[old_s]
            for r in range(9):
                action_map[pid, old_s * 9 + r] = new_s * 9 + r
        for h in range(27, 34):
            gather_idx[pid, h] = h
            action_map[pid, h] = h
    return gather_idx, action_map


_GATHER_IDX_NP, _ACTION_MAP_NP = build_suit_perm_tables()
_GATHER_IDX_TORCH_CACHE: Dict[str, Any] = {}
_ACTION_MAP_TORCH_CACHE: Dict[str, Any] = {}


def _get_perm_tensors(device: Any) -> Tuple[Any, Any]:
    key = str(device)
    g = _GATHER_IDX_TORCH_CACHE.get(key)
    a = _ACTION_MAP_TORCH_CACHE.get(key)
    if g is None or a is None:
        g = torch.as_tensor(_GATHER_IDX_NP, dtype=torch.long, device=device)
        a = torch.as_tensor(_ACTION_MAP_NP, dtype=torch.long, device=device)
        _GATHER_IDX_TORCH_CACHE[key] = g
        _ACTION_MAP_TORCH_CACHE[key] = a
    return g, a


def permute_e2e_batch(
    tile_planes: Any,
    legal_mask: Any,
    action: Any,
    aux_ron: Any,
    aux_opp_waits: Any,
    aux_dmk: Any,
    perm_ids: Optional[Any] = None,
) -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Apply per-sample exact suit permutation to a Route 3 training batch.

    Args:
        tile_planes   : `[B, C_tile, 34]`
        legal_mask    : `[B, 34]`
        action        : `[B]` (int64 in `0..33`)
        aux_ron       : `[B, 34]`
        aux_opp_waits : `[B, 3, 34]`
        aux_dmk       : `[B, 34]`
        perm_ids      : optional `int64[B]` in `0..5`; sampled uniformly if None.

    Returns:
        `(tile_planes_p, legal_mask_p, action_p, aux_ron_p, aux_opp_waits_p, aux_dmk_p)`
    """
    if not _HAS_TORCH:
        raise ImportError('PyTorch is required for permute_e2e_batch.')
    bsz, c_tile, _ = tile_planes.shape
    device = tile_planes.device
    gather_tbl, action_tbl = _get_perm_tensors(device)

    if perm_ids is None:
        perm_ids = torch.randint(0, 6, (bsz,), dtype=torch.long, device=device)
    else:
        perm_ids = torch.as_tensor(perm_ids, dtype=torch.long, device=device)
        if perm_ids.ndim == 0:
            perm_ids = perm_ids.expand(bsz)

    idx = gather_tbl[perm_ids]  # [B, 34]
    planes_p = torch.gather(tile_planes, 2, idx.unsqueeze(1).expand(-1, c_tile, -1))
    legal_p = torch.gather(legal_mask, 1, idx)
    action_p = action_tbl[perm_ids, action.long()]
    ron_p = torch.gather(aux_ron, 1, idx)
    waits_p = torch.gather(aux_opp_waits, 2, idx.unsqueeze(1).expand(-1, aux_opp_waits.shape[1], -1))
    dmk_p = torch.gather(aux_dmk, 1, idx)
    return planes_p, legal_p, action_p, ron_p, waits_p, dmk_p


# ---------------------------------------------------------------------------
# Dataset loading & metric utilities
# ---------------------------------------------------------------------------


def _resolve_e2e_npz_path(path_or_dir: str) -> str:
    if os.path.isdir(path_or_dir):
        cand = os.path.join(path_or_dir, 'e2e_dataset.npz')
        if os.path.isfile(cand):
            return cand
        raise FileNotFoundError(f'No e2e_dataset.npz found inside directory: {path_or_dir}')
    if os.path.isfile(path_or_dir):
        return path_or_dir
    raise FileNotFoundError(f'Dataset path not found: {path_or_dir}')


def load_e2e_dataset(
    path_or_dir: str,
    sample_weights_path: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """Load `e2e_dataset.npz` into memory-efficient numpy arrays."""
    npz_path = _resolve_e2e_npz_path(path_or_dir)
    with np.load(npz_path, allow_pickle=False) as d:
        data: Dict[str, np.ndarray] = {
            'tile_planes': np.asarray(d['e2e_tile_planes'], dtype=np.float16),
            'glob': np.asarray(d['e2e_glob'], dtype=np.float32),
            'legal_mask': np.asarray(d['e2e_legal_mask'], dtype=np.uint8),
            'action': np.asarray(d['e2e_action'], dtype=np.int64),
            'aux_ron': np.asarray(d['e2e_aux_ron'], dtype=np.uint8),
            'aux_opp_waits': np.asarray(d['e2e_aux_opp_waits'], dtype=np.uint8),
            'aux_dmk': np.asarray(d['e2e_aux_dmk'], dtype=np.uint8),
            'aux_value': np.asarray(d['e2e_aux_value'], dtype=np.float32),
            'has_locked': np.asarray(d['e2e_has_locked'], dtype=np.uint8),
        }
        if 'e2e_sample_weight' in d:
            data['sample_weight'] = np.asarray(d['e2e_sample_weight'], dtype=np.float32)
        elif 'sample_weight' in d:
            data['sample_weight'] = np.asarray(d['sample_weight'], dtype=np.float32)

    n = data['action'].shape[0]
    if sample_weights_path is not None:
        if sample_weights_path.endswith('.npz'):
            with np.load(sample_weights_path, allow_pickle=False) as wd:
                key = 'sample_weight' if 'sample_weight' in wd else list(wd.keys())[0]
                w = np.asarray(wd[key], dtype=np.float32)
        else:
            w = np.asarray(np.load(sample_weights_path), dtype=np.float32)
        if w.shape[0] != n:
            raise ValueError(f'sample_weight length {w.shape[0]} != dataset length {n}')
        data['sample_weight'] = w

    if 'sample_weight' not in data:
        data['sample_weight'] = np.ones((n,), dtype=np.float32)

    return data


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size < 2:
        return float('nan')
    pos = int(np.sum(y_true > 0))
    if pos == 0 or pos == y_true.size:
        return float('nan')
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_true, y_score))
    except Exception:
        # Pure-numpy Mann-Whitney fallback if sklearn unavailable
        order = np.argsort(y_score, kind='mergesort')
        y_sorted = y_true[order] > 0
        ranks = np.arange(1, y_true.size + 1, dtype=np.float64)
        n_pos = float(pos)
        n_neg = float(y_true.size - pos)
        sum_pos_ranks = float(ranks[y_sorted].sum())
        return (sum_pos_ranks - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg)


def _safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float('nan')
    x_f = x.astype(np.float64, copy=False)
    y_f = y.astype(np.float64, copy=False)
    xm = x_f - x_f.mean()
    ym = y_f - y_f.mean()
    denom = math.sqrt(float(np.dot(xm, xm) * np.dot(ym, ym)))
    if denom <= 1e-12:
        return float('nan')
    return float(np.dot(xm, ym) / denom)


# ---------------------------------------------------------------------------
# Loss computation
# ---------------------------------------------------------------------------


def compute_route3_losses(
    out: Dict[str, Any],
    legal_mask: Any,
    action: Any,
    aux_ron: Any,
    aux_opp_waits: Any,
    aux_dmk: Any,
    aux_value: Any,
    has_locked: Any,
    sample_weight: Any,
    *,
    use_aux: bool = True,
    ron_locked_weight: float = 4.0,
    waits_pos_weight: float = 10.0,
    dmk_pos_weight: float = 15.0,
    w_ron: float = 1.0,
    w_waits: float = 0.5,
    w_dmk: float = 0.25,
    w_val: float = 0.15,
) -> Tuple[Any, Dict[str, float]]:
    """Compute masked policy CE + 4 God-View auxiliary losses."""
    legal_bool = legal_mask > 0
    masked_logits = out['policy_logits'].masked_fill(~legal_bool, -1e9)
    ce_per = F.cross_entropy(masked_logits, action, reduction='none')
    sw = sample_weight.float().clamp_min(0.0)
    l_pol = (ce_per * sw).sum() / sw.sum().clamp_min(1e-8)

    if not use_aux:
        zero = l_pol.new_tensor(0.0)
        return l_pol, {
            'loss': float(l_pol.item()),
            'l_pol': float(l_pol.item()),
            'l_ron': 0.0,
            'l_waits': 0.0,
            'l_dmk': 0.0,
            'l_val': 0.0,
        }

    # 1. Aux Ron BCE (masked to legal tiles, weighted 4x on has_locked==1 rows)
    ron_bce = F.binary_cross_entropy_with_logits(
        out['aux_ron_logits'], aux_ron.float(), reduction='none'
    )
    row_w = torch.where(has_locked > 0, float(ron_locked_weight), 1.0)
    ron_w = legal_bool.float() * row_w.unsqueeze(1)
    l_ron = (ron_bce * ron_w).sum() / ron_w.sum().clamp_min(1.0)

    # 2. Aux Opponent Waits BCE (pos_weight=10.0)
    pw_waits = out['aux_opp_waits_logits'].new_tensor(float(waits_pos_weight))
    l_waits = F.binary_cross_entropy_with_logits(
        out['aux_opp_waits_logits'], aux_opp_waits.float(), pos_weight=pw_waits
    )

    # 3. Aux Daiminkan BCE (pos_weight=15.0)
    pw_dmk = out['aux_dmk_logits'].new_tensor(float(dmk_pos_weight))
    l_dmk = F.binary_cross_entropy_with_logits(
        out['aux_dmk_logits'], aux_dmk.float(), pos_weight=pw_dmk
    )

    # 4. Aux Value SmoothL1Loss
    l_val = F.smooth_l1_loss(out['aux_value'], aux_value.float(), beta=2.0)

    total = l_pol + w_ron * l_ron + w_waits * l_waits + w_dmk * l_dmk + w_val * l_val
    return total, {
        'loss': float(total.item()),
        'l_pol': float(l_pol.item()),
        'l_ron': float(l_ron.item()),
        'l_waits': float(l_waits.item()),
        'l_dmk': float(l_dmk.item()),
        'l_val': float(l_val.item()),
    }


# ---------------------------------------------------------------------------
# Epoch runner (Train / Eval)
# ---------------------------------------------------------------------------


def _run_epoch(
    model: SuitIsolatedTileNet,
    data: Dict[str, np.ndarray],
    *,
    batch_size: int,
    device: str,
    optimizer: Optional[Any] = None,
    suit_aug: bool = False,
    use_aux: bool = True,
    ron_locked_weight: float = 4.0,
    waits_pos_weight: float = 10.0,
    dmk_pos_weight: float = 15.0,
    w_ron: float = 1.0,
    w_waits: float = 0.5,
    w_dmk: float = 0.25,
    w_val: float = 0.15,
    grad_clip: float = 2.0,
    rng: Optional[np.random.Generator] = None,
    max_auc_samples: int = 400_000,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    n = data['action'].shape[0]
    if n == 0:
        raise ValueError('Empty dataset passed to _run_epoch.')

    order = rng.permutation(n) if (is_train and rng is not None) else np.arange(n, dtype=np.int64)

    sum_loss = 0.0
    sum_l_pol = 0.0
    sum_l_ron = 0.0
    sum_l_waits = 0.0
    sum_l_dmk = 0.0
    sum_l_val = 0.0
    n_correct_top1 = 0
    n_correct_top3 = 0
    n_seen = 0

    ron_y_parts: List[np.ndarray] = []
    ron_p_parts: List[np.ndarray] = []
    waits_y_parts: List[np.ndarray] = []
    waits_p_parts: List[np.ndarray] = []
    val_y_parts: List[np.ndarray] = []
    val_p_parts: List[np.ndarray] = []
    ron_collected = 0
    waits_collected = 0

    ctx = torch.enable_grad() if is_train else torch.inference_mode()
    with ctx:
        for start in range(0, n, batch_size):
            b_idx = order[start:start + batch_size]
            bsz = int(b_idx.shape[0])

            planes = torch.as_tensor(
                data['tile_planes'][b_idx], dtype=torch.float32, device=device
            )
            glob_v = torch.as_tensor(data['glob'][b_idx], dtype=torch.float32, device=device)
            legal = torch.as_tensor(data['legal_mask'][b_idx], dtype=torch.uint8, device=device)
            act = torch.as_tensor(data['action'][b_idx], dtype=torch.long, device=device)
            a_ron = torch.as_tensor(data['aux_ron'][b_idx], dtype=torch.uint8, device=device)
            a_waits = torch.as_tensor(data['aux_opp_waits'][b_idx], dtype=torch.uint8, device=device)
            a_dmk = torch.as_tensor(data['aux_dmk'][b_idx], dtype=torch.uint8, device=device)
            a_val = torch.as_tensor(data['aux_value'][b_idx], dtype=torch.float32, device=device)
            h_lck = torch.as_tensor(data['has_locked'][b_idx], dtype=torch.uint8, device=device)
            sw = torch.as_tensor(data['sample_weight'][b_idx], dtype=torch.float32, device=device)

            if is_train and suit_aug:
                planes, legal, act, a_ron, a_waits, a_dmk = permute_e2e_batch(
                    planes, legal, act, a_ron, a_waits, a_dmk
                )

            out = model(planes, glob_v)
            loss, ld = compute_route3_losses(
                out,
                legal,
                act,
                a_ron,
                a_waits,
                a_dmk,
                a_val,
                h_lck,
                sw,
                use_aux=use_aux,
                ron_locked_weight=ron_locked_weight,
                waits_pos_weight=waits_pos_weight,
                dmk_pos_weight=dmk_pos_weight,
                w_ron=w_ron,
                w_waits=w_waits,
                w_dmk=w_dmk,
                w_val=w_val,
            )

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            # Metrics (detached)
            with torch.no_grad():
                masked_pol = out['policy_logits'].masked_fill(legal == 0, -1e9)
                top3 = masked_pol.topk(3, dim=1).indices
                n_correct_top1 += int((top3[:, 0] == act).sum().item())
                n_correct_top3 += int((top3 == act.unsqueeze(1)).any(dim=1).sum().item())

                # Ron AUC on locked rows & legal tiles
                lck_rows = h_lck > 0
                if bool(lck_rows.any()) and ron_collected < max_auc_samples:
                    sel_mask = (legal[lck_rows] > 0)
                    if bool(sel_mask.any()):
                        ry = a_ron[lck_rows][sel_mask].detach().cpu().numpy()
                        rp = torch.sigmoid(out['aux_ron_logits'][lck_rows][sel_mask]).detach().cpu().numpy()
                        ron_y_parts.append(ry)
                        ron_p_parts.append(rp)
                        ron_collected += int(ry.size)

                # Waits AUC (all opponents × 34 tiles, capped for speed on huge sets)
                if waits_collected < max_auc_samples:
                    wy = a_waits.reshape(-1).detach().cpu().numpy()
                    wp = torch.sigmoid(out['aux_opp_waits_logits'].reshape(-1)).detach().cpu().numpy()
                    waits_y_parts.append(wy)
                    waits_p_parts.append(wp)
                    waits_collected += int(wy.size)

                val_y_parts.append(a_val.detach().cpu().numpy())
                val_p_parts.append(out['aux_value'].detach().cpu().numpy())

            sum_loss += ld['loss'] * bsz
            sum_l_pol += ld['l_pol'] * bsz
            sum_l_ron += ld['l_ron'] * bsz
            sum_l_waits += ld['l_waits'] * bsz
            sum_l_dmk += ld['l_dmk'] * bsz
            sum_l_val += ld['l_val'] * bsz
            n_seen += bsz

    ron_auc = (
        _safe_roc_auc(np.concatenate(ron_y_parts), np.concatenate(ron_p_parts))
        if ron_y_parts
        else float('nan')
    )
    waits_auc = (
        _safe_roc_auc(np.concatenate(waits_y_parts), np.concatenate(waits_p_parts))
        if waits_y_parts
        else float('nan')
    )
    val_corr = _safe_pearson_corr(np.concatenate(val_y_parts), np.concatenate(val_p_parts))

    inv_n = 1.0 / max(1, n_seen)
    return {
        'loss': sum_loss * inv_n,
        'l_pol': sum_l_pol * inv_n,
        'l_ron': sum_l_ron * inv_n,
        'l_waits': sum_l_waits * inv_n,
        'l_dmk': sum_l_dmk * inv_n,
        'l_val': sum_l_val * inv_n,
        'policy_top1_acc': n_correct_top1 * inv_n,
        'policy_top3_acc': n_correct_top3 * inv_n,
        'ron_auc': ron_auc,
        'waits_auc': waits_auc,
        'val_corr': val_corr,
    }


def _fmt(v: float, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return '   nan'
    return f'{v:.{digits}f}'


# ---------------------------------------------------------------------------
# Training entrypoint
# ---------------------------------------------------------------------------


def train_route3(
    train_path: str,
    val_path: str,
    out_path: str,
    *,
    epochs: int = 18,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    threads: int = 6,
    seed: int = 42,
    device: str = 'cpu',
    use_aux: bool = True,
    suit_aug: bool = True,
    init_ckpt: Optional[str] = None,
    sample_weights_path: Optional[str] = None,
    channels: int = 64,
    n_suit_blocks: int = 3,
    n_honor_blocks: int = 2,
    n_tf_layers: int = 2,
    tf_heads: int = 4,
    tf_ff: int = 128,
    dropout: float = 0.05,
    ron_locked_weight: float = 4.0,
    waits_pos_weight: float = 10.0,
    dmk_pos_weight: float = 15.0,
    w_ron: float = 1.0,
    w_waits: float = 0.5,
    w_dmk: float = 0.25,
    w_val: float = 0.15,
    verbose: bool = True,
) -> Dict[str, Any]:
    if not _HAS_TORCH:
        raise ImportError('PyTorch is required to train Route 3.')

    if device == 'cpu' and threads > 0:
        torch.set_num_threads(int(threads))

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    train_data = load_e2e_dataset(train_path, sample_weights_path=sample_weights_path)
    val_data = load_e2e_dataset(val_path)

    c_tile = int(train_data['tile_planes'].shape[1])
    f_glob = int(train_data['glob'].shape[1])

    if init_ckpt is not None:
        model, _ = load_e2e_checkpoint(init_ckpt, device=device)
    else:
        model = SuitIsolatedTileNet(
            c_tile=c_tile,
            f_glob=f_glob,
            channels=channels,
            n_suit_blocks=n_suit_blocks,
            n_honor_blocks=n_honor_blocks,
            n_tf_layers=n_tf_layers,
            tf_heads=tf_heads,
            tf_ff=tf_ff,
            dropout=dropout,
        ).to(device)

    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.02
    )

    if verbose:
        n_tr = train_data['action'].shape[0]
        n_va = val_data['action'].shape[0]
        print(
            f'[Route 3] SuitIsolatedTileNet ({n_params:,} params) | '
            f'train={n_tr:,} val={n_va:,} | aux={use_aux} suit_aug={suit_aug} | '
            f'epochs={epochs} bs={batch_size} lr={lr} device={device} threads={threads}',
            flush=True,
        )

    best_val_top1 = -1.0
    best_epoch = -1
    best_val_metrics: Dict[str, float] = {}
    history: List[Dict[str, Any]] = []
    t_start = time.time()

    for ep in range(1, epochs + 1):
        t0 = time.time()
        cur_lr = float(optimizer.param_groups[0]['lr'])

        tr_m = _run_epoch(
            model,
            train_data,
            batch_size=batch_size,
            device=device,
            optimizer=optimizer,
            suit_aug=suit_aug,
            use_aux=use_aux,
            ron_locked_weight=ron_locked_weight,
            waits_pos_weight=waits_pos_weight,
            dmk_pos_weight=dmk_pos_weight,
            w_ron=w_ron,
            w_waits=w_waits,
            w_dmk=w_dmk,
            w_val=w_val,
            rng=rng,
        )
        va_m = _run_epoch(
            model,
            val_data,
            batch_size=batch_size,
            device=device,
            optimizer=None,
            suit_aug=False,
            use_aux=use_aux,
            ron_locked_weight=ron_locked_weight,
            waits_pos_weight=waits_pos_weight,
            dmk_pos_weight=dmk_pos_weight,
            w_ron=w_ron,
            w_waits=w_waits,
            w_dmk=w_dmk,
            w_val=w_val,
        )
        scheduler.step()
        dt = time.time() - t0

        rec = {'epoch': ep, 'lr': cur_lr, 'dt': dt, 'train': tr_m, 'val': va_m}
        history.append(rec)

        is_best = va_m['policy_top1_acc'] > best_val_top1
        if is_best:
            best_val_top1 = va_m['policy_top1_acc']
            best_epoch = ep
            best_val_metrics = dict(va_m)
            save_e2e_checkpoint(
                out_path,
                model,
                epoch=ep,
                metrics={'train': tr_m, 'val': va_m},
                extra={
                    'use_aux': bool(use_aux),
                    'suit_aug': bool(suit_aug),
                    'seed': int(seed),
                    'init_ckpt': init_ckpt,
                },
            )

        if verbose:
            star = ' *BEST*' if is_best else ''
            print(
                f'Ep {ep:02d}/{epochs:02d} ({dt:4.1f}s lr={cur_lr:.1e}) | '
                f'TR top1={_fmt(tr_m["policy_top1_acc"])} top3={_fmt(tr_m["policy_top3_acc"])} '
                f'ronAUC={_fmt(tr_m["ron_auc"])} waitAUC={_fmt(tr_m["waits_auc"])} vCorr={_fmt(tr_m["val_corr"])} | '
                f'VA top1={_fmt(va_m["policy_top1_acc"])} top3={_fmt(va_m["policy_top3_acc"])} '
                f'ronAUC={_fmt(va_m["ron_auc"])} waitAUC={_fmt(va_m["waits_auc"])} vCorr={_fmt(va_m["val_corr"])}{star}',
                flush=True,
            )

    total_time = time.time() - t_start
    summary = {
        'out_path': out_path,
        'n_params': n_params,
        'use_aux': bool(use_aux),
        'suit_aug': bool(suit_aug),
        'best_epoch': best_epoch,
        'best_val': best_val_metrics,
        'total_time_s': total_time,
        'history': history,
    }

    metrics_path = os.path.splitext(out_path)[0] + '_metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, default=lambda x: None if isinstance(x, float) and not math.isfinite(x) else x)

    if verbose:
        print(
            f'[Route 3 Done] Best epoch {best_epoch}: val top1={_fmt(best_val_top1)} '
            f'top3={_fmt(best_val_metrics.get("policy_top3_acc", float("nan")))} '
            f'ronAUC={_fmt(best_val_metrics.get("ron_auc", float("nan")))} '
            f'waitAUC={_fmt(best_val_metrics.get("waits_auc", float("nan")))} '
            f'vCorr={_fmt(best_val_metrics.get("val_corr", float("nan")))} '
            f'| total={total_time:.1f}s -> {out_path}',
            flush=True,
        )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Train Route 3 SuitIsolatedTileNet on e2e_dataset.npz.')
    parser.add_argument('--train-dir', type=str, required=True, help='Training directory (containing e2e_dataset.npz) or direct .npz path.')
    parser.add_argument('--val-dir', type=str, required=True, help='Validation directory (containing e2e_dataset.npz) or direct .npz path.')
    parser.add_argument('--out', type=str, default='output/ml_v2/route3_best.pt', help='Output best checkpoint path.')
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--threads', type=int, default=6, help='PyTorch intra-op CPU threads during training.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--no-aux', action='store_true', help='Disable God-view auxiliary losses (ablation).')
    parser.add_argument('--no-suit-aug', action='store_true', help='Disable 6x suit-permutation augmentation.')
    parser.add_argument('--init-ckpt', type=str, default=None, help='Optional checkpoint to initialize weights (e.g. AWBC fine-tuning).')
    parser.add_argument('--sample-weights', type=str, default=None, help='Optional .npy/.npz per-sample weights for Advantage-Weighted fine-tuning.')
    parser.add_argument('--channels', type=int, default=64)
    parser.add_argument('--n-suit-blocks', type=int, default=3)
    parser.add_argument('--n-honor-blocks', type=int, default=2)
    parser.add_argument('--n-tf-layers', type=int, default=2)
    parser.add_argument('--tf-heads', type=int, default=4)
    parser.add_argument('--tf-ff', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--ron-locked-weight', type=float, default=4.0)
    parser.add_argument('--waits-pos-weight', type=float, default=10.0)
    parser.add_argument('--dmk-pos-weight', type=float, default=15.0)
    parser.add_argument('--w-ron', type=float, default=1.0)
    parser.add_argument('--w-waits', type=float, default=0.5)
    parser.add_argument('--w-dmk', type=float, default=0.25)
    parser.add_argument('--w-val', type=float, default=0.15)
    args = parser.parse_args(argv)

    train_route3(
        train_path=args.train_dir,
        val_path=args.val_dir,
        out_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        threads=args.threads,
        seed=args.seed,
        device=args.device,
        use_aux=(not args.no_aux),
        suit_aug=(not args.no_suit_aug),
        init_ckpt=args.init_ckpt,
        sample_weights_path=args.sample_weights,
        channels=args.channels,
        n_suit_blocks=args.n_suit_blocks,
        n_honor_blocks=args.n_honor_blocks,
        n_tf_layers=args.n_tf_layers,
        tf_heads=args.tf_heads,
        tf_ff=args.tf_ff,
        dropout=args.dropout,
        ron_locked_weight=args.ron_locked_weight,
        waits_pos_weight=args.waits_pos_weight,
        dmk_pos_weight=args.dmk_pos_weight,
        w_ron=args.w_ron,
        w_waits=args.w_waits,
        w_dmk=args.w_dmk,
        w_val=args.w_val,
    )


if __name__ == '__main__':
    main()
