# -*- coding: utf-8 -*-
"""Apple M3 MPS GPU-Accelerated Full-Action Pretrainer for `SuitIsolatedFullActionNet`.

Jointly trains ALL 8 heads of `SuitIsolatedFullActionNet` (750,528 params) on:
  - `self_turn.npz`:
      * 102-way masked `self_action_logits` CE (`0..33` discard, `34..67` ankan, `68..101` buhang),
        weighted `5.0x` on `has_self_gang == 1` rows so rare self-gang decisions reach high accuracy.
      * 4 God-View Auxiliary heads:
          `0.50 * L_ron` (masked to legal discards `0..33`, `4x` on `has_locked == 1`)
        + `0.25 * L_waits` (`pos_weight=10.0`)
        + `0.20 * L_dmk` (`pos_weight=15.0`)
        + `0.30 * L_val` (SmoothL1Loss on `future_score`)
  - `responses.npz` (paired minibatch every step):
      * `peng_logits` CE (`resp_kind == 0`, weight `1.0`)
      * `dmk_logits` CE (`resp_kind == 1`, weight `3.0` since rarer)
      * `tenpai_logits` CE (`resp_kind == 2`, weight `1.0`)
      * `0.20 * L_val` (SmoothL1Loss on response `future_score`)
  - Exact 6x suit-permutation augmentation (`permute_full_action_batch`) on BOTH streams.

Defaults `--device auto` -> selects `'mps'` on Apple Silicon M3, else `'cuda'`, else `'cpu'`.
Safe lazy PyTorch import: never crashes on runtimes without `torch`.

CLI example:
    PYTHONPATH=. /opt/homebrew/bin/python3.13 algo/ml/train_full_action_pretrain.py \
        --train-dir output/ml_v2/full_action/train \
        --val-dir output/ml_v2/full_action/val \
        --out output/ml_v2/models/full_action/fa_pretrain.pt \
        --epochs 20 --batch-size 384 --resp-batch-size 128 --time-budget-min 5.5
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

# Ensure repo root is importable when invoked directly as a script
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from algo.ml.full_action_models import (
    FA_GLOB_DIM,
    FA_SELF_ACTION_DIM,
    FA_TILE_CHANNELS,
    RESP_KIND_DAIMINKAN,
    RESP_KIND_PENG,
    RESP_KIND_TENPAI,
    SuitIsolatedFullActionNet,
    count_parameters,
    load_full_action_checkpoint,
    permute_full_action_batch,
    save_full_action_checkpoint,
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


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            'PyTorch is required for algo.ml.train_full_action_pretrain. '
            'Run with `/opt/homebrew/bin/python3.13` or install torch.'
        )


def resolve_device(device_spec: str = 'auto') -> str:
    """Resolve `'auto'` -> `'mps'` (Apple Silicon) -> `'cuda'` -> `'cpu'`."""
    spec = str(device_spec).strip().lower()
    if spec != 'auto':
        return spec
    if _HAS_TORCH:
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        if torch.cuda.is_available():
            return 'cuda'
    return 'cpu'


def _sync_device(device: str) -> None:
    if not _HAS_TORCH:
        return
    if device == 'mps' and hasattr(torch, 'mps'):
        torch.mps.synchronize()
    elif device.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Dataset Loading & Metric Utilities
# ---------------------------------------------------------------------------


def load_full_action_dir(data_dir: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Load `self_turn.npz` and `responses.npz` from `data_dir`."""
    st_path = os.path.join(data_dir, 'self_turn.npz')
    r_path = os.path.join(data_dir, 'responses.npz')
    if not os.path.isfile(st_path):
        raise FileNotFoundError(f'Missing self_turn.npz in {data_dir}')
    if not os.path.isfile(r_path):
        raise FileNotFoundError(f'Missing responses.npz in {data_dir}')

    with np.load(st_path, allow_pickle=False) as d:
        st: Dict[str, np.ndarray] = {
            'tile_planes': np.asarray(d['tile_planes'], dtype=np.float16),
            'glob_vec': np.asarray(d['glob_vec'], dtype=np.float32),
            'legal_mask_102': np.asarray(d['legal_mask_102'], dtype=np.uint8),
            'action_102': np.asarray(d['action_102'], dtype=np.int64),
            'aux_ron': np.asarray(d['aux_ron'], dtype=np.uint8),
            'aux_opp_waits': np.asarray(d['aux_opp_waits'], dtype=np.uint8),
            'aux_dmk': np.asarray(d['aux_dmk'], dtype=np.uint8),
            'future_score': np.asarray(d['future_score'], dtype=np.float32),
            'has_locked': np.asarray(d['has_locked'], dtype=np.uint8),
            'has_self_gang': np.asarray(d['has_self_gang'], dtype=np.uint8),
        }

    with np.load(r_path, allow_pickle=False) as d:
        resp: Dict[str, np.ndarray] = {
            'tile_planes': np.asarray(d['tile_planes'], dtype=np.float16),
            'glob_vec': np.asarray(d['glob_vec'], dtype=np.float32),
            'resp_kind': np.asarray(d['resp_kind'], dtype=np.uint8),
            'resp_label': np.asarray(d['resp_label'], dtype=np.uint8),
            'future_score': np.asarray(d['future_score'], dtype=np.float32),
            'aux_ron': np.asarray(d['aux_ron'], dtype=np.uint8),
            'aux_opp_waits': np.asarray(d['aux_opp_waits'], dtype=np.uint8),
            'aux_dmk': np.asarray(d['aux_dmk'], dtype=np.uint8),
            'has_locked': np.asarray(d['has_locked'], dtype=np.uint8),
        }

    return st, resp


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC with pure-numpy tie-aware Mann-Whitney fallback (zero external deps)."""
    if y_true.size < 2:
        return float('nan')
    y_bin = (y_true > 0)
    pos = int(np.sum(y_bin))
    if pos == 0 or pos == y_bin.size:
        return float('nan')
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_bin.astype(np.int8), y_score))
    except Exception:
        order = np.argsort(y_score, kind='mergesort')
        scores_s = y_score[order]
        y_s = y_bin[order]
        # Average ranks for ties
        n = scores_s.size
        ranks = np.arange(1, n + 1, dtype=np.float64)
        # Fast vectorized tie averaging only if ties exist
        if n > 1 and np.any(scores_s[1:] == scores_s[:-1]):
            idx = 0
            while idx < n:
                j = idx + 1
                while j < n and scores_s[j] == scores_s[idx]:
                    j += 1
                if j - idx > 1:
                    ranks[idx:j] = 0.5 * (idx + 1 + j)
                idx = j
        n_pos = float(pos)
        n_neg = float(n - pos)
        sum_pos_ranks = float(ranks[y_s].sum())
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


def _nan_to_zero(val: float) -> float:
    return val if math.isfinite(val) else 0.0


def _fmt_metric(val: float, fmt: str = '.4f') -> str:
    return format(val, fmt) if math.isfinite(val) else '  nan '


class _CyclicIndexSampler:
    """Cleanly cycles through shuffled indices `[0..n-1]`, reshuffling on each wrap."""

    def __init__(self, n: int, rng: np.random.Generator) -> None:
        self.n = int(n)
        self.rng = rng
        self._order = rng.permutation(self.n) if self.n > 0 else np.empty((0,), dtype=np.int64)
        self._pos = 0

    def next_batch(self, batch_size: int) -> np.ndarray:
        if self.n == 0:
            return np.empty((0,), dtype=np.int64)
        bs = min(int(batch_size), self.n)
        if self._pos + bs <= self.n:
            out = self._order[self._pos:self._pos + bs]
            self._pos += bs
            if self._pos >= self.n:
                self._order = self.rng.permutation(self.n)
                self._pos = 0
            return out
        first = self._order[self._pos:]
        rem = bs - first.shape[0]
        self._order = self.rng.permutation(self.n)
        second = self._order[:rem]
        self._pos = rem
        return np.concatenate([first, second], axis=0)


# ---------------------------------------------------------------------------
# Joint Multi-Head Losses
# ---------------------------------------------------------------------------


def compute_self_turn_losses(
    out: Dict[str, Any],
    legal_mask_102: Any,
    action_102: Any,
    aux_ron: Any,
    aux_opp_waits: Any,
    aux_dmk: Any,
    future_score: Any,
    has_locked: Any,
    has_self_gang: Any,
    *,
    self_gang_weight: float = 5.0,
    ron_locked_weight: float = 4.0,
    waits_pos_weight: float = 10.0,
    dmk_pos_weight: float = 15.0,
    w_ron: float = 0.50,
    w_waits: float = 0.25,
    w_dmk: float = 0.20,
    w_val: float = 0.30,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Compute masked 102-way self_turn CE + 4 God-view auxiliary losses."""
    legal_bool = legal_mask_102 > 0
    masked_logits = out['self_action_logits'].masked_fill(~legal_bool, -1e9)
    ce_per = F.cross_entropy(masked_logits, action_102, reduction='none')
    sw = torch.where(has_self_gang > 0, float(self_gang_weight), 1.0)
    l_self_ce = (ce_per * sw).sum() / sw.sum().clamp_min(1.0)

    # God-view Aux 1: Ron danger BCE masked to legal discards 0..33, 4x on locked rows
    ron_bce = F.binary_cross_entropy_with_logits(
        out['aux_ron_logits'], aux_ron.float(), reduction='none'
    )
    row_w = torch.where(has_locked > 0, float(ron_locked_weight), 1.0)
    ron_w = legal_bool[:, :34].float() * row_w.unsqueeze(1)
    l_ron = (ron_bce * ron_w).sum() / ron_w.sum().clamp_min(1.0)

    # God-view Aux 2: Opponent waits BCE (pos_weight=10.0)
    pw_waits = out['aux_opp_waits_logits'].new_tensor(float(waits_pos_weight))
    l_waits = F.binary_cross_entropy_with_logits(
        out['aux_opp_waits_logits'], aux_opp_waits.float(), pos_weight=pw_waits
    )

    # God-view Aux 3: Daiminkan risk BCE (pos_weight=15.0)
    pw_dmk = out['aux_dmk_logits'].new_tensor(float(dmk_pos_weight))
    l_dmk = F.binary_cross_entropy_with_logits(
        out['aux_dmk_logits'], aux_dmk.float(), pos_weight=pw_dmk
    )

    # God-view Aux 4: Future score SmoothL1Loss
    l_val = F.smooth_l1_loss(out['aux_value'], future_score.float(), beta=2.0)

    l_aux = w_ron * l_ron + w_waits * l_waits + w_dmk * l_dmk + w_val * l_val
    parts = {
        'l_self_ce': l_self_ce.detach(),
        'l_ron': l_ron.detach(),
        'l_waits': l_waits.detach(),
        'l_dmk': l_dmk.detach(),
        'l_val': l_val.detach(),
        'l_aux': l_aux.detach(),
    }
    return l_self_ce, l_aux, parts


def compute_response_losses(
    out: Dict[str, Any],
    resp_kind: Any,
    resp_label: Any,
    future_score: Any,
    *,
    dmk_resp_weight: float = 3.0,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Compute joint response CE (`peng`, `daiminkan` 3x weighted, `tenpai`) + value loss."""
    y = resp_label.long()
    peng_ce = F.cross_entropy(out['peng_logits'], y, reduction='none')
    dmk_ce = F.cross_entropy(out['dmk_logits'], y, reduction='none')
    tp_ce = F.cross_entropy(out['tenpai_logits'], y, reduction='none')

    is_peng = (resp_kind == RESP_KIND_PENG)
    is_dmk = (resp_kind == RESP_KIND_DAIMINKAN)
    is_tp = (resp_kind == RESP_KIND_TENPAI)

    ce_per = torch.where(is_peng, peng_ce, torch.where(is_dmk, dmk_ce, tp_ce))
    rw = torch.where(is_dmk, float(dmk_resp_weight), 1.0)
    l_resp_ce = (ce_per * rw).sum() / rw.sum().clamp_min(1.0)

    l_resp_val = F.smooth_l1_loss(out['aux_value'], future_score.float(), beta=2.0)

    peng_n = is_peng.float().sum()
    dmk_n = is_dmk.float().sum()
    tp_n = is_tp.float().sum()
    parts = {
        'l_resp_ce': l_resp_ce.detach(),
        'l_resp_val': l_resp_val.detach(),
        'peng_ce_sum': (peng_ce * is_peng.float()).sum().detach(),
        'peng_n': peng_n.detach(),
        'dmk_ce_sum': (dmk_ce * is_dmk.float()).sum().detach(),
        'dmk_n': dmk_n.detach(),
        'tp_ce_sum': (tp_ce * is_tp.float()).sum().detach(),
        'tp_n': tp_n.detach(),
    }
    return l_resp_ce, l_resp_val, parts


# ---------------------------------------------------------------------------
# Train Epoch & Validation Evaluation
# ---------------------------------------------------------------------------


def train_one_epoch(
    model: SuitIsolatedFullActionNet,
    optimizer: Any,
    st_data: Dict[str, np.ndarray],
    r_data: Dict[str, np.ndarray],
    *,
    batch_size: int,
    resp_batch_size: int,
    device: str,
    rng: np.random.Generator,
    suit_aug: bool = True,
    self_gang_weight: float = 5.0,
    dmk_resp_weight: float = 3.0,
    w_resp: float = 1.0,
    w_resp_val: float = 0.20,
    w_ron: float = 0.50,
    w_waits: float = 0.25,
    w_dmk: float = 0.20,
    w_val: float = 0.30,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """Run one joint multi-head epoch on `device` (`mps` on Apple Silicon)."""
    model.train()
    n_st = int(st_data['action_102'].shape[0])
    n_r = int(r_data['resp_kind'].shape[0])
    if n_st == 0:
        raise ValueError('Training self_turn dataset is empty.')

    order = rng.permutation(n_st)
    resp_sampler = _CyclicIndexSampler(n_r, rng)

    zero_t = torch.zeros((), dtype=torch.float32, device=device)
    acc = {
        'loss': zero_t.clone(),
        'l_self_ce': zero_t.clone(),
        'l_resp_ce': zero_t.clone(),
        'l_aux': zero_t.clone(),
        'l_ron': zero_t.clone(),
        'l_waits': zero_t.clone(),
        'l_dmk': zero_t.clone(),
        'l_val': zero_t.clone(),
        'l_resp_val': zero_t.clone(),
        'peng_ce_sum': zero_t.clone(),
        'peng_n': zero_t.clone(),
        'dmk_ce_sum': zero_t.clone(),
        'dmk_n': zero_t.clone(),
        'tp_ce_sum': zero_t.clone(),
        'tp_n': zero_t.clone(),
    }
    n_seen = 0
    n_steps = 0

    for start in range(0, n_st, batch_size):
        b_idx = order[start:start + batch_size]
        bsz = int(b_idx.shape[0])

        st_planes = torch.as_tensor(st_data['tile_planes'][b_idx], dtype=torch.float32, device=device)
        st_glob = torch.as_tensor(st_data['glob_vec'][b_idx], dtype=torch.float32, device=device)
        st_legal = torch.as_tensor(st_data['legal_mask_102'][b_idx], dtype=torch.uint8, device=device)
        st_act = torch.as_tensor(st_data['action_102'][b_idx], dtype=torch.long, device=device)
        st_ron = torch.as_tensor(st_data['aux_ron'][b_idx], dtype=torch.uint8, device=device)
        st_waits = torch.as_tensor(st_data['aux_opp_waits'][b_idx], dtype=torch.uint8, device=device)
        st_dmk = torch.as_tensor(st_data['aux_dmk'][b_idx], dtype=torch.uint8, device=device)
        st_fut = torch.as_tensor(st_data['future_score'][b_idx], dtype=torch.float32, device=device)
        st_hl = torch.as_tensor(st_data['has_locked'][b_idx], dtype=torch.uint8, device=device)
        st_hsg = torch.as_tensor(st_data['has_self_gang'][b_idx], dtype=torch.uint8, device=device)

        if suit_aug:
            st_planes, st_legal, st_act, st_ron, st_waits, st_dmk = permute_full_action_batch(
                st_planes,
                legal_mask_102=st_legal,
                action_102=st_act,
                aux_ron=st_ron,
                aux_opp_waits=st_waits,
                aux_dmk=st_dmk,
            )

        out_st = model(st_planes, st_glob)
        l_self_ce, l_aux, st_parts = compute_self_turn_losses(
            out_st,
            st_legal,
            st_act,
            st_ron,
            st_waits,
            st_dmk,
            st_fut,
            st_hl,
            st_hsg,
            self_gang_weight=self_gang_weight,
            w_ron=w_ron,
            w_waits=w_waits,
            w_dmk=w_dmk,
            w_val=w_val,
        )

        total_loss = l_self_ce + l_aux

        if n_r > 0 and resp_batch_size > 0:
            r_idx = resp_sampler.next_batch(resp_batch_size)
            r_planes = torch.as_tensor(r_data['tile_planes'][r_idx], dtype=torch.float32, device=device)
            r_glob = torch.as_tensor(r_data['glob_vec'][r_idx], dtype=torch.float32, device=device)
            r_kind = torch.as_tensor(r_data['resp_kind'][r_idx], dtype=torch.uint8, device=device)
            r_label = torch.as_tensor(r_data['resp_label'][r_idx], dtype=torch.uint8, device=device)
            r_fut = torch.as_tensor(r_data['future_score'][r_idx], dtype=torch.float32, device=device)

            if suit_aug:
                r_planes, _, _, _, _, _ = permute_full_action_batch(
                    r_planes,
                    legal_mask_102=None,
                    action_102=None,
                )

            out_r = model(r_planes, r_glob)
            l_resp_ce, l_resp_val, r_parts = compute_response_losses(
                out_r,
                r_kind,
                r_label,
                r_fut,
                dmk_resp_weight=dmk_resp_weight,
            )
            total_loss = total_loss + w_resp * l_resp_ce + w_resp_val * l_resp_val

            acc['l_resp_ce'] += r_parts['l_resp_ce'] * bsz
            acc['l_resp_val'] += r_parts['l_resp_val'] * bsz
            acc['peng_ce_sum'] += r_parts['peng_ce_sum']
            acc['peng_n'] += r_parts['peng_n']
            acc['dmk_ce_sum'] += r_parts['dmk_ce_sum']
            acc['dmk_n'] += r_parts['dmk_n']
            acc['tp_ce_sum'] += r_parts['tp_ce_sum']
            acc['tp_n'] += r_parts['tp_n']

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        if grad_clip > 0.0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        acc['loss'] += total_loss.detach() * bsz
        acc['l_self_ce'] += st_parts['l_self_ce'] * bsz
        acc['l_aux'] += st_parts['l_aux'] * bsz
        acc['l_ron'] += st_parts['l_ron'] * bsz
        acc['l_waits'] += st_parts['l_waits'] * bsz
        acc['l_dmk'] += st_parts['l_dmk'] * bsz
        acc['l_val'] += st_parts['l_val'] * bsz
        n_seen += bsz
        n_steps += 1

    inv_n = 1.0 / max(1, n_seen)
    peng_n = float(acc['peng_n'].item())
    dmk_n = float(acc['dmk_n'].item())
    tp_n = float(acc['tp_n'].item())

    return {
        'n_steps': n_steps,
        'n_samples': n_seen,
        'loss': float(acc['loss'].item()) * inv_n,
        'l_self_ce': float(acc['l_self_ce'].item()) * inv_n,
        'l_resp_ce': float(acc['l_resp_ce'].item()) * inv_n,
        'l_aux': float(acc['l_aux'].item()) * inv_n,
        'l_ron': float(acc['l_ron'].item()) * inv_n,
        'l_waits': float(acc['l_waits'].item()) * inv_n,
        'l_dmk': float(acc['l_dmk'].item()) * inv_n,
        'l_val': float(acc['l_val'].item()) * inv_n,
        'l_resp_val': float(acc['l_resp_val'].item()) * inv_n,
        'l_peng_ce': float(acc['peng_ce_sum'].item()) / peng_n if peng_n > 0 else float('nan'),
        'l_dmk_ce': float(acc['dmk_ce_sum'].item()) / dmk_n if dmk_n > 0 else float('nan'),
        'l_tenpai_ce': float(acc['tp_ce_sum'].item()) / tp_n if tp_n > 0 else float('nan'),
    }


@torch.inference_mode()
def evaluate_full_action(
    model: SuitIsolatedFullActionNet,
    st_data: Dict[str, np.ndarray],
    r_data: Dict[str, np.ndarray],
    *,
    batch_size: int,
    device: str,
    self_gang_weight: float = 5.0,
    dmk_resp_weight: float = 3.0,
    w_ron: float = 0.50,
    w_waits: float = 0.25,
    w_dmk: float = 0.20,
    w_val: float = 0.30,
) -> Dict[str, float]:
    """Compute comprehensive per-epoch validation metrics across ALL heads."""
    model.eval()
    n_st = int(st_data['action_102'].shape[0])
    n_r = int(r_data['resp_kind'].shape[0])

    # ---- Self-turn validation ----
    st_loss_sum = 0.0
    st_ce_sum = 0.0
    disc_top1_hits = 0
    disc_top3_hits = 0
    disc_total = 0
    self_top1_hits = 0
    gang_opp_hits = 0
    gang_opp_total = 0
    gang_pos_hits = 0
    gang_pos_total = 0

    ron_y_chunks: List[np.ndarray] = []
    ron_p_chunks: List[np.ndarray] = []
    wait_y_chunks: List[np.ndarray] = []
    wait_p_chunks: List[np.ndarray] = []
    val_pred_chunks: List[np.ndarray] = []
    val_true_chunks: List[np.ndarray] = []

    for start in range(0, n_st, batch_size):
        end = min(start + batch_size, n_st)
        bsz = end - start

        st_planes = torch.as_tensor(st_data['tile_planes'][start:end], dtype=torch.float32, device=device)
        st_glob = torch.as_tensor(st_data['glob_vec'][start:end], dtype=torch.float32, device=device)
        st_legal = torch.as_tensor(st_data['legal_mask_102'][start:end], dtype=torch.uint8, device=device)
        st_act = torch.as_tensor(st_data['action_102'][start:end], dtype=torch.long, device=device)
        st_ron = torch.as_tensor(st_data['aux_ron'][start:end], dtype=torch.uint8, device=device)
        st_waits = torch.as_tensor(st_data['aux_opp_waits'][start:end], dtype=torch.uint8, device=device)
        st_dmk = torch.as_tensor(st_data['aux_dmk'][start:end], dtype=torch.uint8, device=device)
        st_fut = torch.as_tensor(st_data['future_score'][start:end], dtype=torch.float32, device=device)
        st_hl = torch.as_tensor(st_data['has_locked'][start:end], dtype=torch.uint8, device=device)
        st_hsg = torch.as_tensor(st_data['has_self_gang'][start:end], dtype=torch.uint8, device=device)

        out = model(st_planes, st_glob)
        l_self_ce, l_aux, _ = compute_self_turn_losses(
            out,
            st_legal,
            st_act,
            st_ron,
            st_waits,
            st_dmk,
            st_fut,
            st_hl,
            st_hsg,
            self_gang_weight=self_gang_weight,
            w_ron=w_ron,
            w_waits=w_waits,
            w_dmk=w_dmk,
            w_val=w_val,
        )
        st_ce_sum += float(l_self_ce.item()) * bsz
        st_loss_sum += float((l_self_ce + l_aux).item()) * bsz

        legal_bool = st_legal > 0
        masked_logits = out['self_action_logits'].masked_fill(~legal_bool, -1e9)
        top3 = torch.topk(masked_logits, k=3, dim=-1).indices  # [B, 3]
        pred1 = top3[:, 0]
        hit1 = (pred1 == st_act)
        hit3 = (top3 == st_act.unsqueeze(1)).any(dim=1)

        self_top1_hits += int(hit1.sum().item())

        is_disc = st_act < 34
        disc_total += int(is_disc.sum().item())
        disc_top1_hits += int((hit1 & is_disc).sum().item())
        disc_top3_hits += int((hit3 & is_disc).sum().item())

        is_hsg = st_hsg > 0
        gang_opp_total += int(is_hsg.sum().item())
        gang_opp_hits += int((hit1 & is_hsg).sum().item())

        is_gang_act = st_act >= 34
        gang_pos_total += int(is_gang_act.sum().item())
        gang_pos_hits += int((hit1 & is_gang_act).sum().item())

        # Ron AUC on locked rows & legal discard tiles
        hl_np = st_data['has_locked'][start:end] > 0
        if np.any(hl_np):
            ron_probs = torch.sigmoid(out['aux_ron_logits']).cpu().numpy()
            disc_leg = st_data['legal_mask_102'][start:end, :34] > 0
            sel = disc_leg[hl_np]
            ron_p_chunks.append(ron_probs[hl_np][sel])
            ron_y_chunks.append(st_data['aux_ron'][start:end][hl_np][sel])

        # Wait AUC (subsample up to 2048 rows total if very large to keep validation snappy)
        if sum(c.size for c in wait_y_chunks) < 250000:
            wait_probs = torch.sigmoid(out['aux_opp_waits_logits']).cpu().numpy()
            wait_p_chunks.append(wait_probs.reshape(-1))
            wait_y_chunks.append(st_data['aux_opp_waits'][start:end].reshape(-1))

        val_pred_chunks.append(out['aux_value'].cpu().numpy())
        val_true_chunks.append(st_data['future_score'][start:end])

    disc_top1 = disc_top1_hits / disc_total if disc_total > 0 else float('nan')
    disc_top3 = disc_top3_hits / disc_total if disc_total > 0 else float('nan')
    self_top1 = self_top1_hits / n_st if n_st > 0 else float('nan')
    gang_acc = gang_opp_hits / gang_opp_total if gang_opp_total > 0 else float('nan')
    gang_pos_acc = gang_pos_hits / gang_pos_total if gang_pos_total > 0 else float('nan')

    ron_auc = (
        _safe_roc_auc(np.concatenate(ron_y_chunks), np.concatenate(ron_p_chunks))
        if ron_y_chunks
        else float('nan')
    )
    wait_auc = (
        _safe_roc_auc(np.concatenate(wait_y_chunks), np.concatenate(wait_p_chunks))
        if wait_y_chunks
        else float('nan')
    )
    v_corr = (
        _safe_pearson_corr(np.concatenate(val_pred_chunks), np.concatenate(val_true_chunks))
        if val_pred_chunks
        else float('nan')
    )

    # ---- Responses validation ----
    r_ce_sum = 0.0
    peng_hits = peng_tot = 0
    dmk_hits = dmk_tot = 0
    tp_hits = tp_tot = 0

    for start in range(0, n_r, batch_size):
        end = min(start + batch_size, n_r)
        bsz = end - start

        r_planes = torch.as_tensor(r_data['tile_planes'][start:end], dtype=torch.float32, device=device)
        r_glob = torch.as_tensor(r_data['glob_vec'][start:end], dtype=torch.float32, device=device)
        r_kind = torch.as_tensor(r_data['resp_kind'][start:end], dtype=torch.uint8, device=device)
        r_label = torch.as_tensor(r_data['resp_label'][start:end], dtype=torch.uint8, device=device)
        r_fut = torch.as_tensor(r_data['future_score'][start:end], dtype=torch.float32, device=device)

        out_r = model(r_planes, r_glob)
        l_resp_ce, _l_resp_val, _ = compute_response_losses(
            out_r, r_kind, r_label, r_fut, dmk_resp_weight=dmk_resp_weight
        )
        r_ce_sum += float(l_resp_ce.item()) * bsz

        y = r_label.long()
        pred_peng = out_r['peng_logits'].argmax(dim=-1)
        pred_dmk = out_r['dmk_logits'].argmax(dim=-1)
        pred_tp = out_r['tenpai_logits'].argmax(dim=-1)

        m_peng = (r_kind == RESP_KIND_PENG)
        m_dmk = (r_kind == RESP_KIND_DAIMINKAN)
        m_tp = (r_kind == RESP_KIND_TENPAI)

        peng_tot += int(m_peng.sum().item())
        peng_hits += int(((pred_peng == y) & m_peng).sum().item())

        dmk_tot += int(m_dmk.sum().item())
        dmk_hits += int(((pred_dmk == y) & m_dmk).sum().item())

        tp_tot += int(m_tp.sum().item())
        tp_hits += int(((pred_tp == y) & m_tp).sum().item())

    peng_acc = peng_hits / peng_tot if peng_tot > 0 else float('nan')
    dmk_acc = dmk_hits / dmk_tot if dmk_tot > 0 else float('nan')
    tenpai_acc = tp_hits / tp_tot if tp_tot > 0 else float('nan')

    composite = (
        _nan_to_zero(disc_top1)
        + 0.15 * _nan_to_zero(peng_acc)
        + 0.10 * _nan_to_zero(gang_acc)
        + 0.10 * _nan_to_zero(tenpai_acc)
    )

    return {
        'val_loss': st_loss_sum / max(1, n_st),
        'val_self_ce': st_ce_sum / max(1, n_st),
        'val_resp_ce': r_ce_sum / max(1, n_r) if n_r > 0 else float('nan'),
        'self_top1': self_top1,
        'disc_top1': disc_top1,
        'disc_top3': disc_top3,
        'gang_acc': gang_acc,
        'gang_pos_acc': gang_pos_acc,
        'peng_acc': peng_acc,
        'dmk_acc': dmk_acc,
        'tenpai_acc': tenpai_acc,
        'ron_auc': ron_auc,
        'wait_auc': wait_auc,
        'v_corr': v_corr,
        'composite': composite,
        'counts': {
            'self_turn': n_st,
            'disc': disc_total,
            'gang_opp': gang_opp_total,
            'gang_pos': gang_pos_total,
            'peng': peng_tot,
            'dmk': dmk_tot,
            'tenpai': tp_tot,
        },
    }


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------


def run_pretrain(args: argparse.Namespace) -> Dict[str, Any]:
    _require_torch()

    device = resolve_device(args.device)
    if device == 'cpu' and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    t_global = time.time()
    time_budget_s = float(args.time_budget_min) * 60.0 if args.time_budget_min > 0.0 else 0.0

    train_st, train_r = load_full_action_dir(args.train_dir)
    val_st, val_r = load_full_action_dir(args.val_dir)

    if args.init_ckpt:
        model, _ = load_full_action_checkpoint(args.init_ckpt, device=device)
    else:
        model = SuitIsolatedFullActionNet(
            c_tile=FA_TILE_CHANNELS,
            f_glob=FA_GLOB_DIM,
            channels=args.channels,
            n_suit_blocks=args.n_suit_blocks,
            n_honor_blocks=args.n_honor_blocks,
            n_tf_layers=args.n_tf_layers,
            tf_heads=args.tf_heads,
            tf_ff=args.tf_ff,
            dropout=args.dropout,
        ).to(device)

    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(args.epochs)),
        eta_min=args.lr * float(args.min_lr_ratio),
    )

    out_path = os.path.abspath(args.out)
    metrics_path = os.path.splitext(out_path)[0] + '_metrics.json'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print(
        f'[FullAction-Pretrain] device={device} | params={n_params:,} | '
        f'train=(st:{train_st["action_102"].shape[0]:,}, r:{train_r["resp_kind"].shape[0]:,}) | '
        f'val=(st:{val_st["action_102"].shape[0]:,}, r:{val_r["resp_kind"].shape[0]:,})\n'
        f'                      epochs={args.epochs} bs={args.batch_size} resp_bs={args.resp_batch_size} '
        f'lr={args.lr} wd={args.weight_decay} sg_w={args.self_gang_weight} dmk_w={args.dmk_resp_weight} '
        f'suit_aug={not args.no_suit_aug} budget={args.time_budget_min:.1f}m -> {out_path}',
        flush=True,
    )

    best_composite = -float('inf')
    best_epoch = -1
    best_val: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        lr_now = float(optimizer.param_groups[0]['lr'])

        tr = train_one_epoch(
            model,
            optimizer,
            train_st,
            train_r,
            batch_size=args.batch_size,
            resp_batch_size=args.resp_batch_size,
            device=device,
            rng=rng,
            suit_aug=(not args.no_suit_aug),
            self_gang_weight=args.self_gang_weight,
            dmk_resp_weight=args.dmk_resp_weight,
            w_resp=args.w_resp,
            w_resp_val=args.w_resp_val,
            w_ron=args.w_ron,
            w_waits=args.w_waits,
            w_dmk=args.w_dmk,
            w_val=args.w_val,
            grad_clip=args.grad_clip,
        )
        _sync_device(device)
        dt_tr = time.time() - t_ep

        t_ev = time.time()
        va = evaluate_full_action(
            model,
            val_st,
            val_r,
            batch_size=max(args.batch_size, 512),
            device=device,
            self_gang_weight=args.self_gang_weight,
            dmk_resp_weight=args.dmk_resp_weight,
            w_ron=args.w_ron,
            w_waits=args.w_waits,
            w_dmk=args.w_dmk,
            w_val=args.w_val,
        )
        _sync_device(device)
        dt_ev = time.time() - t_ev
        dt_ep = time.time() - t_ep

        scheduler.step()

        is_best = va['composite'] > best_composite
        if is_best:
            best_composite = float(va['composite'])
            best_epoch = epoch
            best_val = dict(va)
            save_full_action_checkpoint(
                out_path,
                model,
                meta={
                    'stage': 'pretrain',
                    'epoch': epoch,
                    'device': device,
                    'train_dir': os.path.abspath(args.train_dir),
                    'val_dir': os.path.abspath(args.val_dir),
                    'best_composite': best_composite,
                    'val_metrics': va,
                    'train_metrics': tr,
                },
            )

        rec = {
            'epoch': epoch,
            'lr': lr_now,
            'train': tr,
            'val': va,
            'is_best': is_best,
            'dt_train_s': dt_tr,
            'dt_val_s': dt_ev,
            'dt_epoch_s': dt_ep,
            'elapsed_s': time.time() - t_global,
        }
        history.append(rec)

        star = ' *BEST*' if is_best else ''
        print(
            f'Ep {epoch:02d}/{args.epochs:02d} ({dt_ep:5.1f}s: tr={dt_tr:.1f}s val={dt_ev:.1f}s) '
            f'lr={lr_now:.2e} | '
            f'loss={tr["loss"]:.4f} (st={tr["l_self_ce"]:.4f} resp={tr["l_resp_ce"]:.4f} aux={tr["l_aux"]:.4f}) | '
            f'disc1={_fmt_metric(va["disc_top1"])} disc3={_fmt_metric(va["disc_top3"])} '
            f'gang={_fmt_metric(va["gang_acc"])} | '
            f'peng={_fmt_metric(va["peng_acc"])} dmk={_fmt_metric(va["dmk_acc"])} tp={_fmt_metric(va["tenpai_acc"])} | '
            f'ronAUC={_fmt_metric(va["ron_auc"])} wAUC={_fmt_metric(va["wait_auc"])} vR={_fmt_metric(va["v_corr"])} '
            f'comp={va["composite"]:.4f}{star}',
            flush=True,
        )

        # Graceful time-budget stop after completing the current epoch
        if time_budget_s > 0.0 and epoch < args.epochs:
            elapsed_now = time.time() - t_global
            if elapsed_now >= time_budget_s:
                print(
                    f'[FullAction-Pretrain] Time budget reached ({elapsed_now:.1f}s >= {time_budget_s:.1f}s); '
                    f'stopping cleanly after epoch {epoch}.',
                    flush=True,
                )
                break

    total_time = time.time() - t_global
    print(
        f'\n[FullAction-Pretrain Done] device={device} | best_ep={best_epoch} | '
        f'comp={best_composite:.4f} | disc1={_fmt_metric(best_val.get("disc_top1", float("nan")))} '
        f'gang={_fmt_metric(best_val.get("gang_acc", float("nan")))} '
        f'peng={_fmt_metric(best_val.get("peng_acc", float("nan")))} '
        f'dmk={_fmt_metric(best_val.get("dmk_acc", float("nan")))} '
        f'tp={_fmt_metric(best_val.get("tenpai_acc", float("nan")))} | '
        f'total={total_time:.1f}s -> {out_path}',
        flush=True,
    )

    summary = {
        'device': device,
        'n_params': n_params,
        'out': out_path,
        'best_epoch': best_epoch,
        'best_composite': best_composite,
        'best_val': best_val,
        'total_time_s': total_time,
        'args': vars(args),
        'history': history,
    }
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(
            summary,
            f,
            indent=2,
            default=lambda x: None if isinstance(x, float) and not math.isfinite(x) else x,
        )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='MPS GPU-accelerated joint multi-head pretrainer for SuitIsolatedFullActionNet.'
    )
    p.add_argument('--train-dir', type=str, default='output/ml_v2/full_action/train')
    p.add_argument('--val-dir', type=str, default='output/ml_v2/full_action/val')
    p.add_argument('--out', type=str, default='output/ml_v2/models/full_action/fa_pretrain.pt')
    p.add_argument('--init-ckpt', type=str, default='', help='Optional checkpoint to warm-start from.')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=384)
    p.add_argument('--resp-batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--min-lr-ratio', type=float, default=0.02)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--self-gang-weight', type=float, default=5.0)
    p.add_argument('--dmk-resp-weight', type=float, default=3.0)
    p.add_argument('--w-resp', type=float, default=1.0)
    p.add_argument('--w-resp-val', type=float, default=0.20)
    p.add_argument('--w-ron', type=float, default=0.50)
    p.add_argument('--w-waits', type=float, default=0.25)
    p.add_argument('--w-dmk', type=float, default=0.20)
    p.add_argument('--w-val', type=float, default=0.30)
    p.add_argument('--no-suit-aug', action='store_true', help='Disable 6x exact suit permutation.')
    p.add_argument('--time-budget-min', type=float, default=0.0,
                   help='Graceful wall-clock stop budget in minutes (0 = unlimited).')
    p.add_argument('--device', type=str, default='auto',
                   help="Training device: 'auto' (mps -> cuda -> cpu), 'mps', 'cuda', or 'cpu'.")
    p.add_argument('--threads', type=int, default=6, help='CPU thread count when device=cpu.')
    p.add_argument('--seed', type=int, default=42)

    # Model architecture overrides (defaults match 750,528-param SuitIsolatedFullActionNet)
    p.add_argument('--channels', type=int, default=96)
    p.add_argument('--n-suit-blocks', type=int, default=4)
    p.add_argument('--n-honor-blocks', type=int, default=3)
    p.add_argument('--n-tf-layers', type=int, default=4)
    p.add_argument('--tf-heads', type=int, default=4)
    p.add_argument('--tf-ff', type=int, default=192)
    p.add_argument('--dropout', type=float, default=0.05)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_pretrain(args)


if __name__ == '__main__':
    main()
