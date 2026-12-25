# -*- coding: utf-8 -*-
"""Route 2 Counterfactual Residual Action Reranker models (XGBoost & PyTorch).

Models trained on CRN paired rollout datasets produced by `algo/ml/cf_data_gen.py`:
  - PyTorch:
      * `DiscardRerankNet(in_dim=45, hidden=96)`: lightweight residual MLP
        `(45 -> 96 -> 64 -> 1)` with LayerNorm + SiLU + Dropout(0.15), trained with
        hybrid MSE + group-wise weighted pairwise logistic ranking loss on `disc_q_rel`.
      * `BinaryActionDeltaNet(in_dim, hidden=64)`: lightweight residual MLP
        predicting expected score delta for `peng` (`in_dim=22`) and `tenpai`
        (`in_dim=18`), trained with Huber / SmoothL1 loss.
  - XGBoost:
      * `xgb_disc_reg`: `reg:squarederror` predicting `disc_q_rel`
      * `xgb_disc_rank`: `rank:pairwise` grouped by `disc_group_id`
      * `xgb_peng`: `reg:squarederror` predicting `peng_delta`
      * `xgb_tenpai`: `reg:squarederror` predicting `tenpai_delta`

Imports of `numpy`, `torch`, and `xgboost` are kept lazy/optional so importing
this module under stock Python (without ML packages) never crashes.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None
    _HAS_NUMPY = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    F = None
    _HAS_TORCH = False

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:  # pragma: no cover
    xgb = None
    _HAS_XGB = False


MODEL_FILES: Dict[str, str] = {
    'xgb_disc_reg': 'xgb_disc_reg.json',
    'xgb_disc_rank': 'xgb_disc_rank.json',
    'xgb_peng': 'xgb_peng.json',
    'xgb_tenpai': 'xgb_tenpai.json',
    'nn_disc': 'nn_disc.pt',
    'nn_peng': 'nn_peng.pt',
    'nn_tenpai': 'nn_tenpai.pt',
}

_TORCH_THREADS_CONFIGURED = False


def _require_numpy() -> None:
    if not _HAS_NUMPY:
        raise ImportError(
            'numpy is required for Route 2 models. Use an environment with numpy installed '
            '(e.g. /opt/homebrew/bin/python3.13).'
        )


def _require_torch() -> None:
    _require_numpy()
    if not _HAS_TORCH:
        raise ImportError(
            'PyTorch (torch) is required for Route 2 NN models. Use an environment with '
            'torch installed (e.g. /opt/homebrew/bin/python3.13).'
        )


def _require_xgb() -> None:
    _require_numpy()
    if not _HAS_XGB:
        raise ImportError(
            'xgboost is required for Route 2 XGBoost models. Use an environment with '
            'xgboost installed (e.g. /opt/homebrew/bin/python3.13).'
        )


def configure_inference_threads() -> None:
    """Enforce single-threaded CPU execution for PyTorch inference."""
    global _TORCH_THREADS_CONFIGURED
    if _HAS_TORCH and not _TORCH_THREADS_CONFIGURED:
        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        _TORCH_THREADS_CONFIGURED = True


# ---------------------------------------------------------------------------
# Feature standardization helper (pure numpy)
# ---------------------------------------------------------------------------

class StandardScalerNP:
    """Simple z-score feature scaler with safe std floor & value clipping."""

    def __init__(
        self,
        mean: Optional['np.ndarray'] = None,
        std: Optional['np.ndarray'] = None,
        clip_val: float = 10.0,
    ):
        _require_numpy()
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = None if std is None else np.asarray(std, dtype=np.float32)
        self.clip_val = float(clip_val)

    def fit(self, X: 'np.ndarray') -> 'StandardScalerNP':
        Xf = np.asarray(X, dtype=np.float32)
        if len(Xf) == 0:
            dim = Xf.shape[1]
            self.mean = np.zeros(dim, dtype=np.float32)
            self.std = np.ones(dim, dtype=np.float32)
            return self
        mean = np.mean(Xf, axis=0, dtype=np.float64).astype(np.float32)
        std = np.std(Xf, axis=0, dtype=np.float64).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        self.mean = mean
        self.std = std
        return self

    def transform(self, X: 'np.ndarray') -> 'np.ndarray':
        Xf = np.asarray(X, dtype=np.float32)
        z = (Xf - self.mean) / self.std
        if self.clip_val > 0.0:
            z = np.clip(z, -self.clip_val, self.clip_val)
        return np.ascontiguousarray(z, dtype=np.float32)

    def fit_transform(self, X: 'np.ndarray') -> 'np.ndarray':
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# PyTorch Models
# ---------------------------------------------------------------------------

if _HAS_TORCH:
    class DiscardRerankNet(nn.Module):
        """Lightweight residual MLP `(in_dim -> hidden -> mid_dim -> 1)` for discard reranking."""

        def __init__(
            self,
            in_dim: int = 45,
            hidden: int = 96,
            mid_dim: int = 64,
            dropout: float = 0.15,
        ):
            super().__init__()
            self.in_dim = int(in_dim)
            self.hidden = int(hidden)
            self.mid_dim = int(mid_dim)
            self.dropout = float(dropout)

            self.in_layer = nn.Sequential(
                nn.Linear(self.in_dim, self.hidden),
                nn.LayerNorm(self.hidden),
                nn.SiLU(),
                nn.Dropout(self.dropout),
            )
            self.res_block = nn.Sequential(
                nn.Linear(self.hidden, self.hidden),
                nn.LayerNorm(self.hidden),
                nn.SiLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden, self.hidden),
                nn.LayerNorm(self.hidden),
            )
            self.mid_layer = nn.Sequential(
                nn.Linear(self.hidden, self.mid_dim),
                nn.LayerNorm(self.mid_dim),
                nn.SiLU(),
                nn.Dropout(self.dropout),
            )
            self.mid_skip = nn.Linear(self.hidden, self.mid_dim)
            self.head = nn.Linear(self.mid_dim, 1)

        def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
            h = self.in_layer(x)
            h = F.silu(h + self.res_block(h))
            m = self.mid_layer(h) + self.mid_skip(h)
            return self.head(m).squeeze(-1)

    class BinaryActionDeltaNet(nn.Module):
        """Lightweight residual MLP `(in_dim -> hidden -> 1)` for binary action delta Q."""

        def __init__(
            self,
            in_dim: int,
            hidden: int = 64,
            dropout: float = 0.15,
        ):
            super().__init__()
            self.in_dim = int(in_dim)
            self.hidden = int(hidden)
            self.dropout = float(dropout)

            self.in_layer = nn.Sequential(
                nn.Linear(self.in_dim, self.hidden),
                nn.LayerNorm(self.hidden),
                nn.SiLU(),
                nn.Dropout(self.dropout),
            )
            self.res_block = nn.Sequential(
                nn.Linear(self.hidden, self.hidden),
                nn.LayerNorm(self.hidden),
                nn.SiLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden, self.hidden),
                nn.LayerNorm(self.hidden),
            )
            self.head = nn.Linear(self.hidden, 1)

        def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
            h = self.in_layer(x)
            h = F.silu(h + self.res_block(h))
            return self.head(h).squeeze(-1)
else:  # pragma: no cover
    class DiscardRerankNet:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class BinaryActionDeltaNet:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()


# ---------------------------------------------------------------------------
# Grouping utilities (shared by PyTorch and XGBoost)
# ---------------------------------------------------------------------------

def sort_by_group(
    X: 'np.ndarray',
    y: 'np.ndarray',
    group_id: 'np.ndarray',
) -> Tuple['np.ndarray', 'np.ndarray', 'np.ndarray', 'np.ndarray', 'np.ndarray']:
    """Stable-sort rows by `group_id`.

    Returns `(X_s, y_s, gid_s, group_starts, group_ends)`.
    """
    _require_numpy()
    gid = np.asarray(group_id, dtype=np.int64)
    if len(gid) == 0:
        empty_i = np.zeros((0,), dtype=np.int64)
        return (
            np.asarray(X, dtype=np.float32),
            np.asarray(y, dtype=np.float32),
            gid,
            empty_i,
            empty_i,
        )
    if np.all(gid[1:] >= gid[:-1]):
        Xs = np.ascontiguousarray(X, dtype=np.float32)
        ys = np.ascontiguousarray(y, dtype=np.float32)
        gs = gid
    else:
        order = np.argsort(gid, kind='mergesort')
        Xs = np.ascontiguousarray(X[order], dtype=np.float32)
        ys = np.ascontiguousarray(y[order], dtype=np.float32)
        gs = gid[order]
    starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]]).astype(np.int64)
    ends = np.r_[starts[1:], len(gs)].astype(np.int64)
    return Xs, ys, gs, starts, ends


def _build_group_pairs(
    y_sorted: 'np.ndarray',
    starts: 'np.ndarray',
    ends: 'np.ndarray',
    *,
    min_diff: float = 1e-4,
    max_weight: float = 4.0,
) -> List[Tuple[List[int], List[int], List[float]]]:
    """Precompute within-group ordered pairs `(local_hi, local_lo, weight)`."""
    pairs_per_group: List[Tuple[List[int], List[int], List[float]]] = []
    for s, e in zip(starts, ends):
        yg = y_sorted[s:e]
        k = int(e - s)
        hi_l: List[int] = []
        lo_l: List[int] = []
        w_l: List[float] = []
        for i in range(k):
            yi = float(yg[i])
            for j in range(k):
                diff = yi - float(yg[j])
                if diff > min_diff:
                    hi_l.append(i)
                    lo_l.append(j)
                    w_l.append(min(max_weight, diff))
        pairs_per_group.append((hi_l, lo_l, w_l))
    return pairs_per_group


def _eval_discard_nn_loss(
    model: 'DiscardRerankNet',
    X_norm: 'np.ndarray',
    y_s: 'np.ndarray',
    starts: 'np.ndarray',
    ends: 'np.ndarray',
    pairs_per_group: List[Tuple[List[int], List[int], List[float]]],
    *,
    pair_weight: float = 0.5,
    rank_temp: float = 1.0,
) -> Tuple[float, float, float]:
    """Evaluate `(total_loss, mse_loss, rank_loss)` on a sorted group dataset."""
    if len(X_norm) == 0:
        return 0.0, 0.0, 0.0
    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(X_norm)
        yt = torch.from_numpy(y_s)
        preds = model(xt)
        mse = float(F.mse_loss(preds, yt).item())

        hi_idx: List[int] = []
        lo_idx: List[int] = []
        w_all: List[float] = []
        for s, (hl, ll, wl) in zip(starts, pairs_per_group):
            si = int(s)
            for h, l, w in zip(hl, ll, wl):
                hi_idx.append(si + h)
                lo_idx.append(si + l)
                w_all.append(w)

        if hi_idx:
            hi_t = torch.tensor(hi_idx, dtype=torch.long)
            lo_t = torch.tensor(lo_idx, dtype=torch.long)
            w_t = torch.tensor(w_all, dtype=torch.float32)
            diff = (preds[hi_t] - preds[lo_t]) / float(rank_temp)
            rank_loss = float(((F.softplus(-diff) * w_t).sum() / (w_t.sum() + 1e-8)).item())
        else:
            rank_loss = 0.0

    return mse + float(pair_weight) * rank_loss, mse, rank_loss


# ---------------------------------------------------------------------------
# PyTorch Training & Serialization
# ---------------------------------------------------------------------------

def train_nn_discard_reranker(
    X_tr: 'np.ndarray',
    y_tr: 'np.ndarray',
    gid_tr: 'np.ndarray',
    X_val: 'np.ndarray',
    y_val: 'np.ndarray',
    gid_val: 'np.ndarray',
    *,
    hidden: int = 96,
    mid_dim: int = 64,
    dropout: float = 0.15,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    epochs: int = 60,
    batch_groups: int = 128,
    pair_weight: float = 0.5,
    rank_temp: float = 1.0,
    patience: int = 12,
    seed: int = 42,
) -> Tuple['DiscardRerankNet', StandardScalerNP, Dict[str, float]]:
    """Train `DiscardRerankNet` with hybrid MSE + group-wise weighted pairwise logistic loss."""
    _require_torch()
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    X_tr_s, y_tr_s, _, tr_starts, tr_ends = sort_by_group(X_tr, y_tr, gid_tr)
    X_va_s, y_va_s, _, va_starts, va_ends = sort_by_group(X_val, y_val, gid_val)

    scaler = StandardScalerNP().fit(X_tr_s)
    X_tr_n = scaler.transform(X_tr_s)
    X_va_n = scaler.transform(X_va_s) if len(X_va_s) > 0 else X_va_s

    tr_pairs = _build_group_pairs(y_tr_s, tr_starts, tr_ends)
    va_pairs = _build_group_pairs(y_va_s, va_starts, va_ends)

    in_dim = int(X_tr_n.shape[1])
    model = DiscardRerankNet(in_dim=in_dim, hidden=hidden, mid_dim=mid_dim, dropout=dropout)

    n_groups = len(tr_starts)
    if n_groups == 0:
        return model, scaler, {'best_epoch': 0, 'best_val_loss': 0.0}

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_val_loss = float('inf')
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    bg = max(1, int(batch_groups))

    for ep in range(1, int(epochs) + 1):
        model.train()
        perm = rng.permutation(n_groups)
        for b0 in range(0, n_groups, bg):
            g_batch = perm[b0:b0 + bg]
            row_idx: List[int] = []
            hi_idx: List[int] = []
            lo_idx: List[int] = []
            w_list: List[float] = []
            offset = 0
            for gi in g_batch:
                s = int(tr_starts[gi])
                e = int(tr_ends[gi])
                row_idx.extend(range(s, e))
                hl, ll, wl = tr_pairs[gi]
                for h, l, w in zip(hl, ll, wl):
                    hi_idx.append(offset + h)
                    lo_idx.append(offset + l)
                    w_list.append(w)
                offset += (e - s)

            xb = torch.from_numpy(X_tr_n[row_idx])
            yb = torch.from_numpy(y_tr_s[row_idx])
            preds = model(xb)
            mse = F.mse_loss(preds, yb)
            if hi_idx:
                hi_t = torch.tensor(hi_idx, dtype=torch.long)
                lo_t = torch.tensor(lo_idx, dtype=torch.long)
                w_t = torch.tensor(w_list, dtype=torch.float32)
                diff = (preds[hi_t] - preds[lo_t]) / float(rank_temp)
                rank_loss = (F.softplus(-diff) * w_t).sum() / (w_t.sum() + 1e-8)
            else:
                rank_loss = preds.new_tensor(0.0)
            loss = mse + float(pair_weight) * rank_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

        sched.step()

        if len(X_va_n) > 0:
            val_loss, _, _ = _eval_discard_nn_loss(
                model, X_va_n, y_va_s, va_starts, va_ends, va_pairs,
                pair_weight=pair_weight, rank_temp=rank_temp,
            )
        else:
            val_loss, _, _ = _eval_discard_nn_loss(
                model, X_tr_n, y_tr_s, tr_starts, tr_ends, tr_pairs,
                pair_weight=pair_weight, rank_temp=rank_temp,
            )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= int(patience):
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, scaler, {'best_epoch': best_epoch, 'best_val_loss': float(best_val_loss)}


def train_nn_binary_delta(
    X_tr: 'np.ndarray',
    y_tr: 'np.ndarray',
    X_val: 'np.ndarray',
    y_val: 'np.ndarray',
    *,
    hidden: int = 64,
    dropout: float = 0.15,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    epochs: int = 60,
    batch_size: int = 128,
    huber_beta: float = 1.0,
    patience: int = 12,
    seed: int = 42,
) -> Tuple['BinaryActionDeltaNet', StandardScalerNP, Dict[str, float]]:
    """Train `BinaryActionDeltaNet` with Huber / SmoothL1 loss."""
    _require_torch()
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    X_tr_f = np.ascontiguousarray(X_tr, dtype=np.float32)
    y_tr_f = np.ascontiguousarray(y_tr, dtype=np.float32)
    X_va_f = np.ascontiguousarray(X_val, dtype=np.float32)
    y_va_f = np.ascontiguousarray(y_val, dtype=np.float32)

    scaler = StandardScalerNP().fit(X_tr_f)
    X_tr_n = scaler.transform(X_tr_f)
    X_va_n = scaler.transform(X_va_f) if len(X_va_f) > 0 else X_va_f

    in_dim = int(X_tr_n.shape[1])
    model = BinaryActionDeltaNet(in_dim=in_dim, hidden=hidden, dropout=dropout)

    n_tr = len(X_tr_n)
    if n_tr == 0:
        return model, scaler, {'best_epoch': 0, 'best_val_loss': 0.0}

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_val_loss = float('inf')
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    bs = max(1, min(int(batch_size), n_tr))

    x_va_t = torch.from_numpy(X_va_n) if len(X_va_n) > 0 else None
    y_va_t = torch.from_numpy(y_va_f) if len(y_va_f) > 0 else None
    x_tr_t = torch.from_numpy(X_tr_n)
    y_tr_t = torch.from_numpy(y_tr_f)

    for ep in range(1, int(epochs) + 1):
        model.train()
        perm = rng.permutation(n_tr)
        for b0 in range(0, n_tr, bs):
            idx = perm[b0:b0 + bs]
            xb = torch.from_numpy(X_tr_n[idx])
            yb = torch.from_numpy(y_tr_f[idx])
            preds = model(xb)
            loss = F.smooth_l1_loss(preds, yb, beta=float(huber_beta))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

        sched.step()

        model.eval()
        with torch.no_grad():
            if x_va_t is not None and len(x_va_t) > 0:
                val_loss = float(F.smooth_l1_loss(model(x_va_t), y_va_t, beta=float(huber_beta)).item())
            else:
                val_loss = float(F.smooth_l1_loss(model(x_tr_t), y_tr_t, beta=float(huber_beta)).item())

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= int(patience):
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, scaler, {'best_epoch': best_epoch, 'best_val_loss': float(best_val_loss)}


def save_nn_checkpoint(
    path: str,
    model: 'nn.Module',
    scaler: StandardScalerNP,
    *,
    model_kind: str,
    feat_names: Optional[Sequence[str]] = None,
) -> None:
    """Save PyTorch Route 2 model weights + feature scaler cleanly."""
    _require_torch()
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        'model_kind': str(model_kind),
        'in_dim': int(model.in_dim),
        'hidden': int(model.hidden),
        'mid_dim': int(getattr(model, 'mid_dim', 64)),
        'dropout': float(model.dropout),
        'clip_val': float(scaler.clip_val),
        'mean': scaler.mean.tolist(),
        'std': scaler.std.tolist(),
        'feat_names': list(feat_names) if feat_names is not None else None,
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, path)


def load_nn_checkpoint(path: str) -> Tuple['nn.Module', 'np.ndarray', 'np.ndarray', dict]:
    """Load PyTorch Route 2 checkpoint for single-threaded CPU inference."""
    _require_torch()
    configure_inference_threads()
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    kind = ckpt['model_kind']
    if kind == 'discard':
        model = DiscardRerankNet(
            in_dim=ckpt['in_dim'],
            hidden=ckpt['hidden'],
            mid_dim=ckpt.get('mid_dim', 64),
            dropout=ckpt.get('dropout', 0.15),
        )
    elif kind == 'binary':
        model = BinaryActionDeltaNet(
            in_dim=ckpt['in_dim'],
            hidden=ckpt['hidden'],
            dropout=ckpt.get('dropout', 0.15),
        )
    else:
        raise ValueError(f'Unknown Route 2 NN model_kind: {kind!r}')

    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    mean = np.asarray(ckpt['mean'], dtype=np.float32)
    std = np.asarray(ckpt['std'], dtype=np.float32)
    meta = {
        'model_kind': kind,
        'in_dim': int(ckpt['in_dim']),
        'clip_val': float(ckpt.get('clip_val', 10.0)),
        'feat_names': ckpt.get('feat_names'),
    }
    return model, mean, std, meta


def predict_nn(
    model: 'nn.Module',
    mean: 'np.ndarray',
    std: 'np.ndarray',
    X: 'np.ndarray',
    *,
    clip_val: float = 10.0,
) -> 'np.ndarray':
    """Fast single-threaded CPU forward pass returning 1D `np.float32`."""
    _require_torch()
    Xf = np.asarray(X, dtype=np.float32)
    if Xf.ndim == 1:
        Xf = Xf.reshape(1, -1)
    if len(Xf) == 0:
        return np.zeros((0,), dtype=np.float32)
    z = (Xf - mean) / std
    if clip_val > 0.0:
        z = np.clip(z, -clip_val, clip_val)
    z = np.ascontiguousarray(z, dtype=np.float32)
    with torch.no_grad():
        out = model(torch.from_numpy(z)).cpu().numpy()
    return np.asarray(out, dtype=np.float32).reshape(-1)


# ---------------------------------------------------------------------------
# XGBoost Training, Serialization & Inference
# ---------------------------------------------------------------------------

def _default_xgb_reg_params(n_train: int, *, seed: int = 42, nthread: int = 4) -> dict:
    # Strong regularization (min_child_weight=30 on real datasets; safely floored on tiny smoke sets)
    mcw = 30 if n_train >= 600 else max(3, min(30, n_train // 15))
    return {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'max_depth': 4,
        'min_child_weight': mcw,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_lambda': 5.0,
        'reg_alpha': 0.5,
        'learning_rate': 0.03,
        'tree_method': 'hist',
        'seed': int(seed),
        'nthread': int(nthread),
    }


def _slice_best_booster(booster: 'xgb.Booster') -> 'xgb.Booster':
    best_it = getattr(booster, 'best_iteration', None)
    if best_it is not None and best_it >= 0:
        return booster[:int(best_it) + 1]
    return booster


def train_xgb_disc_reg(
    X_tr: 'np.ndarray',
    y_tr: 'np.ndarray',
    X_val: 'np.ndarray',
    y_val: 'np.ndarray',
    *,
    feat_names: Optional[Sequence[str]] = None,
    params: Optional[dict] = None,
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 50,
    seed: int = 42,
    nthread: int = 4,
) -> Tuple['xgb.Booster', Dict[str, float]]:
    """Train XGBoost regressor (`reg:squarederror`) on `disc_q_rel` with early stopping."""
    _require_xgb()
    X_tr_f = np.ascontiguousarray(X_tr, dtype=np.float32)
    y_tr_f = np.ascontiguousarray(y_tr, dtype=np.float32)
    X_va_f = np.ascontiguousarray(X_val, dtype=np.float32)
    y_va_f = np.ascontiguousarray(y_val, dtype=np.float32)

    fnames = list(feat_names) if feat_names is not None else None
    dtr = xgb.DMatrix(X_tr_f, label=y_tr_f, feature_names=fnames)
    dva = xgb.DMatrix(X_va_f, label=y_va_f, feature_names=fnames) if len(X_va_f) > 0 else None

    p = _default_xgb_reg_params(len(X_tr_f), seed=seed, nthread=nthread)
    if params:
        p.update(params)

    evals = [(dva, 'val')] if dva is not None else [(dtr, 'train')]
    bst = xgb.train(
        p,
        dtr,
        num_boost_round=int(num_boost_round),
        evals=evals,
        early_stopping_rounds=int(early_stopping_rounds) if dva is not None else None,
        verbose_eval=False,
    )
    best_it = int(getattr(bst, 'best_iteration', bst.num_boosted_rounds() - 1))
    best_score = float(getattr(bst, 'best_score', 0.0))
    bst = _slice_best_booster(bst)
    bst.set_param({'nthread': 1})
    return bst, {'best_iteration': best_it, 'best_val_rmse': best_score}


def _shift_nonneg_by_group(
    y_sorted: 'np.ndarray',
    starts: 'np.ndarray',
    ends: 'np.ndarray',
) -> 'np.ndarray':
    """Shift each group's target by `-min(group)` for XGBoost linear-gain NDCG/LambdaMART."""
    out = y_sorted.astype(np.float32, copy=True)
    for s, e in zip(starts, ends):
        gmin = float(out[s:e].min())
        out[s:e] -= gmin
    return out


def train_xgb_disc_rank(
    X_tr: 'np.ndarray',
    y_tr: 'np.ndarray',
    gid_tr: 'np.ndarray',
    X_val: 'np.ndarray',
    y_val: 'np.ndarray',
    gid_val: 'np.ndarray',
    *,
    feat_names: Optional[Sequence[str]] = None,
    params: Optional[dict] = None,
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 50,
    seed: int = 42,
    nthread: int = 4,
) -> Tuple['xgb.Booster', Dict[str, float]]:
    """Train XGBoost LambdaMART / Pairwise Ranker (`rank:pairwise`) grouped by `disc_group_id`."""
    _require_xgb()
    X_tr_s, y_tr_s, _, tr_starts, tr_ends = sort_by_group(X_tr, y_tr, gid_tr)
    X_va_s, y_va_s, _, va_starts, va_ends = sort_by_group(X_val, y_val, gid_val)

    y_tr_nn = _shift_nonneg_by_group(y_tr_s, tr_starts, tr_ends)
    y_va_nn = _shift_nonneg_by_group(y_va_s, va_starts, va_ends) if len(X_va_s) > 0 else y_va_s

    fnames = list(feat_names) if feat_names is not None else None
    dtr = xgb.DMatrix(X_tr_s, label=y_tr_nn, feature_names=fnames)
    dtr.set_group((tr_ends - tr_starts).astype(np.int32))

    dva = None
    if len(X_va_s) > 0:
        dva = xgb.DMatrix(X_va_s, label=y_va_nn, feature_names=fnames)
        dva.set_group((va_ends - va_starts).astype(np.int32))

    p = _default_xgb_reg_params(len(X_tr_s), seed=seed, nthread=nthread)
    p.update({
        'objective': 'rank:pairwise',
        'eval_metric': 'ndcg@1',
        'ndcg_exp_gain': False,
    })
    if params:
        p.update(params)

    evals = [(dva, 'val')] if dva is not None else [(dtr, 'train')]
    bst = xgb.train(
        p,
        dtr,
        num_boost_round=int(num_boost_round),
        evals=evals,
        early_stopping_rounds=int(early_stopping_rounds) if dva is not None else None,
        verbose_eval=False,
    )
    best_it = int(getattr(bst, 'best_iteration', bst.num_boosted_rounds() - 1))
    best_score = float(getattr(bst, 'best_score', 0.0))
    bst = _slice_best_booster(bst)
    bst.set_param({'nthread': 1})
    return bst, {'best_iteration': best_it, 'best_val_ndcg1': best_score}


def train_xgb_binary_delta(
    X_tr: 'np.ndarray',
    y_tr: 'np.ndarray',
    X_val: 'np.ndarray',
    y_val: 'np.ndarray',
    *,
    feat_names: Optional[Sequence[str]] = None,
    params: Optional[dict] = None,
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 50,
    seed: int = 42,
    nthread: int = 4,
) -> Tuple['xgb.Booster', Dict[str, float]]:
    """Train XGBoost regressor predicting expected action delta (`peng_delta` / `tenpai_delta`)."""
    return train_xgb_disc_reg(
        X_tr, y_tr, X_val, y_val,
        feat_names=feat_names,
        params=params,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
        seed=seed,
        nthread=nthread,
    )


def save_xgb_model(path: str, booster: 'xgb.Booster') -> None:
    """Save XGBoost booster to JSON format."""
    _require_xgb()
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    booster.save_model(path)


def load_xgb_model(path: str) -> 'xgb.Booster':
    """Load XGBoost booster configured strictly for single-threaded inference (`nthread=1`)."""
    _require_xgb()
    bst = xgb.Booster()
    bst.load_model(path)
    bst.set_param({'nthread': 1})
    return bst


def predict_xgb(booster: 'xgb.Booster', X: 'np.ndarray') -> 'np.ndarray':
    """Fast single-threaded `inplace_predict` returning 1D `np.float32`."""
    _require_xgb()
    Xf = np.asarray(X, dtype=np.float32)
    if Xf.ndim == 1:
        Xf = Xf.reshape(1, -1)
    if len(Xf) == 0:
        return np.zeros((0,), dtype=np.float32)
    Xf = np.ascontiguousarray(Xf, dtype=np.float32)
    out = booster.inplace_predict(Xf)
    return np.asarray(out, dtype=np.float32).reshape(-1)


def xgb_top_importances(
    booster: 'xgb.Booster',
    feat_names: Optional[Sequence[str]] = None,
    top_k: int = 10,
) -> List[Tuple[str, float]]:
    """Return top-K `(feature_name, gain)` pairs sorted descending."""
    _require_xgb()
    scores = booster.get_score(importance_type='gain')
    if not scores:
        return []
    items: List[Tuple[str, float]] = []
    for k, v in scores.items():
        name = k
        if feat_names is not None and k.startswith('f') and k[1:].isdigit():
            idx = int(k[1:])
            if 0 <= idx < len(feat_names):
                name = str(feat_names[idx])
        items.append((name, float(v)))
    items.sort(key=lambda kv: -kv[1])
    return items[:int(top_k)]
