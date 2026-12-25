# -*- coding: utf-8 -*-
"""Route 1 (Neuro-Symbolic Hybrid) models for `jinbei_v2`.

Provides:
  - 1A-NN: `OppSeqReaderNet` (PyTorch GRU + per-tile MLP) + `OppSeqReaderNumpy`
    (zero-overhead pure-NumPy forward pass, <0.15 ms for B=3 on CPU).
  - 1B-NN: `StateValueResidualNet` (PyTorch MLP with stored z-score stats) +
    `StateValueResidualNumpy`.
  - 1A/1B-XGB: `train_xgb_risk_models` & `XGBRoute1Bundle` using native `.json`
    Boosters with `nthread=1` and `inplace_predict` for fast multiprocess inference.

All third-party ML libraries (`numpy`, `torch`, `xgboost`) are imported safely so
default Python environments without ML dependencies never crash at import time.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    xgb = None  # type: ignore[assignment]
    HAS_XGBOOST = False


_ModuleBase = nn.Module if HAS_TORCH else object


def _require_numpy() -> None:
    if not HAS_NUMPY:
        raise ImportError(
            'numpy is required for Route 1 ML models (use /opt/homebrew/bin/python3.13).'
        )


def _require_torch() -> None:
    if not HAS_TORCH:
        raise ImportError(
            'torch is required for Route 1 neural models (use /opt/homebrew/bin/python3.13).'
        )


def _require_xgb() -> None:
    if not HAS_XGBOOST:
        raise ImportError(
            'xgboost is required for Route 1 XGBoost models (use /opt/homebrew/bin/python3.13).'
        )


def configure_single_thread_torch() -> None:
    """Force single-threaded PyTorch CPU execution (critical for multiprocess benchmarks)."""
    if HAS_TORCH:
        torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Pure-NumPy math helpers (shared by fast CPU inference runners)
# ---------------------------------------------------------------------------


def _np_sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _np_silu(x):
    return x * (0.5 * (1.0 + np.tanh(0.5 * x)))


def _np_layernorm(x, weight, bias, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    xc = x - mean
    inv_std = 1.0 / np.sqrt((xc * xc).mean(axis=-1, keepdims=True) + eps)
    return xc * (inv_std * weight) + bias


# ---------------------------------------------------------------------------
# Model 1A-NN: Opponent Sequence + Per-Tile Reader (`OppSeqReaderNet`)
# ---------------------------------------------------------------------------


class OppSeqReaderNet(_ModuleBase):
    """Compact GRU + per-tile MLP opponent reader (~36k params).

    Inputs:
      - `seq_tiles`:  LongTensor `[B, L]` (0..33 tile idx, 34 = PAD)
      - `seq_meta`:   FloatTensor `[B, L, 5]`
      - `tile_feats`: FloatTensor `[B, 34, 32]`
      - `glob_feats`: FloatTensor `[B, 16]`

    Output:
      - `logits`: FloatTensor `[B, 34, 3]` -> `[logit_ron, logit_dmk, logit_peng]`
    """

    def __init__(
        self,
        tile_feat_dim: int = 32,
        glob_feat_dim: int = 16,
        seq_meta_dim: int = 5,
        tile_emb_dim: int = 16,
        seq_proj_dim: int = 32,
        gru_hidden: int = 48,
        ctx_dim: int = 64,
        per_tile_emb_dim: int = 8,
        mlp_hidden: int = 64,
        pad_idx: int = 34,
    ) -> None:
        _require_torch()
        super().__init__()
        self.config: Dict[str, Any] = {
            'tile_feat_dim': int(tile_feat_dim),
            'glob_feat_dim': int(glob_feat_dim),
            'seq_meta_dim': int(seq_meta_dim),
            'tile_emb_dim': int(tile_emb_dim),
            'seq_proj_dim': int(seq_proj_dim),
            'gru_hidden': int(gru_hidden),
            'ctx_dim': int(ctx_dim),
            'per_tile_emb_dim': int(per_tile_emb_dim),
            'mlp_hidden': int(mlp_hidden),
            'pad_idx': int(pad_idx),
        }
        self.pad_idx = int(pad_idx)
        self.gru_hidden = int(gru_hidden)

        self.seq_tile_emb = nn.Embedding(35, tile_emb_dim, padding_idx=pad_idx)
        self.seq_in_proj = nn.Linear(tile_emb_dim + seq_meta_dim, seq_proj_dim)
        self.gru = nn.GRU(seq_proj_dim, gru_hidden, num_layers=1, batch_first=True)

        # Last non-pad hidden + mean-pooled sequence state -> z_opp (64)
        self.opp_fc = nn.Linear(2 * gru_hidden, ctx_dim)
        self.opp_ln = nn.LayerNorm(ctx_dim)

        # Fuse z_opp (64) with glob_feats (16) -> g (64)
        self.glob_fc = nn.Linear(ctx_dim + glob_feat_dim, ctx_dim)
        self.glob_ln = nn.LayerNorm(ctx_dim)

        # Learned per-tile identity embedding (34, 8)
        self.per_tile_emb = nn.Parameter(torch.empty(34, per_tile_emb_dim))
        nn.init.normal_(self.per_tile_emb, mean=0.0, std=0.05)

        # 2-layer per-tile MLP: (64 + 32 + 8) -> 64 -> 64 -> 3
        in_tile_mlp = ctx_dim + tile_feat_dim + per_tile_emb_dim
        self.tile_fc1 = nn.Linear(in_tile_mlp, mlp_hidden)
        self.tile_ln1 = nn.LayerNorm(mlp_hidden)
        self.tile_fc2 = nn.Linear(mlp_hidden, mlp_hidden)
        self.tile_ln2 = nn.LayerNorm(mlp_hidden)
        self.tile_out = nn.Linear(mlp_hidden, 3)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, seq_tiles, seq_meta, tile_feats, glob_feats):
        B = seq_tiles.shape[0]
        valid = seq_tiles != self.pad_idx                          # [B, L] bool
        valid_f = valid.to(seq_meta.dtype).unsqueeze(-1)           # [B, L, 1]
        lengths = valid.sum(dim=1)                                 # [B] long

        emb = self.seq_tile_emb(seq_tiles)                         # [B, L, 16]
        seq_in = torch.cat([emb, seq_meta], dim=-1)                # [B, L, 21]
        seq_x = F.silu(self.seq_in_proj(seq_in)) * valid_f         # [B, L, 32]

        gru_out, _ = self.gru(seq_x)                               # [B, L, 48]

        last_idx = (lengths - 1).clamp(min=0)
        has_seq = (lengths > 0).to(gru_out.dtype).unsqueeze(-1)    # [B, 1]
        batch_idx = torch.arange(B, device=gru_out.device)
        h_last = gru_out[batch_idx, last_idx] * has_seq            # [B, 48]
        h_mean = (gru_out * valid_f).sum(dim=1) / lengths.clamp(min=1).to(gru_out.dtype).unsqueeze(-1)

        z_opp = F.silu(self.opp_ln(self.opp_fc(torch.cat([h_last, h_mean], dim=-1))))  # [B, 64]
        g = F.silu(self.glob_ln(self.glob_fc(torch.cat([z_opp, glob_feats], dim=-1)))) # [B, 64]

        g_exp = g.unsqueeze(1).expand(B, 34, g.shape[-1])
        pt_exp = self.per_tile_emb.unsqueeze(0).expand(B, 34, -1)
        x_tile = torch.cat([g_exp, tile_feats, pt_exp], dim=-1)    # [B, 34, 104]

        h1 = F.silu(self.tile_ln1(self.tile_fc1(x_tile)))
        h2 = F.silu(self.tile_ln2(self.tile_fc2(h1)))
        return self.tile_out(h2)                                   # [B, 34, 3]

    def to_numpy_runner(self) -> 'OppSeqReaderNumpy':
        """Export weights to a blazing-fast pure-NumPy inference runner."""
        _require_numpy()
        sd = {k: v.detach().cpu().numpy().astype(np.float32, copy=True) for k, v in self.state_dict().items()}
        return OppSeqReaderNumpy(sd, self.config)


class OppSeqReaderNumpy:
    """Zero-overhead pure-NumPy forward runner for `OppSeqReaderNet` (<0.15 ms for B=3)."""

    def __init__(self, weights: Dict[str, Any], config: Dict[str, Any]) -> None:
        _require_numpy()
        self.config = dict(config)
        self.pad_idx = int(config['pad_idx'])
        self.gru_hidden = int(config['gru_hidden'])

        self.seq_tile_emb = np.ascontiguousarray(weights['seq_tile_emb.weight'], dtype=np.float32)
        seq_in_wT = np.ascontiguousarray(weights['seq_in_proj.weight'].T, dtype=np.float32)
        seq_in_b = np.ascontiguousarray(weights['seq_in_proj.bias'], dtype=np.float32)
        emb_dim = int(config['tile_emb_dim'])
        # Precompute `seq_tile_emb @ W_emb.T + b` so step input skips embedding concat!
        self.seq_emb_proj = np.ascontiguousarray(
            self.seq_tile_emb @ seq_in_wT[:emb_dim] + seq_in_b, dtype=np.float32
        )
        self.seq_meta_wT = np.ascontiguousarray(seq_in_wT[emb_dim:], dtype=np.float32)

        self.gru_w_ihT = np.ascontiguousarray(weights['gru.weight_ih_l0'].T, dtype=np.float32)
        self.gru_b_ih = np.ascontiguousarray(weights['gru.bias_ih_l0'], dtype=np.float32)
        self.gru_w_hhT = np.ascontiguousarray(weights['gru.weight_hh_l0'].T, dtype=np.float32)
        self.gru_b_hh = np.ascontiguousarray(weights['gru.bias_hh_l0'], dtype=np.float32)

        self.opp_wT = np.ascontiguousarray(weights['opp_fc.weight'].T, dtype=np.float32)
        self.opp_b = np.ascontiguousarray(weights['opp_fc.bias'], dtype=np.float32)
        self.opp_ln_w = np.ascontiguousarray(weights['opp_ln.weight'], dtype=np.float32)
        self.opp_ln_b = np.ascontiguousarray(weights['opp_ln.bias'], dtype=np.float32)

        self.glob_wT = np.ascontiguousarray(weights['glob_fc.weight'].T, dtype=np.float32)
        self.glob_b = np.ascontiguousarray(weights['glob_fc.bias'], dtype=np.float32)
        self.glob_ln_w = np.ascontiguousarray(weights['glob_ln.weight'], dtype=np.float32)
        self.glob_ln_b = np.ascontiguousarray(weights['glob_ln.bias'], dtype=np.float32)

        per_tile_emb = np.ascontiguousarray(weights['per_tile_emb'], dtype=np.float32)
        t1_wT = np.ascontiguousarray(weights['tile_fc1.weight'].T, dtype=np.float32)
        t1_b = np.ascontiguousarray(weights['tile_fc1.bias'], dtype=np.float32)
        ctx_dim = int(config['ctx_dim'])
        tf_dim = int(config['tile_feat_dim'])
        # Split tile_fc1 into (g @ W_g) + (tile_feats @ W_tf) + precomputed (per_tile_emb @ W_pt + b)
        self.t1_wgT = np.ascontiguousarray(t1_wT[:ctx_dim], dtype=np.float32)
        self.t1_wtfT = np.ascontiguousarray(t1_wT[ctx_dim: ctx_dim + tf_dim], dtype=np.float32)
        self.t1_pt_bias = np.ascontiguousarray(
            per_tile_emb @ t1_wT[ctx_dim + tf_dim:] + t1_b, dtype=np.float32
        )  # [34, mlp_hidden]
        self.t1_ln_w = np.ascontiguousarray(weights['tile_ln1.weight'], dtype=np.float32)
        self.t1_ln_b = np.ascontiguousarray(weights['tile_ln1.bias'], dtype=np.float32)

        self.t2_wT = np.ascontiguousarray(weights['tile_fc2.weight'].T, dtype=np.float32)
        self.t2_b = np.ascontiguousarray(weights['tile_fc2.bias'], dtype=np.float32)
        self.t2_ln_w = np.ascontiguousarray(weights['tile_ln2.weight'], dtype=np.float32)
        self.t2_ln_b = np.ascontiguousarray(weights['tile_ln2.bias'], dtype=np.float32)

        self.tout_wT = np.ascontiguousarray(weights['tile_out.weight'].T, dtype=np.float32)
        self.tout_b = np.ascontiguousarray(weights['tile_out.bias'], dtype=np.float32)

    def predict_logits(self, seq_tiles, seq_meta, tile_feats, glob_feats):
        """Run batched forward pass; returns float32 `[B, 34, 3]` logits."""
        B = seq_tiles.shape[0]
        H = self.gru_hidden
        valid = seq_tiles != self.pad_idx                    # [B, L]
        lengths = valid.sum(axis=1)                          # [B]
        len_list = lengths.tolist()
        max_len = max(len_list) if B > 0 else 0
        min_len = min(len_list) if B > 0 else 0

        h_last = np.zeros((B, H), dtype=np.float32)
        h_mean = np.zeros((B, H), dtype=np.float32)

        if max_len > 0:
            st = seq_tiles[:, :max_len]
            sm = seq_meta[:, :max_len, :]
            seq_x = _np_silu(self.seq_emb_proj[st] + sm @ self.seq_meta_wT)
            if min_len < max_len:
                seq_x *= valid[:, :max_len, None]

            gi_all = seq_x @ self.gru_w_ihT + self.gru_b_ih  # [B, T, 3H]

            h = np.zeros((B, H), dtype=np.float32)
            h_sum = np.zeros((B, H), dtype=np.float32)
            H2 = 2 * H
            w_hhT = self.gru_w_hhT
            b_hh = self.gru_b_hh

            # Map step -> list of batch indices ending at that step
            end_map: Dict[int, List[int]] = {}
            for bi, ln in enumerate(len_list):
                if ln > 0:
                    end_map.setdefault(ln - 1, []).append(bi)

            for t in range(max_len):
                gi = gi_all[:, t, :]
                gh = h @ w_hhT + b_hh
                rz = 0.5 * (1.0 + np.tanh(0.5 * (gi[:, :H2] + gh[:, :H2])))
                r = rz[:, :H]
                z = rz[:, H:]
                n = np.tanh(gi[:, H2:] + r * gh[:, H2:])
                h_new = n + z * (h - n)

                if t < min_len:
                    h = h_new
                    h_sum += h_new
                else:
                    vm = valid[:, t:t + 1]
                    h = np.where(vm, h_new, h)
                    h_sum += h_new * vm

                ends = end_map.get(t)
                if ends is not None:
                    for bi in ends:
                        h_last[bi] = h_new[bi]

            h_mean = h_sum / np.maximum(lengths, 1).astype(np.float32)[:, None]

        z_in = np.concatenate([h_last, h_mean], axis=-1)
        z_opp = _np_silu(_np_layernorm(z_in @ self.opp_wT + self.opp_b, self.opp_ln_w, self.opp_ln_b))
        g_in = np.concatenate([z_opp, glob_feats], axis=-1)
        g = _np_silu(_np_layernorm(g_in @ self.glob_wT + self.glob_b, self.glob_ln_w, self.glob_ln_b))

        t1_pre = (g @ self.t1_wgT)[:, None, :] + (tile_feats @ self.t1_wtfT) + self.t1_pt_bias[None, :, :]
        h1 = _np_silu(_np_layernorm(t1_pre, self.t1_ln_w, self.t1_ln_b))
        h2 = _np_silu(_np_layernorm(h1 @ self.t2_wT + self.t2_b, self.t2_ln_w, self.t2_ln_b))
        return h2 @ self.tout_wT + self.tout_b

    def predict_probs(self, seq_tiles, seq_meta, tile_feats, glob_feats):
        return _np_sigmoid(self.predict_logits(seq_tiles, seq_meta, tile_feats, glob_feats))


# ---------------------------------------------------------------------------
# Model 1B-NN: Post-Discard State Value Residual Net (`StateValueResidualNet`)
# ---------------------------------------------------------------------------


class StateValueResidualNet(_ModuleBase):
    """2-layer MLP `34 -> 96 -> 64 -> 2` predicting `[pred_delta_win_score, pred_total_score]`.

    Stores feature normalization `(x_mean, x_std)` as model buffers inside the checkpoint.
    """

    def __init__(
        self,
        in_dim: int = 34,
        hidden1: int = 96,
        hidden2: int = 64,
        dropout: float = 0.1,
    ) -> None:
        _require_torch()
        super().__init__()
        self.config: Dict[str, Any] = {
            'in_dim': int(in_dim),
            'hidden1': int(hidden1),
            'hidden2': int(hidden2),
            'dropout': float(dropout),
        }
        self.register_buffer('x_mean', torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer('x_std', torch.ones(in_dim, dtype=torch.float32))

        self.fc1 = nn.Linear(in_dim, hidden1)
        self.ln1 = nn.LayerNorm(hidden1)
        self.drop1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(hidden1, hidden2)
        self.ln2 = nn.LayerNorm(hidden2)
        self.drop2 = nn.Dropout(dropout)

        self.out = nn.Linear(hidden2, 2)

    def set_norm_stats(self, mean, std) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32)
        std_t = torch.as_tensor(std, dtype=torch.float32).clamp(min=1e-6)
        self.x_mean.copy_(mean_t)
        self.x_std.copy_(std_t)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x):
        xn = (x - self.x_mean) / self.x_std
        h1 = self.drop1(F.silu(self.ln1(self.fc1(xn))))
        h2 = self.drop2(F.silu(self.ln2(self.fc2(h1))))
        return self.out(h2)  # [B, 2] -> [pred_delta_win_score, pred_total_score]

    def to_numpy_runner(self) -> 'StateValueResidualNumpy':
        _require_numpy()
        sd = {k: v.detach().cpu().numpy().astype(np.float32, copy=True) for k, v in self.state_dict().items()}
        return StateValueResidualNumpy(sd, self.config)


class StateValueResidualNumpy:
    """Zero-overhead pure-NumPy inference runner for `StateValueResidualNet`."""

    def __init__(self, weights: Dict[str, Any], config: Dict[str, Any]) -> None:
        _require_numpy()
        self.config = dict(config)
        self.x_mean = np.ascontiguousarray(weights['x_mean'], dtype=np.float32)
        self.x_inv_std = np.ascontiguousarray(1.0 / np.maximum(weights['x_std'], 1e-6), dtype=np.float32)

        self.fc1_wT = np.ascontiguousarray(weights['fc1.weight'].T, dtype=np.float32)
        self.fc1_b = np.ascontiguousarray(weights['fc1.bias'], dtype=np.float32)
        self.ln1_w = np.ascontiguousarray(weights['ln1.weight'], dtype=np.float32)
        self.ln1_b = np.ascontiguousarray(weights['ln1.bias'], dtype=np.float32)

        self.fc2_wT = np.ascontiguousarray(weights['fc2.weight'].T, dtype=np.float32)
        self.fc2_b = np.ascontiguousarray(weights['fc2.bias'], dtype=np.float32)
        self.ln2_w = np.ascontiguousarray(weights['ln2.weight'], dtype=np.float32)
        self.ln2_b = np.ascontiguousarray(weights['ln2.bias'], dtype=np.float32)

        self.out_wT = np.ascontiguousarray(weights['out.weight'].T, dtype=np.float32)
        self.out_b = np.ascontiguousarray(weights['out.bias'], dtype=np.float32)

    def predict(self, x):
        """Return float32 `[B, 2]` predictions `[pred_delta_win_score, pred_total_score]`."""
        xn = (np.asarray(x, dtype=np.float32) - self.x_mean) * self.x_inv_std
        h1 = _np_silu(_np_layernorm(xn @ self.fc1_wT + self.fc1_b, self.ln1_w, self.ln1_b))
        h2 = _np_silu(_np_layernorm(h1 @ self.fc2_wT + self.fc2_b, self.ln2_w, self.ln2_b))
        return h2 @ self.out_wT + self.out_b


# ---------------------------------------------------------------------------
# PyTorch Checkpoint Save / Load Helpers
# ---------------------------------------------------------------------------


def save_opp_seq_model(model: OppSeqReaderNet, path: str, meta: Optional[Dict[str, Any]] = None) -> None:
    _require_torch()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        'model_type': 'OppSeqReaderNet',
        'config': dict(model.config),
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'meta': dict(meta) if meta else {},
    }
    torch.save(payload, path)


def load_opp_seq_model(
    path: str,
    device: str = 'cpu',
    *,
    as_numpy: bool = False,
) -> Any:
    _require_torch()
    configure_single_thread_torch()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = OppSeqReaderNet(**ckpt['config'])
    model.load_state_dict(ckpt['state_dict'])
    model.to(device)
    model.eval()
    if as_numpy:
        return model.to_numpy_runner()
    return model


def save_value_res_model(model: StateValueResidualNet, path: str, meta: Optional[Dict[str, Any]] = None) -> None:
    _require_torch()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        'model_type': 'StateValueResidualNet',
        'config': dict(model.config),
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'mean': model.x_mean.detach().cpu().tolist(),
        'std': model.x_std.detach().cpu().tolist(),
        'meta': dict(meta) if meta else {},
    }
    torch.save(payload, path)


def load_value_res_model(
    path: str,
    device: str = 'cpu',
    *,
    as_numpy: bool = False,
) -> Any:
    _require_torch()
    configure_single_thread_torch()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = StateValueResidualNet(**ckpt['config'])
    model.load_state_dict(ckpt['state_dict'])
    model.to(device)
    model.eval()
    if as_numpy:
        return model.to_numpy_runner()
    return model


# ---------------------------------------------------------------------------
# XGBoost Wrappers (Training + Native JSON Save/Load + Fast `inplace_predict`)
# ---------------------------------------------------------------------------


DEFAULT_XGB_CLS_PARAMS: Dict[str, Any] = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 5,
    'eta': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 20,
    'reg_lambda': 2.0,
    'tree_method': 'hist',
}

DEFAULT_XGB_REG_PARAMS: Dict[str, Any] = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 5,
    'eta': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 20,
    'reg_lambda': 2.0,
    'tree_method': 'hist',
}


def _train_single_xgb(
    X_tr,
    y_tr,
    X_va,
    y_va,
    *,
    feature_names: Sequence[str],
    params: Dict[str, Any],
    num_boost_round: int = 400,
    early_stopping_rounds: int = 30,
    seed: int = 42,
    nthread: int = 0,
):
    _require_xgb()
    _require_numpy()
    p = dict(params)
    p['seed'] = int(seed)
    if nthread > 0:
        p['nthread'] = int(nthread)

    y_tr_arr = np.asarray(y_tr, dtype=np.float32)
    y_va_arr = np.asarray(y_va, dtype=np.float32)
    if p.get('objective') == 'binary:logistic' and 'base_score' not in p and y_tr_arr.size > 0:
        p['base_score'] = float(np.clip(float(y_tr_arr.mean()), 1e-4, 1.0 - 1e-4))

    fnames = [str(f) for f in feature_names]
    dtr = xgb.DMatrix(np.ascontiguousarray(X_tr, dtype=np.float32), label=y_tr_arr, feature_names=fnames)
    dva = xgb.DMatrix(np.ascontiguousarray(X_va, dtype=np.float32), label=y_va_arr, feature_names=fnames)

    evals_result: Dict[str, Dict[str, List[float]]] = {}
    bst = xgb.train(
        p,
        dtr,
        num_boost_round=int(num_boost_round),
        evals=[(dtr, 'train'), (dva, 'val')],
        early_stopping_rounds=int(early_stopping_rounds),
        evals_result=evals_result,
        verbose_eval=False,
    )
    best_iter = int(getattr(bst, 'best_iteration', num_boost_round - 1))
    bst_best = bst[: best_iter + 1]
    bst_best.set_param({'nthread': 1})

    gain_scores = bst_best.get_score(importance_type='gain')
    top_gain = sorted(gain_scores.items(), key=lambda kv: -kv[1])[:20]
    metric_name = str(p['eval_metric'])
    val_hist = evals_result.get('val', {}).get(metric_name, [])
    tr_hist = evals_result.get('train', {}).get(metric_name, [])
    info = {
        'best_iteration': best_iter,
        'train_metric': float(tr_hist[best_iter]) if best_iter < len(tr_hist) else None,
        'val_metric': float(val_hist[best_iter]) if best_iter < len(val_hist) else None,
        'metric_name': metric_name,
        'top_gain': [[k, float(v)] for k, v in top_gain],
    }
    return bst_best, info


def train_xgb_risk_models(
    train_dir: str,
    val_dir: str,
    out_dir: str,
    *,
    n_estimators: int = 400,
    early_stopping_rounds: int = 30,
    seed: int = 42,
    nthread: int = 0,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train all 5 Route 1 XGBoost models and save native `.json` boosters + `xgb_meta.json`.

    Saved files under `out_dir`:
      - `xgb_ron.json`     : P(ron | locked_opp, tile)
      - `xgb_dmk.json`     : P(daiminkan | unlocked_opp, tile)
      - `xgb_peng.json`    : P(peng | unlocked_opp, tile)
      - `xgb_val_res.json` : E[y_win_score - v_off_dp | X_val]
      - `xgb_val_tot.json` : E[y_total_score | X_val]
      - `xgb_meta.json`    : feature names, best iterations, validation scores, top gains
    """
    _require_xgb()
    _require_numpy()
    os.makedirs(out_dir, exist_ok=True)
    meta: Dict[str, Any] = {'models': {}}

    # 1. xgb_ron.json
    tr_ron = np.load(os.path.join(train_dir, 'risk_ron.npz'), allow_pickle=False)
    va_ron = np.load(os.path.join(val_dir, 'risk_ron.npz'), allow_pickle=False)
    ron_fnames = [str(x) for x in tr_ron['feat_names'].tolist()]
    if verbose:
        print(f'[XGB] Training xgb_ron (train={len(tr_ron["y_ron"])}, val={len(va_ron["y_ron"])})...', flush=True)
    bst_ron, info_ron = _train_single_xgb(
        tr_ron['X_ron'], tr_ron['y_ron'],
        va_ron['X_ron'], va_ron['y_ron'],
        feature_names=ron_fnames,
        params=DEFAULT_XGB_CLS_PARAMS,
        num_boost_round=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        seed=seed,
        nthread=nthread,
    )
    bst_ron.save_model(os.path.join(out_dir, 'xgb_ron.json'))
    meta['models']['xgb_ron'] = info_ron
    meta['risk_feat_names'] = ron_fnames

    # 2. xgb_dmk.json & 3. xgb_peng.json
    tr_clm = np.load(os.path.join(train_dir, 'risk_claim.npz'), allow_pickle=False)
    va_clm = np.load(os.path.join(val_dir, 'risk_claim.npz'), allow_pickle=False)
    clm_fnames = [str(x) for x in tr_clm['feat_names'].tolist()]
    if verbose:
        print(f'[XGB] Training xgb_dmk (train={len(tr_clm["y_dmk"])}, val={len(va_clm["y_dmk"])})...', flush=True)
    bst_dmk, info_dmk = _train_single_xgb(
        tr_clm['X_claim'], tr_clm['y_dmk'],
        va_clm['X_claim'], va_clm['y_dmk'],
        feature_names=clm_fnames,
        params=DEFAULT_XGB_CLS_PARAMS,
        num_boost_round=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        seed=seed + 1,
        nthread=nthread,
    )
    bst_dmk.save_model(os.path.join(out_dir, 'xgb_dmk.json'))
    meta['models']['xgb_dmk'] = info_dmk

    if verbose:
        print(f'[XGB] Training xgb_peng (train={len(tr_clm["y_peng"])}, val={len(va_clm["y_peng"])})...', flush=True)
    bst_peng, info_peng = _train_single_xgb(
        tr_clm['X_claim'], tr_clm['y_peng'],
        va_clm['X_claim'], va_clm['y_peng'],
        feature_names=clm_fnames,
        params=DEFAULT_XGB_CLS_PARAMS,
        num_boost_round=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        seed=seed + 2,
        nthread=nthread,
    )
    bst_peng.save_model(os.path.join(out_dir, 'xgb_peng.json'))
    meta['models']['xgb_peng'] = info_peng

    # 4. xgb_val_res.json & 5. xgb_val_tot.json
    tr_val = np.load(os.path.join(train_dir, 'state_value.npz'), allow_pickle=False)
    va_val = np.load(os.path.join(val_dir, 'state_value.npz'), allow_pickle=False)
    val_fnames = [str(x) for x in tr_val['feat_names'].tolist()]
    y_tr_res = tr_val['y_win_score'].astype(np.float32) - tr_val['v_off_dp'].astype(np.float32)
    y_va_res = va_val['y_win_score'].astype(np.float32) - va_val['v_off_dp'].astype(np.float32)

    if verbose:
        print(f'[XGB] Training xgb_val_res (train={len(y_tr_res)}, val={len(y_va_res)})...', flush=True)
    bst_vres, info_vres = _train_single_xgb(
        tr_val['X_val'], y_tr_res,
        va_val['X_val'], y_va_res,
        feature_names=val_fnames,
        params=DEFAULT_XGB_REG_PARAMS,
        num_boost_round=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        seed=seed + 3,
        nthread=nthread,
    )
    bst_vres.save_model(os.path.join(out_dir, 'xgb_val_res.json'))
    meta['models']['xgb_val_res'] = info_vres

    if verbose:
        print(f'[XGB] Training xgb_val_tot (train={len(y_tr_res)}, val={len(y_va_res)})...', flush=True)
    bst_vtot, info_vtot = _train_single_xgb(
        tr_val['X_val'], tr_val['y_total_score'],
        va_val['X_val'], va_val['y_total_score'],
        feature_names=val_fnames,
        params=DEFAULT_XGB_REG_PARAMS,
        num_boost_round=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        seed=seed + 4,
        nthread=nthread,
    )
    bst_vtot.save_model(os.path.join(out_dir, 'xgb_val_tot.json'))
    meta['models']['xgb_val_tot'] = info_vtot
    meta['val_feat_names'] = val_fnames

    meta_path = os.path.join(out_dir, 'xgb_meta.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    return meta


def _load_single_booster(path: str):
    _require_xgb()
    bst = xgb.Booster()
    bst.load_model(path)
    bst.set_param({'nthread': 1})
    return bst


class XGBRoute1Bundle:
    """Fast single-threaded XGBoost inference bundle using `inplace_predict`."""

    def __init__(
        self,
        model_dir: str,
        *,
        load_ron: bool = True,
        load_claim: bool = True,
        load_val: bool = True,
    ) -> None:
        _require_xgb()
        _require_numpy()
        self.model_dir = model_dir
        self.bst_ron = None
        self.bst_dmk = None
        self.bst_peng = None
        self.bst_val_res = None
        self.bst_val_tot = None
        self.meta: Dict[str, Any] = {}

        meta_path = os.path.join(model_dir, 'xgb_meta.json')
        if os.path.exists(meta_path):
            with open(meta_path, 'r', encoding='utf-8') as f:
                self.meta = json.load(f)

        if load_ron:
            p = os.path.join(model_dir, 'xgb_ron.json')
            if os.path.exists(p):
                self.bst_ron = _load_single_booster(p)
        if load_claim:
            p_d = os.path.join(model_dir, 'xgb_dmk.json')
            if os.path.exists(p_d):
                self.bst_dmk = _load_single_booster(p_d)
            p_p = os.path.join(model_dir, 'xgb_peng.json')
            if os.path.exists(p_p):
                self.bst_peng = _load_single_booster(p_p)
        if load_val:
            p_r = os.path.join(model_dir, 'xgb_val_res.json')
            if os.path.exists(p_r):
                self.bst_val_res = _load_single_booster(p_r)
            p_t = os.path.join(model_dir, 'xgb_val_tot.json')
            if os.path.exists(p_t):
                self.bst_val_tot = _load_single_booster(p_t)

    @staticmethod
    def _inplace(bst, X):
        arr = np.ascontiguousarray(X, dtype=np.float32)
        if arr.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        return np.asarray(bst.inplace_predict(arr), dtype=np.float32)

    def predict_ron(self, X):
        if self.bst_ron is None:
            raise RuntimeError(f'xgb_ron.json not loaded from {self.model_dir}')
        return self._inplace(self.bst_ron, X)

    def predict_dmk(self, X):
        if self.bst_dmk is None:
            raise RuntimeError(f'xgb_dmk.json not loaded from {self.model_dir}')
        return self._inplace(self.bst_dmk, X)

    def predict_peng(self, X):
        if self.bst_peng is None:
            raise RuntimeError(f'xgb_peng.json not loaded from {self.model_dir}')
        return self._inplace(self.bst_peng, X)

    def predict_val_res(self, X):
        if self.bst_val_res is None:
            raise RuntimeError(f'xgb_val_res.json not loaded from {self.model_dir}')
        return self._inplace(self.bst_val_res, X)

    def predict_val_tot(self, X):
        if self.bst_val_tot is None:
            raise RuntimeError(f'xgb_val_tot.json not loaded from {self.model_dir}')
        return self._inplace(self.bst_val_tot, X)
