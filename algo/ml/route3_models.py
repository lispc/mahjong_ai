# -*- coding: utf-8 -*-
"""Route 3: End-to-End Suit-Isolated Neural Policy Network with God-View Aux Heads.

Architecture highlights:
  - Strictly suit-isolated 1D Conv stem + 3 SE-Residual blocks over each of the
    3 number suits `[B*3, C, 9]` (zero cross-suit bleeding between 9m/1s/9s/1p).
  - Dedicated 1x1 MLP residual branch for the 7 honor tiles `[B, C, 7]`.
  - Learned rank embedding `[1, C, 9]`, honor embedding `[1, C, 7]`, and
    suit-type embedding `[4, C]` + broadcast global-state injection.
  - 2 pre-norm Cross-Tile Transformer Encoder layers over all 34 tile tokens so
    every tile attends across suits (Chinitsu, 7-pairs, safe-tile selection,
    declaration-tile relation).
  - 5 multi-task heads:
      1. `policy_logits`        : `[B, 34]`
      2. `aux_ron_logits`       : `[B, 34]`
      3. `aux_opp_waits_logits` : `[B, 3, 34]`
      4. `aux_dmk_logits`       : `[B, 34]`
      5. `aux_value`            : `[B]`

Safe lazy torch import: importing this module on Python runtimes without PyTorch
will NOT crash; an informative ImportError is raised only when instantiating a
model or loading/saving a checkpoint.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

from algo.ml.features import E2E_GLOB_DIM, E2E_TILE_CHANNELS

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
            'PyTorch is required for Route 3 (algo.ml.route3_models). '
            'Run with `/opt/homebrew/bin/python3.13` or install torch.'
        )


def _gn_groups(channels: int, target_groups: int = 8) -> int:
    g = min(target_groups, channels)
    while g > 1 and (channels % g) != 0:
        g -= 1
    return g


if _HAS_TORCH:

    class _SEBlock1d(nn.Module):
        """Lightweight Squeeze-and-Excitation block for 1D feature maps `[N, C, L]`."""

        def __init__(self, channels: int, reduction: int = 4) -> None:
            super().__init__()
            hidden = max(8, channels // reduction)
            self.fc1 = nn.Linear(channels, hidden)
            self.fc2 = nn.Linear(hidden, channels)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = x.mean(dim=-1)
            w = F.silu(self.fc1(w))
            w = torch.sigmoid(self.fc2(w)).unsqueeze(-1)
            return x * w


    class _SuitResBlock1d(nn.Module):
        """Suit-isolated 1D residual conv block (`k=3, pad=1`, GroupNorm, SiLU, SE)."""

        def __init__(self, channels: int = 64, gn_groups: int = 8, se_reduction: int = 4) -> None:
            super().__init__()
            g = _gn_groups(channels, gn_groups)
            self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.gn1 = nn.GroupNorm(g, channels)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(g, channels)
            self.se = _SEBlock1d(channels, reduction=se_reduction)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.gn1(self.conv1(x)))
            h = self.gn2(self.conv2(h))
            h = self.se(h)
            return F.silu(x + h)


    class _HonorResBlock1d(nn.Module):
        """Dedicated 1x1 residual MLP block for honor tiles `[B, C, 7]`."""

        def __init__(self, channels: int = 64, gn_groups: int = 8) -> None:
            super().__init__()
            g = _gn_groups(channels, gn_groups)
            self.conv1 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
            self.gn1 = nn.GroupNorm(g, channels)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
            self.gn2 = nn.GroupNorm(g, channels)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.gn1(self.conv1(x)))
            h = self.gn2(self.conv2(h))
            return F.silu(x + h)


    class SuitIsolatedTileNet(nn.Module):
        """Suit-isolated Conv1d + Honor MLP + Cross-Tile Transformer with 5 multi-task heads."""

        def __init__(
            self,
            c_tile: int = E2E_TILE_CHANNELS,
            f_glob: int = E2E_GLOB_DIM,
            channels: int = 64,
            n_suit_blocks: int = 3,
            n_honor_blocks: int = 2,
            n_tf_layers: int = 2,
            tf_heads: int = 4,
            tf_ff: int = 128,
            dropout: float = 0.05,
        ) -> None:
            super().__init__()
            self.config: Dict[str, Any] = {
                'c_tile': int(c_tile),
                'f_glob': int(f_glob),
                'channels': int(channels),
                'n_suit_blocks': int(n_suit_blocks),
                'n_honor_blocks': int(n_honor_blocks),
                'n_tf_layers': int(n_tf_layers),
                'tf_heads': int(tf_heads),
                'tf_ff': int(tf_ff),
                'dropout': float(dropout),
            }
            g = _gn_groups(channels, 8)

            # 1. Suit-Isolated Number Branch (shared across Wan / Tiao / Tong)
            self.suit_stem = nn.Sequential(
                nn.Conv1d(c_tile, channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(g, channels),
                nn.SiLU(),
            )
            self.rank_emb = nn.Parameter(torch.empty(1, channels, 9))
            nn.init.normal_(self.rank_emb, mean=0.0, std=0.02)
            self.suit_blocks = nn.Sequential(
                *[_SuitResBlock1d(channels, gn_groups=g, se_reduction=4) for _ in range(n_suit_blocks)]
            )

            # 2. Dedicated Honor Branch (7 honor tiles, strictly 1x1)
            self.honor_stem = nn.Sequential(
                nn.Conv1d(c_tile, channels, kernel_size=1, bias=False),
                nn.GroupNorm(g, channels),
                nn.SiLU(),
            )
            self.honor_emb = nn.Parameter(torch.empty(1, channels, 7))
            nn.init.normal_(self.honor_emb, mean=0.0, std=0.02)
            self.honor_blocks = nn.Sequential(
                *[_HonorResBlock1d(channels, gn_groups=g) for _ in range(n_honor_blocks)]
            )

            # 3. Suit-type embedding (wan=0, tiao=1, tong=2, honor=3) + Global injection
            self.suit_type_emb = nn.Parameter(torch.empty(4, channels))
            nn.init.normal_(self.suit_type_emb, mean=0.0, std=0.02)
            suit_ids = torch.tensor([0] * 9 + [1] * 9 + [2] * 9 + [3] * 7, dtype=torch.long)
            self.register_buffer('suit_ids', suit_ids, persistent=False)
            self.glob_proj = nn.Linear(f_glob, channels)

            # 4. Cross-Tile Transformer Encoder over 34 tile tokens
            enc_layer = nn.TransformerEncoderLayer(
                d_model=channels,
                nhead=tf_heads,
                dim_feedforward=tf_ff,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                enc_layer,
                num_layers=n_tf_layers,
                enable_nested_tensor=False,
            )
            self.post_tf_norm = nn.LayerNorm(channels)

            # 5. Multi-Task Output Heads
            glob_ctx_dim = 2 * channels + f_glob
            self.policy_tile_head = nn.Linear(channels, 1)
            self.policy_glob_head = nn.Linear(glob_ctx_dim, 34)

            aux_h = max(16, channels // 2)
            self.aux_ron_head = nn.Sequential(
                nn.Linear(channels, aux_h),
                nn.SiLU(),
                nn.Linear(aux_h, 1),
            )
            self.aux_opp_waits_head = nn.Sequential(
                nn.Linear(channels, aux_h),
                nn.SiLU(),
                nn.Linear(aux_h, 3),
            )
            self.aux_dmk_head = nn.Sequential(
                nn.Linear(channels, aux_h),
                nn.SiLU(),
                nn.Linear(aux_h, 1),
            )
            self.aux_value_head = nn.Sequential(
                nn.Linear(glob_ctx_dim, channels),
                nn.SiLU(),
                nn.Linear(channels, 1),
            )

        def forward(
            self,
            tile_planes: torch.Tensor,
            glob_vec: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            """Run forward pass.

            Args:
                tile_planes: `float32[B, C_tile, 34]`
                glob_vec: `float32[B, F_glob]`

            Returns:
                Dict with keys:
                  - `policy_logits`: `[B, 34]`
                  - `aux_ron_logits`: `[B, 34]`
                  - `aux_opp_waits_logits`: `[B, 3, 34]`
                  - `aux_dmk_logits`: `[B, 34]`
                  - `aux_value`: `[B]`
            """
            bsz, c_in, n_tiles = tile_planes.shape
            if n_tiles != 34:
                raise ValueError(f'Expected 34 tiles on dim=2, got {n_tiles}')

            # Split 3 number suits -> [B*3, C_in, 9], strictly isolated
            num_in = (
                tile_planes[:, :, :27]
                .reshape(bsz, c_in, 3, 9)
                .permute(0, 2, 1, 3)
                .reshape(bsz * 3, c_in, 9)
            )
            s = self.suit_stem(num_in) + self.rank_emb
            s = self.suit_blocks(s)
            c_ch = s.shape[1]
            s = s.reshape(bsz, 3, c_ch, 9).permute(0, 2, 1, 3).reshape(bsz, c_ch, 27)

            # Dedicated honor branch -> [B, C_ch, 7]
            hon_in = tile_planes[:, :, 27:]
            h = self.honor_stem(hon_in) + self.honor_emb
            h = self.honor_blocks(h)

            # Recombine -> [B, C_ch, 34] + suit-type emb + broadcast global projection
            x = torch.cat([s, h], dim=2)
            suit_emb = self.suit_type_emb[self.suit_ids].transpose(0, 1).unsqueeze(0)
            x = x + suit_emb + self.glob_proj(glob_vec).unsqueeze(-1)

            # Cross-tile Transformer -> [B, 34, C_ch]
            tokens = self.post_tf_norm(self.transformer(x.transpose(1, 2)))

            # Pooled global context -> [B, 2*C_ch + F_glob]
            g_mean = tokens.mean(dim=1)
            g_max = tokens.max(dim=1).values
            g_ctx = torch.cat([g_mean, g_max, glob_vec], dim=1)

            # 5 Multi-Task Output Heads
            policy_logits = self.policy_tile_head(tokens).squeeze(-1) + self.policy_glob_head(g_ctx)
            aux_ron_logits = self.aux_ron_head(tokens).squeeze(-1)
            aux_opp_waits_logits = self.aux_opp_waits_head(tokens).transpose(1, 2).contiguous()
            aux_dmk_logits = self.aux_dmk_head(tokens).squeeze(-1)
            aux_value = self.aux_value_head(g_ctx).squeeze(-1)

            return {
                'policy_logits': policy_logits,
                'aux_ron_logits': aux_ron_logits,
                'aux_opp_waits_logits': aux_opp_waits_logits,
                'aux_dmk_logits': aux_dmk_logits,
                'aux_value': aux_value,
            }

else:  # pragma: no cover

    class SuitIsolatedTileNet:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()


def count_parameters(model: Any) -> int:
    """Return total number of trainable parameters in `model`."""
    _require_torch()
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def save_e2e_checkpoint(
    path: str,
    model: SuitIsolatedTileNet,
    *,
    config: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    epoch: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Save a `SuitIsolatedTileNet` checkpoint cleanly to `path`."""
    _require_torch()
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload: Dict[str, Any] = {
        'arch': 'SuitIsolatedTileNet',
        'config': dict(config) if config is not None else dict(model.config),
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'n_params': count_parameters(model),
    }
    if epoch is not None:
        payload['epoch'] = int(epoch)
    if metrics is not None:
        payload['metrics'] = dict(metrics)
    if extra is not None:
        payload['extra'] = dict(extra)
    torch.save(payload, path)
    return path


def load_e2e_checkpoint(
    path: str,
    device: str = 'cpu',
) -> Tuple[SuitIsolatedTileNet, Dict[str, Any]]:
    """Load a `SuitIsolatedTileNet` checkpoint and return `(model.eval(), meta)`."""
    _require_torch()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        cfg = dict(ckpt.get('config', {}))
        state_dict = ckpt['state_dict']
        meta = {k: v for k, v in ckpt.items() if k != 'state_dict'}
    else:
        cfg = {}
        state_dict = ckpt
        meta = {}
    model = SuitIsolatedTileNet(**cfg)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, meta
