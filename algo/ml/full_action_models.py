# -*- coding: utf-8 -*-
"""True 100% Full-Action Pure End-to-End Neural Network for `jinbei_v2`.

Unifies ALL 4 Mahjong decision types under ONE purely observable feature encoding
and ONE Suit-Isolated Conv + Honor MLP + Cross-Tile Transformer architecture:
  - Self-turn (`self_turn`): 102-way joint action space
      * `0..33`  : discard tile `0..33`
      * `34..67` : ankan tile `0..33`
      * `68..101`: buhang tile `0..33`
  - Claim / Declaration binary responses:
      * `peng`      : `[pass, peng]`
      * `daiminkan` : `[pass, daiminkan]`
      * `tenpai`    : `[skip, declare]`
  - Plus 4 God-View auxiliary heads (`aux_ron_logits`, `aux_opp_waits_logits`,
    `aux_dmk_logits`, `aux_value`) for dense representation supervision and
    optional self-aux defense guarding at inference time.

Strict ZERO-LEAKAGE design:
  - Reuses `extract_e2e_features` for planes `0..26` and globals `0..21`.
  - Adds ONLY observable Plane 27 (`target_tile`), Plane 28 (`self_gang_elig`),
    and Globals `22..25` (`decision_kind` one-hot).

Safe lazy PyTorch import:
  - Importing this module on Python runtimes without PyTorch (e.g., stock Python 3.15)
    will NEVER crash; an informative `ImportError` is raised only when instantiating
    torch models, running torch tensor permutations, or saving/loading checkpoints.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from algo.ml.features import (
    E2E_GLOB_DIM,
    E2E_TILE_CHANNELS,
    V2ObservableTracker,
    extract_e2e_features,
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
# Feature & Action Constants
# ---------------------------------------------------------------------------

FA_TILE_CHANNELS: int = 29  # 27 E2E planes + target_tile + self_gang_elig
FA_GLOB_DIM: int = 26       # 22 E2E globals + 4 decision_kind one-hot
FA_SELF_ACTION_DIM: int = 102  # 0..33 discard, 34..67 ankan, 68..101 buhang

DECISION_KINDS: Tuple[str, ...] = ('self_turn', 'peng', 'daiminkan', 'tenpai')
DECISION_KIND_TO_IDX: Dict[str, int] = {k: i for i, k in enumerate(DECISION_KINDS)}

RESP_KIND_PENG: int = 0
RESP_KIND_DAIMINKAN: int = 1
RESP_KIND_TENPAI: int = 2

_DUMMY_LEGAL_MASK_34: Tuple[int, ...] = (0,) * 34


def _require_torch(caller: str = 'algo.ml.full_action_models') -> None:
    if not _HAS_TORCH:
        raise ImportError(
            f'PyTorch is required for {caller}. '
            'Run with `/opt/homebrew/bin/python3.13` or install torch.'
        )


# ---------------------------------------------------------------------------
# Unified Purely Observable Full-Action Feature Extractor
# ---------------------------------------------------------------------------


def extract_full_action_features(
    tracker: V2ObservableTracker,
    own_hand_c34: Sequence[int],
    own_melds_c34: Sequence[int],
    *,
    decision_kind: str,
    target_tile_idx: int = -1,
    ankan_mask_34: Optional[Sequence[int]] = None,
    buhang_mask_34: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract unified purely observable full-action features.

    Reuses `extract_e2e_features` verbatim for planes `0..26` and globals `0..21`:
      - Plane 27 (`target_tile`): `1.0` at `target_tile_idx` if `0 <= target_tile_idx < 34`,
        else `0.0` (marks offered tile for `peng`/`daiminkan`, or just-discarded tile for `tenpai`).
      - Plane 28 (`self_gang_elig`): `1.0` where `ankan_mask_34[t] > 0`,
        `0.5` where `buhang_mask_34[t] > 0`, else `0.0`.
      - Globals `22..25`: one-hot for `decision_kind` in
        `('self_turn', 'peng', 'daiminkan', 'tenpai')`.

    Returns:
      - `tile_planes`: `float32[29, 34]`
      - `glob_vec`: `float32[26]`
    """
    dk_idx = DECISION_KIND_TO_IDX.get(decision_kind)
    if dk_idx is None:
        raise ValueError(
            f'Unknown decision_kind={decision_kind!r}; expected one of {DECISION_KINDS}.'
        )

    base_planes, base_glob = extract_e2e_features(
        tracker, own_hand_c34, own_melds_c34, _DUMMY_LEGAL_MASK_34
    )

    planes = np.zeros((FA_TILE_CHANNELS, 34), dtype=np.float32)
    planes[:E2E_TILE_CHANNELS] = base_planes

    if 0 <= target_tile_idx < 34:
        planes[27, target_tile_idx] = 1.0

    if buhang_mask_34 is not None:
        for t in range(34):
            if buhang_mask_34[t] > 0:
                planes[28, t] = 0.5
    if ankan_mask_34 is not None:
        for t in range(34):
            if ankan_mask_34[t] > 0:
                planes[28, t] = 1.0

    glob_vec = np.zeros((FA_GLOB_DIM,), dtype=np.float32)
    glob_vec[:E2E_GLOB_DIM] = base_glob
    glob_vec[E2E_GLOB_DIM + dk_idx] = 1.0

    return planes, glob_vec


# ---------------------------------------------------------------------------
# Exact 6x Suit-Permutation Symmetry Tables & Batch Augmentation
# ---------------------------------------------------------------------------

SUIT_PERMS: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


def build_full_action_perm_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 6x suit-permutation tables for 34-tile and 102-action tensors.

    Permutes Wan (`0..8`), Tiao (`9..17`), Tong (`18..26`) while leaving honors
    (`27..33`) strictly invariant.

    For permutation `p = SUIT_PERMS[pid]`:
      - `gather_34[pid, new_t] = old_t` so `A_new[..., new_t] = A[..., gather_34[pid, new_t]]`.
      - `action_34[pid, old_t] = new_t` (exact inverse of `gather_34[pid]`).
      - `gather_102[pid]` applies `gather_34[pid]` independently within each 34-tile
        action block: `0..33` (discard), `34..67` (ankan), `68..101` (buhang).
      - `action_102[pid]` applies `action_34[pid]` independently within each 34-tile
        action block, satisfying:
            `gather_102[pid, action_102[pid, a]] == a`
            `action_102[pid, gather_102[pid, a]] == a`
        for every `pid in 0..5` and every `a in 0..101`.
    """
    gather_34 = np.zeros((6, 34), dtype=np.int64)
    action_34 = np.zeros((6, 34), dtype=np.int64)

    for pid, perm in enumerate(SUIT_PERMS):
        inv_perm = [0, 0, 0]
        for new_s, old_s in enumerate(perm):
            inv_perm[old_s] = new_s
        for new_s in range(3):
            old_s = perm[new_s]
            for r in range(9):
                gather_34[pid, new_s * 9 + r] = old_s * 9 + r
        for old_s in range(3):
            new_s = inv_perm[old_s]
            for r in range(9):
                action_34[pid, old_s * 9 + r] = new_s * 9 + r
        for h in range(27, 34):
            gather_34[pid, h] = h
            action_34[pid, h] = h

    gather_102 = np.concatenate([gather_34, gather_34 + 34, gather_34 + 68], axis=1)
    action_102 = np.concatenate([action_34, action_34 + 34, action_34 + 68], axis=1)
    return gather_34, action_34, gather_102, action_102


_GATHER_34_NP, _ACTION_34_NP, _GATHER_102_NP, _ACTION_102_NP = build_full_action_perm_tables()
_PERM_TORCH_CACHE: Dict[str, Tuple[Any, Any, Any, Any]] = {}


def _get_fa_perm_tensors(device: Any) -> Tuple[Any, Any, Any, Any]:
    key = str(device)
    cached = _PERM_TORCH_CACHE.get(key)
    if cached is None:
        g34 = torch.as_tensor(_GATHER_34_NP, dtype=torch.long, device=device)
        a34 = torch.as_tensor(_ACTION_34_NP, dtype=torch.long, device=device)
        g102 = torch.as_tensor(_GATHER_102_NP, dtype=torch.long, device=device)
        a102 = torch.as_tensor(_ACTION_102_NP, dtype=torch.long, device=device)
        cached = (g34, a34, g102, a102)
        _PERM_TORCH_CACHE[key] = cached
    return cached


def permute_full_action_batch(
    tile_planes: Any,
    legal_mask_102: Optional[Any] = None,
    action_102: Optional[Any] = None,
    aux_ron: Optional[Any] = None,
    aux_opp_waits: Optional[Any] = None,
    aux_dmk: Optional[Any] = None,
    perm_ids: Optional[Any] = None,
) -> Tuple[Any, Optional[Any], Optional[Any], Optional[Any], Optional[Any], Optional[Any]]:
    """Apply exact per-sample 6x suit-permutation augmentation to a full-action batch.

    Consistently permutes Wan (`0..8`), Tiao (`9..17`), Tong (`18..26`) while fixing
    honors (`27..33`) across:
      - `tile_planes`    : `[B, 29, 34]` (including Plane 27 `target_tile` & Plane 28 `self_gang_elig`)
      - `legal_mask_102` : optional `[B, 102]` (3 blocks of 34: discard, ankan, buhang)
      - `action_102`     : optional `[B]` (int64 in `0..101`, mapped within its 34-tile block)
      - `aux_ron`        : optional `[B, 34]`
      - `aux_opp_waits`  : optional `[B, 3, 34]`
      - `aux_dmk`        : optional `[B, 34]`

    `glob_vec [B, 26]` and binary response labels (`peng`/`daiminkan`/`tenpai`) are
    strictly invariant under suit permutation and require no transformation.

    Args:
      perm_ids: optional `int64[B]` (or scalar) in `0..5`; sampled uniformly if `None`.

    Returns:
      `(tile_planes_p, legal_mask_102_p, action_102_p, aux_ron_p, aux_opp_waits_p, aux_dmk_p)`
    """
    _require_torch('permute_full_action_batch')
    bsz, c_tile, n_tiles = tile_planes.shape
    if n_tiles != 34:
        raise ValueError(f'Expected tile_planes dim=2 to be 34, got {n_tiles}')

    device = tile_planes.device
    g34, _a34, g102, a102 = _get_fa_perm_tensors(device)

    if perm_ids is None:
        pid = torch.randint(0, 6, (bsz,), dtype=torch.long, device=device)
    else:
        pid = torch.as_tensor(perm_ids, dtype=torch.long, device=device)
        if pid.ndim == 0:
            pid = pid.expand(bsz)

    idx34 = g34[pid]  # [B, 34]
    planes_p = torch.gather(tile_planes, 2, idx34.unsqueeze(1).expand(-1, c_tile, -1))

    legal_p = None
    if legal_mask_102 is not None:
        idx102 = g102[pid]  # [B, 102]
        legal_p = torch.gather(legal_mask_102, 1, idx102)

    act_p = None
    if action_102 is not None:
        act_p = a102[pid, action_102.long()]

    ron_p = None
    if aux_ron is not None:
        ron_p = torch.gather(aux_ron, 1, idx34)

    waits_p = None
    if aux_opp_waits is not None:
        waits_p = torch.gather(
            aux_opp_waits, 2, idx34.unsqueeze(1).expand(-1, aux_opp_waits.shape[1], -1)
        )

    dmk_p = None
    if aux_dmk is not None:
        dmk_p = torch.gather(aux_dmk, 1, idx34)

    return planes_p, legal_p, act_p, ron_p, waits_p, dmk_p


# ---------------------------------------------------------------------------
# Neural Architecture: SuitIsolatedFullActionNet
# ---------------------------------------------------------------------------


def _gn_groups(channels: int, target_groups: int = 8) -> int:
    g = min(target_groups, channels)
    while g > 1 and (channels % g) != 0:
        g -= 1
    return g


if _HAS_TORCH:

    class _SEBlock1d(nn.Module):
        """Squeeze-and-Excitation block for 1D feature maps `[N, C, L]`."""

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

        def __init__(self, channels: int = 96, gn_groups: int = 8, se_reduction: int = 4) -> None:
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

        def __init__(self, channels: int = 96, gn_groups: int = 8) -> None:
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


    class SuitIsolatedFullActionNet(nn.Module):
        """True 100% Full-Action Pure End-to-End Network with 8 output heads.

        Input:
          - `tile_planes`: `float32[B, 29, 34]`
          - `glob_vec`   : `float32[B, 26]`

        Output dict (8 heads):
          1. `self_action_logits`  : `[B, 102]` (`0..33` discard, `34..67` ankan, `68..101` buhang)
          2. `peng_logits`         : `[B, 2]`   (`[pass, peng]`)
          3. `dmk_logits`          : `[B, 2]`   (`[pass, daiminkan]`)
          4. `tenpai_logits`       : `[B, 2]`   (`[skip, declare]`)
          5. `aux_ron_logits`      : `[B, 34]`
          6. `aux_opp_waits_logits`: `[B, 3, 34]`
          7. `aux_dmk_logits`      : `[B, 34]`
          8. `aux_value`           : `[B]`      (expected future zero-sum score)
        """

        def __init__(
            self,
            c_tile: int = FA_TILE_CHANNELS,
            f_glob: int = FA_GLOB_DIM,
            channels: int = 96,
            n_suit_blocks: int = 4,
            n_honor_blocks: int = 3,
            n_tf_layers: int = 4,
            tf_heads: int = 4,
            tf_ff: int = 192,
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

            # 1. Suit-Isolated Number Branch (shared across Wan / Tiao / Tong -> [B*3, C, 9])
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

            # 2. Dedicated Honor Branch (7 honor tiles, strictly 1x1 -> [B, C, 7])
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

            # 3. Suit-type embedding + broadcast global projection
            self.suit_type_emb = nn.Parameter(torch.empty(4, channels))
            nn.init.normal_(self.suit_type_emb, mean=0.0, std=0.02)
            suit_ids = torch.tensor([0] * 9 + [1] * 9 + [2] * 9 + [3] * 7, dtype=torch.long)
            self.register_buffer('suit_ids', suit_ids, persistent=False)
            self.glob_proj = nn.Linear(f_glob, channels)

            # 4. 4 pre-norm Cross-Tile Transformer Encoder layers over all 34 tile tokens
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

            # 5. Global pooled context: [mean_pool(h), max_pool(h), target_pool(h), glob_vec]
            g_all_dim = 3 * channels + f_glob

            # Head 1: Unified 102-way self-turn action logits
            #   0..33 discard, 34..67 ankan, 68..101 buhang (per-tile C->1 + global bias)
            self.discard_tile_head = nn.Linear(channels, 1)
            self.discard_glob_bias = nn.Linear(g_all_dim, 1)
            self.ankan_tile_head = nn.Linear(channels, 1)
            self.ankan_glob_bias = nn.Linear(g_all_dim, 1)
            self.buhang_tile_head = nn.Linear(channels, 1)
            self.buhang_glob_bias = nn.Linear(g_all_dim, 1)

            # Heads 2-4: Binary response heads with direct target_pool(h) access
            self.peng_head = nn.Sequential(
                nn.Linear(g_all_dim, channels),
                nn.SiLU(),
                nn.Linear(channels, 2),
            )
            self.dmk_head = nn.Sequential(
                nn.Linear(g_all_dim, channels),
                nn.SiLU(),
                nn.Linear(channels, 2),
            )
            self.tenpai_head = nn.Sequential(
                nn.Linear(g_all_dim, channels),
                nn.SiLU(),
                nn.Linear(channels, 2),
            )

            # Heads 5-8: God-View Auxiliary Heads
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
                nn.Linear(g_all_dim, channels),
                nn.SiLU(),
                nn.Linear(channels, 1),
            )

        def forward(
            self,
            tile_planes: torch.Tensor,
            glob_vec: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            """Run forward pass and return all 8 heads in a dict."""
            bsz, c_in, n_tiles = tile_planes.shape
            if n_tiles != 34:
                raise ValueError(f'Expected 34 tiles on dim=2, got {n_tiles}')

            # 1. Strictly suit-isolated number branch -> [B*3, C, 9]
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

            # 2. Dedicated honor branch -> [B, C, 7]
            hon_in = tile_planes[:, :, 27:]
            h_hon = self.honor_stem(hon_in) + self.honor_emb
            h_hon = self.honor_blocks(h_hon)

            # 3. Recombine [B, C, 34] + suit_type_emb + broadcast global injection
            x = torch.cat([s, h_hon], dim=2)
            suit_emb = self.suit_type_emb[self.suit_ids].transpose(0, 1).unsqueeze(0)
            x = x + suit_emb + self.glob_proj(glob_vec).unsqueeze(-1)

            # 4. Cross-Tile Transformer -> [B, 34, C]
            tokens = self.post_tf_norm(self.transformer(x.transpose(1, 2)))

            # 5. Global pooled feature g_all = cat([mean_pool, max_pool, target_pool, glob_vec])
            g_mean = tokens.mean(dim=1)
            g_max = tokens.max(dim=1).values
            if c_in > 27:
                target_w = tile_planes[:, 27, :].to(tokens.dtype)  # [B, 34]
                g_target = (tokens * target_w.unsqueeze(-1)).sum(dim=1)  # [B, C]
            else:
                g_target = torch.zeros_like(g_mean)
            g_all = torch.cat([g_mean, g_max, g_target, glob_vec], dim=1)

            # 6. All 8 output heads
            disc_logits = self.discard_tile_head(tokens).squeeze(-1) + self.discard_glob_bias(g_all)
            ankan_logits = self.ankan_tile_head(tokens).squeeze(-1) + self.ankan_glob_bias(g_all)
            buhang_logits = self.buhang_tile_head(tokens).squeeze(-1) + self.buhang_glob_bias(g_all)
            self_action_logits = torch.cat([disc_logits, ankan_logits, buhang_logits], dim=1)

            peng_logits = self.peng_head(g_all)
            dmk_logits = self.dmk_head(g_all)
            tenpai_logits = self.tenpai_head(g_all)

            aux_ron_logits = self.aux_ron_head(tokens).squeeze(-1)
            aux_opp_waits_logits = self.aux_opp_waits_head(tokens).transpose(1, 2).contiguous()
            aux_dmk_logits = self.aux_dmk_head(tokens).squeeze(-1)
            aux_value = self.aux_value_head(g_all).squeeze(-1)

            return {
                'self_action_logits': self_action_logits,
                'peng_logits': peng_logits,
                'dmk_logits': dmk_logits,
                'tenpai_logits': tenpai_logits,
                'aux_ron_logits': aux_ron_logits,
                'aux_opp_waits_logits': aux_opp_waits_logits,
                'aux_dmk_logits': aux_dmk_logits,
                'aux_value': aux_value,
            }

else:  # pragma: no cover

    class SuitIsolatedFullActionNet:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch('SuitIsolatedFullActionNet')


def count_parameters(model: Any) -> int:
    """Return total number of trainable parameters in `model`."""
    _require_torch('count_parameters')
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def save_full_action_checkpoint(
    path: str,
    model: SuitIsolatedFullActionNet,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Save a `SuitIsolatedFullActionNet` checkpoint cleanly (CPU tensors, MPS-safe)."""
    _require_torch('save_full_action_checkpoint')
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload: Dict[str, Any] = {
        'arch': 'SuitIsolatedFullActionNet',
        'config': dict(model.config),
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'n_params': count_parameters(model),
        'meta': dict(meta) if meta is not None else {},
    }
    torch.save(payload, path)
    return path


def load_full_action_checkpoint(
    path: str,
    device: str = 'cpu',
) -> Tuple[SuitIsolatedFullActionNet, Dict[str, Any]]:
    """Load a `SuitIsolatedFullActionNet` checkpoint (MPS-safe) -> `(model.eval(), meta)`."""
    _require_torch('load_full_action_checkpoint')
    # Load on CPU first for guaranteed MPS safety, then transfer model to target device.
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        cfg = dict(ckpt.get('config', {}))
        state_dict = ckpt['state_dict']
        meta: Dict[str, Any] = {k: v for k, v in ckpt.items() if k != 'state_dict'}
    else:
        cfg = {}
        state_dict = ckpt
        meta = {}
    model = SuitIsolatedFullActionNet(**cfg)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, meta
