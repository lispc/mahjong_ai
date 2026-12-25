# -*- coding: utf-8 -*-
"""TileConvNet 的 Flax (linen) 移植，数学上与 algo/nn/model.py 的 PyTorch 版完全一致。

实现说明（flax 0.12.7，选用 linen API——0.12 中 linen 为稳定 API，nnx 仍在演进）：
- JAX Conv 输入布局为 (B, L, C)，PyTorch Conv1d 为 (B, C, L)；这里内部做 reshape/transpose。
- linen ``nn.Conv(padding=1)`` 为两侧对称补 1，与 PyTorch ``padding=1`` 一致
  （两者都是 cross-correlation，无需翻转 kernel）。
- linen ``nn.GroupNorm`` 默认 ``reduction_axes=None`` 时对 (L, C) 归约（按 group 分组），
  与 PyTorch GroupNorm 对每个 (N, G) 在 (C/g × L) 上算均值/方差一致；epsilon 显式设为
  1e-5（PyTorch 默认值；flax 默认是 1e-6，必须覆盖）。GroupNorm 无 running stats，
  train/eval 数学一致，纯函数无需 collections。
- group 数计算与 ``algo/nn/model.py::_gn`` 相同：ch%8==0→8，ch%4==0→4，否则 1。
- 只实现当前 best 配置用到的 heads（policy/value/dealin/tenpai/response）；
  SE/attn/candidate_value/wait_dist/wait_dist3/defensive 未移植（config 全关）。
- PyTorch 里的输出层零初始化无关紧要（加载转换后的训练权重）。
"""

from typing import Any, Dict, Optional

import flax.linen as nn
import jax.numpy as jnp


def gn_groups(ch: int) -> int:
    """与 algo/nn/model.py::_gn 相同的 group 数计算。"""
    if ch % 8 == 0:
        return 8
    if ch % 4 == 0:
        return 4
    return 1


class ResBlock1d(nn.Module):
    """对应 PyTorch _ResBlock1d（无 SE）。输入/输出 (B, L, C)。"""

    ch: int

    @nn.compact
    def __call__(self, x):
        g = gn_groups(self.ch)
        h = nn.Conv(self.ch, (3,), padding=1, name='c1')(x)
        h = nn.GroupNorm(num_groups=g, epsilon=1e-5, name='b1')(h)
        h = nn.relu(h)
        h = nn.Conv(self.ch, (3,), padding=1, name='c2')(h)
        h = nn.GroupNorm(num_groups=g, epsilon=1e-5, name='b2')(h)
        return nn.relu(x + h)


class TileConvNetFlax(nn.Module):
    """对应 PyTorch TileConvNet。输入 (B, 175)，输出 dict of heads。

    前 n_tile_ch*tile_len=170 维 reshape 成 (B, 5, 34)→transpose 为 (B, 34, 5) 过
    Conv stem + ResBlocks；后 5 维为全局标量。gfeat = [mean_L(h), max_L(h), glob]。
    """

    input_dim: int = 175
    channels: int = 128
    n_blocks: int = 6
    hidden_dim: int = 512
    n_tile_ch: int = 5
    tile_len: int = 34
    dealin_head: bool = True
    tenpai_head: bool = True
    response_head: bool = True

    @nn.compact
    def __call__(self, x):
        B = x.shape[0]
        n_tile = self.n_tile_ch * self.tile_len
        # 与 PyTorch reshape(B, 5, 34) 相同的元素顺序，再转成 JAX conv 布局 (B, L, C)
        tiles = x[:, :n_tile].reshape(B, self.n_tile_ch, self.tile_len)
        tiles = tiles.transpose(0, 2, 1)  # (B, L=34, C=5)
        glob = x[:, n_tile:]              # (B, 5)

        g = gn_groups(self.channels)
        h = nn.Conv(self.channels, (3,), padding=1, name='stem')(tiles)
        h = nn.GroupNorm(num_groups=g, epsilon=1e-5, name='stem_bn')(h)
        h = nn.relu(h)
        for i in range(self.n_blocks):
            h = ResBlock1d(self.channels, name=f'blocks_{i}')(h)

        # (B, L, C) 沿 L 池化
        gfeat = jnp.concatenate([h.mean(axis=1), h.max(axis=1), glob], axis=1)

        out = {}
        p = nn.Conv(1, (1,), padding=0, name='policy_conv')(h)[:, :, 0]
        out['policy'] = p + nn.Dense(34, name='policy_glob')(gfeat)
        v = nn.relu(nn.Dense(self.hidden_dim, name='value_fc')(gfeat))
        out['value'] = jnp.tanh(nn.Dense(1, name='value_head')(v))
        if self.dealin_head:
            d = nn.Conv(1, (1,), padding=0, name='dealin_conv')(h)[:, :, 0]
            out['dealin'] = d + nn.Dense(34, name='dealin_glob')(gfeat)
        if self.tenpai_head:
            t = nn.relu(nn.Dense(self.hidden_dim // 2, name='tenpai_fc')(gfeat))
            out['tenpai'] = nn.Dense(1, name='tenpai_head')(t)
        if self.response_head:
            r = nn.relu(nn.Dense(self.hidden_dim // 2, name='response_fc')(gfeat))
            out['response'] = nn.Dense(4, name='response_head')(r)
        return out


def build_model_flax(config: dict) -> TileConvNetFlax:
    """按 output/nn_full_action_best_config.json 的 config 构造 Flax 模型。"""
    assert config.get('arch', 'conv') == 'conv', 'only conv arch supported'
    for k in ('se_ratio', 'attn_heads', 'attn_layers', 'candidate_value_head',
              'wait_dist_head', 'wait_dist3_head', 'defensive_head'):
        assert not config.get(k, 0), f'{k} not supported by TileConvNetFlax'
    return TileConvNetFlax(
        input_dim=config.get('input_dim', 175),
        channels=config.get('channels', 128),
        n_blocks=config.get('n_blocks', 6),
        hidden_dim=config.get('hidden_dim', 512),
        n_tile_ch=config.get('n_tile_ch', 5),
        dealin_head=config.get('dealin_head', False),
        tenpai_head=config.get('tenpai_head', False),
        response_head=config.get('response_head', False),
    )


# ---------------------------------------------------------------------------
# Suit-Isolated TileResNet + Cross-Tile Attention (Flax Linen port of
# algo/ml/route3_models.py::SuitIsolatedTileNet)
# ---------------------------------------------------------------------------

_SUIT_IDS = (0,) * 9 + (1,) * 9 + (2,) * 9 + (3,) * 7


class _SEBlock1dFlax(nn.Module):
    """Lightweight Squeeze-and-Excitation block for 1D feature maps (N, L, C)."""

    channels: int
    reduction: int = 4

    @nn.compact
    def __call__(self, x):
        hidden = max(8, self.channels // self.reduction)
        w = x.mean(axis=1)                                              # (N, C)
        w = nn.silu(nn.Dense(hidden, name='fc1')(w))                    # (N, hidden)
        w = nn.sigmoid(nn.Dense(self.channels, name='fc2')(w))[:, None, :]
        return x * w


class _SuitResBlock1dFlax(nn.Module):
    """Suit-isolated 1D SE-Residual conv block (k=3, SAME, GroupNorm, SiLU, SE)."""

    channels: int
    se_reduction: int = 4

    @nn.compact
    def __call__(self, x):
        g = gn_groups(self.channels)
        h = nn.Conv(self.channels, (3,), padding='SAME', use_bias=False, name='conv1')(x)
        h = nn.GroupNorm(num_groups=g, epsilon=1e-5, name='gn1')(h)
        h = nn.silu(h)
        h = nn.Conv(self.channels, (3,), padding='SAME', use_bias=False, name='conv2')(h)
        h = nn.GroupNorm(num_groups=g, epsilon=1e-5, name='gn2')(h)
        h = _SEBlock1dFlax(self.channels, reduction=self.se_reduction, name='se')(h)
        return nn.silu(x + h)


class _HonorResBlock1dFlax(nn.Module):
    """Dedicated 1x1 residual MLP block for honor tiles (B, 7, C)."""

    channels: int

    @nn.compact
    def __call__(self, x):
        g = gn_groups(self.channels)
        h = nn.Conv(self.channels, (1,), padding='SAME', use_bias=False, name='conv1')(x)
        h = nn.GroupNorm(num_groups=g, epsilon=1e-5, name='gn1')(h)
        h = nn.silu(h)
        h = nn.Conv(self.channels, (1,), padding='SAME', use_bias=False, name='conv2')(h)
        h = nn.GroupNorm(num_groups=g, epsilon=1e-5, name='gn2')(h)
        return nn.silu(x + h)


class _CrossTileBlockFlax(nn.Module):
    """Pre-norm Cross-Tile Self-Attention + FFN block over 34 tile tokens (B, 34, C)."""

    channels: int
    num_heads: int = 4
    ff_dim: int = 128
    dropout_rate: float = 0.0

    @nn.compact
    def __call__(self, x, deterministic: bool = True):
        h = nn.LayerNorm(epsilon=1e-5, name='ln1')(x)
        h = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
            name='attn',
        )(h, deterministic=deterministic)
        if self.dropout_rate > 0.0:
            h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        x = x + h

        h = nn.LayerNorm(epsilon=1e-5, name='ln2')(x)
        h = nn.Dense(self.ff_dim, name='ff1')(h)
        h = nn.gelu(h, approximate=False)
        if self.dropout_rate > 0.0:
            h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        h = nn.Dense(self.channels, name='ff2')(h)
        if self.dropout_rate > 0.0:
            h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        return x + h


class SuitIsolatedTileNetFlax(nn.Module):
    """Suit-Isolated TileResNet + Cross-Tile Attention (Flax Linen).

    Accepts the same flat observation vector ``x: (B, obs_dim)`` as
    ``TileConvNetFlax``, splitting the first ``n_tile_ch * 34`` features into
    channel-major tile planes ``(B, n_tile_ch, 34)`` and the trailing features
    into ``glob: (B, n_glob)``. Supports both legacy 175-dim (``n_tile_ch=5``)
    and richer v2 layouts (e.g. ``n_tile_ch=27`` or ``29``).

    Returns a dict matching ``TileConvNetFlax``'s contract:
      - ``'policy'``        : ``(B, 34)``
      - ``'value'``         : ``(B, 1)``  (tanh-bounded, matches PPO/search)
      - ``'dealin'``        : ``(B, 34)`` (if ``dealin_head``)
      - ``'tenpai'``        : ``(B, 1)``  (if ``tenpai_head``)
      - ``'response'``      : ``(B, 4)``  (if ``response_head``)
      - ``'aux_opp_waits'`` : ``(B, 3, 34)`` (if ``aux_opp_waits_head``)
    """

    input_dim: int = 175
    channels: int = 64
    n_suit_blocks: int = 3
    n_honor_blocks: int = 2
    n_tf_layers: int = 2
    tf_heads: int = 4
    tf_ff: int = 0
    hidden_dim: int = 256
    se_reduction: int = 4
    dropout_rate: float = 0.0
    n_tile_ch: int = 5
    tile_len: int = 34
    dealin_head: bool = True
    tenpai_head: bool = True
    response_head: bool = True
    aux_opp_waits_head: bool = False

    @nn.compact
    def __call__(self, x, deterministic: bool = True):
        if self.tile_len != 34:
            raise ValueError(f'SuitIsolatedTileNetFlax requires tile_len=34, got {self.tile_len}')
        if self.channels % self.tf_heads != 0:
            raise ValueError(
                f'channels ({self.channels}) must be divisible by tf_heads ({self.tf_heads})'
            )

        B = x.shape[0]
        n_tile = self.n_tile_ch * self.tile_len
        # Flat layout matches TileConvNetFlax: (B, n_tile_ch, 34) -> JAX (B, 34, n_tile_ch)
        tiles = x[:, :n_tile].reshape(B, self.n_tile_ch, self.tile_len)
        tiles = tiles.transpose(0, 2, 1)                                # (B, 34, n_tile_ch)
        glob = x[:, n_tile:]                                            # (B, n_glob)

        g = gn_groups(self.channels)

        # 1. Suit-Isolated Number Branch: (B, 27, C_in) -> (B*3, 9, C_in), zero cross-suit bleed
        num_in = tiles[:, :27, :].reshape(B, 3, 9, self.n_tile_ch).reshape(
            B * 3, 9, self.n_tile_ch
        )
        s = nn.Conv(self.channels, (3,), padding='SAME', use_bias=False, name='suit_stem_conv')(
            num_in
        )
        s = nn.GroupNorm(num_groups=g, epsilon=1e-5, name='suit_stem_gn')(s)
        s = nn.silu(s)
        rank_emb = self.param(
            'rank_emb',
            nn.initializers.normal(stddev=0.02),
            (1, 9, self.channels),
        )
        s = s + rank_emb
        for i in range(self.n_suit_blocks):
            s = _SuitResBlock1dFlax(
                channels=self.channels,
                se_reduction=self.se_reduction,
                name=f'suit_blocks_{i}',
            )(s)
        s = s.reshape(B, 3, 9, self.channels).reshape(B, 27, self.channels)

        # 2. Dedicated Honor Branch: (B, 7, C_in), strictly 1x1 conv + residual MLP
        hon_in = tiles[:, 27:, :]
        h = nn.Conv(self.channels, (1,), padding='SAME', use_bias=False, name='honor_stem_conv')(
            hon_in
        )
        h = nn.GroupNorm(num_groups=g, epsilon=1e-5, name='honor_stem_gn')(h)
        h = nn.silu(h)
        honor_emb = self.param(
            'honor_emb',
            nn.initializers.normal(stddev=0.02),
            (1, 7, self.channels),
        )
        h = h + honor_emb
        for i in range(self.n_honor_blocks):
            h = _HonorResBlock1dFlax(
                channels=self.channels,
                name=f'honor_blocks_{i}',
            )(h)

        # 3. Recombine (B, 34, C) + suit_type_emb + broadcast global projection
        tokens = jnp.concatenate([s, h], axis=1)                        # (B, 34, C)
        suit_type_emb = self.param(
            'suit_type_emb',
            nn.initializers.normal(stddev=0.02),
            (4, self.channels),
        )
        suit_ids = jnp.asarray(_SUIT_IDS, dtype=jnp.int32)
        tokens = tokens + suit_type_emb[suit_ids][None, :, :]
        if glob.shape[-1] > 0:
            tokens = tokens + nn.Dense(self.channels, name='glob_proj')(glob)[:, None, :]

        # 4. Pre-norm Cross-Tile Self-Attention blocks
        ff_dim = self.tf_ff if self.tf_ff > 0 else 2 * self.channels
        for i in range(self.n_tf_layers):
            tokens = _CrossTileBlockFlax(
                channels=self.channels,
                num_heads=self.tf_heads,
                ff_dim=ff_dim,
                dropout_rate=self.dropout_rate,
                name=f'tf_layers_{i}',
            )(tokens, deterministic=deterministic)
        tokens = nn.LayerNorm(epsilon=1e-5, name='post_tf_norm')(tokens)

        # 5. Pooled global context + output heads (compatible with TileConvNetFlax)
        gfeat = jnp.concatenate([tokens.mean(axis=1), tokens.max(axis=1), glob], axis=1)

        out = {}
        p = nn.Dense(1, name='policy_tile')(tokens)[:, :, 0]
        out['policy'] = p + nn.Dense(self.tile_len, name='policy_glob')(gfeat)

        v = nn.silu(nn.Dense(self.hidden_dim, name='value_fc')(gfeat))
        out['value'] = jnp.tanh(nn.Dense(1, name='value_head')(v))

        if self.dealin_head:
            d = nn.Dense(1, name='dealin_tile')(tokens)[:, :, 0]
            out['dealin'] = d + nn.Dense(self.tile_len, name='dealin_glob')(gfeat)
        if self.tenpai_head:
            t = nn.silu(nn.Dense(max(32, self.hidden_dim // 2), name='tenpai_fc')(gfeat))
            out['tenpai'] = nn.Dense(1, name='tenpai_head')(t)
        if self.response_head:
            r = nn.silu(nn.Dense(max(32, self.hidden_dim // 2), name='response_fc')(gfeat))
            out['response'] = nn.Dense(4, name='response_head')(r)
        if self.aux_opp_waits_head:
            aux_h = max(16, self.channels // 2)
            w = nn.silu(nn.Dense(aux_h, name='aux_opp_waits_fc')(tokens))
            out['aux_opp_waits'] = nn.Dense(3, name='aux_opp_waits_head')(w).transpose(0, 2, 1)
        return out


_SUIT_ISOLATED_FIELDS = (
    'input_dim',
    'channels',
    'n_suit_blocks',
    'n_honor_blocks',
    'n_tf_layers',
    'tf_heads',
    'tf_ff',
    'hidden_dim',
    'se_reduction',
    'dropout_rate',
    'n_tile_ch',
    'tile_len',
    'dealin_head',
    'tenpai_head',
    'response_head',
    'aux_opp_waits_head',
)


def build_flax_model(
    arch: str = 'tile_conv',
    *,
    config: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> nn.Module:
    """按架构名构造 Flax 模型（支持 'tile_conv' 与 'suit_isolated'）。

    可传入 config 字典（如 config.json）与/或直接关键字参数（kwargs 覆盖 config）。
    当 arch='tile_conv' 且提供 config 时，与 build_model_flax(config) 行为完全一致。
    """
    norm_arch = arch.lower()
    if norm_arch in ('tile_conv', 'conv'):
        if config is not None:
            merged = dict(config)
            merged.update(kwargs)
            merged['arch'] = 'conv'
            return build_model_flax(merged)
        return TileConvNetFlax(**kwargs)
    if norm_arch == 'suit_isolated':
        if config is not None:
            merged = dict(config)
            merged.update(kwargs)
            params = {k: merged[k] for k in _SUIT_ISOLATED_FIELDS if k in merged}
            return SuitIsolatedTileNetFlax(**params)
        return SuitIsolatedTileNetFlax(**kwargs)
    raise ValueError(
        f"Unknown arch={arch!r}; expected 'tile_conv' or 'suit_isolated'."
    )
