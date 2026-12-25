# -*- coding: utf-8 -*-
"""Route 2 Counterfactual Residual Action Reranker Agent (`V2Route2Agent`).

Subclasses `V2ScoreDPAgent` and selectively overrides uncertain discard decisions
(close EV gap or BETAORI), peng decisions, and tenpai declaration decisions using
XGBoost or PyTorch counterfactual residual models trained by `train_route2.py`.

Features:
  - Lazy/safe ML imports: when `disc_mode='none'`, `peng_mode='none'`,
    `tenpai_mode='none'`, works with zero external dependencies and matches
    `V2ScoreDPAgent` 100% identically.
  - Per-process model cache with `nthread=1` + `inplace_predict` (XGBoost) and
    `torch.set_num_threads(1)` (PyTorch).
  - Exact feature parity with `algo/ml/cf_data_gen.py`.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from algo.agents.v2_rule_agent import V2ScoreDPAgent

_VALID_DISC_MODES = ('none', 'xgb_reg', 'xgb_rank', 'nn')
_VALID_BIN_MODES = ('none', 'xgb', 'nn')

# Per-process read-only model cache: {(abs_model_dir, model_key): loaded_artifact}
_MODEL_CACHE: Dict[Tuple[str, str], object] = {}


def _get_cached_model(model_dir: str, model_key: str) -> object:
    """Load and cache a Route 2 model artifact once per process."""
    abs_dir = os.path.abspath(model_dir)
    cache_key = (abs_dir, model_key)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    from algo.ml.route2_models import (
        MODEL_FILES,
        load_nn_checkpoint,
        load_xgb_model,
    )

    if model_key not in MODEL_FILES:
        raise ValueError(f'Unknown Route 2 model_key: {model_key!r}')
    path = os.path.join(abs_dir, MODEL_FILES[model_key])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'Route 2 model artifact not found: {path!r} '
            f'(model_dir={model_dir!r}, model_key={model_key!r})'
        )

    if model_key.startswith('xgb_'):
        artifact = load_xgb_model(path)
    elif model_key.startswith('nn_'):
        artifact = load_nn_checkpoint(path)
    else:
        raise ValueError(f'Unsupported Route 2 model_key prefix: {model_key!r}')

    _MODEL_CACHE[cache_key] = artifact
    return artifact


def clear_model_cache() -> None:
    """Clear per-process Route 2 model cache (useful for tests/reloading)."""
    _MODEL_CACHE.clear()


def _select_candidates_for_rerank(
    da: dict,
    *,
    close_gap: float,
    max_cands: int,
    rerank_betaori: bool,
) -> List[Tuple[int, dict]]:
    """Mirror `cf_data_gen._select_discard_candidates` with `rerank_betaori` toggle."""
    cands = da['discard_candidates']
    if len(cands) < 2:
        return []

    is_betaori = (da['mode'] == 'BETAORI')
    if is_betaori:
        if not rerank_betaori:
            return []
    else:
        if (cands[0]['ev_push'] - cands[1]['ev_push']) >= close_gap:
            return []

    selected: List[Tuple[int, dict]] = []
    seen_tiles = set()

    def _add(idx: int) -> None:
        row = cands[idx]
        t = row['tile']
        if t not in seen_tiles:
            seen_tiles.add(t)
            selected.append((idx, row))

    if is_betaori:
        _add(0)  # best betaori / DP recommendation
        best_push_rank = max(range(len(cands)), key=lambda i: cands[i]['ev_push'])
        _add(best_push_rank)
        for i in range(len(cands)):
            if len(selected) >= max_cands:
                break
            _add(i)
    else:
        for i in range(min(max_cands, len(cands))):
            _add(i)

    return selected if len(selected) >= 2 else []


class V2Route2Agent(V2ScoreDPAgent):
    """`V2ScoreDPAgent` enhanced with Route 2 counterfactual residual rerankers."""

    def __init__(
        self,
        name: str = 'V2Route2',
        model_dir: str = 'output/ml_v2/models/route2',
        disc_mode: str = 'none',
        disc_alpha: float = 1.0,
        close_gap: float = 0.35,
        max_cands: int = 3,
        rerank_betaori: bool = True,
        peng_mode: str = 'none',
        peng_thresh: float = 0.0,
        peng_alpha: float = 1.0,
        tenpai_mode: str = 'none',
        tenpai_thresh: float = 0.0,
        tenpai_alpha: float = 1.0,
        **kwargs,
    ):
        if disc_mode not in _VALID_DISC_MODES:
            raise ValueError(f'disc_mode must be one of {_VALID_DISC_MODES}, got {disc_mode!r}')
        if peng_mode not in _VALID_BIN_MODES:
            raise ValueError(f'peng_mode must be one of {_VALID_BIN_MODES}, got {peng_mode!r}')
        if tenpai_mode not in _VALID_BIN_MODES:
            raise ValueError(f'tenpai_mode must be one of {_VALID_BIN_MODES}, got {tenpai_mode!r}')

        super().__init__(name=name, **kwargs)
        self.model_dir = str(model_dir)
        self.disc_mode = str(disc_mode)
        self.disc_alpha = float(disc_alpha)
        self.close_gap = float(close_gap)
        self.max_cands = int(max_cands)
        self.rerank_betaori = bool(rerank_betaori)

        self.peng_mode = str(peng_mode)
        self.peng_thresh = float(peng_thresh)
        self.peng_alpha = float(peng_alpha)

        self.tenpai_mode = str(tenpai_mode)
        self.tenpai_thresh = float(tenpai_thresh)
        self.tenpai_alpha = float(tenpai_alpha)

        # Lazy-loaded model handles (None when corresponding mode == 'none')
        self._disc_model: Optional[object] = None
        self._peng_model: Optional[object] = None
        self._tenpai_model: Optional[object] = None

        # Pre-load requested models cleanly so errors fail fast at construction time
        if self.disc_mode != 'none':
            key = {
                'xgb_reg': 'xgb_disc_reg',
                'xgb_rank': 'xgb_disc_rank',
                'nn': 'nn_disc',
            }[self.disc_mode]
            self._disc_model = _get_cached_model(self.model_dir, key)

        if self.peng_mode != 'none':
            key = 'xgb_peng' if self.peng_mode == 'xgb' else 'nn_peng'
            self._peng_model = _get_cached_model(self.model_dir, key)

        if self.tenpai_mode != 'none':
            key = 'xgb_tenpai' if self.tenpai_mode == 'xgb' else 'nn_tenpai'
            self._tenpai_model = _get_cached_model(self.model_dir, key)

    # ------------------------------------------------------------------
    # Internal single-threaded prediction helpers
    # ------------------------------------------------------------------

    def _predict_disc(self, X):
        from algo.ml.route2_models import predict_nn, predict_xgb
        if self.disc_mode in ('xgb_reg', 'xgb_rank'):
            return predict_xgb(self._disc_model, X)
        model, mean, std, meta = self._disc_model
        return predict_nn(model, mean, std, X, clip_val=meta['clip_val'])

    def _predict_peng(self, X):
        from algo.ml.route2_models import predict_nn, predict_xgb
        if self.peng_mode == 'xgb':
            return predict_xgb(self._peng_model, X)
        model, mean, std, meta = self._peng_model
        return predict_nn(model, mean, std, X, clip_val=meta['clip_val'])

    def _predict_tenpai(self, X):
        from algo.ml.route2_models import predict_nn, predict_xgb
        if self.tenpai_mode == 'xgb':
            return predict_xgb(self._tenpai_model, X)
        model, mean, std, meta = self._tenpai_model
        return predict_nn(model, mean, std, X, clip_val=meta['clip_val'])

    # ------------------------------------------------------------------
    # Overridden decision hooks
    # ------------------------------------------------------------------

    def next(self):
        if self.disc_mode == 'none':
            return super().next()

        # Do not reuse V2ScoreDP's cached discard from choose_self_gang when reranker is active
        self._cached_next = None
        da = self.debug_discard_analysis()
        rec_tile = da['recommended_tile']
        if rec_tile is None:
            rec_tile = self.cur[-1]

        sel = _select_candidates_for_rerank(
            da,
            close_gap=self.close_gap,
            max_cands=self.max_cands,
            rerank_betaori=self.rerank_betaori,
        )
        if not sel:
            self._record_self_discard(rec_tile)
            return rec_tile

        import numpy as np
        from algo.ml.cf_data_gen import extract_discard_cand_features

        X = np.stack(
            [extract_discard_cand_features(self, da, c_row, rank_idx) for rank_idx, c_row in sel],
            axis=0,
        )
        preds = self._predict_disc(X)

        if self.disc_alpha >= 1.0 - 1e-9:
            scores = preds
        else:
            evs = np.array([float(c_row['ev_push']) for _, c_row in sel], dtype=np.float32)
            if self.disc_alpha <= 1e-9:
                scores = evs
            else:
                ev_rel = evs - float(np.mean(evs))
                if self.disc_mode == 'xgb_rank':
                    p_centered = preds - float(np.mean(preds))
                    p_std = float(np.std(p_centered))
                    ev_std = float(np.std(ev_rel))
                    p_scaled = (p_centered / p_std) * max(ev_std, 0.15) if p_std > 1e-6 else p_centered
                    scores = self.disc_alpha * p_scaled + (1.0 - self.disc_alpha) * ev_rel
                else:
                    scores = self.disc_alpha * preds + (1.0 - self.disc_alpha) * ev_rel

        best_k = int(np.argmax(scores))
        chosen_tile = int(sel[best_k][1]['tile'])
        if chosen_tile not in self.cur:
            chosen_tile = rec_tile
        self._record_self_discard(chosen_tile)
        return chosen_tile

    def respond_peng(self, tile_val, context=None):
        if self.peng_mode == 'none':
            return super().respond_peng(tile_val, context=context)

        self._flush_self_discard_safe()
        if (not self.enable_meld) or (not self._can_peng(tile_val)):
            return False

        from algo.ml.cf_data_gen import extract_peng_features

        pa = self.debug_peng_analysis(tile_val)
        x = extract_peng_features(self, tile_val, pa).reshape(1, -1)
        pred = float(self._predict_peng(x)[0])
        ev_diff = float(pa['ev_claim_net'] - pa['ev_pass_net'])
        score = self.peng_alpha * pred + (1.0 - self.peng_alpha) * ev_diff
        return bool(score > self.peng_thresh)

    def declare_tenpai(self, hand, context=None):
        if self.tenpai_mode == 'none':
            return super().declare_tenpai(hand, context=context)

        if not self.enable_smart_tenpai:
            return True

        from algo.ml.cf_data_gen import extract_tenpai_features

        ta = self.debug_tenpai_analysis(hand)
        # Hard safety guard: never lock a dead wait (0 live copies) unless draw_noten_penalty late
        if ta['live_copies'] <= 0:
            return bool(self.cfg.draw_noten_penalty and self.wall_rem <= 4)

        x = extract_tenpai_features(self, hand, ta).reshape(1, -1)
        pred = float(self._predict_tenpai(x)[0])
        ev_diff = float(ta['ev_lock_net'] - ta['ev_alt_net'])
        score = self.tenpai_alpha * pred + (1.0 - self.tenpai_alpha) * ev_diff
        return bool(score > self.tenpai_thresh)
