/**
 * 晋北麻将 · AI 对战与分析台 — Zero-dependency Vanilla JS Frontend
 * Strictly matches tile.py pyid encoding and backend JSON API contract.
 */
(() => {
  'use strict';

  /* ========================================================================
   * 1. Tile Definitions (EXACT tile.py pyid mapping)
   *    1..9:   一万..九万 (Wan)
   *    11..19: 一条..九条 (Tiao)
   *    21..29: 一筒..九筒 (Tong)
   *    31: 东, 32: 西, 33: 南, 34: 北, 35: 中, 36: 白, 37: 发
   * ======================================================================== */
  const CN_NUMS = ['', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

  const HONORS = {
    31: { char: '东', full: '东风', cls: 'suit-wind' },
    32: { char: '西', full: '西风', cls: 'suit-wind' },
    33: { char: '南', full: '南风', cls: 'suit-wind' },
    34: { char: '北', full: '北风', cls: 'suit-wind' },
    35: { char: '中', full: '红中', cls: 'suit-zhong' },
    36: { char: '白', full: '白板', cls: 'suit-bai' },
    37: { char: '发', full: '发财', cls: 'suit-fa' },
  };

  const OPPONENT_PRESETS = {
    v2dp: ['v2dp', 'v2dp', 'v2dp'],
    c2ply: ['c2ply', 'c2ply', 'c2ply'],
    farl: ['farl', 'farl', 'farl'],
    r1xgb: ['r1xgb', 'r1xgb', 'r1xgb'],
    r1nn: ['r1nn', 'r1nn', 'r1nn'],
    r2nn: ['r2nn', 'r2nn', 'r2nn'],
    r3e2e: ['r3e2e', 'r3e2e', 'r3e2e'],
    mixed_ml: ['c2ply', 'farl', 'v2dp'],
    v2greedy: ['v2greedy', 'v2greedy', 'v2greedy'],
    eval2plusv2: ['eval2plusv2', 'eval2plusv2', 'eval2plusv2'],
    eval2v2: ['eval2v2', 'eval2v2', 'eval2v2'],
    mixed: ['v2dp', 'v2greedy', 'eval2plusv2'],
  };

  const REL_LABEL = {
    self: '你',
    right: '下家',
    across: '对家',
    left: '上家',
  };

  const MELD_LABEL = {
    peng: '碰',
    daiminkan: '明杠',
    buhang: '补杠',
    ankan: '暗杠',
    gang: '杠',
  };

  /* ========================================================================
   * 2. Application State & DOM References
   * ======================================================================== */
  const ui = {
    state: null,
    debug: false,
    god: false,
    activeTab: 'coach',    // 'coach' | 'opponents' | 'trace'
    traceView: 'ai',       // 'ai' | 'events'
    busy: false,
    shownResultGameId: null,
  };

  const dom = {};

  function cacheDom() {
    dom.topbarMeta = document.getElementById('topbar-meta');
    dom.ruleSelect = document.getElementById('rule-select');
    dom.oppSelect = document.getElementById('opp-select');
    dom.seedInput = document.getElementById('seed-input');
    dom.btnNewGame = document.getElementById('btn-new-game');
    dom.btnAutoStep = document.getElementById('btn-auto-step');
    dom.toggleDebug = document.getElementById('toggle-debug');
    dom.toggleGod = document.getElementById('toggle-god');
    dom.godToggleWrap = document.getElementById('god-toggle-wrap');

    dom.seatAcross = document.getElementById('seat-across');
    dom.seatLeft = document.getElementById('seat-left');
    dom.seatRight = document.getElementById('seat-right');
    dom.riverAcross = document.getElementById('river-across');
    dom.riverLeft = document.getElementById('river-left');
    dom.riverRight = document.getElementById('river-right');
    dom.riverSelf = document.getElementById('river-self');

    dom.hubWall = document.getElementById('hub-wall');
    dom.wallCount = document.getElementById('wall-count');
    dom.hubTurnMeta = document.getElementById('hub-turn-meta');
    dom.hubRulesPills = document.getElementById('hub-rules-pills');
    dom.hubLastAction = document.getElementById('hub-last-action');
    dom.btnShowResult = document.getElementById('btn-show-result');

    dom.actionBar = document.getElementById('action-bar');
    dom.selfMeta = document.getElementById('self-meta');
    dom.selfWaitsStrip = document.getElementById('self-waits-strip');
    dom.selfMelds = document.getElementById('self-melds');
    dom.selfHand = document.getElementById('self-hand');

    dom.debugDrawer = document.getElementById('debug-drawer');
    dom.drawerTelemetry = document.getElementById('drawer-telemetry');
    dom.panelCoach = document.getElementById('panel-coach');
    dom.panelOpponents = document.getElementById('panel-opponents');
    dom.panelTrace = document.getElementById('panel-trace');

    dom.resultModal = document.getElementById('result-modal');
    dom.resultModalContent = document.getElementById('result-modal-content');
    dom.btnCloseResult = document.getElementById('btn-close-result');
    dom.btnModalNew = document.getElementById('btn-modal-new');
    dom.btnModalReplay = document.getElementById('btn-modal-replay');
    dom.btnModalInspect = document.getElementById('btn-modal-inspect');

    dom.toastContainer = document.getElementById('toast-container');
  }

  /* ========================================================================
   * 3. Formatting & Tile Helpers
   * ======================================================================== */
  function escapeHtml(str) {
    if (str == null) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function tileInfo(pyid) {
    if (pyid == null) {
      return { valid: false, full: '暗牌', short: '暗' };
    }
    const id = Number(pyid);
    if (id >= 1 && id <= 9) {
      return { valid: true, suit: 'wan', rank: id, rankCn: CN_NUMS[id], suitCn: '万', full: `${CN_NUMS[id]}万`, cls: 'suit-wan' };
    }
    if (id >= 11 && id <= 19) {
      const r = id - 10;
      return { valid: true, suit: 'tiao', rank: r, rankCn: CN_NUMS[r], suitCn: '条', full: `${CN_NUMS[r]}条`, cls: 'suit-tiao' };
    }
    if (id >= 21 && id <= 29) {
      const r = id - 20;
      return { valid: true, suit: 'tong', rank: r, rankCn: CN_NUMS[r], suitCn: '筒', full: `${CN_NUMS[r]}筒`, cls: 'suit-tong' };
    }
    if (HONORS[id]) {
      return { valid: true, suit: 'honor', ...HONORS[id] };
    }
    return { valid: false, full: `#${id}`, short: '?' };
  }

  function tileName(pyid) {
    return tileInfo(pyid).full;
  }

  /**
   * Render a crisp 3D Mahjong tile HTML string.
   * @param {number|null} pyid
   * @param {object} opts - { size: 'lg'|'md'|'sm'|'xs', hidden?: boolean, extraClass?: string, title?: string }
   */
  function renderTileHtml(pyid, opts = {}) {
    const size = opts.size || 'sm';
    const extra = opts.extraClass ? ` ${opts.extraClass}` : '';
    const isHidden = Boolean(opts.hidden) || pyid == null;

    if (isHidden) {
      const tip = escapeHtml(opts.title || '暗牌');
      return `<span class="mj-tile tile-${size} tile-back${extra}" title="${tip}" aria-label="${tip}"></span>`;
    }

    const info = tileInfo(pyid);
    const tip = escapeHtml(opts.title || info.full);
    if (!info.valid) {
      return `<span class="mj-tile tile-${size}${extra}" title="${tip}"><span class="tile-honor">?</span></span>`;
    }

    if (info.suit === 'honor') {
      if (Number(pyid) === 36) {
        return `<span class="mj-tile tile-${size} ${info.cls}${extra}" title="${tip}" aria-label="${tip}"><span class="bai-frame">白</span></span>`;
      }
      return `<span class="mj-tile tile-${size} ${info.cls}${extra}" title="${tip}" aria-label="${tip}"><span class="tile-honor">${info.char}</span></span>`;
    }

    return (
      `<span class="mj-tile tile-${size} ${info.cls}${extra}" title="${tip}" aria-label="${tip}">` +
      `<span class="tile-corner">${info.rank}</span>` +
      `<span class="tile-rank">${info.rankCn}</span>` +
      `<span class="tile-suit">${info.suitCn}</span>` +
      `</span>`
    );
  }

  function renderMeldHtml(meld, tileSize = 'sm') {
    const type = meld.type || 'peng';
    const label = MELD_LABEL[type] || type;
    const tile = meld.tile;
    const hidden = Boolean(meld.hidden) || tile == null;
    let tilesHtml = '';

    if (type === 'peng') {
      const tip = `${label} ${tileName(tile)}`;
      tilesHtml = [0, 1, 2].map(() => renderTileHtml(tile, { size: tileSize, title: tip })).join('');
    } else if (type === 'ankan') {
      if (hidden) {
        tilesHtml = [0, 1, 2, 3].map(() => renderTileHtml(null, { size: tileSize, hidden: true, title: '暗杠 (未公开)' })).join('');
      } else {
        const tip = `暗杠 ${tileName(tile)}`;
        tilesHtml = [
          renderTileHtml(null, { size: tileSize, hidden: true, title: tip }),
          renderTileHtml(tile, { size: tileSize, title: tip }),
          renderTileHtml(tile, { size: tileSize, title: tip }),
          renderTileHtml(null, { size: tileSize, hidden: true, title: tip }),
        ].join('');
      }
    } else {
      const tip = `${label} ${tileName(tile)}`;
      tilesHtml = [0, 1, 2, 3].map(() => renderTileHtml(tile, { size: tileSize, title: tip })).join('');
    }

    return `<span class="meld-group" title="${escapeHtml(label)}"><span class="meld-group-label">${escapeHtml(label)}</span>${tilesHtml}</span>`;
  }

  function fmtSigned(val, digits = 2) {
    if (val == null || Number.isNaN(Number(val))) return '--';
    const n = Number(val);
    const s = n.toFixed(digits);
    return n > 0 ? `+${s}` : s;
  }

  function fmtIntSigned(val) {
    if (val == null || Number.isNaN(Number(val))) return '0';
    const n = Math.round(Number(val));
    return n > 0 ? `+${n}` : `${n}`;
  }

  function fmtPct(val, digits = 1) {
    if (val == null || Number.isNaN(Number(val))) return '--';
    return `${(Number(val) * 100).toFixed(digits)}%`;
  }

  function fmtShanten(n) {
    if (n == null) return '--';
    if (n < 0) return '和牌';
    if (n === 0) return '听牌';
    return `${n}向听`;
  }

  function evClass(val) {
    if (val == null) return 'ev-zero';
    const n = Number(val);
    if (n > 0.015) return 'ev-pos';
    if (n < -0.015) return 'ev-neg';
    return 'ev-zero';
  }

  function ronClass(p) {
    const n = Number(p || 0);
    if (n <= 0.0001) return 'ron-safe';
    if (n < 0.05) return 'ron-low';
    if (n < 0.12) return 'ron-med';
    return 'ron-high';
  }

  function showToast(msg, isError = false) {
    const el = document.createElement('div');
    el.className = `toast${isError ? ' error' : ''}`;
    el.textContent = msg;
    dom.toastContainer.appendChild(el);
    setTimeout(() => {
      el.style.opacity = '0';
      el.style.transition = 'opacity 0.25s ease';
      setTimeout(() => el.remove(), 260);
    }, isError ? 3400 : 2000);
  }

  /* ========================================================================
   * 4. Backend API Client
   * ======================================================================== */
  function setBusy(flag) {
    ui.busy = flag;
    dom.btnNewGame.disabled = flag;
    dom.btnAutoStep.disabled = flag || Boolean(ui.state && ui.state.done);
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, {
      headers: { 'Content-Type': 'application/json' },
      ...options,
    });
    const text = await resp.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch (_err) {
      throw new Error(`服务端返回非 JSON (HTTP ${resp.status})`);
    }
    if (!resp.ok) {
      const errMsg = (data && (data.error || data.detail || data.message)) || `请求失败 (HTTP ${resp.status})`;
      throw new Error(errMsg);
    }
    return data;
  }

  async function fetchState() {
    if (ui.busy) return;
    setBusy(true);
    try {
      const qs = `debug=${ui.debug ? 1 : 0}&god=${(ui.debug && ui.god) ? 1 : 0}`;
      const data = await apiFetch(`/api/state?${qs}`, { method: 'GET' });
      if (data && Array.isArray(data.players) && data.players.length > 0) {
        applyState(data);
      } else {
        setBusy(false);
        await startNewGame({ useInputSeed: false });
        return;
      }
    } catch (err) {
      showToast(`获取状态失败：${err.message}`, true);
    } finally {
      setBusy(false);
    }
  }

  async function startNewGame(opts = {}) {
    if (ui.busy) return;
    const rules = dom.ruleSelect.value || 'jinbei_v2';
    const oppPreset = dom.oppSelect.value || 'v2dp';
    const opponents = OPPONENT_PRESETS[oppPreset] || OPPONENT_PRESETS.v2dp;

    let seed = null;
    if (opts.overrideSeed !== undefined) {
      seed = opts.overrideSeed;
    } else if (opts.useInputSeed !== false) {
      const raw = dom.seedInput.value.trim();
      if (raw !== '') {
        const parsed = parseInt(raw, 10);
        if (Number.isNaN(parsed)) {
          showToast('种子请输入整数，或留空使用随机种子', true);
          return;
        }
        seed = parsed;
      }
    }

    setBusy(true);
    try {
      closeResultModal();
      const payload = {
        rules,
        opponents,
        seed,
        human_seat: 0,
        debug: ui.debug,
        god: ui.debug && ui.god,
      };
      const data = await apiFetch('/api/new_game', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      ui.shownResultGameId = null;
      applyState(data);
      showToast(`新局开始 · Seed #${data.seed}`);
    } catch (err) {
      showToast(`开局失败：${err.message}`, true);
    } finally {
      setBusy(false);
    }
  }

  async function sendAction(actionPayload) {
    if (ui.busy) return;
    if (ui.state && ui.state.done) return;
    setBusy(true);
    try {
      const body = {
        ...actionPayload,
        debug: ui.debug,
        god: ui.debug && ui.god,
      };
      const data = await apiFetch('/api/action', {
        method: 'POST',
        body: JSON.stringify(body),
      });
      applyState(data);
    } catch (err) {
      showToast(`操作失败：${err.message}`, true);
    } finally {
      setBusy(false);
    }
  }

  function applyState(state) {
    ui.state = state;
    if (state.rules && dom.ruleSelect.querySelector(`option[value="${state.rules}"]`)) {
      dom.ruleSelect.value = state.rules;
    }
    renderAll();

    if (state.done && state.result && ui.shownResultGameId !== state.game_id) {
      ui.shownResultGameId = state.game_id;
      openResultModal();
    }
  }

  /* ========================================================================
   * 5. Master Render Orchestrator
   * ======================================================================== */
  function renderAll() {
    const s = ui.state;
    syncToggleUI();
    if (!s) return;

    dom.btnAutoStep.disabled = ui.busy || Boolean(s.done);

    const ruleName = (s.rules_meta && s.rules_meta.name) || s.rules || '';
    const draws = s.n_draws != null ? s.n_draws : 0;
    const jun = Math.max(1, Math.ceil(draws / 4));
    dom.topbarMeta.textContent = `${ruleName} · Seed #${s.seed ?? '-'} · 第 ${jun} 巡`;

    renderCenterHub(s);
    renderSeatsAndRivers(s);
    renderSelfDock(s);
    renderDebugDrawer(s);
    if (s.done && s.result) {
      renderResultModalContent(s);
    }
  }

  function syncToggleUI() {
    dom.toggleDebug.checked = ui.debug;
    dom.toggleGod.checked = ui.debug && ui.god;
    dom.godToggleWrap.classList.toggle('hidden', !ui.debug);
    dom.debugDrawer.classList.toggle('is-open', ui.debug);
    dom.debugDrawer.setAttribute('aria-hidden', ui.debug ? 'false' : 'true');
  }

  /* ========================================================================
   * 6. Center Hub & Rules Display
   * ======================================================================== */
  function getPlayerByRel(state, rel) {
    return (state.players || []).find((p) => p.rel === rel) || null;
  }

  function getPlayerBySeat(state, seat) {
    return (state.players || []).find((p) => p.seat === seat) || null;
  }

  function renderCenterHub(s) {
    const wallRem = s.wall_remaining != null ? s.wall_remaining : '--';
    dom.wallCount.textContent = String(wallRem);
    dom.hubWall.classList.toggle('wall-low', typeof wallRem === 'number' && wallRem <= 16);
    const draws = s.n_draws != null ? s.n_draws : 0;
    const jun = Math.max(1, Math.ceil(draws / 4));
    dom.hubTurnMeta.textContent = `第 ${jun} 巡 (已摸${draws}) · Seed #${s.seed ?? '-'}`;

    // Determine active turn relative position
    let activeRel = null;
    if (!s.done) {
      if (s.pending && s.pending.kind) {
        activeRel = 'self';
      } else if (s.last_action && s.last_action.seat != null) {
        const p = getPlayerBySeat(s, s.last_action.seat);
        activeRel = p ? p.rel : null;
      }
    }
    document.querySelectorAll('.compass-dir').forEach((el) => {
      el.classList.toggle('is-turn', el.dataset.rel === activeRel);
    });

    // Rule summary pills
    const rm = s.rules_meta || {};
    const pills = [];
    if (rm.mandatory_tenpai) {
      pills.push('必报听');
    } else if (rm.tenpai_win_mult && rm.tenpai_win_mult > 1) {
      pills.push(`报听×${rm.tenpai_win_mult}`);
    } else {
      pills.push('自由和牌');
    }
    if (rm.yibaosan_enabled) pills.push('一包三');
    if (rm.ankan_score_each) pills.push(`暗杠+${rm.ankan_score_each * 3}`);
    if (rm.buhang_score_each) pills.push(`补杠+${rm.buhang_score_each * 3}`);
    if (rm.daiminkan_score) pills.push(`点杠+${rm.daiminkan_score}`);
    if (rm.wall_size) pills.push(`${rm.wall_size}张`);

    dom.hubRulesPills.innerHTML = pills.map((t) => `<span class="rule-pill">${escapeHtml(t)}</span>`).join('');

    // Last action banner
    if (s.done && s.result) {
      const r = s.result;
      if (r.win_type === 'draw') {
        dom.hubLastAction.innerHTML = `<span>本局流局荒庄</span>`;
      } else {
        const verb = r.win_type === 'self' ? '自摸' : '荣和';
        const tilePart = r.win_tile != null ? renderTileHtml(r.win_tile, { size: 'xs' }) : '';
        dom.hubLastAction.innerHTML = `<span>${escapeHtml(r.winner_name)} ${verb}</span>${tilePart}`;
      }
    } else if (s.last_action && s.last_action.action) {
      const la = s.last_action;
      const p = getPlayerBySeat(s, la.seat);
      const relStr = p ? (REL_LABEL[p.rel] || p.name) : (la.player || '');
      const tilePart = la.tile != null ? renderTileHtml(la.tile, { size: 'xs' }) : '';
      dom.hubLastAction.innerHTML =
        `<span><strong>${escapeHtml(relStr)}</strong> ${escapeHtml(la.action)}</span>${tilePart}`;
    } else {
      dom.hubLastAction.innerHTML = `<span>轮到你出牌</span>`;
    }

    dom.btnShowResult.classList.toggle('hidden', !(s.done && s.result));
  }

  /* ========================================================================
   * 7. Opponent Seats & 4 Discard Rivers
   * ======================================================================== */
  function findLatestDiscardMarker(s) {
    if (!s.last_action || s.last_action.seat == null) return null;
    const act = String(s.last_action.action || '').toLowerCase();
    if (!act.includes('discard') && !act.includes('打') && !act.includes('出') && !act.includes('切')) {
      return null;
    }
    const p = getPlayerBySeat(s, s.last_action.seat);
    if (!p || !Array.isArray(p.discards) || p.discards.length === 0) return null;
    const lastIdx = p.discards.length - 1;
    if (s.last_action.tile == null || p.discards[lastIdx].tile === s.last_action.tile) {
      return { seat: p.seat, index: lastIdx };
    }
    return null;
  }

  function renderSeatsAndRivers(s) {
    const showFaceUp = Boolean(s.done || (s.debug && s.debug.god_view));
    const latestDiscard = findLatestDiscardMarker(s);
    const activeSeat = (!s.done && s.last_action) ? s.last_action.seat : null;

    ['across', 'left', 'right'].forEach((rel) => {
      const player = getPlayerByRel(s, rel);
      const seatEl = rel === 'across' ? dom.seatAcross : (rel === 'left' ? dom.seatLeft : dom.seatRight);
      const riverEl = rel === 'across' ? dom.riverAcross : (rel === 'left' ? dom.riverLeft : dom.riverRight);

      seatEl.innerHTML = player ? renderOpponentSeatHtml(player, showFaceUp, activeSeat === player.seat) : '';
      riverEl.innerHTML = player ? renderRiverHtml(player, latestDiscard) : '';
    });

    const selfPlayer = getPlayerByRel(s, 'self');
    dom.riverSelf.innerHTML = selfPlayer ? renderRiverHtml(selfPlayer, latestDiscard) : '';
  }

  function renderOpponentSeatHtml(p, showFaceUp, isActive) {
    const relTag = REL_LABEL[p.rel] || `Seat ${p.seat}`;
    const gangScore = Number(p.gang_score || 0);
    const gangCls = gangScore > 0 ? 'pos' : (gangScore < 0 ? 'neg' : '');
    const cardClasses = [
      'seat-card',
      isActive ? 'is-active-turn' : '',
      p.locked ? 'is-locked' : '',
    ].filter(Boolean).join(' ');

    // Opponent Hand Tiles
    const tileSize = p.rel === 'across' ? 'sm' : 'xs';
    let handHtml = '';
    if (showFaceUp && Array.isArray(p.hand) && p.hand.length > 0) {
      const sorted = [...p.hand].sort((a, b) => a - b);
      handHtml = sorted.map((t) => renderTileHtml(t, { size: tileSize })).join('');
    } else {
      const count = p.hand_count != null ? p.hand_count : (Array.isArray(p.hand) ? p.hand.length : 0);
      handHtml = Array.from({ length: count }, () =>
        renderTileHtml(null, { size: tileSize, hidden: true, title: `${p.name} 手牌 (${count}张)` })
      ).join('');
    }

    // Open Melds
    const meldsHtml = Array.isArray(p.melds) && p.melds.length > 0
      ? `<div class="opp-melds-row">${p.melds.map((m) => renderMeldHtml(m, 'xs')).join('')}</div>`
      : '';

    // Real Waits (God View or Game Over)
    let waitsHtml = '';
    if (showFaceUp && Array.isArray(p.real_waits) && p.real_waits.length > 0) {
      waitsHtml =
        `<div class="opp-waits-line">` +
        `<span class="opp-waits-label">听牌</span>` +
        p.real_waits.map((t) => renderTileHtml(t, { size: 'xs', extraClass: 'tile-win-highlight' })).join('') +
        `</div>`;
    }

    return (
      `<div class="${cardClasses}">` +
        `<div class="seat-header">` +
          `<span class="seat-rel-tag">${escapeHtml(relTag)}</span>` +
          `<span class="seat-name" title="${escapeHtml(p.name)}">${escapeHtml(p.name)}</span>` +
          `<span class="ai-badge">${escapeHtml(p.kind || 'AI')}</span>` +
          (p.locked ? `<span class="locked-badge">已报听 🔒</span>` : '') +
          `<span class="gang-pill ${gangCls}" title="当前杠分">杠 ${fmtIntSigned(gangScore)}</span>` +
        `</div>` +
        `<div class="opp-tiles-row">${handHtml}</div>` +
        meldsHtml +
        waitsHtml +
      `</div>`
    );
  }

  function renderRiverHtml(p, latestDiscard) {
    const discards = Array.isArray(p.discards) ? p.discards : [];
    if (discards.length === 0) {
      return `<span class="river-empty-hint">${escapeHtml(REL_LABEL[p.rel] || '')}牌河</span>`;
    }
    return discards.map((d, idx) => {
      const classes = [];
      if (d.is_decl) classes.push('discard-decl');
      if (d.claimed) classes.push('discard-claimed');
      if (d.locked) classes.push('discard-locked');
      if (latestDiscard && latestDiscard.seat === p.seat && latestDiscard.index === idx) {
        classes.push('discard-latest');
      }
      const notes = [tileName(d.tile)];
      if (d.is_decl) notes.push('报听宣言牌');
      if (d.locked) notes.push('报听后模切');
      if (d.claimed) notes.push('已被鸣牌');
      return renderTileHtml(d.tile, {
        size: 'sm',
        extraClass: classes.join(' '),
        title: notes.join(' · '),
      });
    }).join('');
  }

  /* ========================================================================
   * 8. Self Dock: Contextual Action Bar, Status, Melds & Interactive Hand
   * ======================================================================== */
  function renderSelfDock(s) {
    const self = getPlayerByRel(s, 'self') || getPlayerBySeat(s, s.human_seat || 0);
    if (!self) return;

    renderActionBar(s, self);
    renderSelfHeader(s, self);
    renderSelfHand(s, self);
  }

  function renderSelfHeader(s, self) {
    const gangScore = Number(self.gang_score || 0);
    const gangCls = gangScore > 0 ? 'pos' : (gangScore < 0 ? 'neg' : '');
    const phaseText = getPhaseStatusText(s);

    dom.selfMeta.innerHTML =
      `<span class="seat-rel-tag">你 · Seat ${self.seat}</span>` +
      `<span class="seat-name">${escapeHtml(self.name || '玩家')}</span>` +
      (self.locked ? `<span class="locked-badge">已报听 🔒</span>` : '') +
      `<span class="gang-pill ${gangCls}">杠分 ${fmtIntSigned(gangScore)}</span>` +
      `<span class="tele-pill">${escapeHtml(phaseText)}</span>`;

    // Show your active waits when locked or tenpai
    const waits = (Array.isArray(self.real_waits) && self.real_waits.length > 0)
      ? self.real_waits
      : (s.pending && Array.isArray(s.pending.legal_waits) && s.pending.legal_waits.length > 0 ? s.pending.legal_waits : []);

    if (waits.length > 0 && (self.locked || (s.pending && s.pending.kind === 'tenpai'))) {
      dom.selfWaitsStrip.classList.remove('hidden');
      dom.selfWaitsStrip.innerHTML =
        `<span class="opp-waits-label">听牌 (${waits.length}门)</span>` +
        waits.map((t) => renderTileHtml(t, { size: 'xs' })).join('');
    } else {
      dom.selfWaitsStrip.classList.add('hidden');
      dom.selfWaitsStrip.innerHTML = '';
    }

    // Open melds
    const melds = Array.isArray(self.melds) ? self.melds : [];
    dom.selfMelds.innerHTML = melds.map((m) => renderMeldHtml(m, 'sm')).join('');
  }

  function getPhaseStatusText(s) {
    if (s.done) return '本局已结束';
    const kind = s.pending && s.pending.kind;
    if (kind === 'discard') return '轮到你出牌 (单击打牌)';
    if (kind === 'tenpai') return '可选择报听';
    if (kind === 'claim_hu') return '可以荣和！';
    if (kind === 'claim_gang') return '可以点杠';
    if (kind === 'claim_peng') return '可以碰牌';
    return '等待推进';
  }

  function renderActionBar(s, _self) {
    if (s.done || !s.pending || !s.pending.kind) {
      dom.actionBar.classList.add('hidden');
      dom.actionBar.innerHTML = '';
      return;
    }

    const p = s.pending;
    const coach = (s.debug && s.debug.coach) || null;
    let promptHtml = '';
    let buttonsHtml = '';

    if (p.kind === 'discard') {
      const selfGangs = Array.isArray(p.self_gangs) ? p.self_gangs : [];
      if (selfGangs.length === 0) {
        dom.actionBar.classList.add('hidden');
        dom.actionBar.innerHTML = '';
        return;
      }
      const gangAnalyses = (coach && Array.isArray(coach.self_gang_analysis)) ? coach.self_gang_analysis : [];
      promptHtml = `<span class="action-bar-prompt">⚡ 可开杠（或直接点击手牌出牌）</span>`;
      buttonsHtml = selfGangs.map((g) => {
        const label = g.type === 'ankan' ? '暗杠' : '补杠';
        const ana = gangAnalyses.find((a) => a.type === g.type && a.tile === g.tile);
        const recBadge = (ui.debug && ana && ana.recommended) ? `<span class="btn-rec-tag">★推荐</span>` : '';
        return (
          `<button class="btn btn-gold" type="button" data-act="${escapeHtml(g.type)}" data-tile="${g.tile}">` +
          `${renderTileHtml(g.tile, { size: 'xs' })} ${label} ${escapeHtml(tileName(g.tile))} ${recBadge}` +
          `</button>`
        );
      }).join('');
    } else if (p.kind === 'tenpai') {
      const waits = Array.isArray(p.legal_waits) ? p.legal_waits : [];
      const waitsTiles = waits.map((t) => renderTileHtml(t, { size: 'sm' })).join('');
      const tpAna = coach && coach.tenpai_analysis;
      const recYes = ui.debug && tpAna && tpAna.recommended_declare === true;
      const recNo = ui.debug && tpAna && tpAna.recommended_declare === false;

      promptHtml =
        `<span class="action-bar-prompt">🔔 可以报听！听牌：</span>` +
        `<span class="action-bar-waits">${waitsTiles || '<span class="text-muted">无</span>'}</span>`;
      buttonsHtml =
        `<button class="btn btn-gold" type="button" data-act="tenpai" data-declare="true">` +
        `报听 (锁牌) ${recYes ? '<span class="btn-rec-tag">★推荐</span>' : ''}</button>` +
        `<button class="btn btn-secondary" type="button" data-act="tenpai" data-declare="false">` +
        `暂不报听 ${recNo ? '<span class="btn-rec-tag">★推荐</span>' : ''}</button>`;
    } else if (p.kind === 'claim_hu') {
      const fromP = getPlayerBySeat(s, p.from_seat);
      const fromName = fromP ? `${REL_LABEL[fromP.rel]} (${fromP.name})` : '对手';
      promptHtml =
        `<span class="action-bar-prompt">🔥 ${escapeHtml(fromName)} 打出</span>` +
        renderTileHtml(p.tile, { size: 'md', extraClass: 'tile-win-highlight' }) +
        `<span class="action-bar-prompt">可荣和！</span>`;
      buttonsHtml =
        `<button class="btn btn-danger" type="button" data-act="claim" data-decision="hu">胡牌！</button>` +
        `<button class="btn btn-ghost" type="button" data-act="claim" data-decision="pass">过</button>`;
    } else if (p.kind === 'claim_gang' || p.kind === 'claim_peng') {
      const isGang = p.kind === 'claim_gang';
      const decision = isGang ? 'gang' : 'peng';
      const verb = isGang ? '点杠' : '碰';
      const fromP = getPlayerBySeat(s, p.from_seat);
      const fromName = fromP ? `${REL_LABEL[fromP.rel]} (${fromP.name})` : '对手';
      const cAna = coach && coach.claim_analysis;
      const recClaim = ui.debug && cAna && cAna.recommended === true;
      const recPass = ui.debug && cAna && cAna.recommended === false;

      promptHtml =
        `<span class="action-bar-prompt">${escapeHtml(fromName)} 打出</span>` +
        renderTileHtml(p.tile, { size: 'md' }) +
        `<span class="action-bar-prompt">是否${verb}？</span>`;
      buttonsHtml =
        `<button class="btn btn-gold" type="button" data-act="claim" data-decision="${decision}">` +
        `${verb} ${recClaim ? '<span class="btn-rec-tag">★推荐</span>' : ''}</button>` +
        `<button class="btn btn-secondary" type="button" data-act="claim" data-decision="pass">` +
        `过 ${recPass ? '<span class="btn-rec-tag">★推荐</span>' : ''}</button>`;
    }

    dom.actionBar.innerHTML = `${promptHtml}<div class="action-bar-buttons">${buttonsHtml}</div>`;
    dom.actionBar.classList.remove('hidden');
  }

  function renderSelfHand(s, self) {
    const rawHand = Array.isArray(self.hand) ? [...self.hand] : [];
    const drawn = self.drawn != null ? self.drawn : (s.pending && s.pending.drawn != null ? s.pending.drawn : null);

    // Separate at most ONE copy of `drawn` to place on the right with a visual gap
    let mainTiles = [];
    let drawnTile = null;
    if (drawn != null && rawHand.length % 3 === 2) {
      const idx = rawHand.lastIndexOf(drawn);
      if (idx !== -1) {
        rawHand.splice(idx, 1);
        drawnTile = drawn;
      }
      mainTiles = rawHand.sort((a, b) => a - b);
    } else if (drawn != null && rawHand.length % 3 === 1) {
      mainTiles = rawHand.sort((a, b) => a - b);
      drawnTile = drawn;
    } else {
      mainTiles = rawHand.sort((a, b) => a - b);
    }

    const canDiscard = !s.done && s.pending && s.pending.kind === 'discard';
    const coach = (ui.debug && s.debug && s.debug.coach) ? s.debug.coach : null;

    // Build debug lookup maps for tile micro-badges
    const candMap = new Map();
    if (coach && Array.isArray(coach.discard_candidates)) {
      coach.discard_candidates.forEach((c) => {
        if (!candMap.has(c.tile)) candMap.set(c.tile, c);
      });
    }

    // Intersection of post_lock_safe_tiles across all locked opponents
    let universalSafeSet = null;
    if (coach && Array.isArray(coach.opponents)) {
      const lockedOpps = coach.opponents.filter((o) => o.locked);
      if (lockedOpps.length > 0) {
        lockedOpps.forEach((o) => {
          const sSet = new Set(o.post_lock_safe_tiles || []);
          if (universalSafeSet === null) {
            universalSafeSet = sSet;
          } else {
            universalSafeSet = new Set([...universalSafeSet].filter((t) => sSet.has(t)));
          }
        });
      }
    }

    const renderSlot = (tile, isDrawnSlot) => {
      const lockedDim = canDiscard && self.locked && drawnTile != null && !isDrawnSlot;
      const playable = canDiscard && !lockedDim;
      const cand = candMap.get(tile) || null;

      let topBadgeHtml = '';
      let botBadgeHtml = '';
      let isRecSlot = false;

      if (ui.debug && cand) {
        const tags = Array.isArray(cand.tags) ? cand.tags : [];
        const isRec = Boolean(cand.is_recommended);
        const isSafe = tags.includes('绝对安牌') || (universalSafeSet != null && universalSafeSet.has(tile));
        const isDanger = Number(cand.p_ron || 0) >= 0.12;
        isRecSlot = isRec;

        const topParts = [];
        if (isRec) topParts.push(`<span class="mb-star" title="AI 首选推荐">★</span>`);
        if (isSafe) topParts.push(`<span class="mb-safe" title="报听后绝对安牌">安</span>`);
        if (isDanger) topParts.push(`<span class="mb-danger" title="高放铳风险 (${fmtPct(cand.p_ron, 0)})"></span>`);
        topBadgeHtml = `<div class="tile-badge-top">${topParts.join('')}</div>`;

        const evVal = cand.ev_push;
        const evCls = evVal > 0.015 ? 'pos' : (evVal < -0.015 ? 'neg' : 'zero');
        const ronPart = Number(cand.p_ron || 0) > 0.005
          ? `<span class="mb-ron${Number(cand.p_ron) >= 0.12 ? ' high' : ''}">${fmtPct(cand.p_ron, 0)}</span>`
          : '';
        botBadgeHtml =
          `<div class="tile-badge-bot">` +
          `<span class="mb-ev ${evCls}">${fmtSigned(evVal, 2)}</span>${ronPart}` +
          `</div>`;
      } else if (ui.debug) {
        topBadgeHtml = `<div class="tile-badge-top"></div>`;
        botBadgeHtml = `<div class="tile-badge-bot"></div>`;
      }

      const slotClasses = [
        'hand-slot',
        isDrawnSlot ? 'is-drawn-gap' : '',
        playable ? 'is-playable' : '',
        lockedDim ? 'is-locked-dim' : '',
        isRecSlot ? 'is-recommended-slot' : '',
      ].filter(Boolean).join(' ');

      let tip = tileName(tile);
      if (playable) tip += ' · 点击打出';
      if (lockedDim) tip += ' · 已报听锁牌';
      if (cand) {
        tip += ` | EV=${fmtSigned(cand.ev_push, 3)} P_win=${fmtPct(cand.p_win)} P_ron=${fmtPct(cand.p_ron)}`;
      }

      return (
        `<div class="${slotClasses}" data-tile="${tile}" data-playable="${playable ? '1' : '0'}" title="${escapeHtml(tip)}">` +
          topBadgeHtml +
          renderTileHtml(tile, { size: 'lg', title: tip }) +
          botBadgeHtml +
        `</div>`
      );
    };

    let html = mainTiles.map((t) => renderSlot(t, false)).join('');
    if (drawnTile != null) {
      html += renderSlot(drawnTile, true);
    }
    dom.selfHand.innerHTML = html;
  }

  /* ========================================================================
   * 9. Developer Debug Inspector Drawer (3 Tabs)
   * ======================================================================== */
  function renderDebugDrawer(s) {
    if (!ui.debug) return;

    const dbg = s.debug;
    const coach = dbg && dbg.coach;

    // Telemetry strip in drawer header
    const tele = [];
    if (coach && coach.wall_rem_tracked != null) {
      tele.push(`<span class="tele-pill">追踪余牌 ${coach.wall_rem_tracked}</span>`);
    }
    if (coach && coach.opp_hidden_ankans) {
      tele.push(`<span class="tele-pill">暗杠 ${coach.opp_hidden_ankans}</span>`);
    }
    if (dbg && dbg.god_view) {
      tele.push(`<span class="tele-pill god">👁 GOD</span>`);
    }
    dom.drawerTelemetry.innerHTML = tele.join('');

    renderTabCoach(s, coach);
    renderTabOpponents(s, dbg, coach);
    renderTabTrace(s, dbg);
  }

  /* --- Tab 1: 🎯 决策剖析 --- */
  function renderTabCoach(s, coach) {
    if (!coach) {
      dom.panelCoach.innerHTML = `<div class="empty-state">当前无分析数据（请确认调试模式已开启）</div>`;
      return;
    }

    const parts = [];

    // 1) Top Summary Card: Mode, Recommendation, Threat & 4-Branch Shanten
    const mode = String(coach.mode || '').toUpperCase();
    const modePill = mode === 'PUSH'
      ? `<span class="mode-pill push">⚔️ 进攻 PUSH</span>`
      : (mode === 'BETAORI'
        ? `<span class="mode-pill betaori">🛡 全弃和 BETAORI</span>`
        : `<span class="mode-pill neutral">${escapeHtml(mode || 'IDLE')}</span>`);

    const rec = coach.recommended_action;
    let recHtml = '';
    if (rec && rec.label) {
      const recTile = rec.tile != null ? renderTileHtml(rec.tile, { size: 'xs' }) : '';
      const canApply = !s.done && s.pending && s.pending.kind;
      recHtml =
        `<div class="rec-row">` +
          `<div class="rec-info">` +
            recTile +
            `<span class="rec-label">★ 推荐：${escapeHtml(rec.label)}</span>` +
          `</div>` +
          (canApply ? `<button class="btn btn-gold btn-sm" type="button" id="btn-apply-rec">采纳推荐</button>` : '') +
        `</div>`;
    }

    const threat = coach.threat || {};
    const bestPush = coach.best_push_ev;
    const thresh = coach.betaori_threshold;

    // 4-Branch Shanten Pills
    const sh = coach.hand_shanten || {};
    const branches = [
      { key: 'general', label: '一般', val: sh.general },
      { key: 'seven_pairs', label: '七对', val: sh.seven_pairs },
      { key: 'toitoi', label: '碰碰', val: sh.toitoi },
      { key: 'chinitsu', label: sh.chinitsu_suit ? `清一色(${sh.chinitsu_suit})` : '清一色', val: sh.chinitsu },
    ].filter((b) => b.val != null && Number(b.val) < 90);

    const minSh = branches.length > 0 ? Math.min(...branches.map((b) => Number(b.val))) : null;
    const shantenHtml = branches.map((b) => {
      const isBest = minSh != null && Number(b.val) === minSh;
      return `<span class="shanten-pill${isBest ? ' best' : ''}">${escapeHtml(b.label)}: ${escapeHtml(fmtShanten(b.val))}</span>`;
    }).join('');

    parts.push(
      `<div class="dbg-card">` +
        `<div class="dbg-card-head">` +
          `<span class="dbg-card-title">局势评估 (${escapeHtml(coach.decision_kind || 'idle')})</span>` +
          modePill +
        `</div>` +
        recHtml +
        `<div class="stat-grid-3">` +
          `<div class="stat-box">` +
            `<span class="stat-k">Best Push / 阈值</span>` +
            `<span class="stat-v ${evClass(bestPush)}">${fmtSigned(bestPush, 3)} <small style="color:var(--text-dim)">/ ${thresh != null ? Number(thresh).toFixed(2) : '--'}</small></span>` +
          `</div>` +
          `<div class="stat-box">` +
            `<span class="stat-k">总听牌威胁 ΣP_tp</span>` +
            `<span class="stat-v ${Number(threat.total_p_tp || 0) >= 0.8 ? 'warn' : ''}">${threat.total_p_tp != null ? Number(threat.total_p_tp).toFixed(2) : '--'}</span>` +
          `</div>` +
          `<div class="stat-box">` +
            `<span class="stat-k">推牌失分 / 锁番和</span>` +
            `<span class="stat-v">${threat.weighted_push_cost != null ? Number(threat.weighted_push_cost).toFixed(2) : '--'} <small style="color:var(--text-dim)">/ ${threat.locked_avg_f_sum != null ? Number(threat.locked_avg_f_sum).toFixed(2) : '--'}</small></span>` +
          `</div>` +
        `</div>` +
        (shantenHtml ? `<div class="shanten-row">${shantenHtml}</div>` : '') +
      `</div>`
    );

    // 2) Tenpai Analysis Callout
    if (coach.tenpai_analysis) {
      const ta = coach.tenpai_analysis;
      const waits = Array.isArray(ta.waits) ? ta.waits : [];
      const waitsHtml = waits.map((w) =>
        `<span class="wait-item">` +
          renderTileHtml(w.tile, { size: 'xs' }) +
          `<span>余${w.live}${w.mult > 1 ? ` ×${w.mult}` : ''}</span>` +
        `</span>`
      ).join('');

      parts.push(
        `<div class="dbg-card callout-gold">` +
          `<div class="dbg-card-head">` +
            `<span class="dbg-card-title">🔔 报听期望对比</span>` +
            `<span class="tele-pill">总进张 ${ta.live_copies ?? '--'} 张</span>` +
          `</div>` +
          `<div class="compare-grid">` +
            `<div class="compare-box${ta.recommended_declare ? ' is-win' : ''}">` +
              `<span class="compare-title"><span>报听锁牌</span>${ta.recommended_declare ? '<span>★</span>' : ''}</span>` +
              `<span class="compare-val ${evClass(ta.ev_lock_net)}">${fmtSigned(ta.ev_lock_net, 3)}</span>` +
            `</div>` +
            `<div class="compare-box${ta.recommended_declare === false ? ' is-win' : ''}">` +
              `<span class="compare-title"><span>${escapeHtml(ta.ev_alt_label || '不报听')}</span>${ta.recommended_declare === false ? '<span>★</span>' : ''}</span>` +
              `<span class="compare-val ${evClass(ta.ev_alt_net)}">${fmtSigned(ta.ev_alt_net, 3)}</span>` +
            `</div>` +
            `<div class="compare-box">` +
              `<span class="compare-title"><span>弃和基准</span></span>` +
              `<span class="compare-val ${evClass(ta.ev_fold)}">${fmtSigned(ta.ev_fold, 3)}</span>` +
            `</div>` +
          `</div>` +
          (waitsHtml ? `<div class="wait-chip-strip">${waitsHtml}</div>` : '') +
        `</div>`
      );
    }

    // 3) Claim Analysis Callout (Peng / Gang)
    if (coach.claim_analysis) {
      const ca = coach.claim_analysis;
      const verb = ca.kind === 'gang' ? '点杠' : '碰牌';
      parts.push(
        `<div class="dbg-card callout-cyan">` +
          `<div class="dbg-card-head">` +
            `<span class="dbg-card-title">✋ ${verb}决策分析 (${escapeHtml(tileName(ca.tile))})</span>` +
            renderTileHtml(ca.tile, { size: 'xs' }) +
          `</div>` +
          `<div class="compare-grid">` +
            `<div class="compare-box${ca.recommended ? ' is-win' : ''}">` +
              `<span class="compare-title"><span>${verb}</span>${ca.recommended ? '<span>★</span>' : ''}</span>` +
              `<span class="compare-val ${evClass(ca.ev_claim_net)}">${fmtSigned(ca.ev_claim_net, 3)}</span>` +
            `</div>` +
            `<div class="compare-box${ca.recommended === false ? ' is-win' : ''}">` +
              `<span class="compare-title"><span>过 (Pass)</span>${ca.recommended === false ? '<span>★</span>' : ''}</span>` +
              `<span class="compare-val ${evClass(ca.ev_pass_net)}">${fmtSigned(ca.ev_pass_net, 3)}</span>` +
            `</div>` +
          `</div>` +
          `<div class="mini-chips">` +
            `<span class="mini-chip">灵活度代价 -${Number(ca.flex_cost || 0).toFixed(3)}</span>` +
            `<span class="mini-chip">补杠期权 +${Number(ca.buhang_opt || 0).toFixed(3)}</span>` +
            (ca.enters_tenpai ? `<span class="tag-pill rec">直接入听</span>` : '') +
          `</div>` +
        `</div>`
      );
    }

    // 4) Self-Gang Analysis Callout (Ankan / Buhang)
    if (Array.isArray(coach.self_gang_analysis) && coach.self_gang_analysis.length > 0) {
      const itemsHtml = coach.self_gang_analysis.map((g) => {
        const verb = g.type === 'ankan' ? '暗杠' : '补杠';
        return (
          `<div class="dbg-card callout-gold">` +
            `<div class="dbg-card-head">` +
              `<span class="dbg-card-title">⚡ ${verb}分析 · ${escapeHtml(tileName(g.tile))}</span>` +
              (g.recommended ? `<span class="tag-pill rec">★ 推荐开杠</span>` : `<span class="tag-pill">不建议</span>`) +
            `</div>` +
            `<div class="compare-grid">` +
              `<div class="compare-box${g.recommended ? ' is-win' : ''}">` +
                `<span class="compare-title"><span>开杠总 EV</span></span>` +
                `<span class="compare-val ${evClass(g.ev_total)}">${fmtSigned(g.ev_total, 3)}</span>` +
              `</div>` +
              `<div class="compare-box${!g.recommended ? ' is-win' : ''}">` +
                `<span class="compare-title"><span>不开杠 EV</span></span>` +
                `<span class="compare-val ${evClass(g.ev_no_gang)}">${fmtSigned(g.ev_no_gang, 3)}</span>` +
              `</div>` +
            `</div>` +
            `<div class="mini-chips">` +
              `<span class="mini-chip">即时杠分 +${g.gang_pts ?? 0}</span>` +
              `<span class="mini-chip">抢杠率 ${fmtPct(g.p_chankan)}</span>` +
              `<span class="mini-chip">抢杠失分 -${Number(g.e_chankan_loss || 0).toFixed(2)}</span>` +
              `<span class="mini-chip">岭上 +${Number(g.ev_rinshan || 0).toFixed(2)}</span>` +
              `<span class="mini-chip">后续EV ${fmtSigned(g.ev_cont, 2)}</span>` +
            `</div>` +
          `</div>`
        );
      }).join('');
      parts.push(itemsHtml);
    }

    // 5) Full Candidate Discard Table
    const cands = Array.isArray(coach.discard_candidates) ? coach.discard_candidates : [];
    if (cands.length > 0) {
      const rowsHtml = cands.map((c) => {
        const shObj = c.shanten || {};
        const fmtShNum = (v) => (v != null && Number(v) < 90 ? v : '-');
        const shTip = `一般:${fmtShNum(shObj.gen)} 七对:${fmtShNum(shObj['7p'])} 碰碰:${fmtShNum(shObj.tt)} 清一色:${fmtShNum(shObj.qys)}`;
        const totalLoss = Number(c.e_ron_loss || 0) + Number(c.e_daiminkan || 0) + Number(c.future_di || 0);
        const lossTip =
          `即时放铳:${Number(c.e_ron_loss || 0).toFixed(3)} | 点杠:${Number(c.e_daiminkan || 0).toFixed(3)} | ` +
          `未来放铳:${Number(c.future_di || 0).toFixed(3)} | 自摸省分:+${Number(c.tsumo_save || 0).toFixed(3)}`;

        const tags = Array.isArray(c.tags) ? c.tags : [];
        const tagPills = tags.map((t) => {
          const cls = t === '推荐' ? 'rec' : (t.includes('安') ? 'safe' : '');
          return `<span class="tag-pill ${cls}">${escapeHtml(t)}</span>`;
        });
        if (c.has_legal_wait && c.live_waits > 0) {
          tagPills.push(`<span class="tag-pill wait">听${c.live_waits}张</span>`);
        }

        return (
          `<tr class="cand-row${c.is_recommended ? ' is-rec' : ''}" data-cand-tile="${c.tile}">` +
            `<td><span class="cand-tile-cell">${renderTileHtml(c.tile, { size: 'xs' })}<span>${escapeHtml(tileName(c.tile))}</span></span></td>` +
            `<td title="${escapeHtml(shTip)}">${shObj.min != null ? shObj.min : '-'}</td>` +
            `<td>${c.ev_off != null ? Number(c.ev_off).toFixed(2) : '-'}</td>` +
            `<td>${fmtPct(c.p_win, 1)}</td>` +
            `<td class="${ronClass(c.p_ron)}">${fmtPct(c.p_ron, 1)}</td>` +
            `<td title="${escapeHtml(lossTip)}">${totalLoss > 0.004 ? totalLoss.toFixed(2) : '0.00'}</td>` +
            `<td class="${evClass(c.ev_push)}">${fmtSigned(c.ev_push, 2)}</td>` +
            `<td><div class="tag-cell">${tagPills.join('')}</div></td>` +
          `</tr>`
        );
      }).join('');

      parts.push(
        `<div class="dbg-card">` +
          `<div class="dbg-card-head">` +
            `<span class="dbg-card-title">出牌候选估值表 (悬停高亮 · 点击打出)</span>` +
            `<span class="tele-pill">${cands.length} 候选</span>` +
          `</div>` +
          `<div class="cand-table-wrap">` +
            `<table class="cand-table">` +
              `<thead><tr>` +
                `<th>牌</th><th>向听</th><th>V_off</th><th>P_win</th><th>P_ron</th><th>失分</th><th>EV_push</th><th>标签</th>` +
              `</tr></thead>` +
              `<tbody>${rowsHtml}</tbody>` +
            `</table>` +
          `</div>` +
        `</div>`
      );
    }

    dom.panelCoach.innerHTML = parts.join('');
  }

  /* --- Tab 2: 🔍 对手读牌 --- */
  function renderTabOpponents(s, dbg, coach) {
    const opps = (coach && Array.isArray(coach.opponents)) ? coach.opponents : [];
    if (opps.length === 0) {
      dom.panelOpponents.innerHTML = `<div class="empty-state">暂无对手读牌信息</div>`;
      return;
    }

    const showGod = Boolean(s.done || (dbg && dbg.god_view));
    const cardsHtml = opps.map((o) => {
      const pObj = getPlayerBySeat(s, o.seat);
      const relStr = REL_LABEL[o.rel] || `Seat ${o.seat}`;
      const pTpPct = Math.min(100, Math.max(0, Number(o.p_tp || 0) * 100));
      const qysPct = Math.min(100, Math.max(0, Number(o.qys_prob || 0) * 100));
      const ttPct = Math.min(100, Math.max(0, Number(o.tt_prob || 0) * 100));

      const safeTiles = Array.isArray(o.post_lock_safe_tiles) ? o.post_lock_safe_tiles : [];
      const safeHtml = safeTiles.length > 0
        ? safeTiles.map((t) =>
            `<span class="safe-tile-hover" data-hover-tile="${t}">${renderTileHtml(t, { size: 'xs', title: `${tileName(t)} · 对${relStr}绝对安牌` })}</span>`
          ).join('')
        : `<span style="font-size:11px;color:var(--text-dim)">暂无</span>`;

      let godHtml = '';
      if (showGod && pObj) {
        const realHand = Array.isArray(pObj.hand) ? [...pObj.hand].sort((a, b) => a - b) : [];
        const realWaits = Array.isArray(pObj.real_waits) ? pObj.real_waits : [];
        godHtml =
          `<div class="god-box">` +
            `<span class="god-box-title">👁 真实手牌 (${realHand.length}张)</span>` +
            `<div class="tile-strip">${realHand.map((t) => renderTileHtml(t, { size: 'xs' })).join('') || '<span style="color:var(--text-dim)">无</span>'}</div>` +
            `<span class="god-box-title">🎯 真实听牌</span>` +
            `<div class="tile-strip">${
              realWaits.length > 0
                ? realWaits.map((t) => renderTileHtml(t, { size: 'xs', extraClass: 'tile-win-highlight' })).join('')
                : '<span style="font-size:11px;color:var(--text-dim)">未听牌</span>'
            }</div>` +
          `</div>`;
      }

      return (
        `<div class="dbg-card">` +
          `<div class="dbg-card-head">` +
            `<div class="seat-header">` +
              `<span class="seat-rel-tag">${escapeHtml(relStr)}</span>` +
              `<span class="dbg-card-title">${escapeHtml(o.name)}</span>` +
            `</div>` +
            (o.locked
              ? `<span class="locked-badge">已报听 🔒</span>`
              : `<span class="tele-pill">未报听</span>`) +
          `</div>` +

          `<div class="stat-grid-3">` +
            `<div class="stat-box"><span class="stat-k">期望番倍 E[F]</span><span class="stat-v">${o.avg_f != null ? `${Number(o.avg_f).toFixed(2)}×` : '--'}</span></div>` +
            `<div class="stat-box"><span class="stat-k">明副露</span><span class="stat-v">${o.n_open_melds ?? 0}</span></div>` +
            `<div class="stat-box"><span class="stat-k">暗杠</span><span class="stat-v">${o.n_ankan ?? 0}</span></div>` +
          `</div>` +

          `<div class="prob-bar-row">` +
            `<span class="prob-bar-label">P(听牌)</span>` +
            `<div class="prob-bar-track"><div class="prob-bar-fill tp" style="width:${pTpPct.toFixed(1)}%"></div></div>` +
            `<span class="prob-bar-val">${pTpPct.toFixed(0)}%</span>` +
          `</div>` +
          `<div class="prob-bar-row">` +
            `<span class="prob-bar-label">清一色${o.qys_suit ? `(${escapeHtml(o.qys_suit)})` : ''}</span>` +
            `<div class="prob-bar-track"><div class="prob-bar-fill qys" style="width:${qysPct.toFixed(1)}%"></div></div>` +
            `<span class="prob-bar-val">${qysPct.toFixed(0)}%</span>` +
          `</div>` +
          `<div class="prob-bar-row">` +
            `<span class="prob-bar-label">碰碰胡</span>` +
            `<div class="prob-bar-track"><div class="prob-bar-fill tt" style="width:${ttPct.toFixed(1)}%"></div></div>` +
            `<span class="prob-bar-val">${ttPct.toFixed(0)}%</span>` +
          `</div>` +

          `<div class="safe-strip-wrap">` +
            `<span class="safe-strip-title">报听后绝对安牌 (${safeTiles.length})</span>` +
            `<div class="tile-strip">${safeHtml}</div>` +
          `</div>` +
          godHtml +
        `</div>`
      );
    }).join('');

    dom.panelOpponents.innerHTML = cardsHtml;
  }

  /* --- Tab 3: 📜 AI轨迹 & 完整牌局事件流 --- */
  function renderTabTrace(s, dbg) {
    const traces = (dbg && Array.isArray(dbg.ai_trace)) ? [...dbg.ai_trace].reverse() : [];
    const events = Array.isArray(s.events) ? [...s.events].reverse() : [];

    const switcherHtml =
      `<div class="sub-switch">` +
        `<button class="sub-switch-btn${ui.traceView === 'ai' ? ' active' : ''}" data-trace-view="ai" type="button">AI 决策轨迹 (${traces.length})</button>` +
        `<button class="sub-switch-btn${ui.traceView === 'events' ? ' active' : ''}" data-trace-view="events" type="button">完整牌局事件 (${events.length})</button>` +
      `</div>`;

    let listHtml = '';
    if (ui.traceView === 'ai') {
      if (traces.length === 0) {
        listHtml = `<div class="empty-state">暂无 AI 决策轨迹</div>`;
      } else {
        listHtml = traces.map((t) => {
          const mode = String(t.mode || '').toUpperCase();
          const itemCls = mode === 'BETAORI' ? 'is-betaori' : (mode === 'PUSH' ? 'is-push' : '');
          const pillCls = mode === 'BETAORI' ? 'betaori' : (mode === 'PUSH' ? 'push' : 'neutral');
          const tilePart = t.tile != null ? renderTileHtml(t.tile, { size: 'xs' }) : '';
          return (
            `<div class="trace-item ${itemCls}">` +
              `<div class="trace-head">` +
                `<span class="trace-actor"><span class="trace-step">#${t.step ?? '-'}</span> ${escapeHtml(t.player || `Seat ${t.seat}`)} · ${escapeHtml(t.action || '')} ${tilePart}</span>` +
                (mode ? `<span class="mode-pill ${pillCls}">${escapeHtml(mode)}</span>` : '') +
              `</div>` +
              `<div class="trace-metrics">` +
                `<span>best_push: <strong>${fmtSigned(t.best_push_ev, 2)}</strong></span>` +
                `<span>chosen: <strong>${fmtSigned(t.chosen_ev, 2)}</strong></span>` +
                `<span>P_ron: <strong class="${ronClass(t.p_ron)}">${fmtPct(t.p_ron, 1)}</strong></span>` +
              `</div>` +
              (t.note ? `<div class="trace-note">${escapeHtml(t.note)}</div>` : '') +
            `</div>`
          );
        }).join('');
      }
    } else {
      if (events.length === 0) {
        listHtml = `<div class="empty-state">暂无牌局事件</div>`;
      } else {
        listHtml = events.map((ev) => {
          const tilePart = ev.tile != null ? renderTileHtml(ev.tile, { size: 'xs' }) : '';
          return (
            `<div class="trace-item">` +
              `<div class="trace-head">` +
                `<span class="trace-actor"><span class="trace-step">#${ev.step ?? '-'}</span> ${escapeHtml(ev.player || '')}</span>` +
                `<span class="trace-step">余牌 ${ev.wall ?? '-'}</span>` +
              `</div>` +
              `<div style="display:flex;align-items:center;gap:6px;font-size:12px;">` +
                `<span>${escapeHtml(ev.text || '')}</span>${tilePart}` +
              `</div>` +
              (ev.ai_note ? `<div class="trace-note">${escapeHtml(ev.ai_note)}</div>` : '') +
            `</div>`
          );
        }).join('');
      }
    }

    dom.panelTrace.innerHTML = `${switcherHtml}<div class="trace-list">${listHtml}</div>`;
  }

  /* ========================================================================
   * 10. End-of-Hand Result Overlay Modal
   * ======================================================================== */
  function renderResultModalContent(s) {
    const r = s.result;
    if (!r) return;

    const isDraw = r.win_type === 'draw';
    const isSelf = r.win_type === 'self';
    const bannerCls = isDraw ? 'win-draw' : (isSelf ? 'win-self' : 'win-ron');

    const draws = s.n_draws != null ? s.n_draws : 0;
    const jun = Math.max(1, Math.ceil(draws / 4));
    let titleText = '⚖️ 流局荒庄';
    let subText = `Seed #${s.seed ?? '-'} · 共 ${jun} 巡 (摸牌 ${draws} 次)`;
    if (isSelf) {
      titleText = `🎉 自摸和牌 — ${r.winner_name || ''}`;
      subText = `和牌：${tileName(r.win_tile)} · Seed #${s.seed ?? '-'}`;
    } else if (!isDraw) {
      titleText = `⚡ 荣和 — ${r.winner_name || ''}`;
      subText = `点炮：${r.dealer_name || '-'} · 和牌：${tileName(r.win_tile)} · Seed #${s.seed ?? '-'}`;
    }

    // Yaku badges
    const yakuBadges = [];
    if (r.is_rinshan) yakuBadges.push(`<span class="yaku-badge special">岭上开花</span>`);
    if (r.is_chankan) yakuBadges.push(`<span class="yaku-badge special">抢杠胡</span>`);
    (Array.isArray(r.yaku) ? r.yaku : []).forEach((y) => {
      yakuBadges.push(`<span class="yaku-badge">${escapeHtml(y)}</span>`);
    });

    // Winner hand & melds showcase
    let winHandHtml = '';
    if (!isDraw && r.winner_seat != null) {
      const winner = getPlayerBySeat(s, r.winner_seat);
      if (winner) {
        const handTiles = Array.isArray(winner.hand) ? [...winner.hand] : [];
        let separatedWin = r.win_tile;
        const idx = separatedWin != null ? handTiles.lastIndexOf(separatedWin) : -1;
        if (idx !== -1) handTiles.splice(idx, 1);
        handTiles.sort((a, b) => a - b);

        const closedHtml = handTiles.map((t) => renderTileHtml(t, { size: 'md' })).join('');
        const winTileHtml = separatedWin != null
          ? `<span style="margin-left:8px;">${renderTileHtml(separatedWin, { size: 'md', extraClass: 'tile-win-highlight', title: `和牌 ${tileName(separatedWin)}` })}</span>`
          : '';
        const meldsHtml = (Array.isArray(winner.melds) ? winner.melds : []).map((m) => renderMeldHtml(m, 'sm')).join('');

        winHandHtml =
          `<div class="result-hand-box">` +
            `<div class="result-hand-tiles">${closedHtml}${winTileHtml}</div>` +
            (meldsHtml ? `<div class="opp-melds-row">${meldsHtml}</div>` : '') +
          `</div>`;
      }
    }

    // Scoreboard rows (ordered by seat 0..3)
    const playersBySeat = [...(s.players || [])].sort((a, b) => a.seat - b.seat);
    const fmtScoreCell = (n, isNet = false) => {
      const v = Number(n || 0);
      const cls = v > 0 ? 'score-pos' : (v < 0 ? 'score-neg' : 'score-zero');
      return `<td class="${cls}${isNet ? ' score-net' : ''}">${fmtIntSigned(v)}</td>`;
    };

    const rowsHtml = playersBySeat.map((p) => {
      const i = p.seat;
      const isWinner = !isDraw && r.winner_seat === i;
      const isDealer = !isDraw && !isSelf && r.dealer_seat === i;
      const statusTags = [];
      if (isWinner) statusTags.push(`<span class="tag-pill rec">${isSelf ? '自摸' : '荣和'}</span>`);
      if (isDealer) statusTags.push(`<span class="tag-pill" style="background:rgba(231,76,60,0.22);color:#fca5a5;">点炮</span>`);
      if (p.locked) statusTags.push(`<span class="tag-pill">报听</span>`);
      if (statusTags.length === 0) statusTags.push(`<span style="color:var(--text-dim)">—</span>`);

      const winSc = Array.isArray(r.win_scores) ? r.win_scores[i] : 0;
      const gangSc = Array.isArray(r.gang_scores) ? r.gang_scores[i] : 0;
      const notenSc = Array.isArray(r.noten_scores) ? r.noten_scores[i] : 0;
      const netSc = Array.isArray(r.scores) ? r.scores[i] : 0;

      return (
        `<tr class="${isWinner ? 'is-winner-row' : ''}">` +
          `<td><strong>${escapeHtml(REL_LABEL[p.rel] || `Seat ${i}`)}</strong> · ${escapeHtml(p.name)} ${p.is_human ? '<span class="seat-rel-tag">你</span>' : ''}</td>` +
          `<td>${statusTags.join(' ')}</td>` +
          fmtScoreCell(winSc) +
          fmtScoreCell(gangSc) +
          fmtScoreCell(notenSc) +
          fmtScoreCell(netSc, true) +
        `</tr>`
      );
    }).join('');

    dom.resultModalContent.innerHTML =
      `<div class="result-banner ${bannerCls}">` +
        `<div>` +
          `<h2 class="result-title" id="result-modal-title">${escapeHtml(titleText)}</h2>` +
          `<div class="result-sub">${escapeHtml(subText)}</div>` +
        `</div>` +
        (!isDraw && r.multiplier != null ? `<div class="result-mult">×${r.multiplier}</div>` : '') +
      `</div>` +
      (yakuBadges.length > 0 ? `<div class="yaku-strip">${yakuBadges.join('')}</div>` : '') +
      winHandHtml +
      `<table class="score-table">` +
        `<thead><tr><th>座位 / 玩家</th><th>状态</th><th>和牌分</th><th>杠分</th><th>查叫分</th><th>本局净分</th></tr></thead>` +
        `<tbody>${rowsHtml}</tbody>` +
      `</table>`;
  }

  function openResultModal() {
    dom.resultModal.classList.remove('hidden');
  }

  function closeResultModal() {
    dom.resultModal.classList.add('hidden');
  }

  /* ========================================================================
   * 11. Interactive Event Wiring & Cross-Highlight Helpers
   * ======================================================================== */
  function highlightHandTile(pyid) {
    clearHandHighlight();
    if (pyid == null) return;
    dom.selfHand.querySelectorAll(`.hand-slot[data-tile="${pyid}"]`).forEach((el) => {
      el.classList.add('is-highlighted');
    });
  }

  function clearHandHighlight() {
    dom.selfHand.querySelectorAll('.hand-slot.is-highlighted').forEach((el) => {
      el.classList.remove('is-highlighted');
    });
  }

  function executeRecommendedAction() {
    const s = ui.state;
    const coach = s && s.debug && s.debug.coach;
    const rec = coach && coach.recommended_action;
    if (!rec || !rec.type) {
      sendAction({ type: 'auto_step' });
      return;
    }

    const t = String(rec.type).toLowerCase();
    if (t === 'discard' && rec.tile != null) {
      sendAction({ type: 'discard', tile: Number(rec.tile) });
    } else if ((t === 'ankan' || t === 'buhang') && rec.tile != null) {
      sendAction({ type: t, tile: Number(rec.tile) });
    } else if (t === 'tenpai') {
      const decl = rec.declare != null
        ? Boolean(rec.declare)
        : Boolean(coach.tenpai_analysis && coach.tenpai_analysis.recommended_declare);
      sendAction({ type: 'tenpai', declare: decl });
    } else if (t === 'tenpai_declare' || t === 'declare') {
      sendAction({ type: 'tenpai', declare: true });
    } else if (t === 'tenpai_skip' || t === 'skip_tenpai') {
      sendAction({ type: 'tenpai', declare: false });
    } else if (t === 'claim') {
      const dec = rec.decision || (coach.claim_analysis && coach.claim_analysis.recommended ? coach.claim_analysis.kind : 'pass');
      sendAction({ type: 'claim', decision: dec });
    } else if (t === 'peng' || t === 'gang' || t === 'hu' || t === 'pass') {
      sendAction({ type: 'claim', decision: t });
    } else {
      sendAction({ type: 'auto_step' });
    }
  }

  function bindEvents() {
    // Topbar actions
    dom.btnNewGame.addEventListener('click', () => startNewGame({ useInputSeed: true }));
    dom.btnAutoStep.addEventListener('click', () => sendAction({ type: 'auto_step' }));

    dom.seedInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') startNewGame({ useInputSeed: true });
    });

    // Debug & God View toggles
    dom.toggleDebug.addEventListener('change', () => {
      ui.debug = dom.toggleDebug.checked;
      if (!ui.debug) ui.god = false;
      syncToggleUI();
      fetchState();
    });

    dom.toggleGod.addEventListener('change', () => {
      ui.god = dom.toggleGod.checked;
      syncToggleUI();
      fetchState();
    });

    // Hand tile click-to-discard
    dom.selfHand.addEventListener('click', (e) => {
      const slot = e.target.closest('.hand-slot');
      if (!slot || slot.dataset.playable !== '1') return;
      const tile = Number(slot.dataset.tile);
      if (!Number.isNaN(tile)) {
        sendAction({ type: 'discard', tile });
      }
    });

    // Contextual Action Bar buttons
    dom.actionBar.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-act]');
      if (!btn) return;
      const act = btn.dataset.act;
      if (act === 'ankan' || act === 'buhang') {
        sendAction({ type: act, tile: Number(btn.dataset.tile) });
      } else if (act === 'tenpai') {
        sendAction({ type: 'tenpai', declare: btn.dataset.declare === 'true' });
      } else if (act === 'claim') {
        sendAction({ type: 'claim', decision: btn.dataset.decision });
      }
    });

    // Debug Drawer tabs
    document.querySelectorAll('.drawer-tab').forEach((tabBtn) => {
      tabBtn.addEventListener('click', () => {
        const target = tabBtn.dataset.tab;
        ui.activeTab = target;
        document.querySelectorAll('.drawer-tab').forEach((b) => {
          const active = b.dataset.tab === target;
          b.classList.toggle('active', active);
          b.setAttribute('aria-selected', active ? 'true' : 'false');
        });
        dom.panelCoach.classList.toggle('active', target === 'coach');
        dom.panelOpponents.classList.toggle('active', target === 'opponents');
        dom.panelTrace.classList.toggle('active', target === 'trace');
      });
    });

    // Debug Panel 1: Apply recommended action + Candidate Table hover/click
    dom.panelCoach.addEventListener('click', (e) => {
      if (e.target.closest('#btn-apply-rec')) {
        executeRecommendedAction();
        return;
      }
      const row = e.target.closest('.cand-row[data-cand-tile]');
      if (!row) return;
      const tile = Number(row.dataset.candTile);
      if (ui.state && !ui.state.done && ui.state.pending && ui.state.pending.kind === 'discard') {
        const playableSlot = dom.selfHand.querySelector(`.hand-slot[data-tile="${tile}"][data-playable="1"]`);
        if (playableSlot) {
          sendAction({ type: 'discard', tile });
        } else {
          highlightHandTile(tile);
        }
      }
    });

    dom.panelCoach.addEventListener('mouseover', (e) => {
      const row = e.target.closest('.cand-row[data-cand-tile]');
      if (row) highlightHandTile(Number(row.dataset.candTile));
    });

    dom.panelCoach.addEventListener('mouseout', (e) => {
      const row = e.target.closest('.cand-row[data-cand-tile]');
      if (row) clearHandHighlight();
    });

    // Debug Panel 2: Safe tiles hover highlight in hand
    dom.panelOpponents.addEventListener('mouseover', (e) => {
      const el = e.target.closest('[data-hover-tile]');
      if (el) highlightHandTile(Number(el.dataset.hoverTile));
    });
    dom.panelOpponents.addEventListener('mouseout', (e) => {
      const el = e.target.closest('[data-hover-tile]');
      if (el) clearHandHighlight();
    });

    // Debug Panel 3: Trace vs Events sub-switcher
    dom.panelTrace.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-trace-view]');
      if (!btn) return;
      ui.traceView = btn.dataset.traceView;
      if (ui.state) renderTabTrace(ui.state, ui.state.debug);
    });

    // Result Modal controls
    dom.btnShowResult.addEventListener('click', openResultModal);
    dom.btnCloseResult.addEventListener('click', closeResultModal);
    dom.btnModalInspect.addEventListener('click', closeResultModal);
    dom.resultModal.addEventListener('click', (e) => {
      if (e.target === dom.resultModal) closeResultModal();
    });
    dom.btnModalNew.addEventListener('click', () => {
      dom.seedInput.value = '';
      startNewGame({ overrideSeed: null });
    });
    dom.btnModalReplay.addEventListener('click', () => {
      const replaySeed = ui.state && ui.state.seed != null ? ui.state.seed : null;
      if (replaySeed != null) dom.seedInput.value = String(replaySeed);
      startNewGame({ overrideSeed: replaySeed });
    });

    // Keyboard shortcuts (A: auto_step, D: debug, G: god view, Esc: close modal)
    document.addEventListener('keydown', (e) => {
      const tag = (e.target && e.target.tagName || '').toLowerCase();
      if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      const key = e.key.toLowerCase();
      if (key === 'a') {
        if (ui.state && !ui.state.done) {
          e.preventDefault();
          sendAction({ type: 'auto_step' });
        }
      } else if (key === 'd') {
        e.preventDefault();
        ui.debug = !ui.debug;
        if (!ui.debug) ui.god = false;
        syncToggleUI();
        fetchState();
      } else if (key === 'g' && ui.debug) {
        e.preventDefault();
        ui.god = !ui.god;
        syncToggleUI();
        fetchState();
      } else if (e.key === 'Escape') {
        closeResultModal();
      }
    });
  }

  /* ========================================================================
   * 12. Bootstrap
   * ======================================================================== */
  document.addEventListener('DOMContentLoaded', () => {
    cacheDom();
    bindEvents();
    syncToggleUI();
    fetchState();
  });
})();
