// Token stream: the context window's actual text, one cell per token, on a virtualized canvas.
//
// Signature element: attention arcs. For the focus token (hovered token, else the newest one) the arcs
// connect it to the keys it attends to most. The weights are real softmax(QKᵀ/√d) values from the toy
// engine's KV cache — a stand-in for, not a view of, Claude's attention.

import type { Panel, SegmentKind, SessionAPI, SessionEvent, Store, Token } from '../types';
import { FONT, INK, KIND_COLOR, KIND_LABEL } from '../theme';

// ---------------------------------------------------------------------------------------------
// Layout (pure data structure, no DOM: appending a token lays out only that token)
// ---------------------------------------------------------------------------------------------

/** Display form of one token: whitespace markers split from the body so they can be drawn muted. */
export interface Cell {
  lead: string;
  body: string;
  trail: string;
  leadW: number;
  bodyW: number;
  /** full cell width in px, incl. horizontal padding */
  w: number;
  /** line breaks that follow this token (trailing "\n" count, capped) */
  breaks: number;
}

export interface LayoutMetrics {
  /** x where text rows start */
  left: number;
  /** right edge available to text (cells wrap before crossing it) */
  right: number;
  lineH: number;
  headH: number;
  top: number;
  gap: number;
}

export class TokenLayout {
  // per token
  tokX: number[] = [];
  tokW: number[] = [];
  tokRow: number[] = [];
  // per row; header rows (segment label chip) have start === end
  rowY: number[] = [];
  rowStart: number[] = [];
  rowEnd: number[] = [];
  rowSeg: number[] = [];
  rowHeader: boolean[] = [];
  // per segment ordinal (order of appearance in the current context)
  segKind: SegmentKind[] = [];
  segLabel: string[] = [];
  segFirstTok: number[] = [];
  /** y of the bottom edge of the last row */
  height = 0;

  private curSegId = -1;
  private curX = 0;
  private pending = 0;

  constructor(
    private measure: (text: string) => Cell,
    private labelOf: (segId: number, kind: SegmentKind) => string,
    public metrics: LayoutMetrics,
  ) {
    this.reset();
  }

  get count(): number {
    return this.tokX.length;
  }
  get rowCount(): number {
    return this.rowY.length;
  }

  reset(metrics?: LayoutMetrics): void {
    if (metrics) this.metrics = metrics;
    this.tokX = [];
    this.tokW = [];
    this.tokRow = [];
    this.rowY = [];
    this.rowStart = [];
    this.rowEnd = [];
    this.rowSeg = [];
    this.rowHeader = [];
    this.segKind = [];
    this.segLabel = [];
    this.segFirstTok = [];
    this.height = this.metrics.top;
    this.curSegId = -1;
    this.curX = this.metrics.left;
    this.pending = 0;
  }

  private pushRow(header: boolean, tok: number): void {
    this.rowY.push(this.height);
    this.rowStart.push(tok);
    this.rowEnd.push(tok);
    this.rowSeg.push(this.segKind.length - 1);
    this.rowHeader.push(header);
    this.height += header ? this.metrics.headH : this.metrics.lineH;
  }

  /** Lay out one token at the end. O(1) apart from the (cached) text measurement. */
  append(tok: Token): void {
    const m = this.metrics;
    const idx = this.tokX.length;
    const cell = this.measure(tok.text);
    if (idx === 0 || tok.segmentId !== this.curSegId) {
      // New segment: header row with the label chip, then a fresh text row. Newlines pending at a segment end are dropped.
      this.curSegId = tok.segmentId;
      this.segKind.push(tok.kind);
      this.segLabel.push(this.labelOf(tok.segmentId, tok.kind));
      this.segFirstTok.push(idx);
      this.pushRow(true, idx);
      this.pushRow(false, idx);
      this.curX = m.left;
      this.pending = 0;
    } else if (this.pending > 0) {
      for (let k = 0; k < this.pending; k++) this.pushRow(false, idx);
      this.curX = m.left;
      this.pending = 0;
    } else if (this.curX + cell.w > m.right && this.curX > m.left) {
      this.pushRow(false, idx);
      this.curX = m.left;
    }
    const w = Math.min(cell.w, Math.max(m.right - m.left, 1));
    const row = this.rowY.length - 1;
    this.tokX.push(this.curX);
    this.tokW.push(w);
    this.tokRow.push(row);
    this.rowEnd[row] = idx + 1;
    this.curX += w + m.gap;
    this.pending = cell.breaks;
  }

  /** Index of the last row whose top is <= y (0 if y is above everything). */
  rowAtY(y: number): number {
    let lo = 0;
    let hi = this.rowY.length - 1;
    if (hi < 0) return 0;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.rowY[mid] <= y) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  /** Token whose cell contains content-space point (x, y), or -1. */
  tokenAt(x: number, y: number): number {
    if (this.rowY.length === 0 || y < 0) return -1;
    const r = this.rowAtY(y);
    if (this.rowHeader[r] || y >= this.rowY[r] + this.metrics.lineH) return -1;
    let lo = this.rowStart[r];
    let hi = this.rowEnd[r] - 1;
    if (hi < lo || x < this.tokX[lo]) return -1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.tokX[mid] <= x) lo = mid;
      else hi = mid - 1;
    }
    return x <= this.tokX[lo] + this.tokW[lo] + this.metrics.gap ? lo : -1;
  }
}

// ---------------------------------------------------------------------------------------------
// Presentation
// ---------------------------------------------------------------------------------------------

const LINE_H = 20;
const HEAD_H = 26;
const CHIP_H = 16;
const PAD_X = 2;
const GAP = 1;
const LEFT = 16;
const RIGHT_PAD = 18;
const TOP = 6;
const BOTTOM = 22;
const RULE_X = 6;
const TOP_K = 8;
const PULSE_MS = 700;
const CELL_FONT = `12px ${FONT.mono}`;
const CHIP_FONT = `10px ${FONT.mono}`;
const MARKER_CHARS = '·↵→';

function rgba(hex: string, a: number): string {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}

const KINDS = Object.keys(KIND_COLOR) as SegmentKind[];
/** Two alternating tints so adjacent token boundaries stay visible. */
const TINT_A = {} as Record<SegmentKind, string>;
const TINT_B = {} as Record<SegmentKind, string>;
for (const k of KINDS) {
  TINT_A[k] = rgba(KIND_COLOR[k], 0.12);
  TINT_B[k] = rgba(KIND_COLOR[k], 0.18);
}

function fmtWeight(w: number): string {
  const p = w * 100;
  if (p < 0.1) return '<0.1%';
  return p >= 10 ? `${Math.round(p)}%` : `${p.toFixed(1)}%`;
}

const STYLE_ID = 'str-style';
const CSS = `
.str-root{position:relative;display:flex;flex-direction:column;width:100%;height:100%;min-width:0;min-height:0;color:var(--text,${INK.text})}
.str-head{display:flex;align-items:baseline;gap:10px;flex:none;padding:8px 12px 6px;min-width:0}
.str-title{margin:0;flex:none;font:600 14px/1.2 ${FONT.display}}
.str-cap{min-width:0;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;color:var(--muted,${INK.muted});font:11.5px/1.2 ${FONT.body}}
.str-body{position:relative;flex:1 1 0;min-height:0;outline:none}
.str-body canvas{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none}
.str-sb{position:absolute;top:4px;right:2px;bottom:4px;width:8px;display:none;border-radius:4px}
.str-thumb{position:absolute;left:1px;right:1px;top:0;border-radius:3px;background:var(--rule,${INK.rule})}
.str-sb:hover .str-thumb,.str-thumb.drag{background:var(--muted,${INK.muted})}
.str-jump{position:absolute;left:50%;bottom:12px;transform:translateX(-50%);padding:4px 12px;border:1px solid var(--rule,${INK.rule});border-radius:14px;background:var(--raised,${INK.raised});color:var(--text,${INK.text});font:500 12px/1.3 ${FONT.body};cursor:pointer}
.str-jump:hover{border-color:var(--muted,${INK.muted})}
.str-jump[hidden]{display:none}
.str-tip{position:fixed;z-index:60;display:none;pointer-events:none;max-width:300px;padding:6px 9px;border:1px solid var(--rule,${INK.rule});border-radius:6px;background:var(--raised,${INK.raised});font:11.5px/1.5 ${FONT.body}}
.str-tip-tok{display:flex;align-items:center;gap:6px;margin-bottom:2px;font:500 12px/1.4 ${FONT.mono};word-break:break-all}
.str-tip-tok i{width:8px;height:8px;border-radius:2px;flex:none}
.str-tip-row{display:flex;gap:8px;justify-content:space-between;color:var(--muted,${INK.muted})}
.str-tip-row b{font:400 11px/1.5 ${FONT.mono};font-variant-numeric:tabular-nums;color:var(--text,${INK.text});text-align:right}
`;

function injectStyle(): void {
  if (document.getElementById(STYLE_ID)) return;
  const s = document.createElement('style');
  s.id = STYLE_ID;
  s.textContent = CSS;
  document.head.append(s);
}

interface Arc {
  idx: number;
  weight: number;
  /** weight relative to the strongest arc, 0..1 (drives stroke width and alpha) */
  rel: number;
}

export function mountStream(el: HTMLElement, session: SessionAPI, store: Store): Panel {
  injectStyle();

  // ---- DOM ----
  const root = document.createElement('div');
  root.className = 'str-root';

  // The shell normally supplies the panel title; render our own header only when it does not.
  const panel = el.closest('.panel');
  if (!panel || !panel.querySelector('.panel-head')) {
    const head = document.createElement('div');
    head.className = 'str-head';
    const title = document.createElement('h2');
    title.className = 'str-title';
    title.textContent = 'Context window';
    const cap = document.createElement('span');
    cap.className = 'str-cap';
    cap.textContent = 'exact text the model sees, split into tokens';
    head.append(title, cap);
    root.append(head);
  }

  const body = document.createElement('div');
  body.className = 'str-body';
  body.tabIndex = 0;
  body.setAttribute('aria-label', 'Token stream');
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d')!;
  const sb = document.createElement('div');
  sb.className = 'str-sb';
  const thumb = document.createElement('div');
  thumb.className = 'str-thumb';
  sb.append(thumb);
  const jump = document.createElement('button');
  jump.type = 'button';
  jump.className = 'str-jump';
  jump.textContent = 'Jump to latest ↓';
  jump.hidden = true;
  const tip = document.createElement('div');
  tip.className = 'str-tip';
  body.append(canvas, sb, jump);
  root.append(body, tip);
  el.append(root);

  // ---- text measurement (cached per distinct token text) ----
  const measureCtx = document.createElement('canvas').getContext('2d')!;
  measureCtx.font = CELL_FONT;
  let cellCache = new Map<string, Cell>();

  const isMarker = (c: string): boolean => MARKER_CHARS.includes(c);

  function measure(text: string): Cell {
    let cell = cellCache.get(text);
    if (cell !== undefined) return cell;
    let disp = '';
    for (const ch of text) {
      if (ch === ' ') disp += '·';
      else if (ch === '\n') disp += '↵';
      else if (ch === '\t') disp += '→';
      else if (ch !== '\r') disp += ch;
    }
    let lead: string;
    let bodyText: string;
    let trail: string;
    if (disp === '') {
      lead = '∅';
      bodyText = '';
      trail = '';
    } else {
      let a = 0;
      while (a < disp.length && isMarker(disp[a])) a++;
      if (a === disp.length) {
        lead = disp;
        bodyText = '';
        trail = '';
      } else {
        let b = disp.length;
        while (b > a && isMarker(disp[b - 1])) b--;
        lead = disp.slice(0, a);
        bodyText = disp.slice(a, b);
        trail = disp.slice(b);
      }
    }
    const leadW = lead ? measureCtx.measureText(lead).width : 0;
    const bodyW = bodyText ? measureCtx.measureText(bodyText).width : 0;
    const trailW = trail ? measureCtx.measureText(trail).width : 0;
    let breaks = 0;
    for (let i = text.length - 1; i >= 0 && text[i] === '\n'; i--) breaks++;
    if (breaks === 0 && text.includes('\n')) breaks = 1;
    cell = { lead, body: bodyText, trail, leadW, bodyW, w: leadW + bodyW + trailW + PAD_X * 2, breaks: Math.min(breaks, 3) };
    if (cellCache.size > 30000) cellCache = new Map();
    cellCache.set(text, cell);
    return cell;
  }

  // ---- state ----
  let toks: Token[] = [];
  let segLabels = new Map<number, string>();
  function labelOf(segId: number, kind: SegmentKind): string {
    let l = segLabels.get(segId);
    if (l === undefined) {
      for (const s of session.segments()) segLabels.set(s.id, s.label);
      l = segLabels.get(segId) ?? KIND_LABEL[kind];
    }
    return l;
  }

  const layout = new TokenLayout(measure, labelOf, { left: LEFT, right: 0, lineH: LINE_H, headH: HEAD_H, top: TOP, gap: GAP });

  let W = 0;
  let H = 0;
  let dpr = 1;
  let scrollTop = 0;
  let maxScroll = 0;
  let contentH = 0;
  let following = true;
  let dirty = true;
  let epoch = 0; // bumped on compact/reset: every token index changed
  let lastTokenTime = -Infinity;
  const motion = matchMedia('(prefers-reduced-motion: reduce)');

  let arcs: Arc[] = [];
  let arcFocus = -1;
  let arcKey = '';

  let pointer: { x: number; y: number; cx: number; cy: number } | null = null;
  let localHover = -1;
  let tipShown = -1;

  function relayoutAll(): void {
    layout.reset({ left: LEFT, right: W - RIGHT_PAD, lineH: LINE_H, headH: HEAD_H, top: TOP, gap: GAP });
    for (const t of toks) layout.append(t);
    dirty = true;
  }

  function rebuild(): void {
    toks = Array.from(session.tokens());
    segLabels = new Map();
    for (const s of session.segments()) segLabels.set(s.id, s.label);
    arcKey = '';
    epoch++;
    if (W > 0) relayoutAll();
    dirty = true;
  }

  function resize(): void {
    const r = body.getBoundingClientRect();
    const w = Math.floor(r.width);
    const h = Math.floor(r.height);
    if (w <= 0 || h <= 0) return;
    const ratio = window.devicePixelRatio || 1;
    const widthChanged = w !== W;
    W = w;
    H = h;
    dpr = ratio;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    if (widthChanged) relayoutAll();
    dirty = true;
  }

  const ro = new ResizeObserver(() => resize());
  ro.observe(el);
  ro.observe(body);

  // Web fonts arrive after first paint; widths measured against the fallback font are stale once they load.
  const remeasure = (): void => {
    measureCtx.font = CELL_FONT;
    cellCache = new Map();
    if (W > 0) relayoutAll();
  };
  if (document.fonts) {
    void document.fonts.load(CELL_FONT).then(remeasure);
    void document.fonts.ready.then(remeasure);
  }

  // ---- scrolling ----
  function setScroll(v: number): void {
    scrollTop = Math.max(0, Math.min(maxScroll, v));
    following = scrollTop >= maxScroll - 4;
    dirty = true;
  }

  body.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const unit = e.deltaMode === 1 ? LINE_H : e.deltaMode === 2 ? H : 1;
      setScroll(scrollTop + e.deltaY * unit);
    },
    { passive: false },
  );
  body.addEventListener('keydown', (e) => {
    let next: number | null = null;
    if (e.key === 'PageDown') next = scrollTop + H * 0.9;
    else if (e.key === 'PageUp') next = scrollTop - H * 0.9;
    else if (e.key === 'ArrowDown') next = scrollTop + LINE_H;
    else if (e.key === 'ArrowUp') next = scrollTop - LINE_H;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = maxScroll;
    if (next === null) return;
    e.preventDefault();
    setScroll(next);
  });
  jump.addEventListener('click', () => {
    following = true;
    dirty = true;
  });

  // draggable scrollbar
  let thumbDrag: { y: number; scroll: number } | null = null;
  let thumbTop = 0;
  let thumbH = 0;
  let trackH = 0;
  thumb.addEventListener('pointerdown', (e) => {
    thumb.setPointerCapture(e.pointerId);
    thumbDrag = { y: e.clientY, scroll: scrollTop };
    thumb.classList.add('drag');
    e.preventDefault();
    e.stopPropagation();
  });
  thumb.addEventListener('pointermove', (e) => {
    if (!thumbDrag || trackH <= thumbH) return;
    setScroll(thumbDrag.scroll + ((e.clientY - thumbDrag.y) * maxScroll) / (trackH - thumbH));
  });
  const endDrag = (): void => {
    thumbDrag = null;
    thumb.classList.remove('drag');
  };
  thumb.addEventListener('pointerup', endDrag);
  thumb.addEventListener('pointercancel', endDrag);
  sb.addEventListener('pointerdown', (e) => {
    if (e.target !== sb) return;
    const rect = sb.getBoundingClientRect();
    setScroll(scrollTop + (e.clientY - rect.top < thumbTop ? -H : H));
  });

  let shownThumb = '';
  function updateScrollbar(): void {
    if (maxScroll <= 0) {
      if (sb.style.display !== 'none') sb.style.display = 'none';
      return;
    }
    trackH = Math.max(1, H - 8);
    thumbH = Math.max(28, (trackH * H) / contentH);
    thumbTop = (trackH - thumbH) * (maxScroll > 0 ? scrollTop / maxScroll : 0);
    const key = `${thumbH.toFixed(1)}|${thumbTop.toFixed(1)}`;
    if (key === shownThumb) return;
    shownThumb = key;
    sb.style.display = 'block';
    thumb.style.height = `${thumbH}px`;
    thumb.style.transform = `translateY(${thumbTop}px)`;
  }

  // ---- hover / tooltip ----
  function hideTip(): void {
    tip.style.display = 'none';
    tipShown = -1;
  }

  function showTip(idx: number): void {
    const t = toks[idx];
    if (t === undefined || pointer === null) return hideTip();
    if (tipShown !== idx) {
      tipShown = idx;
      tip.replaceChildren();
      const tok = document.createElement('div');
      tok.className = 'str-tip-tok';
      const sw = document.createElement('i');
      sw.style.background = KIND_COLOR[t.kind];
      tok.append(sw, JSON.stringify(t.text));
      tip.append(tok);
      const segOrd = layout.rowSeg[layout.tokRow[idx]];
      const rows: [string, string][] = [
        ['index', `#${idx.toLocaleString('en-US')}`],
        ['vocab id', String(t.id)],
        ['kind', KIND_LABEL[t.kind]],
        ['segment', layout.segLabel[segOrd] ?? KIND_LABEL[t.kind]],
        ['phase', t.phase === 'prefill' ? 'prefill (read)' : 'decode (generated)'],
      ];
      for (const [k, v] of rows) {
        const row = document.createElement('div');
        row.className = 'str-tip-row';
        const key = document.createElement('span');
        key.textContent = k;
        const val = document.createElement('b');
        val.textContent = v;
        row.append(key, val);
        tip.append(row);
      }
    }
    tip.style.display = 'block';
    const tw = tip.offsetWidth;
    const th = tip.offsetHeight;
    let tx = pointer.cx + 14;
    let ty = pointer.cy + 16;
    if (tx + tw > window.innerWidth - 8) tx = pointer.cx - tw - 14;
    if (ty + th > window.innerHeight - 8) ty = pointer.cy - th - 12;
    tip.style.left = `${Math.max(4, tx)}px`;
    tip.style.top = `${Math.max(4, ty)}px`;
  }

  /** Re-resolve the token under the pointer (called on pointer moves and whenever content under it shifts). */
  function updateHover(): void {
    if (pointer === null) return;
    const idx = layout.tokenAt(pointer.x, pointer.y + scrollTop);
    if (idx !== localHover) {
      localHover = idx;
      store.set({ hover: idx >= 0 ? idx : null });
    }
    if (idx >= 0) showTip(idx);
    else hideTip();
    canvas.style.cursor = idx >= 0 ? 'default' : 'auto';
  }

  let touch: { y: number } | null = null;
  canvas.addEventListener('pointermove', (e) => {
    const rect = canvas.getBoundingClientRect();
    if (e.pointerType === 'touch') {
      if (touch) {
        setScroll(scrollTop - (e.clientY - touch.y));
        touch.y = e.clientY;
      }
      return;
    }
    pointer = { x: e.clientX - rect.left, y: e.clientY - rect.top, cx: e.clientX, cy: e.clientY };
    updateHover();
  });
  canvas.addEventListener('pointerdown', (e) => {
    if (e.pointerType !== 'touch') return;
    canvas.setPointerCapture(e.pointerId);
    touch = { y: e.clientY };
  });
  const endTouch = (): void => {
    touch = null;
  };
  canvas.addEventListener('pointerup', endTouch);
  canvas.addEventListener('pointercancel', endTouch);
  canvas.addEventListener('pointerleave', (e) => {
    if (e.pointerType === 'touch') return;
    pointer = null;
    hideTip();
    if (localHover !== -1) {
      localHover = -1;
      store.set({ hover: null });
    }
  });

  store.subscribe((s, prev) => {
    if (s.hover !== prev.hover || s.layer !== prev.layer || s.head !== prev.head || s.mode !== prev.mode) dirty = true;
  });

  // ---- attention arcs ----
  function focusIndex(): number {
    const hv = store.get().hover;
    if (hv !== null && hv >= 0 && hv < toks.length) return hv;
    return toks.length - 1;
  }

  /** Top-K keys by attention weight (excluding the focus token itself). */
  function computeArcs(focus: number): void {
    arcs = [];
    arcFocus = focus;
    if (focus < 1) return;
    const s = store.get();
    const row = session.attentionRow(s.layer, s.head, focus);
    const idxs: number[] = [];
    const ws: number[] = [];
    const n = Math.min(focus, row.length);
    for (let j = 0; j < n; j++) {
      const w = row[j];
      if (ws.length === TOP_K && w <= ws[TOP_K - 1]) continue;
      let p = ws.length < TOP_K ? ws.length : TOP_K - 1;
      while (p > 0 && ws[p - 1] < w) {
        ws[p] = ws[p - 1];
        idxs[p] = idxs[p - 1];
        p--;
      }
      ws[p] = w;
      idxs[p] = j;
    }
    const max = ws[0] ?? 0;
    if (max <= 0) return;
    for (let k = 0; k < ws.length; k++) arcs.push({ idx: idxs[k], weight: ws[k], rel: ws[k] / max });
  }

  // ---- drawing ----
  function drawEmpty(): void {
    ctx.fillStyle = INK.muted;
    ctx.font = `12px ${FONT.body}`;
    ctx.textBaseline = 'middle';
    ctx.fillText('Press play to start. Tokens appear here as the model reads and writes them.', LEFT, 28);
  }

  function anchor(t: number): { x: number; y: number } {
    return { x: layout.tokX[t] + layout.tokW[t] / 2, y: layout.rowY[layout.tokRow[t]] - scrollTop };
  }

  const PILL_H = 18;
  const PILL_STEP = 21;
  const MAX_EDGE_LABELS = 4;

  /** Solid pill: raised fill, 1px rule border, kind-colored tick. The caller keeps it inside the panel. */
  function pill(text: string, px: number, cy: number, color: string, pw: number): void {
    const y = Math.round(cy - PILL_H / 2) + 0.5;
    const x = Math.round(px) + 0.5;
    ctx.fillStyle = INK.raised;
    ctx.fillRect(x, y, pw, PILL_H);
    ctx.strokeStyle = INK.rule;
    ctx.lineWidth = 1;
    ctx.strokeRect(x, y, pw, PILL_H);
    ctx.fillStyle = color;
    ctx.fillRect(x, y, 3, PILL_H);
    ctx.fillStyle = INK.text;
    ctx.font = CHIP_FONT;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(text, x + 8, cy + 0.5);
  }

  interface ArcDraw {
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    color: string;
    rel: number;
    label: { text: string; x: number; y: number; w: number } | null;
  }

  function drawArcs(): void {
    if (arcs.length === 0 || arcFocus < 0 || arcFocus >= layout.count) return;
    const fa = anchor(arcFocus);
    const srcOn = fa.y + LINE_H > 0 && fa.y < H;
    let topSlot = 0;
    let botSlot = 0;
    const prepared: ArcDraw[] = [];

    // Strongest first so edge-label slots go to the strongest arcs; at most MAX_EDGE_LABELS per edge, the rest are dropped.
    for (const arc of arcs) {
      if (arc.idx >= layout.count) continue;
      const ta = anchor(arc.idx);
      const tgtOn = ta.y + LINE_H > 0 && ta.y < H;
      if (!srcOn && !tgtOn && fa.y < 0 === ta.y < 0) continue; // both beyond the same edge
      const d: ArcDraw = {
        x0: fa.x,
        y0: srcOn ? fa.y + 1 : fa.y < 0 ? 4 : H - 4,
        x1: ta.x,
        y1: ta.y + 1,
        color: KIND_COLOR[toks[arc.idx].kind],
        rel: arc.rel,
        label: null,
      };
      if (!tgtOn) {
        const top = ta.y < 0;
        if ((top ? topSlot : botSlot) >= MAX_EDGE_LABELS) continue;
        const slot = top ? topSlot++ : botSlot++;
        const cy = top ? 6 + PILL_H / 2 + slot * PILL_STEP : H - 6 - PILL_H / 2 - slot * PILL_STEP;
        const c = measure(toks[arc.idx].text);
        const text = `${top ? '↑' : '↓'} #${arc.idx} "${c.lead}${c.body}${c.trail}" ${fmtWeight(arc.weight)}`;
        measureCtx.font = CHIP_FONT;
        const w = Math.min(W - 8, Math.ceil(measureCtx.measureText(text).width) + 14);
        measureCtx.font = CELL_FONT;
        let px = d.x1 + 8;
        if (px + w > W - 4) px = d.x1 - 8 - w;
        px = Math.max(4, Math.min(W - 4 - w, px));
        // keep the target dot clear of its own pill
        if (d.x1 > px - 6 && d.x1 < px + w + 6) d.x1 = px - 7 >= 4 ? px - 7 : px + w + 7;
        d.y1 = cy;
        d.label = { text, x: px, y: cy, w };
      }
      prepared.push(d);
    }

    // Pass 1: arcs and target dots, weakest first so the heaviest arc sits on top.
    for (let a = prepared.length - 1; a >= 0; a--) {
      const d = prepared[a];
      const dx = Math.abs(d.x1 - d.x0);
      const dy = Math.abs(d.y1 - d.y0);
      const peak = Math.max(14, Math.min(110, dx * 0.28 + dy * 0.12));
      ctx.strokeStyle = rgba(d.color, 0.22 + 0.7 * d.rel);
      ctx.lineWidth = 1 + 3 * d.rel;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(d.x0, d.y0);
      ctx.quadraticCurveTo((d.x0 + d.x1) / 2, Math.min(d.y0, d.y1) - 2 * peak, d.x1, d.y1);
      ctx.stroke();
      ctx.fillStyle = d.color;
      ctx.beginPath();
      ctx.arc(d.x1, d.y1, 2.2 + d.rel * 1.6, 0, Math.PI * 2);
      ctx.fill();
    }

    if (srcOn) {
      ctx.fillStyle = INK.text;
      ctx.beginPath();
      ctx.arc(fa.x, fa.y + 1, 2.4, 0, Math.PI * 2);
      ctx.fill();
    }

    // Pass 2: edge labels above everything else; each has its own row slot so they never overlap.
    for (const d of prepared) if (d.label) pill(d.label.text, d.label.x, d.label.y, d.color, d.label.w);
  }

  function outline(t: number, color: string, width: number, grow: number): void {
    const y = layout.rowY[layout.tokRow[t]] - scrollTop;
    if (y + LINE_H < 0 || y > H) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.strokeRect(layout.tokX[t] - grow + 0.5, y + 1.5 - grow, layout.tokW[t] - 1 + grow * 2, LINE_H - 3 + grow * 2);
  }

  function draw(now: number): void {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = INK.surface;
    ctx.fillRect(0, 0, W, H);
    ctx.font = CELL_FONT;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    const L = layout;
    if (L.count === 0) {
      drawEmpty();
      return;
    }

    const rowCount = L.rowCount;
    for (let r = L.rowAtY(scrollTop); r < rowCount; r++) {
      const y = L.rowY[r] - scrollTop;
      if (y > H) break;
      const seg = L.rowSeg[r];
      const segColor = KIND_COLOR[L.segKind[seg]];
      if (L.rowHeader[r]) {
        if (y + HEAD_H < 0) continue;
        const cy = y + HEAD_H - CHIP_H - 2;
        ctx.fillStyle = segColor;
        ctx.fillRect(RULE_X, cy, 2, HEAD_H - (cy - y));
        ctx.font = CHIP_FONT;
        const label = L.segLabel[seg];
        const cw = ctx.measureText(label).width + 12;
        ctx.beginPath();
        ctx.roundRect(LEFT - 2, cy, cw, CHIP_H, 3);
        ctx.fill();
        ctx.fillStyle = INK.ground;
        ctx.fillText(label, LEFT + 4, cy + CHIP_H / 2 + 0.5);
        ctx.font = CELL_FONT;
        continue;
      }
      if (y + LINE_H < 0) continue;
      ctx.fillStyle = segColor;
      ctx.fillRect(RULE_X, y, 2, LINE_H);
      const ty = y + LINE_H / 2 + 0.5;
      const end = L.rowEnd[r];
      for (let t = L.rowStart[r]; t < end; t++) {
        const tk = toks[t];
        const x = L.tokX[t];
        ctx.fillStyle = (t & 1) === 0 ? TINT_A[tk.kind] : TINT_B[tk.kind];
        ctx.fillRect(x, y + 1, L.tokW[t], LINE_H - 2);
        const c = measure(tk.text);
        const tx = x + PAD_X;
        if (c.lead) {
          ctx.fillStyle = INK.muted;
          ctx.fillText(c.lead, tx, ty);
        }
        if (c.body) {
          ctx.fillStyle = INK.text;
          ctx.fillText(c.body, tx + c.leadW, ty);
        }
        if (c.trail) {
          ctx.fillStyle = INK.muted;
          ctx.fillText(c.trail, tx + c.leadW + c.bodyW, ty);
        }
      }
    }

    // newest token: pulse, or a static outline under reduced motion
    const last = L.count - 1;
    const age = now - lastTokenTime;
    if (motion.matches || age >= PULSE_MS) {
      outline(last, KIND_COLOR[toks[last].kind], 1, 0);
    } else {
      const p = 1 - age / PULSE_MS;
      const y = L.rowY[L.tokRow[last]] - scrollTop;
      ctx.fillStyle = rgba(KIND_COLOR[toks[last].kind], 0.4 * p);
      ctx.fillRect(L.tokX[last] - 2, y - 1, L.tokW[last] + 4, LINE_H + 2);
      outline(last, rgba(KIND_COLOR[toks[last].kind], 0.4 + 0.6 * p), 1 + 1.5 * p, 1.5 * p);
    }
    const hv = store.get().hover;
    if (hv !== null && hv >= 0 && hv < L.count) outline(hv, INK.text, 1, 0);

    drawArcs();
  }

  // ---- events ----
  function onEvent(e: SessionEvent): void {
    switch (e.type) {
      case 'token': {
        const t = e.step.token;
        // Events can lag the session when the shell steps several times before forwarding; tokens already
        // covered by a rebuild carry an index below the current count and are skipped.
        if (t.index < toks.length) break;
        if (t.index > toks.length) {
          rebuild();
          break;
        }
        toks.push(t);
        if (W > 0) layout.append(t);
        lastTokenTime = performance.now();
        dirty = true;
        break;
      }
      case 'compact':
        rebuild();
        if (following) dirty = true;
        break;
      case 'reset':
        rebuild();
        following = true;
        scrollTop = 0;
        localHover = -1;
        hideTip();
        lastTokenTime = -Infinity;
        break;
      case 'done':
        dirty = true;
        break;
    }
  }

  function frame(): void {
    if ((window.devicePixelRatio || 1) !== dpr) resize();
    if (W === 0) return;
    const now = performance.now();

    const prevContent = contentH;
    contentH = layout.height + BOTTOM;
    maxScroll = Math.max(0, contentH - H);
    const prevScroll = scrollTop;
    scrollTop = following ? maxScroll : Math.max(0, Math.min(maxScroll, scrollTop));
    const moved = scrollTop !== prevScroll || contentH !== prevContent;
    if (moved) dirty = true;
    jump.hidden = following;

    const animating = !motion.matches && now - lastTokenTime < PULSE_MS;
    if (!dirty && !animating) return;

    if (moved && pointer !== null) updateHover();

    // arcs depend on focus/layer/head/new token (a hovered token's row is fixed under causal masking, so only the epoch matters)
    const focus = focusIndex();
    const s = store.get();
    const key = `${focus}|${s.layer}|${s.head}|${epoch}|${s.hover !== null && focus === s.hover ? 'h' : toks.length}`;
    if (key !== arcKey) {
      arcKey = key;
      computeArcs(focus);
    }

    dirty = false;
    draw(now);
    updateScrollbar();
  }

  rebuild();
  resize();
  return { onEvent, frame, resize };
}
