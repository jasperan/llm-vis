// Attention panel: the causal attention matrix of the TOY engine for the selected layer/head.
//
// Honesty note: the matrix shows weights computed by the in-browser toy transformer (real softmax(QKᵀ/√d) over a
// real KV cache, hand-wired heads). It is not Claude's attention: Claude's weights and architecture are not public.
//
// How it works
//  - HeatBuffer owns the matrix state: raw weights per (binned) cell, per-row maxima, and a packed RGBA pixel buffer.
//    Rows are only ever appended. When n tokens exceed the available pixels, rows/cols are binned (bin size is a power
//    of two) and every cell keeps the MAX of the weights that fall into it, so sparse spikes survive. Doubling the bin
//    size re-pools the stored cells in place; no engine calls are needed.
//  - The panel paints rows lazily in frame() with a ~6 ms budget: after a reset/compact/layer/head change the buffer is
//    cleared and refilled top→bottom (a time-sliced rebuild). In steady state that same loop paints just the new row.
//  - Contrast changes only recolor stored values; they never call the engine.
//  - Full-recompute mode additionally sweeps every row through session.attentionRow, max-pools it exactly like the
//    buffer and compares with the buffered cell: causal masking means the answer never changes.

import type { Panel, SegmentKind, SessionAPI, SessionEvent, Store, Token } from '../types';
import { FONT, HEAT_LUT, INK, KIND_COLOR, KIND_LABEL } from '../theme';

export type Contrast = 'log' | 'linear' | 'sqrt' | 'rowmax';

// ---------------------------------------------------------------------------------------------------------------
// Pixel packing

function hexRgb(hex: string): [number, number, number] {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

const IS_LE = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
function pack(r: number, g: number, b: number): number {
  return (IS_LE ? (255 << 24) | (b << 16) | (g << 8) | r : (r << 24) | (g << 16) | (b << 8) | 255) >>> 0;
}

/** Heat ramp as packed 32-bit pixels. */
const LUT32 = (() => {
  const l = new Uint32Array(256);
  for (let i = 0; i < 256; i++) l[i] = pack(HEAT_LUT[i * 3], HEAT_LUT[i * 3 + 1], HEAT_LUT[i * 3 + 2]);
  return l;
})();
const GROUND32 = (() => {
  const [r, g, b] = hexRgb(INK.ground);
  return pack(r, g, b);
})();

// ---------------------------------------------------------------------------------------------------------------
// Matrix buffer (DOM-free so it can be tested headlessly)

export class HeatBuffer {
  /** capacity: cells per side */
  S = 0;
  /** log2 of tokens per cell */
  shift = 0;
  /** number of token rows painted so far */
  filled = 0;
  vals = new Float32Array(0);
  rowMax = new Float32Array(0);
  pixels = new Uint32Array(0);
  private tmp = new Float32Array(0);
  private dirtyMin = 1 << 30;
  private dirtyMax = -1;
  private dirtyCols = 0;

  init(S: number, n: number): void {
    this.S = S;
    this.vals = new Float32Array(S * S);
    this.rowMax = new Float32Array(S);
    this.pixels = new Uint32Array(S * S);
    this.tmp = new Float32Array(S);
    this.clear(n);
  }

  static shiftFor(n: number, S: number): number {
    let s = 0;
    while (((n - 1) >> s) >= S) s++;
    return s;
  }

  clear(n: number): void {
    this.vals.fill(0);
    this.rowMax.fill(0);
    this.pixels.fill(GROUND32);
    this.tmp.fill(0);
    this.filled = 0;
    this.shift = HeatBuffer.shiftFor(n, this.S);
    this.markAllDirty();
  }

  /** number of cells per side needed to show n tokens at the current bin size */
  cells(n: number): number {
    return Math.min(this.S, Math.max(1, (n + (1 << this.shift) - 1) >> this.shift));
  }

  private markAllDirty(): void {
    this.dirtyMin = 0;
    this.dirtyMax = this.S - 1;
    this.dirtyCols = this.S;
  }

  private markRow(R: number): void {
    if (R < this.dirtyMin) this.dirtyMin = R;
    if (R > this.dirtyMax) this.dirtyMax = R;
    if (R + 1 > this.dirtyCols) this.dirtyCols = R + 1;
  }

  /** Region of the pixel buffer changed since the last call (for putImageData), or null. */
  takeDirty(): { y: number; h: number; w: number } | null {
    if (this.dirtyMax < 0) return null;
    const d = { y: this.dirtyMin, h: this.dirtyMax - this.dirtyMin + 1, w: Math.min(this.S, this.dirtyCols) };
    this.dirtyMin = 1 << 30;
    this.dirtyMax = -1;
    this.dirtyCols = 0;
    return d;
  }

  private recolorRow(R: number, contrast: Contrast): void {
    const { vals, pixels, S } = this;
    const base = R * S;
    const rm = this.rowMax[R];
    if (contrast === 'rowmax') {
      const sc = rm > 0 ? 255 / rm : 0;
      for (let k = 0; k <= R; k++) {
        let t = ((vals[base + k] * sc) + 0.5) | 0;
        if (t > 255) t = 255;
        pixels[base + k] = LUT32[t];
      }
    } else if (contrast === 'log') {
      // log10(w) from [-3.5, 0] mapped to [0, 255]; w = 0 (masked or empty) maps to the darkest color.
      const k = 255 / 3.5 / Math.LN10;
      for (let c = 0; c <= R; c++) {
        const w = vals[base + c];
        let t = w > 0 ? (Math.log(w) * k + 255 + 0.5) | 0 : 0;
        if (t < 0) t = 0;
        else if (t > 255) t = 255;
        pixels[base + c] = LUT32[t];
      }
    } else if (contrast === 'sqrt') {
      for (let k = 0; k <= R; k++) {
        let t = (Math.sqrt(vals[base + k]) * 255 + 0.5) | 0;
        if (t > 255) t = 255;
        pixels[base + k] = LUT32[t];
      }
    } else {
      for (let k = 0; k <= R; k++) {
        let t = (vals[base + k] * 255 + 0.5) | 0;
        if (t > 255) t = 255;
        pixels[base + k] = LUT32[t];
      }
    }
  }

  /** Recolor every painted cell row (contrast change, or after re-pooling). */
  recolor(contrast: Contrast): void {
    if (this.filled === 0) return;
    this.pixels.fill(GROUND32);
    const rows = ((this.filled - 1) >> this.shift) + 1;
    for (let R = 0; R < rows; R++) this.recolorRow(R, contrast);
    this.markAllDirty();
  }

  /** Double the bin size: max-pool 2×2 cells in place. */
  private rebin(contrast: Contrast): void {
    const { vals, rowMax, S } = this;
    const nb = 2 << this.shift;
    const newCells = Math.max(1, Math.ceil(this.filled / nb));
    for (let R = 0; R < newCells; R++) {
      const r0 = 2 * R * S;
      const hasR1 = 2 * R + 1 < S;
      const r1 = r0 + S;
      for (let C = 0; C <= R; C++) {
        const c0 = 2 * C;
        let m = vals[r0 + c0];
        if (c0 + 1 < S && vals[r0 + c0 + 1] > m) m = vals[r0 + c0 + 1];
        if (hasR1) {
          if (vals[r1 + c0] > m) m = vals[r1 + c0];
          if (c0 + 1 < S && vals[r1 + c0 + 1] > m) m = vals[r1 + c0 + 1];
        }
        vals[R * S + C] = m;
      }
      let rm = rowMax[2 * R];
      if (hasR1 && rowMax[2 * R + 1] > rm) rm = rowMax[2 * R + 1];
      rowMax[R] = rm;
    }
    vals.fill(0, newCells * S);
    rowMax.fill(0, newCells);
    this.shift++;
    this.recolor(contrast);
  }

  /**
   * Append token row i (must equal `filled`). `row` has length i+1. Returns true if the bin size doubled
   * (the host then has to rebuild its kind bands).
   */
  addRow(i: number, row: Float32Array, contrast: Contrast): boolean {
    let rebinned = false;
    while ((i >> this.shift) >= this.S) {
      this.rebin(contrast);
      rebinned = true;
    }
    const { vals, S, shift } = this;
    const R = i >> shift;
    const base = R * S;
    let rm = this.rowMax[R];
    for (let j = 0; j <= i; j++) {
      const v = row[j];
      const idx = base + (j >> shift);
      if (v > vals[idx]) {
        vals[idx] = v;
        if (v > rm) rm = v;
      }
    }
    this.rowMax[R] = rm;
    this.recolorRow(R, contrast);
    this.markRow(R);
    this.filled = i + 1;
    return rebinned;
  }

  /**
   * Full-recompute verification. Feed freshly recomputed rows in order (0..end-1). Pools them like addRow does and,
   * whenever a cell row is complete, compares it with the buffered cells.
   * Returns 0 while a bin is still accumulating, 1 when a completed bin matched the buffer, 2 when it differed.
   */
  sweepRow(i: number, row: Float32Array, end: number): 0 | 1 | 2 {
    const { tmp, shift, S } = this;
    for (let j = 0; j <= i; j++) {
      const k = j >> shift;
      if (row[j] > tmp[k]) tmp[k] = row[j];
    }
    const next = i + 1;
    if ((next & ((1 << shift) - 1)) !== 0 && next !== end) return 0;
    const R = i >> shift;
    const base = R * S;
    let same = true;
    for (let k = 0; k <= R; k++) {
      if (tmp[k] !== this.vals[base + k]) same = false;
      tmp[k] = 0;
    }
    return same ? 1 : 2;
  }

  /** Discard any half-accumulated sweep bin. */
  sweepReset(): void {
    this.tmp.fill(0);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Panel

const BAND = 6; // css px, kind strips
const GAP = 2;
const STRIP_H = 28; // css px, newest-row bar chart
const NARROW_PX = 620; // below this panel width the side column moves under the matrix
const SIDE_MIN = 220; // css px, minimum width of the side column
const BODY_GAP = 14;
const LEFT_GAP = 4;
const FRAME_BUDGET_MS = 6.5;
const GLOW_MS = 700;

const KIND_RGB = Object.fromEntries(
  (Object.keys(KIND_COLOR) as SegmentKind[]).map((k) => [k, hexRgb(KIND_COLOR[k])]),
) as Record<SegmentKind, [number, number, number]>;

const CONTRASTS: { id: Contrast; label: string; title: string }[] = [
  { id: 'log', label: 'log', title: 'Color follows log10(weight) from 0.0003 to 1. Shows diffuse heads and small weights.' },
  { id: 'linear', label: 'linear', title: 'Color = weight. Faithful, but long rows look dark.' },
  { id: 'sqrt', label: 'sqrt', title: 'Color = √weight. Lifts small weights.' },
  { id: 'rowmax', label: 'row max', title: 'Each row is scaled so its largest weight is brightest.' },
];

const STYLE_ID = 'att-style';
function injectStyle(): void {
  if (document.getElementById(STYLE_ID)) return;
  const s = document.createElement('style');
  s.id = STYLE_ID;
  s.textContent = `
.att-root{--a-ground:var(--ground,${INK.ground});--a-surface:var(--surface,${INK.surface});--a-raised:var(--raised,${INK.raised});--a-rule:var(--rule,${INK.rule});--a-text:var(--text,${INK.text});--a-muted:var(--muted,${INK.muted});
  position:relative;box-sizing:border-box;width:100%;height:100%;min-height:0;display:flex;flex-direction:column;gap:6px;padding:6px 12px 10px;
  color:var(--a-text);font-family:${FONT.body};font-size:12px;overflow:hidden}
.att-framed{padding:10px 12px;background:var(--a-surface);border:1px solid var(--a-rule);border-radius:6px}
.att-head{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px}
.att-title{margin:0;font-family:${FONT.display};font-weight:600;font-size:15px;letter-spacing:.01em;color:var(--a-text)}
.att-group{display:flex;align-items:center;gap:6px}
.att-lab{color:var(--a-muted);font-size:11px}
.att-seg{display:inline-flex;border:1px solid var(--a-rule);border-radius:4px;overflow:hidden;background:var(--a-ground)}
.att-seg button{all:unset;box-sizing:border-box;cursor:pointer;padding:2px 7px;font-family:${FONT.mono};font-size:11px;line-height:16px;color:var(--a-muted);background:transparent;border-right:1px solid var(--a-rule)}
.att-seg button:last-child{border-right:0}
.att-seg button:hover{background:var(--a-raised);color:var(--a-text)}
.att-seg button:focus-visible{outline:1px solid var(--a-text);outline-offset:-1px}
.att-seg button.att-on{background:var(--a-raised);color:var(--a-text);box-shadow:inset 0 -2px 0 var(--a-text)}
.att-body{flex:1 1 0;min-height:0;display:flex;flex-direction:row;gap:${BODY_GAP}px}
.att-left{flex:0 0 auto;min-width:0;min-height:0;display:flex;flex-direction:column;gap:${LEFT_GAP}px}
.att-side{flex:1 1 0;min-width:0;min-height:0;overflow:auto;display:flex;flex-direction:column;gap:10px}
.att-narrow{flex-direction:column}
.att-narrow .att-left{flex:1 1 0;width:100%}
.att-narrow .att-side{flex:0 0 auto;overflow:visible}
.att-desc{min-height:16px;color:var(--a-muted);line-height:1.4}
.att-desc b{display:block;color:var(--a-text);font-weight:500}
.att-matwrap{position:relative;flex:1 1 0;min-height:120px}
.att-matwrap canvas{position:absolute;left:0;top:0;display:block}
.att-empty{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;text-align:center;padding:16px;color:var(--a-muted);pointer-events:none}
.att-empty[hidden]{display:none}
.att-tip{position:absolute;z-index:2;pointer-events:none;white-space:pre;padding:5px 7px;background:var(--a-raised);border:1px solid var(--a-rule);border-radius:4px;font-family:${FONT.mono};font-size:11px;line-height:1.4;color:var(--a-text);font-variant-numeric:tabular-nums}
.att-tip[hidden]{display:none}
.att-stat{display:flex;flex-direction:column;gap:3px;font-family:${FONT.mono};font-size:11px;line-height:1.4;color:var(--a-muted);font-variant-numeric:tabular-nums}
.att-strip{display:block;flex:none}
.att-focus{font-family:${FONT.mono};font-size:11px;line-height:1.4;color:var(--a-muted);font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.att-focus b{display:block;color:var(--a-text);font-weight:500}
.att-top{display:flex;flex-direction:column;gap:3px;min-height:16px;font-family:${FONT.mono};font-size:11px;color:var(--a-text);font-variant-numeric:tabular-nums}
.att-top span{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
.att-top i{display:inline-block;flex:none;width:8px;height:8px;border-radius:2px}
.att-top em{font-style:normal;color:var(--a-muted)}
`;
  document.head.appendChild(s);
}

function el$<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

/** Make whitespace visible and clip long tokens. */
function showTok(t: string, max = 14): string {
  let s = t.replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/ /g, '·');
  if (s.length > max) s = s.slice(0, max - 1) + '…';
  return s;
}

function fmtW(v: number): string {
  if (v === 0) return '0';
  return v < 1e-4 ? v.toExponential(1) : v.toFixed(4);
}

interface Sweep {
  i: number;
  end: number;
  changed: number;
}

export function mountAttention(el: HTMLElement, session: SessionAPI, store: Store): Panel {
  injectStyle();
  const cfg = session.config;
  const buf = new HeatBuffer();
  const reducedMotion = (): boolean =>
    typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---- DOM -------------------------------------------------------------------------------------------------
  const root = el$('div', el.closest('.panel') ? 'att-root' : 'att-root att-framed');
  const head = el$('div', 'att-head');
  head.appendChild(el$('h2', 'att-title', 'Attention'));

  const group = (label: string): { wrap: HTMLElement; seg: HTMLElement } => {
    const wrap = el$('div', 'att-group');
    wrap.appendChild(el$('span', 'att-lab', label));
    const seg = el$('div', 'att-seg');
    wrap.appendChild(seg);
    head.appendChild(wrap);
    return { wrap, seg };
  };
  const btn = (seg: HTMLElement, label: string, title: string, onClick: () => void): HTMLButtonElement => {
    const b = el$('button', undefined, label);
    b.type = 'button';
    b.title = title;
    b.addEventListener('click', onClick);
    seg.appendChild(b);
    return b;
  };

  const layerBtns: HTMLButtonElement[] = [];
  const headBtns: HTMLButtonElement[] = []; // index 0 = mean, 1.. = H0..
  const contrastBtns: HTMLButtonElement[] = [];
  let contrast: Contrast = 'log';

  const gLayer = group('Layer');
  for (let l = 0; l < cfg.layers; l++) {
    layerBtns.push(btn(gLayer.seg, `L${l}`, `Layer ${l}`, () => store.set({ layer: l })));
  }
  const gHead = group('Head');
  headBtns.push(btn(gHead.seg, 'mean', 'Mean over all heads of this layer', () => store.set({ head: -1 })));
  for (let h = 0; h < cfg.heads; h++) {
    headBtns.push(btn(gHead.seg, `H${h}`, '', () => store.set({ head: h })));
  }
  const gContrast = group('Contrast');
  for (const c of CONTRASTS) {
    contrastBtns.push(
      btn(gContrast.seg, c.label, c.title, () => {
        if (contrast === c.id) return;
        contrast = c.id;
        syncControls();
        if (buf.S) {
          buf.recolor(contrast);
          needDraw = true;
        }
      }),
    );
  }

  const desc = el$('div', 'att-desc');
  const body = el$('div', 'att-body');
  const left = el$('div', 'att-left');
  const sideCol = el$('div', 'att-side');
  const matWrap = el$('div', 'att-matwrap');
  const matCv = el$('canvas');
  const emptyEl = el$('div', 'att-empty', 'Press play or step to feed the first token.');
  const tip = el$('div', 'att-tip');
  tip.hidden = true;
  matWrap.append(matCv, emptyEl, tip);
  const stat = el$('div', 'att-stat');
  const statL = el$('span');
  const statR = el$('span');
  stat.append(statL, statR);
  const stripCv = el$('canvas', 'att-strip');
  const focusEl = el$('div', 'att-focus');
  const topEl = el$('div', 'att-top');
  left.append(matWrap, stripCv);
  sideCol.append(desc, stat, focusEl, topEl);
  body.append(left, sideCol);
  root.append(head, body);
  el.appendChild(root);

  const ctx = matCv.getContext('2d')!;
  const sctx = stripCv.getContext('2d')!;

  // ---- state -----------------------------------------------------------------------------------------------
  let dpr = 1;
  let W = 0;
  let H = 0;
  let SW = 0; // strip css width
  let side = 0;
  let mx = 0;
  let my = 0;
  let n = 0;
  let epoch = 0;
  let needDraw = true;
  let pendingRebuild = true;
  let rebuildActive = false;
  let resizeTimer: number | undefined;

  // offscreen matrix + bands
  let offCv: HTMLCanvasElement | null = null;
  let offCtx: CanvasRenderingContext2D | null = null;
  let img: ImageData | null = null;
  let topCv: HTMLCanvasElement | null = null;
  let leftCv: HTMLCanvasElement | null = null;
  const px1 = new ImageData(1, 1);

  // glow / sweep
  let glowRow = -1;
  let glowT0 = 0;
  let sweep: Sweep | null = null;
  let sweepRestart = false;
  let sweepResult: { rows: number; end: number; changed: number } | null = null;
  let kvRows = 1;

  // pointer
  let ptr: { x: number; y: number; r: number; k: number; valid: boolean } | null = null;

  // row cache for the focus token
  let rowCache = new Float32Array(1024);
  let cacheIdx = -1;
  let cacheEpoch = -1;
  let stripKey = '';

  let lastStatL = '';
  let lastStatR = '';
  let lastTip = '';

  // ---- controls --------------------------------------------------------------------------------------------
  function syncControls(): void {
    const s = store.get();
    layerBtns.forEach((b, l) => b.classList.toggle('att-on', l === s.layer));
    headBtns.forEach((b, i) => {
      b.classList.toggle('att-on', i - 1 === s.head);
      if (i > 0) {
        const info = session.heads[s.layer * cfg.heads + i - 1];
        b.title = info ? `${info.name}: ${info.description}` : `Head ${i - 1}`;
      }
    });
    contrastBtns.forEach((b, i) => b.classList.toggle('att-on', CONTRASTS[i].id === contrast));
    desc.textContent = '';
    if (s.head < 0) {
      desc.textContent = `Mean of all ${cfg.heads} heads in layer L${s.layer}.`;
    } else {
      const info = session.heads[s.layer * cfg.heads + s.head];
      if (info) {
        desc.append(el$('b', undefined, `L${s.layer}·H${s.head} ${info.name}`), ` — ${info.description}`);
      }
    }
  }

  // ---- buffers ---------------------------------------------------------------------------------------------
  function bandKind(k: number, toks: readonly Token[]): SegmentKind {
    const b = 1 << buf.shift;
    const t = toks[Math.min(toks.length - 1, k * b + (b >> 1))];
    return t.kind;
  }

  function rebuildBands(): void {
    if (!img || !topCv || !leftCv) return;
    const toks = session.tokens();
    const c = buf.cells(toks.length);
    const S = buf.S;
    const top = new ImageData(S, 1);
    const left = new ImageData(1, S);
    const tu = new Uint32Array(top.data.buffer);
    const lu = new Uint32Array(left.data.buffer);
    if (toks.length > 0) {
      for (let k = 0; k < c; k++) {
        const [r, g, b] = KIND_RGB[bandKind(k, toks)];
        const p = pack(r, g, b);
        tu[k] = p;
        lu[k] = p;
      }
    }
    topCv.getContext('2d')!.putImageData(top, 0, 0);
    leftCv.getContext('2d')!.putImageData(left, 0, 0);
  }

  function setBand(k: number, kind: SegmentKind): void {
    if (!topCv || !leftCv) return;
    const [r, g, b] = KIND_RGB[kind];
    px1.data[0] = r;
    px1.data[1] = g;
    px1.data[2] = b;
    px1.data[3] = 255;
    topCv.getContext('2d')!.putImageData(px1, k, 0);
    leftCv.getContext('2d')!.putImageData(px1, 0, k);
  }

  function resetDerived(): void {
    epoch++;
    sweep = null;
    sweepRestart = false;
    glowRow = -1;
    stripKey = '';
    cacheIdx = -1;
    rebuildActive = true;
    needDraw = true;
  }

  function allocBuffers(S: number): void {
    n = session.tokens().length;
    buf.init(S, n);
    offCv = el$('canvas');
    offCv.width = S;
    offCv.height = S;
    offCtx = offCv.getContext('2d')!;
    img = new ImageData(new Uint8ClampedArray(buf.pixels.buffer), S, S);
    topCv = el$('canvas');
    topCv.width = S;
    topCv.height = 1;
    leftCv = el$('canvas');
    leftCv.width = 1;
    leftCv.height = S;
    flushPixels();
    rebuildBands();
    resetDerived();
    pendingRebuild = false;
  }

  function doRebuild(): void {
    n = session.tokens().length;
    buf.clear(n);
    flushPixels();
    rebuildBands();
    resetDerived();
    pendingRebuild = false;
  }

  function flushPixels(): void {
    const d = buf.takeDirty();
    if (d && offCtx && img) offCtx.putImageData(img, 0, 0, 0, d.y, d.w, d.h);
  }

  function desiredS(): number {
    const dev = side * dpr;
    if (dev < 8) return 0;
    return Math.min(1024, Math.max(64, Math.ceil(dev / 32) * 32));
  }

  function fitCanvas(cv: HTMLCanvasElement, c2: CanvasRenderingContext2D, w: number, h: number, setStyle: boolean): void {
    if (setStyle) {
      cv.style.width = `${w}px`;
      cv.style.height = `${h}px`;
    }
    const pw = Math.max(1, Math.round(w * dpr));
    const ph = Math.max(1, Math.round(h * dpr));
    if (cv.width !== pw) cv.width = pw;
    if (cv.height !== ph) cv.height = ph;
    c2.setTransform(pw / Math.max(1, w), 0, 0, ph / Math.max(1, h), 0, 0);
  }

  function resize(): void {
    dpr = window.devicePixelRatio || 1;
    const bodyW = body.clientWidth;
    const bodyH = body.clientHeight;
    if (bodyW === 0 || bodyH === 0) return;
    const narrow = bodyW < NARROW_PX;
    body.classList.toggle('att-narrow', narrow);
    if (narrow) {
      left.style.width = '';
    } else {
      const availH = bodyH - STRIP_H - LEFT_GAP;
      const sq = Math.floor(Math.min(availH, bodyW - SIDE_MIN - BODY_GAP)) - BAND - GAP;
      left.style.width = `${Math.max(0, sq) + BAND + GAP}px`;
    }
    W = Math.max(0, matWrap.clientWidth);
    H = Math.max(0, matWrap.clientHeight);
    if (W === 0 || H === 0) return;
    side = Math.max(0, Math.floor(Math.min(W, H)) - BAND - GAP);
    mx = BAND + GAP;
    my = BAND + GAP;
    SW = side;
    stripCv.style.marginLeft = `${mx}px`;
    fitCanvas(matCv, ctx, W, H, true);
    fitCanvas(stripCv, sctx, SW, STRIP_H, true);
    stripKey = '';
    needDraw = true;
    const want = desiredS();
    if (want === 0) return;
    if (buf.S === 0) {
      allocBuffers(want);
    } else if (want !== buf.S) {
      clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(() => {
        resizeTimer = undefined;
        const w2 = desiredS();
        if (w2 !== 0 && w2 !== buf.S) allocBuffers(w2);
      }, 200);
    }
  }

  // ---- focus row -------------------------------------------------------------------------------------------
  function focusIndex(): number {
    if (n === 0) return -1;
    const hv = store.get().hover;
    return hv === null ? n - 1 : Math.max(0, Math.min(hv, n - 1));
  }

  function cacheRow(idx: number, row: Float32Array): void {
    if (rowCache.length < row.length) rowCache = new Float32Array(Math.max(row.length, rowCache.length * 2));
    rowCache.set(row);
    cacheIdx = idx;
    cacheEpoch = epoch;
  }

  function getRow(idx: number): Float32Array {
    if (cacheIdx !== idx || cacheEpoch !== epoch) {
      const s = store.get();
      cacheRow(idx, session.attentionRow(s.layer, s.head, idx));
    }
    return rowCache.subarray(0, idx + 1);
  }

  // ---- drawing ---------------------------------------------------------------------------------------------
  function drawMain(now: number): boolean {
    ctx.clearRect(0, 0, W, H);
    if (n === 0 || side <= 0 || !buf.S || !offCv || !topCv || !leftCv) return false;
    const c = buf.cells(n);
    const cs = side / c;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(offCv, 0, 0, c, c, mx, my, side, side);
    ctx.drawImage(topCv, 0, 0, c, 1, mx, my - GAP - BAND, side, BAND);
    ctx.drawImage(leftCv, 0, 0, 1, c, mx - GAP - BAND, my, BAND, side);
    ctx.lineWidth = 1;
    ctx.strokeStyle = INK.rule;
    ctx.strokeRect(mx - 0.5, my - 0.5, side + 1, side + 1);
    // causal boundary
    ctx.beginPath();
    ctx.moveTo(mx, my);
    ctx.lineTo(mx + side, my + side);
    ctx.stroke();

    let animating = false;
    const reduced = reducedMotion();
    const mode = store.get().mode;

    // hover row outline (from any panel)
    const hv = store.get().hover;
    if (hv !== null && hv < n) {
      const r = hv >> buf.shift;
      ctx.fillStyle = 'rgba(221,226,240,0.10)';
      ctx.fillRect(mx, my + r * cs, (r + 1) * cs, Math.max(cs, 2));
      ctx.strokeStyle = 'rgba(221,226,240,0.9)';
      ctx.strokeRect(mx + 0.5, my + r * cs + 0.5, Math.max(0, (r + 1) * cs - 1), Math.max(cs, 2) - 1);
    }

    // crosshair
    if (ptr && ptr.valid) {
      ctx.fillStyle = 'rgba(221,226,240,0.35)';
      ctx.fillRect(mx, my + (ptr.r + 0.5) * cs - 0.5, side, 1);
      ctx.fillRect(mx + (ptr.k + 0.5) * cs - 0.5, my, 1, side);
    }

    // newest-row glow (kv-cache mode)
    if (!reduced && mode === 'kv-cache' && glowRow >= 0) {
      const a = 1 - (now - glowT0) / GLOW_MS;
      if (a > 0) {
        const r = glowRow >> buf.shift;
        ctx.fillStyle = `rgba(255,236,200,${(a * 0.55).toFixed(3)})`;
        ctx.fillRect(mx, my + r * cs, (r + 1) * cs, Math.max(cs, 2));
        animating = true;
      }
    }

    // sweep scanline (full-recompute mode)
    if (!reduced && mode === 'full-recompute' && sweep) {
      const r = Math.min(c - 1, sweep.i >> buf.shift);
      const y = my + (r + 0.5) * cs;
      ctx.fillStyle = 'rgba(255,236,200,0.12)';
      ctx.fillRect(mx, my, side, Math.max(0, y - my));
      ctx.fillStyle = 'rgba(255,236,200,0.95)';
      ctx.fillRect(mx, y - 0.75, side, 1.5);
      animating = true;
    }
    return animating;
  }

  function updateTooltip(): void {
    if (!ptr || !ptr.valid || n === 0) {
      if (!tip.hidden) tip.hidden = true;
      lastTip = '';
      return;
    }
    const toks = session.tokens();
    const b = 1 << buf.shift;
    const qi = Math.min(n - 1, ptr.r * b + (b >> 1));
    const ki = Math.min(n - 1, ptr.k * b + (b >> 1));
    const q = toks[qi];
    const k = toks[ki];
    const lines: string[] = [];
    lines.push(`query #${qi} “${showTok(q.text, 20)}” · ${KIND_LABEL[q.kind]}`);
    lines.push(`key   #${ki} “${showTok(k.text, 20)}” · ${KIND_LABEL[k.kind]}`);
    if (ptr.k > ptr.r) {
      lines.push('masked: a token cannot attend to later tokens');
    } else if (ptr.r * b >= buf.filled) {
      lines.push('not computed yet');
    } else {
      const v = buf.vals[ptr.r * buf.S + ptr.k];
      if (b === 1) lines.push(`weight ${fmtW(v)}`);
      else lines.push(`max weight in ${b}×${b} block: ${fmtW(v)}`);
    }
    const text = lines.join('\n');
    if (text !== lastTip) {
      tip.textContent = text;
      lastTip = text;
    }
    tip.hidden = false;
    const tw = tip.offsetWidth;
    const th = tip.offsetHeight;
    let tx = ptr.x + 14;
    let ty = ptr.y + 14;
    if (tx + tw > W) tx = Math.max(0, ptr.x - tw - 10);
    if (ty + th > H) ty = Math.max(0, ptr.y - th - 10);
    tip.style.left = `${tx}px`;
    tip.style.top = `${ty}px`;
  }

  function drawStrip(): void {
    const idx = focusIndex();
    const s = store.get();
    const key = `${epoch}|${idx}|${s.layer}|${s.head}|${SW}|${dpr}`;
    if (key === stripKey) return;
    stripKey = key;
    sctx.clearRect(0, 0, SW, STRIP_H);
    topEl.textContent = '';
    if (idx < 0 || SW <= 0) {
      focusEl.textContent = 'No token yet';
      return;
    }
    const toks = session.tokens();
    const row = getRow(idx);
    const m = idx + 1;
    // top-3 and max
    let a0 = -1;
    let a1 = -1;
    let a2 = -1;
    for (let j = 0; j < m; j++) {
      const v = row[j];
      if (a0 < 0 || v > row[a0]) {
        a2 = a1;
        a1 = a0;
        a0 = j;
      } else if (a1 < 0 || v > row[a1]) {
        a2 = a1;
        a1 = j;
      } else if (a2 < 0 || v > row[a2]) {
        a2 = j;
      }
    }
    const maxW = row[a0] > 0 ? row[a0] : 1;
    const nCols = Math.max(1, Math.min(m, Math.floor(SW / 2)));
    const colW = SW / nCols;
    const barW = colW > 3 ? colW - 1 : Math.max(1, colW);
    const usable = STRIP_H - 2;
    for (let c = 0; c < nCols; c++) {
      const j0 = Math.floor((c * m) / nCols);
      const j1 = Math.max(j0 + 1, Math.floor(((c + 1) * m) / nCols));
      let best = j0;
      for (let j = j0 + 1; j < j1; j++) if (row[j] > row[best]) best = j;
      const h = Math.max(row[best] > 0 ? 1 : 0, (row[best] / maxW) * usable);
      sctx.fillStyle = KIND_COLOR[toks[best].kind];
      sctx.fillRect(c * colW, STRIP_H - 1 - h, barW, h);
    }
    sctx.fillStyle = INK.rule;
    sctx.fillRect(0, STRIP_H - 1, SW, 1);

    focusEl.textContent = '';
    focusEl.append(
      el$('b', undefined, `Query #${idx} “${showTok(toks[idx].text, 18)}”`),
      ` · ${m} key${m === 1 ? '' : 's'} · tallest bar ${fmtW(row[a0])}`,
    );
    for (const j of [a0, a1, a2]) {
      if (j < 0) continue;
      const sp = el$('span');
      const sw = el$('i');
      sw.style.background = KIND_COLOR[toks[j].kind];
      sp.append(sw, `#${j} “${showTok(toks[j].text, 10)}” `, el$('em', undefined, fmtW(row[j])));
      topEl.appendChild(sp);
    }
  }

  function setText(which: 'L' | 'R', text: string): void {
    if (which === 'L') {
      if (text !== lastStatL) {
        statL.textContent = text;
        lastStatL = text;
      }
    } else if (text !== lastStatR) {
      statR.textContent = text;
      lastStatR = text;
    }
  }

  function updateStatus(): void {
    const b = 1 << buf.shift;
    let l = `${n} token${n === 1 ? '' : 's'}`;
    if (b > 1) l += ` · each cell = max over ${b}×${b} tokens`;
    if (n > 0 && buf.filled < n) l += ` · building ${Math.floor((buf.filled / n) * 100)}%`;
    setText('L', l);
    const mode = store.get().mode;
    if (mode === 'kv-cache') {
      setText('R', `kv-cache · rows computed this step: ${kvRows} · reused from cache: ${Math.max(0, n - kvRows)}`);
    } else if (sweep) {
      setText('R', `full recompute · rows recomputed this step: ${sweep.i} of ${sweep.end} · changed: ${sweep.changed}`);
    } else if (sweepResult) {
      setText(
        'R',
        `full recompute · rows recomputed this step: ${sweepResult.rows} of ${sweepResult.end} · changed: ${sweepResult.changed}`,
      );
    } else {
      setText('R', 'full recompute · waiting for the next token');
    }
  }

  // ---- sweep -----------------------------------------------------------------------------------------------
  function runSweep(tEnd: number): void {
    if (!sweep) return;
    const s = store.get();
    const b = 1 << buf.shift;
    while (sweep.i < sweep.end && performance.now() < tEnd) {
      const row = session.attentionRow(s.layer, s.head, sweep.i);
      const r = buf.sweepRow(sweep.i, row, sweep.end);
      if (r === 2) sweep.changed += (sweep.i & (b - 1)) + 1;
      sweep.i++;
    }
    if (sweep.i >= sweep.end) {
      sweepResult = { rows: sweep.i, end: sweep.end, changed: sweep.changed };
      sweep = null;
    }
    needDraw = true;
  }

  // ---- frame -----------------------------------------------------------------------------------------------
  function frame(): void {
    if (!buf.S) resize();
    if (!buf.S) return;
    const t0 = performance.now();
    if (pendingRebuild) doRebuild();
    const toks = session.tokens();
    if (toks.length < buf.filled) doRebuild();
    n = toks.length;

    emptyEl.hidden = n > 0;
    if (n === 0) {
      rebuildActive = false;
      ctx.clearRect(0, 0, W, H);
      tip.hidden = true;
      sweep = null;
      sweepRestart = false;
      setText('L', '0 tokens');
      setText('R', '');
      drawStrip();
      return;
    }

    // paint pending rows within the time budget
    const wasRebuilding = rebuildActive;
    const tEnd = t0 + FRAME_BUDGET_MS;
    const s = store.get();
    let painted = 0;
    let lastRow: Float32Array | null = null;
    let lastIdx = -1;
    while (buf.filled < n && (painted === 0 || performance.now() < tEnd)) {
      const i = buf.filled;
      const row = session.attentionRow(s.layer, s.head, i);
      if (buf.addRow(i, row, contrast)) rebuildBands();
      else {
        const b = 1 << buf.shift;
        const m = i & (b - 1);
        if (m === 0 || m === b >> 1) setBand(i >> buf.shift, toks[i].kind);
      }
      lastRow = row;
      lastIdx = i;
      painted++;
    }
    if (lastRow) cacheRow(lastIdx, lastRow);
    if (painted > 0) {
      flushPixels();
      needDraw = true;
      if (!wasRebuilding) {
        kvRows = painted;
        glowRow = lastIdx;
        glowT0 = performance.now();
      }
    }
    if (buf.filled >= n) rebuildActive = false;

    // full-recompute sweep
    if (s.mode === 'full-recompute') {
      if (sweepRestart) {
        sweep = null;
        if (buf.filled === n) {
          buf.sweepReset();
          sweep = { i: 0, end: n, changed: 0 };
          sweepRestart = false;
        }
      }
      if (sweep) runSweep(Math.max(performance.now() + 1.5, t0 + FRAME_BUDGET_MS));
    }

    const glowing = glowRow >= 0 && performance.now() - glowT0 < GLOW_MS && !reducedMotion();
    needDraw = needDraw || glowing || sweep !== null ? drawMain(performance.now()) : false;
    updateTooltip();
    updateStatus();
    drawStrip();
  }

  // ---- pointer ---------------------------------------------------------------------------------------------
  matCv.addEventListener('pointermove', (e) => {
    if (n === 0 || side <= 0 || !buf.S) return;
    const rect = matCv.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const c = buf.cells(n);
    const cs = side / c;
    const inside = x >= mx && x < mx + side && y >= my && y < my + side;
    if (!inside) {
      leave();
      return;
    }
    const r = Math.min(c - 1, Math.floor((y - my) / cs));
    const k = Math.min(c - 1, Math.floor((x - mx) / cs));
    ptr = { x, y, r, k, valid: true };
    const b = 1 << buf.shift;
    const idx = Math.min(n - 1, r * b + (b >> 1));
    if (store.get().hover !== idx) store.set({ hover: idx });
    needDraw = true;
    updateTooltip();
  });
  function leave(): void {
    const had = ptr !== null;
    ptr = null;
    tip.hidden = true;
    lastTip = '';
    needDraw = true;
    if (had && store.get().hover !== null) store.set({ hover: null });
  }
  matCv.addEventListener('pointerleave', leave);

  // ---- wiring ----------------------------------------------------------------------------------------------
  store.subscribe((s, p) => {
    if (s.layer !== p.layer || s.head !== p.head) {
      syncControls();
      pendingRebuild = true;
    }
    if (s.hover !== p.hover) {
      needDraw = true;
      if (s.hover === null && ptr) ptr = null;
    }
    if (s.mode !== p.mode) {
      sweep = null;
      sweepRestart = false;
      needDraw = true;
    }
  });

  const ro = new ResizeObserver(() => resize());
  ro.observe(el);
  ro.observe(matWrap);

  syncControls();
  resize();

  return {
    onEvent(e: SessionEvent): void {
      if (e.type === 'token') {
        if (store.get().mode === 'full-recompute') sweepRestart = true;
      } else if (e.type === 'compact' || e.type === 'reset') {
        pendingRebuild = true;
        sweepResult = null;
      }
    },
    frame,
    resize,
  };
}
