// Context bar: the context window as one horizontal strip, split into runs by segment kind.
//
// Everything drawn here is derived from the toy session's token list. Window sizes and the
// auto-compact threshold come from the session; none of it is Claude's real context accounting.

import type { Panel, SegmentKind, SessionAPI, SessionEvent, Store } from '../types';
import { SEGMENT_KINDS } from '../types';
import { FONT, INK, KIND_COLOR, KIND_LABEL } from '../theme';

/** Auto-compaction fires when the context reaches this fraction of the window (see SessionAPI.windowSize). */
const COMPACT_AT = 0.92;
const ANIM_MS = 400;
const NOTE_MS = 4000;
/** Windows at least this large get the magnified "zoom" row, since the fill is tiny at that scale. */
const ZOOM_MIN_WINDOW = 32768;
const LABEL_FONT = `10px ${FONT.mono}`;

interface Run {
  segId: number;
  kind: SegmentKind;
  label: string;
  /** index of the run's first token in the current context */
  start: number;
  count: number;
}

/** One run while the compaction animation interpolates old counts into new ones. */
interface AnimEntry {
  kind: SegmentKind;
  label: string;
  from: number;
  to: number;
}

interface DrawRun {
  kind: SegmentKind;
  label: string;
  count: number;
}

const STYLE_ID = 'ctx-style';
const CSS = `
.ctx-root{position:relative;display:flex;flex-direction:column;gap:4px;width:100%;height:100%;padding:2px 12px 8px;min-width:0;min-height:0;color:var(--text,${INK.text});font-family:${FONT.body}}
.ctx-readout{display:flex;align-items:baseline;gap:14px;height:15px;flex:none;overflow:hidden;white-space:nowrap;font:12px/15px ${FONT.mono};font-variant-numeric:tabular-nums;color:var(--muted,${INK.muted})}
.ctx-fill{color:var(--text,${INK.text})}
.ctx-note{margin-left:auto;padding:0 8px;border:1px solid var(--rule,${INK.rule});border-radius:4px;background:var(--raised,${INK.raised});color:var(--text,${INK.text});opacity:0;transition:opacity .25s}
.ctx-note.on{opacity:1}
.ctx-bar-wrap{position:relative;flex:1 1 0;min-height:30px}
.ctx-bar-wrap canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
.ctx-legend{display:flex;gap:6px;height:18px;flex:none;overflow-x:auto;overflow-y:hidden;flex-wrap:nowrap;scrollbar-width:none}
.ctx-legend::-webkit-scrollbar{display:none}
.ctx-chip{display:inline-flex;align-items:center;gap:5px;flex:none;height:18px;padding:0 8px 0 6px;border:1px solid var(--rule,${INK.rule});border-radius:9px;font:11px/16px ${FONT.body};color:var(--text,${INK.text});white-space:nowrap;transition:opacity .2s}
.ctx-chip.off{opacity:.38}
.ctx-sw{width:8px;height:8px;border-radius:2px;flex:none}
.ctx-chip b{font:400 11px/16px ${FONT.mono};font-variant-numeric:tabular-nums;color:var(--muted,${INK.muted})}
.ctx-tip{position:fixed;z-index:60;display:none;pointer-events:none;max-width:260px;padding:6px 9px;border:1px solid var(--rule,${INK.rule});border-radius:6px;background:var(--raised,${INK.raised});color:var(--text,${INK.text});font:11.5px/1.45 ${FONT.body}}
.ctx-tip strong{display:flex;align-items:center;gap:6px;font-weight:500}
.ctx-tip i{width:8px;height:8px;border-radius:2px;flex:none}
.ctx-tip span{display:block;color:var(--muted,${INK.muted});font:11px/1.45 ${FONT.mono};font-variant-numeric:tabular-nums}
@media (prefers-reduced-motion:reduce){.ctx-note,.ctx-chip{transition:none}}
`;

function injectStyle(): void {
  if (document.getElementById(STYLE_ID)) return;
  const s = document.createElement('style');
  s.id = STYLE_ID;
  s.textContent = CSS;
  document.head.append(s);
}

const fmt = (n: number): string => Math.round(n).toLocaleString('en-US');

function fmtPct(frac: number): string {
  const p = frac * 100;
  if (p === 0) return '0%';
  if (p < 0.1) return '<0.1%';
  if (p < 10) return `${p.toFixed(1)}%`;
  return `${Math.round(p)}%`;
}

const easeInOut = (t: number): number => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

export function mountContextBar(el: HTMLElement, session: SessionAPI, store: Store): Panel {
  injectStyle();

  // ---- DOM ----
  const root = document.createElement('div');
  root.className = 'ctx-root';

  const readout = document.createElement('div');
  readout.className = 'ctx-readout';
  const fillEl = document.createElement('span');
  fillEl.className = 'ctx-fill';
  const procEl = document.createElement('span');
  const phaseEl = document.createElement('span');
  const noteEl = document.createElement('span');
  noteEl.className = 'ctx-note';
  noteEl.setAttribute('role', 'status');
  readout.append(fillEl, procEl, phaseEl, noteEl);

  const wrap = document.createElement('div');
  wrap.className = 'ctx-bar-wrap';
  const canvas = document.createElement('canvas');
  canvas.setAttribute('aria-hidden', 'true');
  wrap.append(canvas);
  const ctx = canvas.getContext('2d')!;

  const legend = document.createElement('div');
  legend.className = 'ctx-legend';
  const chips = new Map<SegmentKind, { chip: HTMLElement; count: HTMLElement; shown: number }>();
  for (const kind of SEGMENT_KINDS) {
    const chip = document.createElement('span');
    chip.className = 'ctx-chip off';
    const sw = document.createElement('span');
    sw.className = 'ctx-sw';
    sw.style.background = KIND_COLOR[kind];
    const name = document.createElement('span');
    name.textContent = KIND_LABEL[kind];
    const count = document.createElement('b');
    count.hidden = true;
    chip.append(sw, name, count);
    legend.append(chip);
    chips.set(kind, { chip, count, shown: 0 });
  }

  const tip = document.createElement('div');
  tip.className = 'ctx-tip';

  root.append(readout, wrap, legend, tip);
  el.append(root);

  // ---- state ----
  let runs: Run[] = [];
  let total = 0;
  const kindCounts = new Map<SegmentKind, number>();
  let windowSize = session.windowSize;
  let finished = false;
  let anim: { t0: number; entries: AnimEntry[] } | null = null;
  let noteUntil = 0;
  let noteText = '';
  let hoverRun = -1;
  let hoverZoom = false;
  let pointerX = 0;
  let pointerY = 0;
  let dirty = true;
  let cssW = 0;
  let cssH = 0;
  let dpr = 1;
  const labelWidthCache = new Map<string, number>();
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let lastReadout = '';
  let lastProc = '';
  let lastPhase = '';

  // ---- run bookkeeping (incremental: appending a token touches only the last run) ----
  let labelById = new Map<number, string>();

  function labelFor(segId: number, kind: SegmentKind): string {
    let label = labelById.get(segId);
    if (label === undefined) {
      for (const s of session.segments()) labelById.set(s.id, s.label);
      label = labelById.get(segId) ?? KIND_LABEL[kind];
    }
    return label;
  }

  function addToken(segId: number, kind: SegmentKind): void {
    const last = runs[runs.length - 1];
    if (last !== undefined && last.segId === segId) last.count++;
    else runs.push({ segId, kind, label: labelFor(segId, kind), start: total, count: 1 });
    kindCounts.set(kind, (kindCounts.get(kind) ?? 0) + 1);
    total++;
  }

  function rebuild(): void {
    runs = [];
    total = 0;
    kindCounts.clear();
    labelById = new Map();
    for (const s of session.segments()) labelById.set(s.id, s.label);
    for (const t of session.tokens()) addToken(t.segmentId, t.kind);
  }

  // ---- sizing ----
  function resize(): void {
    const r = wrap.getBoundingClientRect();
    const w = Math.floor(r.width);
    const h = Math.floor(r.height);
    if (w <= 0 || h <= 0) return;
    dpr = window.devicePixelRatio || 1;
    cssW = w;
    cssH = h;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    dirty = true;
  }

  const ro = new ResizeObserver(() => resize());
  ro.observe(el);
  ro.observe(wrap);

  // ---- geometry ----
  const LABEL_H = 11; // strip above the bar holding the "auto-compact" label
  const ZOOM_H = 8;
  const ZOOM_GAP = 6;

  interface Geo {
    barX: number;
    barW: number;
    barY: number;
    barH: number;
    zoomOn: boolean;
    zoomY: number;
    zoomSpan: number;
  }

  function geometry(fill: number): Geo {
    const zoomOn = windowSize >= ZOOM_MIN_WINDOW;
    const reserve = zoomOn ? ZOOM_GAP + ZOOM_H : 0;
    const barH = Math.max(14, Math.min(30, cssH - LABEL_H - reserve));
    // Smallest power-of-two span (>= 512) that contains the fill with a little headroom; only grows until compaction/reset.
    let zoomSpan = 512;
    while (zoomSpan < fill * 1.08 && zoomSpan < windowSize) zoomSpan *= 2;
    zoomSpan = Math.min(zoomSpan, windowSize);
    return { barX: 0, barW: cssW, barY: LABEL_H, barH, zoomOn, zoomY: LABEL_H + barH + ZOOM_GAP, zoomSpan };
  }

  // ---- drawing ----
  function labelWidth(label: string): number {
    let w = labelWidthCache.get(label);
    if (w === undefined) {
      ctx.font = LABEL_FONT;
      w = ctx.measureText(label).width;
      labelWidthCache.set(label, w);
    }
    return w;
  }

  function hatch(x: number, y: number, w: number, h: number): void {
    if (w <= 0) return;
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
    ctx.strokeStyle = INK.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    const step = 6;
    const start = x - h - ((x - h) % step);
    for (let sx = start; sx < x + w + h; sx += step) {
      ctx.moveTo(sx, y + h);
      ctx.lineTo(sx + h, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  /** Draw runs as consecutive blocks over a span of `span` tokens mapped onto [x, x+w]. Returns end x of the fill. */
  function drawRuns(list: DrawRun[], span: number, x: number, y: number, w: number, h: number, labels: boolean, hi: number): number {
    const scale = w / span;
    let cursor = 0;
    for (let i = 0; i < list.length; i++) {
      const r = list[i];
      const x0 = x + cursor * scale;
      cursor += r.count;
      const x1 = x + cursor * scale;
      const rw = Math.max(1, x1 - x0 - 1); // 1px ground-colored gap after each run
      ctx.fillStyle = KIND_COLOR[r.kind];
      ctx.fillRect(x0, y, rw, h);
      if (labels && rw - 10 >= labelWidth(r.label)) {
        ctx.font = LABEL_FONT;
        ctx.textBaseline = 'middle';
        ctx.fillStyle = INK.ground;
        ctx.fillText(r.label, x0 + 5, y + h / 2 + 0.5);
      }
      if (i === hi) {
        ctx.fillStyle = 'rgba(255,255,255,0.22)';
        ctx.fillRect(x0, y, rw, h);
        ctx.strokeStyle = INK.text;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x0 + 0.75, y + 0.75, rw - 1.5, h - 1.5);
      }
    }
    return x + cursor * scale;
  }

  function currentDrawRuns(now: number): { list: DrawRun[]; animating: boolean } {
    if (anim !== null) {
      const t = Math.min(1, (now - anim.t0) / ANIM_MS);
      if (t < 1) {
        const e = easeInOut(t);
        const list: DrawRun[] = [];
        for (const a of anim.entries) {
          const count = a.from + (a.to - a.from) * e;
          if (count > 0.01) list.push({ kind: a.kind, label: a.label, count });
        }
        return { list, animating: true };
      }
      anim = null;
    }
    return { list: runs, animating: false };
  }

  function draw(now: number): boolean {
    if (cssW === 0) return false;
    const { list, animating } = currentDrawRuns(now);
    let fill = 0;
    for (const r of list) fill += r.count;
    const g = geometry(Math.max(fill, total));
    const { barX, barW, barY, barH } = g;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    // bar body: ground (shows through as the 1px gaps), hatch for the unfilled part, runs on top
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(barX, barY, barW, barH, 3);
    ctx.clip();
    ctx.fillStyle = INK.ground;
    ctx.fillRect(barX, barY, barW, barH);
    const fillEndX = drawRuns(list, windowSize, barX, barY, barW, barH, true, animating || hoverZoom ? -1 : hoverRun);
    hatch(fillEndX, barY, barX + barW - fillEndX, barH);
    ctx.restore();

    // focus token marker (set by hovering the token stream or clicking a run)
    const focus = store.get().hover;
    if (focus !== null && focus < total && !animating) {
      const fx = barX + ((focus + 0.5) / windowSize) * barW;
      ctx.fillStyle = INK.text;
      ctx.fillRect(Math.round(fx - 0.5), barY - 3, 1, barH + 6);
    }

    // auto-compact threshold
    const mx = Math.round(barX + COMPACT_AT * barW) + 0.5;
    ctx.save();
    ctx.strokeStyle = INK.muted;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(mx, 2);
    ctx.lineTo(mx, barY + barH + 2);
    ctx.stroke();
    ctx.restore();
    ctx.font = LABEL_FONT;
    ctx.textBaseline = 'top';
    ctx.textAlign = 'right';
    ctx.fillStyle = INK.muted;
    ctx.fillText('auto-compact', mx - 5, 0);
    ctx.textAlign = 'left';

    // zoom row
    if (g.zoomOn) {
      const zx = barX;
      const zw = barW;
      const zy = g.zoomY;
      const bracketX = barX + (g.zoomSpan / windowSize) * barW;
      ctx.strokeStyle = INK.rule;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(barX + 0.5, barY + barH);
      ctx.lineTo(zx + 0.5, zy);
      ctx.moveTo(bracketX - 0.5, barY + barH);
      ctx.lineTo(zx + zw - 0.5, zy);
      ctx.stroke();
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(zx, zy, zw, ZOOM_H, 2);
      ctx.clip();
      ctx.fillStyle = INK.ground;
      ctx.fillRect(zx, zy, zw, ZOOM_H);
      const zEnd = drawRuns(list, g.zoomSpan, zx, zy, zw, ZOOM_H, false, animating || !hoverZoom ? -1 : hoverRun);
      hatch(zEnd, zy, zx + zw - zEnd, ZOOM_H);
      ctx.restore();
      const k = windowSize / g.zoomSpan;
      const label = `zoomed ×${k < 10 ? k.toFixed(1) : Math.round(k)}`;
      ctx.font = LABEL_FONT;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'right';
      const lw = ctx.measureText(label).width;
      ctx.fillStyle = INK.surface;
      ctx.fillRect(zx + zw - lw - 10, zy - 1, lw + 8, ZOOM_H + 2);
      ctx.fillStyle = INK.muted;
      ctx.fillText(label, zx + zw - 6, zy + ZOOM_H / 2 + 0.5);
      ctx.textAlign = 'left';
    }
    return animating;
  }

  // ---- readout + legend (DOM, updated only when text changes) ----
  function updateReadout(now: number): void {
    const n = session.tokens().length;
    const fillText = `${fmt(n)} / ${fmt(windowSize)} tokens · ${fmtPct(n / windowSize)}`;
    if (fillText !== lastReadout) {
      fillEl.textContent = fillText;
      lastReadout = fillText;
    }
    const c = session.compactions();
    const procText = `${fmt(session.processed())} processed · ${c} ${c === 1 ? 'compaction' : 'compactions'}`;
    if (procText !== lastProc) {
      procEl.textContent = procText;
      lastProc = procText;
    }
    let phase: string;
    if (finished) phase = 'scenario finished';
    else if (n === 0) phase = 'empty context';
    else {
      const last = session.tokens()[n - 1];
      phase = last.phase === 'prefill' ? 'reading (prefill)' : 'generating (decode)';
    }
    if (phase !== lastPhase) {
      phaseEl.textContent = phase;
      lastPhase = phase;
    }
    const showNote = now < noteUntil;
    if (showNote && noteEl.textContent !== noteText) noteEl.textContent = noteText;
    noteEl.classList.toggle('on', showNote);

    for (const [kind, c2] of chips) {
      const cnt = kindCounts.get(kind) ?? 0;
      if (cnt !== c2.shown) {
        c2.shown = cnt;
        c2.chip.classList.toggle('off', cnt === 0);
        c2.count.hidden = cnt === 0;
        c2.count.textContent = fmt(cnt);
      }
    }
  }

  // ---- pointer interaction ----
  function runAtPointer(): number {
    const g = geometry(total);
    const rect = canvas.getBoundingClientRect();
    const x = pointerX - rect.left;
    const y = pointerY - rect.top;
    let pos: number;
    if (y >= g.barY - 2 && y <= g.barY + g.barH + 2) {
      pos = (x / cssW) * windowSize;
      hoverZoom = false;
    } else if (g.zoomOn && y >= g.zoomY - 3 && y <= g.zoomY + ZOOM_H + 3) {
      pos = (x / cssW) * g.zoomSpan;
      hoverZoom = true;
    } else return -1;
    if (pos < 0 || pos >= total) return -1;
    // binary search: last run whose start <= pos
    let lo = 0;
    let hi = runs.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (runs[mid].start <= pos) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  function showTip(): void {
    if (hoverRun < 0 || hoverRun >= runs.length || anim !== null) {
      tip.style.display = 'none';
      return;
    }
    const r = runs[hoverRun];
    tip.replaceChildren();
    const title = document.createElement('strong');
    const sw = document.createElement('i');
    sw.style.background = KIND_COLOR[r.kind];
    title.append(sw, r.label);
    const kindLine = document.createElement('span');
    kindLine.textContent = KIND_LABEL[r.kind];
    const sizeLine = document.createElement('span');
    sizeLine.textContent = `${fmt(r.count)} tokens · ${fmtPct(r.count / windowSize)} of window`;
    const posLine = document.createElement('span');
    posLine.textContent = `positions ${fmt(r.start)}–${fmt(r.start + r.count - 1)}`;
    tip.append(title, kindLine, sizeLine, posLine);
    tip.style.display = 'block';
    const tw = tip.offsetWidth;
    const th = tip.offsetHeight;
    let tx = pointerX + 14;
    let ty = pointerY + 16;
    if (tx + tw > window.innerWidth - 8) tx = pointerX - tw - 14;
    if (ty + th > window.innerHeight - 8) ty = pointerY - th - 12;
    tip.style.left = `${Math.max(4, tx)}px`;
    tip.style.top = `${Math.max(4, ty)}px`;
  }

  canvas.addEventListener('pointermove', (e) => {
    pointerX = e.clientX;
    pointerY = e.clientY;
    if (anim !== null) return;
    const idx = runAtPointer();
    if (idx !== hoverRun) {
      hoverRun = idx;
      dirty = true;
      canvas.style.cursor = idx >= 0 ? 'pointer' : 'default';
    }
    showTip();
  });
  canvas.addEventListener('pointerleave', () => {
    if (hoverRun !== -1) dirty = true;
    hoverRun = -1;
    tip.style.display = 'none';
  });
  canvas.addEventListener('click', (e) => {
    pointerX = e.clientX;
    pointerY = e.clientY;
    if (anim !== null) return;
    const idx = runAtPointer();
    if (idx >= 0) store.set({ hover: runs[idx].start });
  });

  store.subscribe((s, prev) => {
    if (s.hover !== prev.hover) dirty = true;
  });

  // ---- events ----
  function startCompactAnimation(prev: Run[]): void {
    const newById = new Map<number, Run>();
    for (const r of runs) newById.set(r.segId, r);
    const oldIds = new Set<number>();
    const entries: AnimEntry[] = [];
    let insertAt = -1;
    for (const p of prev) {
      oldIds.add(p.segId);
      const n = newById.get(p.segId);
      if (n !== undefined) entries.push({ kind: p.kind, label: p.label, from: p.count, to: n.count });
      else {
        if (insertAt < 0) insertAt = entries.length;
        entries.push({ kind: p.kind, label: p.label, from: p.count, to: 0 });
      }
    }
    const fresh: AnimEntry[] = [];
    for (const r of runs) if (!oldIds.has(r.segId)) fresh.push({ kind: r.kind, label: r.label, from: 0, to: r.count });
    entries.splice(insertAt < 0 ? entries.length : insertAt, 0, ...fresh);
    anim = { t0: performance.now(), entries };
    hoverRun = -1;
    tip.style.display = 'none';
  }

  function onEvent(e: SessionEvent): void {
    switch (e.type) {
      case 'token': {
        const t = e.step.token;
        // Events can lag the session when the shell steps several times before forwarding; tokens already
        // covered by an earlier rebuild carry an index below `total` and are skipped.
        if (t.index < total) break;
        if (t.index > total) rebuild();
        else addToken(t.segmentId, t.kind);
        finished = false;
        break;
      }
      case 'compact': {
        const prev = runs.map((r) => ({ ...r }));
        rebuild();
        finished = false;
        noteText = `Compacted: ${fmt(e.removedTokens)} tokens summarized`;
        noteUntil = performance.now() + NOTE_MS;
        if (!motion.matches) startCompactAnimation(prev);
        hoverRun = -1;
        break;
      }
      case 'reset':
        anim = null;
        rebuild();
        windowSize = session.windowSize;
        finished = false;
        noteUntil = 0;
        hoverRun = -1;
        tip.style.display = 'none';
        break;
      case 'done':
        finished = true;
        break;
    }
    dirty = true;
  }

  function frame(): void {
    const now = performance.now();
    if (session.windowSize !== windowSize) {
      windowSize = session.windowSize;
      dirty = true;
    }
    updateReadout(now);
    if (dirty || anim !== null) {
      dirty = false;
      draw(now);
    }
  }

  rebuild();
  resize();
  return { onEvent, frame, resize };
}
