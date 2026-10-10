import type { Panel, SessionAPI, StepResult, Store } from '../types';
import { KIND_COLOR } from '../theme';
import { formatBytes, formatGflop, formatInt, h, visible } from './util';

const MAX_ROWS = 10;

interface Row {
  li: HTMLLIElement;
  tok: HTMLElement;
  bar: HTMLElement;
  pct: HTMLElement;
}

// Candidates are illustrative (the toy model has no real vocabulary distribution). The stats combine
// real session counters with numbers computed from session.assumed, an explicitly ASSUMED large-model config.
export function mountDist(el: HTMLElement, session: SessionAPI, _store: Store): Panel {
  const state = h('p', { class: 'dist-state' });
  const rows: Row[] = [];
  const list = h('ul', { class: 'cands', 'aria-label': 'Next-token candidates' });
  for (let i = 0; i < MAX_ROWS; i++) {
    const tok = h('span', { class: 'cand-tok' });
    const fill = h('i');
    const bar = h('span', { class: 'cand-bar' }, fill);
    const pct = h('span', { class: 'cand-p' });
    const li = h('li', { class: 'cand', hidden: true }, tok, bar, pct);
    list.append(li);
    rows.push({ li, tok, bar: fill, pct });
  }
  const caption = h('p', { class: 'dist-cap' }, 'illustrative distribution');
  caption.hidden = true;

  const STATS = {
    pos: ['Position', 'Position of the latest token in the current context'],
    ctx: ['In context / window', 'Tokens in context / context window size'],
    proc: ['Processed total', 'Tokens processed this session, across compactions'],
    comp: ['Compactions', 'Times the context was compacted'],
    kv: ['KV cache (assumed)', 'KV cache size at the assumed large-model scale: tokens in context x bytes per token'],
    flops: ['Attention (assumed)', 'Attention FLOPs for this step at the assumed large-model scale'],
    ms: ['Toy engine', 'Wall time the toy engine in this tab spent on this step'],
  } as const;
  type StatKey = keyof typeof STATS;
  const stats = h('dl', { class: 'stats' });
  const statEls = {} as Record<StatKey, HTMLElement>;
  const shown: Partial<Record<StatKey, string>> = {};
  for (const key of Object.keys(STATS) as StatKey[]) {
    const dd = h('dd', {}, '\u2014');
    statEls[key] = dd;
    stats.append(h('div', { title: STATS[key][1] }, h('dt', {}, STATS[key][0]), dd));
  }
  const foot = h('p', { class: 'stats-foot' }, `Scale numbers: ${session.assumed.label}. The engine here is a toy.`);

  el.append(h('div', { class: 'dist' }, h('div', { class: 'dist-body' }, h('div', {}, state, list, caption), h('div', {}, stats, foot))));

  let last: StepResult | null = null;
  let dirty = true;
  const put = (key: StatKey, value: string) => {
    if (shown[key] === value) return;
    shown[key] = value;
    statEls[key].textContent = value;
  };

  function renderCandidates() {
    const step = last;
    for (const r of rows) r.li.hidden = true;
    caption.hidden = true;
    if (!step) {
      state.textContent = 'Press Play or Step. Generated tokens show their next-token candidates here.';
      return;
    }
    const cands = step.candidates;
    if (!cands) {
      state.textContent = 'Reading the prompt \u2014 no sampling during prefill';
      return;
    }
    const chosen = cands.findIndex((c) => c.text === step.token.text);
    state.replaceChildren('Generating position ', h('strong', { class: 'mono' }, String(step.token.index)));
    const n = Math.min(cands.length, MAX_ROWS);
    for (let i = 0; i < n; i++) {
      const r = rows[i];
      const c = cands[i];
      r.li.hidden = false;
      r.li.classList.toggle('is-chosen', i === chosen);
      r.li.style.setProperty('--c', KIND_COLOR[step.token.kind]);
      r.tok.textContent = visible(c.text);
      r.tok.title = JSON.stringify(c.text);
      r.bar.style.width = `${Math.max(0.5, c.prob * 100).toFixed(1)}%`;
      r.pct.textContent = `${(c.prob * 100).toFixed(1)}%`;
    }
    caption.hidden = false;
  }

  function renderStats() {
    const n = session.tokens().length;
    const win = session.windowSize;
    put('pos', n > 0 ? formatInt(n - 1) : '\u2014');
    put('ctx', `${formatInt(n)} / ${formatInt(win)}`);
    put('proc', formatInt(session.processed()));
    put('comp', formatInt(session.compactions()));
    put('kv', formatBytes(n * session.assumed.kvBytesPerToken));
    put('flops', n > 0 ? formatGflop(session.assumed.attnFlopsForStep(n)) : '\u2014');
    put('ms', last ? `${last.ms.toFixed(2)} ms` : '\u2014');
  }

  return {
    onEvent(e) {
      if (e.type === 'token') last = e.step;
      else if (e.type === 'reset') last = null;
      dirty = true;
    },
    frame() {
      if (!dirty) return;
      dirty = false;
      renderCandidates();
      renderStats();
    },
  };
}
