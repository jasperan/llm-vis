import type { Panel, SegmentKind, SessionAPI, Store } from '../types';
import { KIND_COLOR, KIND_LABEL } from '../theme';
import { h, visible } from './util';

// Forward pass for the focus token. Every number comes from the toy engine's real KV-cache attention
// (session.attentionRow); nothing here is derived from Claude.

/** Recomputing 24 rows is O(layers * heads * n * headDim); while tokens stream in, refresh at this cadence. */
const STREAM_REFRESH_MS = 90;

interface HeadCell {
  btn: HTMLButtonElement;
  fill: HTMLElement;
  pct: HTMLElement;
}

export function mountPipeline(el: HTMLElement, session: SessionAPI, store: Store): Panel {
  const { layers, heads, headDim } = session.config;

  // --- static structure ---
  const badge = h('span', { class: 'badge', 'data-phase': 'prefill' }, h('i'), h('span', {}, 'Reading'));
  const badgeText = badge.lastElementChild as HTMLElement;
  const focusInfo = h('span', {});
  const top = h('div', { class: 'pl-top' }, badge, focusInfo);

  const node = (label: string) => {
    const value = h('span', { class: 'pl-node-value' });
    const box = h('div', { class: 'pl-node' }, h('span', { class: 'pl-node-label' }, label), value);
    return { box, value };
  };
  const arrow = () => h('span', { class: 'pl-arrow', 'aria-hidden': 'true' });

  const tokenNode = node('Token');
  const idNode = node('Id');
  const embedNode = node('Embed');
  const outNode = node('Next');
  embedNode.value.textContent = `d=${heads * headDim}`;
  embedNode.box.title = 'Embedding plus position: one vector of this width per token';
  idNode.box.title = 'Vocabulary id of the token';

  // Token -> id -> embedding are stacked so the layer columns get the width.
  const inputs = h('div', { class: 'pl-in' }, tokenNode.box, idNode.box, embedNode.box);
  const outputs = h('div', { class: 'pl-in' }, outNode.box);
  const flow = h('div', { class: 'pl-flow' }, inputs, arrow());

  const layerHeads: HTMLButtonElement[] = [];
  const cells: HeadCell[][] = [];
  for (let l = 0; l < layers; l++) {
    const header = h('button', { class: 'pl-layer-h', type: 'button', title: `Layer ${l}: mean over heads`, 'aria-label': `Layer ${l}, mean over heads` }, `L${l}`);
    header.addEventListener('click', () => store.set({ layer: l, head: -1 }));
    layerHeads.push(header);
    const grid = h('div', { class: 'pl-grid' });
    const row: HeadCell[] = [];
    for (let hd = 0; hd < heads; hd++) {
      const fill = h('span', { class: 'pl-fill' });
      const pct = h('span', { class: 'pl-pct' });
      const btn = h('button', { class: 'pl-head', type: 'button' }, fill, pct);
      btn.addEventListener('click', () => store.set({ layer: l, head: hd }));
      grid.append(btn);
      row.push({ btn, fill, pct });
    }
    cells.push(row);
    flow.append(h('div', { class: 'pl-layer' }, header, grid), arrow());
  }
  flow.append(outputs);

  const legend = h(
    'p',
    { class: 'pl-legend' },
    'Cell = one head. Bar: attention spread. Border: kind of its top token (hover for the token). Click to inspect.',
  );
  const root = h('div', { class: 'pl is-empty' }, top, flow, legend);
  el.append(root);

  // --- state ---
  let dirty = true;
  let urgent = true;
  let selectionDirty = true;
  let lastCompute = 0;

  store.subscribe((s, prev) => {
    if (s.hover !== prev.hover) {
      dirty = true;
      urgent = true;
    }
    if (s.layer !== prev.layer || s.head !== prev.head) selectionDirty = true;
    if (s.playing !== prev.playing) badge.dataset.live = String(s.playing);
  });
  badge.dataset.live = String(store.get().playing);

  const focusIndex = (): number => {
    const n = session.tokens().length;
    if (n === 0) return -1;
    const hv = store.get().hover;
    return hv !== null && hv >= 0 && hv < n ? hv : n - 1;
  };

  function applySelection() {
    const { layer, head } = store.get();
    for (let l = 0; l < layers; l++) {
      layerHeads[l].classList.toggle('is-selected', head === -1 && layer === l);
      for (let hd = 0; hd < heads; hd++) {
        const on = layer === l && head === hd;
        cells[l][hd].btn.classList.toggle('is-selected', on);
        cells[l][hd].btn.setAttribute('aria-pressed', String(on));
      }
    }
  }

  function clearCells() {
    for (let l = 0; l < layers; l++) {
      for (let hd = 0; hd < heads; hd++) {
        const c = cells[l][hd];
        c.fill.style.width = '0';
        c.pct.textContent = '';
        c.btn.style.borderColor = '';
        c.btn.title = `Layer ${l}, head ${hd}`;
        c.btn.setAttribute('aria-label', `Layer ${l}, head ${hd}: no data yet`);
      }
    }
  }

  function render() {
    const toks = session.tokens();
    const f = focusIndex();
    if (f < 0) {
      root.classList.add('is-empty');
      badge.dataset.phase = 'prefill';
      badgeText.textContent = 'Idle';
      focusInfo.textContent = 'Press Play or Step to run the first token.';
      for (const n of [tokenNode, idNode, outNode]) n.value.textContent = '';
      tokenNode.box.style.borderColor = '';
      clearCells();
      return;
    }
    root.classList.remove('is-empty');
    const t = toks[f];
    badge.dataset.phase = t.phase;
    badgeText.textContent = t.phase === 'prefill' ? 'Reading' : 'Generating';
    badge.title = t.phase === 'prefill' ? 'Prefill: the model reads this token as input' : 'Decode: the model generates this token';
    focusInfo.replaceChildren(
      `${store.get().hover !== null ? 'Hovered' : 'Latest'} token `,
      h('span', { class: 'mono' }, `#${f}`),
      ` · ${KIND_LABEL[t.kind].toLowerCase()}`,
    );

    tokenNode.value.textContent = visible(t.text);
    tokenNode.value.title = JSON.stringify(t.text);
    tokenNode.box.style.borderColor = KIND_COLOR[t.kind];
    idNode.value.textContent = `#${t.id}`;
    const next = toks[f + 1];
    outNode.value.textContent = next ? visible(next.text) : '\u2026';
    outNode.value.title = next ? JSON.stringify(next.text) : 'Not produced yet';
    outNode.box.title = next ? (next.phase === 'prefill' ? 'Next token (given input)' : 'Next token (generated)') : 'Next token (not produced yet)';

    const lnN = Math.log(f + 1);
    for (let l = 0; l < layers; l++) {
      for (let hd = 0; hd < heads; hd++) {
        const row = session.attentionRow(l, hd, f);
        let best = 0;
        let ent = 0;
        for (let j = 0; j < row.length; j++) {
          const p = row[j];
          if (p > row[best]) best = j;
          if (p > 0) ent -= p * Math.log(p);
        }
        const norm = lnN > 0 ? Math.min(1, ent / lnN) : 0;
        const top = toks[best];
        const w = row[best];
        const kind: SegmentKind = top.kind;
        const c = cells[l][hd];
        c.fill.style.width = `${(norm * 100).toFixed(1)}%`;
        c.pct.textContent = String(Math.round(w * 100));
        c.btn.style.borderColor = KIND_COLOR[kind];
        const info = session.heads[l * heads + hd];
        const bits = ent / Math.LN2;
        const maxBits = lnN / Math.LN2;
        c.btn.title =
          `Layer ${l}, head ${hd}${info ? ` · ${info.name}` : ''}\n` +
          `Most attended: ${JSON.stringify(top.text)} (#${best}, ${KIND_LABEL[kind].toLowerCase()}) at ${(w * 100).toFixed(1)}%\n` +
          `Entropy ${bits.toFixed(2)} of ${maxBits.toFixed(2)} bits` +
          (info ? `\n${info.description}` : '');
        c.btn.setAttribute(
          'aria-label',
          `Layer ${l}, head ${hd}: most attends to ${JSON.stringify(top.text)}, ${Math.round(w * 100)} percent, entropy ${Math.round(norm * 100)} percent of maximum`,
        );
      }
    }
  }

  return {
    onEvent(e) {
      dirty = true;
      // Plain tokens may be throttled while streaming; compact/reset/done change what indices mean.
      if (e.type !== 'token') urgent = true;
    },
    frame() {
      if (selectionDirty) {
        selectionDirty = false;
        applySelection();
      }
      if (!dirty) return;
      const now = performance.now();
      if (!urgent && now - lastCompute < STREAM_REFRESH_MS) return;
      dirty = false;
      urgent = false;
      lastCompute = now;
      render();
    },
    // DOM layout; nothing to measure.
  };
}
