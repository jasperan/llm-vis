import type { Panel, SegmentKind, SessionAPI, Store, ViewState } from '../types';
import { KIND_COLOR, KIND_LABEL } from '../theme';
import { h } from './util';

export interface ControlHooks {
  step(): void;
  reset(id?: string): void;
  setFastPrefill(on: boolean): void;
  inject(kind: SegmentKind, text: string): void;
  setWindow(n: number): void;
}

const WINDOW_SIZES = [2048, 4096, 8192, 200000];
const INJECT_KINDS: readonly SegmentKind[] = ['user', 'tool_result', 'memory', 'skills', 'system'];
const MODES: readonly { id: ViewState['mode']; label: string }[] = [
  { id: 'kv-cache', label: 'KV cache' },
  { id: 'full-recompute', label: 'Full recompute' },
];

// Speed is a log slider: position 0..300 maps to 1..1000 tokens per second.
const SPEED_STEPS_PER_DECADE = 100;
const speedToSlider = (tps: number) => Math.round(Math.log10(Math.max(1, tps)) * SPEED_STEPS_PER_DECADE);
const sliderToSpeed = (v: number) => Math.min(1000, Math.max(1, Math.round(10 ** (v / SPEED_STEPS_PER_DECADE))));

function windowOption(n: number): HTMLOptionElement {
  return h('option', { value: String(n), text: n.toLocaleString('en-US') });
}

export function mountControls(el: HTMLElement, session: SessionAPI, store: Store, hooks: ControlHooks): Panel {
  // --- scenario, transport ---
  const scenario = h('select', { id: 'ctl-scenario', 'aria-label': 'Scenario' });
  for (const s of session.scenarios) scenario.append(h('option', { value: s.id, text: s.title }));
  const syncScenario = () => {
    scenario.value = session.scenarioId;
    scenario.title = session.scenarios.find((s) => s.id === session.scenarioId)?.description ?? '';
  };
  syncScenario();
  scenario.addEventListener('change', () => hooks.reset(scenario.value));

  const play = h('button', { class: 'btn btn-primary', type: 'button', 'aria-keyshortcuts': 'Space' });
  const stepBtn = h('button', { class: 'btn', type: 'button', 'aria-keyshortcuts': 'ArrowRight', title: 'Process one token (right arrow)' }, 'Step');
  const resetBtn = h('button', { class: 'btn', type: 'button', 'aria-keyshortcuts': 'R', title: 'Restart the scenario (R)' }, 'Reset');
  const togglePlay = () => store.set({ playing: !store.get().playing });
  play.addEventListener('click', togglePlay);
  stepBtn.addEventListener('click', () => hooks.step());
  resetBtn.addEventListener('click', () => hooks.reset(session.scenarioId));

  // --- speed ---
  const speed = h('input', {
    id: 'ctl-speed',
    type: 'range',
    min: '0',
    max: String(3 * SPEED_STEPS_PER_DECADE),
    step: '1',
    'aria-label': 'Speed in tokens per second',
  });
  const speedOut = h('output', { for: 'ctl-speed' });
  speed.addEventListener('input', () => store.set({ tokensPerSecond: sliderToSpeed(Number(speed.value)) }));

  // --- fast prefill ---
  const fast = h('input', { class: 'switch', type: 'checkbox', role: 'switch', checked: true });
  fast.addEventListener('change', () => hooks.setFastPrefill(fast.checked));

  // --- window size ---
  const windowSel = h('select', { id: 'ctl-window', 'aria-label': 'Context window size in tokens' });
  const syncWindow = () => {
    const cur = session.windowSize;
    if (!WINDOW_SIZES.includes(cur) && !windowSel.querySelector(`option[value="${cur}"]`)) windowSel.append(windowOption(cur));
    windowSel.value = String(cur);
  };
  for (const n of WINDOW_SIZES) windowSel.append(windowOption(n));
  syncWindow();
  windowSel.addEventListener('change', () => hooks.setWindow(Number(windowSel.value)));

  // --- mode ---
  const modeBtns = MODES.map((m) => {
    const b = h('button', { type: 'button', 'data-mode': m.id }, m.label);
    b.addEventListener('click', () => store.set({ mode: m.id }));
    return b;
  });
  const modeSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Attention computation mode' }, ...modeBtns);

  // --- add to context popover ---
  const addBtn = h('button', { class: 'btn', type: 'button', 'aria-expanded': 'false', 'aria-controls': 'ctl-popover' }, 'Add to context');
  const kindSel = h('select', { id: 'ctl-kind', 'aria-label': 'Kind of text to add' });
  for (const k of INJECT_KINDS) kindSel.append(h('option', { value: k, text: KIND_LABEL[k] }));
  const kindDot = h('span', { class: 'kind-dot', 'aria-hidden': 'true' });
  const syncDot = () => kindDot.style.setProperty('--c', KIND_COLOR[kindSel.value as SegmentKind]);
  syncDot();
  kindSel.addEventListener('change', syncDot);
  const text = h('textarea', {
    id: 'ctl-inject-text',
    rows: '4',
    placeholder: 'Text the model should read next',
    'aria-label': 'Text to add to the context',
    spellcheck: 'false',
  });
  const submit = h('button', { class: 'btn btn-primary', type: 'button', disabled: true }, 'Add to context');
  const status = h('p', { class: 'popover-status', role: 'status' });
  const popover = h(
    'div',
    { class: 'popover', id: 'ctl-popover', hidden: true, role: 'group', 'aria-label': 'Add text to the context' },
    h('p', { class: 'popover-note' }, 'The text is queued as its own segment and read right after the current token.'),
    h('div', { class: 'popover-row' }, h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Kind'), kindSel), kindDot),
    text,
    h('div', { class: 'popover-row' }, submit),
    status,
  );
  const addWrap = h('div', { class: 'add-wrap' }, addBtn, popover);

  const setPopover = (open: boolean) => {
    popover.hidden = !open;
    addBtn.setAttribute('aria-expanded', String(open));
    if (open) text.focus();
  };
  addBtn.addEventListener('click', () => setPopover(popover.hidden !== false));
  text.addEventListener('input', () => {
    submit.disabled = text.value.trim().length === 0;
    status.textContent = '';
  });
  submit.addEventListener('click', () => {
    const body = text.value.trim();
    if (body.length === 0) return;
    hooks.inject(kindSel.value as SegmentKind, body);
    text.value = '';
    submit.disabled = true;
    status.textContent = `Queued as ${KIND_LABEL[kindSel.value as SegmentKind].toLowerCase()}.`;
  });
  document.addEventListener('pointerdown', (e) => {
    if (!popover.hidden && e.target instanceof Node && !addWrap.contains(e.target)) setPopover(false);
  });
  addWrap.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !popover.hidden) {
      e.stopPropagation();
      setPopover(false);
      addBtn.focus();
    }
  });

  // --- keyboard shortcuts ---
  document.addEventListener('keydown', (e) => {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    if (document.querySelector('dialog[open]')) return;
    const t = e.target instanceof HTMLElement ? e.target : null;
    const typing = t !== null && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));
    if (typing) return;
    if (e.key === ' ') {
      // A focused button would also fire its own click on Space.
      if (t?.tagName === 'BUTTON') return;
      e.preventDefault();
      togglePlay();
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      hooks.step();
    } else if (e.key === 'r' || e.key === 'R') {
      e.preventDefault();
      hooks.reset(session.scenarioId);
    }
  });

  // --- state -> DOM ---
  const render = (s: ViewState) => {
    play.textContent = s.playing ? 'Pause' : 'Play';
    play.setAttribute('aria-label', s.playing ? 'Pause' : 'Play');
    speedOut.textContent = `${s.tokensPerSecond} tok/s`;
    if (sliderToSpeed(Number(speed.value)) !== s.tokensPerSecond) speed.value = String(speedToSlider(s.tokensPerSecond));
    for (const b of modeBtns) b.setAttribute('aria-pressed', String(b.dataset.mode === s.mode));
  };
  render(store.get());
  store.subscribe(render);

  hooks.setFastPrefill(fast.checked);

  const field = (label: string, control: HTMLElement) =>
    h('label', { class: 'field' }, h('span', { class: 'field-label' }, label), control);

  el.append(
    h('div', { class: 'ctl-group' }, field('Scenario', scenario), play, stepBtn, resetBtn),
    h(
      'div',
      { class: 'ctl-group' },
      h('div', { class: 'field' }, h('span', { class: 'field-label' }, 'Speed'), h('div', { class: 'speed' }, speed, speedOut)),
      h(
        'label',
        { class: 'switch-field' },
        fast,
        h('span', { class: 'switch-name' }, 'Fast prefill'),
        h('span', { class: 'switch-cap' }, 'real models read the prompt in parallel'),
      ),
    ),
    h(
      'div',
      { class: 'ctl-group' },
      field('Window (tokens)', windowSel),
      h('div', { class: 'field' }, h('span', { class: 'field-label' }, 'Attention mode'), modeSeg),
      addWrap,
    ),
  );

  return {
    onEvent(e) {
      if (e.type === 'reset') {
        syncScenario();
        syncWindow();
      }
    },
  };
}
