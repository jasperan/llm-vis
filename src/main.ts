import '@fontsource/bricolage-grotesque/600.css';
import '@fontsource/bricolage-grotesque/800.css';
import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/500.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import './styles.css';

import { createSession } from './engine/session';
import { createStore } from './store';
import { mountAttention } from './viz/attention';
import { mountContextBar } from './viz/contextBar';
import { mountStream } from './viz/stream';
import { mountControls } from './ui/controls';
import { mountPipeline } from './ui/pipeline';
import { mountDist } from './ui/dist';
import type { Panel, SessionAPI, SessionEvent, Store } from './types';

// Honesty note: everything on this page is computed by a small toy transformer running in the browser.
// Claude's weights, tokenizer and architecture are not public and are not shown here.

/** Most tokens processed in a single animation frame, whatever the speed setting. */
const MAX_STEPS_PER_FRAME = 64;
/** With fast prefill on, a prefill token costs this fraction of a decode token's time budget. */
const PREFILL_COST = 1 / 8;
/** Longest frame delta we honor; a backgrounded tab must not release a burst of tokens on return. */
const MAX_DT_S = 0.1;

declare global {
  interface Window {
    __llmvis?: { session: SessionAPI; store: Store };
  }
}

function mustGet(id: string): HTMLElement {
  const node = document.getElementById(id);
  if (!node) throw new Error(`llm-vis: missing #${id} in index.html`);
  return node;
}

const session = createSession();
const store = createStore({ layer: 0, head: -1, hover: null, mode: 'kv-cache', playing: false, tokensPerSecond: 40 });

const panels: Panel[] = [];
let fastPrefill = true;
let budget = 0;

function dispatch(e: SessionEvent): void {
  for (const p of panels) p.onEvent(e);
}

function drawFrame(): void {
  for (const p of panels) p.frame?.();
}

panels.push(
  mountContextBar(mustGet('context-bar'), session, store),
  mountStream(mustGet('stream'), session, store),
  mountAttention(mustGet('attention'), session, store),
  mountPipeline(mustGet('pipeline'), session, store),
  mountDist(mustGet('dist'), session, store),
  mountControls(mustGet('controls'), session, store, {
    step() {
      const e = session.step();
      dispatch(e);
      if (e.type === 'done') store.set({ playing: false });
      drawFrame();
    },
    reset(id) {
      budget = 0;
      store.set({ playing: false, hover: null });
      dispatch(session.reset(id));
      drawFrame();
    },
    setFastPrefill(on) {
      fastPrefill = on;
    },
    inject(kind, text) {
      session.inject(kind, text);
      drawFrame();
    },
    setWindow(n) {
      session.setWindowSize(n);
      // setWindowSize returns no event; a 'reset' event makes every panel rebuild from the session.
      store.set({ hover: null });
      dispatch({ type: 'reset' });
      drawFrame();
    },
  }),
);

// Panels were built from the session at mount; this makes the first draw explicit.
dispatch({ type: 'reset' });
drawFrame();

let lastTime = performance.now();

function tick(now: number): void {
  const dt = Math.min((now - lastTime) / 1000, MAX_DT_S);
  lastTime = now;

  const s = store.get();
  if (s.playing) {
    budget += s.tokensPerSecond * dt;
    let steps = 0;
    while (budget >= 1 && steps < MAX_STEPS_PER_FRAME) {
      const e = session.step();
      steps++;
      dispatch(e);
      if (e.type === 'done') {
        store.set({ playing: false });
        budget = 0;
        break;
      }
      budget -= fastPrefill && e.type === 'token' && e.step.token.phase === 'prefill' ? PREFILL_COST : 1;
    }
    if (steps >= MAX_STEPS_PER_FRAME) budget = Math.min(budget, 1);
  } else {
    budget = 0;
  }

  drawFrame();
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

// About dialog
const about = mustGet('about') as HTMLDialogElement;
mustGet('about-open').addEventListener('click', () => about.showModal());
mustGet('about-close').addEventListener('click', () => about.close());
about.addEventListener('click', (e) => {
  if (e.target === about) about.close();
});

window.__llmvis = { session, store };
