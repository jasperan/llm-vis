import { describe, expect, it } from 'vitest';
import type { SessionAPI, SessionEvent, Token } from '../types';
import { SCENARIOS } from './scenarios';
import { createSession } from './session';
import { tokenId, tokenize } from './tokenizer';

/** Step until `n` tokens are in the context (stops early on compaction or done). */
function runUntilLength(s: SessionAPI, n: number): void {
  while (s.tokens().length < n) {
    const e = s.step();
    if (e.type !== 'token') throw new Error(`unexpected ${e.type} while filling to ${n}`);
  }
}

function runToDone(s: SessionAPI, onEvent?: (e: SessionEvent, lengthBefore: number) => void, cap = 100_000): number {
  let steps = 0;
  for (;;) {
    const before = s.tokens().length;
    const e = s.step();
    onEvent?.(e, before);
    if (e.type === 'done') return steps;
    if (++steps > cap) throw new Error('session did not reach done');
  }
}

describe('tokenizer', () => {
  it('round-trips every scenario text exactly', () => {
    for (const sc of SCENARIOS) {
      for (const seg of sc.segments) {
        expect(tokenize(seg.text).join('')).toBe(seg.text);
      }
    }
  });

  it('round-trips awkward strings', () => {
    const samples = ['', ' ', '\n\n\n', '\t\tindent', 'naïve café 日本語 🙂', "don't stop 12345678 3.14159", '=====#####', 'a'.repeat(50)];
    for (const t of samples) expect(tokenize(t).join('')).toBe(t);
  });

  it('splits long words, numbers and keeps short words whole', () => {
    expect(tokenize(' the')).toEqual([' the']);
    expect(tokenize(' 1234567')).toEqual([' 123', '456', '7']);
    const pieces = tokenize(' compaction');
    expect(pieces.length).toBeGreaterThan(1);
    expect(pieces.every((p) => p.trim().length >= 2 && p.trim().length <= 5)).toBe(true);
  });

  it('tokenId is a stable hash below 100000', () => {
    expect(tokenId(' the')).toBe(tokenId(' the'));
    expect(tokenId(' the')).not.toBe(tokenId(' a'));
    for (const t of tokenize('Some text, with 42 tokens\n')) {
      expect(tokenId(t)).toBeGreaterThanOrEqual(0);
      expect(tokenId(t)).toBeLessThan(100_000);
    }
  });
});

describe('scenarios', () => {
  it('keep the static prefix small enough for a 2048 window', () => {
    for (const sc of SCENARIOS) {
      let prefix = 0;
      for (const seg of sc.segments) {
        if (!['system', 'tools', 'skills', 'memory'].includes(seg.kind)) break;
        prefix += tokenize(seg.text).length;
      }
      expect(prefix).toBeLessThanOrEqual(1300);
    }
  });

  it('claude-code scenario is 6500-7500 tokens', () => {
    const sc = SCENARIOS.find((x) => x.info.id === 'claude-code')!;
    const total = sc.segments.reduce((n, seg) => n + tokenize(seg.text).length, 0);
    expect(total).toBeGreaterThanOrEqual(6500);
    expect(total).toBeLessThanOrEqual(7500);
  });
});

describe('attention', () => {
  it('every row is causal and sums to 1 for several layers and heads, including the layer mean', () => {
    const s = createSession({ windowSize: 8192 });
    runUntilLength(s, 400);
    for (const layer of [0, 1, 2, 3]) {
      for (const head of [-1, 0, 1, 3, 5]) {
        for (const i of [0, 1, 7, 100, 399]) {
          const row = s.attentionRow(layer, head, i);
          expect(row.length).toBe(i + 1);
          let sum = 0;
          for (const w of row) {
            expect(Number.isFinite(w)).toBe(true);
            expect(w).toBeGreaterThanOrEqual(0);
            sum += w;
          }
          expect(Math.abs(sum - 1)).toBeLessThan(1e-4);
        }
      }
    }
  });

  it('rows never change after their token was appended (KV cache invariance)', () => {
    const s = createSession({ windowSize: 8192 });
    runUntilLength(s, 150);
    const probes: [number, number][] = [[0, 1], [1, 0], [2, 3], [3, 4], [1, -1]];
    const early = probes.map(([layer, head]) => s.attentionRow(layer, head, 149));
    runUntilLength(s, 650);
    probes.forEach(([layer, head], k) => {
      expect(Array.from(s.attentionRow(layer, head, 149))).toEqual(Array.from(early[k]));
    });
  });

  it('survives cache growth past the initial capacity', () => {
    const s = createSession({ windowSize: 8192 });
    runUntilLength(s, 1100);
    const early = s.attentionRow(2, 1, 20);
    runUntilLength(s, 2300);
    expect(Array.from(s.attentionRow(2, 1, 20))).toEqual(Array.from(early));
    const last = s.attentionRow(3, -1, 2299);
    expect(last.length).toBe(2300);
    expect(Math.abs(last.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-4);
  });

  it('heads are distinct: previous-token head hits i-1, sink head hits token 0', () => {
    const s = createSession({ windowSize: 8192 });
    runUntilLength(s, 600);
    const prevHead = s.heads.findIndex((h) => h.name === 'Previous token');
    const sinkHead = s.heads.findIndex((h) => h.name === 'Attention sink');
    expect(prevHead).toBeGreaterThanOrEqual(0);
    expect(sinkHead).toBeGreaterThanOrEqual(0);
    const heads = s.config.heads;
    let prevMass = 0;
    let sinkMass = 0;
    let count = 0;
    for (let i = 20; i < 600; i++) {
      prevMass += s.attentionRow(Math.floor(prevHead / heads), prevHead % heads, i)[i - 1];
      sinkMass += s.attentionRow(Math.floor(sinkHead / heads), sinkHead % heads, i)[0];
      count++;
    }
    expect(prevMass / count).toBeGreaterThan(0.5);
    expect(sinkMass / count).toBeGreaterThan(0.5);
  });

  it('induction head prefers the token after an earlier occurrence of the current token', () => {
    const s = createSession({ windowSize: 8192 });
    s.reset('chat');
    s.inject('user', 'alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta');
    // run until the injected text has been fully read (it is queued before the first scripted segment is started)
    runUntilLength(s, 60);
    const induction = s.heads.findIndex((h) => h.name === 'Induction');
    const layer = Math.floor(induction / s.config.heads);
    const head = induction % s.config.heads;
    const tokens = s.tokens();
    // find a position whose token also occurred earlier and compare mass on "token after earlier occurrence"
    let hit = 0;
    let total = 0;
    for (let i = 5; i < tokens.length; i++) {
      const targets: number[] = [];
      for (let j = 0; j < i; j++) if (tokens[j].id === tokens[i].id && j + 1 <= i) targets.push(j + 1);
      if (targets.length === 0) continue;
      const row = s.attentionRow(layer, head, i);
      total++;
      if (targets.reduce((a, j) => a + row[j], 0) > 0.3) hit++;
    }
    expect(total).toBeGreaterThan(5);
    expect(hit / total).toBeGreaterThan(0.5);
  });
});

describe('session', () => {
  it('emits illustrative candidates only for decode tokens, sorted and normalized', () => {
    const s = createSession();
    let decode = 0;
    let prefill = 0;
    for (let k = 0; k < 2500; k++) {
      const e = s.step();
      if (e.type !== 'token') continue;
      if (e.step.token.phase === 'decode') {
        decode++;
        const c = e.step.candidates!;
        expect(c.length).toBe(5);
        expect(c.some((x) => x.text === e.step.token.text)).toBe(true);
        expect(Math.abs(c.reduce((a, x) => a + x.prob, 0) - 1)).toBeLessThan(1e-9);
        for (let q = 1; q < c.length; q++) expect(c[q - 1].prob).toBeGreaterThanOrEqual(c[q].prob);
        expect(new Set(c.map((x) => x.text)).size).toBe(c.length);
      } else {
        prefill++;
        expect(e.step.candidates).toBeNull();
      }
    }
    expect(decode).toBeGreaterThan(0);
    expect(prefill).toBeGreaterThan(0);
  });

  it('segments() lists only segments that have tokens in the context, in order', () => {
    const s = createSession();
    runUntilLength(s, 300);
    const segs = s.segments();
    const seen: number[] = [];
    for (const t of s.tokens()) if (seen[seen.length - 1] !== t.segmentId) seen.push(t.segmentId);
    expect(segs.map((x) => x.id)).toEqual(seen);
  });

  it('inject queues a segment right after the in-progress one', () => {
    const s = createSession();
    runUntilLength(s, 20); // inside the system prompt
    const pendingBefore = s.pending();
    s.inject('user', 'Hello there friend');
    expect(s.pending()).toBe(pendingBefore + tokenize('Hello there friend').length);
    const sysId = s.tokens()[0].segmentId;
    let guard = 0;
    while (s.tokens()[s.tokens().length - 1].segmentId === sysId && guard++ < 5000) s.step();
    const injected = s.segments()[s.segments().length - 1];
    expect(injected.kind).toBe('user');
    expect(injected.text).toBe('Hello there friend');
  });

  it('reset restores counters and returns a reset event', () => {
    const s = createSession();
    runUntilLength(s, 100);
    const e = s.reset('research');
    expect(e.type).toBe('reset');
    expect(s.scenarioId).toBe('research');
    expect(s.tokens().length).toBe(0);
    expect(s.processed()).toBe(0);
    expect(s.compactions()).toBe(0);
    expect(s.pending()).toBeGreaterThan(0);
  });

  it('exposes the assumed large-model numbers', () => {
    const s = createSession();
    expect(s.assumed.kvBytesPerToken).toBe(2 * 80 * 8 * 128 * 2);
    expect(s.assumed.attnFlopsForStep(1000)).toBe(4 * 1000 * 64 * 128 * 80);
    expect(s.assumed.label).toMatch(/illustrative/);
  });
});

describe('auto-compaction', () => {
  for (const sc of SCENARIOS) {
    it(`${sc.info.id}: fires at 92% of a 2048 window, keeps the static prefix, reindexes, and reaches done`, () => {
      const windowSize = 2048;
      const threshold = Math.ceil(0.92 * windowSize);
      const s = createSession({ windowSize, scenarioId: sc.info.id });
      let compactions = 0;
      let maxLen = 0;
      const total = s.pending();
      runToDone(s, (e, before) => {
        maxLen = Math.max(maxLen, s.tokens().length);
        if (e.type !== 'compact') return;
        compactions++;
        // fires exactly when the context reached the threshold
        expect(before).toBeGreaterThanOrEqual(threshold);
        const after = s.tokens();
        expect(e.summary.kind).toBe('summary');
        expect(e.removedTokens).toBeGreaterThan(0);
        expect(after.length).toBeLessThan(threshold);
        // contiguous indices
        after.forEach((t: Token, k: number) => expect(t.index).toBe(k));
        // static prefix first, then (only) the summary
        const kinds = after.map((t) => t.kind);
        const firstNonStatic = kinds.findIndex((k) => !['system', 'tools', 'skills', 'memory'].includes(k));
        const rest = firstNonStatic === -1 ? [] : kinds.slice(firstNonStatic);
        expect(rest.every((k) => k === 'summary')).toBe(true);
        expect(rest.length).toBeGreaterThanOrEqual(1);
        expect(rest.length).toBeLessThanOrEqual(200);
        expect(s.segments()[s.segments().length - 1].id).toBe(e.summary.id);
      });
      expect(maxLen).toBeLessThanOrEqual(windowSize);
      expect(s.pending()).toBe(0);
      expect(s.processed()).toBe(total);
      expect(s.compactions()).toBe(compactions);
      if (total > threshold) expect(compactions).toBeGreaterThan(0);
      else expect(compactions).toBe(0);
    });
  }

  it('keeps static prefix tokens and their attention rows identical across a compaction', () => {
    const s = createSession({ windowSize: 2048 });
    runUntilLength(s, 1000);
    const prefixBefore = s.tokens().slice(0, 1000).filter((t) => ['system', 'tools', 'skills', 'memory'].includes(t.kind));
    const rowBefore = s.attentionRow(1, 0, prefixBefore.length - 1);
    let compacted: SessionEvent | null = null;
    while (!compacted) {
      const e = s.step();
      if (e.type === 'compact') compacted = e;
      if (e.type === 'done') throw new Error('no compaction before done');
    }
    const after = s.tokens();
    prefixBefore.forEach((t, k) => expect(after[k]).toEqual(t));
    const rowAfter = s.attentionRow(1, 0, prefixBefore.length - 1);
    expect(Array.from(rowAfter)).toEqual(Array.from(rowBefore));
    // the cache was rebuilt for the new context: new rows are valid too
    const last = s.attentionRow(2, -1, after.length - 1);
    expect(last.length).toBe(after.length);
    expect(Math.abs(last.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-4);
  });

  it('the rest of an in-progress segment continues under the same segment id after compaction', () => {
    const s = createSession({ windowSize: 2048 });
    let midSegment = 0;
    for (;;) {
      const segs = s.segments();
      const lastSeg = segs[segs.length - 1];
      const emitted = s.tokens().filter((t) => t.segmentId === lastSeg?.id).length;
      const e = s.step();
      if (e.type === 'done') break;
      if (e.type !== 'compact') continue;
      const unfinished = emitted < tokenize(lastSeg.text).length;
      const next = s.step();
      expect(next.type).toBe('token');
      if (unfinished && next.type === 'token') {
        midSegment++;
        expect(next.step.token.segmentId).toBe(lastSeg.id);
      }
    }
    expect(midSegment).toBeGreaterThan(0);
  });

  it('setWindowSize below the current length makes the next step compact', () => {
    const s = createSession({ windowSize: 8192 });
    runUntilLength(s, 1500);
    s.setWindowSize(1600); // threshold 1472 < 1500
    expect(s.step().type).toBe('compact');
    expect(s.tokens().length).toBeLessThan(Math.ceil(0.92 * 1600));
  });

  it('never loops forever with tiny windows', () => {
    for (const windowSize of [16, 64, 256]) {
      for (const sc of SCENARIOS) {
        const s = createSession({ windowSize, scenarioId: sc.info.id });
        const total = s.pending();
        runToDone(s);
        expect(s.processed()).toBe(total);
      }
    }
  });
});
