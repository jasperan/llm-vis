// Session: drives the toy engine one token at a time over a scripted scenario.
//
// HONESTY NOTE: nothing here is Claude. The "model" is the hand-wired toy transformer in model.ts, the tokenizer is an
// approximate BPE-style splitter, the next-token candidates are illustrative, and the large-model numbers in
// `assumed` (KV bytes, FLOPs) come from an explicitly ASSUMED configuration, not from any published Claude spec.

import type {
  AssumedScale,
  Candidate,
  Segment,
  SegmentKind,
  SessionAPI,
  SessionEvent,
  Token,
} from '../types';
import { KIND_LABEL } from '../theme';
import { MODEL_CONFIG, HEAD_INFOS, ToyModel } from './model';
import { DEFAULT_SCENARIO_ID, SCENARIOS, phaseForKind } from './scenarios';
import { tokenId, tokenize } from './tokenizer';

const DEFAULT_WINDOW = 4096;
const MIN_WINDOW = 16;
const COMPACT_AT = 0.92; // fraction of the window at which auto-compaction fires
const MAX_SUMMARY_TOKENS = 200;
const DISTRACTORS = 4;
const FILLERS = [' the', ',', '.', ' a', ' of', ' to', ' and', '\n'];

/** Kinds that form the static prefix kept verbatim through compaction. */
const STATIC_KINDS: Record<SegmentKind, boolean> = {
  system: true,
  tools: true,
  skills: true,
  memory: true,
  user: false,
  thinking: false,
  assistant: false,
  tool_use: false,
  tool_result: false,
  summary: false,
};

// Assumed large-model configuration used ONLY for the illustrative cost numbers.
const ASSUMED = { layers: 80, queryHeads: 64, kvHeads: 8, headDim: 128, bytes: 2 } as const;

const assumed: AssumedScale = {
  label:
    `Assumed large model: ${ASSUMED.layers} layers, ${ASSUMED.queryHeads} query heads, ${ASSUMED.kvHeads} KV heads, ` +
    `head dim ${ASSUMED.headDim}, bf16 — illustrative, not Claude's published architecture`,
  // keys + values, per layer, per KV head, per dim, bytes per number
  kvBytesPerToken: 2 * ASSUMED.layers * ASSUMED.kvHeads * ASSUMED.headDim * ASSUMED.bytes,
  // QK^T and attention x V: 2 matmuls x 2 flops per multiply-add, over n keys, for every query head and layer
  attnFlopsForStep: (n: number) => 4 * n * ASSUMED.queryHeads * ASSUMED.headDim * ASSUMED.layers,
};

/** A segment waiting to be (partly) processed. `pos` is the next piece to emit. */
interface Queued {
  seg: Segment;
  pieces: string[];
  pos: number;
}

function mix32(x: number): number {
  let h = x >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
}

/** First `n` whitespace-separated words of `text`, with an ellipsis when cut. */
function firstWords(text: string, n: number): string {
  const words = text.trim().split(/\s+/);
  const head = words.slice(0, n).join(' ');
  return words.length > n ? `${head} ...` : head;
}

function plural(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`;
}

export function createSession(opts: { windowSize?: number; scenarioId?: string } = {}): SessionAPI {
  let windowSize = Math.max(MIN_WINDOW, Math.floor(opts.windowSize ?? DEFAULT_WINDOW));
  let scenarioId = DEFAULT_SCENARIO_ID;

  const model = new ToyModel();
  let ctx: Token[] = [];
  let ctxSegs: Segment[] = [];
  /** context indices per kind, used to pick plausible next-token distractors */
  let kindIndex: Record<SegmentKind, number[]> = emptyKindIndex();
  let queue: Queued[] = [];
  let pendingTokens = 0;
  let nextSegmentId = 0;
  let processedCount = 0;
  let compactionCount = 0;

  function emptyKindIndex(): Record<SegmentKind, number[]> {
    return {
      system: [], tools: [], skills: [], memory: [], user: [], thinking: [], assistant: [], tool_use: [], tool_result: [], summary: [],
    };
  }

  function threshold(): number {
    return Math.ceil(COMPACT_AT * windowSize);
  }

  function makeQueued(seg: Segment): Queued | null {
    const pieces = tokenize(seg.text);
    return pieces.length > 0 ? { seg, pieces, pos: 0 } : null;
  }

  function load(id: string): void {
    const scenario = SCENARIOS.find((s) => s.info.id === id) ?? SCENARIOS.find((s) => s.info.id === DEFAULT_SCENARIO_ID);
    if (!scenario) throw new Error('no scenarios registered');
    scenarioId = scenario.info.id;
    ctx = [];
    ctxSegs = [];
    kindIndex = emptyKindIndex();
    queue = [];
    pendingTokens = 0;
    nextSegmentId = 0;
    processedCount = 0;
    compactionCount = 0;
    model.reset();
    for (const seed of scenario.segments) {
      const q = makeQueued({ id: nextSegmentId++, kind: seed.kind, label: seed.label, text: seed.text, phase: seed.phase });
      if (q) {
        queue.push(q);
        pendingTokens += q.pieces.length;
      }
    }
  }

  /** Append a token to the context and the KV cache. Does not touch queue or counters. */
  function appendToken(text: string, seg: Segment): Token {
    const token: Token = {
      index: ctx.length,
      text,
      id: tokenId(text),
      kind: seg.kind,
      segmentId: seg.id,
      phase: seg.phase,
    };
    ctx.push(token);
    kindIndex[seg.kind].push(token.index);
    model.append({ id: token.id, text, kind: seg.kind, segmentId: seg.id });
    if (ctxSegs.length === 0 || ctxSegs[ctxSegs.length - 1].id !== seg.id) ctxSegs.push(seg);
    return token;
  }

  /**
   * Illustrative next-token distribution for a decode token: the token that was actually emitted gets a probability
   * in [0.35, 0.95] derived deterministically from a hash, and four distractors are drawn from tokens already seen
   * in the same kind of segment. This is NOT the output of the toy model; it only gives the stream a believable
   * "the model chose one of several options" look.
   */
  function candidatesFor(token: Token): Candidate[] {
    const h = mix32(token.id ^ Math.imul(processedCount + 1, 0x9e3779b1));
    const pActual = 0.35 + 0.6 * ((h & 0xffff) / 0xffff);
    const pool = kindIndex[token.kind];
    const seen = new Set<string>([token.text]);
    const picked: string[] = [];
    let state = h;
    // pool already contains `token` itself as its last entry; pick only among earlier positions
    const usable = pool.length - 1;
    for (let tries = 0; tries < 48 && picked.length < DISTRACTORS && usable > 0; tries++) {
      state = mix32(state + 0x6d2b79f5);
      const text = ctx[pool[state % usable]].text;
      if (!seen.has(text)) {
        seen.add(text);
        picked.push(text);
      }
    }
    for (let k = 0; picked.length < DISTRACTORS && k < FILLERS.length; k++) {
      const text = FILLERS[(h + k) % FILLERS.length];
      if (!seen.has(text)) {
        seen.add(text);
        picked.push(text);
      }
    }
    // raw weights: actual token keeps its share, distractors split the rest unevenly
    const raw = picked.map((_, k) => {
      state = mix32(state + k + 1);
      const u = state / 4294967296;
      return 0.05 + u * u;
    });
    const rawSum = raw.reduce((a, b) => a + b, 0);
    const out: Candidate[] = [{ text: token.text, prob: pActual }];
    picked.forEach((text, k) => out.push({ text, prob: ((1 - pActual) * raw[k]) / rawSum }));
    const total = out.reduce((a, c) => a + c.prob, 0);
    for (const c of out) c.prob /= total;
    out.sort((a, b) => b.prob - a.prob);
    return out;
  }

  /** Length of the leading run of static-kind tokens. */
  function staticPrefixLength(): number {
    let n = 0;
    while (n < ctx.length && STATIC_KINDS[ctx[n].kind]) n++;
    return n;
  }

  /** Generated summary text from what is being removed: labels, kinds and first words only. */
  function buildSummary(removedSegs: Segment[], removed: Token[]): string {
    const emitted = new Map<number, string>();
    for (const t of removed) emitted.set(t.segmentId, (emitted.get(t.segmentId) ?? '') + t.text);

    const counts: Record<SegmentKind, number> = {
      system: 0, tools: 0, skills: 0, memory: 0, user: 0, thinking: 0, assistant: 0, tool_use: 0, tool_result: 0, summary: 0,
    };
    for (const s of removedSegs) counts[s.kind]++;

    const requests = removedSegs.filter((s) => s.kind === 'user').slice(0, 2);
    const earlier = removedSegs.find((s) => s.kind === 'summary');
    const calls: string[] = [];
    for (const s of removedSegs) {
      if (s.kind !== 'tool_use') continue;
      const name = s.label.replace(/^Tool call: /, '');
      if (calls[calls.length - 1] !== name) calls.push(name);
    }
    const last = removedSegs[removedSegs.length - 1];

    const lines: string[] = ['Summary of the earlier conversation. Older turns were compacted to free up context.'];
    if (earlier) lines.push(`Before that: ${firstWords(emitted.get(earlier.id) ?? '', 14)}`);
    for (const r of requests) lines.push(`User asked: "${firstWords(emitted.get(r.id) ?? '', 12)}"`);
    const parts: string[] = [];
    if (counts.thinking) parts.push(plural(counts.thinking, 'thinking block', 'thinking blocks'));
    if (counts.tool_use) parts.push(plural(counts.tool_use, 'tool call', 'tool calls'));
    if (counts.tool_result) parts.push(plural(counts.tool_result, 'tool result', 'tool results'));
    if (counts.assistant) parts.push(plural(counts.assistant, 'reply', 'replies'));
    if (parts.length) lines.push(`Work so far: ${parts.join(', ')}.`);
    if (calls.length) lines.push(`Tools used: ${calls.slice(0, 8).join(', ')}.`);
    if (last) {
      lines.push(`Most recent item: ${last.label}, starting "${firstWords(emitted.get(last.id) ?? '', 10)}"`);
    }
    lines.push('Continue from the latest step and re-read files if exact details are needed.');
    return lines.join('\n');
  }

  function compact(): SessionEvent {
    const prefixLen = staticPrefixLength();
    const removed = ctx.slice(prefixLen);
    let prefixSegs = 0;
    while (prefixSegs < ctxSegs.length && STATIC_KINDS[ctxSegs[prefixSegs].kind]) prefixSegs++;
    const removedSegs = ctxSegs.slice(prefixSegs);

    // Room for the summary: the context must end up strictly below the threshold or compaction could never help.
    const room = Math.min(MAX_SUMMARY_TOKENS, threshold() - 1 - prefixLen);
    const pieces = room > 0 ? tokenize(buildSummary(removedSegs, removed)).slice(0, room) : [];
    const summary: Segment = {
      id: nextSegmentId++,
      kind: 'summary',
      label: 'Compaction summary',
      text: pieces.join(''),
      phase: phaseForKind('summary'),
    };

    // Rebuild the context and KV cache: static prefix untouched, then the summary, indices contiguous from 0.
    ctx = ctx.slice(0, prefixLen);
    ctxSegs = ctxSegs.slice(0, prefixSegs);
    for (const list of Object.values(kindIndex)) {
      while (list.length > 0 && list[list.length - 1] >= prefixLen) list.pop();
    }
    // the prefix's cached q/k stay valid (they only depend on earlier tokens), so only the summary is recomputed
    model.truncate(prefixLen, prefixLen > 0 ? ctx[prefixLen - 1].id : -1);
    for (const piece of pieces) appendToken(piece, summary);

    compactionCount++;
    return { type: 'compact', removedTokens: removed.length, summary };
  }

  function step(): SessionEvent {
    if (queue.length === 0) return { type: 'done' };
    if (ctx.length >= threshold() && ctx.length > staticPrefixLength()) return compact();

    const t0 = performance.now();
    const head = queue[0];
    const text = head.pieces[head.pos];
    const token = appendToken(text, head.seg);
    head.pos++;
    pendingTokens--;
    processedCount++;
    if (head.pos >= head.pieces.length) queue.shift();
    const candidates = token.phase === 'decode' ? candidatesFor(token) : null;
    return { type: 'token', step: { token, candidates, ms: performance.now() - t0 } };
  }

  load(opts.scenarioId ?? DEFAULT_SCENARIO_ID);

  return {
    config: MODEL_CONFIG,
    heads: HEAD_INFOS,
    scenarios: SCENARIOS.map((s) => s.info),
    get scenarioId() {
      return scenarioId;
    },
    assumed,
    get windowSize() {
      return windowSize;
    },
    setWindowSize(n: number): void {
      windowSize = Math.max(MIN_WINDOW, Math.floor(n));
    },
    tokens: () => ctx,
    segments: () => ctxSegs,
    pending: () => pendingTokens,
    processed: () => processedCount,
    compactions: () => compactionCount,
    step,
    reset(id?: string): SessionEvent {
      load(id !== undefined && SCENARIOS.some((s) => s.info.id === id) ? id : scenarioId);
      return { type: 'reset' };
    },
    inject(kind: SegmentKind, text: string): void {
      const seg: Segment = {
        id: nextSegmentId++,
        kind,
        label: `${KIND_LABEL[kind]} (injected)`,
        text,
        phase: phaseForKind(kind),
      };
      const q = makeQueued(seg);
      if (!q) return;
      // right after the segment currently being processed; with none in progress, next in line
      const at = queue.length > 0 && queue[0].pos > 0 ? 1 : 0;
      queue.splice(at, 0, q);
      pendingTokens += q.pieces.length;
    },
    attentionRow: (layer: number, head: number, i: number) => model.attentionRow(layer, head, i),
  };
}
