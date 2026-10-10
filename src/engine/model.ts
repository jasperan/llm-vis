// Toy transformer: 4 layers x 6 heads x 16-dim heads, with a real KV cache and real softmax(QK^T / sqrt(d)) attention.
//
// HONESTY NOTE: this is NOT Claude and NOT a trained model. Claude's weights, tokenizer and architecture are not
// public. The 24 heads here are HAND-WIRED: instead of learned weight matrices, each head has a small "program"
// (a list of terms) that builds its 16-dim query and key from per-token features:
//   - token identity (a seeded pseudo-random unit vector derived from the token id; per-head salt),
//   - the identity of the previous token (needed for induction),
//   - the segment kind (system, tools, user, ...) and a coarse token class (word, number, punctuation, ...),
//   - the segment id (one-hot over 12 slots, like a learned segment embedding),
//   - position, through RoPE-style rotations on a few dim pairs,
//   - a BOS / first-token flag (attention sink).
// Only Q and K matter for the attention WEIGHTS that are visualized, so no value vectors, MLPs or output
// projections exist here. The weights shown are the genuine softmax of q.k / sqrt(d) over the cached keys; what is
// not genuine is that nothing was learned and that the patterns are designed, not discovered.
//
// Two additive score biases sit next to q.k, the way ALiBi does in real models: a linear distance penalty (`alibi`
// per position, exempting the first-token sink) and an optional `selfPenalty` that keeps "previous occurrence" heads
// off the current token.
//
// KV cache: per head, one Float32Array of keys and one of queries (16 floats per position), grown by doubling.
// Appending a token writes one 16-float slot per head and allocates nothing. attentionRow() recomputes any row from
// the cache in O(i * headDim); under causal masking row i only depends on positions <= i, so a row never changes
// after its token was appended (until compaction re-indexes the context).

import type { HeadInfo, ModelConfig, SegmentKind } from '../types';
import { SEGMENT_KINDS } from '../types';

export const MODEL_CONFIG: ModelConfig = { layers: 4, heads: 6, headDim: 16 };

const HEAD_DIM = MODEL_CONFIG.headDim;
const HEADS_PER_LAYER = MODEL_CONFIG.heads;
const TOTAL_HEADS = MODEL_CONFIG.layers * HEADS_PER_LAYER;
const SQRT_D = Math.sqrt(HEAD_DIM);

const DEFAULT_TOK_DIMS = 10; // dims of a token-identity match unless a term asks for more (less noise)
const SEG_SLOTS = 12; // dims used by a segment one-hot
const INITIAL_CAPACITY = 1024;

type TokenClass = 'word' | 'number' | 'space' | 'newline' | 'punct';
const TOKEN_CLASSES: readonly TokenClass[] = ['word', 'number', 'space', 'newline', 'punct'];

type KindSet = readonly SegmentKind[] | 'any';
type ClassSet = readonly TokenClass[] | 'any';

/** One additive piece of a head's attention score. `w` is the logit contribution at a perfect match. */
type Term =
  | { t: 'bos'; w: number } // keys: only position 0. Queries: everyone.
  | { t: 'rope'; w: number; delta: number; freqs: readonly number[] } // peak at distance === delta
  | { t: 'kind'; q: KindSet; k: KindSet; w: number } // query kind in q and key kind in k
  | { t: 'cls'; q: ClassSet; k: ClassSet; w: number } // same for token classes
  | { t: 'tok'; q: 'cur' | 'prev'; k: 'cur' | 'prev'; w: number; dims?: number } // token identity match
  | { t: 'seg'; delta: number; w: number }; // key segment id === query segment id - delta

interface HeadSpec {
  name: string;
  description: string;
  /** divides logits (>1 flattens the pattern, <1 sharpens it) */
  temperature: number;
  /** linear distance penalty per position (ALiBi-style); the first-token sink is exempt */
  alibi: number;
  /** extra penalty on the diagonal (key === query position) */
  selfPenalty: number;
  terms: readonly Term[];
}

const DEC: readonly SegmentKind[] = ['thinking', 'assistant', 'tool_use'];

function head(
  name: string,
  description: string,
  terms: readonly Term[],
  opts: { temperature?: number; alibi?: number; selfPenalty?: number } = {},
): HeadSpec {
  return {
    name,
    description,
    temperature: opts.temperature ?? 1,
    alibi: opts.alibi ?? 0,
    selfPenalty: opts.selfPenalty ?? 0,
    terms,
  };
}

// Sizing rule of thumb used below: a head that has nothing to attend to parks on the sink with a logit of about
// ln(context length), so "fallback" sink weights are 7-10 while real targets get 6-13 plus their numbers.

/** Layer-major list: index = layer * 6 + head. */
const HEAD_SPECS: readonly HeadSpec[] = [
  // ---- layer 0: single-purpose heads -------------------------------------------------------------------------
  head(
    'Attention sink',
    'Dumps almost all weight on the first token, which acts as a parking spot when nothing else is relevant.',
    [
      { t: 'bos', w: 10 },
      { t: 'rope', w: 1.2, delta: 0, freqs: [0.35] },
    ],
  ),
  head(
    'Previous token',
    'Each token looks at the token immediately before it, the building block for induction.',
    [
      { t: 'rope', w: 7, delta: 1, freqs: [0.5, 1.1, 2.3, 3.3] },
      { t: 'bos', w: 1.5 },
    ],
    { alibi: 0.6 },
  ),
  head(
    'Local window',
    'Attends to roughly the last five tokens, a short sliding window over the text just written.',
    [
      { t: 'rope', w: 5, delta: 0, freqs: [0.18, 0.4] },
      { t: 'bos', w: 1 },
    ],
    { alibi: 0.12 },
  ),
  head(
    'Same segment',
    'Attends within its own segment: system prompt to system prompt, one tool result to itself, and so on.',
    [
      { t: 'seg', w: 7, delta: 0 },
      { t: 'bos', w: 1.5 },
    ],
    { alibi: 0.01 },
  ),
  head(
    'Duplicate token',
    'Attends to earlier occurrences of the same token, and to the sink when the token has not appeared before.',
    [
      { t: 'tok', w: 13, q: 'cur', k: 'cur', dims: 14 },
      { t: 'bos', w: 8 },
    ],
    { selfPenalty: 20, alibi: 0.001 },
  ),
  head(
    'Recency decay',
    'Weight falls off smoothly with distance, like an ALiBi head: the recent past matters most.',
    [
      { t: 'rope', w: 1, delta: 0, freqs: [0.07] },
      { t: 'bos', w: 0.5 },
    ],
    { alibi: 0.07 },
  ),

  // ---- layer 1: task-aware heads -----------------------------------------------------------------------------
  head(
    'Induction',
    'Finds an earlier copy of the current token and attends to the token that followed it, so patterns repeat.',
    [
      { t: 'tok', w: 13, q: 'cur', k: 'prev', dims: 14 },
      { t: 'bos', w: 8 },
    ],
    { alibi: 0.001 },
  ),
  head(
    'Tool schema lookup',
    'Tool calls read the tool definitions; thinking and replies read the latest tool results.',
    [
      { t: 'kind', w: 6.5, q: ['tool_use'], k: ['tools'] },
      { t: 'kind', w: 5.5, q: ['thinking', 'assistant'], k: ['tool_result'] },
      { t: 'tok', w: 4, q: 'cur', k: 'cur' },
      { t: 'bos', w: 7.5 },
    ],
    { alibi: 0.0005, selfPenalty: 6 },
  ),
  head(
    'Instruction recall',
    'Generated text keeps checking the system prompt and the project memory for rules to follow.',
    [
      { t: 'kind', w: 6.5, q: DEC, k: ['system', 'memory'] },
      { t: 'bos', w: 7.5 },
    ],
  ),
  head(
    'User request recall',
    'Thinking, replies and tool calls look back at what the user asked for.',
    [
      { t: 'kind', w: 6.5, q: DEC, k: ['user'] },
      { t: 'bos', w: 7.5 },
    ],
    { alibi: 0.001 },
  ),
  head(
    'Skill lookup',
    'User messages and thinking scan the skill box, lingering on the line breaks between entries.',
    [
      { t: 'kind', w: 6.5, q: ['user', 'thinking'], k: ['skills'] },
      { t: 'cls', w: 1.5, q: 'any', k: ['newline'] },
      { t: 'bos', w: 7.5 },
    ],
  ),
  head(
    'Summary recall',
    'Reads the compaction summary once older turns were replaced by one; before that it rests on the sink.',
    [
      { t: 'kind', w: 7, q: ['user', 'thinking', 'assistant', 'tool_use'], k: ['summary'] },
      { t: 'bos', w: 8 },
    ],
  ),

  // ---- layer 2: mixtures -------------------------------------------------------------------------------------
  head(
    'Sink + local mix',
    'A mixture: mostly parked on the first token, with a short band of nearby tokens.',
    [
      { t: 'bos', w: 7 },
      { t: 'rope', w: 4, delta: 0, freqs: [0.2, 0.5] },
    ],
    { alibi: 0.05 },
  ),
  head(
    'Induction + previous token',
    'Combines the induction pattern with a pull toward the previous token.',
    [
      { t: 'tok', w: 11, q: 'cur', k: 'prev', dims: 12 },
      { t: 'rope', w: 4, delta: 1, freqs: [1.0] },
      { t: 'bos', w: 6 },
    ],
    { alibi: 0.03 },
  ),
  head(
    'Copy from tool results',
    'Repeated tokens inside tool results attract later tool calls and replies, as when a file path is copied into an edit.',
    [
      { t: 'tok', w: 11, q: 'cur', k: 'cur', dims: 13 },
      { t: 'kind', w: 4, q: DEC, k: ['tool_result'] },
      { t: 'bos', w: 7.5 },
    ],
    { selfPenalty: 6 },
  ),
  head(
    'Previous segment',
    'Looks at the segment just before the current one, such as a tool result reading the tool call that caused it.',
    [
      { t: 'seg', w: 6.5, delta: 1 },
      { t: 'bos', w: 7.5 },
    ],
  ),
  head(
    'Broad context + sink',
    'A flattened pattern: a little of everything nearby, with the sink absorbing most of the weight.',
    [
      { t: 'bos', w: 4.5 },
      { t: 'rope', w: 3, delta: 0, freqs: [0.05, 0.12] },
    ],
    { alibi: 0.01, temperature: 1.3 },
  ),
  head(
    'Recency + same segment',
    'Recent tokens within the current segment get most of the weight.',
    [
      { t: 'seg', w: 4, delta: 0 },
      { t: 'rope', w: 1.5, delta: 0, freqs: [0.2] },
      { t: 'bos', w: 1.5 },
    ],
    { alibi: 0.12 },
  ),

  // ---- layer 3: higher-level mixtures ------------------------------------------------------------------------
  head(
    'Instruction recall + sink',
    'Blends the system prompt, project memory and skills with the sink for steady background guidance.',
    [
      { t: 'kind', w: 3, q: 'any', k: ['system', 'memory', 'skills'] },
      { t: 'bos', w: 8.5 },
    ],
  ),
  head(
    'Latest observation',
    'Prefers the freshest tool results and user messages when deciding what to write next.',
    [
      { t: 'kind', w: 4, q: DEC, k: ['tool_result', 'user'] },
      { t: 'bos', w: 6 },
    ],
    { alibi: 0.012 },
  ),
  head(
    'Soft induction',
    'A softer induction head that also leans on the previous token; its weight is spread over several plausible continuations.',
    [
      { t: 'tok', w: 9, q: 'cur', k: 'prev', dims: 12 },
      { t: 'rope', w: 2, delta: 1, freqs: [0.3] },
      { t: 'bos', w: 7 },
    ],
    { temperature: 1.5 },
  ),
  head(
    'Diffuse mixer',
    'Spreads weight almost evenly over the whole context with a slight tilt toward recent tokens, like a running average.',
    [{ t: 'rope', w: 1, delta: 0, freqs: [0.03] }],
    { temperature: 2.5, alibi: 0.002 },
  ),
  head(
    'Delimiter tracker',
    'Attends to line breaks and punctuation, which mark where lines, sentences and JSON fields start and end.',
    [
      { t: 'cls', w: 3.5, q: 'any', k: ['newline', 'punct'] },
      { t: 'cls', w: 2, q: ['punct', 'newline'], k: ['punct', 'newline'] },
      { t: 'bos', w: 3 },
    ],
    { alibi: 0.04 },
  ),
  head(
    'Segment context + sink',
    'Stays inside the current segment, with the sink as a fallback and a mild preference for recent tokens.',
    [
      { t: 'seg', w: 3.5, delta: 0 },
      { t: 'bos', w: 4 },
    ],
    { alibi: 0.02 },
  ),
];

/** Metadata for every head; index = layer * config.heads + head. */
export const HEAD_INFOS: readonly HeadInfo[] = HEAD_SPECS.map((s, idx) => ({
  layer: Math.floor(idx / HEADS_PER_LAYER),
  head: idx % HEADS_PER_LAYER,
  name: s.name,
  description: s.description,
}));

// ---------------------------------------------------------------------------------------------------------------
// Feature extraction and head compilation
// ---------------------------------------------------------------------------------------------------------------

/** What the model knows about one token when it is appended. */
export interface ModelToken {
  id: number;
  text: string;
  kind: SegmentKind;
  segmentId: number;
}

interface Feat {
  pos: number;
  id: number;
  prevId: number; // -1 at position 0
  kind: number; // index into SEGMENT_KINDS
  cls: number; // index into TOKEN_CLASSES
  seg: number;
  first: boolean;
}

const KIND_INDEX: Record<SegmentKind, number> = {
  system: 0, tools: 1, skills: 2, memory: 3, user: 4, thinking: 5, assistant: 6, tool_use: 7, tool_result: 8, summary: 9,
};

function classify(text: string): number {
  if (text.includes('\n')) return TOKEN_CLASSES.indexOf('newline');
  if (/^\s+$/.test(text)) return TOKEN_CLASSES.indexOf('space');
  if (/^\s?\p{N}+$/u.test(text)) return TOKEN_CLASSES.indexOf('number');
  if (/\p{L}/u.test(text)) return TOKEN_CLASSES.indexOf('word');
  return TOKEN_CLASSES.indexOf('punct');
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const embedCache = new Map<number, Float32Array>();

/**
 * Seeded pseudo-random unit vector for a token id. `salt` is the head index: it gives each head its own independent
 * embedding (and fixes the dimension for that head, so (salt, id) is a valid cache key).
 */
function tokenEmbedding(id: number, salt: number, dims: number): Float32Array {
  const key = salt * 100_003 + id;
  const hit = embedCache.get(key);
  if (hit) return hit;
  const rnd = mulberry32(Math.imul(id + 1, 0x9e3779b1) ^ Math.imul(salt + 1, 0x85ebca6b));
  const v = new Float32Array(dims);
  let norm = 0;
  for (let i = 0; i < dims; i += 2) {
    const r = Math.sqrt(-2 * Math.log(rnd() + 1e-12));
    const th = 2 * Math.PI * rnd();
    v[i] = r * Math.cos(th);
    if (i + 1 < dims) v[i + 1] = r * Math.sin(th);
  }
  for (let i = 0; i < dims; i++) norm += v[i] * v[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < dims; i++) v[i] /= norm;
  embedCache.set(key, v);
  return v;
}

/** A term placed at a dim offset with its amplitude resolved. */
type Op =
  | { t: 'bos'; d: number; a: number }
  | { t: 'rope'; d: number; a: number; delta: number; freqs: readonly number[] }
  | { t: 'mask'; d: number; a: number; q: Uint8Array | null; k: Uint8Array; field: 'kind' | 'cls' }
  | { t: 'tok'; d: number; a: number; q: 'cur' | 'prev'; k: 'cur' | 'prev'; salt: number; dims: number }
  | { t: 'seg'; d: number; a: number; delta: number };

interface HeadPlan {
  ops: Op[];
  invScale: number; // 1 / (sqrt(d) * temperature)
  alibi: number;
  selfPenalty: number;
}

function maskFor(set: KindSet | ClassSet, names: readonly string[]): Uint8Array | null {
  if (set === 'any') return null;
  const m = new Uint8Array(names.length);
  for (const s of set) m[names.indexOf(s)] = 1;
  return m;
}

function compileHead(spec: HeadSpec, salt: number): HeadPlan {
  const ops: Op[] = [];
  let d = 0;
  for (const term of spec.terms) {
    // The score is dot(q,k) / sqrt(d). A term that should add `w` logits at a perfect match therefore needs
    // q.k = sqrt(d) * w, i.e. amplitude a = sqrt(sqrt(d) * w) on each side (a^2 * cos = sqrt(d) * w at cos = 1).
    const a = Math.sqrt(SQRT_D * term.w);
    switch (term.t) {
      case 'bos':
        ops.push({ t: 'bos', d, a });
        d += 1;
        break;
      case 'rope': {
        const pairs = term.freqs.length;
        ops.push({ t: 'rope', d, a: a / Math.sqrt(pairs), delta: term.delta, freqs: term.freqs });
        d += 2 * pairs;
        break;
      }
      case 'kind': {
        const k = maskFor(term.k, SEGMENT_KINDS);
        if (!k) throw new Error('kind term needs explicit key kinds');
        ops.push({ t: 'mask', d, a, q: maskFor(term.q, SEGMENT_KINDS), k, field: 'kind' });
        d += 1;
        break;
      }
      case 'cls': {
        const k = maskFor(term.k, TOKEN_CLASSES);
        if (!k) throw new Error('cls term needs explicit key classes');
        ops.push({ t: 'mask', d, a, q: maskFor(term.q, TOKEN_CLASSES), k, field: 'cls' });
        d += 1;
        break;
      }
      case 'tok': {
        const dims = term.dims ?? DEFAULT_TOK_DIMS;
        ops.push({ t: 'tok', d, a, q: term.q, k: term.k, salt, dims });
        d += dims;
        break;
      }
      case 'seg':
        ops.push({ t: 'seg', d, a, delta: term.delta });
        d += SEG_SLOTS;
        break;
    }
  }
  if (d > HEAD_DIM) throw new Error(`head "${spec.name}" needs ${d} dims, only ${HEAD_DIM} available`);
  return { ops, invScale: 1 / (SQRT_D * spec.temperature), alibi: spec.alibi, selfPenalty: spec.selfPenalty };
}

const PLANS: readonly HeadPlan[] = HEAD_SPECS.map((s, i) => compileHead(s, i));

/** Write q and k (HEAD_DIM floats each, at offset o) for one head and one token. */
function fillHead(plan: HeadPlan, f: Feat, q: Float32Array, k: Float32Array, o: number): void {
  q.fill(0, o, o + HEAD_DIM);
  k.fill(0, o, o + HEAD_DIM);
  for (const op of plan.ops) {
    const at = o + op.d;
    switch (op.t) {
      case 'bos':
        q[at] = op.a;
        k[at] = f.first ? op.a : 0;
        break;
      case 'rope':
        // RoPE-style: rotate each dim pair by freq * position. The query is pre-rotated by -delta so the dot
        // product peaks when (query position - key position) === delta.
        for (let p = 0; p < op.freqs.length; p++) {
          const th = op.freqs[p];
          const aq = th * (f.pos - op.delta);
          const ak = th * f.pos;
          q[at + 2 * p] = op.a * Math.cos(aq);
          q[at + 2 * p + 1] = op.a * Math.sin(aq);
          k[at + 2 * p] = op.a * Math.cos(ak);
          k[at + 2 * p + 1] = op.a * Math.sin(ak);
        }
        break;
      case 'mask': {
        const v = op.field === 'kind' ? f.kind : f.cls;
        q[at] = op.q === null || op.q[v] === 1 ? op.a : 0;
        k[at] = op.k[v] === 1 ? op.a : 0;
        break;
      }
      case 'tok': {
        const qid = op.q === 'cur' ? f.id : f.prevId;
        const kid = op.k === 'cur' ? f.id : f.prevId;
        if (qid >= 0) {
          const e = tokenEmbedding(qid, op.salt, op.dims);
          for (let t = 0; t < op.dims; t++) q[at + t] = op.a * e[t];
        }
        if (kid >= 0) {
          const e = tokenEmbedding(kid, op.salt, op.dims);
          for (let t = 0; t < op.dims; t++) k[at + t] = op.a * e[t];
        }
        break;
      }
      case 'seg': {
        const qs = (((f.seg - op.delta) % SEG_SLOTS) + SEG_SLOTS) % SEG_SLOTS;
        q[at + qs] = op.a;
        k[at + (f.seg % SEG_SLOTS)] = op.a;
        break;
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// The model with its KV cache
// ---------------------------------------------------------------------------------------------------------------

export class ToyModel {
  readonly config: ModelConfig = MODEL_CONFIG;
  readonly heads: readonly HeadInfo[] = HEAD_INFOS;

  private n = 0;
  private capacity = INITIAL_CAPACITY;
  private lastId = -1;
  private readonly feat: Feat = { pos: 0, id: 0, prevId: -1, kind: 0, cls: 0, seg: 0, first: true };
  /** keys[h] / queries[h]: capacity * HEAD_DIM floats, position-major. */
  private keys: Float32Array[] = [];
  private queries: Float32Array[] = [];
  private scratch = new Float32Array(INITIAL_CAPACITY);

  constructor() {
    for (let h = 0; h < TOTAL_HEADS; h++) {
      this.keys.push(new Float32Array(this.capacity * HEAD_DIM));
      this.queries.push(new Float32Array(this.capacity * HEAD_DIM));
    }
  }

  get length(): number {
    return this.n;
  }

  /** Forget everything (buffers are kept). */
  reset(): void {
    this.n = 0;
    this.lastId = -1;
  }

  /**
   * Drop every position >= n. Positions < n keep their cached q/k: they only depend on tokens at or before them,
   * so after compaction the static prefix does not have to be recomputed. `lastId` is the id of the token at n - 1
   * (-1 when n is 0).
   */
  truncate(n: number, lastId: number): void {
    this.n = Math.min(n, this.n);
    this.lastId = lastId;
  }

  private grow(): void {
    this.capacity *= 2;
    for (let h = 0; h < TOTAL_HEADS; h++) {
      const k = new Float32Array(this.capacity * HEAD_DIM);
      k.set(this.keys[h]);
      this.keys[h] = k;
      const q = new Float32Array(this.capacity * HEAD_DIM);
      q.set(this.queries[h]);
      this.queries[h] = q;
    }
  }

  /** Append one token at position `length`: computes its q and k for every head and stores them. */
  append(tok: ModelToken): void {
    if (this.n === this.capacity) this.grow();
    const f = this.feat;
    f.pos = this.n;
    f.id = tok.id;
    f.prevId = this.lastId;
    f.kind = KIND_INDEX[tok.kind];
    f.cls = classify(tok.text);
    f.seg = tok.segmentId;
    f.first = this.n === 0;
    const o = this.n * HEAD_DIM;
    for (let h = 0; h < TOTAL_HEADS; h++) fillHead(PLANS[h], f, this.queries[h], this.keys[h], o);
    this.lastId = tok.id;
    this.n++;
  }

  /**
   * Attention weights of query position i over keys 0..i (length i+1, sums to 1). head = -1 is the mean over the
   * layer's heads. Recomputed from the cache each call: O(i * headDim) per head.
   */
  attentionRow(layer: number, head: number, i: number): Float32Array {
    if (i < 0 || i >= this.n) throw new RangeError(`row ${i} outside context of ${this.n} tokens`);
    if (layer < 0 || layer >= MODEL_CONFIG.layers) throw new RangeError(`layer ${layer} out of range`);
    const out = new Float32Array(i + 1);
    if (head >= 0) {
      if (head >= HEADS_PER_LAYER) throw new RangeError(`head ${head} out of range`);
      this.rowInto(layer * HEADS_PER_LAYER + head, i, out);
      return out;
    }
    if (this.scratch.length < i + 1) this.scratch = new Float32Array(Math.max(this.capacity, i + 1));
    const tmp = this.scratch.subarray(0, i + 1);
    for (let h = 0; h < HEADS_PER_LAYER; h++) {
      this.rowInto(layer * HEADS_PER_LAYER + h, i, tmp);
      for (let j = 0; j <= i; j++) out[j] += tmp[j];
    }
    const inv = 1 / HEADS_PER_LAYER;
    for (let j = 0; j <= i; j++) out[j] *= inv;
    return out;
  }

  /** Causal softmax row for one head: logits = q.k / (sqrt(d) * temperature) - biases, max-subtracted. */
  private rowInto(lh: number, i: number, out: Float32Array): void {
    const plan = PLANS[lh];
    const K = this.keys[lh];
    const Q = this.queries[lh];
    const qo = i * HEAD_DIM;
    const q0 = Q[qo], q1 = Q[qo + 1], q2 = Q[qo + 2], q3 = Q[qo + 3];
    const q4 = Q[qo + 4], q5 = Q[qo + 5], q6 = Q[qo + 6], q7 = Q[qo + 7];
    const q8 = Q[qo + 8], q9 = Q[qo + 9], q10 = Q[qo + 10], q11 = Q[qo + 11];
    const q12 = Q[qo + 12], q13 = Q[qo + 13], q14 = Q[qo + 14], q15 = Q[qo + 15];
    const inv = plan.invScale;
    const alibi = plan.alibi;
    const selfPenalty = plan.selfPenalty;
    let max = -Infinity;
    for (let j = 0, b = 0; j <= i; j++, b += HEAD_DIM) {
      const dot =
        q0 * K[b] + q1 * K[b + 1] + q2 * K[b + 2] + q3 * K[b + 3] +
        q4 * K[b + 4] + q5 * K[b + 5] + q6 * K[b + 6] + q7 * K[b + 7] +
        q8 * K[b + 8] + q9 * K[b + 9] + q10 * K[b + 10] + q11 * K[b + 11] +
        q12 * K[b + 12] + q13 * K[b + 13] + q14 * K[b + 14] + q15 * K[b + 15];
      let s = dot * inv;
      if (j > 0) s -= alibi * (i - j); // the first-token sink is exempt from the distance penalty
      if (j === i) s -= selfPenalty;
      out[j] = s;
      if (s > max) max = s;
    }
    let sum = 0;
    for (let j = 0; j <= i; j++) {
      const x = out[j] - max;
      const e = x < -20 ? 0 : Math.exp(x); // weights below ~2e-9 are dropped: saves most exp() calls on peaky rows
      out[j] = e;
      sum += e;
    }
    const norm = 1 / sum;
    for (let j = 0; j <= i; j++) out[j] *= norm;
  }
}
