// Shared contract between the engine (src/engine), the renderers (src/viz) and the shell (src/ui, src/main.ts).

/** What a span of the context window is made of. Order here is the canonical legend order. */
export type SegmentKind =
  | 'system' // system prompt
  | 'tools' // tool definitions (JSON schemas)
  | 'skills' // skill box: list of available skills + descriptions
  | 'memory' // CLAUDE.md / AGENTS.md style project memory
  | 'user' // user turn
  | 'thinking' // extended thinking block
  | 'assistant' // visible assistant text
  | 'tool_use' // assistant-emitted tool call
  | 'tool_result' // tool output fed back into context
  | 'summary'; // compaction summary that replaced older turns

export const SEGMENT_KINDS: readonly SegmentKind[] = [
  'system', 'tools', 'skills', 'memory', 'user', 'thinking', 'assistant', 'tool_use', 'tool_result', 'summary',
];

/**
 * prefill: tokens the model reads (system, tools, user, tool results) — in reality processed in parallel.
 * decode: tokens the model generates one at a time (thinking, assistant, tool_use).
 */
export type Phase = 'prefill' | 'decode';

export interface Segment {
  id: number; // stable for the lifetime of a session (survives compaction if the segment is kept)
  kind: SegmentKind;
  label: string; // short human label, e.g. "Tool: Read", "Skill box", "CLAUDE.md"
  text: string;
  phase: Phase;
}

export interface Token {
  index: number; // position in the CURRENT context (0-based); recomputed after compaction
  text: string; // surface text incl. leading whitespace, e.g. " the"
  id: number; // vocab id (stable hash of text)
  kind: SegmentKind;
  segmentId: number;
  phase: Phase;
}

export interface ModelConfig {
  layers: number;
  heads: number; // heads per layer
  headDim: number;
}

/** Description of one attention head; index in `heads` array = layer * config.heads + head. */
export interface HeadInfo {
  layer: number;
  head: number;
  name: string; // e.g. "attention sink", "previous token", "induction"
  description: string; // one sentence on what pattern it computes
}

export interface Candidate {
  text: string;
  prob: number;
}

/** Illustrative per-token numbers for an ASSUMED large model (Claude's architecture is not public). */
export interface AssumedScale {
  label: string; // e.g. "assumed 80-layer, 8 KV-head, 128-dim model, bf16"
  kvBytesPerToken: number;
  /** attention FLOPs to compute the new token's row against n cached keys (all layers) */
  attnFlopsForStep(n: number): number;
}

export interface StepResult {
  token: Token;
  candidates: Candidate[] | null; // next-token distribution shown for decode tokens; null for prefill
  /** wall time the toy engine spent on this step (ms) */
  ms: number;
}

export type SessionEvent =
  | { type: 'token'; step: StepResult }
  /** Context was compacted: older turns replaced by a summary; every token index changed. Renderers must fully redraw. */
  | { type: 'compact'; removedTokens: number; summary: Segment }
  /** Session restarted (new scenario or reset). Renderers must clear and redraw. */
  | { type: 'reset' }
  /** Scenario exhausted; step() keeps returning this. */
  | { type: 'done' };

export interface ScenarioInfo {
  id: string;
  title: string;
  description: string;
}

/** Engine-facing API the UI drives. Implemented by `createSession()` in src/engine/session.ts. */
export interface SessionAPI {
  readonly config: ModelConfig;
  readonly heads: readonly HeadInfo[];
  readonly scenarios: readonly ScenarioInfo[];
  readonly scenarioId: string;
  readonly assumed: AssumedScale;

  /** Context window capacity in tokens. Auto-compaction fires when the context reaches 92% of it. */
  readonly windowSize: number;
  setWindowSize(n: number): void;

  /** Current context contents, index-aligned with Token.index. */
  tokens(): readonly Token[];
  /** Segments currently (at least partially) in the context, in order. */
  segments(): readonly Segment[];
  /** Tokens still queued in the scenario (incl. injected text). */
  pending(): number;
  /** Total tokens ever processed this session, across compactions. */
  processed(): number;
  compactions(): number;

  /** Advance exactly one token (or emit compact/done). */
  step(): SessionEvent;
  /** Load a scenario (or reload the current one). Returns a 'reset' event. */
  reset(scenarioId?: string): SessionEvent;
  /** Queue custom text as a new segment right after whatever is currently being processed. */
  inject(kind: SegmentKind, text: string): void;

  /**
   * Attention weights of query position i over keys 0..i (length i+1, sums to 1), computed from the KV cache.
   * head = -1 means the mean over all heads of that layer.
   */
  attentionRow(layer: number, head: number, i: number): Float32Array;
}

/** Shared UI state. */
export interface ViewState {
  layer: number;
  head: number; // -1 = mean over heads
  /** token index under the pointer in any panel; null when nothing is hovered */
  hover: number | null;
  /** kv-cache: each step only computes the new row. full-recompute: each step visibly re-sweeps every row. */
  mode: 'kv-cache' | 'full-recompute';
  playing: boolean;
  tokensPerSecond: number;
}

export interface Store {
  get(): ViewState;
  set(patch: Partial<ViewState>): void;
  subscribe(fn: (s: ViewState, prev: ViewState) => void): () => void;
}

/** Every panel module exports `mountX(el, session, store): Panel`. The shell forwards every SessionEvent. */
export interface Panel {
  onEvent(e: SessionEvent): void;
  /** Called once per animation frame after all events of that frame were delivered. */
  frame?(): void;
  resize?(): void;
}
