import type { SegmentKind } from './types';

// Single source of truth for colors used by canvas renderers. styles.css mirrors these as CSS variables.
export const INK = {
  ground: '#0d1120', // page background: deep indigo night
  surface: '#141a2e', // panel fill
  raised: '#1c2440', // controls, hover fills
  rule: '#2a3354', // hairlines, empty cells
  text: '#dde2f0',
  muted: '#7e88a6',
} as const;

/** Category colors encode what each token is; they are the only saturated colors in the UI. */
export const KIND_COLOR: Record<SegmentKind, string> = {
  system: '#8fa2ff', // periwinkle
  tools: '#f2a65a', // amber
  skills: '#c792ff', // lilac
  memory: '#5fd0c4', // teal
  user: '#f5dc72', // butter
  thinking: '#8d96ad', // graphite
  assistant: '#ff8a9b', // coral
  tool_use: '#ffb94a', // marigold
  tool_result: '#80d48c', // sage
  summary: '#e6e9f5', // pale: compacted history
};

export const KIND_LABEL: Record<SegmentKind, string> = {
  system: 'System prompt',
  tools: 'Tool definitions',
  skills: 'Skill box',
  memory: 'Memory (CLAUDE.md)',
  user: 'User',
  thinking: 'Thinking',
  assistant: 'Assistant',
  tool_use: 'Tool call',
  tool_result: 'Tool result',
  summary: 'Compaction summary',
};

/** Attention heat ramp stops (t in 0..1): night → indigo → magenta → ember → warm white. */
const HEAT_STOPS: readonly [number, number, number, number][] = [
  [0.0, 13, 17, 32],
  [0.15, 40, 38, 110],
  [0.4, 150, 48, 140],
  [0.7, 240, 110, 70],
  [1.0, 255, 236, 200],
];

/** 256-entry RGB lookup table for the heat ramp, packed as [r,g,b, r,g,b, ...]. */
export const HEAT_LUT: Uint8ClampedArray = (() => {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s = 0;
    while (s < HEAT_STOPS.length - 2 && t > HEAT_STOPS[s + 1][0]) s++;
    const [t0, r0, g0, b0] = HEAT_STOPS[s];
    const [t1, r1, g1, b1] = HEAT_STOPS[s + 1];
    const f = (t - t0) / (t1 - t0);
    lut[i * 3] = r0 + (r1 - r0) * f;
    lut[i * 3 + 1] = g0 + (g1 - g0) * f;
    lut[i * 3 + 2] = b0 + (b1 - b0) * f;
  }
  return lut;
})();

export const FONT = {
  display: '"Bricolage Grotesque", system-ui, sans-serif',
  body: '"IBM Plex Sans", system-ui, sans-serif',
  mono: '"IBM Plex Mono", ui-monospace, monospace',
} as const;
