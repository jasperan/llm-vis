// Approximate BPE-style tokenizer for the toy engine.
//
// HONESTY NOTE: Claude's tokenizer (vocabulary, merges, special tokens) is not public. This module does NOT
// reproduce it. It only produces token boundaries of a similar granularity, so that token counts and the look of
// the token stream are plausible: GPT-style regex pre-tokenization followed by a deterministic split of long words
// into 3-5 character pieces that prefer common English suffixes. The invariant `tokenize(t).join('') === t` always
// holds, so the context window shows the real text.

/** GPT-2 style pre-tokenization: contractions, leading-space words, numbers, punctuation runs, whitespace. */
const PRETOKEN = /'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

const MAX_WORD = 7; // words longer than this get split
const MAX_NUMBER_GROUP = 3;
const MAX_PUNCT_RUN = 4;
const MAX_SPACE_RUN = 8;

/** Common suffixes, longest first so the longest match wins. */
const SUFFIXES = [
  'ations', 'ation', 'ments', 'ment', 'ness', 'tion', 'sion', 'able', 'ible', 'ings', 'ally', 'ious', 'ence',
  'ance', 'ity', 'ing', 'ers', 'ive', 'ous', 'ful', 'est', 'ed', 'er', 'ly', 'es', 'al', 'ic', 's',
];

/** Split `stem` into pieces of 3..5 chars, as evenly as possible. Stems shorter than 6 stay whole. */
function evenPieces(stem: string): string[] {
  const n = stem.length;
  if (n <= 5) return [stem];
  const count = Math.ceil(n / 5);
  const base = Math.floor(n / count);
  const extra = n % count;
  const out: string[] = [];
  let at = 0;
  for (let i = 0; i < count; i++) {
    const len = base + (i < extra ? 1 : 0);
    out.push(stem.slice(at, at + len));
    at += len;
  }
  return out;
}

function splitWord(piece: string): string[] {
  const lead = piece.startsWith(' ') ? ' ' : '';
  const body = lead ? piece.slice(1) : piece;
  if (body.length <= MAX_WORD) return [piece];

  let stem = body;
  let suffix = '';
  for (const s of SUFFIXES) {
    if (body.length - s.length >= 3 && body.endsWith(s)) {
      suffix = s;
      stem = body.slice(0, body.length - s.length);
      break;
    }
  }
  const parts = evenPieces(stem);
  if (suffix) parts.push(suffix);
  parts[0] = lead + parts[0];
  return parts;
}

function chunk(s: string, size: number, out: string[]): void {
  for (let i = 0; i < s.length; i += size) out.push(s.slice(i, i + size));
}

function splitPiece(piece: string, out: string[]): void {
  const lead = piece.startsWith(' ') ? ' ' : '';
  const body = lead ? piece.slice(1) : piece;
  const c = body.charCodeAt(0);
  if (/^\p{L}/u.test(body)) {
    for (const p of splitWord(piece)) out.push(p);
  } else if (/^\p{N}/u.test(body)) {
    // numbers: groups of up to 3 digits, the leading space belongs to the first group
    const groups: string[] = [];
    chunk(body, MAX_NUMBER_GROUP, groups);
    groups[0] = lead + groups[0];
    for (const g of groups) out.push(g);
  } else if (body.length === 0 || /^\s/.test(body)) {
    chunk(piece, MAX_SPACE_RUN, out);
  } else if (c === 39 && piece.length <= 3) {
    out.push(piece); // contraction like 's or n't suffix
  } else {
    const groups: string[] = [];
    chunk(body, MAX_PUNCT_RUN, groups);
    groups[0] = lead + groups[0];
    for (const g of groups) out.push(g);
  }
}

/** Split text into approximate BPE tokens. Lossless: `tokenize(t).join('') === t`. */
export function tokenize(text: string): string[] {
  const out: string[] = [];
  let cursor = 0;
  for (const m of text.matchAll(PRETOKEN)) {
    const at = m.index ?? 0;
    if (at > cursor) out.push(text.slice(cursor, at)); // anything the regex skipped (defensive: keeps the invariant)
    splitPiece(m[0], out);
    cursor = at + m[0].length;
  }
  if (cursor < text.length) out.push(text.slice(cursor));
  return out;
}

/** Stable pseudo vocabulary id: FNV-1a hash of the token text, mod 100 000. */
export function tokenId(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0) % 100_000;
}
