// Small DOM and formatting helpers shared by the shell panels (controls, pipeline, dist).

export type Child = Node | string | null | undefined | false;

/** Create an element. `class` and `text` are special props; `true` sets a boolean attribute, `false` skips it. */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Record<string, string | boolean> = {},
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === false) continue;
    if (k === 'class') node.className = v as string;
    else if (k === 'text') node.textContent = v as string;
    else node.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children) if (c) node.append(c);
  return node;
}

/** Make whitespace in a token visible: space, newline, tab. */
export function visible(text: string): string {
  return text.replace(/ /g, '\u00b7').replace(/\n/g, '\u21b5').replace(/\t/g, '\u21e5');
}

/** Three significant digits, no exponent, thousands separators for large values. */
function sig(x: number): string {
  if (x >= 100) return Math.round(x).toLocaleString('en-US');
  if (x === 0) return '0';
  return x.toPrecision(3);
}

/** Decimal units, matching how model-serving docs quote KV cache sizes. */
export function formatBytes(n: number): string {
  if (n < 1e6) return `${sig(n / 1e3)} KB`;
  if (n < 1e9) return `${sig(n / 1e6)} MB`;
  return `${sig(n / 1e9)} GB`;
}

export function formatGflop(flops: number): string {
  return `${sig(flops / 1e9)} GFLOP`;
}

export function formatInt(n: number): string {
  return Math.round(n).toLocaleString('en-US');
}
