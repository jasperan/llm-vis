// Scripted scenarios for the toy engine. Every text here is original stand-in content written for this demo.
// In particular the "system prompt", tool schemas, skills and memory below are NOT Anthropic's real prompts or
// Claude Code's real tool definitions; they only have a similar shape so the context window looks realistic.
//
// A scenario is an ordered list of segments. The engine "reads" prefill segments (system, tools, skills, memory,
// user, tool results) and "generates" decode segments (thinking, assistant, tool calls) token by token.

import type { Phase, ScenarioInfo, Segment, SegmentKind } from '../types';

export type SegmentSeed = Omit<Segment, 'id'>;

const PHASE_BY_KIND: Record<SegmentKind, Phase> = {
  system: 'prefill',
  tools: 'prefill',
  skills: 'prefill',
  memory: 'prefill',
  user: 'prefill',
  thinking: 'decode',
  assistant: 'decode',
  tool_use: 'decode',
  tool_result: 'prefill',
  summary: 'prefill',
};

/** prefill for text the model reads, decode for text the model writes. */
export function phaseForKind(kind: SegmentKind): Phase {
  return PHASE_BY_KIND[kind];
}

function seg(kind: SegmentKind, label: string, text: string): SegmentSeed {
  return { kind, label, text, phase: phaseForKind(kind) };
}

/** `cat -n` style listing, as a file-reading tool might return it. */
function numbered(lines: string[], start = 1): string {
  return lines.map((l, i) => `${String(i + start).padStart(6, ' ')}\t${l}`).join('\n');
}

function call(tool: string, input: Record<string, unknown>): string {
  return JSON.stringify({ tool, input });
}

function toolDef(
  name: string,
  description: string,
  props: Record<string, [type: string, description: string]>,
  required: string[],
): SegmentSeed {
  const properties: Record<string, { type: string; description: string }> = {};
  for (const [k, [type, d]] of Object.entries(props)) properties[k] = { type, description: d };
  const text = JSON.stringify({ name, description, input_schema: { type: 'object', properties, required } });
  return seg('tools', `Tool: ${name}`, text);
}

// ---------------------------------------------------------------------------------------------------------------
// Shared static prefix pieces
// ---------------------------------------------------------------------------------------------------------------

const CODE_SYSTEM = `You are Relay, a command-line coding assistant. You help the user with software engineering work in their project: fixing bugs, adding features, refactoring and explaining code.

How to work
- Read the code before you change it. Search first, then open the files that matter.
- Make the smallest change that solves the problem and keep the existing style.
- Use tools to act. Do not guess file contents or command output.
- After editing, run the relevant tests and report what happened, including failures.
- If a request is ambiguous or risky, ask one short question before acting.

Tone
- Be concise and direct. Plain text, no emoji.
- Say what you changed and why in a few sentences. Refer to code as path:line.

Safety
- Never run destructive commands (rm -rf, force pushes, dropping data) without explicit approval.
- Never print secrets from environment files.
- Stay inside the project directory unless asked.

Working with git
- Check git status before you start and leave the user's unrelated changes alone.
- Never commit unless asked. When asked, write a short imperative subject line.

Working with files
- Prefer editing an existing file to creating a new one.
- Do not create documentation files unless the user asks for them.
- Quote paths that contain spaces.

Tool calls are JSON objects with a tool name and an input object. Wait for the result before you continue.`;

const CODE_TOOLS: SegmentSeed[] = [
  toolDef(
    'Read',
    'Read a file. Output lines are prefixed with line numbers.',
    { file_path: ['string', 'Absolute path'], offset: ['integer', 'First line'], limit: ['integer', 'Line count'] },
    ['file_path'],
  ),
  toolDef(
    'Edit',
    'Replace one exact string in a file. Fails if old_string is not unique.',
    { file_path: ['string', 'Absolute path'], old_string: ['string', 'Text to replace'], new_string: ['string', 'Replacement'] },
    ['file_path', 'old_string', 'new_string'],
  ),
  toolDef(
    'Write',
    'Create or overwrite a file with the given content.',
    { file_path: ['string', 'Absolute path'], content: ['string', 'File content'] },
    ['file_path', 'content'],
  ),
  toolDef(
    'Bash',
    'Run a shell command in the project directory and return its output.',
    { command: ['string', 'Command line'], timeout: ['integer', 'Milliseconds before the command is stopped'] },
    ['command'],
  ),
  toolDef(
    'Grep',
    'Search file contents with a regular expression.',
    { pattern: ['string', 'Regex to find'], path: ['string', 'Directory or file'], glob: ['string', 'File filter'] },
    ['pattern'],
  ),
  toolDef(
    'Glob',
    'Find files by name pattern, newest first.',
    { pattern: ['string', 'Glob such as src/**/*.py'], path: ['string', 'Directory to search'] },
    ['pattern'],
  ),
  toolDef(
    'WebFetch',
    'Fetch a web page and return its text.',
    { url: ['string', 'Page address'], prompt: ['string', 'What to extract'] },
    ['url'],
  ),
];

const CODE_SKILLS = `Available skills (invoke one by name when the task matches):
- commit: write a clear commit message for the staged changes
- review: review a diff for bugs and style problems
- test-writer: add focused unit tests for a function
- refactor: restructure code without changing behaviour
- docs: update the README and docstrings
- debug: trace a failing test to its root cause
- migrate: plan and apply a dependency upgrade
- perf: profile a slow path and suggest fixes
- release: bump the version and draft release notes
- explain: walk through unfamiliar code step by step
- lint-fix: apply safe automatic lint fixes and report the rest
- security: look for injection, unsafe deserialization and leaked secrets`;

const CODE_MEMORY = `# Project notes (CLAUDE.md)
Service: checkout-api. Python 3.12, pytest, ruff.
- Run tests with: pytest -q
- Lint with: ruff check .
- Money is stored as integer cents. Never use float for stored amounts.
- Public functions in src/checkout/pricing.py are used by other teams, so keep their signatures.
- Tests live in tests/, one file per module.
- Keep docs/ in sync when behaviour changes.
- Do not edit files under migrations/ by hand.
- Branch names look like feature/ticket-short-name.`;

// ---------------------------------------------------------------------------------------------------------------
// Scenario 1: Claude Code style agent loop
// ---------------------------------------------------------------------------------------------------------------

const PRICING_PY = [
  '"""Pricing helpers for checkout-api. All amounts are integer cents."""',
  '',
  'from __future__ import annotations',
  '',
  'from dataclasses import dataclass',
  'from decimal import Decimal, ROUND_HALF_UP',
  '',
  'TAX_RATE = Decimal("0.0825")',
  'MAX_DISCOUNT_PERCENT = 60',
  '',
  '# (minimum quantity, discount percent), checked from the largest tier down',
  'BULK_TIERS = [(50, 20), (25, 15), (10, 10)]',
  '',
  '',
  '@dataclass(frozen=True)',
  'class LineItem:',
  '    sku: str',
  '    unit_price_cents: int',
  '    quantity: int = 1',
  '',
  '    @property',
  '    def subtotal_cents(self) -> int:',
  '        return self.unit_price_cents * self.quantity',
  '',
  '',
  'def apply_discount(amount_cents: int, percent: float) -> int:',
  '    """Return amount_cents reduced by percent, in whole cents."""',
  '    if percent < 0 or percent > MAX_DISCOUNT_PERCENT:',
  '        raise ValueError(f"discount out of range: {percent}")',
  '    discounted = amount_cents * (1 - percent / 100)',
  '    return int(discounted)',
  '',
  '',
  'def bulk_discount_percent(quantity: int) -> int:',
  '    """Percent off when buying `quantity` units of one SKU."""',
  '    for minimum, percent in BULK_TIERS:',
  '        if quantity > minimum:',
  '            return percent',
  '    return 0',
  '',
  '',
  'def line_total_cents(item: LineItem) -> int:',
  '    """Subtotal of one line after the bulk discount."""',
  '    percent = bulk_discount_percent(item.quantity)',
  '    return apply_discount(item.subtotal_cents, percent)',
  '',
  '',
  'def tax_cents(amount_cents: int) -> int:',
  '    """Sales tax on amount_cents, rounded half up."""',
  '    tax = Decimal(amount_cents) * TAX_RATE',
  '    return int(tax.quantize(Decimal("1"), rounding=ROUND_HALF_UP))',
  '',
  '',
  'def order_total_cents(items: list[LineItem], coupon_percent: float = 0) -> int:',
  '    """Total for an order: bulk discounts, then the coupon, then tax."""',
  '    subtotal = sum(line_total_cents(item) for item in items)',
  '    subtotal = apply_discount(subtotal, coupon_percent)',
  '    return subtotal + tax_cents(subtotal)',
  '',
  '',
  'def format_cents(amount_cents: int) -> str:',
  '    """Render cents as a dollar string, for example 1999 -> $19.99."""',
  '    dollars, cents = divmod(amount_cents, 100)',
  '    return f"${dollars}.{cents:02d}"',
];

const TEST_PRICING_PY = [
  'import pytest',
  '',
  'from checkout.pricing import (',
  '    LineItem,',
  '    apply_discount,',
  '    bulk_discount_percent,',
  '    format_cents,',
  '    order_total_cents,',
  ')',
  '',
  '',
  'def test_apply_discount_rounding():',
  '    # 995 * 0.9 = 895.5, which must round half up to 896',
  '    assert apply_discount(995, 10) == 896',
  '',
  '',
  'def test_apply_discount_whole_cents():',
  '    assert apply_discount(2000, 25) == 1500',
  '',
  '',
  'def test_bulk_discount_boundary():',
  '    assert bulk_discount_percent(9) == 0',
  '    assert bulk_discount_percent(10) == 10',
  '    assert bulk_discount_percent(25) == 15',
  '',
  '',
  'def test_order_total_with_coupon():',
  '    items = [LineItem("pen", 150, 12), LineItem("pad", 400, 2)]',
  '    assert order_total_cents(items, coupon_percent=5) == 2489',
  '',
  '',
  'def test_format_cents():',
  '    assert format_cents(1999) == "$19.99"',
];

const PRICING_DOC = [
  '# Pricing rules',
  '',
  'All amounts in checkout-api are integer cents.',
  '',
  '## Discounts',
  '',
  'Bulk discounts apply per line item: 10 units or more take 10% off,',
  '25 or more take 15%, and 50 or more take 20%.',
  '',
  'A coupon is applied to the order subtotal after bulk discounts and may not',
  'exceed 60%. Discounts are truncated to whole cents.',
  '',
  '## Tax',
  '',
  'Tax is 8.25% of the discounted subtotal, rounded half up.',
];

const LEGACY_PY = [
  '"""Legacy discount helpers kept for the 2019 invoicing importer. Do not use in new code."""',
  '',
  'import math',
  '',
  '',
  'def apply_discount_legacy(total, pct):',
  '    """Return total reduced by pct percent. total is a float in dollars."""',
  '    if pct <= 0:',
  '        return total',
  '    reduced = total - total * pct / 100.0',
  '    # The importer pins this behaviour: always round the customer price down',
  '    return math.floor(reduced * 100) / 100.0',
  '',
  '',
  'def apply_tiered_legacy(total, tiers):',
  '    """Apply the first tier whose threshold the total reaches.',
  '',
  '    tiers is a list of (threshold_dollars, pct) sorted from high to low.',
  '    """',
  '    for threshold, pct in tiers:',
  '        if total >= threshold:',
  '            return apply_discount_legacy(total, pct)',
  '    return total',
  '',
  '',
  'def legacy_invoice_lines(rows):',
  '    """Convert importer rows into (sku, dollars) pairs, skipping blank SKUs."""',
  '    lines = []',
  '    for row in rows:',
  '        sku = (row.get("sku") or "").strip()',
  '        if not sku:',
  '            continue',
  '        price = float(row.get("price", 0))',
  '        qty = int(row.get("qty", 1))',
  '        lines.append((sku, apply_discount_legacy(price * qty, row.get("pct", 0))))',
  '    return lines',
  '',
  '',
  'def legacy_total(rows):',
  '    return round(sum(amount for _, amount in legacy_invoice_lines(rows)), 2)',
];

const ORDERS_PY = [
  '"""Order assembly: turns cart rows into a priced order."""',
  '',
  'from __future__ import annotations',
  '',
  'from dataclasses import dataclass, field',
  'from datetime import datetime, timezone',
  '',
  'from checkout.pricing import LineItem, format_cents, order_total_cents',
  'from checkout.tax_regions import region_for_zip',
  '',
  '',
  '@dataclass',
  'class Order:',
  '    order_id: str',
  '    items: list[LineItem]',
  '    zip_code: str',
  '    coupon_percent: float = 0',
  '    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))',
  '',
  '    @property',
  '    def total_cents(self) -> int:',
  '        return order_total_cents(self.items, self.coupon_percent)',
  '',
  '    def receipt(self) -> str:',
  '        lines = [f"Order {self.order_id}"]',
  '        for item in self.items:',
  '            amount = format_cents(item.subtotal_cents)',
  '            lines.append(f"  {item.sku} x{item.quantity}  {amount}")',
  '        lines.append(f"Total: {format_cents(self.total_cents)}")',
  '        return "\\n".join(lines)',
  '',
  '',
  'def build_order(order_id: str, rows: list[dict], zip_code: str, coupon_percent: float = 0) -> Order:',
  '    """Create an Order from cart rows such as {"sku": "pen", "price": 150, "qty": 12}."""',
  '    items = []',
  '    for row in rows:',
  '        if row["qty"] <= 0:',
  '            raise ValueError(f"bad quantity for {row[\'sku\']}")',
  '        items.append(LineItem(row["sku"], row["price"], row["qty"]))',
  '    region_for_zip(zip_code)  # raises UnknownRegion for invalid codes',
  '    return Order(order_id, items, zip_code, coupon_percent)',
  '',
  '',
  'def apply_loyalty_coupon(order: Order, years_as_customer: int) -> Order:',
  '    """Loyal customers get 1% per year, capped at 10%."""',
  '    order.coupon_percent = min(10, years_as_customer)',
  '    return order',
];

const CHANGELOG = [
  '# Changelog',
  '',
  '## Unreleased',
  '',
  '- Add region lookup for Canadian postal codes.',
  '',
  '## 2.4.1',
  '',
  '- Fix receipt layout for orders with more than nine line items.',
  '- Raise a clear error when a cart row has a non-positive quantity.',
];

const claudeCode: SegmentSeed[] = [
  seg('system', 'System prompt', CODE_SYSTEM),
  ...CODE_TOOLS,
  seg('skills', 'Skill box', CODE_SKILLS),
  seg('memory', 'CLAUDE.md', CODE_MEMORY),

  seg(
    'user',
    'User',
    'The test test_apply_discount_rounding in tests/test_pricing.py is failing. Find the cause and fix it. Please keep the public API as it is.',
  ),
  seg(
    'thinking',
    'Thinking',
    'The test name points at rounding in a discount function, so I expect a bug in how a discounted amount is turned back into whole cents. Before I touch anything I want to see where discounts are computed and who else calls the function, because the project notes say other teams depend on the public signatures. A search for the function definition is the cheapest first step. After that I can open the test file and check exactly which behaviour it expects.',
  ),
  seg('tool_use', 'Tool call: Grep', call('Grep', { pattern: 'def apply_discount', path: 'src' })),
  seg(
    'tool_result',
    'Tool result: Grep',
    'src/checkout/pricing.py:26:def apply_discount(amount_cents: int, percent: float) -> int:\nsrc/checkout/legacy.py:6:def apply_discount_legacy(total, pct):',
  ),
  seg(
    'thinking',
    'Thinking',
    'Two hits, but the failing test imports from checkout.pricing, so the first one is the target. The second is a legacy variant that works in dollars, and I should not confuse the two. Let me list the tests so I read the right file.',
  ),
  seg('tool_use', 'Tool call: Glob', call('Glob', { pattern: 'tests/**/*.py' })),
  seg(
    'tool_result',
    'Tool result: Glob',
    'tests/test_pricing.py\ntests/test_orders.py\ntests/test_legacy.py\ntests/test_cart.py\ntests/test_tax_regions.py\ntests/conftest.py',
  ),
  seg('tool_use', 'Tool call: Read', call('Read', { file_path: '/work/checkout-api/src/checkout/pricing.py' })),
  seg('tool_result', 'Tool result: Read', numbered(PRICING_PY)),
  seg('tool_use', 'Tool call: Read', call('Read', { file_path: '/work/checkout-api/tests/test_pricing.py' })),
  seg('tool_result', 'Tool result: Read', numbered(TEST_PRICING_PY)),
  seg(
    'thinking',
    'Thinking',
    'Found it. apply_discount multiplies the amount by a float factor and then calls int(), which truncates toward zero. For 995 cents at 10 percent the product is 895.5, so int() gives 895 while the test expects 896, which is round half up. The tax function in the same file already uses Decimal with ROUND_HALF_UP, so doing the same here is consistent with the rest of the module, and it avoids binary floating point surprises for values like 0.1. I will convert through Decimal and keep the signature exactly as it is, because other teams call this function. Passing str(percent) into Decimal keeps a value like 12.5 exact instead of inheriting float noise.',
  ),
  seg(
    'tool_use',
    'Tool call: Edit',
    call('Edit', {
      file_path: '/work/checkout-api/src/checkout/pricing.py',
      old_string: '    discounted = amount_cents * (1 - percent / 100)\n    return int(discounted)',
      new_string:
        '    factor = Decimal(1) - Decimal(str(percent)) / Decimal(100)\n    discounted = Decimal(amount_cents) * factor\n    return int(discounted.quantize(Decimal("1"), rounding=ROUND_HALF_UP))',
    }),
  ),
  seg('tool_result', 'Tool result: Edit', 'The file /work/checkout-api/src/checkout/pricing.py has been updated.'),
  seg('tool_use', 'Tool call: Bash', call('Bash', { command: 'pytest -q tests/test_pricing.py' })),
  seg(
    'tool_result',
    'Tool result: Bash',
    [
      '..F..                                                                     [100%]',
      '=================================== FAILURES ===================================',
      '____________________________ test_bulk_discount_boundary ____________________________',
      '',
      '    def test_bulk_discount_boundary():',
      '        assert bulk_discount_percent(9) == 0',
      '>       assert bulk_discount_percent(10) == 10',
      'E       assert 0 == 10',
      'E        +  where 0 = bulk_discount_percent(10)',
      '',
      'tests/test_pricing.py:23: AssertionError',
      '=========================== short test summary info ============================',
      'FAILED tests/test_pricing.py::test_bulk_discount_boundary - assert 0 == 10',
      '1 failed, 4 passed in 0.09s',
    ].join('\n'),
  ),
  seg(
    'thinking',
    'Thinking',
    'The rounding test passes now, but a different test in the same file fails. The boundary check expects exactly 10 units to get the first tier, and bulk_discount_percent returns 0. Looking at the code I read earlier, the loop uses a strict greater-than, so a quantity equal to the tier minimum misses it. The docs and the test both say 10 or more, and the constant is named as a minimum, so this is a second real bug right next to the one I was asked about. It is a one character change and does not alter any signature, so I will fix it and run the whole suite.',
  ),
  seg(
    'tool_use',
    'Tool call: Edit',
    call('Edit', {
      file_path: '/work/checkout-api/src/checkout/pricing.py',
      old_string: '        if quantity > minimum:',
      new_string: '        if quantity >= minimum:',
    }),
  ),
  seg('tool_result', 'Tool result: Edit', 'The file /work/checkout-api/src/checkout/pricing.py has been updated.'),
  seg('tool_use', 'Tool call: Bash', call('Bash', { command: 'pytest -q' })),
  seg(
    'tool_result',
    'Tool result: Bash',
    '.......................                                                  [100%]\n23 passed in 0.31s',
  ),
  seg('tool_use', 'Tool call: Bash', call('Bash', { command: 'git diff' })),
  seg(
    'tool_result',
    'Tool result: Bash',
    [
      'diff --git a/src/checkout/pricing.py b/src/checkout/pricing.py',
      'index 3f2a9c1..8b41d07 100644',
      '--- a/src/checkout/pricing.py',
      '+++ b/src/checkout/pricing.py',
      '@@ -27,8 +27,9 @@ def apply_discount(amount_cents: int, percent: float) -> int:',
      '     """Return amount_cents reduced by percent, in whole cents."""',
      '     if percent < 0 or percent > MAX_DISCOUNT_PERCENT:',
      '         raise ValueError(f"discount out of range: {percent}")',
      '-    discounted = amount_cents * (1 - percent / 100)',
      '-    return int(discounted)',
      '+    factor = Decimal(1) - Decimal(str(percent)) / Decimal(100)',
      '+    discounted = Decimal(amount_cents) * factor',
      '+    return int(discounted.quantize(Decimal("1"), rounding=ROUND_HALF_UP))',
      ' ',
      ' ',
      ' def bulk_discount_percent(quantity: int) -> int:',
      '@@ -34,7 +35,7 @@ def bulk_discount_percent(quantity: int) -> int:',
      '     """Percent off when buying `quantity` units of one SKU."""',
      '     for minimum, percent in BULK_TIERS:',
      '-        if quantity > minimum:',
      '+        if quantity >= minimum:',
      '             return percent',
      '     return 0',
    ].join('\n'),
  ),
  seg(
    'assistant',
    'Assistant',
    'Fixed. There were two bugs in src/checkout/pricing.py.\n\n1. apply_discount used int() on a float, which truncates. It now rounds half up with Decimal, the same way tax_cents does, so 995 cents at 10% gives 896. This is what the failing test checked.\n2. bulk_discount_percent used > instead of >=, so exactly 10, 25 or 50 units missed their tier. test_bulk_discount_boundary caught this once the first bug was out of the way.\n\nThe full suite passes (23 tests) and no function signatures changed.',
  ),

  seg(
    'user',
    'User',
    'Thanks. Add a test that a negative discount raises ValueError, and check that docs/pricing.md still describes the rounding correctly. Also, does the legacy module have the same truncation problem, and is anything else that calls apply_discount affected? Add a line to CHANGELOG.md too.',
  ),
  seg(
    'thinking',
    'Thinking',
    'Several small jobs. The test is easy because apply_discount already raises ValueError for negative percentages. For the docs I should look for any mention of rounding or truncation, since I just changed that behaviour. For the legacy module I need to read it rather than assume, because the earlier grep showed it works in dollars with floats. I should also look at the other callers of the function, and then update the changelog.',
  ),
  seg('tool_use', 'Tool call: Grep', call('Grep', { pattern: 'round|truncat', path: 'docs' })),
  seg(
    'tool_result',
    'Tool result: Grep',
    'docs/pricing.md:11:exceed 60%. Discounts are truncated to whole cents.\ndocs/pricing.md:16:Tax is 8.25% of the discounted subtotal, rounded half up.',
  ),
  seg('tool_use', 'Tool call: Read', call('Read', { file_path: '/work/checkout-api/docs/pricing.md' })),
  seg('tool_result', 'Tool result: Read', numbered(PRICING_DOC)),
  seg('tool_use', 'Tool call: Read', call('Read', { file_path: '/work/checkout-api/src/checkout/legacy.py' })),
  seg('tool_result', 'Tool result: Read', numbered(LEGACY_PY)),
  seg('tool_use', 'Tool call: Grep', call('Grep', { pattern: 'apply_discount|order_total_cents', path: 'src' })),
  seg(
    'tool_result',
    'Tool result: Grep',
    'src/checkout/pricing.py:26:def apply_discount(amount_cents: int, percent: float) -> int:\nsrc/checkout/pricing.py:48:    return apply_discount(item.subtotal_cents, percent)\nsrc/checkout/pricing.py:61:    subtotal = apply_discount(subtotal, coupon_percent)\nsrc/checkout/pricing.py:62:    return subtotal + tax_cents(subtotal)\nsrc/checkout/orders.py:8:from checkout.pricing import LineItem, format_cents, order_total_cents\nsrc/checkout/orders.py:23:        return order_total_cents(self.items, self.coupon_percent)',
  ),
  seg('tool_use', 'Tool call: Read', call('Read', { file_path: '/work/checkout-api/src/checkout/orders.py' })),
  seg('tool_result', 'Tool result: Read', numbered(ORDERS_PY)),
  seg('tool_use', 'Tool call: Read', call('Read', { file_path: '/work/checkout-api/CHANGELOG.md' })),
  seg('tool_result', 'Tool result: Read', numbered(CHANGELOG)),
  seg(
    'thinking',
    'Thinking',
    'Line 11 of the docs is now wrong, because discounts round half up instead of being truncated. I will correct that sentence. The legacy module is different: apply_discount_legacy deliberately uses math.floor, and a comment says the importer pins that behaviour, so the rounding there is intentional rather than a bug. Changing it would alter old invoices, so I will leave it alone and mention it in my answer. The only other callers go through order_total_cents. Orders pass whole-cent amounts and a coupon percentage that is a plain number, so converting through str(percent) is safe, and the only visible effect is that a half cent now rounds up instead of down, which is the intended fix. Loyalty coupons are integers up to 10, so nothing changes there. Next I will edit the docs, add the changelog line, add the new test beside the other discount tests, and finally run the suite with coverage and lint.',
  ),
  seg(
    'tool_use',
    'Tool call: Edit',
    call('Edit', {
      file_path: '/work/checkout-api/docs/pricing.md',
      old_string: 'Discounts are truncated to whole cents.',
      new_string: 'Discounts are rounded half up to whole cents.',
    }),
  ),
  seg('tool_result', 'Tool result: Edit', 'The file /work/checkout-api/docs/pricing.md has been updated.'),
  seg(
    'tool_use',
    'Tool call: Edit',
    call('Edit', {
      file_path: '/work/checkout-api/CHANGELOG.md',
      old_string: '- Add region lookup for Canadian postal codes.',
      new_string:
        '- Add region lookup for Canadian postal codes.\n- Fix discount rounding: amounts now round half up instead of truncating, and quantities equal to a bulk tier minimum now get the tier discount.',
    }),
  ),
  seg('tool_result', 'Tool result: Edit', 'The file /work/checkout-api/CHANGELOG.md has been updated.'),
  seg(
    'tool_use',
    'Tool call: Edit',
    call('Edit', {
      file_path: '/work/checkout-api/tests/test_pricing.py',
      old_string: 'def test_apply_discount_whole_cents():',
      new_string:
        'def test_apply_discount_rejects_negative():\n    with pytest.raises(ValueError):\n        apply_discount(1000, -5)\n\n\ndef test_apply_discount_whole_cents():',
    }),
  ),
  seg('tool_result', 'Tool result: Edit', 'The file /work/checkout-api/tests/test_pricing.py has been updated.'),
  seg(
    'tool_use',
    'Tool call: Bash',
    call('Bash', { command: 'pytest -q --cov=checkout --cov-report=term-missing && ruff check .' }),
  ),
  seg(
    'tool_result',
    'Tool result: Bash',
    [
      '........................                                                 [100%]',
      '---------- coverage: platform linux, python 3.12.4-final-0 ----------',
      'Name                       Stmts   Miss  Cover   Missing',
      '--------------------------------------------------------',
      'src/checkout/__init__.py       0      0   100%',
      'src/checkout/cart.py          44      2    95%   58-59',
      'src/checkout/legacy.py        21      0   100%',
      'src/checkout/orders.py        67      4    94%   101-104',
      'src/checkout/pricing.py       31      0   100%',
      'src/checkout/tax_regions.py   29      0   100%',
      '--------------------------------------------------------',
      'TOTAL                        192      6    97%',
      '',
      '24 passed in 0.38s',
      'All checks passed!',
    ].join('\n'),
  ),
  seg(
    'thinking',
    'Thinking',
    'Everything passes with 24 tests and lint is clean, and pricing.py has full coverage. The answer should cover the three things asked: the new test, the docs correction, and the verdict on the legacy module with the reason I left it unchanged.',
  ),
  seg(
    'assistant',
    'Assistant',
    'All done.\n\n- Added test_apply_discount_rejects_negative to tests/test_pricing.py.\n- Corrected docs/pricing.md line 11: discounts now round half up instead of being truncated.\n- Added a line under Unreleased in CHANGELOG.md that describes both fixes.\n- The legacy module does truncate, but on purpose. apply_discount_legacy uses math.floor and a comment in src/checkout/legacy.py:10 says the 2019 importer pins that behaviour, so I left it unchanged.\n- Other callers are unaffected. Everything else reaches apply_discount through order_total_cents, which passes whole cents and plain numeric coupon percentages. The only visible change is that an exact half cent now rounds up.\n\nThe suite passes (24 tests, 97% coverage) and ruff reports no issues.',
  ),
];

// ---------------------------------------------------------------------------------------------------------------
// Scenario 2: plain chat
// ---------------------------------------------------------------------------------------------------------------

const chat: SegmentSeed[] = [
  seg(
    'system',
    'System prompt',
    'You are a friendly assistant for everyday questions. Answer clearly and briefly, in plain language. If you are not sure, say so. Do not invent facts. Prefer short paragraphs and concrete examples over lists.',
  ),
  seg('user', 'User', 'Why is the sky blue, but sunsets are red?'),
  seg(
    'thinking',
    'Thinking',
    'This is Rayleigh scattering. Short wavelengths scatter more, so blue light comes at us from every direction. At sunset the light crosses far more air, and most of the blue has been scattered away before it reaches the eye. I should keep it short and avoid equations.',
  ),
  seg(
    'assistant',
    'Assistant',
    'Sunlight contains every color. Air molecules scatter short wavelengths such as blue much more strongly than long ones such as red, so during the day blue light is bounced across the whole sky and reaches your eyes from every direction.\n\nAt sunset the light has to cross a much thicker slice of atmosphere. Most of the blue is scattered out of the beam on the way, and what is left is mostly orange and red.',
  ),
  seg('user', 'User', 'Does that also explain why the moon looks red during an eclipse?'),
  seg(
    'thinking',
    'Thinking',
    'Yes, same mechanism. During a total lunar eclipse the only sunlight reaching the moon has been bent through Earth atmosphere. That light has lost its blue, so the moon glows dull red. A good short answer connects it to the previous one.',
  ),
  seg(
    'assistant',
    'Assistant',
    'Yes, it is the same effect. In a total lunar eclipse the moon sits in Earth shadow, but a little sunlight still reaches it after bending through our atmosphere. That light has passed through the same thick air as a sunset, so the blue is gone and the moon looks coppery red.',
  ),
  seg('user', 'User', 'Why do sunsets sometimes look extra vivid after a volcanic eruption?'),
  seg(
    'thinking',
    'Thinking',
    'Volcanoes put fine particles and sulfur compounds high into the stratosphere. They scatter and filter sunlight and can last for months. The sky glows more intensely red and purple near sunrise and sunset, and sometimes there is a second afterglow after the sun has set. I should be careful not to overclaim the effect size, and just describe it.',
  ),
  seg(
    'assistant',
    'Assistant',
    'A large eruption can lift tiny droplets and dust far above the weather, into the stratosphere. They spread around the planet and stay there for months. When the low sun shines through them, they scatter even more of the remaining blue away and add their own glow, so the reds and purples get deeper. People sometimes see a second glow in the sky after the sun has already set.',
  ),
  seg('user', 'User', 'Does the sky on Mars follow the same rule? I heard its sunsets are blue.'),
  seg(
    'thinking',
    'Thinking',
    'Mars has a thin atmosphere full of fine dust. The dust is mostly reddish and absorbs blue light, so the daytime sky looks butterscotch or pinkish. At sunset the effect flips: fine dust scatters blue light forward in a narrow glow around the sun, so the sky near the setting sun looks blue. That matches what the rovers photographed. I should explain the flip without claiming more than I know about the exact particle sizes.',
  ),
  seg(
    'assistant',
    'Assistant',
    'Yes, and it is the reverse of what we see on Earth. The Martian air is thin but carries a lot of fine reddish dust. During the day the dust absorbs blue light, so the sky looks tan or pink. Near sunset, dust particles scatter blue light mostly forward, in a narrow glow around the sun, so that small patch of sky looks blue while the rest stays warm. Rover cameras have photographed exactly this.\n\nThe scattering rule is the same, but the particles are different. On Earth, tiny air molecules scatter blue sideways in every direction. On Mars, larger dust grains decide the color.',
  ),
  seg('user', 'User', 'Nice. Give me a one-line way to remember all of it.'),
  seg(
    'thinking',
    'Thinking',
    'They want something memorable, one line. Blue scatters away, red survives the long trip. Extra dust only deepens it.',
  ),
  seg(
    'assistant',
    'Assistant',
    'Blue gets scattered everywhere, red survives the long trip, and dust in the sky turns up the color.',
  ),
];

// ---------------------------------------------------------------------------------------------------------------
// Scenario 3: web research agent
// ---------------------------------------------------------------------------------------------------------------

const RESEARCH_SYSTEM = `You are Scout, a research assistant that answers questions from web sources. Search first, then open the most relevant pages and read them before you answer.

Rules
- Base every claim on a page you actually read and cite it as [1], [2] and so on.
- Prefer primary sources and recent pages. Note when sources disagree.
- Keep the final answer short: a direct answer first, then the supporting detail.
- If the pages do not answer the question, say what is missing.

Tool calls are JSON objects with a tool name and an input object.`;

const RESEARCH_TOOLS: SegmentSeed[] = [
  toolDef(
    'WebSearch',
    'Search the web and return titles, addresses and snippets.',
    { query: ['string', 'Search terms'], max_results: ['integer', 'Number of results'] },
    ['query'],
  ),
  toolDef(
    'WebFetch',
    'Fetch a web page and return its text.',
    { url: ['string', 'Page address'], prompt: ['string', 'What to extract'] },
    ['url'],
  ),
];

const RESEARCH_SKILLS = `Available skills (invoke one by name when the task matches):
- cite-check: verify that each claim matches its source
- summarize: condense a long page into key points
- compare: build a table comparing options
- timeline: order events by date
- glossary: define technical terms used in an answer`;

const PAGE_ONE = `# Why the KV cache dominates serving memory

Autoregressive language models generate one token at a time. Each new token has to attend to every earlier token, and the keys and values of those earlier tokens never change once they have been computed. A serving system therefore stores them in a key-value cache instead of recomputing them for every step.

The cache is large. For each token the model keeps one key vector and one value vector in every layer. The size per token is two (keys and values) times the number of layers times the number of key-value heads times the head dimension times the bytes per number. For a model with 32 layers, 8 key-value heads, a head dimension of 128 and 16-bit numbers that is 131,072 bytes, or 128 KiB, per token. A single 8,000 token conversation then needs about a gigabyte of cache before any weights are counted.

Because the cache grows with every token and with every concurrent request, it often limits how many requests fit on one accelerator more than the weights do. Three families of techniques address this.

Fewer key-value heads. Multi-query attention shares one key-value head across all query heads, and grouped-query attention shares one head across a small group. Both shrink the cache by the sharing factor with a small effect on quality.

Smaller numbers. Storing keys and values in 8-bit or 4-bit formats cuts the cache by two or four times. Quantization error accumulates, so many systems keep recent tokens in higher precision.

Smarter memory layout. Naive systems reserve a contiguous block for the longest possible sequence and waste most of it. Paged allocation splits the cache into small fixed-size blocks that are handed out on demand, which removes most fragmentation and lets identical prompt prefixes share blocks between requests.

Prefix reuse deserves its own mention. Many requests begin with the same long system prompt and tool definitions. If the cache for that prefix is kept, a new request only has to process its own new tokens. This is why a stable prompt prefix makes responses faster and cheaper.

Sizing a deployment. Start from the accelerator memory, subtract the weights and a working margin for activations, and divide what remains by the cache size per token. With 40 GiB left over and 128 KiB per token, the server can hold about 320,000 tokens in total. That is roughly forty conversations of 8,000 tokens, or a single very long one, so the headroom disappears quickly when requests are long. Operators therefore watch two numbers: the average context length and the number of requests in flight. When either grows, the cache fills first.

What gets cached. Only keys and values are stored. The queries of earlier tokens are never needed again, because each new token produces its own query and compares it with the stored keys. The attention weights of earlier rows also never change under causal masking, which is why the cache is exact rather than an approximation.`;

const PAGE_TWO = `# Paged attention and prefix sharing, explained

The central idea of paged attention is borrowed from operating systems. Instead of storing a sequence's cache as one contiguous array, the cache is divided into blocks of, say, 16 tokens. A block table maps the logical blocks of each sequence to physical blocks anywhere in memory. When a sequence grows past its last block, the allocator hands it one more block. When a sequence finishes, its blocks return to a free list.

Measured effects. Systems that reserve the maximum length up front typically use only a fraction of what they reserve, because most sequences end early. Block-based allocation brings waste down to at most one partially filled block per sequence. Reported throughput gains over contiguous allocation range from two to four times at the same latency, depending on the workload.

Sharing. Two requests that start with the same 2,000 token prompt can point their block tables at the same physical blocks. The blocks are reference counted. If one request later needs to change a shared block, the block is copied first. This is the same copy-on-write rule used for process memory.

Limits. The attention kernel must gather keys and values from scattered blocks, which costs some speed on short sequences. Very small blocks add bookkeeping, very large blocks bring back fragmentation. Common block sizes are 16 or 32 tokens.

What the cache does not change. Reading the cache still costs memory bandwidth proportional to the number of cached tokens for every generated token. Long contexts are therefore slow to decode even when they fit in memory. Techniques such as sliding windows, sparse attention and summarizing old turns trade some recall for speed.

Scheduling. With block-level allocation the scheduler can admit a new request as soon as enough free blocks exist for its prompt, instead of waiting for a full-length reservation. When memory runs out mid-flight it can pause a low-priority request, move its blocks to host memory and bring them back later, or drop them and recompute the prefix when the request resumes. Recomputing is often cheaper than it sounds, because prefill processes all prompt tokens in parallel while decoding handles one token per step.

Parallel sampling. When one prompt produces several candidate answers, the candidates share the prompt blocks and only diverge in their last blocks. Copy-on-write keeps the divergent parts separate, so sampling eight answers costs far less than eight times the memory.`;

const PAGE_THREE = `# Compacting long conversations

An agent that works for hours will eventually fill its context window. Truncating the oldest messages is simple but loses the original task and the decisions made along the way. Compaction replaces older turns with a short summary and keeps the stable prefix, such as the system prompt and tool definitions, untouched.

A useful summary records the user's goals and constraints, the files and commands that matter, decisions already made, the current state of the work, and what remains to be done. Summaries written by the model itself tend to be a few hundred tokens long and shrink the history by an order of magnitude.

Practical notes. Compact before the window is completely full, because the summary itself has to be generated and read. A common trigger is around nine tenths of capacity. After compaction the key-value cache for everything after the stable prefix is rebuilt from the summary, because every position has changed. Keeping the prefix first means its cached keys and values stay valid and need no recomputation.

Trade-offs. Details that were not recorded in the summary are gone. Exact error messages, long file listings and numeric results are the usual casualties, so agents re-read files after compaction instead of trusting memory.

Example layout. A compacted context in a coding agent might look like this: the system prompt, the tool definitions, the skill list and the project notes, followed by one summary block of about 150 tokens, followed by the most recent user message. Everything between the notes and the latest message is gone from the window, though a full transcript can still be kept on disk and searched later.

When not to compact. Short tasks that finish well inside the window gain nothing, and compaction in the middle of a delicate multi-file edit risks dropping details that the next step needs. Some agents therefore compact at natural boundaries, for example right after a test run completes.

What to write in the summary. A short checklist works well: the goal in one sentence, constraints the user stated, files already changed and why, commands that were run and what they showed, open questions, and the next step. Anything that can be re-read cheaply, such as the contents of a file, is better referenced by its path than copied into the summary. Anything that cannot be recovered, such as a decision the user made or a surprising error, should be quoted exactly.

Measuring the effect. Teams that compact at about ninety percent of the window typically report that the agent keeps working for several times longer before the first compaction becomes necessary again, since the summary replaces thousands of tokens with a few hundred. The cost is one extra generation of a few hundred tokens per compaction and a rebuild of the cache after the stable prefix.`;

const PAGE_FOUR = `# Grouped-query attention in practice

Standard multi-head attention gives every query head its own key head and value head. Grouped-query attention keeps all the query heads but lets several of them share one key-value head. A model with 64 query heads and 8 key-value heads has groups of 8: each stored key-value pair serves eight query heads.

Why it works. The queries are what make heads look at different things. The keys and values mostly describe the content of each token, and many heads can read the same description. Training the model with sharing from the start lets it adapt, which is why published ablations find only a small quality loss compared with full multi-head attention while the cache shrinks by the group size.

Cost and benefit in numbers. Compare a 64-head model that caches 64 key-value heads with the same model caching 8. Using the formula from the sizing guide, the per-token cache falls from 1 MiB to 128 KiB for 32 layers, head dimension 128 and 16-bit numbers. Multiplied by 8,000 tokens, that is the difference between about 8 GB and about 1 GB for a single conversation. Decoding also becomes faster, because every step reads one eighth as much cache from memory.

Converting an existing model. A model trained with full multi-head attention can be converted by averaging the key and value heads inside each group and then training for a short while so the model recovers. This costs a small fraction of the original training compute.

Extreme sharing. Multi-query attention is the special case with a single key-value head. It gives the smallest cache but shows a larger quality drop, especially on tasks that need precise retrieval from long contexts. Most recent open models choose a middle setting, with 4 to 16 query heads per key-value head.

Other ways to cut cache size include latent compression, where keys and values are projected into a smaller shared space and expanded when used, and sliding-window layers that only keep the most recent few thousand tokens. They are often combined with grouped-query attention rather than replacing it.

Choosing a group size. The group size trades cache size against quality, and the right point depends on the context length you need to serve. For short contexts the cache is small anyway and a modest group size of 2 or 4 keeps quality closest to full multi-head attention. For contexts of 100,000 tokens or more the cache dominates memory, and groups of 8 or 16 are common. A practical way to decide is to measure retrieval accuracy on your longest realistic prompts at two or three group sizes and take the largest group that stays within your quality budget.`;

const PAGE_FIVE = `# Quantizing the key-value cache

Weights are fixed after training, so they can be quantized carefully offline. The cache is different: it is produced at run time, one token at a time, so its quantization must be fast and cannot look at future data.

Common schemes. Per-token quantization picks a scale for each token's vector, which handles the fact that some tokens have much larger values than others. Per-channel quantization picks a scale for each dimension, which helps because a few key channels tend to hold outliers. Many implementations quantize keys per channel and values per token.

Group-wise scales. Instead of one scale per vector, the vector is split into groups of 32 or 64 numbers, each with its own scale and offset. This costs a little extra memory but keeps error low at 4 bits.

Measured trade-offs. At 8 bits, studies generally report no visible quality change on common benchmarks and a cache half the size. At 4 bits, results depend on the model and the task: summarization and chat are usually fine, while arithmetic and exact copying of long strings are the first to degrade. At 2 bits, special handling for outliers and a small full-precision window of recent tokens is needed.

Residual window. Because the newest tokens receive the most attention and are re-read at every step, a good rule is to keep the last 128 or so tokens in 16 bits and quantize older entries. The window slides forward, and older tokens are quantized as they leave it.

Interaction with other techniques. Quantization stacks with grouped-query attention and paged allocation. A model with 8 key-value heads and a 4-bit cache stores 4 times less than the same model at 16 bits, and 32 times less than a 64-head model at 16 bits.

Calibration. Static scales chosen offline from a few hundred example prompts are cheap but can be wrong for unusual inputs. Dynamic scales computed from each new token cost a little compute at every step and adapt automatically. Most serving systems pick dynamic scales for the values and either kind for the keys.

Practical settings. Start with 8 bits everywhere. If memory is still the limit, move the older part of the cache to 4 bits while keeping the residual window at 16 bits, and compare answers on a fixed set of long prompts before and after. Keep a switch to turn the feature off per request, because exact copying tasks such as quoting a long identifier are the first to show errors.`;

const research: SegmentSeed[] = [
  seg('system', 'System prompt', RESEARCH_SYSTEM),
  ...RESEARCH_TOOLS,
  seg('skills', 'Skill box', RESEARCH_SKILLS),
  seg(
    'user',
    'User',
    'How much memory does the KV cache use for a long conversation, and what do serving systems do to keep it under control?',
  ),
  seg(
    'thinking',
    'Thinking',
    'There are two parts: how the size is computed, and which mitigations exist. I should search for an explanation of the size formula first, then look for how serving systems manage the memory.',
  ),
  seg('tool_use', 'Tool call: WebSearch', call('WebSearch', { query: 'KV cache memory size per token long context', max_results: 3 })),
  seg(
    'tool_result',
    'Tool result: WebSearch',
    [
      '1. Why the KV cache dominates serving memory',
      '   https://example.org/blog/kv-cache-memory',
      '   Size per token, grouped-query attention, quantization and prefix reuse.',
      '2. Paged attention and prefix sharing, explained',
      '   https://example.org/blog/paged-attention',
      '   Block tables, copy-on-write and measured throughput gains.',
      '3. Compacting long conversations',
      '   https://example.org/blog/compaction',
      '   Summaries, triggers and what gets lost.',
    ].join('\n'),
  ),
  seg(
    'thinking',
    'Thinking',
    'The first result covers the size formula and the main techniques. I will read it in full before I decide whether the other two add anything.',
  ),
  seg('tool_use', 'Tool call: WebFetch', call('WebFetch', { url: 'https://example.org/blog/kv-cache-memory', prompt: 'size formula and mitigations' })),
  seg('tool_result', 'Tool result: WebFetch', PAGE_ONE),
  seg(
    'thinking',
    'Thinking',
    'Good: the formula is two times layers times key-value heads times head dimension times bytes, which gives 128 KiB per token for the example configuration. The page names three mitigations. The paged allocation part is only described briefly, so the second result is worth opening for the details and the measured gains.',
  ),
  seg('tool_use', 'Tool call: WebFetch', call('WebFetch', { url: 'https://example.org/blog/paged-attention', prompt: 'how paging and sharing work' })),
  seg('tool_result', 'Tool result: WebFetch', PAGE_TWO),
  seg(
    'thinking',
    'Thinking',
    'The paged allocation part is clear now. The first page said grouped-query attention and quantization shrink the cache, but only in one sentence each, so I do not yet know the size of the effect. A second search aimed at those two techniques should find pages with real numbers.',
  ),
  seg(
    'tool_use',
    'Tool call: WebSearch',
    call('WebSearch', { query: 'grouped-query attention cache size quality trade-off quantization', max_results: 3 }),
  ),
  seg(
    'tool_result',
    'Tool result: WebSearch',
    [
      '1. Grouped-query attention in practice',
      '   https://example.org/blog/grouped-query-attention',
      '   Query heads per key-value head, cache savings and quality cost.',
      '2. Quantizing the key-value cache',
      '   https://example.org/blog/kv-quantization',
      '   8-bit and 4-bit caches, per-channel scales and a full-precision window.',
      '3. Sliding-window attention for long documents',
      '   https://example.org/blog/sliding-window',
      '   Keeping only recent tokens in some layers.',
    ].join('\n'),
  ),
  seg(
    'thinking',
    'Thinking',
    'The first two results match what I need. The sliding-window page is a different technique that the user did not ask about, so I will skip it. I will read the grouped-query page first.',
  ),
  seg(
    'tool_use',
    'Tool call: WebFetch',
    call('WebFetch', { url: 'https://example.org/blog/grouped-query-attention', prompt: 'cache savings and quality cost' }),
  ),
  seg('tool_result', 'Tool result: WebFetch', PAGE_FOUR),
  seg(
    'thinking',
    'Thinking',
    'That gives a concrete comparison: 64 key-value heads against 8 changes the cache from 1 MiB to 128 KiB per token. Now the quantization page, to get the effect of smaller numbers and the catch with outliers.',
  ),
  seg(
    'tool_use',
    'Tool call: WebFetch',
    call('WebFetch', { url: 'https://example.org/blog/kv-quantization', prompt: 'savings and quality at 8 and 4 bits' }),
  ),
  seg('tool_result', 'Tool result: WebFetch', PAGE_FIVE),
  seg(
    'thinking',
    'Thinking',
    'Those two pages fill in the numbers. One more angle matters for very long conversations: what happens when the cache outgrows the window. The first search also listed a page on compaction, so I will fetch it before answering.',
  ),
  seg('tool_use', 'Tool call: WebFetch', call('WebFetch', { url: 'https://example.org/blog/compaction', prompt: 'when and how to compact' })),
  seg('tool_result', 'Tool result: WebFetch', PAGE_THREE),
  seg(
    'thinking',
    'Thinking',
    'I have enough. The answer should lead with the formula and the example number, then list the techniques in order of how much they save, and end with compaction for conversations that outgrow the window. I will cite each source once.',
  ),
  seg(
    'thinking',
    'Thinking',
    'I have enough. The answer should lead with the formula and the example number, then list the techniques in order of how much they save, and end with compaction for conversations that outgrow the window. Sources by reading order: 1 is the size guide, 2 is paged attention, 3 is grouped-query attention, 4 is quantization, 5 is compaction. I will cite each claim once and mention that the pages describe typical designs.',
  ),
  seg(
    'assistant',
    'Assistant',
    'A lot. The cache stores a key and a value for every token in every layer, so its size per token is 2 x layers x key-value heads x head dimension x bytes per number [1]. For 32 layers, 8 key-value heads, head dimension 128 and 16-bit numbers that is 128 KiB per token, so an 8,000 token conversation needs roughly a gigabyte [1].\n\nServing systems keep it under control in five ways.\n- Fewer key-value heads. Grouped-query attention shares each key-value head between a group of query heads. Going from 64 key-value heads to 8 cuts the cache from 1 MiB to 128 KiB per token, with only a small quality loss [3].\n- Smaller numbers. An 8-bit cache is half the size with no visible quality change in common benchmarks. A 4-bit cache is a quarter of the size and works best with a small full-precision window for recent tokens [4].\n- Paged allocation. Small fixed-size blocks are handed out on demand, which removes most waste and lets requests share an identical prompt prefix with copy-on-write. One source reports two to four times higher throughput [2].\n- Prefix reuse. Keeping the cache for a stable system prompt and tool list means a new request only processes its own tokens [1].\n- Compaction. Once the window is about 90% full, old turns are replaced by a summary, while the system prompt and tools stay in place so their cache remains valid [5].\n\nThe pages describe typical designs, not one specific product, and they do not give measurements for any particular model.',
  ),
];

// ---------------------------------------------------------------------------------------------------------------

export const SCENARIOS: { info: ScenarioInfo; segments: SegmentSeed[] }[] = [
  {
    info: {
      id: 'claude-code',
      title: 'Agent fixes a failing test',
      description:
        'A coding agent with tools, skills and project memory searches, reads and edits code, runs tests, then handles a follow-up request.',
    },
    segments: claudeCode,
  },
  {
    info: {
      id: 'chat',
      title: 'Plain chat, no tools',
      description: 'A short system prompt and three question-and-answer turns with a thinking block before each reply.',
    },
    segments: chat,
  },
  {
    info: {
      id: 'research',
      title: 'Web research agent',
      description: 'An agent searches the web, reads long fetched pages that fill the window, and writes a cited answer.',
    },
    segments: research,
  },
];

export const DEFAULT_SCENARIO_ID = 'claude-code';
