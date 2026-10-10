# llm-vis

Inside a model, one token at a time. llm-vis is a static, browser-only visualizer of what a transformer language model does for every token it processes: the causal attention matrix growing by one row and column, the KV cache, a context window filling with system prompt, tools, skills, memory and conversation, auto-compaction when the window fills, and per-token forward-pass details.

Live demo: https://jasperan.github.io/llm-vis/

## What this is, and what it is not

Claude's weights, tokenizer and architecture are not public. This project does not show them.

- The engine is a small transformer that runs in your browser, with hand-wired attention heads (for example "previous token" and "attention sink"). Its attention is real softmax(QK^T / sqrt(d)) over a real KV cache, but the weights are designed, not trained.
- The tokenizer is an approximate BPE-style splitter. Token boundaries differ from any real model.
- KV cache size and attention FLOPs for a large model are computed from an explicitly assumed configuration, stated in the Next token panel. They are order-of-magnitude illustrations.
- Next-token candidates are illustrative, not a real model's probabilities.

## What you are looking at

| Panel | What it shows |
| --- | --- |
| Context window | Every token in the context, in order, colored by what it is. Fills as the session runs; older turns are replaced by a summary when it is nearly full. |
| Token stream | The text of the context. Hover a token and arcs reach back to the tokens it attends to most; arc width and opacity follow the weight, color is the kind of the attended token. |
| Attention | The causal attention matrix for the selected layer and head. Row i is how much token i reads each earlier token. |
| Forward pass | The focus token (hovered, otherwise the latest) through each layer. Each cell is one head: bar is attention entropy, border color is the kind of the most-attended token, tooltip names it. Click a head to select it. |
| Next token | Candidate tokens for the token being generated, plus position, context fill, KV cache and attention cost at the assumed scale, and the toy engine's time for the step. |

### Why rows never change

Attention is causally masked: a token only sees tokens before it. A token's row therefore depends only on earlier tokens, which never change once written. A model keeps each earlier token's keys and values in a KV cache, so a new token computes one new row and reuses the rest. The "KV cache" mode shows exactly that. "Full recompute" re-sweeps every row each step and gets identical values; the extra work is wasted and grows with the square of the context length.

### Prefill and decode

Tokens the model reads (system prompt, tool definitions, user messages, tool results) are prefill. Real models process them in parallel, which is why "Fast prefill" speeds them up here. Tokens the model writes (thinking, replies, tool calls) are decode: one full pass and one choice from a next-token distribution per token.

### Compaction

When the context reaches 92% of the window, older turns are replaced by a summary. Every token's position changes, so all panels redraw from the new context.

### Context categories

- System prompt: standing instructions from the application.
- Tool definitions: names, descriptions and JSON schemas of callable tools.
- Skill box: a list of available skills and when to use each.
- Memory: project notes loaded from a file such as CLAUDE.md.
- User: what the person typed.
- Thinking: the model's scratch reasoning before it answers.
- Assistant: the visible reply.
- Tool call: a request the model emits to run a tool.
- Tool result: the tool's output, fed back into the context.
- Compaction summary: the text that replaces older turns after compaction.

## Controls

Scenario select, Play/Pause, Step, Reset, speed (1 to 1000 tokens per second, log scale), fast prefill, context window size (2,048, 4,096, 8,192 or 200,000 tokens), attention mode (KV cache or full recompute), and "Add to context" to queue your own text as a user message, tool result, memory, skill box or system segment.

Keyboard: `Space` play or pause, `Right arrow` step, `R` reset.

## Quick start

```sh
npm install
npm run dev      # local dev server
npm test         # engine tests (Vitest)
npm run build    # type-check and build to dist/
```

## Project layout

```
index.html           page structure and the About dialog
src/main.ts          mounts panels, owns the animation loop
src/styles.css       layout and the indigo instrument-panel theme
src/types.ts         shared contract (segments, tokens, session API, store)
src/theme.ts         palette, category colors, attention heat ramp
src/store.ts         tiny observable store for view state
src/engine/          toy transformer, tokenizer, scenarios, session
src/viz/             canvas panels: context bar, token stream, attention matrix
src/ui/              DOM panels: controls, forward pass, next token
```

## Deployment

Pushes to `main` run tests, build with Vite and deploy `dist/` to GitHub Pages through `.github/workflows/pages.yml`. The build uses a relative base, so it also works from any static host.

## License

MIT, see `LICENSE`.
