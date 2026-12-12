# Phase 0: what the traces actually contain

Source: `sammshen/lmcache-agentic-traces` (Hugging Face, CC-BY-4.0), downloaded 2026-12-13.
Reproduce: `make fetch-traces && make inspect-traces`. Token counts use the
Qwen2.5-1.5B-Instruct tokenizer plus about 4 template tokens per message.

## Matches the design doc

- Fields: `session_id`, `model`, `input` (cumulative OpenAI messages), `output_length`, `pre_gap`.
- `pre_gap` (turns after the first): p50 0.7 s, p95 3.7 s.
- Output: p50 102 tokens, p95 709, max 11,445; 11% of outputs exceed 500 tokens.
- The prefix property holds: every turn's input extends the previous one, except in one session (below).

## Differs from the doc or the dataset card

| Finding | Number | Consequence |
|---|---|---|
| Fewer sessions than the card says | 767 sessions, 24,880 rows (card: 787 and 24,881); SWE-bench 665, GAIA 94, WildClaw 8 | Report our own counts |
| One broken session | `wildclaw__01_..._arxiv_digest__claude` has repeated turns (13 prefix violations) | The loader drops sessions that break the prefix property and reports how many |
| No `tools` field | Function-calling sessions lost their tool schemas | Replayed prompts are shorter than the real ones; noted as a limitation |
| Contexts are bigger in Qwen tokens | Input p50 24.5K (card: 21K); SWE-bench last turn p50 36.6K, p95 57.9K, max 104K | The scale factor has to change (below) |
| 61 SWE-bench sessions start above 30K tokens | First-turn max 81.9K | They will be cut by the length filter |
| Long tool-gap outliers | p99 11.8 s, max 1,511 s; 0.66% of gaps are over 30 s | Cap gaps (proposed: 30 s) and report the cap |

## Sessions share long prefixes, so the filler must be content-addressed

Tokens at the start of a session's prompt that at least one other session also has
(message granularity: identical messages with an identical history before them):

| Source | Shared tokens (median) | Share of the first-turn prompt |
|---|---|---|
| SWE-bench | 6,167 | 71% |
| GAIA | 199 | 52% (short prompts) |
| WildClaw | 0 | 0% |

The OpenHands system prompt and in-context example are identical across SWE-bench sessions
of the same model. If the replayer generated filler per session, about 6K tokens of real
cross-session reuse per session would disappear. The workload would be less realistic, and
E7 would be unfair to SGLang's cache-aware policy, which wins exactly on shared prefixes.

**Decision:** filler is derived from a hash of the original message text, so identical text
always becomes identical filler of the same scaled length.

This also gives the write-up a measurable limit: session affinity cannot use prefixes
shared between sessions, and prefix-aware routers can.

## `s = 0.4` does not fit a 16K context

Share of sessions whose last turn fits within `--max-model-len 16384` (leaving 1K for output):

| s | All | SWE-bench | GAIA | WildClaw |
|---|---|---|---|---|
| 0.25 | 97% | 97% | 100% | 88% |
| 0.40 | 61% | 57% | 88% | 88% |
| 0.50 | 38% | 32% | 77% | 75% |

Dropping 43% of SWE-bench sessions at `s = 0.4` would bias the workload toward short sessions,
the opposite of what the project studies.

**Proposal:** use `s = 0.25` by default. Truncate sessions at the last turn that fits instead of
dropping them, and report the number of truncated turns. Cache capacities stay defined in
average sessions per replica ("tight" about 4, "loose" about 16), so they rescale automatically.

## Decided (2026-12-13)

- Default scale factor `s = 0.25`.
- Sessions that outgrow `--max-model-len` are truncated at their last turn that fits, not dropped;
  the number of truncated turns is reported with every run.
- Tool gaps (`pre_gap`) are capped at 30 s; the cap is reported with every run.
- Sessions that break the prefix property are dropped and counted.
- Filler is content-addressed (hash of the original message), so prefixes shared between
  sessions stay shared.
