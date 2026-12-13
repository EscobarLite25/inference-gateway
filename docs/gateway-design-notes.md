# Gateway design notes (phases 3–6)

How the gateway implements the design doc, and where it deliberately differs. Code paths are
relative to the repository root.

## Request path

```
client ──► app.proxy()
             1. session.resolve()            X-Session-ID, else fingerprint of the opening
             2. estimate prompt tokens       last turn's exact count + new chars / chars-per-token
             3. cachebreak.inline_check()    did the client change a message it already sent?
             4. admission.acquire()          continue-first (when on): when may it go...
                  └─ policy.choose()          ...and where (round_robin | least_loaded |
                                               session_hash | affinity_cost)
             5. forward, stream back         usage always requested, stripped if not asked for
             6. on the answer                session home + size, replica cost model, counters,
                                              cachebreak rendered check (background)
```

Background: `replicas.ReplicaPool` polls every replica's `/metrics` every 0.25 s and then
calls `admission.pump()`.

## Differences from the design doc

| Topic | Design doc | Implemented | Why |
|---|---|---|---|
| Re-read cost | context tokens ÷ measured prompt-reading rate (~2,000 tok/s on a T4) | `c0 + a·new + b·(end² − start²)`, refitted per replica from every response (`gateway/prefill.py`) | Phase 1.5: T4 prefill is quadratic. 12K cold tokens take 26.7 s, not 6 s. A rate fitted on short prompts underestimates long re-reads by 3×. |
| Expected wait at a replica | queue length × recent average step time | Sum of the predicted prefill times of requests the gateway sent there that have not produced a first token, plus turns held for it at the gateway | Same information, in the same unit as the re-read cost, and never stale. A queue of three 200-token turns and a queue of three 12K-token turns are very different waits. |
| affinity_cost rule | move when expected wait > re-read cost + margin | Move when the best other replica's predicted time to first token + margin < home's | Equivalent when other replicas are idle; also correct when they are not. |
| W (continue-first) | "fewer than W requests waiting" | Gateway-counted requests sent and not yet answering; vLLM's `num_requests_waiting` (last poll) is a floor | With chunked prefill, vLLM moves requests to "running" almost at once, so its waiting count stays near 0 even while prefills queue for the step budget. |
| Cache-break definition | `d < floor(L/B)·B` | Same, except a difference in the last 8 tokens of the previous prompt is never a break | Those tokens are the generation prompt (`<|im_start|>assistant\n`). The next prompt repeats it only if an assistant message follows. When it straddles a block boundary, one block is lost whatever the client does. The first replay showed 3 such false breaks in 323 turns. |
| Health | `/health` fails → unhealthy | `/metrics` poll fails twice → unhealthy; a refused connection → unhealthy at once | One poll gives both load and liveness. |
| Turns in a session's time | gateway infers turn number and tool gap | Turn number counted per session; tool gaps not yet measured at the gateway | Not needed by any policy yet; the replayer measures gaps. |

## Still open

- **Does vLLM's `time_to_first_token_ms` exclude queueing?** The design doc assumes it does, and the cost-model fit relies on it. Phase 1.5 never queued a request. Next Kaggle run: send 20 long prompts at once and compare.
- **Template-caused breaks on real Qwen3.** The detector finds them with the fake's `simple-qwen3` tokenizer (a test). The E6 Qwen3 run needs the real template, so it moves to the real-GPU phase. The replay converts tool results to user messages (phase 0 decision), so every turn starts a new user message. Qwen3 then drops earlier reasoning before the next turn is rendered, and the prompts stay a clean prefix. A Qwen3 run needs traces that keep `tool` messages.
- **Shared prefixes across sessions.** affinity_cost assumes a non-home replica holds none of the session. SWE-bench sessions share about 6K tokens of system prompt (phase 0), so moving is cheaper than predicted. A per-replica record of recently seen opening hashes would fix this.
- **W and T_max** are set to 2 and 10 s without a sweep. The doc asks for a sweep of the affinity margin too.
