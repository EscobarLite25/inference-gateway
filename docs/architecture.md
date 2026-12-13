# Architecture

The gateway is one Python process (FastAPI on uvicorn). Every request passes through the
same pipeline; two background services keep state about sessions and replicas.

```
                        ┌──────────────────────── gateway ────────────────────────┐
 agent / replayer ─────►│ 1 session   2 size      3 inline    4 admission  5 proxy │────► vLLM r0
  X-Session-ID          │   resolve     estimate    cache-      + policy     stream │────► vLLM r1
                        │                           break                         │────► vLLM r2
 ◄── answer, unchanged ─│                           check                  6 learn │────► ...
   + X-Gateway-Replica  │                                                         │
   + X-Cache-Break      │  session store       replica pool (polls /metrics 4×/s) │
                        │  cache-break detector (off-path /tokenize, JSONL log)   │
                        └─────────────────────────────────────────────────────────┘
```

## One request, step by step (`gateway/app.py`, `proxy()`)

1. **Session** (`session.py`). The `X-Session-ID` header names the job; without it, a
   fingerprint (hash of the system prompt and first user message) stands in. The store
   keeps one record per session: home replica, turn count, size of the last prompt, and
   the last prompt's messages (for the cache-break check). Records expire after an idle
   timeout, or right after a turn marked `X-Session-End: true`.
2. **Size estimate.** The gateway has no tokenizer on the request path. A turn's size is
   the previous turn's exact token count (from vLLM's usage) plus the new characters at
   that session's own characters-per-token ratio.
3. **Inline cache-break check** (`cachebreak.py`). Message hashes are compared with the
   previous turn's. If the client changed something it already sent, the response gets an
   `X-Cache-Break` header, and routing treats only the unchanged part as still cached.
4. **Admission and routing** (`admission.py`, `policies/`). Admission decides *when* a
   request may go; the policy decides *where*. With continue-first off, admission lets
   everything through at once.
5. **Proxy.** The body goes to the replica byte for byte. The answer streams back event by
   event. vLLM is always asked for usage (`stream_options.include_usage`); the usage chunk
   is stripped again if the client did not ask for it. If the client disconnects, the
   upstream connection is closed, so vLLM aborts the request.
6. **Learn from the answer.** Usage updates the session (new home, prompt size), the
   replica's prompt-reading cost model (vLLM's own `time_to_first_token_ms`), and the
   counters. The rendered cache-break check runs in the background.

Only a refused connection is retried, on another replica; once anything reached a replica,
errors go back to the client.

## Replica state (`replicas.py`, `prefill.py`, `vllm_compat.py`)

Per replica, from two sources:

| From | Fields | Freshness |
|---|---|---|
| The gateway's own counting | `in_flight`, `prefilling` (sent, no first token yet), `pending_prefill_s` (predicted reading time of those), `queued_prefill_s` (turns held at the gateway for it) | Instant |
| vLLM's `/metrics`, polled every 0.25 s | running, waiting, KV cache usage, prefix-cache counters, preemptions, block size and cache size | Up to 0.25 s old |

Two failed polls in a row, or one refused connection, take a replica out of routing; the
next good poll brings it back.

**Cost model** (`prefill.py`). Reading a prompt from token `start` to `end` (the part before
`start` cached) takes `c0 + a·(end − start) + b·(end² − start²)` seconds. The quadratic term
was measured on a T4: attention re-reads every earlier token, so long prompts are slow.
Each replica starts from the T4 values and refits from its own responses, so another GPU
type needs no configuration.

`vllm_compat.py` holds every vLLM metric name and response field in one place (checked
against vLLM 0.35.0 on a T4).

## Policies (`policies/`)

Every policy is a pure function: `choose(request, healthy_replicas) -> replica`. The request
carries the session record and the size estimate, so policies can be unit-tested without
a server.

| Policy | Rule | Ignores |
|---|---|---|
| `round_robin` | next replica in turn | load and cache |
| `least_loaded` | fewest requests in flight; ties by vLLM queue, then KV usage | cache |
| `session_hash` | rendezvous hash of the session ID (only the sessions of a removed replica move) | load |
| `affinity_cost` | per replica, predicted time to first token = wait for work already there + reading what it does not have cached. Stay home unless another replica wins by more than a margin (1 s) | — |

**Adding a policy:** subclass `Policy` in `policies/`, register it in `POLICIES` in
`policies/__init__.py`, add unit tests like those in `tests/test_sessions_affinity.py`.

## Continue-first admission (`admission.py`)

A replica is *busy* when `W` (default 2) requests sent to it have not started answering.
While it is busy, requests wait at the gateway in two queues:

- **continuing** turns (turn 2 onward), routed on arrival and waiting for that replica;
- **new** turns (turn 1), in one shared queue, taking whichever replica frees up first.

Freed room goes first to a new turn that has waited longer than `T_max` (10 s; nothing
starves), then to continuing turns, then to the oldest new turn. Room is checked whenever
a request produces its first token, finishes, or fails, and after every poll.

## Cache-break detector (`cachebreak.py`)

| Check | Where | Finds |
|---|---|---|
| Messages | request path, microseconds | the client changed a message it had already sent (message index and character) |
| Rendered tokens | background, one `/tokenize` call on the replica | the same, plus breaks the chat template causes (e.g. Qwen3 dropping earlier reasoning) |
| Eviction cross-check | background | a home-replica turn whose `cached_tokens` fell short of the unchanged prefix: the cache was evicted. Counted apart, never blamed on the client |

A break is a first differing token before the previous prompt's last full KV block (and
not in its trailing generation prompt). Each break or eviction is one JSON line in
`cachebreak_log`. To sum them up:
`python -m gateway.cachebreak summarize results/.../cache_breaks.jsonl`.

## Endpoints

| Endpoint | |
|---|---|
| `POST /v1/chat/completions`, `POST /v1/completions` | routed and proxied |
| `GET /v1/models` | from any healthy replica |
| `GET /health` | 200 while any replica is routable |
| `GET /metrics` | the gateway's Prometheus metrics (routing decisions, migrations, queue waits, cache breaks, evictions, per-replica load) |
| `GET /gateway/state` | JSON: policy, sessions, queues, every replica's state and cost model |

## Configuration

All settings are in `gateway/config.py` (`GatewayConfig`). On the command line, each one can
be set with `--set name=value`:

```bash
python -m gateway --port 9400 --policy affinity_cost \
  --replica http://127.0.0.1:8100 --replica http://127.0.0.1:8101 \
  --set continue_first=true --set admission_max_waiting=2 --set cachebreak_log=breaks.jsonl
```

In experiment YAML files, the same settings go under `gateway.settings`.
