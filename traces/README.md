# Traces

`lmcache_sessions.jsonl`: 766 agent sessions in this project's trace format (see `replay/traces.py`),
built from the LMCache Agentic Dataset Collection with `make build-traces`.
Message text is replaced by a content hash and a Qwen2.5 token count; no original text is kept.

Source: https://huggingface.co/datasets/sammshen/lmcache-agentic-traces, licensed CC-BY-4.0
(LMCache, 2026). One session that breaks the prefix property was dropped.
