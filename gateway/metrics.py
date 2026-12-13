"""The gateway's own /metrics page (separate from the replicas' pages)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from gateway.replicas import ReplicaPool

_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 80, 160, 320)


class GatewayMetrics:
    def __init__(self, policy: str) -> None:
        self.registry = r = CollectorRegistry()
        self.policy = policy
        self.requests = Counter(
            "gateway_requests", "Requests proxied", ["replica", "status"], registry=r
        )
        self.upstream_errors = Counter(
            "gateway_upstream_errors", "Requests that failed upstream", ["replica", "kind"],
            registry=r,
        )  # fmt: skip
        self.client_disconnects = Counter(
            "gateway_client_disconnects", "Clients that left before the answer finished",
            ["replica"], registry=r,
        )  # fmt: skip
        self.no_replica = Counter(
            "gateway_no_healthy_replica", "Requests refused: no healthy replica", registry=r
        )
        self.route_seconds = Histogram(
            "gateway_route_decision_seconds", "Time spent choosing a replica", registry=r,
            buckets=(1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2),
        )  # fmt: skip
        self.ttfb = Histogram(
            "gateway_upstream_first_byte_seconds", "Send to first byte from the replica",
            ["replica"], registry=r, buckets=_LATENCY_BUCKETS,
        )  # fmt: skip
        self.prompt_tokens = Counter(
            "gateway_prompt_tokens", "Prompt tokens of answered requests", ["replica"], registry=r
        )
        self.cached_tokens = Counter(
            "gateway_cached_tokens", "Prompt tokens the replica had cached", ["replica"],
            registry=r,
        )  # fmt: skip
        self.route_decisions = Counter(
            "gateway_route_decisions", "Where session turns went: new, home or move",
            ["decision"], registry=r,
        )  # fmt: skip
        self.migrations = Counter(
            "gateway_migrations", "Turns sent away from their session's home replica",
            ["reason"], registry=r,
        )  # fmt: skip
        self.reread_tokens = Counter(
            "gateway_reread_tokens", "Uncached prompt tokens of continuing turns", registry=r
        )
        self.session_ends = Counter(
            "gateway_session_ends", "Sessions closed by X-Session-End", registry=r
        )
        self.sessions = Gauge("gateway_sessions_active", "Sessions in the store", registry=r)
        self.pending_prefill = Gauge(
            "gateway_pending_prefill_seconds", "Predicted reading time sent, not yet answering",
            ["replica"], registry=r,
        )  # fmt: skip
        self.queue_wait = Histogram(
            "gateway_queue_wait_seconds", "Time held at the gateway before sending (wall)",
            ["cls"], registry=r, buckets=_LATENCY_BUCKETS,
        )  # fmt: skip
        self.promotions = Counter(
            "gateway_admission_promotions", "New sessions promoted after T_max", registry=r
        )
        self.queued = Gauge("gateway_queued", "Requests held at the gateway", ["cls"], registry=r)
        self.cache_breaks = Counter(
            "gateway_cache_breaks", "Turns whose prompt stopped extending the previous one",
            ["cause"], registry=r,
        )  # fmt: skip
        self.cache_break_wasted = Counter(
            "gateway_cache_break_wasted_tokens", "Cached tokens lost to cache breaks",
            ["cause"], registry=r,
        )  # fmt: skip
        self.eviction_misses = Counter(
            "gateway_eviction_misses", "Home-replica turns that found their blocks evicted",
            registry=r,
        )  # fmt: skip
        self.eviction_missed_tokens = Counter(
            "gateway_eviction_missed_tokens", "Tokens re-read because of evictions", registry=r
        )
        self.tokenize_seconds = Histogram(
            "gateway_tokenize_seconds", "Off-path /tokenize calls", registry=r,
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
        )  # fmt: skip
        self.tokenize_errors = Counter(
            "gateway_tokenize_errors", "Failed /tokenize calls", registry=r
        )
        self.in_flight = Gauge("gateway_in_flight", "Requests in flight", ["replica"], registry=r)
        self.healthy = Gauge("gateway_replica_healthy", "1 if routable", ["replica"], registry=r)
        self.kv_usage = Gauge(
            "gateway_replica_kv_usage", "KV cache usage at last poll", ["replica"], registry=r
        )
        info = Gauge("gateway_info", "Gateway settings", ["policy"], registry=r)
        info.labels(policy).set(1)

    def refresh(self, pool: ReplicaPool, n_sessions: int) -> None:
        self.sessions.set(n_sessions)
        for rep in pool.replicas:
            self.pending_prefill.labels(rep.name).set(rep.pending_prefill_s)
            self.in_flight.labels(rep.name).set(rep.in_flight)
            self.healthy.labels(rep.name).set(1 if rep.healthy else 0)
            self.kv_usage.labels(rep.name).set(rep.metrics.kv_usage)
