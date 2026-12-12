"""End to end: replayer -> fake replica (in-process), then the metrics summary."""

import httpx
import pandas as pd

from fakevllm.config import FakeReplicaConfig
from fakevllm.server import create_app
from replay.metrics import parse_counters, summarize
from replay.replayer import ReplayConfig, Replayer
from replay.traces import TraceMessage, TraceSession, TraceTurn, prepare


def tiny_session(sid: str) -> TraceSession:
    msgs = tuple(TraceMessage(r, f"{sid}{i}" if i else "sys", 400) for i, r in
                 enumerate(["system", "user", "assistant", "user"]))  # fmt: skip
    turns = (TraceTurn(2, 20, 0.0), TraceTurn(4, 20, 0.5))
    return TraceSession(sid, "swebench", "m", msgs, turns)


async def test_replay_measures_jobs_and_cache_hits() -> None:
    cfg = FakeReplicaConfig(tokenizer="simple", time_scale=0.001)
    app = create_app(cfg)
    sessions, _ = prepare([tiny_session(f"s{i}") for i in range(3)], scale=1.0)
    async with app.router.lifespan_context(app):
        rp = Replayer(ReplayConfig(["http://fake"], cfg.model, rate=5.0, time_scale=0.001))
        await rp.run(sessions, transport=httpx.ASGITransport(app=app))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as c:
            counters = parse_counters((await c.get("http://fake/metrics")).text)

    turns, sess = pd.DataFrame(rp.turn_rows()), pd.DataFrame(rp.session_rows())
    assert len(turns) == 6 and turns["error"].isna().all()
    assert (turns["output_received"] == 20).all()
    assert sess["ok"].all()
    # a job lasts at least its tool gap
    assert (sess["jct_s"] > 0.5).all()
    # turn 2 extends turn 1 on the same replica, so it hits the cache
    assert (turns[turns["turn"] == 1]["cached_tokens"] > 0).all()
    summary = summarize(turns, sess, counters, n_gpus=1)
    assert summary["sessions_ok"] == 3
    assert 0 < summary["vllm_hit_rate"] < 1
    assert summary["client_hit_rate"] is not None


def test_parse_counters_sums_label_sets() -> None:
    page = (
        "# TYPE vllm:prefix_cache_hits counter\n"
        'vllm:prefix_cache_hits_total{model_name="a"} 10.0\n'
        'vllm:prefix_cache_hits_total{model_name="b"} 5.0\n'
        "# TYPE vllm:prefix_cache_queries counter\n"
        'vllm:prefix_cache_queries_total{model_name="a"} 30.0\n'
    )
    c = parse_counters(page)
    assert c["hits"] == 15.0 and c["queries"] == 30.0
