"""Experiment runner pieces for real replicas (no GPU needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from experiments import run
from experiments.run import load_config, reset_prefix_caches


def test_real_template_config_loads() -> None:
    cfg = load_config(Path("experiments/configs/real_template.yaml"))
    assert cfg.replicas.fake is None
    assert cfg.replicas.urls and cfg.replicas.reset_caches
    assert cfg.time_scale == 1.0


def test_reset_posts_to_every_replica(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []

    def post(url: str, **_: Any) -> httpx.Response:
        called.append(url)
        return httpx.Response(200)

    monkeypatch.setattr(run.httpx, "post", post)
    reset_prefix_caches(["http://a:1", "http://b:2"])
    assert called == ["http://a:1/reset_prefix_cache", "http://b:2/reset_prefix_cache"]


def test_reset_without_dev_mode_explains_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run.httpx, "post", lambda url, **_: httpx.Response(404))
    with pytest.raises(SystemExit, match="VLLM_SERVER_DEV_MODE=1"):
        reset_prefix_caches(["http://a:1"])
