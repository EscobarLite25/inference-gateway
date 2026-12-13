"""How long a replica takes to read a prompt: the cost model behind affinity_cost.

On a T4 the time to read (prefill) a prompt is not tokens / rate. Each 512-token chunk
attends to everything before it, so the cost grows with the square of the position
(docs/phase1.5-kaggle-findings.md). For a prompt of `end` tokens of which the first
`start` are already cached:

    seconds = c0 + a * (end - start) + b * (end^2 - start^2)

Starting values come from the T4 measurements. Each replica then refits a, b and c0 from
the responses the gateway already proxies: vLLM reports prompt_tokens, cached_tokens and
its own time_to_first_token_ms, so every answered request is one measurement. Requests
with less than one block of new tokens say little about reading speed and are skipped.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class PrefillCoeffs:
    c0: float = 0.0227  # fixed cost per request (s)
    a: float = 1.2e-4  # per new token (s); includes the per-chunk step overhead
    b: float = 1.667e-7  # per (position^2) (s)


class PrefillModel:
    def __init__(
        self,
        seed: PrefillCoeffs | None = None,
        window: int = 256,
        min_samples: int = 30,
        refit_every: int = 16,
        min_new_tokens: int = 64,
    ) -> None:
        self.coeffs = seed or PrefillCoeffs()
        self._samples: deque[tuple[float, float, float]] = deque(maxlen=window)
        self.min_samples = min_samples
        self.refit_every = refit_every
        self.min_new_tokens = min_new_tokens
        self._since_fit = 0
        self.fitted = False

    def predict(self, start: float, end: float) -> float:
        """Seconds to read tokens start..end of a prompt (0..start already cached)."""
        start = max(0.0, min(start, end))
        c = self.coeffs
        return c.c0 + c.a * (end - start) + c.b * (end * end - start * start)

    def observe(self, prompt_tokens: int, cached_tokens: int, seconds: float) -> None:
        new = prompt_tokens - cached_tokens
        if new < self.min_new_tokens or seconds <= 0:
            return
        quad = float(prompt_tokens) ** 2 - float(cached_tokens) ** 2
        self._samples.append((float(new), quad, seconds))
        self._since_fit += 1
        if len(self._samples) >= self.min_samples and self._since_fit >= self.refit_every:
            self._refit()

    def _refit(self) -> None:
        self._since_fit = 0
        data = np.array(self._samples)
        x = np.column_stack([np.ones(len(data)), data[:, 0], data[:, 1]])
        y = data[:, 2]
        # without a spread of prompt sizes the quadratic term cannot be told apart from the
        # linear one; keep the current values until the data can say something
        if np.ptp(data[:, 1]) < 1e6:
            return
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        c0, a, b = (float(v) for v in coef)
        if a < 0 or b < 0:  # noise; a fit with negative cost per token is not believable
            return
        self.coeffs = PrefillCoeffs(c0=max(c0, 0.0), a=a, b=b)
        self.fitted = True

    @property
    def n_samples(self) -> int:
        return len(self._samples)
