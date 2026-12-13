"""Tokenizers for the fake replica.

HFTokenizer renders prompts with the real model's chat template, as vLLM does, so the
cache-break detector can be tested against template-caused breaks on a laptop.
SimpleTokenizer is deterministic and needs no download; tests use it.
"""

from __future__ import annotations

import re
import zlib
from typing import Any, Protocol

Message = dict[str, Any]


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def render_chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> str: ...

    def decode_token(self, token_id: int) -> str: ...


def _content_text(msg: Message) -> str:
    content = msg.get("content")
    if isinstance(content, list):  # OpenAI content parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    text = content or ""
    for call in msg.get("tool_calls") or []:
        fn = call.get("function") or {}
        text += f"\n<tool_call>{fn.get('name', '')}({fn.get('arguments', '')})</tool_call>"
    return str(text)


_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class SimpleTokenizer:
    """One token per word or whitespace run; ids from crc32, so stable across processes.

    `drop_old_reasoning` imitates Qwen3's chat template, which removes <think>...</think>
    from assistant messages that come before the last user message. The rendered prompt
    then no longer extends the previous one, a cache break the client did not cause.
    """

    _pieces = re.compile(r"\S+|\s+")

    def __init__(self, drop_old_reasoning: bool = False) -> None:
        self.drop_old_reasoning = drop_old_reasoning

    def encode(self, text: str) -> list[int]:
        return [100 + zlib.crc32(p.encode()) % 50_000 for p in self._pieces.findall(text)]

    def render_chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> str:
        out = []
        if tools:
            out.append(f"<|im_start|>tools {tools}<|im_end|>\n")
        last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        for i, m in enumerate(messages):
            text = _content_text(m)
            if self.drop_old_reasoning and m.get("role") == "assistant" and i < last_user:
                text = _THINK.sub("", text)
            out.append(f"<|im_start|>{m.get('role', 'user')}\n{text}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "".join(out)

    def decode_token(self, token_id: int) -> str:
        return " ok"


class HFTokenizer:
    def __init__(self, name: str) -> None:
        from transformers import AutoTokenizer

        self._tok: Any = AutoTokenizer.from_pretrained(name)  # transformers types are too narrow

    def encode(self, text: str) -> list[int]:
        return list(self._tok(text, add_special_tokens=False)["input_ids"])

    def render_chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> str:
        return str(
            self._tok.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                tokenize=False,
                **(chat_template_kwargs or {}),
            )
        )

    def decode_token(self, token_id: int) -> str:
        return str(self._tok.decode([token_id]))


def load_tokenizer(kind: str, model: str) -> Tokenizer:
    if kind == "simple":
        return SimpleTokenizer()
    if kind == "simple-qwen3":  # tests: a template that drops earlier reasoning
        return SimpleTokenizer(drop_old_reasoning=True)
    if kind == "hf":
        return HFTokenizer(model)
    raise ValueError(f"unknown tokenizer {kind!r}")
