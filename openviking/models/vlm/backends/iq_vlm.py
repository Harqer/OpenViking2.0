# SPDX-License-Identifier: AGPL-3.0
"""Host-injected, credential-free VLM transport for an embedded single-owner service.

This is a model interface, not an agent runtime. Only trusted host code can
bind a callback. An account config, prompt or tool result cannot select a
command, network endpoint or credential. Do not use this process-wide
binding for an untrusted multi-tenant HTTP deployment.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
import json
import threading
import time
from typing import Any, Callable

from openviking.models.vlm.base import (
    UnsupportedMediaInputError,
    VLMBase,
    VLMResponse,
)


@dataclass(frozen=True)
class IQRequest:
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    tool_choice: Any
    thinking: bool
    max_tokens: int


@dataclass
class _Binding:
    model: str
    complete: Callable[[IQRequest], VLMResponse]
    lock: Any


_lock = threading.Lock()
_binding: _Binding | None = None
MAX_REQUEST_BYTES = 8_000_000


@contextmanager
def bind_iq_model(model: str, complete: Callable[[IQRequest], VLMResponse]):
    """Bind the already selected/authenticated host model for service lifetime.

    Only one binding is permitted per process. The caller owns authentication,
    provider timeouts, context limits and cancellation. Shutdown the service
    before leaving this scope. The callback must not call OpenViking recursively.
    """
    global _binding
    if not isinstance(model, str) or not model.strip() or not callable(complete):
        raise ValueError("An explicit IQ model and completion callback are required")
    binding = _Binding(model, complete, threading.Lock())
    with _lock:
        if _binding is not None:
            raise RuntimeError("An IQ model is already bound in this process")
        _binding = binding
    try:
        yield
    finally:
        # Let an in-flight request settle before releasing the host adapter.
        with binding.lock:
            with _lock:
                if _binding is binding:
                    _binding = None


def has_iq_binding(model: str | None) -> bool:
    with _lock:
        return _binding is not None and _binding.model == model


def _bound_model(model: str) -> _Binding:
    with _lock:
        if _binding is None or _binding.model != model:
            raise RuntimeError("Selected IQ model is not bound; no provider fallback")
        return _binding


class IQVLM(VLMBase):
    def __init__(self, config):
        super().__init__(config)
        if not self.model or any(
            config.get(key)
            for key in ("api_key", "api_base", "extra_headers", "extra_request_body")
        ):
            raise ValueError("IQ VLM requires a model binding, not credentials or an endpoint")

    def is_available(self):
        return has_iq_binding(self.model)

    def get_completion(
        self, prompt="", thinking=None, tools=None, tool_choice=None, messages=None,
        max_tokens=None,
    ):
        limit = self.max_tokens if self.max_tokens is not None else 8192
        if max_tokens is not None:
            if type(max_tokens) is not int:
                raise ValueError("Invalid IQ output budget")
            limit = min(limit, max_tokens)
        if type(limit) is not int or not 1 <= limit <= 65536:
            raise ValueError("Invalid IQ output budget")
        # Freeze a JSON-safe copy: the callback cannot mutate the caller's history.
        payload = json.dumps({
            "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
            "tools": tools or [], "tool_choice": tool_choice,
        }, ensure_ascii=False, allow_nan=False)
        if len(payload.encode("utf-8")) > MAX_REQUEST_BYTES:
            raise ValueError("IQ request exceeds the bridge size limit")
        payload = json.loads(payload)
        if not isinstance(payload["messages"], list) or not payload["messages"]:
            raise ValueError("IQ completion requires messages")
        request = IQRequest(
            self.model, payload["messages"], payload["tools"], payload["tool_choice"],
            self.thinking if thinking is None else thinking, limit,
        )
        binding = _bound_model(self.model)
        started = time.monotonic()
        with binding.lock:
            if _bound_model(self.model) is not binding:
                raise RuntimeError("IQ model binding changed")
            response = binding.complete(request)
        if not isinstance(response, VLMResponse):
            raise TypeError("IQ adapter must return VLMResponse")
        if response.finish_reason not in ("stop", "tool_calls", "length"):
            raise RuntimeError("IQ model did not return a successful completion")
        names = {
            tool.get("function", {}).get("name")
            for tool in request.tools if isinstance(tool, dict)
        }
        seen = set()
        for call in response.tool_calls:
            if (
                not isinstance(call.id, str) or not call.id or call.id in seen
                or call.name not in names or not isinstance(call.arguments, dict)
                or request.tool_choice == "none"
            ):
                raise ValueError("IQ model returned an unauthorized or malformed tool call")
            seen.add(call.id)
        if (response.finish_reason == "tool_calls") != bool(response.tool_calls):
            raise ValueError("IQ finish reason and tool calls disagree")
        if response.content is not None and not isinstance(response.content, str):
            raise TypeError("IQ response content must be text")
        usage = response.usage
        if all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("prompt_tokens", "completion_tokens")):
            self.update_token_usage(
                self.model, "iq", usage["prompt_tokens"], usage["completion_tokens"],
                duration_seconds=time.monotonic() - started,
            )
        if tools:
            return response
        if response.finish_reason == "length":
            raise RuntimeError("IQ text completion reached its output budget")
        return response.content or ""

    async def get_completion_async(
        self, prompt="", thinking=None, tools=None, tool_choice=None, messages=None,
        max_tokens=None,
    ):
        # The host's synchronous transport owns its request timeout. No hidden
        # provider retries or fire-and-forget completions are introduced here.
        return await asyncio.to_thread(
            self.get_completion, prompt, thinking, tools, tool_choice, messages, max_tokens
        )

    def get_vision_completion(self, *args, **kwargs):
        raise UnsupportedMediaInputError("IQ text bridge does not support vision")

    async def get_vision_completion_async(self, *args, **kwargs):
        raise UnsupportedMediaInputError("IQ text bridge does not support vision")
