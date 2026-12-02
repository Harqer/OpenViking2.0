# SPDX-License-Identifier: AGPL-3.0
"""Optional adapter for IQ's existing direct-model client.

No HarnessIQ package is imported unless this integration is explicitly used.
Opaque ACP agents are not raw completion providers: they are not passed here.
"""
from __future__ import annotations

from contextlib import contextmanager
import json

from openviking.models.vlm.backends.iq_vlm import IQRequest, bind_iq_model
from openviking.models.vlm.base import ToolCall, VLMResponse


def _text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(block, dict) and block.get("type") == "text"
        and isinstance(block.get("text"), str) for block in content
    ):
        return "\n".join(block["text"] for block in content)
    raise ValueError("IQ direct integration accepts text message content only")


def _arguments(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return value


def make_iq_completion(client, *, context_window: int, output_tokens: int = 8192):
    """Wrap an already authenticated IQ LLMClient; do not construct another.

    IQ's current direct-model API supports system messages via the dedicated
    system argument and function calls as data. Tool execution stays in OV.
    """
    from integration.context_budget import ContextBudget, estimate
    from integration.llm_client import Message, ToolCall as IQToolCall, ToolSpec

    budget = ContextBudget(context_window, output_tokens)

    def complete(request: IQRequest) -> VLMResponse:
        if request.model != client.model:
            raise ValueError("IQ selected model does not match the OV binding")
        if request.thinking:
            raise ValueError("Explicit thinking mode is not supported by the IQ direct bridge")
        if request.tool_choice not in (None, "auto", "none"):
            raise ValueError("IQ direct bridge does not support forced tool choice")
        system = []
        messages = []
        for raw in request.messages:
            if not isinstance(raw, dict):
                raise ValueError("Invalid model message")
            role = raw.get("role")
            if role == "system":
                if messages:
                    raise ValueError("Mid-conversation system messages are unsupported")
                system.append(_text(raw.get("content")))
                continue
            if role not in ("user", "assistant", "tool"):
                raise ValueError("Unsupported model message role")
            calls = []
            for call in raw.get("tool_calls") or []:
                if role != "assistant" or call.get("type", "function") != "function":
                    raise ValueError("Invalid assistant function call")
                fn = call["function"]
                calls.append(IQToolCall(call["id"], fn["name"], _arguments(fn["arguments"])))
            messages.append(Message(
                role, _text(raw.get("content")), tuple(calls), raw.get("tool_call_id", "")
            ))
        tools = []
        for tool in request.tools:
            if tool.get("type") != "function":
                raise ValueError("Only function schemas are supported by IQ direct inference")
            fn = tool["function"]
            tools.append(ToolSpec(fn["name"], fn.get("description", ""), fn["parameters"]))
        if request.tool_choice == "none":
            tools = []
        system_text = "\n\n".join(system)
        max_tokens = min(request.max_tokens, budget.output)
        # Reuse IQ's conservative serialized estimate, including system text.
        effective = ContextBudget(budget.window, max_tokens)
        if effective.remaining(messages, tools) < estimate(system_text) + 32:
            raise ValueError("OpenViking inference request exceeds the selected IQ context budget")
        result = client.complete(
            messages, system=system_text, tools=tuple(tools), max_tokens=max_tokens
        )
        if any(call.provider_fields for call in result.tool_calls):
            raise ValueError("Provider-specific tool call metadata cannot be preserved by this OV revision")
        stop = {
            "end_turn": "stop", "stop_sequence": "stop", "stop": "stop",
            "tool_use": "tool_calls", "tool_calls": "tool_calls",
            "max_tokens": "length", "length": "length",
        }.get(result.stop_reason)
        if stop is None:
            raise RuntimeError("Unsupported or unsuccessful IQ model stop reason")
        usage = {}
        if result.input_tokens is not None and result.output_tokens is not None:
            usage = {
                "prompt_tokens": result.input_tokens,
                "completion_tokens": result.output_tokens,
                "total_tokens": result.input_tokens + result.output_tokens,
            }
        return VLMResponse(
            content=result.text,
            tool_calls=[ToolCall(c.id, c.name, c.arguments) for c in result.tool_calls],
            finish_reason=stop, usage=usage,
        )

    return complete


@contextmanager
def bind_harnessiq(client, *, context_window: int, output_tokens: int = 8192):
    """Keep the binding alive until the embedded OpenViking service is closed."""
    with bind_iq_model(
        client.model,
        make_iq_completion(client, context_window=context_window, output_tokens=output_tokens),
    ):
        yield
