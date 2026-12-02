# SPDX-License-Identifier: AGPL-3.0
"""Optional adapter for IQ's existing direct-model client.

No HarnessIQ package is imported unless this integration is explicitly used.
Opaque ACP agents are not raw completion providers: they are not passed here.
"""
from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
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


# Captured at runtime-config manager creation. Storage-only sessions have no
# VLM provider marker, so checking provider == "iq" alone misses this mode.
EMBEDDED_MODE = ContextVar("iq_embedded_mode", default=None)


def validate_iq_config(config, *, require_binding=True, storage_only=False):
    """No separate generation/embedding/rerank credentials in the local IQ mode."""
    vlm = config.vlm
    planner = config.get_query_planner()
    if storage_only:
        if vlm._has_any_config() or planner._has_any_config():
            raise ValueError("Storage-only mode cannot configure a generation provider")
    elif vlm.provider != "iq" or planner.provider != "iq" or planner.model != vlm.model:
        raise ValueError("IQ mode requires the same selected model for generation and query planning")
    if config.storage.vectordb.backend != "local" or config.storage.agfs.backend != "local":
        raise ValueError("IQ embedded mode requires local vector and filesystem storage")
    if config.storage.skip_process_lock:
        raise ValueError("IQ embedded mode requires the existing storage process lock")
    runtime = config.runtime_config
    if runtime.source != "file" or runtime.module or runtime.params:
        raise ValueError("IQ embedded mode requires the built-in local configuration source")
    if (
        config.cache is not None
        or config.storage.agfs.queuefs.backend not in ("sqlite", "sqlite3")
        or config.storage.agfs.pathlock.provider != "filesystem"
        or config.storage.agfs.cachefs.backend != "local"
    ):
        raise ValueError("IQ embedded mode requires local cache, persistent queues and filesystem locks")
    if config.rerank.is_available():
        raise ValueError("Separate reranking providers are disabled in IQ embedded mode")
    dense = config.embedding.dense
    if (
        dense is None or dense._effective_provider() != "ollama"
        or dense.api_base not in (None, "http://127.0.0.1:11434/v1", "http://localhost:11434/v1")
        or dense.api_key or dense.credentials
        or config.embedding.sparse is not None or config.embedding.hybrid is not None
        or config.embedding.allow_metadata_override
        or config.storage.vectordb.dimension not in (0, config.embedding.dimension)
    ):
        raise ValueError("IQ embedded mode requires local keyless Ollama dense embeddings")
    if require_binding and not storage_only and not vlm.is_available():
        raise RuntimeError("Bind the selected IQ model before starting OpenViking")


@asynccontextmanager
async def open_iq_context(config_dict, *, client=None, context_window=None, output_tokens=8192):
    """Open the real embedded engine for the lifetime of one trusted IQ host.

    This wrapper intentionally requires a dedicated process (OV has global
    configuration and filesystem instances). It neither starts an HTTP server
    nor changes the caller's existing model authentication.
    """
    from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton
    from openviking.service.core import OpenVikingService
    from openviking.server.dependencies import get_service_or_none
    from openviking.service.task_tracker import set_task_tracker
    from openviking.storage import viking_fs as viking_fs_module

    if get_service_or_none() is not None or OpenVikingConfigSingleton._instance is not None:
        raise RuntimeError("Use a dedicated process for the embedded context engine")
    config_dict = json.loads(json.dumps(config_dict))
    if client is None:
        if config_dict.get("vlm") or config_dict.get("query_planner"):
            raise ValueError("Storage-only mode requires no generation provider")
        scope = nullcontext()
    else:
        if context_window is None:
            raise ValueError("The selected IQ model context window is required")
        if config_dict.get("vlm", {}).get("model") != client.model:
            raise ValueError("Local profile must match the selected IQ model")
        if config_dict.get("vlm", {}).get("provider") != "iq":
            raise ValueError("Use the explicit iq VLM provider")
        scope = bind_harnessiq(
            client, context_window=context_window, output_tokens=output_tokens
        )
    previous_fs = viking_fs_module._instance
    service = None
    with scope:
        marker = EMBEDDED_MODE.set("storage-only" if client is None else "bound")
        try:
            config = OpenVikingConfigSingleton.initialize(config_dict=config_dict)
            validate_iq_config(config, storage_only=client is None)
            service = OpenVikingService()
            await service.initialize()
            yield service
        finally:
            # Do not release a binding while its queued operations are live.
            try:
                if service is not None:
                    await service.close()
                set_task_tracker(None)
                viking_fs_module._instance = previous_fs
                OpenVikingConfigSingleton.reset_instance()
            finally:
                EMBEDDED_MODE.reset(marker)
