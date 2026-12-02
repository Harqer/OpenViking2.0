# SPDX-License-Identifier: AGPL-3.0
import asyncio

import pytest
from pydantic import ValidationError

from openviking.models.vlm.base import ToolCall, VLMResponse, UnsupportedMediaInputError
from openviking.models.vlm.backends.iq_vlm import bind_iq_model
from openviking_cli.utils.config.vlm_config import VLMConfig


def test_iq_binding_has_no_credentials_and_preserves_structured_calls():
    config = VLMConfig(provider="iq", model="selected", max_tokens=2048)
    assert not config.is_available()
    assert not config.api_key
    with pytest.raises(RuntimeError):
        config.get_completion("no model bound")
    requests = []

    def complete(request):
        requests.append(request)
        if request.tools:
            return VLMResponse(
                tool_calls=[ToolCall("call-1", "read", {"path": "note.md"})],
                finish_reason="tool_calls",
            )
        return VLMResponse(content="local answer")

    with bind_iq_model("selected", complete):
        assert config.is_available()
        assert config.get_completion("summarize") == "local answer"
        tools = [{"type": "function", "function": {
            "name": "read", "description": "read", "parameters": {"type": "object"}
        }}]
        messages = [{"role": "system", "content": "Use evidence"},
                    {"role": "user", "content": "Find the file"}]
        result = asyncio.run(config.get_completion_async(messages=messages, tools=tools))
        assert result.tool_calls[0].id == "call-1"
        assert result.tool_calls[0].arguments == {"path": "note.md"}
        assert requests[-1].messages == messages
        assert requests[-1].max_tokens == 2048
        with pytest.raises(RuntimeError):
            with bind_iq_model("other", complete):
                pass
        with pytest.raises(UnsupportedMediaInputError):
            config.get_vision_completion("image")
    assert not config.is_available()
    with pytest.raises(RuntimeError):
        config.get_completion("binding closed")


@pytest.mark.parametrize("extra", [
    {"api_key": "forbidden"}, {"api_base": "https://example.invalid"},
    {"credentials": [{"provider": "iq"}, {"provider": "openai", "api_key": "forbidden"}]},
    {"media": {"enabled": True}},
])
def test_iq_mode_rejects_credentials_and_fallback(extra):
    with pytest.raises(ValidationError):
        VLMConfig(provider="iq", model="selected", **extra)


def test_unbound_model_and_unregistered_tool_fail_closed():
    config = VLMConfig(provider="iq", model="selected")

    def complete(_):
        return VLMResponse(tool_calls=[ToolCall("1", "unlisted", {})], finish_reason="tool_calls")

    with bind_iq_model("other", complete):
        assert not config.is_available()
        with pytest.raises(RuntimeError):
            config.get_completion("wrong model")
    with bind_iq_model("selected", complete):
        with pytest.raises(ValueError):
            config.get_completion("unknown tool")


def test_local_profile_and_query_planner_are_pinned():
    import json
    from pathlib import Path
    from openviking.config.iq import validate_iq_config
    from openviking_cli.utils.config.open_viking_config import OpenVikingConfig

    path = Path(__file__).resolve().parents[2] / "examples" / "iq-local.ov.conf.json"
    config = OpenVikingConfig.from_dict(json.loads(path.read_text()))
    assert config.embedding.dimension == 768
    validate_iq_config(config, require_binding=False)
    with pytest.raises(RuntimeError):
        validate_iq_config(config)
    config.query_planner = VLMConfig(provider="openai", model="other", api_key="fixture")
    with pytest.raises(ValueError):
        validate_iq_config(config, require_binding=False)



def test_storage_only_rejects_nonlocal_inference_dependencies():
    import json
    from pathlib import Path
    from openviking.config.iq import validate_iq_config
    from openviking_cli.utils.config.open_viking_config import OpenVikingConfig

    path = Path(__file__).resolve().parents[2] / "examples" / "iq-local.ov.conf.json"
    raw = json.loads(path.read_text())
    raw.pop("vlm")
    config = OpenVikingConfig.from_dict(raw)
    validate_iq_config(config, storage_only=True)
    config.embedding.dense.api_base = "https://example.invalid/v1"
    with pytest.raises(ValueError):
        validate_iq_config(config, storage_only=True)


def test_runtime_cluster_cannot_switch_bound_provider():
    import json
    from pathlib import Path
    from openviking.config.binding import _build_cluster
    from openviking_cli.utils.config.open_viking_config import OpenVikingConfig

    path = Path(__file__).resolve().parents[2] / "examples" / "iq-local.ov.conf.json"
    config = OpenVikingConfig.from_dict(json.loads(path.read_text()))
    with bind_iq_model(config.vlm.model, lambda _: VLMResponse(content="fixture")):
        with pytest.raises(ValueError):
            _build_cluster(config, {"vlm": {"model": "different-model"}})



def test_embedded_mode_pins_runtime_manager_configuration():
    from unittest.mock import patch
    from openviking.config.iq import EMBEDDED_MODE
    from openviking.config.binding import manager_over_source

    token = EMBEDDED_MODE.set("storage-only")
    try:
        with patch("openviking.config.binding.RuntimeConfigManager") as factory:
            manager_over_source(object(), base_config=object())
            hooks = factory.call_args.kwargs
            with pytest.raises(ValueError):
                hooks["build_config"](object(), {"vlm": {"provider": "openai"}})
            with pytest.raises(ValueError):
                hooks["build_account"]({"github": {"enabled": True}})
    finally:
        EMBEDDED_MODE.reset(token)
