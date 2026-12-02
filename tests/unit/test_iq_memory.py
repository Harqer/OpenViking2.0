# SPDX-License-Identifier: AGPL-3.0
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest

from openviking.config.iq_memory import IQMemory, capture_text, normalize_remote
from openviking_cli.session.user_id import UserIdentifier


def test_repository_identity_discards_credentials_and_normalizes_transport():
    assert normalize_remote("https://user:secret@github.com/Harqer/HarnessIQ.git") == "github.com/harqer/harnessiq"
    assert normalize_remote("git@github.com:Harqer/HarnessIQ.git") == "github.com/harqer/harnessiq"
    assert normalize_remote("file:///tmp/repo") is None
    assert normalize_remote("ssh://git@example.org:2222/a/B.git") == "example.org:2222/a/B"


def test_capture_does_not_recursively_store_recall_or_credential_messages():
    assert capture_text("task <openviking-context>old memory</openviking-context>") == "task"
    assert capture_text("api_key = example") == ""
    assert capture_text("{{ov_privacy:alice:secret}}") == ""
    assert capture_text("x"*24001) == ""


def test_explicit_scope_never_falls_back():
    service = SimpleNamespace(user=UserIdentifier("default","alice"))
    memory = IQMemory(service,peer_id="project-a")
    assert memory._uri("viking://user/alice/peers/project-a/memories/events") 
    assert memory._uri("viking://resources/docs")
    for uri in (
        "viking://user/alice/peers/project-b/memories/events",
        "viking://user/alice/peers/project-a/privacy/credential",
        "viking://user/alice/privacy/credential",
        "viking://user/alice/sessions",
        "viking://resources/../user/alice/privacy",
        "viking://resources/%2e%2e/user",
        "viking://resources/%2fuser",
    ):
        with pytest.raises(ValueError):
            memory._uri(uri)


def test_capture_disabled_and_commit_status():
    session = SimpleNamespace(session_id="fixture",add_messages_async=AsyncMock())
    sessions = SimpleNamespace(create=AsyncMock(return_value=session),
        commit_async=AsyncMock(return_value={"task_id":"task","archived":True}),
        get_commit_task=AsyncMock(return_value={"status":"completed"}))
    service = SimpleNamespace(user=UserIdentifier("default","alice"),sessions=sessions)
    async def run():
        disabled = IQMemory(service,peer_id="project-a")
        assert (await disabled.capture_turn("task","answer"))["status"]=="disabled"
        sessions.create.assert_not_called()
        memory = IQMemory(service,peer_id="project-a",capture=True)
        assert (await memory.capture_turn("task","answer"))["status"]=="captured"
        policy = sessions.create.call_args.kwargs["memory_policy"]
        assert policy["peer"]["enabled"] and not policy["self"]["enabled"]
        messages = session.add_messages_async.call_args.args[0]
        assert all(m["peer_id"]=="project-a" for m in messages)
        assert "Unverified" in messages[1]["parts"][0].text
        assert (await memory.commit())["status"]=="completed"
    asyncio.run(run())


def test_ranked_hits_normalize_tier_paths_and_enforce_requested_directory():
    hit = SimpleNamespace(uri="viking://resources/a/.abstract.md",level=0,
                          score=.9,abstract="summary",overview="")
    service = SimpleNamespace(user=UserIdentifier("default","alice"),
                              search=SimpleNamespace(find=AsyncMock(return_value=[hit])))
    memory = IQMemory(service,peer_id="project-a")
    result = asyncio.run(memory.find("task","viking://resources/a"))
    assert result["hits"][0]["uri"] == "viking://resources/a"
    hit.uri = "viking://resources/b/note.md"
    with pytest.raises(ValueError):
        asyncio.run(memory.find("task","viking://resources/a"))


def test_native_skill_discovery_uses_both_roots_and_l0_only():
    private = "viking://user/alice/skills/camera"
    shared = "viking://agent/skills/camera"
    finder = AsyncMock(side_effect=[
        SimpleNamespace(skills=[SimpleNamespace(uri=private, score=.7)]),
        SimpleNamespace(skills=[SimpleNamespace(uri=shared, score=.9)]),
    ])
    abstract = AsyncMock(return_value="name: camera\ndescription: Camera lifecycle")
    service = SimpleNamespace(user=UserIdentifier("default", "alice"),
                              search=SimpleNamespace(find_skills=finder),
                              fs=SimpleNamespace(abstract=abstract))
    result = asyncio.run(IQMemory(service).find_skills("camera", 2))
    assert [hit["root_uri"] for hit in result["skills"]] == [shared, private]
    assert result["skills"][0]["skill_md_uri"] == shared + "/SKILL.md"
    assert [call.kwargs["target_uri"] for call in finder.await_args_list] == [
        "viking://user/alice/skills", "viking://agent/skills"]
    assert all(call.kwargs["level"] == [0] for call in finder.await_args_list)


def test_native_skill_discovery_rejects_cross_scope_and_invalid_limits():
    finder = AsyncMock(return_value=SimpleNamespace(skills=[
        SimpleNamespace(uri="viking://agent/skills/camera", score=.9)]))
    service = SimpleNamespace(user=UserIdentifier("default", "alice"),
                              search=SimpleNamespace(find_skills=finder))
    memory = IQMemory(service)
    with pytest.raises(ValueError, match="outside"):
        asyncio.run(memory.find_skills("camera"))
    with pytest.raises(ValueError, match="limit"):
        asyncio.run(memory.find_skills("camera", 21))
