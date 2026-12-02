# SPDX-License-Identifier: AGPL-3.0
"""Real local storage and retrieval smoke probe; no mock database or LLM.

Run from the installed OV checkout. The default probe uses only local Ollama
embeddings and synthetic resources. It does not import existing private skills.
"""
import asyncio
import json
from pathlib import Path
import tempfile
import uuid

from openviking.config.iq import open_iq_context
from openviking.server.identity import RequestContext, Role

ROOT = Path(__file__).resolve().parents[1]


async def verify(service, scopes, marker):
    ctx = RequestContext(user=service.user, role=Role.ROOT)
    result = await service.search.find(
        "ceramic telescope calibration", ctx, target_uri=scopes[0], limit=10, level=[2]
    )
    hits = list(result)
    if not hits:
        raise RuntimeError("No indexed L2 resources found")
    if any(
        h.level != 2 or not (h.uri == scopes[0] or h.uri.startswith(scopes[0] + "/"))
        for h in hits
    ):
        raise RuntimeError("Directory-scoped retrieval returned an out-of-scope record")
    for hit in hits:
        text = await service.fs.read(hit.uri, ctx)
        if marker in text:
            return
    raise RuntimeError("The indexed source could not be recovered exactly")


async def run():
    config = json.loads((ROOT / "examples/iq-local.ov.conf.json").read_text())
    config.pop("vlm")  # no generation model, no provider credentials
    with tempfile.TemporaryDirectory(prefix="iq-context-probe-") as temp:
        root = Path(temp)
        config["storage"]["workspace"] = str(root / "data")
        marker = "IQ_PROBE_" + uuid.uuid4().hex
        scopes = []
        for name, value in (("calibration-a", marker), ("calibration-b", "different-scope")):
            source = root / name
            source.mkdir()
            (source / "note.md").write_text(
                "# Ceramic telescope calibration\n\nExact evidence: " + value + "\n",
                encoding="utf-8",
            )
        async with open_iq_context(config) as service:
            ctx = RequestContext(user=service.user, role=Role.ROOT)
            for name in ("calibration-a", "calibration-b"):
                result = await service.resources.add_resource(
                    str(root / name), ctx, wait=True, timeout=180,
                    processing_mode="vectors_only", summarize=False,
                )
                if result.get("status") == "error" or not result.get("root_uri"):
                    raise RuntimeError("Local ingestion did not complete: " + str(result.get("status")))
                scopes.append(result["root_uri"].rstrip("/"))
            if scopes[0] == scopes[1]:
                raise RuntimeError("Fixture resource scopes must be distinct")
            await verify(service, scopes, marker)
        # Reopen the actual persisted native store and repeat the query.
        async with open_iq_context(config) as service:
            await verify(service, scopes, marker)
        print(json.dumps({
            "passed": True, "local_ingestion": True, "scoped_vector_retrieval": True,
            "exact_source_read": True, "restart_persistence": True,
            "generation_model": None,
        }, indent=2))


if __name__ == "__main__":
    asyncio.run(run())
