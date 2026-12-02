# IQ-native context engine integration

This branch adapts Harqer/OpenViking2.0 without replacing its local database.
Source baseline: 9b0ce3dea5d8874fc373dbf40d8314945dc10234.
Upstream comparison: volcengine/OpenViking 351cfa8480a74b00d52dbf9323d96594a4012869.

## Audit and extraction boundary

The alternative already includes the older implementations of the four
requested pillars. Do not wholesale transplant newer files: upstream's
RAGFS, service, configuration and memory layouts changed together.

| Pillar | Existing source retained | Applied change |
| --- | --- | --- |
| A | storage/vectordb, vectordb_adapters/local_adapter.py, vikingdb_manager.py, viking_vector_index_backend.py, collection_schemas.py, src/index, src/store | Local CPU database configuration; no cloud backend required |
| B | crates/ragfs, crates/ragfs-python, pyagfs, viking_fs, scope_filter.py, expr.py, core/namespace.py, retrieve/context_assembler | Preserve existing hierarchy, scoped retrieval, L0/L1/L2 and budget pipeline |
| C | models/vlm/base.py, VLMConfig, search/intent/rewrite, semantic processor and ExtractLoop | New explicit iq provider at existing VLM factory/config seam, native host binding, structured completion conversion |
| D | session/memory, merge_op, session/skill, queuefs, ingest/sources, prompts/templates/memory and semantic | Preserve memory templates and lifecycle; their existing VLM calls use the same bound model when configured |

The latest upstream uses openviking/config/vlm.py VLMHandle/VLMResolver.
This fork predates those protocols. Its VLMConfig.get_vlm_instance() is
already the central model factory for semantic processing and memory
extraction. Its get_query_planner() uses the main VLM when no separate
planner is configured. The injected provider therefore avoids a large
upstream service migration.

Existing memory extraction expects raw function-call results, not an
autonomous agent's final answer. IQ's direct LLMClient.complete() supplies
that contract. OpenCode/Codex ACP sessions alone do not. No opaque ACP
support, media support, exact tokenizer accounting, or complete upstream
TRIEHI implementation is claimed here.

## Local configuration

Copy examples/iq-local.ov.conf.json to a dedicated operator-owned ov.conf,
replace the workspace with a dedicated absolute path, and replace
REPLACE_WITH_SELECTED_IQ_MODEL with the already selected IQ client's model.
Use the existing OpenViking config resolution mechanism; do not overwrite an
existing workspace. The example uses local filesystem, SQLite queues,
filesystem locks, local vector index and Ollama embeddings at loopback.
Ollama must already serve nomic-embed-text (768 dimensions). Keep the
embedding identity stable; reindex before changing it. Do not select a cloud
vector backend or remote reranker. No external inference credentials are
accepted by the iq VLM provider.

For storage/retrieval without generation, leave vlm empty and request
processing_mode="vectors_only" for supported resource ingestion. That mode
does not generate semantic summaries; L0/L1 and memory synthesis require a
bound model. This is not a guarantee every parser or optional service is
offline: restrict egress and select local parsers for an isolated deployment.

## Embedded IQ host

The new provider is an in-process extension, not a new HTTP server, and does
not read OAuth tokens or provider keys. The trusted host must call it before
starting semantic jobs and hold the binding through service shutdown.

    from openviking.config.iq import bind_harnessiq
    # selected_client is the existing IQ LLMClient, not a new credential.
    with bind_harnessiq(selected_client, context_window=verified_window,
                        output_tokens=8192):
        # initialize and use the existing OpenVikingService here
        # await service.close() before leaving this scope
        ...

For a different authenticated raw inference adapter, implement the
IQRequest -> VLMResponse callback and use bind_iq_model. The callback must
honor message roles, tools, output bounds and timeout. No arbitrary command,
URL, provider fallback or key retrieval is supported by the binding. Use one
operator and one process per binding. Do not expose this mode in a multi-user
HTTP server: a process-wide callback is not account-scoped authentication.
A proper multi-account resolver would be needed for that deployment.

The direct integration uses IQ's actual ContextBudget estimate, preserves
leading system messages and tool call IDs, and refuses unsupported forced
tool selection, media, provider-specific tool metadata and thinking controls
rather than pretending they work. OpenViking retains responsibility for
validating/executing its own memory tools. IQ owns provider authentication.

## Verification

    python -m pytest -q tests/unit/test_iq_vlm.py
    python -m pytest -q tests/vectordb tests/retrieve tests/storage

Also run real local tests for resource ingestion (vectors_only and semantic),
directory filtering, exact source reads, L0/L1/L2, restart persistence, queued
embedding recovery and session extraction/merge using the selected IQ model.
Test with cloud credentials absent. Compare retrieval quality and latency
before switching from Typed Graph; keep source stores intact. This branch
does not automatically migrate or duplicate an existing IQ knowledge vault.

Known boundaries: full transitive dependency/egress audit, native build and
live integration tests are outstanding; no wholesale extraction or upgrade
of the 300+ differing upstream files is attempted. The AGPL-3.0 license and
upstream notices remain intact. Review obligations before distribution.


## Runnable embedded entry point and acceptance probe

The embedded service lifecycle is available through
openviking.config.iq.open_iq_context. Pass the existing operator-selected
IQ LLMClient and its verified context window. With no client, omit both
vlm and query_planner and use vectors_only ingestion. The helper is for a
dedicated single-owner process, and does not start an HTTP listener.
The IQ-mode startup guard rejects a separate planner, cloud vector or
filesystem storage, disabled process locks, configured rerank providers,
and nonlocal embedding endpoints. HTTP startup rejects the IQ provider.

From the installed OpenViking checkout, with Ollama running:

    python examples/iq_context_probe.py

The probe imports two synthetic Markdown directories into a temporary
native database, verifies scoped L2 vector retrieval and exact source
reading, closes the engine, reopens it, and verifies persistence. It
does not require an LLM or import user files. A failed check raises an
error; the script has not been executed by the repository audit.

The host entry point has to be integrated into IQ's running process
before a terminal / Studio session can select this backend. The existing
Typed Graph backend is not modified by this branch.

IQ-mode cluster overrides cannot silently change the bound generation model, planner, storage or embedding configuration. Storage-only startup also validates the local backend settings. These are initial configuration and cluster-publication checks, not an OS network sandbox; do not enable remote parsers, external connectors or unreviewed runtime configuration sources.

Both storage-only and model-bound embedded owners now pin the runtime configuration manager to the host's initial configuration. Nonempty persisted cluster/account overrides and external configuration providers are refused. Use a dedicated workspace without server overrides; this does not replace OS-level network isolation.
