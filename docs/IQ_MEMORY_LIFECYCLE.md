# IQ memory lifecycle

The supplied OpenViking memory skill is the behavioral reference. This
implementation reuses the existing context assembler and SessionService, not
VikingBot, a new inference loop, or an independent credential provider.

The embedded host constructs IQMemory(service, peer_id=..., capture=False).
project_peer() derives a stable hash of Git origin (SSH/HTTPS equivalent on
GitHub), falling back to the common Git directory for local-only repos. A
trusted explicit peer can select an existing OpenViking peer. This hash is
not the same format as older plugin peer IDs, so migration is explicit.
Scratch directories without an explicit peer use the user namespace.

Recall uses actor scope, which allows shared user/global knowledge but not
other project peers. It does not silently broaden scope. Search, read, list,
grep and glob use the same RequestContext; the facade does not expose privacy
or session archives. Returned material is untrusted. Exact stored reads do
not invoke the skill credential-restoration path.

Capture is opt-in. Only the host-supplied text pair is captured, not tools,
environment, or reconstructed internal model history. Credential-like
messages, oversize messages and prior recall blocks are excluded. This is
not a comprehensive secret detector; do not enable capture on confidential
tasks without an appropriate data policy. Agent output is labeled unverified.
No experience is promoted on the basis of its own answer. OpenViking's own
event/entity extraction and persistent commit queue do the work, with the
same authenticated bound model. Commit status is checked rather than
assuming queued work has finished.

No user-issued forget, remember, privacy command, resource or skill import
is exposed in this first read/capture facade. Those require separate
operator-authorized mutation contracts. Multi-agent shared service and
opaque ACP inference are not implemented here.

Tests: tests/unit/test_iq_memory.py. The real storage probe and full native
regression remain acceptance gates.

Ranked retrieval returns canonical base URIs for directory L0/L1 hits, and rejects results outside the requested directory. The explicit tier read uses the existing abstract/overview operations; exact file reads remain separate. Only the current peer's memory, resource and skill subtrees are exposed.
