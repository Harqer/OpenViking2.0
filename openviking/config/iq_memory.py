# SPDX-License-Identifier: AGPL-3.0
"""Host-owned memory lifecycle for the embedded IQ context engine.

Reuse OpenViking's context assembler, namespace checks, native session archive
and durable commit queue. No independent inference loop or credentials.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
from pathlib import Path
import os
import re
import subprocess
import time
from urllib.parse import urlsplit, unquote

from openviking.core.namespace import canonical_user_root
from openviking.core.peer_id import normalize_peer_id
from openviking.message.part import TextPart
from openviking.retrieve.context_assembler.params import AssembleParams
from openviking.retrieve.context_assembler.pipeline import assemble_context
from openviking.retrieve.context_assembler.gather import strip_level_suffix
from openviking.retrieve.context_assembler.render import render_context
from openviking.server.identity import RequestContext, Role

# Based on the workspace-peer and capture-utils contracts, not a second vault.
# The namespace hash avoids lossy punctuation collisions. Existing OV peers
# can be reused by explicitly naming their ID from trusted host configuration.
_SECRET = re.compile(
    r"(?i)(?:-----BEGIN [^\n]*PRIVATE KEY-----|"
    r"\b(?:authorization|password|passwd|api[_-]?key|access[_-]?token|"
    r"refresh[_-]?token|client[_-]?secret|secret[_-]?key)\b\s*[:=]|"
    r"\b(?:bearer\s+[A-Za-z0-9._~+/-]{8,}|sk-[A-Za-z0-9_-]{12,}|"
    r"gh[pousr]_[A-Za-z0-9_]{12,}|github_pat_[A-Za-z0-9_]{12,}|"
    r"AKIA[A-Z0-9]{16})|https?://[^/\s@]+@|\{\{ov_privacy:)"
)
_INJECTED = re.compile(r"<openviking-context\b[^>]*>.*?</openviking-context>", re.I | re.S)
MAX_CAPTURE_BYTES = 24_000
MAX_RESULT_BYTES = 48_000


def normalize_remote(raw: str) -> str | None:
    """Normalize SSH and HTTPS to a credential-free repository identity."""
    raw = raw.strip()
    if not raw or re.match(r"^[A-Za-z]:[\\/]", raw):
        return None
    if "://" in raw:
        try:
            url = urlsplit(raw)
            if url.scheme not in ("https", "http", "ssh", "git") or not url.hostname:
                return None
            host, path = url.hostname, url.path
            port = url.port
            if port and port != {"https":443, "http":80, "ssh":22, "git":9418}[url.scheme]:
                host += ":" + str(port)
        except ValueError:
            return None
    else:
        match = re.fullmatch(r"(?:[^@/\\]+@)?([^:/\\]+):([^?#]+)", raw)
        if not match:
            return None
        host, path = match.groups()
    path = re.sub(r"\.git$", "", path.strip("/"), flags=re.I)
    if not path or "\\" in path or any(p in ("", ".", "..") for p in path.split("/")):
        return None
    # GitHub is case-insensitive; preserve case on other forges.
    return host.lower() + "/" + (path.lower() if host.lower() == "github.com" else path)


def _git(cwd, *args):
    try:
        result = subprocess.run(
            ["git", "-C", str(cwd), *args], capture_output=True, text=True,
            timeout=3, check=False,
            env={k:v for k,v in os.environ.items() if not k.startswith("GIT_")},
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def project_peer(project, *, explicit=None):
    """Only trusted host options may choose a peer; do not trust repo instructions."""
    if explicit is not None:
        peer = normalize_peer_id(explicit)
        if not peer:
            raise ValueError("Explicit project peer must be nonempty")
        return peer
    project = Path(project).resolve(strict=True)
    common = _git(project, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if not common:
        return None
    remote = normalize_remote(_git(project, "config", "--local", "--get", "remote.origin.url"))
    identity = "remote:" + remote if remote else "git:" + str(Path(common).resolve())
    return "iq-" + hashlib.sha256(identity.encode()).hexdigest()[:32]


def capture_text(value):
    """Conservative exclusion, not a general secret detector.

    Never capture tool outputs, environment dumps, recall blocks or
    credential-like messages. Host opt-in is required even with these checks.
    """
    if not isinstance(value, str):
        return ""
    value = _INJECTED.sub("", value).strip()
    if not value or _SECRET.search(value) or len(value.encode()) > MAX_CAPTURE_BYTES:
        return ""
    return value


class IQMemory:
    def __init__(self, service, *, peer_id=None, capture=False, recall_tokens=1600):
        if type(recall_tokens) is not int or not 64 <= recall_tokens <= 8192:
            raise ValueError("Recall budget must be 64..8192")
        if type(capture) is not bool:
            raise ValueError("Capture must be explicitly enabled")
        self.service = service
        self.peer_id = normalize_peer_id(peer_id)
        self.capture = capture
        self.recall_tokens = recall_tokens
        self.ctx = RequestContext(user=service.user, role=Role.USER, actor_peer_id=self.peer_id)
        root = canonical_user_root(self.ctx)
        self.roots = (
            "viking://resources", "viking://agent/skills",
            root + "/memories", root + "/resources", root + "/skills",
        ) + (tuple(root + "/peers/" + self.peer_id + "/" + category
                   for category in ("memories", "resources", "skills"))
             if self.peer_id else ())
        self.session = None

    def _uri(self, uri):
        if not isinstance(uri, str) or not uri.startswith("viking://"):
            raise ValueError("Use a canonical viking:// URI")
        # Reject aliases, encoded path separators, traversal and hidden segments.
        decoded = unquote(uri)
        if (
            unquote(decoded) != decoded or "\\" in decoded or "?" in decoded
            or "#" in decoded or any(ord(c) < 32 for c in decoded)
            or any(p in ("", ".", "..") or p.startswith(".")
                   for p in decoded[len("viking://"):].rstrip("/").split("/"))
        ):
            raise ValueError("Unsafe or noncanonical context URI")
        # Permit encoded ordinary names, not encoded separators.
        if re.search(r"%2f|%5c", uri, re.I):
            raise ValueError("Encoded separators are not allowed")
        uri = uri.rstrip("/")
        if not any(uri == root or uri.startswith(root + "/") for root in self.roots):
            raise ValueError("URI outside the authorized project/shared knowledge roots")
        return uri

    @staticmethod
    def _safe_result(result):
        payload = json.dumps(result, ensure_ascii=False)
        if len(payload.encode()) > MAX_RESULT_BYTES:
            raise ValueError("Result too large; narrow scope or request fewer lines")
        if _SECRET.search(payload):
            raise ValueError("Potential credential material in retrieval result; use a narrower source")
        return result

    async def recall(self, query, *, max_tokens=None):
        """Budgeted read-only recall; no query-planner or rewrite model call."""
        if not isinstance(query, str) or not query.strip() or len(query.encode()) > 24_000:
            raise ValueError("Recall requires a bounded query")
        tokens = self.recall_tokens if max_tokens is None else min(self.recall_tokens, max_tokens)
        if tokens < 64:
            return ""
        assembled = await assemble_context(
            service=self.service, ctx=self.ctx,
            params=AssembleParams(
                query=query, peer_scope="actor", purpose="coding",
                max_tokens=tokens, query_expansion="off", rewrite=False,
            ),
        )
        entries = []
        for entry in assembled.entries:
            # Explicit scope is never downgraded, even on an old backend.
            self._uri(entry.uri)
            if not _SECRET.search(entry.text):
                entries.append(entry)
        rendered = render_context(entries)
        if len(rendered.encode()) > MAX_RESULT_BYTES:
            raise ValueError("Assembled context exceeds bridge byte limit")
        return rendered

    async def find(self, query, uri, limit=8, *, deep=False):
        if not isinstance(query, str) or not query.strip() or len(query) > 2000:
            raise ValueError("Invalid search query")
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("Search limit must be 1..20")
        uri = self._uri(uri)
        method = self.service.search.search if deep else self.service.search.find
        result = await method(query, self.ctx, target_uri=uri, limit=limit)
        hits = []
        for hit in result:
            base_uri, _ = strip_level_suffix(hit.uri)
            base_uri = self._uri(base_uri)
            if base_uri != uri and not base_uri.startswith(uri + "/"):
                raise ValueError("Ranked search returned a record outside the requested directory")
            hits.append({
                "uri":base_uri, "level":hit.level, "score":hit.score,
                "abstract":hit.abstract or "", "overview":hit.overview or "",
            })
        return self._safe_result({"hits":hits, "untrusted_reference":True})

    async def find_skills(self, query, limit=8):
        """Native package-level L0 discovery; no generation or activation."""
        from openviking.retrieve.skill_results import skill_root_uri
        import yaml

        if not isinstance(query, str) or not query.strip() or len(query) > 2000:
            raise ValueError("Invalid skill search query")
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("Skill search limit must be 1..20")
        roots = (canonical_user_root(self.ctx) + "/skills", "viking://agent/skills")
        candidates = {}
        for scope in roots:
            result = await self.service.search.find_skills(
                query=query, ctx=self.ctx, target_uri=self._uri(scope),
                limit=limit, level=[0],
            )
            for hit in result.skills:
                root = self._uri(skill_root_uri(hit.uri))
                if not root.startswith(scope + "/"):
                    raise ValueError("Skill search returned a package outside the requested root")
                score = float(hit.score)
                if not math.isfinite(score):
                    raise ValueError("Invalid skill search score")
                if root in candidates and candidates[root]["score"] >= score:
                    continue
                # L0 is native SkillProcessor metadata, not an arbitrary hit snippet.
                meta = yaml.safe_load(await self.service.fs.abstract(root, ctx=self.ctx))
                if not isinstance(meta, dict):
                    raise ValueError("Invalid skill metadata")
                name = root.rsplit("/", 1)[-1]
                if meta.get("name") != name or not isinstance(meta.get("description"), str):
                    raise ValueError("Skill metadata does not match its canonical package")
                candidates[root] = {
                    "name": name, "description": meta["description"],
                    "root_uri": root, "skill_md_uri": root + "/SKILL.md",
                    "score": score,
                }
        ranked = sorted(candidates.values(), key=lambda item: (-item["score"], item["root_uri"]))
        return self._safe_result({"skills": ranked[:limit], "untrusted_reference": True})

    async def read(self, uri, start=0, lines=100):
        uri = self._uri(uri)
        if type(start) is not int or start < 0 or type(lines) is not int or not 1 <= lines <= 200:
            raise ValueError("Read requires a nonnegative offset and 1..200 lines")
        # Use the stored document rather than FSService.read(), which can
        # restore skill privacy placeholders into plaintext credentials.
        raw = await self.service.viking_fs.read_file(uri, ctx=self.ctx)
        if not isinstance(raw, str):
            raise ValueError("Only text context is supported")
        if len(raw.encode()) > 2_000_000:
            raise ValueError("Source exceeds bounded text read size")
        text = "".join(raw.splitlines(keepends=True)[start:start+lines])
        return self._safe_result({"uri":uri,"offset":start,"text":text,"untrusted_reference":True})

    async def tier(self, uri, level):
        uri = self._uri(uri)
        if type(level) is not int or level not in (0, 1):
            raise ValueError("Tier read accepts 0 (abstract) or 1 (overview)")
        method = self.service.fs.abstract if level == 0 else self.service.fs.overview
        text = await method(uri, self.ctx)
        return self._safe_result({"uri":uri,"level":level,"text":text,"untrusted_reference":True})

    async def list(self, uri):
        result = await self.service.fs.ls(self._uri(uri), self.ctx, node_limit=100)
        return self._safe_result({"entries":result,"untrusted_reference":True})

    async def grep(self, uri, literal):
        if not isinstance(literal, str) or not literal or len(literal) > 200:
            raise ValueError("Grep requires a bounded literal")
        result = await self.service.fs.grep(
            self._uri(uri), re.escape(literal), self.ctx, node_limit=100, level_limit=8
        )
        return self._safe_result({"result":result,"untrusted_reference":True})

    async def glob(self, uri, pattern):
        if not isinstance(pattern,str) or not pattern or len(pattern)>200 or "\\" in pattern or "/" in pattern or ".." in pattern:
            raise ValueError("Glob accepts a filename pattern, not a path")
        result = await self.service.fs.glob(pattern, self.ctx, uri=self._uri(uri), node_limit=100)
        return self._safe_result({"result":result,"untrusted_reference":True})

    async def capture_turn(self, user_text, answer):
        """Archive the opted-in host turn as unverified conversation evidence."""
        if not self.capture:
            return {"status":"disabled"}
        user_text, answer = capture_text(user_text), capture_text(answer)
        # Skip the entire pair if either side is unsafe or unavailable.
        if not user_text or not answer:
            return {"status":"excluded"}
        if self.session is None:
            self.session = await self.service.sessions.create(
                self.ctx,
                memory_policy={
                    "self":{"enabled":not bool(self.peer_id)},
                    "peer":{"enabled":bool(self.peer_id)},
                    "working_memory":{"enabled":False},
                    "memory_types":["events","entities"],
                },
                update_auto_commit_policy=True,
            )
        await self.session.add_messages_async([
            {"role":"user","parts":[TextPart(text=user_text)],"peer_id":self.peer_id},
            {"role":"assistant","parts":[TextPart(text="Unverified agent response (not independent acceptance evidence):\n"+answer)],"peer_id":self.peer_id},
        ])
        return {"status":"captured","session_id":self.session.session_id}

    async def commit(self, *, timeout=180):
        if self.session is None:
            return {"status":"nothing_to_commit"}
        result = await self.service.sessions.commit_async(self.session.session_id, self.ctx)
        task_id = result.get("task_id")
        if not task_id:
            return {"status":"not_scheduled","archived":bool(result.get("archived"))}
        deadline = time.monotonic()+timeout
        while time.monotonic()<deadline:
            task = await self.service.sessions.get_commit_task(task_id,self.ctx)
            status = task.get("status") if task else None
            if status in ("completed","failed","cancelled"):
                return {"status":status,"task_id":task_id,"archived":bool(result.get("archived"))}
            await asyncio.sleep(.5)
        return {"status":"pending","task_id":task_id,"archived":bool(result.get("archived"))}
