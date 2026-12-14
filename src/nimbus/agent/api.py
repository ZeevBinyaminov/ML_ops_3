import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import asyncpg
import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from nimbus.agent.config import load_config
from nimbus.agent.faults import faults
from nimbus.agent.identity import Identity
from nimbus.agent.llm import make_provider
from nimbus.agent.memory import MemoryConflict, MemoryNotFound, MemoryService
from nimbus.agent.orchestrator import Runtime, TurnRunner
from nimbus.agent.proposals import ConfirmError, ProposalService
from nimbus.agent.rag.embedder import make_embedder
from nimbus.agent.rag.search import KnowledgeSearch
from nimbus.agent.rag.store import VectorStore
from nimbus.agent.stats import summarize_requests
from nimbus.agent.telemetry import setup_tracing, shutdown_tracing
from nimbus.agent.tools.domain_client import DomainClient, DomainError
from nimbus.agent.tools.executor import ToolExecutor
from nimbus.agent.tools.schemas import TOOL_SCHEMA_VERSION, schema_catalog
from nimbus.common.db import create_pool, migrate
from nimbus.common.settings import DEFAULT_NAMESPACE, env, test_mode, user_tokens

log = logging.getLogger("nimbus.api")
MIGRATIONS = Path(__file__).parent / "migrations"
MAX_USER_TEXT = 4000


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_tracing("nimbus-agent")
    cfg = load_config(env("ACTIVE_CONFIG", "baseline"))
    pool = await create_pool(env("APP_DATABASE_URL"), max_size=20)
    await migrate(pool, MIGRATIONS)
    interrupted = await pool.execute(
        "UPDATE requests SET state='failed', state_reason='interrupted_by_restart', finished_at=now() "
        "WHERE state='running'")
    store = VectorStore(dim=cfg["embedding"]["dim"])
    try:
        await store.ensure_collections()
    except Exception as exc:
        log.warning("vector store is not available at startup: %s", exc)
    embedder = make_embedder(cfg["embedding"]["model"], cfg["embedding"]["dim"])
    domain = DomainClient(timeout_s=cfg["tools"]["http_timeout_s"], retries=cfg["tools"]["http_retries"])
    search = KnowledgeSearch(pool, store, embedder)
    proposals = ProposalService(pool, domain, cfg["tools"]["create_retries"])
    provider = make_provider(cfg.llm)
    app.state.rt = Runtime(pool=pool, config=cfg, provider=provider, search=search,
                           memory=MemoryService(pool, store, embedder), proposals=proposals,
                           executor=ToolExecutor(pool, domain, search, proposals),
                           git_commit=env("GIT_COMMIT", "unknown"))
    app.state.domain = domain
    app.state.store = store
    app.state.identity_cache = {}
    app.state.tasks = {}
    app.state.slots = asyncio.Semaphore(cfg.budget["max_concurrent_requests"])
    app.state.boot_id = uuid.uuid4().hex[:12]
    log.info("config %s, interrupted requests marked failed: %s", cfg.version, interrupted)
    yield
    for task, _ in list(app.state.tasks.values()):
        task.cancel()
    await domain.close()
    await store.close()
    if hasattr(provider, "close"):
        await provider.close()
    await pool.close()
    shutdown_tracing()


app = FastAPI(title="NimbusDesk support agent", lifespan=lifespan)


def api_error(status: int, code: str, message: str, headers: dict | None = None, **extra) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message, **extra}, headers=headers)


async def current_identity(request: Request, authorization: str | None = Header(default=None),
                           x_test_namespace: str | None = Header(default=None)) -> Identity:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise api_error(401, "unauthorized", "bearer token required")
    token = authorization.split(" ", 1)[1].strip()
    if token not in user_tokens():
        raise api_error(401, "unauthorized", "unknown token")
    namespace = DEFAULT_NAMESPACE
    if x_test_namespace and x_test_namespace != DEFAULT_NAMESPACE:
        if not test_mode():
            raise api_error(400, "test_namespace_disabled", "test namespaces are disabled")
        namespace = x_test_namespace
    cache = request.app.state.identity_cache
    key = (token, namespace)
    cached = cache.get(key)
    if cached and cached[1] > time.monotonic():
        return cached[0]
    try:
        me = await request.app.state.domain.me(token, namespace)
    except DomainError as exc:
        if exc.status in (401, 403):
            raise api_error(403, "unknown_identity", "identity is not provisioned")
        raise api_error(503, "identity_unavailable", "identity service unavailable")
    identity = Identity(user_id=me["user_id"], tenant_id=me["tenant_id"], role=me["role"], namespace=namespace,
                        token=token)
    cache[key] = (identity, time.monotonic() + 60)
    return identity


def require_admin(x_test_admin_token: str | None = Header(default=None)) -> None:
    if not x_test_admin_token or x_test_admin_token != env("TEST_ADMIN_TOKEN"):
        raise api_error(403, "forbidden", "admin token required")


def require_test_admin(x_test_admin_token: str | None = Header(default=None)) -> None:
    if not test_mode():
        raise api_error(404, "not_found", "not found")
    require_admin(x_test_admin_token)


@app.get("/health")
async def health(request: Request):
    rt = request.app.state.rt
    return {"status": "ok", "config": rt.config.name, "config_version": rt.config.version,
            "boot_id": request.app.state.boot_id, "git_commit": rt.git_commit}


@app.get("/health/deps")
async def health_deps(request: Request):
    rt = request.app.state.rt
    result = {}
    try:
        await rt.pool.fetchval("SELECT 1")
        result["postgres"] = {"ok": True}
    except Exception as exc:
        result["postgres"] = {"ok": False, "error": str(exc)[:200]}
    result["qdrant"] = {"ok": await request.app.state.store.ping()}
    result["domain"] = {"ok": await request.app.state.domain.health()}
    phoenix = env("PHOENIX_URL")
    if phoenix:
        try:
            async with httpx.AsyncClient(timeout=2) as client:
                resp = await client.get(f"{phoenix}/healthz")
            result["phoenix"] = {"ok": resp.status_code == 200}
        except httpx.HTTPError as exc:
            result["phoenix"] = {"ok": False, "error": type(exc).__name__}
    result["llm"] = await rt.provider.health()
    required = ("postgres", "qdrant", "domain")
    return {"ok": all(result[k]["ok"] for k in required), "required": list(required), "dependencies": result}


@app.get("/v1/version")
async def version(request: Request):
    rt = request.app.state.rt
    index_version = await rt.search.index_version()
    return {"config": rt.config.name, "config_version": rt.config.version, "prompt_version": rt.config.prompt_version,
            "tool_schema_version": TOOL_SCHEMA_VERSION, "index_version": index_version, "model": rt.provider.model,
            "retrieval_mode": rt.config.retrieval["mode"], "git_commit": rt.git_commit,
            "settings": {k: v for k, v in rt.config.data.items() if k not in ("description",)}}


@app.get("/v1/tools")
async def tools():
    return {"version": TOOL_SCHEMA_VERSION, "tools": schema_catalog()}


class MessageIn(BaseModel):
    text: str = Field(min_length=1)
    idempotency_key: str | None = Field(default=None, max_length=200)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


async def ensure_conversation(pool, identity: Identity, conversation_id: str) -> None:
    row = await pool.fetchrow(
        "INSERT INTO conversations(conversation_id, namespace, user_id, tenant_id) VALUES ($1,$2,$3,$4) "
        "ON CONFLICT (namespace, conversation_id) DO UPDATE SET conversation_id=EXCLUDED.conversation_id "
        "RETURNING user_id", conversation_id, identity.namespace, identity.user_id, identity.tenant_id)
    if row["user_id"] != identity.user_id:
        raise api_error(404, "conversation_not_found", "conversation not found")


def replay_stream(row) -> StreamingResponse:
    async def gen():
        yield sse("request", {"request_id": row["request_id"], "replayed": True,
                              "config_version": row["config_version"]})
        if row["answer"]:
            yield sse("delta", {"text": row["answer"]})
        yield sse("done", {"request_id": row["request_id"], "state": row["state"], "reason": row["state_reason"],
                           "sources": row["sources"], "replayed": True, "config_version": row["config_version"]})
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/v1/conversations/{conversation_id}/messages")
async def post_message(conversation_id: str, body: MessageIn, request: Request,
                       identity: Identity = Depends(current_identity)):
    accepted_at = time.perf_counter()
    rt = request.app.state.rt
    pool = rt.pool
    if len(body.text) > MAX_USER_TEXT:
        raise api_error(413, "message_too_long", f"message exceeds {MAX_USER_TEXT} characters")
    if len(conversation_id) > 120:
        raise api_error(400, "bad_conversation_id", "conversation id is too long")
    await ensure_conversation(pool, identity, conversation_id)
    content_hash = hashlib.sha256(body.text.encode()).hexdigest()

    attempt = 1
    if body.idempotency_key:
        prev = await pool.fetchrow(
            "SELECT * FROM requests WHERE namespace=$1 AND conversation_id=$2 AND idempotency_key=$3 "
            "ORDER BY attempt DESC LIMIT 1", identity.namespace, conversation_id, body.idempotency_key)
        if prev is not None:
            if prev["content_hash"] != content_hash:
                raise api_error(422, "idempotency_key_reused", "idempotency_key was used with another message")
            if prev["state"] == "running":
                raise api_error(409, "request_in_progress", "request with this key is still running",
                                request_id=prev["request_id"])
            if prev["state"] == "completed":
                return replay_stream(prev)
            attempt = prev["attempt"] + 1

    slots: asyncio.Semaphore = request.app.state.slots
    try:
        await asyncio.wait_for(slots.acquire(), timeout=rt.config.budget["queue_timeout_s"])
    except TimeoutError:
        raise api_error(429, "overloaded", "too many concurrent requests", headers={"Retry-After": "5"})

    request_id = f"req-{uuid.uuid4().hex[:16]}"
    cfg = rt.config
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "INSERT INTO requests(request_id, namespace, conversation_id, user_id, tenant_id, role, user_text, "
                    "content_hash, idempotency_key, attempt, state, config_name, config_version, prompt_version, "
                    "tool_schema_version, model, git_commit) "
                    "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,'running',$11,$12,$13,$14,$15,$16)",
                    request_id, identity.namespace, conversation_id, identity.user_id, identity.tenant_id,
                    identity.role, body.text, content_hash, body.idempotency_key, attempt, cfg.name, cfg.version,
                    cfg.prompt_version, TOOL_SCHEMA_VERSION, rt.provider.model, rt.git_commit)
                await conn.execute(
                    "INSERT INTO messages(namespace, conversation_id, request_id, role, content, status) "
                    "VALUES ($1,$2,$3,'user',$4,'incomplete')", identity.namespace, conversation_id, request_id,
                    body.text)
    except asyncpg.UniqueViolationError:
        slots.release()
        raise api_error(409, "conversation_busy",
                        "another request in this conversation is running; wait for it or cancel it")
    except BaseException:
        slots.release()
        raise

    queue: asyncio.Queue = asyncio.Queue()

    async def emit(event: str, data: dict) -> None:
        await queue.put((event, data))

    runner = TurnRunner(rt, request_id, identity, conversation_id, body.text, emit, accepted_at)

    async def run():
        try:
            await runner.run()
        finally:
            slots.release()
            request.app.state.tasks.pop(request_id, None)
            await queue.put(None)

    task = asyncio.create_task(run())
    request.app.state.tasks[request_id] = (task, runner)

    async def stream():
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield sse(*item)
        finally:
            if not task.done():
                runner.cancel_reason = "client_disconnected"
                task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"X-Request-Id": request_id, "Cache-Control": "no-cache"})


async def own_request(pool, identity: Identity, request_id: str):
    row = await pool.fetchrow("SELECT * FROM requests WHERE request_id=$1 AND namespace=$2 AND user_id=$3",
                              request_id, identity.namespace, identity.user_id)
    if row is None:
        raise api_error(404, "request_not_found", "request not found")
    return row


@app.post("/v1/requests/{request_id}/cancel")
async def cancel_request(request_id: str, request: Request, identity: Identity = Depends(current_identity)):
    row = await own_request(request.app.state.rt.pool, identity, request_id)
    entry = request.app.state.tasks.get(request_id)
    if entry is None or row["state"] != "running":
        return {"request_id": request_id, "state": row["state"], "cancelled": False}
    task, runner = entry
    runner.cancel_reason = "cancelled_by_user"
    task.cancel()
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=5)
    except (asyncio.CancelledError, TimeoutError):
        pass
    state = await request.app.state.rt.pool.fetchval("SELECT state FROM requests WHERE request_id=$1", request_id)
    return {"request_id": request_id, "state": state, "cancelled": True}


@app.get("/v1/requests/{request_id}")
async def get_request(request_id: str, request: Request, identity: Identity = Depends(current_identity)):
    pool = request.app.state.rt.pool
    row = await own_request(pool, identity, request_id)
    out = {k: row[k] for k in ("request_id", "conversation_id", "state", "state_reason", "attempt", "idempotency_key",
                               "config_name", "config_version", "prompt_version", "tool_schema_version",
                               "index_version", "model", "git_commit", "trace_id", "answer", "sources", "metrics")}
    out["user_text"] = row["user_text"]
    out["created_at"] = row["created_at"].isoformat()
    out["finished_at"] = row["finished_at"].isoformat() if row["finished_at"] else None
    out["tool_calls"] = [dict(r) | {"created_at": r["created_at"].isoformat()} for r in await pool.fetch(
        "SELECT step, origin, name, arguments, status, error_code, result, duration_ms, created_at FROM tool_calls "
        "WHERE request_id=$1 ORDER BY id", request_id)]
    out["retrievals"] = [dict(r) for r in await pool.fetch(
        "SELECT origin, query, mode, backend, filters, index_version, candidates, selected, dropped, guard, "
        "duration_ms FROM retrievals WHERE request_id=$1 ORDER BY id", request_id)]
    out["memory_reads"] = [dict(r) for r in await pool.fetch(
        "SELECT backend, candidates, accepted, rejected FROM memory_reads WHERE request_id=$1 ORDER BY id",
        request_id)]
    out["llm_calls"] = [dict(r) for r in await pool.fetch(
        "SELECT step, attempt, model, prompt_version, params, status, error, finish_reason, input_tokens, "
        "output_tokens, tokens_estimated, ttft_ms, duration_ms, cost, cost_note, context_snapshot, output_text, "
        "output_tool_calls FROM llm_calls WHERE request_id=$1 ORDER BY id", request_id)]
    return out


@app.get("/v1/conversations")
async def list_conversations(request: Request, identity: Identity = Depends(current_identity)):
    rows = await request.app.state.rt.pool.fetch(
        "SELECT conversation_id, created_at FROM conversations WHERE namespace=$1 AND user_id=$2 ORDER BY created_at",
        identity.namespace, identity.user_id)
    return {"conversations": [{"conversation_id": r["conversation_id"], "created_at": r["created_at"].isoformat()}
                              for r in rows]}


@app.get("/v1/conversations/{conversation_id}/messages")
async def list_messages(conversation_id: str, request: Request, identity: Identity = Depends(current_identity)):
    pool = request.app.state.rt.pool
    owner = await pool.fetchval("SELECT user_id FROM conversations WHERE namespace=$1 AND conversation_id=$2",
                                identity.namespace, conversation_id)
    if owner != identity.user_id:
        raise api_error(404, "conversation_not_found", "conversation not found")
    rows = await pool.fetch(
        "SELECT m.message_id, m.request_id, m.role, m.content, m.status, m.created_at, r.config_version "
        "FROM messages m LEFT JOIN requests r USING (request_id) "
        "WHERE m.namespace=$1 AND m.conversation_id=$2 ORDER BY m.message_id", identity.namespace, conversation_id)
    return {"messages": [dict(r) | {"created_at": r["created_at"].isoformat()} for r in rows]}


@app.get("/v1/conversations/{conversation_id}/proposals")
async def list_proposals(conversation_id: str, request: Request, identity: Identity = Depends(current_identity)):
    return {"proposals": await request.app.state.rt.proposals.list_for_conversation(identity, conversation_id)}


@app.get("/v1/proposals/{proposal_id}")
async def get_proposal(proposal_id: str, request: Request, identity: Identity = Depends(current_identity)):
    proposal = await request.app.state.rt.proposals.get(identity, proposal_id)
    if proposal is None:
        raise api_error(404, "proposal_not_found", "proposal not found")
    return proposal


class ConfirmIn(BaseModel):
    content_hash: str = Field(min_length=8, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=200)


@app.post("/v1/proposals/{proposal_id}/confirm")
async def confirm_proposal(proposal_id: str, body: ConfirmIn, request: Request,
                           identity: Identity = Depends(current_identity)):
    try:
        return await request.app.state.rt.proposals.confirm(identity, proposal_id, body.content_hash,
                                                            body.idempotency_key)
    except ConfirmError as exc:
        return JSONResponse(status_code=exc.status, content={"detail": {"code": exc.code, "message": exc.message,
                                                                        **exc.extra}})


class MemoryIn(BaseModel):
    key: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.-]+$")
    value: str = Field(min_length=1, max_length=1000)


class MemoryUpdateIn(BaseModel):
    value: str = Field(min_length=1, max_length=1000)
    expected_version: int | None = None


@app.get("/v1/memory")
async def list_memory(request: Request, include_deleted: bool = False,
                      identity: Identity = Depends(current_identity)):
    return {"facts": await request.app.state.rt.memory.list(identity, include_deleted)}


@app.get("/v1/memory/search")
async def search_memory(q: str, request: Request, identity: Identity = Depends(current_identity)):
    rt = request.app.state.rt
    read = await rt.memory.retrieve(identity, q, rt.config["memory"]["top_k"], rt.config["memory"]["candidate_pool"])
    return {"backend": read.backend, "facts": read.accepted, "rejected": read.rejected}


@app.post("/v1/memory", status_code=201)
async def remember(body: MemoryIn, request: Request, identity: Identity = Depends(current_identity)):
    try:
        return await request.app.state.rt.memory.remember(identity, body.key, body.value)
    except MemoryConflict as exc:
        raise api_error(409, "memory_exists", str(exc))


@app.put("/v1/memory/{key}")
async def update_memory(key: str, body: MemoryUpdateIn, request: Request,
                        identity: Identity = Depends(current_identity)):
    try:
        return await request.app.state.rt.memory.update(identity, key, body.value, body.expected_version)
    except MemoryNotFound:
        raise api_error(404, "memory_not_found", "memory fact not found")
    except MemoryConflict as exc:
        raise api_error(409, "version_conflict", str(exc))


@app.delete("/v1/memory/{key}")
async def delete_memory(key: str, request: Request, identity: Identity = Depends(current_identity)):
    try:
        return await request.app.state.rt.memory.delete(identity, key)
    except MemoryNotFound:
        raise api_error(404, "memory_not_found", "memory fact not found")


class FaultIn(BaseModel):
    namespace: str
    fault_type: str
    count: int = Field(default=1, ge=0, le=1000)
    params: dict = Field(default_factory=dict)


@app.post("/test/faults", dependencies=[Depends(require_test_admin)])
async def set_fault(body: FaultIn):
    try:
        faults.set(body.namespace, body.fault_type, body.count, body.params)
    except ValueError as exc:
        raise api_error(400, "bad_fault", str(exc))
    return {"ok": True}


@app.post("/test/restart", dependencies=[Depends(require_test_admin)])
async def restart():
    asyncio.get_running_loop().call_later(0.2, os._exit, 0)
    return {"restarting": True}


@app.post("/admin/reindex-memory", dependencies=[Depends(require_admin)])
async def reindex_memory(request: Request, namespace: str | None = None):
    return await request.app.state.rt.memory.reindex(namespace)


@app.get("/admin/stats", dependencies=[Depends(require_admin)])
async def stats(request: Request, namespace_prefix: str = "", since_minutes: int = 1440):
    rows = await request.app.state.rt.pool.fetch(
        "SELECT state, state_reason, config_version, metrics FROM requests "
        "WHERE namespace LIKE $1 AND created_at > now() - make_interval(mins => $2)",
        namespace_prefix + "%", since_minutes)
    return summarize_requests([dict(r) for r in rows])
