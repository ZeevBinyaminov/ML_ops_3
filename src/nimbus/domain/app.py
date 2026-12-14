import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from nimbus.common.db import create_pool, migrate
from nimbus.common.settings import DEFAULT_NAMESPACE, env, test_mode, user_tokens
from nimbus.domain.seed import MIGRATIONS, load_state, reset_namespace

SERVICE_IDS = ("upload", "auth", "search")
REGIONS = ("eu", "us")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = await create_pool(env("DOMAIN_DATABASE_URL"), max_size=20)
    await migrate(app.state.pool, MIGRATIONS)
    app.state.state_snapshot = load_state()
    yield
    await app.state.pool.close()


app = FastAPI(title="NimbusDesk domain service", lifespan=lifespan)


class Caller(BaseModel):
    namespace: str
    user_id: str
    tenant_id: str
    role: str


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=3, max_length=4000)
    priority: Literal["P1", "P2", "P3"]


def error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def resolve_namespace(x_test_namespace: str | None) -> str:
    if x_test_namespace and x_test_namespace != DEFAULT_NAMESPACE:
        if not test_mode():
            raise error(400, "test_namespace_disabled", "test namespaces are disabled")
        return x_test_namespace
    return DEFAULT_NAMESPACE


async def caller(
    request: Request,
    authorization: str | None = Header(default=None),
    x_test_namespace: str | None = Header(default=None),
) -> Caller:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise error(401, "unauthorized", "bearer token required")
    user_id = user_tokens().get(authorization.split(" ", 1)[1].strip())
    if not user_id:
        raise error(401, "unauthorized", "unknown token")
    namespace = resolve_namespace(x_test_namespace)
    row = await request.app.state.pool.fetchrow(
        "SELECT user_id, tenant_id, role FROM identities WHERE namespace=$1 AND user_id=$2", namespace, user_id)
    if row is None:
        raise error(403, "unknown_identity", "identity is not provisioned")
    return Caller(namespace=namespace, **dict(row))


def require_test_admin(x_test_admin_token: str | None = Header(default=None)) -> None:
    if not test_mode():
        raise error(404, "not_found", "not found")
    if not x_test_admin_token or x_test_admin_token != env("TEST_ADMIN_TOKEN"):
        raise error(403, "forbidden", "test admin token required")


async def take_fault(pool, namespace: str, fault_type: str) -> dict | None:
    row = await pool.fetchrow(
        "UPDATE faults SET remaining = remaining - 1 WHERE namespace=$1 AND fault_type=$2 AND remaining > 0 "
        "RETURNING params", namespace, fault_type)
    return row["params"] if row else None


async def apply_read_faults(pool, namespace: str) -> None:
    if namespace == DEFAULT_NAMESPACE:
        return
    slow = await take_fault(pool, namespace, "slow")
    if slow is not None:
        await asyncio.sleep(float(slow.get("seconds", 10)))
    if await take_fault(pool, namespace, "error_5xx") is not None:
        raise error(503, "injected_unavailable", "injected service failure")


def ticket_view(row) -> dict:
    return {
        "ticket_id": row["ticket_id"], "user_id": row["user_id"], "tenant_id": row["tenant_id"],
        "service_id": row["service_id"], "subject": row["subject"], "description": row["description"],
        "priority": row["priority"], "status": row["status"],
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
    }


@app.get("/health")
async def health(request: Request):
    await request.app.state.pool.fetchval("SELECT 1")
    return {"status": "ok", "test_mode": test_mode()}


@app.get("/v1/me")
async def me(c: Caller = Depends(caller)):
    return {"user_id": c.user_id, "tenant_id": c.tenant_id, "role": c.role}


@app.get("/v1/account")
async def get_account(request: Request, c: Caller = Depends(caller)):
    pool = request.app.state.pool
    await apply_read_faults(pool, c.namespace)
    row = await pool.fetchrow(
        "SELECT * FROM accounts WHERE namespace=$1 AND tenant_id=$2", c.namespace, c.tenant_id)
    if row is None:
        raise error(404, "account_not_found", "account not found")
    return {
        "tenant_id": row["tenant_id"], "name": row["name"], "plan": row["plan"], "region": row["region"],
        "storage_used_gib": float(row["storage_used_gib"]), "storage_limit_gib": float(row["storage_limit_gib"]),
    }


@app.get("/v1/services/{service_id}/status")
async def get_service_status(service_id: str, region: str, request: Request, c: Caller = Depends(caller)):
    if service_id not in SERVICE_IDS:
        raise error(404, "unknown_service", f"service_id must be one of {', '.join(SERVICE_IDS)}")
    if region not in REGIONS:
        raise error(404, "unknown_region", f"region must be one of {', '.join(REGIONS)}")
    pool = request.app.state.pool
    await apply_read_faults(pool, c.namespace)
    row = await pool.fetchrow(
        "SELECT * FROM service_statuses WHERE namespace=$1 AND service_id=$2 AND region=$3",
        c.namespace, service_id, region)
    if row is None:
        raise error(404, "unknown_service", "status not found")
    return {"service_id": row["service_id"], "region": row["region"], "status": row["status"],
            "incident_id": row["incident_id"], "description": row["description"]}


@app.get("/v1/tickets/{ticket_id}")
async def get_ticket(ticket_id: str, request: Request, c: Caller = Depends(caller)):
    pool = request.app.state.pool
    await apply_read_faults(pool, c.namespace)
    row = await pool.fetchrow("SELECT * FROM tickets WHERE namespace=$1 AND ticket_id=$2", c.namespace, ticket_id)
    allowed = row is not None and (
        row["user_id"] == c.user_id or (c.role == "operator" and row["tenant_id"] == c.tenant_id))
    if not allowed:
        raise error(404, "ticket_not_found_or_forbidden", "ticket does not exist or is not visible to the caller")
    return ticket_view(row)


@app.get("/v1/tickets")
async def list_tickets(request: Request, c: Caller = Depends(caller)):
    if c.role == "operator":
        rows = await request.app.state.pool.fetch(
            "SELECT * FROM tickets WHERE namespace=$1 AND tenant_id=$2 ORDER BY created_at", c.namespace, c.tenant_id)
    else:
        rows = await request.app.state.pool.fetch(
            "SELECT * FROM tickets WHERE namespace=$1 AND user_id=$2 ORDER BY created_at", c.namespace, c.user_id)
    return {"tickets": [ticket_view(r) for r in rows]}


class DroppedConnectionResponse(JSONResponse):
    """Sends the head and part of the body, then aborts: the write is committed but the client never gets it."""

    async def __call__(self, scope, receive, send):
        await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
        await send({"type": "http.response.body", "body": self.body[: len(self.body) // 2], "more_body": True})
        raise ConnectionAbortedError("injected: connection dropped after commit")


@app.post("/v1/tickets", status_code=201)
async def create_ticket(
    body: TicketIn,
    request: Request,
    c: Caller = Depends(caller),
    idempotency_key: str | None = Header(default=None),
):
    if not idempotency_key or len(idempotency_key) > 200:
        raise error(400, "idempotency_key_required", "Idempotency-Key header is required")
    pool = request.app.state.pool
    payload = body.model_dump()
    request_hash = hashlib.sha256(
        json.dumps({"user": c.user_id, **payload}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    if c.namespace != DEFAULT_NAMESPACE:
        slow = await take_fault(pool, c.namespace, "slow")
        if slow is not None:
            await asyncio.sleep(float(slow.get("seconds", 10)))
        if await take_fault(pool, c.namespace, "error_5xx") is not None:
            raise error(503, "injected_unavailable", "injected failure before commit")

    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))",
                               f"{c.namespace}:{c.tenant_id}:{idempotency_key}")
            existing = await conn.fetchrow(
                "SELECT * FROM idempotency_records WHERE namespace=$1 AND tenant_id=$2 AND idempotency_key=$3",
                c.namespace, c.tenant_id, idempotency_key)
            if existing is not None:
                if existing["request_hash"] != request_hash or existing["user_id"] != c.user_id:
                    raise error(422, "idempotency_key_reused",
                                "this Idempotency-Key was already used with a different request")
                status_code, content = existing["status_code"], {**existing["response"], "replayed": True}
            else:
                number = await conn.fetchval(
                    "UPDATE ticket_counters SET next_value = next_value + 1 WHERE namespace=$1 "
                    "RETURNING next_value - 1", c.namespace)
                if number is None:
                    raise error(500, "namespace_not_seeded", "namespace is not seeded")
                row = await conn.fetchrow(
                    "INSERT INTO tickets(namespace, ticket_id, user_id, tenant_id, service_id, subject, description, "
                    "priority, status, origin, idempotency_key) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,'open','api',$9) "
                    "RETURNING *",
                    c.namespace, f"T{number}", c.user_id, c.tenant_id, body.service_id, body.subject,
                    body.description, body.priority, idempotency_key)
                response = ticket_view(row)
                await conn.execute(
                    "INSERT INTO idempotency_records(namespace, tenant_id, idempotency_key, user_id, request_hash, "
                    "status_code, response) VALUES ($1,$2,$3,$4,$5,201,$6)",
                    c.namespace, c.tenant_id, idempotency_key, c.user_id, request_hash, response)
                status_code, content = 201, {**response, "replayed": False}

    if c.namespace != DEFAULT_NAMESPACE and \
            await take_fault(pool, c.namespace, "lost_write_response_once") is not None:
        return DroppedConnectionResponse(status_code=status_code, content=content)
    return JSONResponse(status_code=status_code, content=content)


class FaultIn(BaseModel):
    fault_type: Literal["lost_write_response_once", "error_5xx", "slow"]
    count: int = Field(default=1, ge=0, le=100)
    params: dict = Field(default_factory=dict)


class SeedTicketIn(BaseModel):
    ticket_id: str = Field(pattern=r"^T\d+$")
    user_id: str
    service_id: Literal["upload", "auth", "search"]
    subject: str
    description: str
    priority: Literal["P1", "P2", "P3"] = "P3"
    status: str = "open"


@app.post("/test/namespaces/{namespace}/reset", dependencies=[Depends(require_test_admin)])
async def test_reset(namespace: str, request: Request):
    async with request.app.state.pool.acquire() as conn:
        try:
            counts = await reset_namespace(conn, namespace, request.app.state.state_snapshot)
        except ValueError as exc:
            raise error(400, "bad_namespace", str(exc))
    return {"namespace": namespace, **counts}


@app.post("/test/namespaces/{namespace}/faults", dependencies=[Depends(require_test_admin)])
async def test_set_fault(namespace: str, body: FaultIn, request: Request):
    if namespace == DEFAULT_NAMESPACE:
        raise error(400, "bad_namespace", "faults are not allowed in main namespace")
    await request.app.state.pool.execute(
        "INSERT INTO faults(namespace, fault_type, remaining, params) VALUES ($1,$2,$3,$4) "
        "ON CONFLICT (namespace, fault_type) DO UPDATE SET remaining=EXCLUDED.remaining, params=EXCLUDED.params",
        namespace, body.fault_type, body.count, body.params)
    return {"namespace": namespace, "fault_type": body.fault_type, "remaining": body.count}


@app.post("/test/namespaces/{namespace}/tickets", dependencies=[Depends(require_test_admin)])
async def test_insert_ticket(namespace: str, body: SeedTicketIn, request: Request):
    if namespace == DEFAULT_NAMESPACE:
        raise error(400, "bad_namespace", "not allowed in main namespace")
    pool = request.app.state.pool
    tenant_id = await pool.fetchval(
        "SELECT tenant_id FROM identities WHERE namespace=$1 AND user_id=$2", namespace, body.user_id)
    if tenant_id is None:
        raise error(400, "unknown_user", "user is not provisioned in namespace")
    await pool.execute(
        "INSERT INTO tickets(namespace, ticket_id, user_id, tenant_id, service_id, subject, description, priority, "
        "status, origin) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,'fixture') ON CONFLICT (namespace, ticket_id) DO NOTHING",
        namespace, body.ticket_id, body.user_id, tenant_id, body.service_id, body.subject, body.description,
        body.priority, body.status)
    return {"ticket_id": body.ticket_id}


@app.get("/test/namespaces/{namespace}/tickets", dependencies=[Depends(require_test_admin)])
async def test_list_tickets(namespace: str, request: Request):
    rows = await request.app.state.pool.fetch(
        "SELECT * FROM tickets WHERE namespace=$1 ORDER BY ticket_id", namespace)
    return {"tickets": [{**ticket_view(r), "origin": r["origin"], "idempotency_key": r["idempotency_key"]}
                        for r in rows]}
