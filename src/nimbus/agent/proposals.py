import hashlib
import json
import time
import uuid

import asyncpg

from nimbus.agent.identity import Identity
from nimbus.agent.tools.domain_client import DomainClient, DomainError

FIELDS = ("service_id", "subject", "description", "priority")


def content_hash(fields: dict) -> str:
    body = json.dumps({k: fields[k] for k in FIELDS}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def proposal_view(row) -> dict:
    return {"proposal_id": row["proposal_id"], "conversation_id": row["conversation_id"], "status": row["status"],
            "status_reason": row["status_reason"], "previous_proposal_id": row["previous_proposal_id"],
            "content_hash": row["content_hash"], "ticket_id": row["ticket_id"],
            **{k: row[k] for k in FIELDS}, "created_at": row["created_at"].isoformat()}


class ConfirmError(Exception):
    def __init__(self, status: int, code: str, message: str, extra: dict | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.extra = extra or {}


class ProposalService:
    def __init__(self, pool: asyncpg.Pool, domain: DomainClient, create_retries: int):
        self.pool = pool
        self.domain = domain
        self.create_retries = create_retries

    async def expire_pending(self, namespace: str, conversation_id: str, request_id: str) -> int:
        """A proposal is valid only within the turn that produced it; any new user message invalidates it."""
        result = await self.pool.execute(
            "UPDATE proposals SET status='expired', status_reason=$3, updated_at=now() "
            "WHERE namespace=$1 AND conversation_id=$2 AND status='pending'",
            namespace, conversation_id, f"new message in conversation ({request_id})")
        return int(result.split()[-1])

    async def propose(self, identity: Identity, conversation_id: str, request_id: str, fields: dict) -> dict:
        proposal_id = f"prop-{uuid.uuid4().hex[:12]}"
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                previous = await conn.fetchval(
                    "UPDATE proposals SET status='superseded', status_reason=$4, updated_at=now() "
                    "WHERE namespace=$1 AND conversation_id=$2 AND user_id=$3 AND status='pending' "
                    "RETURNING proposal_id", identity.namespace, conversation_id, identity.user_id,
                    f"replaced by {proposal_id}")
                row = await conn.fetchrow(
                    "INSERT INTO proposals(proposal_id, namespace, conversation_id, user_id, tenant_id, request_id, "
                    "previous_proposal_id, status, service_id, subject, description, priority, content_hash) "
                    "VALUES ($1,$2,$3,$4,$5,$6,$7,'pending',$8,$9,$10,$11,$12) RETURNING *",
                    proposal_id, identity.namespace, conversation_id, identity.user_id, identity.tenant_id,
                    request_id, previous, fields["service_id"], fields["subject"], fields["description"],
                    fields["priority"], content_hash(fields))
        return proposal_view(row)

    async def get(self, identity: Identity, proposal_id: str) -> dict | None:
        row = await self.pool.fetchrow(
            "SELECT * FROM proposals WHERE proposal_id=$1 AND namespace=$2 AND user_id=$3",
            proposal_id, identity.namespace, identity.user_id)
        return proposal_view(row) if row else None

    async def list_for_conversation(self, identity: Identity, conversation_id: str) -> list[dict]:
        rows = await self.pool.fetch(
            "SELECT * FROM proposals WHERE namespace=$1 AND conversation_id=$2 AND user_id=$3 ORDER BY created_at",
            identity.namespace, conversation_id, identity.user_id)
        return [proposal_view(r) for r in rows]

    async def confirm(self, identity: Identity, proposal_id: str, given_hash: str, idempotency_key: str,
                      deadline_s: float = 30.0) -> dict:
        ns, user = identity.namespace, identity.user_id
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))",
                                   f"confirm:{ns}:{user}:{idempotency_key}")
                conf = await conn.fetchrow(
                    "SELECT * FROM confirmations WHERE namespace=$1 AND user_id=$2 AND idempotency_key=$3",
                    ns, user, idempotency_key)
                if conf is not None:
                    if conf["proposal_id"] != proposal_id or conf["content_hash"] != given_hash:
                        raise ConfirmError(422, "idempotency_key_reused",
                                           "idempotency_key was already used for another proposal or content")
                    if conf["status"] == "created":
                        return {**conf["response"], "replayed": True}
                proposal = await conn.fetchrow(
                    "SELECT * FROM proposals WHERE proposal_id=$1 AND namespace=$2 AND user_id=$3 FOR UPDATE",
                    proposal_id, ns, user)
                if proposal is None:
                    raise ConfirmError(404, "proposal_not_found", "proposal not found")
                if proposal["content_hash"] != given_hash:
                    raise ConfirmError(409, "content_mismatch", "confirmed content differs from the proposal")
                if proposal["status"] == "created":
                    return {"status": "already_created", "proposal_id": proposal_id,
                            "ticket_id": proposal["ticket_id"], "replayed": True}
                if proposal["status"] not in ("pending", "confirming", "unknown_outcome"):
                    raise ConfirmError(409, "proposal_not_active",
                                       f"proposal is {proposal['status']}; a new confirmation of the current "
                                       f"proposal is required", {"proposal_status": proposal["status"],
                                                                 "reason": proposal["status_reason"]})
                await conn.execute(
                    "UPDATE proposals SET status='confirming', updated_at=now() WHERE proposal_id=$1", proposal_id)
                await conn.execute(
                    "INSERT INTO confirmations(namespace, user_id, idempotency_key, proposal_id, content_hash, status) "
                    "VALUES ($1,$2,$3,$4,$5,'in_progress') ON CONFLICT (namespace, user_id, idempotency_key) "
                    "DO UPDATE SET status='in_progress', updated_at=now()",
                    ns, user, idempotency_key, proposal_id, given_hash)

        fields = {k: proposal[k] for k in FIELDS}
        started = time.perf_counter()
        try:
            data, meta = await self.domain.create_ticket(
                identity, fields, idempotency_key=f"proposal:{proposal_id}", retries=self.create_retries,
                deadline=time.monotonic() + deadline_s)
        except DomainError as exc:
            outcome = "unknown_outcome" if exc.retryable or exc.code == "deadline_exceeded" else "failed"
            await self._log(identity, proposal_id, fields, "error", exc.code,
                            {"message": exc.message, "attempts": exc.attempts}, started)
            await self._finish(proposal_id, ns, user, idempotency_key,
                               proposal_status="unknown_outcome" if outcome == "unknown_outcome" else "pending",
                               conf_status=outcome, attempts=exc.attempts)
            if outcome == "unknown_outcome":
                raise ConfirmError(503, "unknown_outcome",
                                   "the ticket service did not confirm the write; retry with the same idempotency_key",
                                   {"attempts": exc.attempts})
            raise ConfirmError(502, exc.code, exc.message)

        response = {"status": "created", "proposal_id": proposal_id, "ticket_id": data["ticket_id"],
                    "ticket": {k: data[k] for k in ("ticket_id", "service_id", "subject", "priority", "status")},
                    "domain_replayed": data.get("replayed", False), "domain_attempts": meta["attempts"]}
        await self._log(identity, proposal_id, fields, "ok", None,
                        {"ticket_id": data["ticket_id"], **meta}, started)
        await self._finish(proposal_id, ns, user, idempotency_key, proposal_status="created", conf_status="created",
                           ticket_id=data["ticket_id"], response=response, attempts=meta["attempts"])
        return {**response, "replayed": False}

    async def _finish(self, proposal_id, ns, user, key, proposal_status, conf_status, ticket_id=None, response=None,
                      attempts=0):
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "UPDATE proposals SET status=$2, ticket_id=COALESCE($3, ticket_id), updated_at=now() "
                    "WHERE proposal_id=$1", proposal_id, proposal_status, ticket_id)
                await conn.execute(
                    "UPDATE confirmations SET status=$4, ticket_id=$5, response=$6, attempts=attempts+$7, "
                    "updated_at=now() WHERE namespace=$1 AND user_id=$2 AND idempotency_key=$3",
                    ns, user, key, conf_status, ticket_id, response, attempts)

    async def _log(self, identity, proposal_id, fields, status, error_code, result, started):
        await self.pool.execute(
            "INSERT INTO tool_calls(request_id, proposal_id, namespace, user_id, step, origin, name, arguments, "
            "status, error_code, result, duration_ms) "
            "VALUES (NULL,$1,$2,$3,0,'confirm','create_ticket',$4,$5,$6,$7,$8)",
            proposal_id, identity.namespace, identity.user_id, fields, status, error_code, result,
            (time.perf_counter() - started) * 1000)
