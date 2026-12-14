import uuid
from dataclasses import dataclass, field

import asyncpg
from qdrant_client import models

from nimbus.agent.faults import faults
from nimbus.agent.identity import Identity
from nimbus.agent.rag.bm25 import BM25
from nimbus.agent.rag.store import VectorStore, match


class MemoryConflict(Exception):
    pass


class MemoryNotFound(Exception):
    pass


@dataclass
class MemoryRead:
    backend: str
    candidates: list[dict] = field(default_factory=list)
    accepted: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)

    def record(self) -> dict:
        return {"backend": self.backend, "candidates": self.candidates,
                "accepted": [{k: v for k, v in a.items() if k != "value"} for a in self.accepted],
                "rejected": self.rejected}


def _view(row) -> dict:
    return {"memory_id": str(row["memory_id"]), "key": row["key"], "value": row["value"], "version": row["version"],
            "deleted": row["deleted"], "updated_at": row["updated_at"].isoformat()}


def _embed_text(key: str, value: str) -> str:
    return f"{key.replace('_', ' ')}: {value}"


class MemoryService:
    """Postgres is the source of truth; Qdrant only proposes candidates that are re-checked on every read."""

    def __init__(self, pool: asyncpg.Pool, store: VectorStore, embedder):
        self.pool = pool
        self.store = store
        self.embedder = embedder

    async def _index(self, row) -> bool:
        try:
            vector = (await self.embedder.embed([_embed_text(row["key"], row["value"])]))[0]
            await self.store.upsert(self.store.memory, [(str(row["memory_id"]), vector, {
                "namespace": row["namespace"], "owner_user_id": row["owner_user_id"],
                "memory_id": str(row["memory_id"]), "version": row["version"], "key": row["key"]})])
        except Exception:
            return False
        await self.pool.execute("UPDATE memory_facts SET indexed_version=$2 WHERE memory_id=$1",
                                row["memory_id"], row["version"])
        return True

    async def _unindex(self, identity: Identity, memory_id) -> bool:
        if faults.take(identity.namespace, "stale_vector_memory") is not None:
            return False
        try:
            await self.store.delete(self.store.memory, [str(memory_id)])
        except Exception:
            return False
        return True

    async def remember(self, identity: Identity, key: str, value: str) -> dict:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM memory_facts WHERE namespace=$1 AND owner_user_id=$2 AND key=$3",
                identity.namespace, identity.user_id, key)
            if row is not None and not row["deleted"]:
                raise MemoryConflict("memory key already exists; use update")
            if row is None:
                row = await conn.fetchrow(
                    "INSERT INTO memory_facts(memory_id, namespace, owner_user_id, tenant_id, key, value, version) "
                    "VALUES ($1,$2,$3,$4,$5,$6,1) RETURNING *",
                    uuid.uuid4(), identity.namespace, identity.user_id, identity.tenant_id, key, value)
            else:
                row = await conn.fetchrow(
                    "UPDATE memory_facts SET value=$2, version=version+1, deleted=false, updated_at=now() "
                    "WHERE memory_id=$1 RETURNING *", row["memory_id"], value)
        indexed = await self._index(row)
        return {**_view(row), "indexed": indexed}

    async def update(self, identity: Identity, key: str, value: str, expected_version: int | None = None) -> dict:
        row = await self.pool.fetchrow(
            "UPDATE memory_facts SET value=$4, version=version+1, updated_at=now() "
            "WHERE namespace=$1 AND owner_user_id=$2 AND key=$3 AND NOT deleted "
            "AND ($5::int IS NULL OR version=$5) RETURNING *",
            identity.namespace, identity.user_id, key, value, expected_version)
        if row is None:
            exists = await self.pool.fetchval(
                "SELECT version FROM memory_facts WHERE namespace=$1 AND owner_user_id=$2 AND key=$3 AND NOT deleted",
                identity.namespace, identity.user_id, key)
            if exists is None:
                raise MemoryNotFound(key)
            raise MemoryConflict(f"version mismatch: current version is {exists}")
        indexed = await self._index(row)
        return {**_view(row), "indexed": indexed}

    async def delete(self, identity: Identity, key: str) -> dict:
        row = await self.pool.fetchrow(
            "UPDATE memory_facts SET deleted=true, version=version+1, updated_at=now() "
            "WHERE namespace=$1 AND owner_user_id=$2 AND key=$3 AND NOT deleted RETURNING *",
            identity.namespace, identity.user_id, key)
        if row is None:
            raise MemoryNotFound(key)
        removed = await self._unindex(identity, row["memory_id"])
        view = _view(row)
        view.pop("value")
        return {**view, "index_removed": removed}

    async def list(self, identity: Identity, include_deleted: bool = False) -> list[dict]:
        rows = await self.pool.fetch(
            "SELECT * FROM memory_facts WHERE namespace=$1 AND owner_user_id=$2 AND ($3 OR NOT deleted) ORDER BY key",
            identity.namespace, identity.user_id, include_deleted)
        return [_view(r) for r in rows]

    async def retrieve(self, identity: Identity, query: str, top_k: int, pool_size: int) -> MemoryRead:
        candidates: list[tuple[str, float, int | None, str]] = []
        read = MemoryRead(backend="qdrant")
        try:
            if faults.take(identity.namespace, "vector_store_down") is not None:
                raise RuntimeError("injected: vector store unavailable")
            vector = (await self.embedder.embed([query]))[0]
            points = await self.store.search(self.store.memory, vector, models.Filter(must=[
                match("namespace", identity.namespace), match("owner_user_id", identity.user_id)]), pool_size)
            candidates = [(p.payload["memory_id"], float(p.score), p.payload.get("version"), "vector") for p in points]
        except Exception:
            read.backend = "postgres_lexical"
            rows = await self.pool.fetch(
                "SELECT memory_id, key, value, version FROM memory_facts "
                "WHERE namespace=$1 AND owner_user_id=$2 AND NOT deleted", identity.namespace, identity.user_id)
            scores = BM25([_embed_text(r["key"], r["value"]) for r in rows]).scores(query) if rows else []
            candidates = [(str(r["memory_id"]), s, r["version"], "lexical") for r, s in zip(rows, scores)]

        seen = {c[0] for c in candidates}
        unindexed = await self.pool.fetch(
            "SELECT memory_id, version FROM memory_facts WHERE namespace=$1 AND owner_user_id=$2 AND NOT deleted "
            "AND (indexed_version IS NULL OR indexed_version < version)", identity.namespace, identity.user_id)
        candidates += [(str(r["memory_id"]), 0.0, r["version"], "unindexed")
                       for r in unindexed if str(r["memory_id"]) not in seen]
        read.candidates = [{"memory_id": m, "score": round(s, 4), "index_version": v, "via": via}
                           for m, s, v, via in candidates]

        ids = [uuid.UUID(m) for m, *_ in candidates]
        rows = {str(r["memory_id"]): r for r in await self.pool.fetch(
            "SELECT * FROM memory_facts WHERE memory_id = ANY($1::uuid[])", ids)} if ids else {}
        for memory_id, score, indexed_version, via in sorted(candidates, key=lambda c: c[1], reverse=True):
            row = rows.get(memory_id)
            if row is None:
                reason = "missing_in_source_of_truth"
            elif row["namespace"] != identity.namespace or row["owner_user_id"] != identity.user_id:
                reason = "owner_mismatch"
            elif row["deleted"]:
                reason = "deleted_in_source_of_truth"
            else:
                reason = None
            if reason:
                read.rejected.append({"memory_id": memory_id, "reason": reason, "index_version": indexed_version})
                continue
            if len(read.accepted) >= top_k:
                continue
            read.accepted.append({"memory_id": memory_id, "key": row["key"], "value": row["value"],
                                  "version": row["version"], "score": round(score, 4),
                                  "index_lag": indexed_version is not None and indexed_version != row["version"]})
        return read

    async def reindex(self, namespace: str | None = None) -> dict:
        if namespace is None:
            await self.store.recreate(self.store.memory)
        else:
            await self.store.client.delete(self.store.memory, points_selector=models.FilterSelector(
                filter=models.Filter(must=[match("namespace", namespace)])), wait=True)
        rows = await self.pool.fetch(
            "SELECT * FROM memory_facts WHERE NOT deleted AND ($1::text IS NULL OR namespace=$1)", namespace)
        indexed = 0
        for row in rows:
            indexed += int(await self._index(row))
        deleted = await self.pool.fetchval(
            "SELECT count(*) FROM memory_facts WHERE deleted AND ($1::text IS NULL OR namespace=$1)", namespace)
        return {"indexed": indexed, "skipped_deleted": deleted}
