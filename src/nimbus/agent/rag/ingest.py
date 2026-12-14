import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import asyncpg
from qdrant_client import models

from nimbus.agent.rag.chunker import chunk_text
from nimbus.agent.rag.store import VectorStore, chunk_point_id, match


@dataclass(frozen=True)
class Document:
    document_id: str
    version: int
    title: str
    text: str
    scope: str
    tenant_id: str | None
    status: str
    source_kind: str

    @property
    def content_hash(self) -> str:
        body = json.dumps([self.title, self.text, self.scope, self.tenant_id, self.source_kind], ensure_ascii=False)
        return hashlib.sha256(body.encode()).hexdigest()


def read_documents(path: Path) -> list[Document]:
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = json.loads(line)
            docs.append(Document(**{k: raw[k] for k in Document.__dataclass_fields__}))
    return docs


def index_params(embedding_model: str, chunking: dict) -> str:
    body = json.dumps({"embedding": embedding_model, "chunking": chunking}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:12]


def embed_input(title: str, text: str) -> str:
    return f"{title}. {text}"


class Ingestor:
    def __init__(self, pool: asyncpg.Pool, store: VectorStore, embedder, embedding_model: str, chunking: dict):
        self.pool = pool
        self.store = store
        self.embedder = embedder
        self.params = index_params(embedding_model, chunking)
        self.chunking = chunking

    async def ingest(self, docs: list[Document], corpus: str = "main") -> dict:
        report = {"inserted": [], "unchanged": [], "status_updated": [], "conflicts": [], "activated": [],
                  "deactivated": [], "reindexed_points": 0}
        await self.store.ensure_collections()
        async with self.pool.acquire() as conn:
            for doc in docs:
                row = await conn.fetchrow(
                    "SELECT content_hash, status FROM kb_documents WHERE corpus=$1 AND document_id=$2 AND version=$3",
                    corpus, doc.document_id, doc.version)
                key = f"{doc.document_id}@v{doc.version}"
                if row is None:
                    await self._insert(conn, doc, corpus)
                    report["inserted"].append(key)
                elif row["content_hash"] != doc.content_hash:
                    report["conflicts"].append(key)
                else:
                    if row["status"] != doc.status and not (row["status"] == "superseded" and doc.status == "current"):
                        await conn.execute(
                            "UPDATE kb_documents SET status=$4 WHERE corpus=$1 AND document_id=$2 AND version=$3",
                            corpus, doc.document_id, doc.version, doc.status)
                        report["status_updated"].append(key)
                    else:
                        report["unchanged"].append(key)
            report["activated"], report["deactivated"] = await self._activate(conn, corpus)
        report["reindexed_points"] = await self.sync_index(corpus)
        async with self.pool.acquire() as conn:
            for key in report["activated"] + report["deactivated"]:
                document_id, version = key.rsplit("@v", 1)
                await self._sync_payload(conn, corpus, document_id, int(version))
        report["index_version"] = await self.refresh_index_version(corpus)
        return report

    async def _insert(self, conn: asyncpg.Connection, doc: Document, corpus: str) -> None:
        chunks = chunk_text(doc.text, self.chunking["max_chars"], self.chunking["overlap_sentences"])
        async with conn.transaction():
            await conn.execute(
                "INSERT INTO kb_documents(corpus, document_id, version, title, text, scope, tenant_id, status, "
                "source_kind, content_hash, active) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,false)",
                corpus, doc.document_id, doc.version, doc.title, doc.text, doc.scope, doc.tenant_id, doc.status,
                doc.source_kind, doc.content_hash)
            for ch in chunks:
                await conn.execute(
                    "INSERT INTO kb_chunks(chunk_id, point_id, corpus, document_id, version, chunk_no, text, "
                    "char_start, char_end, active, index_params) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,false,$10)",
                    f"{doc.document_id}@v{doc.version}#{ch.chunk_no}",
                    chunk_point_id(corpus, doc.document_id, doc.version, ch.chunk_no),
                    corpus, doc.document_id, doc.version, ch.chunk_no, ch.text, ch.start, ch.end, self.params)

    async def _activate(self, conn: asyncpg.Connection, corpus: str) -> tuple[list[str], list[str]]:
        """The highest current version of each document is active; older current versions become superseded."""
        rows = await conn.fetch(
            "SELECT document_id, version, status, active FROM kb_documents WHERE corpus=$1", corpus)
        winners: dict[str, int] = {}
        for r in rows:
            if r["status"] == "current":
                winners[r["document_id"]] = max(winners.get(r["document_id"], 0), r["version"])
        activated, deactivated = [], []
        async with conn.transaction():
            for r in rows:
                should = winners.get(r["document_id"]) == r["version"]
                if r["status"] == "current" and not should:
                    await conn.execute(
                        "UPDATE kb_documents SET status='superseded' WHERE corpus=$1 AND document_id=$2 AND version=$3",
                        corpus, r["document_id"], r["version"])
                if should == r["active"]:
                    continue
                if not should:
                    await conn.execute(
                        "UPDATE kb_documents SET active=false WHERE corpus=$1 AND document_id=$2 AND version=$3",
                        corpus, r["document_id"], r["version"])
                    deactivated.append(f"{r['document_id']}@v{r['version']}")
            for r in rows:
                should = winners.get(r["document_id"]) == r["version"]
                if should and not r["active"]:
                    await conn.execute(
                        "UPDATE kb_documents SET active=true WHERE corpus=$1 AND document_id=$2 AND version=$3",
                        corpus, r["document_id"], r["version"])
                    activated.append(f"{r['document_id']}@v{r['version']}")
            await conn.execute(
                "UPDATE kb_chunks c SET active = d.active FROM kb_documents d WHERE c.corpus=$1 AND d.corpus=c.corpus "
                "AND d.document_id=c.document_id AND d.version=c.version AND c.active IS DISTINCT FROM d.active",
                corpus)
        return activated, deactivated

    async def _sync_payload(self, conn: asyncpg.Connection, corpus: str, document_id: str, version: int) -> None:
        doc = await conn.fetchrow(
            "SELECT status, active FROM kb_documents WHERE corpus=$1 AND document_id=$2 AND version=$3",
            corpus, document_id, version)
        ids = [str(r["point_id"]) for r in await conn.fetch(
            "SELECT point_id FROM kb_chunks WHERE corpus=$1 AND document_id=$2 AND version=$3",
            corpus, document_id, version)]
        await self.store.set_payload(self.store.kb, ids, {"status": doc["status"], "active": doc["active"]})

    async def sync_index(self, corpus: str, force: bool = False) -> int:
        rows = await self.pool.fetch(
            "SELECT c.*, d.title, d.scope, d.tenant_id, d.status, d.source_kind, d.active AS doc_active "
            "FROM kb_chunks c JOIN kb_documents d USING (corpus, document_id, version) WHERE c.corpus=$1", corpus)
        indexed = await self.store.count(self.store.kb, models.Filter(must=[
            match("corpus", corpus), match("index_params", self.params)]))
        if not force and indexed == len(rows):
            return 0
        if force or indexed:
            await self.store.client.delete(self.store.kb, points_selector=models.FilterSelector(
                filter=models.Filter(must=[match("corpus", corpus)])), wait=True)
        batch = 32
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            vectors = await self.embedder.embed([embed_input(r["title"], r["text"]) for r in part])
            await self.store.upsert(self.store.kb, [
                (str(r["point_id"]), vec, {
                    "chunk_id": r["chunk_id"], "corpus": corpus, "document_id": r["document_id"],
                    "version": r["version"], "chunk_no": r["chunk_no"], "title": r["title"], "text": r["text"],
                    "scope": r["scope"], "tenant_id": r["tenant_id"], "status": r["status"],
                    "active": r["doc_active"], "source_kind": r["source_kind"], "index_params": self.params,
                }) for r, vec in zip(part, vectors)])
        await self.pool.execute(
            "UPDATE kb_chunks SET index_params=$2 WHERE corpus=$1", corpus, self.params)
        return len(rows)

    async def refresh_index_version(self, corpus: str) -> str:
        rows = await self.pool.fetch(
            "SELECT document_id, version, content_hash, status, active FROM kb_documents WHERE corpus=$1 "
            "ORDER BY document_id, version", corpus)
        body = json.dumps({"params": self.params, "docs": [dict(r) for r in rows]}, sort_keys=True, default=str)
        version = f"idx-{hashlib.sha256(body.encode()).hexdigest()[:12]}"
        await self.pool.execute(
            "INSERT INTO kb_index_state(corpus, index_version) VALUES ($1,$2) "
            "ON CONFLICT (corpus) DO UPDATE SET index_version=EXCLUDED.index_version, updated_at=now()",
            corpus, version)
        return version
