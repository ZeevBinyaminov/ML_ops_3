import time
from dataclasses import dataclass, field

import asyncpg

from nimbus.agent.faults import faults
from nimbus.agent.identity import Identity
from nimbus.agent.rag import guard
from nimbus.agent.rag.bm25 import BM25
from nimbus.agent.rag.store import VectorStore, VectorStoreUnavailable, describe_kb_filter, kb_access_filter


@dataclass
class Hit:
    chunk_id: str
    document_id: str
    version: int
    title: str
    text: str
    scope: str
    source_kind: str
    dense_score: float | None = None
    bm25_score: float | None = None
    fused_score: float | None = None
    guard: dict = field(default_factory=dict)

    @property
    def ref(self) -> str:
        return f"{self.document_id}@v{self.version}"

    def brief(self) -> dict:
        return {"chunk_id": self.chunk_id, "document_id": self.document_id, "version": self.version,
                "dense": _round(self.dense_score), "bm25": _round(self.bm25_score), "fused": _round(self.fused_score)}


def _round(v):
    return None if v is None else round(v, 4)


@dataclass
class RetrievalResult:
    query: str
    mode: str
    backend: str
    filters: dict
    index_version: str | None
    candidates: list[dict]
    selected: list[Hit]
    dropped: list[dict]
    duration_ms: float
    error: str | None = None

    def record(self) -> dict:
        return {
            "query": self.query, "mode": self.mode, "backend": self.backend, "filters": self.filters,
            "index_version": self.index_version, "candidates": self.candidates,
            "selected": [{**h.brief(), "guard": h.guard} for h in self.selected],
            "dropped": self.dropped, "duration_ms": round(self.duration_ms, 2), "error": self.error,
        }

    def guard_log(self) -> list[dict]:
        return [{"document_id": h.document_id, "version": h.version, **h.guard} for h in self.selected]


def access_allowed(scope: str, tenant_id: str | None, identity: Identity) -> bool:
    if scope == "public":
        return True
    if tenant_id != identity.tenant_id:
        return False
    return scope == "tenant" or (scope == "operator" and identity.role == "operator")


class KnowledgeSearch:
    def __init__(self, pool: asyncpg.Pool, store: VectorStore, embedder, corpus: str = "main"):
        self.pool = pool
        self.store = store
        self.embedder = embedder
        self.corpus = corpus

    async def _registry(self, identity: Identity) -> dict[str, dict]:
        rows = await self.pool.fetch(
            "SELECT c.chunk_id, c.document_id, c.version, c.text, d.title, d.scope, d.tenant_id, d.source_kind "
            "FROM kb_chunks c JOIN kb_documents d USING (corpus, document_id, version) "
            "WHERE c.corpus=$1 AND c.active AND d.active AND d.status='current'", self.corpus)
        return {r["chunk_id"]: dict(r) for r in rows if access_allowed(r["scope"], r["tenant_id"], identity)}

    async def index_version(self) -> str | None:
        return await self.pool.fetchval("SELECT index_version FROM kb_index_state WHERE corpus=$1", self.corpus)

    async def search(self, identity: Identity, query: str, cfg: dict, top_k: int | None = None) -> RetrievalResult:
        started = time.perf_counter()
        mode = cfg["mode"]
        top_k = min(top_k or cfg["top_k"], 8)
        registry = await self._registry(identity)
        dropped: list[dict] = []
        dense: dict[str, float] = {}
        backend = "qdrant"
        error = None
        try:
            if faults.take(identity.namespace, "vector_store_down") is not None:
                raise VectorStoreUnavailable("injected: vector store unavailable")
            vector = (await self.embedder.embed([query]))[0]
            points = await self.store.search(
                self.store.kb, vector, kb_access_filter(self.corpus, identity.tenant_id, identity.role),
                cfg["candidate_pool"])
            for p in points:
                chunk_id = p.payload.get("chunk_id")
                if chunk_id in registry:
                    dense[chunk_id] = float(p.score)
                else:
                    dropped.append({"chunk_id": chunk_id, "reason": "not_active_or_not_allowed_in_registry",
                                    "dense": _round(p.score)})
        except VectorStoreUnavailable as exc:
            backend = "postgres_lexical"
            error = str(exc)

        lexical: dict[str, float] = {}
        if mode == "hybrid" or backend != "qdrant":
            ids = list(registry)
            scores = BM25([f"{registry[i]['title']} {registry[i]['text']}" for i in ids]).scores(query)
            lexical = {i: s for i, s in zip(ids, scores) if s > 0}

        fused: dict[str, float] = {}
        if backend != "qdrant":
            fused = dict(lexical)
        elif mode == "hybrid":
            k = cfg["rrf_k"]
            for ranking in (dense, lexical):
                for rank, cid in enumerate(sorted(ranking, key=ranking.get, reverse=True), start=1):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
        else:
            fused = dict(dense)

        candidates, kept = [], []
        for cid in sorted(fused, key=fused.get, reverse=True):
            d, b = dense.get(cid), lexical.get(cid)
            passes = (d is not None and d >= cfg["min_dense_score"]) or (
                (mode == "hybrid" or backend != "qdrant") and b is not None and b >= cfg["bm25_min_score"])
            candidates.append({"chunk_id": cid, "dense": _round(d), "bm25": _round(b), "fused": _round(fused[cid]),
                               "passed_threshold": passes})
            if passes:
                kept.append(cid)
            else:
                dropped.append({"chunk_id": cid, "reason": "below_threshold"})

        selected = []
        for cid in kept[:top_k]:
            r = registry[cid]
            hit = Hit(chunk_id=cid, document_id=r["document_id"], version=r["version"], title=r["title"],
                      text=r["text"], scope=r["scope"], source_kind=r["source_kind"], dense_score=dense.get(cid),
                      bm25_score=lexical.get(cid), fused_score=fused.get(cid))
            hit.guard = guard.inspect(f"{r['title']} {r['text']}", r["source_kind"])
            selected.append(hit)

        return RetrievalResult(
            query=query, mode=mode, backend=backend,
            filters={**describe_kb_filter(self.corpus, identity.tenant_id, identity.role),
                     "min_dense_score": cfg["min_dense_score"], "top_k": top_k},
            index_version=await self.index_version(), candidates=candidates, selected=selected, dropped=dropped,
            duration_ms=(time.perf_counter() - started) * 1000, error=error)
