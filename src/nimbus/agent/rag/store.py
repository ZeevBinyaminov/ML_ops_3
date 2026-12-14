import uuid

from qdrant_client import AsyncQdrantClient, models

from nimbus.common.settings import env

POINT_NAMESPACE = uuid.UUID("6f1c2a52-3b0e-4c55-9d2c-2f8a7e0b4d11")


def chunk_point_id(corpus: str, document_id: str, version: int, chunk_no: int) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{corpus}/{document_id}@v{version}#{chunk_no}"))


class VectorStoreUnavailable(Exception):
    pass


class VectorStore:
    def __init__(self, url: str | None = None, prefix: str | None = None, dim: int = 384):
        self.url = url or env("QDRANT_URL", "http://localhost:6333")
        self.prefix = prefix if prefix is not None else env("QDRANT_PREFIX", "")
        self.dim = dim
        self.client = AsyncQdrantClient(url=self.url, timeout=5)
        self.kb = f"{self.prefix}kb_chunks"
        self.memory = f"{self.prefix}user_memory"

    async def close(self) -> None:
        await self.client.close()

    async def ping(self) -> bool:
        try:
            await self.client.get_collections()
            return True
        except Exception:
            return False

    async def ensure_collections(self) -> None:
        indexes = {
            self.kb: ["corpus", "document_id", "scope", "tenant_id", "status", "active"],
            self.memory: ["namespace", "owner_user_id", "memory_id"],
        }
        for name, fields in indexes.items():
            if not await self.client.collection_exists(name):
                await self.client.create_collection(
                    name, vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE))
                for field in fields:
                    schema = models.PayloadSchemaType.BOOL if field == "active" else models.PayloadSchemaType.KEYWORD
                    await self.client.create_payload_index(name, field, field_schema=schema)

    async def recreate(self, name: str) -> None:
        if await self.client.collection_exists(name):
            await self.client.delete_collection(name)
        await self.ensure_collections()

    async def upsert(self, collection: str, points: list[tuple[str, list[float], dict]]) -> None:
        if not points:
            return
        await self.client.upsert(
            collection,
            points=[models.PointStruct(id=pid, vector=vec, payload=payload) for pid, vec, payload in points],
            wait=True,
        )

    async def set_payload(self, collection: str, point_ids: list[str], payload: dict) -> None:
        if point_ids:
            await self.client.set_payload(collection, payload=payload, points=point_ids, wait=True)

    async def delete(self, collection: str, point_ids: list[str]) -> None:
        if point_ids:
            await self.client.delete(collection, points_selector=models.PointIdsList(points=point_ids), wait=True)

    async def count(self, collection: str, flt: models.Filter | None = None) -> int:
        result = await self.client.count(collection, count_filter=flt, exact=True)
        return result.count

    async def search(self, collection: str, vector: list[float], flt: models.Filter, limit: int):
        try:
            response = await self.client.query_points(
                collection, query=vector, query_filter=flt, limit=limit, with_payload=True)
        except Exception as exc:
            raise VectorStoreUnavailable(str(exc)) from exc
        return response.points


def match(key: str, value) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def kb_access_filter(corpus: str, tenant_id: str, role: str) -> models.Filter:
    allowed = [
        models.Filter(must=[match("scope", "public")]),
        models.Filter(must=[match("scope", "tenant"), match("tenant_id", tenant_id)]),
    ]
    if role == "operator":
        allowed.append(models.Filter(must=[match("scope", "operator"), match("tenant_id", tenant_id)]))
    return models.Filter(
        must=[match("corpus", corpus), match("active", True), match("status", "current")],
        should=allowed,
    )


def describe_kb_filter(corpus: str, tenant_id: str, role: str) -> dict:
    scopes = ["public", f"tenant:{tenant_id}"] + ([f"operator:{tenant_id}"] if role == "operator" else [])
    return {"corpus": corpus, "status": "current", "active": True, "allowed_scopes": scopes}
