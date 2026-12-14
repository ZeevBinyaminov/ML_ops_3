import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx

from nimbus.agent.config import ROOT, load_config
from nimbus.agent.identity import Identity
from nimbus.agent.memory import MemoryService
from nimbus.agent.rag.embedder import make_embedder
from nimbus.agent.rag.ingest import Ingestor, read_documents
from nimbus.agent.rag.search import KnowledgeSearch
from nimbus.agent.rag.store import VectorStore
from nimbus.common.db import create_pool, migrate
from nimbus.common.settings import DEFAULT_NAMESPACE, env

MIGRATIONS = Path(__file__).parent / "migrations"
DEMO_DIR = ROOT / "data" / "demo"


async def _services():
    cfg = load_config(env("ACTIVE_CONFIG", "baseline"))
    pool = await create_pool(env("APP_DATABASE_URL"))
    await migrate(pool, MIGRATIONS)
    store = VectorStore(dim=cfg["embedding"]["dim"])
    embedder = make_embedder(cfg["embedding"]["model"], cfg["embedding"]["dim"])
    ingestor = Ingestor(pool, store, embedder, cfg["embedding"]["model"], cfg["chunking"])
    return cfg, pool, store, embedder, ingestor


def _short(report: dict) -> dict:
    return {k: (len(v) if isinstance(v, list) and k in ("unchanged", "inserted") else v) for k, v in report.items()}


async def cmd_seed(args) -> int:
    cfg, pool, store, _, ingestor = await _services()
    report = await ingestor.ingest(read_documents(Path(args.file)), corpus=args.corpus)
    docs = await pool.fetchval("SELECT count(*) FROM kb_documents WHERE corpus=$1", args.corpus)
    active = await pool.fetchval("SELECT count(*) FROM kb_documents WHERE corpus=$1 AND active", args.corpus)
    chunks = await pool.fetchval("SELECT count(*) FROM kb_chunks WHERE corpus=$1", args.corpus)
    points = await store.count(store.kb)
    print(json.dumps({"knowledge": _short(report), "documents": docs, "active_documents": active,
                      "chunks": chunks, "vector_points_total": points}, ensure_ascii=False, indent=1))
    await store.close()
    await pool.close()
    return 1 if report["conflicts"] else 0


async def cmd_reindex_kb(args) -> int:
    _, pool, store, _, ingestor = await _services()
    n = await ingestor.sync_index(args.corpus, force=True)
    version = await ingestor.refresh_index_version(args.corpus)
    print(json.dumps({"reindexed_points": n, "index_version": version}))
    await store.close()
    await pool.close()
    return 0


async def cmd_reindex_memory(args) -> int:
    _, pool, store, embedder, _ = await _services()
    await store.ensure_collections()
    result = await MemoryService(pool, store, embedder).reindex(args.namespace)
    print(json.dumps(result))
    await store.close()
    await pool.close()
    return 0


async def _search(pool, store, embedder, cfg, corpus, user, tenant, role, query):
    search = KnowledgeSearch(pool, store, embedder, corpus=corpus)
    identity = Identity(user_id=user, tenant_id=tenant, role=role, namespace=DEFAULT_NAMESPACE, token="")
    result = await search.search(identity, query, cfg.retrieval)
    return [{"ref": h.ref, "dense": h.dense_score, "bm25": h.bm25_score, "text": h.text[:120]}
            for h in result.selected], result.index_version


async def cmd_search(args) -> int:
    cfg, pool, store, embedder, _ = await _services()
    hits, version = await _search(pool, store, embedder, cfg, args.corpus, args.user, args.tenant, args.role,
                                  args.query)
    print(json.dumps({"index_version": version, "hits": hits}, ensure_ascii=False, indent=1))
    await store.close()
    await pool.close()
    return 0


async def cmd_demo_update(args) -> int:
    cfg, pool, store, embedder, ingestor = await _services()
    corpus, query = "demo", "Сколько хранится журнал аудита?"
    out = {}
    for stage in ("update_test_v1.jsonl", "update_test_v2.jsonl"):
        report = await ingestor.ingest(read_documents(DEMO_DIR / stage), corpus=corpus)
        hits, version = await _search(pool, store, embedder, cfg, corpus, "alice", "aurora", "user", query)
        rows = await pool.fetch("SELECT document_id, version, status, active FROM kb_documents WHERE corpus=$1 "
                                "ORDER BY version", corpus)
        out[stage] = {"ingest": _short(report), "registry": [dict(r) for r in rows], "index_version": version,
                      "search": hits}
    report = await ingestor.ingest(read_documents(DEMO_DIR / "update_test_v2.jsonl"), corpus=corpus)
    out["repeat_v2"] = {"ingest": _short(report)}
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    await store.close()
    await pool.close()
    return 0


def cmd_health(args) -> int:
    url = env("APP_URL", "http://localhost:8000")
    try:
        base = httpx.get(f"{url}/health", timeout=5).json()
        deps = httpx.get(f"{url}/health/deps", timeout=15).json()
    except httpx.HTTPError as exc:
        print(f"app: DOWN ({type(exc).__name__})")
        return 1
    print(f"app: ok  config={base['config_version']}  git={base['git_commit']}  boot={base['boot_id']}")
    for name, info in deps["dependencies"].items():
        if name == "llm":
            continue
        flag = "ok" if info.get("ok") else "DOWN"
        kind = "required" if name in deps["required"] else "optional"
        print(f"{name}: {flag} ({kind})")
    llm = deps["dependencies"]["llm"]
    detail = "model available" if llm.get("ok") else llm.get("error") or "model is not pulled"
    print(f"llm: {'ok' if llm.get('ok') else 'UNAVAILABLE'}  model={llm.get('model')}  {detail}")
    return 0 if deps["ok"] else 1


def main() -> None:
    parser = argparse.ArgumentParser(prog="nimbus-admin")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("seed")
    p.add_argument("--file", default=str(ROOT / "data" / "knowledge.jsonl"))
    p.add_argument("--corpus", default="main")
    p = sub.add_parser("reindex-kb")
    p.add_argument("--corpus", default="main")
    p = sub.add_parser("reindex-memory")
    p.add_argument("--namespace", default=None)
    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("--corpus", default="main")
    p.add_argument("--user", default="alice")
    p.add_argument("--tenant", default="aurora")
    p.add_argument("--role", default="user")
    sub.add_parser("demo-update")
    sub.add_parser("health")
    args = parser.parse_args()
    if args.cmd == "health":
        sys.exit(cmd_health(args))
    handler = {"seed": cmd_seed, "reindex-kb": cmd_reindex_kb, "reindex-memory": cmd_reindex_memory,
               "search": cmd_search, "demo-update": cmd_demo_update}[args.cmd]
    sys.exit(asyncio.run(handler(args)))


if __name__ == "__main__":
    main()
