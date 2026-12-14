import asyncio
import json
from pathlib import Path

import asyncpg

from nimbus.common.db import create_pool, migrate
from nimbus.common.settings import DEFAULT_NAMESPACE, env

ROOT = Path(__file__).resolve().parents[3]
STATE_PATH = ROOT / "data" / "service_state.json"
MIGRATIONS = Path(__file__).parent / "migrations"
FIRST_NEW_TICKET = 1000


def load_state(path: Path = STATE_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


async def seed_namespace(conn: asyncpg.Connection, namespace: str, state: dict) -> dict:
    counts = {"identities": 0, "accounts": 0, "service_statuses": 0, "tickets_inserted": 0}
    async with conn.transaction():
        for ident in state["identities"]:
            await conn.execute(
                "INSERT INTO identities(namespace, user_id, tenant_id, role) VALUES ($1,$2,$3,$4) "
                "ON CONFLICT (namespace, user_id) DO UPDATE SET tenant_id=EXCLUDED.tenant_id, role=EXCLUDED.role",
                namespace, ident["user_id"], ident["tenant_id"], ident["role"],
            )
            counts["identities"] += 1
        for acc in state["accounts"]:
            await conn.execute(
                "INSERT INTO accounts(namespace, tenant_id, name, plan, region, storage_used_gib, storage_limit_gib) "
                "VALUES ($1,$2,$3,$4,$5,$6,$7) ON CONFLICT (namespace, tenant_id) DO UPDATE SET "
                "name=EXCLUDED.name, plan=EXCLUDED.plan, region=EXCLUDED.region, "
                "storage_used_gib=EXCLUDED.storage_used_gib, storage_limit_gib=EXCLUDED.storage_limit_gib",
                namespace, acc["tenant_id"], acc["name"], acc["plan"], acc["region"],
                acc["storage_used_gib"], acc["storage_limit_gib"],
            )
            counts["accounts"] += 1
        for st in state["service_statuses"]:
            await conn.execute(
                "INSERT INTO service_statuses(namespace, service_id, region, status, incident_id, description) "
                "VALUES ($1,$2,$3,$4,$5,$6) ON CONFLICT (namespace, service_id, region) DO UPDATE SET "
                "status=EXCLUDED.status, incident_id=EXCLUDED.incident_id, description=EXCLUDED.description",
                namespace, st["service_id"], st["region"], st["status"], st["incident_id"], st["description"],
            )
            counts["service_statuses"] += 1
        for t in state["tickets"]:
            result = await conn.execute(
                "INSERT INTO tickets(namespace, ticket_id, user_id, tenant_id, service_id, subject, description, "
                "priority, status, origin) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,'seed') "
                "ON CONFLICT (namespace, ticket_id) DO NOTHING",
                namespace, t["ticket_id"], t["user_id"], t["tenant_id"], t["service_id"], t["subject"],
                t["description"], t["priority"], t["status"],
            )
            counts["tickets_inserted"] += int(result.split()[-1])
        await conn.execute(
            "INSERT INTO ticket_counters(namespace, next_value) VALUES ($1,$2) ON CONFLICT (namespace) DO NOTHING",
            namespace, FIRST_NEW_TICKET,
        )
    return counts


async def reset_namespace(conn: asyncpg.Connection, namespace: str, state: dict) -> dict:
    if namespace == DEFAULT_NAMESPACE:
        raise ValueError("main namespace cannot be reset")
    async with conn.transaction():
        for table in ("identities", "accounts", "service_statuses", "tickets", "ticket_counters",
                      "idempotency_records", "faults"):
            await conn.execute(f"DELETE FROM {table} WHERE namespace=$1", namespace)
    return await seed_namespace(conn, namespace, state)


async def main() -> None:
    pool = await create_pool(env("DOMAIN_DATABASE_URL"))
    await migrate(pool, MIGRATIONS)
    async with pool.acquire() as conn:
        counts = await seed_namespace(conn, DEFAULT_NAMESPACE, load_state())
        total = await conn.fetchval("SELECT count(*) FROM tickets WHERE namespace=$1", DEFAULT_NAMESPACE)
        created = await conn.fetchval(
            "SELECT count(*) FROM tickets WHERE namespace=$1 AND origin='api'", DEFAULT_NAMESPACE)
    await pool.close()
    print(f"domain seed: {counts}; tickets total={total}, created via API={created}")


if __name__ == "__main__":
    asyncio.run(main())
