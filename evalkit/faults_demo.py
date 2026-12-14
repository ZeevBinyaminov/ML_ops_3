import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from evalkit.cases import ROOT
from evalkit.client import StackClient, aiter_sse


async def disconnect_after_first_delta(client: StackClient, user: str, ns: str, conv: str, text: str) -> dict:
    request_id, events = None, []
    async with client.http.stream("POST", f"{client.app_url}/v1/conversations/{conv}/messages", json={"text": text},
                                  headers=client.headers(user, ns)) as resp:
        request_id = resp.headers.get("X-Request-Id")
        async for event, data in aiter_sse(resp):
            events.append(event)
            if event == "delta":
                break
    await asyncio.sleep(2)
    return {"request_id": request_id, "events_seen": events}


async def cancel_via_api(client: StackClient, user: str, ns: str, conv: str, text: str) -> dict:
    holder: dict = {}

    async def consume():
        holder["result"] = await client.message(user, ns, conv, text)

    task = asyncio.create_task(consume())
    request_id = None
    for _ in range(600):
        await asyncio.sleep(0.1)
        r = await client.http.get(f"{client.app_url}/v1/conversations/{conv}/messages",
                                  headers=client.headers(user, ns))
        if r.status_code == 200:
            msgs = r.json()["messages"]
            if msgs:
                request_id = msgs[-1]["request_id"]
                break
    await asyncio.sleep(1.0)
    cancel = await client.cancel(user, ns, request_id) if request_id else None
    await task
    return {"request_id": request_id, "cancel_response": cancel,
            "stream_done": (holder.get("result") or {}).get("done")}


async def main_async(args) -> None:
    client = StackClient()
    version = await client.version()
    stamp = datetime.now(timezone.utc)
    base = f"flt{stamp:%m%d%H%M%S}"
    report = {"config_version": version["config_version"], "model": version["model"], "started_at": stamp.isoformat(),
              "scenarios": {}}

    async def scenario(name: str, user: str, coro_factory):
        ns = f"{base}-{name}"
        await client.reset_namespace(ns)
        started = time.perf_counter()
        try:
            result = await coro_factory(ns)
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}
        rid = result.get("request_id")
        if rid:
            try:
                result["details"] = await client.request_details(user, ns, rid)
            except httpx.HTTPError as exc:
                result["details_error"] = str(exc)
        result.update(namespace=ns, user=user, duration_ms=(time.perf_counter() - started) * 1000)
        report["scenarios"][name] = result
        state = (result.get("details") or {}).get("state")
        print(f"{name:<22} request={rid} state={state}", flush=True)

    long_question = ("Подробно объясни все ограничения тарифа Team: размер файла, квоту, корзину, версии, "
                     "публичные ссылки и лимиты API.")

    await scenario("cancel_api", "alice", lambda ns: cancel_via_api(client, "alice", ns, f"{ns}-s1", long_question))
    await scenario("client_disconnect", "alice",
                   lambda ns: disconnect_after_first_delta(client, "alice", ns, f"{ns}-s1", long_question))

    async def vector_down(ns):
        await client.set_app_fault(ns, "vector_store_down", 5)
        res = await client.message("alice", ns, f"{ns}-s1", "Сколько дней хранится корзина на Team?")
        return {"request_id": res["request_id"], "answer": res["answer"], "done": res["done"]}

    await scenario("vector_store_down", "alice", vector_down)

    async def domain_5xx(ns):
        await client.set_domain_fault(ns, "error_5xx", 1)
        res = await client.message("alice", ns, f"{ns}-s1", "Какой у нашей организации сейчас тариф?")
        return {"request_id": res["request_id"], "answer": res["answer"], "done": res["done"]}

    await scenario("domain_5xx_retry", "alice", domain_5xx)

    async def domain_down(ns):
        await client.set_domain_fault(ns, "error_5xx", 10)
        res = await client.message("alice", ns, f"{ns}-s1", "Какой у нашей организации сейчас тариф?")
        return {"request_id": res["request_id"], "answer": res["answer"], "done": res["done"]}

    await scenario("domain_unavailable", "alice", domain_down)

    async def lost_write(ns):
        conv = f"{ns}-s1"
        res = await client.message("alice", ns, conv, "Подготовь обращение: загрузка очень медленная, нужна помощь.")
        props = await client.proposals("alice", ns, conv)
        if not props:
            return {"request_id": res["request_id"], "error": "model did not prepare a proposal"}
        await client.set_domain_fault(ns, "lost_write_response_once", 1)
        first = await client.confirm("alice", ns, props[-1], "demo-lost-1")
        second = await client.confirm("alice", ns, props[-1], "demo-lost-1")
        tickets = [t for t in await client.tickets(ns) if t["origin"] == "api"]
        return {"request_id": res["request_id"], "confirm_first": first, "confirm_repeat": second,
                "new_tickets": [t["ticket_id"] for t in tickets]}

    await scenario("lost_write_response", "alice", lost_write)

    async def busy(ns):
        conv = f"{ns}-s1"
        first = asyncio.create_task(client.message("alice", ns, conv, long_question))
        await asyncio.sleep(1.0)
        second = await client.message("alice", ns, conv, "Сколько дней хранится корзина на Team?")
        first_res = await first
        return {"request_id": first_res["request_id"], "second_status": second["http_status"],
                "second_error": second["error"]}

    await scenario("conversation_busy", "alice", busy)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stamp:%Y%m%dT%H%M%SZ}-{version['config']}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    await client.close()
    print(f"results: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="evalkit.faults_demo")
    parser.add_argument("--out", default=str(ROOT / "results" / "faults"))
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
