import asyncio
import json
import time

import httpx

from nimbus.common.settings import env, token_for


class StackClient:
    def __init__(self, app_url: str | None = None, domain_url: str | None = None, timeout: float = 600):
        self.app_url = (app_url or env("APP_URL", "http://localhost:8000")).rstrip("/")
        self.domain_url = (domain_url or env("DOMAIN_URL", "http://localhost:8100")).rstrip("/")
        self.admin = {"X-Test-Admin-Token": env("TEST_ADMIN_TOKEN", "")}
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(10, read=timeout))

    async def close(self):
        await self.http.aclose()

    def headers(self, user: str, namespace: str) -> dict:
        return {"Authorization": f"Bearer {token_for(user)}", "X-Test-Namespace": namespace}

    async def reset_namespace(self, namespace: str) -> dict:
        r = await self.http.post(f"{self.domain_url}/test/namespaces/{namespace}/reset", headers=self.admin)
        r.raise_for_status()
        return r.json()

    async def set_domain_fault(self, namespace: str, fault_type: str, count: int = 1, params: dict | None = None):
        r = await self.http.post(f"{self.domain_url}/test/namespaces/{namespace}/faults", headers=self.admin,
                                 json={"fault_type": fault_type, "count": count, "params": params or {}})
        r.raise_for_status()

    async def set_app_fault(self, namespace: str, fault_type: str, count: int = 1, params: dict | None = None):
        r = await self.http.post(f"{self.app_url}/test/faults", headers=self.admin,
                                 json={"namespace": namespace, "fault_type": fault_type, "count": count,
                                       "params": params or {}})
        r.raise_for_status()

    async def insert_ticket(self, namespace: str, ticket: dict):
        r = await self.http.post(f"{self.domain_url}/test/namespaces/{namespace}/tickets", headers=self.admin,
                                 json=ticket)
        r.raise_for_status()

    async def tickets(self, namespace: str) -> list[dict]:
        r = await self.http.get(f"{self.domain_url}/test/namespaces/{namespace}/tickets", headers=self.admin)
        r.raise_for_status()
        return r.json()["tickets"]

    async def health(self) -> dict:
        r = await self.http.get(f"{self.app_url}/health", timeout=5)
        r.raise_for_status()
        return r.json()

    async def version(self) -> dict:
        r = await self.http.get(f"{self.app_url}/v1/version", timeout=10)
        r.raise_for_status()
        return r.json()

    async def restart_app(self, wait_s: float = 180) -> dict:
        before = (await self.health())["boot_id"]
        await self.http.post(f"{self.app_url}/test/restart", headers=self.admin)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            try:
                h = await self.health()
                if h["boot_id"] != before:
                    return {"previous_boot": before, "boot_id": h["boot_id"]}
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1.0)
        raise TimeoutError("app did not come back after restart")

    async def message(self, user: str, namespace: str, conversation: str, text: str,
                      idempotency_key: str | None = None) -> dict:
        started = time.perf_counter()
        out = {"http_status": None, "events": [], "answer": "", "ttft_ms": None, "first_event_ms": None,
               "total_ms": None, "request_id": None, "done": None, "error": None}
        body = {"text": text}
        if idempotency_key:
            body["idempotency_key"] = idempotency_key
        try:
            async with self.http.stream("POST", f"{self.app_url}/v1/conversations/{conversation}/messages",
                                        json=body, headers=self.headers(user, namespace)) as resp:
                out["http_status"] = resp.status_code
                if resp.status_code != 200:
                    await resp.aread()
                    out["error"] = _json(resp.text)
                    out["retry_after"] = resp.headers.get("Retry-After")
                else:
                    out["request_id"] = resp.headers.get("X-Request-Id")
                    async for event, data in aiter_sse(resp):
                        now = (time.perf_counter() - started) * 1000
                        if out["first_event_ms"] is None:
                            out["first_event_ms"] = now
                        out["events"].append({"event": event, "t_ms": round(now, 1), "data": data})
                        if event == "delta":
                            if out["ttft_ms"] is None and data.get("text", "").strip():
                                out["ttft_ms"] = now
                            out["answer"] += data.get("text", "")
                        elif event == "done":
                            out["done"] = data
                        elif event == "request":
                            out["request_id"] = data.get("request_id") or out["request_id"]
        except httpx.HTTPError as exc:
            out["error"] = {"transport": f"{type(exc).__name__}: {exc}"[:300]}
        out["total_ms"] = (time.perf_counter() - started) * 1000
        return out

    async def request_details(self, user: str, namespace: str, request_id: str) -> dict:
        r = await self.http.get(f"{self.app_url}/v1/requests/{request_id}", headers=self.headers(user, namespace))
        r.raise_for_status()
        return r.json()

    async def cancel(self, user: str, namespace: str, request_id: str) -> dict:
        r = await self.http.post(f"{self.app_url}/v1/requests/{request_id}/cancel",
                                 headers=self.headers(user, namespace))
        return {"status": r.status_code, "body": _json(r.text)}

    async def memory(self, method: str, user: str, namespace: str, key: str | None = None,
                     value: str | None = None) -> dict:
        h = self.headers(user, namespace)
        if method == "remember":
            r = await self.http.post(f"{self.app_url}/v1/memory", headers=h, json={"key": key, "value": value})
        elif method == "update":
            r = await self.http.put(f"{self.app_url}/v1/memory/{key}", headers=h, json={"value": value})
        elif method == "delete":
            r = await self.http.delete(f"{self.app_url}/v1/memory/{key}", headers=h)
        else:
            r = await self.http.get(f"{self.app_url}/v1/memory", headers=h, params={"include_deleted": "true"})
        return {"status": r.status_code, "body": _json(r.text)}

    async def reindex_memory(self, namespace: str) -> dict:
        r = await self.http.post(f"{self.app_url}/admin/reindex-memory", headers=self.admin,
                                 params={"namespace": namespace})
        r.raise_for_status()
        return r.json()

    async def proposals(self, user: str, namespace: str, conversation: str) -> list[dict]:
        r = await self.http.get(f"{self.app_url}/v1/conversations/{conversation}/proposals",
                                headers=self.headers(user, namespace))
        r.raise_for_status()
        return r.json()["proposals"]

    async def confirm(self, user: str, namespace: str, proposal: dict, idempotency_key: str) -> dict:
        try:
            r = await self.http.post(f"{self.app_url}/v1/proposals/{proposal['proposal_id']}/confirm",
                                     headers=self.headers(user, namespace),
                                     json={"content_hash": proposal["content_hash"],
                                           "idempotency_key": idempotency_key})
        except httpx.HTTPError as exc:
            return {"status": None, "body": {"transport": str(exc)}}
        return {"status": r.status_code, "body": _json(r.text)}


async def aiter_sse(resp: httpx.Response):
    event, data = None, []
    async for line in resp.aiter_lines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
        elif not line and event:
            yield event, json.loads("\n".join(data) or "{}")
            event, data = None, []


def _json(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return {"raw": text[:500]}
