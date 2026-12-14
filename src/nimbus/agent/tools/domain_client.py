import asyncio
import time

import httpx

from nimbus.agent.identity import Identity
from nimbus.common.settings import DEFAULT_NAMESPACE, env


class DomainError(Exception):
    def __init__(self, code: str, message: str, status: int | None = None, retryable: bool = False,
                 attempts: int = 1):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.status = status
        self.retryable = retryable
        self.attempts = attempts


class DomainClient:
    def __init__(self, base_url: str | None = None, timeout_s: float = 5.0, retries: int = 2):
        self.base_url = (base_url or env("DOMAIN_URL", "http://localhost:8100")).rstrip("/")
        self.timeout_s = timeout_s
        self.retries = retries
        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s)

    async def close(self) -> None:
        await self.client.aclose()

    def _headers(self, identity: Identity | None = None, token: str | None = None, namespace: str | None = None):
        headers = {"Authorization": f"Bearer {token or identity.token}"}
        ns = namespace or (identity.namespace if identity else DEFAULT_NAMESPACE)
        if ns != DEFAULT_NAMESPACE:
            headers["X-Test-Namespace"] = ns
        return headers

    async def _call(self, method: str, path: str, headers: dict, *, json: dict | None = None,
                    retries: int | None = None, deadline: float | None = None, params: dict | None = None) -> tuple:
        retries = self.retries if retries is None else retries
        attempt = 0
        errors: list[str] = []
        while True:
            attempt += 1
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise DomainError("deadline_exceeded", "request deadline reached", retryable=False, attempts=attempt)
            timeout = self.timeout_s if remaining is None else max(0.1, min(self.timeout_s, remaining))
            try:
                resp = await self.client.request(method, path, headers=headers, json=json, params=params,
                                                 timeout=timeout)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                failure = DomainError("domain_unreachable", f"{type(exc).__name__}: {exc}", retryable=True,
                                      attempts=attempt)
            else:
                if resp.status_code < 400:
                    return resp.json(), {"attempts": attempt, "errors": errors}
                detail = _detail(resp)
                retryable = resp.status_code >= 500 or resp.status_code == 429
                failure = DomainError(detail.get("code", f"http_{resp.status_code}"),
                                      detail.get("message", resp.text[:200]), status=resp.status_code,
                                      retryable=retryable, attempts=attempt)
            errors.append(f"{failure.code}: {failure.message}"[:300])
            if not failure.retryable or attempt > retries:
                raise failure
            await asyncio.sleep(min(0.2 * 2 ** (attempt - 1), 2.0))

    async def me(self, token: str, namespace: str) -> dict:
        data, _ = await self._call("GET", "/v1/me", self._headers(token=token, namespace=namespace), retries=1)
        return data

    async def account(self, identity: Identity, deadline: float | None = None):
        return await self._call("GET", "/v1/account", self._headers(identity), deadline=deadline)

    async def service_status(self, identity: Identity, service_id: str, region: str, deadline: float | None = None):
        return await self._call("GET", f"/v1/services/{service_id}/status", self._headers(identity),
                                params={"region": region}, deadline=deadline)

    async def ticket(self, identity: Identity, ticket_id: str, deadline: float | None = None):
        return await self._call("GET", f"/v1/tickets/{ticket_id}", self._headers(identity), deadline=deadline)

    async def create_ticket(self, identity: Identity, payload: dict, idempotency_key: str, retries: int,
                            deadline: float | None = None):
        headers = {**self._headers(identity), "Idempotency-Key": idempotency_key}
        return await self._call("POST", "/v1/tickets", headers, json=payload, retries=retries, deadline=deadline)

    async def health(self) -> bool:
        try:
            resp = await self.client.get("/health", timeout=2)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False


def _detail(resp: httpx.Response) -> dict:
    try:
        body = resp.json()
    except ValueError:
        return {}
    detail = body.get("detail") if isinstance(body, dict) else None
    return detail if isinstance(detail, dict) else {"message": str(detail or body)[:200]}
