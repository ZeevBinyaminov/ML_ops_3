import json
import time

import httpx

from nimbus.agent.llm.base import LLMError, LLMResult, TextCallback, ToolCall, estimate_messages_tokens, estimate_tokens
from nimbus.common.settings import env


class OpenAICompatProvider:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model = cfg["model"]
        self.base_url = cfg["base_url"].rstrip("/")
        api_key = env(cfg.get("api_key_env") or "LLM_API_KEY")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(
            connect=cfg["connect_timeout_s"], read=cfg["read_timeout_s"], write=10, pool=10))

    async def close(self) -> None:
        await self.client.aclose()

    async def health(self) -> dict:
        try:
            resp = await self.client.get(f"{self.base_url}/models", headers=self.headers, timeout=3)
            resp.raise_for_status()
            models = [m.get("id") for m in resp.json().get("data", [])]
        except Exception as exc:
            return {"ok": False, "model": self.model, "error": f"{type(exc).__name__}: {exc}"[:200]}
        present = self.model in models or f"{self.model}:latest" in models
        return {"ok": present, "model": self.model, "model_available": present, "endpoint": self.base_url}

    async def stream(self, messages: list[dict], tools: list[dict], params: dict,
                     on_text: TextCallback) -> LLMResult:
        body = {
            "model": self.model, "messages": messages, "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": params["temperature"], "top_p": params["top_p"], "seed": params["seed"],
            "max_tokens": params["max_tokens"],
        }
        if tools:
            body["tools"] = tools
        started = time.perf_counter()
        result = LLMResult()
        calls: dict[int, dict] = {}
        timeout = httpx.Timeout(connect=self.cfg["connect_timeout_s"], read=self.cfg["first_token_timeout_s"],
                                write=10, pool=10)
        try:
            async with self.client.stream("POST", f"{self.base_url}/chat/completions", json=body,
                                          headers=self.headers, timeout=timeout) as resp:
                if resp.status_code != 200:
                    await resp.aread()
                    raise _http_error(resp)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    if chunk.get("error"):
                        raise LLMError("server", str(chunk["error"])[:300], retryable=True)
                    usage = chunk.get("usage")
                    if usage:
                        result.input_tokens = usage.get("prompt_tokens")
                        result.output_tokens = usage.get("completion_tokens")
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        content = delta.get("content")
                        if content or delta.get("tool_calls"):
                            if result.ttft_ms is None:
                                result.ttft_ms = (time.perf_counter() - started) * 1000
                        if content:
                            result.text += content
                            await on_text(content)
                        for tc in delta.get("tool_calls") or []:
                            slot = calls.setdefault(tc.get("index", len(calls)), {"id": None, "name": "", "args": ""})
                            slot["id"] = tc.get("id") or slot["id"]
                            fn = tc.get("function") or {}
                            slot["name"] += fn.get("name") or ""
                            args = fn.get("arguments")
                            slot["args"] += args if isinstance(args, str) else json.dumps(args or {})
                        if choice.get("finish_reason"):
                            result.finish_reason = choice["finish_reason"]
        except httpx.TimeoutException as exc:
            raise LLMError("timeout", f"{type(exc).__name__}", retryable=True) from exc
        except httpx.TransportError as exc:
            raise LLMError("connection", f"{type(exc).__name__}: {exc}"[:300], retryable=True) from exc
        except json.JSONDecodeError as exc:
            raise LLMError("bad_response", f"invalid stream chunk: {exc}", retryable=True) from exc

        result.tool_calls = [ToolCall(id=c["id"] or f"call_{i}", name=c["name"], arguments=c["args"] or "{}")
                             for i, c in sorted(calls.items())]
        if result.input_tokens is None or result.output_tokens is None:
            result.tokens_estimated = True
            result.input_tokens = estimate_messages_tokens(messages, tools)
            result.output_tokens = estimate_tokens(result.text + "".join(c.arguments for c in result.tool_calls))
        result.duration_ms = (time.perf_counter() - started) * 1000
        return result


def _http_error(resp: httpx.Response) -> LLMError:
    text = resp.text[:300]
    if resp.status_code == 429:
        retry_after = resp.headers.get("Retry-After")
        try:
            delay = float(retry_after) if retry_after else None
        except ValueError:
            delay = None
        return LLMError("rate_limit", text, retryable=True, retry_after=delay, status=429)
    if resp.status_code >= 500:
        return LLMError("server", text, retryable=True, status=resp.status_code)
    return LLMError("client", text, retryable=False, status=resp.status_code)
