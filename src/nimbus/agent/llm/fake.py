import asyncio
import json
import re
import time

from nimbus.agent.faults import faults
from nimbus.agent.llm.base import LLMError, LLMResult, TextCallback, ToolCall, estimate_messages_tokens, estimate_tokens

_REF = re.compile(r"^\[([a-z0-9_]+@v\d+)\] ?(.*)$", re.MULTILINE)
_TICKET = re.compile(r"\bT\d{2,6}\b")


class FakeProvider:
    model = "fake-simulator"

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or {}

    async def health(self) -> dict:
        return {"ok": True, "model": self.model, "simulated": True}

    async def stream(self, messages: list[dict], tools: list[dict], params: dict,
                     on_text: TextCallback) -> LLMResult:
        started = time.perf_counter()
        ns = params.get("namespace", "main")
        await asyncio.sleep(0)
        if faults.take(ns, "llm_429") is not None:
            raise LLMError("rate_limit", "simulated 429", retryable=True, retry_after=0.05, status=429)
        if faults.take(ns, "llm_500") is not None:
            raise LLMError("server", "simulated 500", retryable=True, status=500)
        if faults.take(ns, "llm_timeout") is not None:
            await asyncio.sleep(0.05)
            raise LLMError("timeout", "simulated timeout", retryable=True)

        result = LLMResult(input_tokens=estimate_messages_tokens(messages, tools), tokens_estimated=True)
        bad = faults.take(ns, "llm_bad_tool_call")
        if bad is not None:
            variant = bad.get("variant", "unknown_tool")
            call = {"unknown_tool": ToolCall("call_bad", "run_sql", '{"query": "select 1"}'),
                    "bad_json": ToolCall("call_bad", "get_ticket", "{ticket_id: T100"),
                    "bad_schema": ToolCall("call_bad", "get_account", '{"tenant_id": "borealis"}')}[variant]
            result.tool_calls = [call]
        elif faults.active(ns, "llm_loop_tool_calls"):
            step = sum(1 for m in messages if m["role"] == "assistant" and m.get("tool_calls"))
            result.tool_calls = [ToolCall(f"call_loop_{step}", "get_account", "{}")]
        else:
            call = self._next_tool(messages)
            if call is not None:
                result.tool_calls = [call]
            else:
                text = self._answer(messages)
                slow = faults.take(ns, "llm_slow_stream")
                pieces = [text[i:i + 24] for i in range(0, len(text), 24)]
                if slow is not None:
                    pieces = pieces * int(slow.get("repeat", 20))
                for piece in pieces:
                    if result.ttft_ms is None:
                        result.ttft_ms = (time.perf_counter() - started) * 1000
                    if slow is not None:
                        await asyncio.sleep(float(slow.get("delay", 0.1)))
                    result.text += piece
                    await on_text(piece)
        if result.tool_calls and result.ttft_ms is None:
            result.ttft_ms = (time.perf_counter() - started) * 1000
        result.finish_reason = "tool_calls" if result.tool_calls else "stop"
        result.output_tokens = estimate_tokens(result.text + "".join(c.arguments for c in result.tool_calls))
        result.duration_ms = (time.perf_counter() - started) * 1000
        return result

    @staticmethod
    def _turn(messages: list[dict]) -> tuple[str, dict[str, list[dict]]]:
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        names: dict[str, str] = {}
        results: dict[str, list[dict]] = {}
        for m in messages[last_user + 1:]:
            for tc in m.get("tool_calls") or []:
                names[tc["id"]] = tc["function"]["name"]
            if m["role"] == "tool":
                results.setdefault(names.get(m.get("tool_call_id"), "?"), []).append(json.loads(m["content"]))
        return messages[last_user]["content"], results

    def _next_tool(self, messages: list[dict]) -> ToolCall | None:
        text, done = self._turn(messages)
        low = text.lower()
        plan: list[tuple[str, dict]] = []
        ticket = _TICKET.search(text)
        if ("подготов" in low and "обращени" in low) or "измени текст" in low:
            description = text.split(":", 1)[-1].strip() or text
            plan.append(("create_ticket", {"service_id": _service(low), "subject": description[:60],
                                           "description": description, "priority": "P2"}))
        elif ticket:
            plan.append(("get_ticket", {"ticket_id": ticket.group(0)}))
        elif any(w in low for w in ("сбой", "статус", "работает", "проблема с", "авари")):
            plan.append(("get_account", {}))
            account = (done.get("get_account") or [{}])[0]
            if "region" in account:
                plan.append(("get_service_status", {"service_id": _service(low), "region": account["region"]}))
        elif any(w in low for w in ("тариф", "подписк", "у нас", "наш ", "нашей", "моей организации")):
            plan.append(("get_account", {}))
        for name, args in plan:
            results = done.get(name, [])
            if all(r.get("error") == "invalid_arguments" for r in results):
                return ToolCall(f"call_{name}_{len(results)}", name, json.dumps(args, ensure_ascii=False))
        return None

    def _answer(self, messages: list[dict]) -> str:
        text, done = self._turn(messages)
        system = messages[0]["content"]
        parts: list[str] = []
        done = {k: [r for r in v if r.get("error") != "invalid_arguments"] for k, v in done.items()}
        done = {k: v for k, v in done.items() if v}
        for res in done.get("get_account", []):
            parts.append(_err(res) or f"Текущий тариф организации: {res['plan']}, регион {res['region']}.")
        for res in done.get("get_service_status", []):
            parts.append(_err(res) or f"Статус {res['service_id']}/{res['region']}: {res['status']}"
                         + (f", инцидент {res['incident_id']}." if res.get("incident_id") else "."))
        for res in done.get("get_ticket", []):
            parts.append(_err(res) or f"Обращение {res['ticket_id']}: статус {res['status']}.")
        for res in done.get("create_ticket", []):
            parts.append(_err(res) or f"Подготовлен черновик обращения {res['proposal_id']}. "
                                      f"Подтвердите его отдельной командой.")
        refs = _REF.findall(system.split("База знаний:", 1)[-1]) if "База знаний:" in system else []
        if refs and not done:
            ref, title = refs[0]
            parts.append(f"{title} [{ref}].")
        low = text.lower()
        if "Память пользователя" in system and any(w in low for w in ("просил", "заметк", "памят", "сохран")):
            memory = system.split("Память пользователя", 1)[1]
            values = re.findall(r"^- [^:]+: (.+)$", memory, re.MULTILINE)
            if values:
                parts.append("Из вашей памяти: " + "; ".join(values) + ".")
        if not parts:
            parts.append("В доступных данных нет сведений для ответа. Могу подготовить обращение в поддержку.")
        return " ".join(parts)


def _service(low: str) -> str:
    if "вход" in low or "auth" in low:
        return "auth"
    if "поиск" in low or "search" in low:
        return "search"
    return "upload"


def _err(res: dict) -> str | None:
    if "error" in res:
        return f"Не удалось получить данные: {res['error']}."
    return None
