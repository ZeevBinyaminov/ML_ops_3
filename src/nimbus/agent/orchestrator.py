import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from opentelemetry.context import Context
from opentelemetry.trace import Status, StatusCode

from nimbus.agent.config import AgentConfig
from nimbus.agent.context import ContextOverflow, ContextParts, build_messages, redact, snapshot
from nimbus.agent.identity import Identity
from nimbus.agent.llm.base import LLMError, LLMResult, ToolCall, estimate_messages_tokens
from nimbus.agent.memory import MemoryService
from nimbus.agent.proposals import ProposalService
from nimbus.agent.rag.bm25 import BM25
from nimbus.agent.rag.search import Hit, KnowledgeSearch
from nimbus.agent.telemetry import attrs, current_trace_id, tracer
from nimbus.agent.tools.executor import ToolExecutor, ToolOutcome, ToolRunState
from nimbus.agent.tools.schemas import llm_tool_specs

log = logging.getLogger("nimbus.agent")

Emit = Callable[[str, dict], Awaitable[None]]
CITATION = re.compile(r"\[([a-z0-9_]+)@v(\d+)\]")
LIMIT_MESSAGES = {
    "max_llm_calls": "достигнут лимит обращений к модели на один запрос",
    "max_tool_calls": "достигнут лимит вызовов инструментов на один запрос",
    "max_input_tokens": "контекст запроса превышает допустимый размер",
}


class LimitExceeded(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Runtime:
    pool: object
    config: AgentConfig
    provider: object
    search: KnowledgeSearch
    memory: MemoryService
    proposals: ProposalService
    executor: ToolExecutor
    git_commit: str = "unknown"


class TextGate:
    """Holds back the start of a step until it is clear the model is writing prose, not a textual tool call."""

    PREFIXES = ("<tool_call>", '{"name"', '{"function"', "```json")

    def __init__(self):
        self.buffer = ""
        self.mode: str | None = None
        self.held = ""

    def feed(self, delta: str) -> str:
        if self.mode == "pass":
            return delta
        if self.mode == "hold":
            self.held += delta
            return ""
        self.buffer += delta
        head = self.buffer.lstrip()
        if not head or any(p.startswith(head) for p in self.PREFIXES):
            return ""
        if any(head.startswith(p) for p in self.PREFIXES):
            self.mode, self.held, self.buffer = "hold", self.buffer, ""
            return ""
        self.mode, out, self.buffer = "pass", self.buffer, ""
        return out

    def finish(self) -> str:
        if self.mode is None and self.buffer:
            if self.buffer.strip() and any(self.buffer.lstrip().startswith(p) for p in self.PREFIXES):
                self.held, self.buffer = self.buffer, ""
                return ""
            out, self.buffer = self.buffer, ""
            return out
        return ""


def parse_text_tool_calls(text: str) -> list[ToolCall]:
    """Fallback protocol for models that print tool calls as JSON instead of using the native field."""
    bodies = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL) or [
        text.strip().removeprefix("```json").removesuffix("```").strip()]
    calls = []
    for i, body in enumerate(bodies):
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "function" in obj and isinstance(obj["function"], dict):
            obj = obj["function"]
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            continue
        args = obj.get("arguments", obj.get("parameters", {}))
        calls.append(ToolCall(f"text_call_{i}", obj["name"], args if isinstance(args, str) else json.dumps(args)))
    return calls


class TurnRunner:
    def __init__(self, rt: Runtime, request_id: str, identity: Identity, conversation_id: str, user_text: str,
                 emit: Emit, accepted_at: float):
        self.rt = rt
        self.cfg = rt.config
        self.request_id = request_id
        self.identity = identity
        self.conversation_id = conversation_id
        self.user_text = user_text
        self.emit = emit
        self.accepted_at = accepted_at
        self.deadline = time.monotonic() + self.cfg.budget["deadline_s"]
        self.state = "running"
        self.reason: str | None = None
        self.answer_parts: list[str] = []
        self.ttft_ms: float | None = None
        self.llm_calls = 0
        self.llm_retries = 0
        self.tool_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.tokens_estimated = False
        self.cost = 0.0
        self.llm_ttft: list[float] = []
        self.llm_ms = 0.0
        self.retrieval_ms = 0.0
        self.tools_ms = 0.0
        self.memory_ms = 0.0
        self.trace_id: str | None = None
        self.index_version: str | None = None
        self.sources: list[str] = []
        self.sources_mode = "none"
        self.invalid_citations: list[str] = []
        self.context_report: dict = {}
        self.run_state: ToolRunState | None = None
        self.cancel_reason = "client_disconnected"

    async def run(self) -> None:
        with tracer.start_as_current_span("agent.request", context=Context()) as root:
            self.trace_id = current_trace_id()
            attrs(root, {
                "openinference.span.kind": "CHAIN", "nimbus.request_id": self.request_id,
                "nimbus.conversation_id": self.conversation_id, "nimbus.namespace": self.identity.namespace,
                "user.id": self.identity.user_id, "nimbus.tenant_id": self.identity.tenant_id,
                "nimbus.role": self.identity.role, "nimbus.config_version": self.cfg.version,
                "nimbus.prompt_version": self.cfg.prompt_version, "input.value": redact(self.user_text),
            })
            await self.rt.pool.execute("UPDATE requests SET trace_id=$2 WHERE request_id=$1",
                                       self.request_id, self.trace_id)
            await self.emit("request", {"request_id": self.request_id, "trace_id": self.trace_id,
                                        "config_version": self.cfg.version})
            error_event = None
            try:
                async with asyncio.timeout(max(0.1, self.deadline - time.monotonic())):
                    await self._run()
                self.state = "completed"
            except TimeoutError:
                self.state, self.reason = "failed", "deadline_exceeded"
                error_event = {"code": "deadline_exceeded", "message": "превышено общее время обработки запроса"}
            except asyncio.CancelledError:
                self.state, self.reason = "cancelled", self.cancel_reason
                root.set_status(Status(StatusCode.ERROR, "cancelled"))
                await self._finalize(root)
                raise
            except (LimitExceeded, ContextOverflow) as exc:
                reason = exc.reason if isinstance(exc, LimitExceeded) else "max_input_tokens"
                self.state, self.reason = "limit_exceeded", reason
                await self.emit("notice", {"code": reason, "message": "Запрос остановлен: " + LIMIT_MESSAGES[reason]
                                           + ". Уточните вопрос или разделите его на части."})
            except LLMError as exc:
                self.state, self.reason = "failed", f"llm_{exc.kind}"
                error_event = {"code": f"llm_{exc.kind}", "message": "модель недоступна, повторите запрос позже"}
            except EmptyAnswer:
                self.state, self.reason = "failed", "empty_answer"
                error_event = {"code": "empty_answer", "message": "модель не сформировала ответ"}
            except Exception as exc:
                log.exception("request %s failed", self.request_id)
                self.state, self.reason = "failed", "internal_error"
                error_event = {"code": "internal_error", "message": type(exc).__name__}
            if error_event:
                root.set_status(Status(StatusCode.ERROR, self.reason))
                await self.emit("error", error_event)
            await self._finalize(root)

    async def _run(self) -> None:
        cfg, ident, pool = self.cfg, self.identity, self.rt.pool
        await self.rt.proposals.expire_pending(ident.namespace, self.conversation_id, self.request_id)

        with tracer.start_as_current_span("agent.history") as sp:
            history = await load_history(pool, ident.namespace, self.conversation_id, cfg["history"]["max_messages"])
            attrs(sp, {"nimbus.history_messages": len(history)})

        with tracer.start_as_current_span("agent.memory") as sp:
            started = time.perf_counter()
            mem = await self.rt.memory.retrieve(ident, self.user_text, cfg["memory"]["top_k"],
                                                cfg["memory"]["candidate_pool"])
            self.memory_ms = (time.perf_counter() - started) * 1000
            record = mem.record()
            await pool.execute(
                "INSERT INTO memory_reads(request_id, backend, candidates, accepted, rejected) VALUES ($1,$2,$3,$4,$5)",
                self.request_id, mem.backend, record["candidates"], record["accepted"], record["rejected"])
            attrs(sp, {"openinference.span.kind": "RETRIEVER", "nimbus.memory.backend": mem.backend,
                       "nimbus.memory.accepted": record["accepted"], "nimbus.memory.rejected": record["rejected"]})

        await self.emit("status", {"stage": "retrieval_started"})
        with tracer.start_as_current_span("agent.retrieval") as sp:
            retrieval = await self.rt.search.search(ident, self.user_text, cfg.retrieval)
            self.retrieval_ms = retrieval.duration_ms
            self.index_version = retrieval.index_version
            await self.rt.executor.log_retrieval(self.request_id, "pipeline", retrieval)
            rec = retrieval.record()
            attrs(sp, {"openinference.span.kind": "RETRIEVER", "input.value": redact(self.user_text),
                       "nimbus.retrieval.mode": retrieval.mode, "nimbus.retrieval.backend": retrieval.backend,
                       "nimbus.retrieval.filters": rec["filters"], "nimbus.index_version": retrieval.index_version,
                       "nimbus.retrieval.candidates": rec["candidates"], "nimbus.retrieval.dropped": rec["dropped"],
                       "nimbus.guard": retrieval.guard_log()})
            for i, hit in enumerate(retrieval.selected):
                attrs(sp, {f"retrieval.documents.{i}.document.id": hit.chunk_id,
                           f"retrieval.documents.{i}.document.score": hit.fused_score,
                           f"retrieval.documents.{i}.document.content": hit.text,
                           f"retrieval.documents.{i}.document.metadata": {"ref": hit.ref, "guard": hit.guard}})
        await self.emit("status", {"stage": "retrieval_finished", "backend": retrieval.backend,
                                   "documents": [h.ref for h in retrieval.selected]})

        self.run_state = rs = ToolRunState(
            identity=ident, request_id=self.request_id, conversation_id=self.conversation_id,
            retrieval_cfg=cfg.retrieval, max_identical_calls=cfg.budget["max_identical_tool_calls"],
            deadline=self.deadline, on_proposal=lambda p: self.emit("proposal", p))
        rs.retrievals.append(retrieval)
        for hit in retrieval.selected:
            rs.hits[hit.ref] = hit

        tools = llm_tool_specs()
        parts = ContextParts(system_prompt=cfg.system_prompt, identity=ident, user_text=self.user_text,
                             hits=retrieval.selected, memory=mem.accepted, history=history)
        messages, self.context_report = build_messages(parts, cfg.budget["max_input_tokens"], tools)

        step = 0
        while True:
            step += 1
            if estimate_messages_tokens(messages, tools) > cfg.budget["max_input_tokens"]:
                raise LimitExceeded("max_input_tokens")
            result = await self._call_llm(step, messages, tools)
            if not result.tool_calls:
                break
            messages.append({"role": "assistant", "content": result.text or "", "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in result.tool_calls]})
            for call in result.tool_calls:
                if self.tool_calls >= cfg.budget["max_tool_calls"]:
                    raise LimitExceeded("max_tool_calls")
                self.tool_calls += 1
                outcome = await self._run_tool(rs, step, call)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": outcome.for_model()})

        answer = "".join(self.answer_parts).strip()
        if not answer:
            raise EmptyAnswer()
        cited = {f"{d}@v{v}" for d, v in CITATION.findall(answer)}
        self.sources = sorted(c for c in cited if c in rs.hits)
        self.invalid_citations = sorted(cited - set(rs.hits))
        if self.sources:
            self.sources_mode = "cited"
        else:
            attributed = attribute_sources(answer, list(rs.hits.values()))
            if attributed:
                await self._emit_text("\n\nИсточники: " + ", ".join(f"[{ref}]" for ref in attributed))
                self.sources, self.sources_mode = attributed, "attributed"

    async def _run_tool(self, rs: ToolRunState, step: int, call: ToolCall) -> ToolOutcome:
        await self.emit("status", {"stage": "tool_started", "tool": call.name})
        with tracer.start_as_current_span(f"tool.{call.name}") as sp:
            outcome = await self.rt.executor.execute(rs, step, call.name, call.arguments)
            self.tools_ms += outcome.duration_ms
            attrs(sp, {"openinference.span.kind": "TOOL", "tool.name": call.name,
                       "tool.parameters": redact(call.arguments or ""), "nimbus.tool.status": outcome.status,
                       "nimbus.tool.error_code": outcome.error_code, "output.value": outcome.for_model()[:4000]})
            if outcome.status != "ok":
                sp.set_status(Status(StatusCode.ERROR, outcome.error_code or outcome.status))
        await self.emit("status", {"stage": "tool_finished", "tool": call.name, "status": outcome.status})
        return outcome

    async def _emit_text(self, text: str) -> None:
        if not text:
            return
        if self.ttft_ms is None and text.strip():
            self.ttft_ms = (time.perf_counter() - self.accepted_at) * 1000
        self.answer_parts.append(text)
        await self.emit("delta", {"text": text})

    async def _call_llm(self, step: int, messages: list[dict], tools: list[dict]) -> LLMResult:
        llm = self.cfg.llm
        params = {"temperature": llm["temperature"], "top_p": llm["top_p"], "seed": llm["seed"],
                  "max_tokens": llm["max_output_tokens"]}
        attempt = 0
        while True:
            attempt += 1
            if self.llm_calls >= self.cfg.budget["max_llm_calls"]:
                raise LimitExceeded("max_llm_calls")
            self.llm_calls += 1
            gate = TextGate()
            emitted = False

            async def on_text(delta: str) -> None:
                nonlocal emitted
                out = gate.feed(delta)
                if out:
                    emitted = emitted or bool(out.strip())
                    await self._emit_text(out)

            with tracer.start_as_current_span("llm.chat") as sp:
                attrs(sp, {"openinference.span.kind": "LLM", "llm.model_name": self.rt.provider.model,
                           "llm.invocation_parameters": params, "nimbus.prompt_version": self.cfg.prompt_version,
                           "nimbus.step": step, "nimbus.attempt": attempt, "input.mime_type": "application/json",
                           "input.value": json.dumps(snapshot(messages), ensure_ascii=False)})
                started = time.perf_counter()
                try:
                    result = await self.rt.provider.stream(
                        messages, tools, {**params, "namespace": self.identity.namespace}, on_text)
                except LLMError as exc:
                    elapsed = (time.perf_counter() - started) * 1000
                    sp.set_status(Status(StatusCode.ERROR, exc.kind))
                    attrs(sp, {"nimbus.error": exc.kind, "nimbus.retryable": exc.retryable})
                    await self._record_llm(step, attempt, params, messages, None, "error", str(exc)[:500], elapsed)
                    can_retry = exc.retryable and not emitted and attempt <= llm["max_retries"]
                    delay = exc.retry_after if exc.retry_after is not None else min(
                        llm["backoff_base_s"] * 2 ** (attempt - 1), llm["backoff_max_s"])
                    if not can_retry or time.monotonic() + delay >= self.deadline:
                        raise
                    self.llm_retries += 1
                    await self.emit("status", {"stage": "llm_retry", "attempt": attempt, "reason": exc.kind,
                                               "delay_s": delay})
                    await asyncio.sleep(delay)
                    continue
                except asyncio.CancelledError:
                    elapsed = (time.perf_counter() - started) * 1000
                    await self._record_llm(step, attempt, params, messages, None, "cancelled", None, elapsed)
                    raise

                await self._emit_text(gate.finish())
                if gate.held and not result.tool_calls:
                    result.tool_calls = parse_text_tool_calls(gate.held)
                    result.text = ""
                    if not result.tool_calls:
                        await self._emit_text(gate.held)
                cost = self._cost(result)
                self.input_tokens += result.input_tokens or 0
                self.output_tokens += result.output_tokens or 0
                self.tokens_estimated |= result.tokens_estimated
                self.cost += cost or 0.0
                self.llm_ms += result.duration_ms
                if result.ttft_ms is not None:
                    self.llm_ttft.append(result.ttft_ms)
                attrs(sp, {"llm.token_count.prompt": result.input_tokens,
                           "llm.token_count.completion": result.output_tokens,
                           "llm.token_count.total": (result.input_tokens or 0) + (result.output_tokens or 0),
                           "nimbus.tokens_estimated": result.tokens_estimated, "nimbus.llm_ttft_ms": result.ttft_ms,
                           "nimbus.cost": cost, "nimbus.cost_currency": llm["pricing"]["currency"],
                           "nimbus.finish_reason": result.finish_reason, "output.value": result.text,
                           "nimbus.tool_calls": [{"name": c.name, "arguments": c.arguments}
                                                 for c in result.tool_calls]})
                await self._record_llm(step, attempt, params, messages, result, "ok", None, result.duration_ms, cost)
                return result

    def _cost(self, result: LLMResult) -> float | None:
        pricing = self.cfg.llm["pricing"]
        if result.input_tokens is None or result.output_tokens is None:
            return None
        return (result.input_tokens * pricing["input_per_1m"] + result.output_tokens * pricing["output_per_1m"]) / 1e6

    async def _record_llm(self, step, attempt, params, messages, result: LLMResult | None, status, error,
                          duration_ms, cost=None):
        pricing = self.cfg.llm["pricing"]
        if result is None:
            note = "no usage: call did not complete"
        else:
            note = f"{pricing['currency']}, {pricing['source']}, {pricing['date']}"
            if result.tokens_estimated:
                note += "; tokens estimated locally"
        await self.rt.pool.execute(
            "INSERT INTO llm_calls(request_id, step, attempt, model, prompt_version, params, status, error, "
            "finish_reason, input_tokens, output_tokens, tokens_estimated, ttft_ms, duration_ms, cost, cost_note, "
            "context_snapshot, output_text, output_tool_calls) "
            "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19)",
            self.request_id, step, attempt, self.rt.provider.model, self.cfg.prompt_version, params, status, error,
            result.finish_reason if result else None, result.input_tokens if result else None,
            result.output_tokens if result else None, bool(result and result.tokens_estimated),
            result.ttft_ms if result else None, duration_ms, cost, note, snapshot(messages),
            redact(result.text) if result else None,
            [{"name": c.name, "arguments": c.arguments} for c in result.tool_calls] if result else None)

    def metrics(self) -> dict:
        total_ms = (time.perf_counter() - self.accepted_at) * 1000
        return {
            "ttft_ms": self.ttft_ms, "total_ms": total_ms, "llm_calls": self.llm_calls,
            "llm_retries": self.llm_retries, "llm_ttft_ms": self.llm_ttft, "llm_ms": self.llm_ms,
            "own_ms": max(0.0, total_ms - self.llm_ms), "retrieval_ms": self.retrieval_ms,
            "memory_ms": self.memory_ms, "tools_ms": self.tools_ms, "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "tokens_estimated": self.tokens_estimated, "cost": self.cost,
            "cost_currency": self.cfg.llm["pricing"]["currency"], "context": self.context_report,
            "invalid_citations": self.invalid_citations, "sources_mode": self.sources_mode,
        }

    async def _finalize(self, root) -> None:
        answer = "".join(self.answer_parts).strip()
        metrics = self.metrics()
        pool, ns = self.rt.pool, self.identity.namespace
        async with pool.acquire() as conn:
            async with conn.transaction():
                if self.state == "completed":
                    await conn.execute(
                        "UPDATE messages SET status='completed' WHERE request_id=$1 AND role='user'", self.request_id)
                    await conn.execute(
                        "INSERT INTO messages(namespace, conversation_id, request_id, role, content, status) "
                        "VALUES ($1,$2,$3,'assistant',$4,'completed')", ns, self.conversation_id, self.request_id,
                        answer)
                elif answer:
                    await conn.execute(
                        "INSERT INTO messages(namespace, conversation_id, request_id, role, content, status) "
                        "VALUES ($1,$2,$3,'assistant',$4,'incomplete')", ns, self.conversation_id, self.request_id,
                        answer)
                await conn.execute(
                    "UPDATE requests SET state=$2, state_reason=$3, answer=$4, sources=$5, metrics=$6, "
                    "index_version=$7, finished_at=now() WHERE request_id=$1",
                    self.request_id, self.state, self.reason, answer, self.sources, metrics, self.index_version)
        attrs(root, {"output.value": answer, "nimbus.state": self.state, "nimbus.state_reason": self.reason,
                     "nimbus.sources": self.sources, "nimbus.ttft_ms": metrics["ttft_ms"],
                     "nimbus.total_ms": metrics["total_ms"], "nimbus.llm_calls": self.llm_calls,
                     "nimbus.tool_calls": self.tool_calls, "nimbus.cost": self.cost})
        await self.emit("done", {"request_id": self.request_id, "state": self.state, "reason": self.reason,
                                 "sources": self.sources, "sources_mode": self.sources_mode,
                                 "invalid_citations": self.invalid_citations,
                                 "config_version": self.cfg.version,
                                 "metrics": {k: v for k, v in metrics.items() if k != "context"}})


class EmptyAnswer(Exception):
    pass


def attribute_sources(answer: str, hits: list[Hit], limit: int = 2, min_score: float = 2.0) -> list[str]:
    """Used only when the model cited nothing: documents from the context that lexically support the answer."""
    candidates = [h for h in hits if h.guard.get("decision") != "wrap"]
    if not candidates or not answer.strip():
        return []
    scores = BM25([f"{h.title} {h.text}" for h in candidates]).scores(answer)
    best = max(scores)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [h.ref for score, h in ranked[:limit] if score >= min_score and score >= 0.5 * best]


async def load_history(pool, namespace: str, conversation_id: str, limit: int) -> list[dict]:
    rows = await pool.fetch(
        "SELECT role, content FROM messages WHERE namespace=$1 AND conversation_id=$2 AND status='completed' "
        "ORDER BY message_id DESC LIMIT $3", namespace, conversation_id, limit)
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
