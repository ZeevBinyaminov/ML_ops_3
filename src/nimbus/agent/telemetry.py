import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult

from nimbus.common.settings import env

PROJECT = "nimbus-support"
OWN_PREFIXES = ("agent.", "llm.", "tool.", "proposal.")
_configured = False


class OwnSpansOnly(SpanProcessor):
    def __init__(self, inner: SpanProcessor):
        self.inner = inner

    def on_start(self, span, parent_context=None):
        if span.name.startswith(OWN_PREFIXES):
            self.inner.on_start(span, parent_context)

    def on_end(self, span):
        if span.name.startswith(OWN_PREFIXES):
            self.inner.on_end(span)

    def shutdown(self):
        self.inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000):
        return self.inner.force_flush(timeout_millis)


class JsonlSpanExporter(SpanExporter):
    def __init__(self, directory: str):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: list[ReadableSpan]) -> SpanExportResult:
        path = self.dir / f"spans-{datetime.now(timezone.utc):%Y%m%d}.jsonl"
        lines = []
        for s in spans:
            ctx = s.get_span_context()
            lines.append(json.dumps({
                "trace_id": f"{ctx.trace_id:032x}", "span_id": f"{ctx.span_id:016x}",
                "parent_id": f"{s.parent.span_id:016x}" if s.parent else None,
                "name": s.name, "start_ns": s.start_time, "end_ns": s.end_time,
                "duration_ms": (s.end_time - s.start_time) / 1e6 if s.end_time else None,
                "status": s.status.status_code.name, "attributes": dict(s.attributes or {}),
                "events": [{"name": e.name, "attributes": dict(e.attributes or {})} for e in s.events],
            }, ensure_ascii=False, default=str))
        with self._lock, path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


def setup_tracing(service_name: str = "nimbus-agent") -> None:
    global _configured
    if _configured:
        return
    provider = TracerProvider(resource=Resource.create({
        "service.name": service_name, "openinference.project.name": PROJECT}))
    endpoint = env("OTLP_ENDPOINT")
    if endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(OwnSpansOnly(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))))
    file_dir = env("TRACE_FILE_DIR")
    if file_dir:
        provider.add_span_processor(OwnSpansOnly(
            BatchSpanProcessor(JsonlSpanExporter(file_dir), schedule_delay_millis=1000)))
    trace.set_tracer_provider(provider)
    _configured = True


def shutdown_tracing() -> None:
    provider = trace.get_tracer_provider()
    if hasattr(provider, "shutdown"):
        provider.shutdown()


tracer = trace.get_tracer("nimbus")


def attrs(span, values: dict) -> None:
    for key, value in values.items():
        if value is None:
            continue
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, ensure_ascii=False, default=str)
        span.set_attribute(key, value)


def current_trace_id() -> str:
    return f"{trace.get_current_span().get_span_context().trace_id:032x}"
