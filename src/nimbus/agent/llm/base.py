import json
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Protocol

TextCallback = Callable[[str], Awaitable[None]]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class LLMResult:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    tokens_estimated: bool = False
    ttft_ms: float | None = None
    duration_ms: float = 0.0


class LLMError(Exception):
    def __init__(self, kind: str, message: str, retryable: bool, retry_after: float | None = None,
                 status: int | None = None):
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after
        self.status = status


class LLMProvider(Protocol):
    model: str

    async def stream(self, messages: list[dict], tools: list[dict], params: dict,
                     on_text: TextCallback) -> LLMResult: ...

    async def health(self) -> dict: ...


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 2) // 3)


def estimate_messages_tokens(messages: list[dict], tools: list[dict] | None = None) -> int:
    total = sum(estimate_tokens(m.get("content") or "") + 4 for m in messages)
    for m in messages:
        for tc in m.get("tool_calls") or []:
            total += estimate_tokens(json.dumps(tc, ensure_ascii=False))
    if tools:
        total += estimate_tokens(json.dumps(tools, ensure_ascii=False))
    return total
