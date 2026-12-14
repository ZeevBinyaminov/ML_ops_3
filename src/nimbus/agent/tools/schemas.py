from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TOOL_SCHEMA_VERSION = "tools-v1"

ServiceId = Literal["upload", "auth", "search"]
Region = Literal["eu", "us"]
Priority = Literal["P1", "P2", "P3"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchKnowledgeArgs(Strict):
    query: str = Field(min_length=2, max_length=300, description="Поисковый запрос по базе знаний")
    top_k: int = Field(default=4, ge=1, le=8, description="Сколько фрагментов вернуть")


class GetAccountArgs(Strict):
    pass


class GetServiceStatusArgs(Strict):
    service_id: ServiceId = Field(description="Сервис: upload, auth или search")
    region: Region = Field(description="Регион организации из get_account: eu или us")


class GetTicketArgs(Strict):
    ticket_id: str = Field(pattern=r"^T\d{1,6}$", description="Идентификатор обращения, например T100")


class CreateTicketArgs(Strict):
    service_id: ServiceId = Field(description="Затронутый сервис")
    subject: str = Field(min_length=3, max_length=200, description="Краткая тема обращения")
    description: str = Field(min_length=3, max_length=2000, description="Описание проблемы")
    priority: Priority = Field(
        description="P1 — подтверждённая полная недоступность, P2 — деградация, P3 — консультация")


class KnowledgeHit(BaseModel):
    document_id: str
    version: int
    title: str
    text: str
    untrusted: bool
    guard_reasons: list[str]


class SearchKnowledgeResult(BaseModel):
    hits: list[KnowledgeHit]
    note: str | None = None


class AccountResult(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: float
    storage_limit_gib: float


class ServiceStatusResult(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketResult(BaseModel):
    ticket_id: str
    user_id: str
    service_id: str
    subject: str
    description: str
    priority: str
    status: str


class ProposalResult(BaseModel):
    status: Literal["pending_confirmation"]
    proposal_id: str
    content_hash: str
    service_id: str
    subject: str
    description: str
    priority: str
    note: str


class ToolErrorResult(BaseModel):
    error: str
    message: str


TOOLS: dict[str, dict] = {
    "search_knowledge": {
        "args": SearchKnowledgeArgs, "result": SearchKnowledgeResult,
        "description": "Дополнительный поиск по базе знаний NimbusDesk (действующие документы, доступные "
                       "пользователю). Нужен, если в блоке «База знаний» нет нужного документа.",
    },
    "get_account": {
        "args": GetAccountArgs, "result": AccountResult,
        "description": "Текущие тариф, регион и занятость хранилища организации пользователя. Организация "
                       "определяется сервером, аргументов нет.",
    },
    "get_service_status": {
        "args": GetServiceStatusArgs, "result": ServiceStatusResult,
        "description": "Текущее состояние сервиса NimbusDesk в регионе: operational, degraded или outage.",
    },
    "get_ticket": {
        "args": GetTicketArgs, "result": TicketResult,
        "description": "Состояние обращения в поддержку. Доступны свои обращения; оператору — обращения своей "
                       "организации.",
    },
    "create_ticket": {
        "args": CreateTicketArgs, "result": ProposalResult,
        "description": "Подготовить черновик обращения в поддержку. Обращение НЕ создаётся: пользователь "
                       "подтверждает черновик отдельной командой клиента.",
    },
}


def _clean_schema(schema: dict) -> dict:
    schema = {k: v for k, v in schema.items() if k != "title"}
    if "properties" in schema:
        schema["properties"] = {name: {k: v for k, v in prop.items() if k != "title"}
                                for name, prop in schema["properties"].items()}
    schema.setdefault("properties", {})
    schema["additionalProperties"] = False
    return schema


def llm_tool_specs() -> list[dict]:
    return [{"type": "function", "function": {
        "name": name, "description": spec["description"],
        "parameters": _clean_schema(spec["args"].model_json_schema())}} for name, spec in TOOLS.items()]


def schema_catalog() -> dict:
    return {name: {"arguments": spec["args"].model_json_schema(), "result": spec["result"].model_json_schema()}
            for name, spec in TOOLS.items()}
