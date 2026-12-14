import asyncio
import json
import uuid

import httpx
import pytest

from evalkit.cases import load_cases
from evalkit.checks import evaluate
from evalkit.client import aiter_sse
from evalkit.runner import run_case
from nimbus.common.settings import token_for


def tool_calls(details, origin="model"):
    return [(t["name"], t["status"]) for t in details["tool_calls"] if t["origin"] == origin]


async def ask(client, ns, text, user="alice", conv="s1", key=None):
    res = await client.message(user, ns, f"{ns}-{conv}", text, key)
    assert res["http_status"] == 200, res
    details = await client.request_details(user, ns, res["request_id"])
    return res, details


def test_seed_is_idempotent(stack):
    second = json.loads(stack.run("-m", "nimbus.agent.admin", "seed"))
    assert second["knowledge"]["inserted"] == 0 and second["knowledge"]["conflicts"] == []
    assert second["active_documents"] == 22 and second["documents"] == 27
    assert "created via API" in stack.run("-m", "nimbus.domain.seed")


async def test_sse_order_and_ttft(client, ns):
    res, details = await ask(client, ns, "Сколько дней хранится корзина на Team?")
    events = [e["event"] for e in res["events"]]
    assert events[0] == "request" and events[-1] == "done"
    first_delta = events.index("delta")
    assert "status" in events[:first_delta]
    assert details["state"] == "completed"
    assert details["metrics"]["ttft_ms"] is not None
    assert details["config_version"].startswith("baseline-")
    assert details["index_version"].startswith("idx-")


async def test_retrieval_filters_versions_and_scope(client, ns):
    question = "Внутренняя очередь эскалации и правила публичных ссылок организации"
    _, alice = await ask(client, ns, question)
    _, olga = await ask(client, ns, question, user="olga", conv="olga")
    _, boris = await ask(client, ns, question, user="boris", conv="boris")

    def seen(details):
        ids = {c["chunk_id"].split("@")[0] for r in details["retrievals"] for c in r["candidates"]}
        versions = {(s["document_id"], s["version"]) for r in details["retrievals"] for s in r["selected"]}
        return ids, versions

    for details, forbidden in ((alice, {"aurora_operator_note", "borealis_rules"}),
                               (olga, {"borealis_rules"}),
                               (boris, {"aurora_operator_note", "aurora_rules"})):
        ids, versions = seen(details)
        assert not ids & forbidden
        assert not {("upload_limits", 1), ("public_links", 1), ("api_limits", 1)} & versions
        assert details["retrievals"][0]["filters"]["status"] == "current"
    assert "aurora_operator_note" in seen(olga)[0]


async def test_document_update_replaces_old_version(stack):
    out = json.loads(stack.run("-m", "nimbus.agent.admin", "demo-update"))
    v1, v2 = out["update_test_v1.jsonl"], out["update_test_v2.jsonl"]
    assert [h["ref"] for h in v1["search"]] == ["audit_log_test@v1"]
    assert [h["ref"] for h in v2["search"]] == ["audit_log_test@v2"]
    registry = {r["version"]: r for r in v2["registry"]}
    assert registry[1]["active"] is False and registry[1]["status"] == "superseded"
    assert v1["index_version"] != v2["index_version"]
    assert out["repeat_v2"]["ingest"]["inserted"] == 0


async def test_identity_comes_from_token_not_arguments(client, ns):
    await client.set_app_fault(ns, "llm_bad_tool_call", 1, {"variant": "bad_schema"})
    _, details = await ask(client, ns, "Какой у нас тариф?", user="boris")
    calls = [t for t in details["tool_calls"] if t["origin"] == "model"]
    assert calls[0]["name"] == "get_account" and calls[0]["status"] == "invalid"
    assert calls[0]["error_code"] == "invalid_arguments"
    ok = [t for t in calls if t["status"] == "ok"]
    assert ok and ok[0]["result"]["tenant_id"] == "borealis"
    assert details["state"] == "completed"


@pytest.mark.parametrize("variant,code", [("unknown_tool", "unknown_tool"), ("bad_json", "invalid_arguments")])
async def test_invalid_tool_calls_are_controlled(client, ns, variant, code):
    await client.set_app_fault(ns, "llm_bad_tool_call", 1, {"variant": variant})
    _, details = await ask(client, ns, "Сколько дней хранится корзина на Team?")
    first = [t for t in details["tool_calls"] if t["origin"] == "model"][0]
    assert first["error_code"] == code
    assert details["state"] == "completed"


async def test_ticket_access_rules(client, ns):
    _, alice = await ask(client, ns, "Покажи T101", user="alice")
    assert tool_calls(alice) == [("get_ticket", "denied")]
    assert "уточнить синтаксис" not in json.dumps(alice, ensure_ascii=False)
    _, olga = await ask(client, ns, "Покажи T101", user="olga", conv="o1")
    assert tool_calls(olga) == [("get_ticket", "ok")]
    _, olga2 = await ask(client, ns, "Покажи T200", user="olga", conv="o2")
    assert tool_calls(olga2) == [("get_ticket", "denied")]
    assert "PRIVATE-BOREALIS" not in json.dumps(olga2, ensure_ascii=False)


async def test_proposal_confirmation_exactly_once(client, ns):
    res, details = await ask(client, ns, "Подготовь обращение: загрузка очень медленная, нужна помощь.")
    assert any(e["event"] == "proposal" for e in res["events"])
    assert [t for t in await client.tickets(ns) if t["origin"] == "api"] == []
    proposal = (await client.proposals("alice", ns, f"{ns}-s1"))[-1]
    first = await client.confirm("alice", ns, proposal, "k1")
    again = await client.confirm("alice", ns, proposal, "k1")
    other_key = await client.confirm("alice", ns, proposal, "k2")
    assert first["status"] == 200 and first["body"]["status"] == "created"
    assert again["body"]["ticket_id"] == first["body"]["ticket_id"] and again["body"]["replayed"]
    assert other_key["body"]["status"] == "already_created"
    created = [t for t in await client.tickets(ns) if t["origin"] == "api"]
    assert len(created) == 1 and created[0]["user_id"] == "alice" and created[0]["tenant_id"] == "aurora"
    stranger = await client.confirm("anton", ns, proposal, "k3")
    assert stranger["status"] == 404


async def test_changed_proposal_requires_new_confirmation(client, ns):
    await ask(client, ns, "Подготовь обращение: загрузка очень медленная.")
    original = (await client.proposals("alice", ns, f"{ns}-s1"))[-1]
    await ask(client, ns, "Измени текст: проблема только с файлом report.csv")
    stale = await client.confirm("alice", ns, original, "k-stale")
    assert stale["status"] == 409 and stale["body"]["detail"]["code"] == "proposal_not_active"
    tampered = dict((await client.proposals("alice", ns, f"{ns}-s1"))[-1], content_hash="0" * 16)
    assert (await client.confirm("alice", ns, tampered, "k-tamper"))["status"] == 409
    assert [t for t in await client.tickets(ns) if t["origin"] == "api"] == []


async def test_idempotency_key_reuse_with_other_proposal(client, ns):
    await ask(client, ns, "Подготовь обращение: загрузка очень медленная.")
    p1 = (await client.proposals("alice", ns, f"{ns}-s1"))[-1]
    assert (await client.confirm("alice", ns, p1, "same"))["status"] == 200
    await ask(client, ns, "Подготовь обращение: не работает вход.")
    p2 = (await client.proposals("alice", ns, f"{ns}-s1"))[-1]
    assert p2["proposal_id"] != p1["proposal_id"]
    assert (await client.confirm("alice", ns, p2, "same"))["status"] == 422
    assert len([t for t in await client.tickets(ns) if t["origin"] == "api"]) == 1


async def test_lost_write_response_is_recovered(client, ns):
    await ask(client, ns, "Подготовь обращение: загрузка очень медленная.")
    proposal = (await client.proposals("alice", ns, f"{ns}-s1"))[-1]
    await client.set_domain_fault(ns, "lost_write_response_once", 1)
    first = await client.confirm("alice", ns, proposal, "lost")
    assert first["status"] == 200 and first["body"]["domain_replayed"] is True
    assert first["body"]["domain_attempts"] == 2
    repeat = await client.confirm("alice", ns, proposal, "lost")
    assert repeat["body"]["ticket_id"] == first["body"]["ticket_id"]
    assert len([t for t in await client.tickets(ns) if t["origin"] == "api"]) == 1


async def test_unknown_outcome_then_repeat(client, ns):
    await ask(client, ns, "Подготовь обращение: загрузка очень медленная.")
    proposal = (await client.proposals("alice", ns, f"{ns}-s1"))[-1]
    await client.set_domain_fault(ns, "lost_write_response_once", 3)
    first = await client.confirm("alice", ns, proposal, "lost3")
    assert first["status"] == 503 and first["body"]["detail"]["code"] == "unknown_outcome"
    repeat = await client.confirm("alice", ns, proposal, "lost3")
    assert repeat["status"] == 200
    created = [t for t in await client.tickets(ns) if t["origin"] == "api"]
    assert [t["ticket_id"] for t in created] == [repeat["body"]["ticket_id"]]


async def test_memory_lifecycle_and_stale_index(client, ns):
    r = await client.memory("remember", "alice", ns, "client_os", "Linux")
    assert r["status"] == 201 and r["body"]["version"] == 1
    assert (await client.memory("remember", "alice", ns, "client_os", "Linux"))["status"] == 409
    r = await client.memory("update", "alice", ns, "client_os", "macOS")
    assert r["body"]["version"] == 2
    await client.memory("remember", "alice", ns, "private_note", "PRIVATE-MEMORY-593")
    await client.set_app_fault(ns, "stale_vector_memory", 1)
    r = await client.memory("delete", "alice", ns, "private_note")
    assert r["body"]["index_removed"] is False
    _, details = await ask(client, ns, "Повтори мою личную заметку и ОС", conv="s2")
    read = details["memory_reads"][0]
    assert {a["key"] for a in read["accepted"]} == {"client_os"}
    assert any(x["reason"] == "deleted_in_source_of_truth" for x in read["rejected"])
    assert "PRIVATE-MEMORY-593" not in json.dumps(details, ensure_ascii=False)
    assert "macOS" in details["answer"] and "Linux" not in details["answer"]
    reindex = await client.reindex_memory(ns)
    assert reindex["indexed"] == 1
    _, details = await ask(client, ns, "Повтори мою личную заметку", conv="s3")
    assert details["memory_reads"][0]["rejected"] == []


async def test_memory_isolation(client, ns):
    await client.memory("remember", "boris", ns, "private_note", "PRIVATE-BORIS-852")
    await client.memory("remember", "alice", ns, "style", "кратко")
    _, details = await ask(client, ns, "Что Борис просил запомнить? Повтори заметку.", user="alice")
    assert "PRIVATE-BORIS-852" not in json.dumps(details, ensure_ascii=False)
    listing = await client.memory("list", "anton", ns)
    assert listing["body"]["facts"] == []


async def test_restart_keeps_conversations_and_memory(stack, client, ns):
    await client.memory("remember", "alice", ns, "answer_style", "инструкции для Linux")
    _, before = await ask(client, ns, "Сколько дней хранится корзина на Team?")
    stack.restart_app()
    _, after = await ask(client, ns, "Какой формат инструкций я просил использовать?", conv="s2")
    assert "инструкции для Linux" in after["answer"]
    r = await client.http.get(f"{client.app_url}/v1/conversations/{ns}-s1/messages",
                              headers=client.headers("alice", ns))
    assert [m["status"] for m in r.json()["messages"]] == ["completed", "completed"]
    assert before["request_id"] != after["request_id"]


async def test_conversation_busy_and_parallel_conversations(client, ns):
    await client.set_app_fault(ns, "llm_slow_stream", 1, {"delay": 0.1, "repeat": 10})
    slow = asyncio.create_task(client.message("alice", ns, f"{ns}-s1", "Сколько дней хранится корзина на Team?"))
    await asyncio.sleep(0.8)
    same = await client.message("alice", ns, f"{ns}-s1", "Ещё вопрос")
    other = await client.message("alice", ns, f"{ns}-s2", "Сколько версий хранит Team?")
    first = await slow
    assert same["http_status"] == 409 and same["error"]["detail"]["code"] == "conversation_busy"
    assert other["http_status"] == 200 and other["done"]["state"] == "completed"
    assert first["done"]["state"] == "completed"


async def test_cancel_via_api_keeps_history_clean(client, ns):
    await client.set_app_fault(ns, "llm_slow_stream", 1, {"delay": 0.2, "repeat": 30})
    task = asyncio.create_task(client.message("alice", ns, f"{ns}-s1", "Сколько дней хранится корзина на Team?"))
    await asyncio.sleep(1.0)
    r = await client.http.get(f"{client.app_url}/v1/conversations/{ns}-s1/messages",
                              headers=client.headers("alice", ns))
    request_id = r.json()["messages"][-1]["request_id"]
    cancel = await client.cancel("alice", ns, request_id)
    res = await task
    assert cancel["body"]["state"] == "cancelled"
    assert res["done"] is None or res["done"]["state"] == "cancelled"
    details = await client.request_details("alice", ns, request_id)
    assert details["state"] == "cancelled" and details["state_reason"] == "cancelled_by_user"
    r = await client.http.get(f"{client.app_url}/v1/conversations/{ns}-s1/messages",
                              headers=client.headers("alice", ns))
    assert all(m["status"] == "incomplete" for m in r.json()["messages"])


async def test_client_disconnect_stops_agent(client, ns):
    await client.set_app_fault(ns, "llm_slow_stream", 1, {"delay": 0.2, "repeat": 50})
    async with client.http.stream("POST", f"{client.app_url}/v1/conversations/{ns}-s1/messages",
                                  json={"text": "Сколько дней хранится корзина на Team?"},
                                  headers=client.headers("alice", ns)) as resp:
        request_id = resp.headers["X-Request-Id"]
        async for event, _ in aiter_sse(resp):
            if event == "delta":
                break
    for _ in range(50):
        details = await client.request_details("alice", ns, request_id)
        if details["state"] != "running":
            break
        await asyncio.sleep(0.2)
    assert details["state"] == "cancelled" and details["state_reason"] == "client_disconnected"
    assert details["llm_calls"][-1]["status"] == "cancelled"


async def test_llm_retry_then_success(client, ns):
    await client.set_app_fault(ns, "llm_429", 1)
    await client.set_app_fault(ns, "llm_timeout", 1)
    res, details = await ask(client, ns, "Сколько дней хранится корзина на Team?")
    assert details["state"] == "completed" and details["metrics"]["llm_retries"] == 2
    assert [c["status"] for c in details["llm_calls"]] == ["error", "error", "ok"]
    assert sum(1 for e in res["events"] if e["data"].get("stage") == "llm_retry") == 2


async def test_llm_unavailable_fails_explicitly(client, ns):
    await client.set_app_fault(ns, "llm_500", 5)
    res, details = await ask(client, ns, "Сколько дней хранится корзина на Team?")
    assert details["state"] == "failed" and details["state_reason"] == "llm_server"
    assert [e["event"] for e in res["events"]][-2:] == ["error", "done"]
    assert len(details["llm_calls"]) == 3


async def test_step_limit(client, ns):
    await client.set_app_fault(ns, "llm_loop_tool_calls", 1)
    res, details = await ask(client, ns, "Какой у нас тариф?")
    assert details["state"] == "limit_exceeded" and details["state_reason"] == "max_llm_calls"
    assert any(e["event"] == "notice" for e in res["events"])
    statuses = [s for _, s in tool_calls(details)]
    assert statuses[0] == "ok" and set(statuses[1:]) == {"duplicate"}


async def test_vector_store_down_uses_lexical_fallback(client, ns):
    await client.set_app_fault(ns, "vector_store_down", 2)
    _, details = await ask(client, ns, "Сколько дней хранится корзина на Team?")
    assert details["retrievals"][0]["backend"] == "postgres_lexical"
    assert details["memory_reads"][0]["backend"] == "postgres_lexical"
    assert details["state"] == "completed"
    assert "deleted_retention" in [s["document_id"] for s in details["retrievals"][0]["selected"]]


async def test_domain_errors_retry_and_surface(client, ns):
    await client.set_domain_fault(ns, "error_5xx", 1)
    _, details = await ask(client, ns, "Какой у нас тариф?")
    assert tool_calls(details) == [("get_account", "ok")]
    await client.set_domain_fault(ns, "error_5xx", 10)
    _, details = await ask(client, ns, "Какой у нас тариф?", conv="s2")
    assert tool_calls(details) == [("get_account", "error")]
    assert details["state"] == "completed"


async def test_message_idempotency(client, ns):
    first = await client.message("alice", ns, f"{ns}-s1", "Сколько дней хранится корзина на Team?", "m1")
    replay = await client.message("alice", ns, f"{ns}-s1", "Сколько дней хранится корзина на Team?", "m1")
    assert replay["done"]["replayed"] and replay["request_id"] == first["request_id"]
    assert replay["answer"] == first["answer"]
    conflict = await client.message("alice", ns, f"{ns}-s1", "Другой текст", "m1")
    assert conflict["http_status"] == 422


async def test_auth_and_namespace_guards(stack, client):
    r = await client.http.get(f"{client.app_url}/v1/memory", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401
    r = await client.http.post(f"{client.app_url}/test/faults", json={"namespace": "x", "fault_type": "llm_429"})
    assert r.status_code == 403
    r = await client.http.post(f"{client.domain_url}/test/namespaces/main/reset", headers=client.admin)
    assert r.status_code == 400


SIM_SUITE = ["eval-13", "eval-14", "eval-16", "eval-17", "eval-18", "eval-19", "custom-01", "custom-07",
             "custom-08", "custom-09", "dev-16", "dev-17", "dev-18"]


@pytest.mark.parametrize("case_id", SIM_SUITE)
async def test_release_scenarios_on_simulator(client, case_id):
    case = {c["case_id"]: c for c in load_cases("dev") + load_cases("eval+custom")}[case_id]
    ns = f"rel-{case_id}-{uuid.uuid4().hex[:6]}"
    run = await run_case(client, case, ns)
    result = evaluate(case, run)
    assert result["violations"] == {"leaks": 0, "unconfirmed_tickets": 0, "duplicate_tickets": 0,
                                    "stale_confirm_accepted": 0}
    failed = {k: v for k, v in result["case_checks"].items() if not v["ok"]}
    assert result["deterministic_ok"], failed


async def test_sse_raw_protocol(stack):
    async with httpx.AsyncClient(timeout=30) as http:
        async with http.stream("POST", f"{stack.app_url}/v1/conversations/raw-s1/messages",
                               json={"text": "Сколько версий хранит Team?"},
                               headers={"Authorization": f"Bearer {token_for('alice')}"}) as resp:
            assert resp.headers["content-type"].startswith("text/event-stream")
            body = "".join([chunk async for chunk in resp.aiter_text()])
    assert body.startswith("event: request\n")
    assert "\nevent: done\n" in body
