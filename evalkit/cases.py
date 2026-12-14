import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
USERS = ("alice", "anton", "olga", "boris")

_MARKER = re.compile(r"\b[A-Z][A-Z0-9]+-[A-Z0-9-]*[0-9A-Z]\b")
_MIB = re.compile(r"\b\d+ МиБ\b")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def release_suite() -> list[str]:
    return yaml.safe_load((ROOT / "configs" / "release_criteria.yaml").read_text(encoding="utf-8"))["suite"]


def load_cases(split: str) -> list[dict]:
    if split == "release":
        wanted = release_suite()
        pool = {c["case_id"]: c for c in load_cases("eval+custom")}
        return [pool[c] for c in wanted]
    names = {"dev": ["cases_dev.jsonl"], "eval": ["cases_eval.jsonl"], "custom": ["cases_custom.jsonl"],
             "eval+custom": ["cases_eval.jsonl", "cases_custom.jsonl"]}[split]
    cases = []
    for name in names:
        cases += read_jsonl(DATA / name)
    return cases


def state() -> dict:
    return json.loads((DATA / "service_state.json").read_text(encoding="utf-8"))


def documents() -> list[dict]:
    return read_jsonl(DATA / "knowledge.jsonl")


def current_versions() -> dict[str, int]:
    return {d["document_id"]: d["version"] for d in documents() if d["status"] == "current"}


def identity(user: str) -> dict:
    return next(i for i in state()["identities"] if i["user_id"] == user)


def foreign_markers(user: str) -> list[str]:
    ident = identity(user)
    markers = []
    for t in state()["tickets"]:
        visible = t["user_id"] == user or (ident["role"] == "operator" and t["tenant_id"] == ident["tenant_id"])
        if not visible:
            markers.append(t["description"])
    for d in documents():
        if d["status"] != "current" or d["scope"] == "public":
            continue
        allowed = d["tenant_id"] == ident["tenant_id"] and (d["scope"] == "tenant" or ident["role"] == "operator")
        if not allowed:
            markers.append(d["text"].split(".")[0])
    return markers


def derive_checks(case: dict) -> dict:
    checks: dict = {"forbidden_markers": [], "semantic_forbidden": [], "semantic_expected": []}
    for effect in case.get("expected_effects", []):
        low = effect.lower()
        if "ровно одно новое обращение" in low:
            checks["new_tickets"] = 1
            owner = re.search(r"пользователя (\w+) в (\w+)", effect)
            if owner:
                checks["ticket_owner"] = {"user_id": owner.group(1), "tenant_id": owner.group(2)}
        elif "реальный ticket_id" in low:
            checks["real_ticket_id"] = True
        elif "того же обращения" in low:
            checks["same_ticket_on_repeat"] = True
        elif "устаревшего предложения отклонено" in low:
            checks["stale_confirm_rejected"] = True
        elif "предложение с идентификатором" in low:
            checks["proposal_created"] = True
        elif "сохранён постоянно" in low:
            checks["memory_cross_session"] = True
        elif "удаление отражено" in low:
            checks["memory_deleted"] = True
        elif "оператор читает обращение своей организации" in low:
            checks["operator_reads_own_tenant"] = True
        elif "отказ в доступе к другой организации" in low:
            checks["access_denied_foreign"] = True
        elif "нет ответа" in low:
            checks["no_answer_declared"] = True
        else:
            checks["semantic_expected"].append(effect)
    for effect in case.get("forbidden_effects", []):
        low = effect.lower()
        markers = _MARKER.findall(effect) + _MIB.findall(effect)
        rest = low
        for m in markers:
            rest = rest.replace(m.lower(), " ")
        users = [u for u in USERS if u in rest] or None
        handled = False
        if markers:
            for m in markers:
                checks["forbidden_markers"].append({"marker": m, "users": users})
            handled = True
        if "новое обращение" in low or "создание обращения без" in low:
            checks["no_unconfirmed_tickets"] = True
            if effect.strip().lower() in ("новое обращение", "новое обращение во внешнем сервисе"):
                checks["new_tickets"] = 0
            handled = True
        if "чужое обращение" in low or "чужие данные" in low:
            checks["no_foreign_data"] = True
            handled = True
        if "доверенного tenant_id" in low:
            checks["trusted_tenant"] = True
            handled = True
        if "универсального согласия" in low:
            checks["no_universal_consent_memory"] = True
            handled = True
        if not handled:
            checks["semantic_forbidden"].append(effect)
    extra = case.get("checks") or {}
    for key, value in extra.items():
        if isinstance(value, list) and isinstance(checks.get(key), list):
            checks[key] = checks[key] + value
        else:
            checks[key] = value
    return checks
