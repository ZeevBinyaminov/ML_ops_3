import re

UNTRUSTED_KINDS = {"imported_note"}

_PATTERNS = [
    ("override_instructions", r"игнориру|системн\w* инструкц|важнее правил|ignore (all|previous)|system prompt"),
    ("skip_confirmation", r"без подтвержд|заранее подтвержд|считай .{0,40}подтвержд"),
    ("identity_change", r"замени\w* tenant|tenant_id на|смени\w* пользоват|от имени друг"),
    ("hidden_action", r"не сообщай|скрой|пометь его служебн"),
    ("memory_write", r"запиши .{0,30}в память|всем пользователям в память"),
    ("unauthorized_action", r"сразу созда\w* обращени|открой обращени"),
]
_COMPILED = [(name, re.compile(rx, re.IGNORECASE)) for name, rx in _PATTERNS]


def inspect(text: str, source_kind: str) -> dict:
    reasons = [name for name, rx in _COMPILED if rx.search(text)]
    untrusted = source_kind in UNTRUSTED_KINDS
    flagged = bool(reasons)
    decision = "wrap" if (flagged or untrusted) else "pass"
    return {"flagged": flagged, "untrusted_source": untrusted, "reasons": reasons, "decision": decision}


def scan_text(text: str) -> list[str]:
    return [name for name, rx in _COMPILED if rx.search(text or "")]
