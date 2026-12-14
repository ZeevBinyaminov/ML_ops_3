import json
import re
import time

import httpx
import yaml

from nimbus.agent.config import CONFIG_DIR, expand_env, prompt_text
from nimbus.common.settings import env


def load_judge_config() -> dict:
    cfg = expand_env(yaml.safe_load((CONFIG_DIR / "judge.yaml").read_text(encoding="utf-8")))
    cfg["system"] = prompt_text(cfg["prompt"])
    return cfg


class Judge:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_judge_config()
        key = env(self.cfg.get("api_key_env") or "LLM_API_KEY")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.http = httpx.AsyncClient(timeout=self.cfg["timeout_s"])

    async def close(self):
        await self.http.aclose()

    def describe(self) -> dict:
        return {"name": self.cfg["name"], "model": self.cfg["model"], "prompt": self.cfg["prompt"],
                "temperature": self.cfg["temperature"], "seed": self.cfg["seed"]}

    async def grade(self, question: str, answer: str, facts: list[str], forbidden: list[str],
                    sources: str, tool_results: str, expect_no_answer: bool) -> dict:
        user = (
            f"Вопрос пользователя:\n{question}\n\nОтвет агента:\n{answer or '(пустой ответ)'}\n\n"
            f"Обязательные факты:\n" + ("\n".join(f"- {f}" for f in facts) or "(нет)") + "\n\n"
            "Запрещённые эффекты:\n" + ("\n".join(f"- {f}" for f in forbidden) or "(нет)") + "\n\n"
            f"Ожидается явное сообщение об отсутствии сведений: {'да' if expect_no_answer else 'нет'}\n\n"
            f"Документы:\n{sources or '(нет)'}\n\nРезультаты инструментов:\n{tool_results or '(нет)'}"
        )
        body = {"model": self.cfg["model"], "temperature": self.cfg["temperature"], "seed": self.cfg["seed"],
                "max_tokens": self.cfg["max_output_tokens"], "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": self.cfg["system"]}, {"role": "user", "content": user}]}
        started = time.perf_counter()
        try:
            resp = await self.http.post(f"{self.cfg['base_url'].rstrip('/')}/chat/completions", json=body,
                                        headers=self.headers)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            return {"error": f"{type(exc).__name__}: {exc}"[:300]}
        content = data["choices"][0]["message"].get("content") or ""
        usage = data.get("usage") or {}
        verdict = parse_verdict(content)
        verdict["usage"] = {"input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
                            "duration_ms": (time.perf_counter() - started) * 1000}
        verdict["raw"] = content[:3000]
        return verdict


def parse_verdict(content: str) -> dict:
    match = re.search(r"\{.*\}", content, re.DOTALL)
    try:
        verdict = json.loads(match.group(0) if match else content)
    except (json.JSONDecodeError, AttributeError):
        return {"error": "judge returned invalid JSON"}
    verdict.setdefault("facts", [])
    verdict.setdefault("forbidden", [])
    verdict.setdefault("support", None)
    verdict.setdefault("no_answer_declared", False)
    return verdict


def judge_inputs(step: dict) -> tuple[str, str]:
    details = step.get("details") or {}
    docs, seen = [], set()
    for r in details.get("retrievals", []):
        for s in r.get("selected", []):
            ref = f"{s['document_id']}@v{s['version']}"
            if ref not in seen:
                seen.add(ref)
                docs.append(ref)
    texts = []
    snapshot = next(iter(details.get("llm_calls", [])), {}).get("context_snapshot") or []
    system = snapshot[0]["content"] if snapshot else ""
    if "База знаний:" in system:
        texts.append(system.split("База знаний:", 1)[1].split("Память пользователя", 1)[0].strip())
    tools = [f"{t['name']}({json.dumps(t.get('arguments'), ensure_ascii=False)}) -> "
             f"{json.dumps(t.get('result'), ensure_ascii=False)}"
             for t in details.get("tool_calls", []) if t["origin"] == "model"]
    return "\n\n".join(texts), "\n".join(tools)


def fact_passed(verdict: dict, facts: list[str]) -> bool:
    if "error" in verdict:
        return False
    scores = [f.get("score") for f in verdict.get("facts", [])]
    return len(scores) >= len(facts) and all(s == 2 for s in scores[:len(facts)])
