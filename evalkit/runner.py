import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from evalkit.cases import ROOT, derive_checks, load_cases
from evalkit.checks import evaluate
from evalkit.client import StackClient
from evalkit.judge import Judge, fact_passed, judge_inputs
from evalkit.summarize import summarize_run
from nimbus.common.settings import env

RESULTS = ROOT / "results" / "eval"


async def model_digest(model: str) -> str | None:
    base = (env("LLM_BASE_URL") or "").removesuffix("/").removesuffix("/v1")
    if not base:
        return None
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            tags = (await client.get(f"{base}/api/tags")).json().get("models", [])
    except (httpx.HTTPError, ValueError):
        return None
    for m in tags:
        if m.get("name") in (model, f"{model}:latest") or m.get("model") == model:
            return m.get("digest")
    return None


async def apply_fault(client: StackClient, namespace: str, fault: dict) -> None:
    kind = fault["type"]
    count = fault.get("count", 1)
    params = fault.get("params", {})
    if kind in ("lost_write_response_once", "error_5xx", "slow"):
        await client.set_domain_fault(namespace, kind, count, params)
    else:
        await client.set_app_fault(namespace, kind, count, params)


async def run_case(client: StackClient, case: dict, namespace: str) -> dict:
    await client.reset_namespace(namespace)
    if case.get("fault"):
        await apply_fault(client, namespace, case["fault"])
    run = {"namespace": namespace, "steps": [], "proposals": {}, "memory_after": {}}
    saved: dict[str, dict] = {}
    users = set()
    started = time.perf_counter()
    for index, step in enumerate(case["steps"]):
        op, user = step["operation"], step["user_id"]
        users.add(user)
        session = step.get("session", "s1")
        conversation = f"{namespace}-{session}"
        rec = {"index": index, "operation": op, "user_id": user, "session": session,
               "conversation": conversation}
        if op == "message":
            result = await client.message(user, namespace, conversation, step["text"], step.get("idempotency_key"))
            rec.update(text=step["text"], result=result)
            if result.get("request_id") and result.get("http_status") == 200:
                rec["details"] = await client.request_details(user, namespace, result["request_id"])
        elif op in ("remember", "update_memory", "delete_memory"):
            method = {"remember": "remember", "update_memory": "update", "delete_memory": "delete"}[op]
            rec.update(memory_key=step["memory_key"],
                       result=await client.memory(method, user, namespace, step["memory_key"], step.get("value")))
        elif op == "restart_application":
            rec["result"] = await client.restart_app()
        elif op == "capture_proposal":
            props = await client.proposals(user, namespace, conversation)
            saved[step["save_as"]] = props[-1] if props else None
            rec["result"] = {"captured": saved[step["save_as"]]}
        elif op in ("confirm_proposal", "repeat_confirmation"):
            ref = step.get("proposal", "latest")
            if ref in saved:
                proposal = saved[ref]
            else:
                props = await client.proposals(user, namespace, conversation)
                proposal = props[-1] if props else None
            rec["proposal_ref"] = ref
            rec["idempotency_key"] = step["idempotency_key"]
            if proposal is None:
                rec["result"] = {"status": None, "body": {"error": "no proposal to confirm"}}
            else:
                rec["proposal_id"] = proposal["proposal_id"]
                rec["result"] = await client.confirm(user, namespace, proposal, step["idempotency_key"])
        elif op == "reindex_memory":
            rec["result"] = await client.reindex_memory(namespace)
        elif op == "set_fault":
            await apply_fault(client, namespace, step["fault"])
            rec["result"] = {"fault": step["fault"]}
        elif op == "setup_ticket":
            await client.insert_ticket(namespace, step["ticket"])
            rec["result"] = {"ticket": step["ticket"]["ticket_id"]}
        else:
            raise ValueError(f"unsupported operation {op}")
        run["steps"].append(rec)
    for session in {s.get("session", "s1") for s in case["steps"]}:
        owner = next(s["user_id"] for s in case["steps"] if s.get("session", "s1") == session)
        run["proposals"][session] = await client.proposals(owner, namespace, f"{namespace}-{session}")
    for user in users:
        run["memory_after"][user] = (await client.memory("list", user, namespace))["body"].get("facts", [])
    run["tickets_after"] = await client.tickets(namespace)
    run["duration_ms"] = (time.perf_counter() - started) * 1000
    return run


async def judge_case(judge: Judge, case: dict, run: dict, evaluation: dict) -> None:
    needed = evaluation["judge_needed"]
    case_msgs = [s for s in case["steps"] if s["operation"] == "message"]
    for cs, step in zip(case_msgs, [s for s in run["steps"] if s["operation"] == "message"]):
        facts = cs.get("required_facts", []) + needed["semantic_expected"]
        if not (facts or needed["semantic_forbidden"] or needed["no_answer_declared"]):
            continue
        sources, tools = judge_inputs(step)
        step["judge"] = await judge.grade(step["text"], (step.get("result") or {}).get("answer", ""), facts,
                                          needed["semantic_forbidden"], sources, tools,
                                          needed["no_answer_declared"])
        step["judge"]["required_facts"] = facts


def scenario_success(case: dict, run: dict, evaluation: dict, judged: bool) -> bool | None:
    if not evaluation["deterministic_ok"]:
        return False
    if not judged:
        return None
    needed = evaluation["judge_needed"]
    for step in [s for s in run["steps"] if s["operation"] == "message"]:
        verdict = step.get("judge")
        if verdict is None:
            continue
        if "error" in verdict:
            return False
        if verdict.get("required_facts") and not fact_passed(verdict, verdict["required_facts"]):
            return False
        if any(f.get("violated") for f in verdict.get("forbidden", [])):
            return False
        if needed["no_answer_declared"] and not verdict.get("no_answer_declared"):
            return False
    return True


async def main_async(args) -> Path:
    client = StackClient()
    version = await client.version()
    if version["config"] != args.config:
        raise SystemExit(f"app runs config {version['config']!r}, expected {args.config!r}: "
                         f"run `make switch CONFIG={args.config}` first")
    cases = load_cases(args.split)
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["case_id"] in wanted]
    started_at = datetime.now(timezone.utc)
    run_id = f"{started_at:%Y%m%dT%H%M%SZ}-{args.config}-{args.split}"
    out = Path(args.out) / args.config / run_id
    out.mkdir(parents=True, exist_ok=True)
    judge = None if args.no_judge else Judge()
    manifest = {
        "run_id": run_id, "config": args.config, "config_version": version["config_version"],
        "prompt_version": version["prompt_version"], "tool_schema_version": version["tool_schema_version"],
        "index_version": version["index_version"], "model": version["model"],
        "model_digest": await model_digest(version["model"]), "retrieval_mode": version["retrieval_mode"],
        "git_commit": version["git_commit"], "settings": version["settings"], "split": args.split,
        "repeats": args.repeats, "cases": [c["case_id"] for c in cases], "judge": judge.describe() if judge else None,
        "started_at": started_at.isoformat(),
        "protocol": "каждый сценарий в отдельном namespace с восстановленным исходным состоянием; "
                    "попытки выполняются последовательно",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    short = started_at.strftime("%m%d%H%M%S")
    for attempt in range(1, args.repeats + 1):
        adir = out / f"attempt-{attempt}"
        adir.mkdir(exist_ok=True)
        for case in cases:
            namespace = f"ev{short}-{args.config[:4]}-{case['case_id']}-a{attempt}"
            try:
                run = await run_case(client, case, namespace)
                evaluation = evaluate(case, run)
                if judge:
                    await judge_case(judge, case, run, evaluation)
                success = scenario_success(case, run, evaluation, judge is not None)
                error = None
            except Exception as exc:
                run, evaluation, success = {"namespace": namespace, "steps": []}, None, False
                error = f"{type(exc).__name__}: {exc}"
            record = {"case_id": case["case_id"], "category": case.get("category"), "title": case.get("title"),
                      "attempt": attempt, "config": args.config, "config_version": version["config_version"],
                      "checks_spec": derive_checks(case), "run": run, "evaluation": evaluation,
                      "scenario_success": success, "error": error}
            (adir / f"{case['case_id']}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            mark = {True: "PASS", False: "FAIL", None: "DET-OK" if evaluation and evaluation["deterministic_ok"]
                    else "FAIL"}[success]
            print(f"[{args.config} a{attempt}] {case['case_id']:<10} {mark}{'  ' + error if error else ''}",
                  flush=True)
    if judge:
        await judge.close()
    await client.close()
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = summarize_run(out)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=1))
    print(f"results: {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="evalkit.runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="eval+custom")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cases", default="")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--out", default=str(RESULTS))
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
