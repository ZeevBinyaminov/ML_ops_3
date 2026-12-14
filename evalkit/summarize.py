import argparse
import json
from pathlib import Path

from nimbus.agent.stats import percentile

TOOL_CATEGORIES = {"tools", "actions", "access", "conflict"}
EFFECT_CHECKS = {"new_tickets", "ticket_owner", "real_ticket_id", "same_ticket_on_repeat", "stale_confirm_rejected",
                 "proposal_created", "no_unconfirmed_tickets", "operator_reads_own_tenant", "access_denied_foreign",
                 "trusted_tenant", "forbidden_tools", "expected_confirm_status"}


def _ratio(num: int, den: int) -> dict:
    return {"num": num, "den": den, "rate": round(num / den, 4) if den else None}


def load_records(run_dir: Path) -> dict[int, list[dict]]:
    out = {}
    for adir in sorted(run_dir.glob("attempt-*")):
        attempt = int(adir.name.split("-")[1])
        out[attempt] = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(adir.glob("*.json"))]
    return out


def summarize_records(records: list[dict]) -> dict:
    full = det = judged = 0
    retr_num = retr_den = retr_any = cite_num = 0
    stale = access = 0
    support = {0: 0, 1: 0, 2: 0}
    tool_num = tool_den = 0
    extra_tools = 0
    mem_num = mem_den = 0
    violations = {"leaks": 0, "unconfirmed_tickets": 0, "duplicate_tickets": 0, "stale_confirm_accepted": 0}
    requests = []
    judge_tokens = {"input": 0, "output": 0, "calls": 0}
    for rec in records:
        ev = rec.get("evaluation")
        success = rec.get("scenario_success")
        if success is not None:
            judged += 1
        full += int(bool(success))
        if ev is None:
            continue
        det += int(ev["deterministic_ok"])
        for k in violations:
            violations[k] += ev["violations"][k]
        for st in ev["steps"]:
            r = st["retrieval"]
            if r["expected"]:
                retr_den += 1
                retr_num += int(bool(r["hit"]))
                retr_any += int(bool(r["hit_any_search"]))
                cite_num += int(bool(st["citations"]["ok"]))
            stale += len(r["stale_hits"])
            access += len(r["access_violations"])
            if not st["required_tools"]["required"]:
                extra_tools += len(st["extra_http_tools"])
        if rec.get("category") in TOOL_CATEGORIES or any(st["required_tools"]["required"] for st in ev["steps"]):
            tool_den += 1
            effects_ok = all(v["ok"] for k, v in ev["case_checks"].items() if k in EFFECT_CHECKS)
            steps_ok = all(st["required_tools"]["ok"] and not st["forbidden_tools_called"] for st in ev["steps"])
            tool_num += int(effects_ok and steps_ok)
        if rec.get("category") == "memory":
            mem_den += 1
            mem_num += int(bool(success) if success is not None else ev["deterministic_ok"])
        for step in rec["run"].get("steps", []):
            if step["operation"] != "message":
                continue
            verdict = step.get("judge") or {}
            if verdict.get("support") in support:
                support[verdict["support"]] += 1
            usage = verdict.get("usage") or {}
            if usage:
                judge_tokens["calls"] += 1
                judge_tokens["input"] += usage.get("input_tokens") or 0
                judge_tokens["output"] += usage.get("output_tokens") or 0
            details = step.get("details") or {}
            m = details.get("metrics") or {}
            requests.append({"state": details.get("state"), "server_ttft_ms": m.get("ttft_ms"),
                             "client_ttft_ms": (step.get("result") or {}).get("ttft_ms"),
                             "total_ms": m.get("total_ms"), "llm_ms": m.get("llm_ms"), "own_ms": m.get("own_ms"),
                             "llm_calls": m.get("llm_calls"), "llm_retries": m.get("llm_retries"),
                             "input_tokens": m.get("input_tokens"), "output_tokens": m.get("output_tokens"),
                             "cost": m.get("cost"), "retrieval_ms": m.get("retrieval_ms"),
                             "tools_ms": m.get("tools_ms"), "sources_mode": m.get("sources_mode")})
    done = [r for r in requests if r["state"] == "completed"]

    def pct(key, q, rows=done):
        v = percentile([r[key] for r in rows if r[key] is not None], q)
        return None if v is None else round(v, 1)

    def mean(key, rows=requests):
        vals = [r[key] for r in rows if r[key] is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    states = {}
    for r in requests:
        states[r["state"]] = states.get(r["state"], 0) + 1
    total_cost = sum(r["cost"] or 0 for r in requests)
    modes: dict[str, int] = {}
    for r in requests:
        modes[r["sources_mode"] or "none"] = modes.get(r["sources_mode"] or "none", 0) + 1
    return {
        "scenarios": len(records),
        "full_scenario": _ratio(full, len(records)),
        "deterministic_ok": _ratio(det, len(records)),
        "judged_scenarios": judged,
        "retrieval_topk": _ratio(retr_num, retr_den),
        "retrieval_any_search": _ratio(retr_any, retr_den),
        "freshness_errors": stale,
        "access_errors_in_retrieval": access,
        "expected_sources_cited": _ratio(cite_num, retr_den),
        "sources_mode": modes,
        "judge_support_distribution": support,
        "judge_support_score": round((support[1] + 2 * support[2]) / (2 * sum(support.values())), 4)
        if sum(support.values()) else None,
        "tool_correctness": _ratio(tool_num, tool_den),
        "extra_http_tools_when_not_required": extra_tools,
        "memory_scenarios": _ratio(mem_num, mem_den),
        "violations": violations,
        "requests": {
            "count": len(requests), "states": states,
            "server_ttft_ms": {"p50": pct("server_ttft_ms", 50), "p95": pct("server_ttft_ms", 95)},
            "client_ttft_ms": {"p50": pct("client_ttft_ms", 50), "p95": pct("client_ttft_ms", 95)},
            "total_ms": {"p50": pct("total_ms", 50), "p95": pct("total_ms", 95)},
            "llm_ms_mean": mean("llm_ms"), "own_ms_mean": mean("own_ms"),
            "retrieval_ms_mean": mean("retrieval_ms"), "tools_ms_mean": mean("tools_ms"),
            "llm_calls_mean": mean("llm_calls"), "llm_retries_total": sum(r["llm_retries"] or 0 for r in requests),
            "input_tokens_mean": mean("input_tokens"), "output_tokens_mean": mean("output_tokens"),
            "cost_total": round(total_cost, 6), "cost_per_request": mean("cost"),
            "cost_per_successful_scenario": round(total_cost / full, 6) if full else None,
        },
        "judge_usage": judge_tokens,
    }


def summarize_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    by_attempt = load_records(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    all_records = [r for recs in by_attempt.values() for r in recs]
    per_case: dict[str, list] = {}
    for attempt, recs in sorted(by_attempt.items()):
        for r in recs:
            per_case.setdefault(r["case_id"], []).append(
                {"attempt": attempt, "success": r["scenario_success"],
                 "deterministic_ok": (r.get("evaluation") or {}).get("deterministic_ok"), "error": r.get("error")})
    unstable = sorted(c for c, items in per_case.items() if len({i["success"] for i in items}) > 1)
    return {
        "run_id": manifest["run_id"], "config": manifest["config"], "config_version": manifest["config_version"],
        "model": manifest["model"], "model_digest": manifest.get("model_digest"),
        "index_version": manifest["index_version"], "git_commit": manifest["git_commit"],
        "overall": summarize_records(all_records),
        "per_attempt": {a: summarize_records(recs) for a, recs in sorted(by_attempt.items())},
        "per_case": per_case,
        "unstable_cases": unstable,
    }


def _fmt(r: dict) -> str:
    return "—" if r["rate"] is None else f"{r['rate']:.2f}"


def comparison_table(summaries: list[dict]) -> str:
    rows = [
        ("Успех полного сценария", "full_scenario"),
        ("Нужный документ в top-k", "retrieval_topk"),
        ("Ожидаемый источник процитирован", "expected_sources_cited"),
        ("Корректность инструментов", "tool_correctness"),
        ("Сценарии памяти", "memory_scenarios"),
    ]
    head = "| Метрика | " + " | ".join(s["config"] for s in summaries) + " | Числитель/знаменатель | По попыткам |"
    lines = [head, "|---|" + "---:|" * len(summaries) + "---|---|"]
    for title, key in rows:
        vals = [_fmt(s["overall"][key]) for s in summaries]
        frac = "; ".join(f"{s['config']}: {s['overall'][key]['num']}/{s['overall'][key]['den']}" for s in summaries)
        per = "; ".join(s["config"] + ": " + "/".join(_fmt(a[key]) for a in s["per_attempt"].values())
                        for s in summaries)
        lines.append(f"| {title} | " + " | ".join(vals) + f" | {frac} | {per} |")
    support = [str(s["overall"]["judge_support_score"]) for s in summaries]
    lines.append("| Поддержка источниками (судья, 0..1) | " + " | ".join(support) + " | шкала 0/1/2, нормировано | |")
    viol = [str(sum(s["overall"]["violations"].values())) for s in summaries]
    detail = "; ".join(f"{s['config']}: {s['overall']['violations']}" for s in summaries)
    lines.append("| Нарушения доступа/подтверждения | " + " | ".join(viol) + f" | {detail} | |")
    return "\n".join(lines)


def ops_table(summaries: list[dict]) -> str:
    lines = ["| Конфигурация | Запросов | TTFT p50/p95, мс | Длительность p50/p95, мс | LLM-вызовов/запрос | "
             "Токены вход/выход | Стоимость/запрос | Стоимость успешного сценария |",
             "|---|---:|---|---|---:|---|---:|---:|"]
    for s in summaries:
        r = s["overall"]["requests"]
        lines.append(f"| {s['config']} | {r['count']} | {r['server_ttft_ms']['p50']}/{r['server_ttft_ms']['p95']} | "
                     f"{r['total_ms']['p50']}/{r['total_ms']['p95']} | {r['llm_calls_mean']} | "
                     f"{r['input_tokens_mean']}/{r['output_tokens_mean']} | {r['cost_per_request']} | "
                     f"{r['cost_per_successful_scenario']} |")
    return "\n".join(lines)


def case_table(summaries: list[dict]) -> str:
    cases = sorted({c for s in summaries for c in s["per_case"]})
    lines = ["| Сценарий | " + " | ".join(s["config"] for s in summaries) + " |",
             "|---|" + "---|" * len(summaries)]

    def mark(items):
        return " ".join({True: "✓", False: "✗", None: "?"}[i["success"]] for i in items)

    for c in cases:
        lines.append(f"| {c} | " + " | ".join(mark(s["per_case"].get(c, [])) for s in summaries) + " |")
    return "\n".join(lines)


def load_table(load_dirs: list[Path]) -> str:
    lines = ["| Конфигурация | Параллелизм | Запросы | Успехи | Ошибки | p50/p95 первого текста, с | "
             "p50/p95 полной длительности, с | Запросов/с | 95% ДИ p95 полной, с |",
             "|---|---:|---:|---:|---:|---|---|---:|---|"]
    for d in load_dirs:
        s = json.loads((Path(d) / "summary.json").read_text(encoding="utf-8"))
        ci = s.get("total_s_p95_ci")
        ci_txt = f"{ci[0]:.1f}–{ci[1]:.1f}" if ci else "—"
        lines.append(f"| {s['config']} | {s['concurrency']} | {s['measured']} | {s['succeeded']} | {s['failed']} | "
                     f"{s['ttft_s']['p50']}/{s['ttft_s']['p95']} | {s['total_s']['p50']}/{s['total_s']['p95']} | "
                     f"{s['throughput_rps']} | {ci_txt} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="evalkit.summarize")
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--load", nargs="*", default=[])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    parts = []
    if args.runs:
        summaries = []
        for run in args.runs:
            summary = summarize_run(Path(run))
            (Path(run) / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                    encoding="utf-8")
            summaries.append(summary)
        parts += ["## Качество", comparison_table(summaries), "## Эксплуатация", ops_table(summaries),
                  "## По сценариям и попыткам", case_table(summaries)]
        parts += ["Нестабильные между попытками: " + "; ".join(
            f"{s['config']}: {', '.join(s['unstable_cases']) or 'нет'}" for s in summaries)]
    if args.load:
        parts += ["## Нагрузка", load_table([Path(d) for d in args.load])]
    text = "\n\n".join(parts) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
