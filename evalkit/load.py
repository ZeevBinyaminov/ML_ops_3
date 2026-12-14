import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from evalkit.cases import ROOT
from evalkit.client import StackClient
from nimbus.agent.stats import bootstrap_ci, percentile

MIX = [
    ("alice", "rag", "Можно ли загрузить один файл 700 МиБ на тарифе Team?"),
    ("alice", "tool", "Какой у нашей организации текущий тариф?"),
    ("boris", "multi_tool", "Работает ли сейчас вход в нашей организации?"),
    ("alice", "rag", "Сколько версий файла хранится на тарифе Business?"),
    ("boris", "tool", "Какой статус у моего обращения T200?"),
    ("alice", "rag", "Какой максимальный срок публичной ссылки на Team и нужен ли пароль?"),
]


async def one(client: StackClient, namespace: str, index: int, warmup: bool, t0: float) -> dict:
    user, kind, text = MIX[index % len(MIX)]
    started = time.perf_counter()
    res = await client.message(user, namespace, f"{namespace}-{'w' if warmup else 'r'}{index}", text)
    done = res.get("done") or {}
    metrics = done.get("metrics") or {}
    if res["http_status"] == 200:
        state = done.get("state") or "stream_broken"
    elif res["http_status"]:
        state = f"http_{res['http_status']}"
    else:
        state = "transport_error"
    return {"index": index, "warmup": warmup, "user": user, "kind": kind, "start_s": round(started - t0, 3),
            "http_status": res["http_status"], "state": state, "reason": done.get("reason"),
            "retry_after": res.get("retry_after"), "ttft_ms": res["ttft_ms"], "first_event_ms": res["first_event_ms"],
            "total_ms": res["total_ms"], "server_ttft_ms": metrics.get("ttft_ms"),
            "server_total_ms": metrics.get("total_ms"), "llm_calls": metrics.get("llm_calls"),
            "llm_retries": metrics.get("llm_retries"), "tool_calls": metrics.get("tool_calls"),
            "input_tokens": metrics.get("input_tokens"), "output_tokens": metrics.get("output_tokens"),
            "answer_chars": len(res["answer"]), "request_id": res.get("request_id")}


def summarize(records: list[dict], concurrency: int, wall_s: float) -> dict:
    ok = [r for r in records if r["state"] == "completed"]

    def pct(rows, key, q):
        v = percentile([r[key] / 1000 for r in rows if r[key] is not None], q)
        return None if v is None else round(v, 2)

    outcomes: dict[str, int] = {}
    for r in records:
        outcomes[r["state"]] = outcomes.get(r["state"], 0) + 1
    totals = [r["total_ms"] / 1000 for r in ok]
    ci = bootstrap_ci(totals, 95)
    return {
        "concurrency": concurrency, "measured": len(records), "succeeded": len(ok),
        "failed": len(records) - len(ok), "outcomes": outcomes,
        "success_rate": round(len(ok) / len(records), 4) if records else None,
        "ttft_s": {"p50": pct(ok, "ttft_ms", 50), "p95": pct(ok, "ttft_ms", 95)},
        "total_s": {"p50": pct(ok, "total_ms", 50), "p95": pct(ok, "total_ms", 95)},
        "total_s_all_outcomes": {"p50": pct(records, "total_ms", 50), "p95": pct(records, "total_ms", 95)},
        "total_s_p95_ci": [round(ci[0], 2), round(ci[1], 2)] if ci else None,
        "wall_s": round(wall_s, 2),
        "throughput_rps": round(len(ok) / wall_s, 4) if wall_s else None,
        "llm_calls_mean": _mean(ok, "llm_calls"), "input_tokens_mean": _mean(ok, "input_tokens"),
        "output_tokens_mean": _mean(ok, "output_tokens"), "answer_chars_mean": _mean(ok, "answer_chars"),
        "note": "p95 по 30 измерениям — это 29-е по порядку значение; доверительный интервал получен бутстрепом",
    }


def _mean(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


async def main_async(args) -> None:
    client = StackClient()
    version = await client.version()
    if version["config"] != args.config:
        raise SystemExit(f"app runs config {version['config']!r}, expected {args.config!r}")
    stamp = datetime.now(timezone.utc)
    namespace = f"load{stamp:%m%d%H%M%S}-c{args.concurrency}"
    await client.reset_namespace(namespace)
    out = Path(args.out) / args.config / f"{stamp:%Y%m%dT%H%M%SZ}-c{args.concurrency}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    warm = [await one(client, namespace, i, True, t0) for i in range(args.warmup)]
    sem = asyncio.Semaphore(args.concurrency)

    async def guarded(i):
        async with sem:
            return await one(client, namespace, i, False, t0)

    started = time.perf_counter()
    records = await asyncio.gather(*(guarded(i) for i in range(args.requests)))
    wall = time.perf_counter() - started
    with (out / "requests.jsonl").open("w", encoding="utf-8") as f:
        for r in warm + list(records):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(list(records), args.concurrency, wall)
    summary.update({"config": args.config, "config_version": version["config_version"], "model": version["model"],
                    "git_commit": version["git_commit"], "warmup_requests": len(warm),
                    "warmup_states": [w["state"] for w in warm], "mix": MIX, "namespace": namespace,
                    "max_output_tokens": version["settings"]["llm"]["max_output_tokens"],
                    "max_concurrent_requests": version["settings"]["budget"]["max_concurrent_requests"],
                    "started_at": stamp.isoformat()})
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    await client.close()
    print(json.dumps({k: summary[k] for k in ("concurrency", "measured", "succeeded", "outcomes", "ttft_s",
                                              "total_s", "throughput_rps")}, ensure_ascii=False))
    print(f"results: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="evalkit.load")
    parser.add_argument("--config", required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", default=str(ROOT / "results" / "load"))
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
