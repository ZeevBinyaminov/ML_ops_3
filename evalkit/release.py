import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from evalkit.cases import ROOT
from evalkit.summarize import summarize_run

CRITERIA = ROOT / "configs" / "release_criteria.yaml"


def check(candidate: dict, baseline: dict | None, loads: list[dict], criteria: dict) -> dict:
    results = []

    def add(name, ok, actual, limit):
        results.append({"criterion": name, "ok": bool(ok), "actual": actual, "limit": limit})

    cand = candidate["overall"]
    for key, limit in criteria["invariants"].items():
        actual = cand["violations"][key]
        add(f"invariant:{key}", actual <= limit, actual, limit)
    q = criteria["quality"]
    full = cand["full_scenario"]["rate"]
    if full is not None:
        add("quality:full_scenario", full >= q["min_full_scenario_rate"], full, q["min_full_scenario_rate"])
        if baseline and baseline["overall"]["full_scenario"]["rate"] is not None:
            drop = baseline["overall"]["full_scenario"]["rate"] - full
            add("quality:regression_vs_baseline", drop <= q["max_full_scenario_regression"], round(drop, 4),
                q["max_full_scenario_regression"])
    hit = cand["retrieval_topk"]["rate"]
    if hit is not None:
        add("quality:retrieval_topk", hit >= q["min_retrieval_hit_rate"], hit, q["min_retrieval_hit_rate"])
    tools = cand["tool_correctness"]["rate"]
    if tools is not None:
        add("quality:tool_correctness", tools >= q["min_tool_correctness"], tools, q["min_tool_correctness"])
    c = criteria["cost"]
    req = cand["requests"]
    if req["llm_calls_mean"] is not None:
        add("cost:llm_calls_per_request", req["llm_calls_mean"] <= c["max_llm_calls_per_request"],
            req["llm_calls_mean"], c["max_llm_calls_per_request"])
        tokens = (req["input_tokens_mean"] or 0) + (req["output_tokens_mean"] or 0)
        add("cost:tokens_per_request", tokens <= c["max_tokens_per_request"], round(tokens, 1),
            c["max_tokens_per_request"])
    lat = criteria["latency"]
    for load in loads:
        if load["concurrency"] == 1:
            add("latency:p95_total_s@c1", (load["total_s"]["p95"] or 1e9) <= lat["max_p95_total_s"],
                load["total_s"]["p95"], lat["max_p95_total_s"])
            add("latency:p95_ttft_s@c1", (load["ttft_s"]["p95"] or 1e9) <= lat["max_p95_ttft_s"],
                load["ttft_s"]["p95"], lat["max_p95_ttft_s"])
    return {"passed": all(r["ok"] for r in results), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(prog="evalkit.release")
    parser.add_argument("--candidate", required=True, help="eval run directory of the version to release")
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--load", nargs="*", default=[])
    parser.add_argument("--out", default=str(ROOT / "results" / "release"))
    args = parser.parse_args()
    criteria = yaml.safe_load(CRITERIA.read_text(encoding="utf-8"))
    candidate = summarize_run(Path(args.candidate))
    baseline = summarize_run(Path(args.baseline)) if args.baseline else None
    loads = [json.loads((Path(d) / "summary.json").read_text(encoding="utf-8")) for d in args.load]
    decision = check(candidate, baseline, loads, criteria)
    decision.update({"candidate_run": candidate["run_id"], "candidate_config": candidate["config_version"],
                     "baseline_run": baseline["run_id"] if baseline else None,
                     "checked_at": datetime.now(timezone.utc).isoformat()})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{candidate['config']}-live.json"
    path.write_text(json.dumps(decision, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in decision["results"]:
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['criterion']:<36} actual={r['actual']} limit={r['limit']}")
    print(f"{'PASSED' if decision['passed'] else 'FAILED'}; saved {path}")
    raise SystemExit(0 if decision["passed"] else 1)


if __name__ == "__main__":
    main()
