import argparse
import json
from pathlib import Path

from evalkit.cases import ROOT

RAW = ROOT / "results" / "traces" / "raw"
OUT = ROOT / "results" / "traces"


def spans_for(trace_id: str, raw_dir: Path = RAW) -> list[dict]:
    spans = []
    for path in sorted(raw_dir.glob("spans-*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if trace_id in line:
                    span = json.loads(line)
                    if span["trace_id"] == trace_id:
                        spans.append(span)
    return sorted(spans, key=lambda s: s["start_ns"])


def tree(spans: list[dict]) -> list[str]:
    children: dict = {}
    for s in spans:
        children.setdefault(s["parent_id"], []).append(s)
    lines = []

    def walk(parent, depth):
        for s in children.get(parent, []):
            a = s["attributes"]
            extra = [f"{k.split('.')[-1]}={a[k]}" for k in ("nimbus.state", "nimbus.tool.status", "nimbus.attempt",
                                                             "llm.token_count.prompt", "llm.token_count.completion",
                                                             "nimbus.retrieval.backend", "nimbus.error") if k in a]
            lines.append(f"{'  ' * depth}{s['name']} {s['duration_ms']:.1f}ms {s['status']} {' '.join(extra)}")
            walk(s["span_id"], depth + 1)

    roots = {s["parent_id"] for s in spans} - {s["span_id"] for s in spans}
    for r in roots:
        walk(r, 0)
    return lines


def export(label: str, details: dict, meta: dict) -> Path:
    spans = spans_for(details["trace_id"]) if details.get("trace_id") else []
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{label}-{details['request_id']}.json"
    path.write_text(json.dumps({"label": label, "meta": meta, "span_tree": tree(spans), "request": details,
                                "spans": spans}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return path


def pick_from_eval(run_dir: Path) -> list[tuple[str, dict, dict]]:
    picks: dict[str, tuple] = {}
    for path in sorted(run_dir.glob("attempt-1/*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        for step in rec["run"].get("steps", []):
            d = step.get("details")
            if not d:
                continue
            model_tools = {t["name"] for t in d["tool_calls"] if t["origin"] == "model" and t["status"] == "ok"}
            meta = {"case_id": rec["case_id"], "step": step["index"], "scenario_success": rec["scenario_success"]}
            if "normal_answer" not in picks and rec["category"] == "rag" and d["state"] == "completed" \
                    and not model_tools and d["sources"]:
                picks["normal_answer"] = (d, meta)
            if "multi_tool" not in picks and len(model_tools) >= 2 and d["state"] == "completed":
                picks["multi_tool"] = (d, meta)
            if "recovery" not in picks and ((d.get("metrics") or {}).get("llm_retries") or any(
                    r["reason"] == "deleted_in_source_of_truth" for m in d["memory_reads"] for r in m["rejected"])):
                picks["recovery"] = (d, meta)
            if "stop" not in picks and d["state"] in ("cancelled", "limit_exceeded"):
                picks["stop"] = (d, meta)
    return [(label, d, meta) for label, (d, meta) in picks.items()]


def pick_from_faults(path: Path) -> list[tuple[str, dict, dict]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for name, sc in report["scenarios"].items():
        if sc.get("details"):
            out.append((f"fault-{name}", sc["details"], {"scenario": name, "namespace": sc["namespace"]}))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="evalkit.export_traces")
    parser.add_argument("--eval-run", default=None)
    parser.add_argument("--faults", default=None)
    args = parser.parse_args()
    picks = []
    if args.eval_run:
        picks += pick_from_eval(Path(args.eval_run))
    if args.faults:
        picks += pick_from_faults(Path(args.faults))
    for label, details, meta in picks:
        path = export(label, details, meta)
        print(f"{label}: {path}")
        for line in tree(spans_for(details["trace_id"]))[:30] if details.get("trace_id") else []:
            print("   " + line)


if __name__ == "__main__":
    main()
