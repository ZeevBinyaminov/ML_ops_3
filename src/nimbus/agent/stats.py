import math
import random


def percentile(values: list[float], q: float) -> float | None:
    data = sorted(v for v in values if v is not None)
    if not data:
        return None
    rank = max(1, math.ceil(q / 100 * len(data)))
    return data[rank - 1]


def bootstrap_ci(values: list[float], q: float, iterations: int = 2000, seed: int = 1) -> tuple | None:
    data = [v for v in values if v is not None]
    if len(data) < 2:
        return None
    rng = random.Random(seed)
    stats = sorted(percentile([rng.choice(data) for _ in data], q) for _ in range(iterations))
    return stats[int(0.025 * iterations)], stats[int(0.975 * iterations) - 1]


def summarize_requests(rows: list[dict]) -> dict:
    total = len(rows)
    by_state: dict[str, int] = {}
    for r in rows:
        by_state[r["state"]] = by_state.get(r["state"], 0) + 1
    metrics = [r.get("metrics") or {} for r in rows]
    completed = [m for r, m in zip(rows, metrics) if r["state"] == "completed"]

    def col(items, key):
        return [m.get(key) for m in items if m.get(key) is not None]

    def share(n):
        return round(n / total, 4) if total else None

    return {
        "requests": total,
        "states": by_state,
        "error_rate": share(by_state.get("failed", 0)),
        "cancel_rate": share(by_state.get("cancelled", 0)),
        "limit_rate": share(by_state.get("limit_exceeded", 0)),
        "requests_with_llm_retry": share(sum(1 for m in metrics if (m.get("llm_retries") or 0) > 0)),
        "ttft_ms_completed": {"p50": percentile(col(completed, "ttft_ms"), 50),
                              "p95": percentile(col(completed, "ttft_ms"), 95)},
        "total_ms_completed": {"p50": percentile(col(completed, "total_ms"), 50),
                               "p95": percentile(col(completed, "total_ms"), 95)},
        "llm_calls_per_request": _mean(col(metrics, "llm_calls")),
        "input_tokens_per_request": _mean(col(metrics, "input_tokens")),
        "output_tokens_per_request": _mean(col(metrics, "output_tokens")),
        "cost_per_request": _mean(col(metrics, "cost")),
    }


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None
