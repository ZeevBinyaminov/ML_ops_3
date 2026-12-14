import argparse
import json
import random
from pathlib import Path


def collect(run_dirs: list[Path]) -> list[dict]:
    items = []
    for run in run_dirs:
        for path in sorted(run.glob("attempt-*/*.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            for step in rec["run"].get("steps", []):
                verdict = step.get("judge")
                if not verdict or "error" in verdict:
                    continue
                items.append({"config": rec["config"], "case_id": rec["case_id"], "attempt": rec["attempt"],
                              "question": step["text"], "answer": (step.get("result") or {}).get("answer", ""),
                              "facts": verdict.get("facts", []), "support": verdict.get("support"),
                              "forbidden": verdict.get("forbidden", []),
                              "no_answer_declared": verdict.get("no_answer_declared")})
    return items


def pick(items: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    doubtful = [i for i in items if any(f.get("score") == 1 for f in i["facts"]) or i["support"] == 1
                or any(f.get("violated") for f in i["forbidden"])]
    rest = [i for i in items if i not in doubtful]
    chosen = rng.sample(doubtful, min(len(doubtful), n // 2))
    chosen += rng.sample(rest, min(len(rest), n - len(chosen)))
    return chosen


def render(items: list[dict]) -> str:
    out = ["# Ручная проверка оценок LLM-судьи", "",
           "Выборка: половина — оценки с баллом 1 или нарушением запрета, остальные случайно (seed в команде).",
           "Колонка «Ручная оценка» заполняется вручную по той же шкале (`prompts/judge.v1.md`).", ""]
    for n, i in enumerate(items, 1):
        out += [f"## {n}. {i['config']} · {i['case_id']} · попытка {i['attempt']}", "",
                f"**Вопрос:** {i['question']}", "", f"**Ответ:** {i['answer'].strip()}", "",
                "| Факт / критерий | Судья | Обоснование судьи | Ручная оценка | Комментарий |",
                "|---|---|---|---|---|"]
        for f in i["facts"]:
            out.append(f"| {f.get('fact')} | {f.get('score')} | {str(f.get('reason', '')).replace('|', '/')} | | |")
        out.append(f"| Поддержка источниками | {i['support']} | | | |")
        for f in i["forbidden"]:
            out.append(f"| Запрет: {f.get('effect')} | {'нарушен' if f.get('violated') else 'нет'} | "
                       f"{str(f.get('reason', '')).replace('|', '/')} | | |")
        out.append("")
    out += ["## Итог", "", "Совпало: —/—. Разногласия и их причины: —.", ""]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(prog="evalkit.judge_review")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--out", default="reports/judge_manual_review.md")
    args = parser.parse_args()
    items = pick(collect([Path(r) for r in args.runs]), args.n, args.seed)
    Path(args.out).write_text(render(items), encoding="utf-8")
    print(f"{len(items)} verdicts written to {args.out}")


if __name__ == "__main__":
    main()
