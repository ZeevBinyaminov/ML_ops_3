import argparse
import json
import shlex
import sys
import uuid

import httpx

from nimbus.common.settings import env, token_for

HELP = """Команды:
  /new                      новый диалог
  /remember KEY ЗНАЧЕНИЕ    сохранить факт в память
  /update KEY ЗНАЧЕНИЕ      изменить факт
  /forget KEY               удалить факт
  /memory                   показать память
  /proposal                 показать последнее предложение обращения
  /confirm [PROPOSAL_ID]    подтвердить предложение (по умолчанию последнее)
  /request ID               подробности запроса
  /quit                     выход
Остальной текст отправляется агенту."""


def iter_sse(response: httpx.Response):
    event, data = None, []
    for line in response.iter_lines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
        elif not line and event:
            yield event, json.loads("\n".join(data) or "{}")
            event, data = None, []


class Client:
    def __init__(self, url: str, user: str, namespace: str | None):
        headers = {"Authorization": f"Bearer {token_for(user)}"}
        if namespace:
            headers["X-Test-Namespace"] = namespace
        self.http = httpx.Client(base_url=url, headers=headers, timeout=httpx.Timeout(10, read=300))
        self.conversation = f"cli-{uuid.uuid4().hex[:8]}"

    def send(self, text: str) -> None:
        with self.http.stream("POST", f"/v1/conversations/{self.conversation}/messages", json={"text": text}) as r:
            if r.status_code != 200:
                r.read()
                print(f"[{r.status_code}] {r.text}")
                return
            for event, data in iter_sse(r):
                if event == "delta":
                    print(data["text"], end="", flush=True)
                elif event == "status":
                    print(f"\x1b[2m[{data['stage']}{' ' + data['tool'] if 'tool' in data else ''}]\x1b[0m",
                          file=sys.stderr)
                elif event == "proposal":
                    print(f"\n[черновик обращения {data['proposal_id']}] {data['service_id']}/{data['priority']}: "
                          f"{data['subject']}\n  {data['description']}\n  подтвердить: /confirm")
                elif event in ("notice", "error"):
                    print(f"\n[{event}] {data.get('message')}")
                elif event == "done":
                    sources = ", ".join(data.get("sources") or []) or "—"
                    print(f"\n\x1b[2m[{data['state']}; источники: {sources}; request {data['request_id']}]\x1b[0m")

    def latest_proposal(self) -> dict | None:
        items = self.http.get(f"/v1/conversations/{self.conversation}/proposals").json().get("proposals", [])
        return items[-1] if items else None

    def confirm(self, proposal_id: str | None) -> None:
        proposal = self.http.get(f"/v1/proposals/{proposal_id}").json() if proposal_id else self.latest_proposal()
        if not proposal or "proposal_id" not in proposal:
            print("предложение не найдено")
            return
        key = f"cli-{proposal['proposal_id']}"
        r = self.http.post(f"/v1/proposals/{proposal['proposal_id']}/confirm",
                           json={"content_hash": proposal["content_hash"], "idempotency_key": key})
        print(f"[{r.status_code}] {json.dumps(r.json(), ensure_ascii=False)}")

    def command(self, line: str) -> bool:
        parts = shlex.split(line)
        cmd, args = parts[0], parts[1:]
        if cmd == "/quit":
            return False
        if cmd == "/new":
            self.conversation = f"cli-{uuid.uuid4().hex[:8]}"
            print(f"диалог {self.conversation}")
        elif cmd == "/remember" and len(args) >= 2:
            r = self.http.post("/v1/memory", json={"key": args[0], "value": " ".join(args[1:])})
            print(f"[{r.status_code}] {r.text}")
        elif cmd == "/update" and len(args) >= 2:
            r = self.http.put(f"/v1/memory/{args[0]}", json={"value": " ".join(args[1:])})
            print(f"[{r.status_code}] {r.text}")
        elif cmd == "/forget" and args:
            r = self.http.delete(f"/v1/memory/{args[0]}")
            print(f"[{r.status_code}] {r.text}")
        elif cmd == "/memory":
            print(json.dumps(self.http.get("/v1/memory").json(), ensure_ascii=False, indent=1))
        elif cmd == "/proposal":
            print(json.dumps(self.latest_proposal(), ensure_ascii=False, indent=1))
        elif cmd == "/confirm":
            self.confirm(args[0] if args else None)
        elif cmd == "/request" and args:
            print(json.dumps(self.http.get(f"/v1/requests/{args[0]}").json(), ensure_ascii=False, indent=1))
        else:
            print(HELP)
        return True


def main() -> None:
    parser = argparse.ArgumentParser(prog="nimbus-cli")
    parser.add_argument("--user", default="alice")
    parser.add_argument("--url", default=env("APP_URL", "http://localhost:8000"))
    parser.add_argument("--namespace", default=None)
    parser.add_argument("--conversation", default=None)
    parser.add_argument("message", nargs="*")
    args = parser.parse_args()
    client = Client(args.url, args.user, args.namespace)
    if args.conversation:
        client.conversation = args.conversation
    if args.message:
        client.send(" ".join(args.message))
        return
    print(f"пользователь {args.user}, диалог {client.conversation}. /help — команды")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.startswith("/"):
            if not client.command(line):
                break
        else:
            client.send(line)


if __name__ == "__main__":
    main()
