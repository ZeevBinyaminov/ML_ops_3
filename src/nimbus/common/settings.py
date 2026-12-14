import os

DEFAULT_NAMESPACE = "main"


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def env_flag(name: str) -> bool:
    return (env(name, "0") or "0").lower() in {"1", "true", "yes"}


def parse_user_tokens(raw: str | None) -> dict[str, str]:
    tokens: dict[str, str] = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        user_id, _, token = item.partition("=")
        if user_id and token:
            tokens[token.strip()] = user_id.strip()
    return tokens


def user_tokens() -> dict[str, str]:
    return parse_user_tokens(env("NIMBUS_USER_TOKENS"))


def token_for(user_id: str) -> str:
    for token, uid in user_tokens().items():
        if uid == user_id:
            return token
    raise KeyError(f"no token configured for {user_id}")


def test_mode() -> bool:
    return env_flag("TEST_MODE")
