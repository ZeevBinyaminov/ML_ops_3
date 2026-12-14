import asyncio
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import asyncpg
import httpx
import pytest

from evalkit.client import StackClient

ROOT = Path(__file__).resolve().parents[2]
APP_DB = os.environ.get("APP_TEST_DATABASE_URL")
DOMAIN_DB = os.environ.get("DOMAIN_TEST_DATABASE_URL")
APP_PORT, DOMAIN_PORT = 18000, 18100

os.environ.setdefault("NIMBUS_USER_TOKENS", "alice=t-alice,anton=t-anton,olga=t-olga,boris=t-boris")
os.environ["TEST_ADMIN_TOKEN"] = os.environ.get("TEST_ADMIN_TOKEN") or "test-admin"


def pytest_collection_modifyitems(config, items):
    if APP_DB and DOMAIN_DB:
        return
    skip = pytest.mark.skip(reason="APP_TEST_DATABASE_URL / DOMAIN_TEST_DATABASE_URL are not set")
    for item in items:
        if "integration" in str(item.fspath):
            item.add_marker(skip)


def stack_env(trace_dir: str, prefix: str) -> dict:
    env = dict(os.environ)
    env.update({
        "TEST_MODE": "1", "LLM_PROVIDER": "fake", "EMBEDDER": "hash", "ACTIVE_CONFIG": "baseline",
        "APP_DATABASE_URL": APP_DB, "DOMAIN_DATABASE_URL": DOMAIN_DB,
        "APP_URL": f"http://127.0.0.1:{APP_PORT}", "DOMAIN_URL": f"http://127.0.0.1:{DOMAIN_PORT}",
        "QDRANT_URL": os.environ.get("QDRANT_URL", "http://localhost:6333"), "QDRANT_PREFIX": prefix,
        "OTLP_ENDPOINT": "", "PHOENIX_URL": "", "TRACE_FILE_DIR": trace_dir,
        "LLM_BASE_URL": "http://127.0.0.1:9/v1", "GIT_COMMIT": "test",
        "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}",
    })
    return env


class Stack:
    def __init__(self):
        self.prefix = f"t{uuid.uuid4().hex[:6]}_"
        self.trace_dir = tempfile.mkdtemp(prefix="nimbus-traces-")
        self.env = stack_env(self.trace_dir, self.prefix)
        self.procs: dict[str, subprocess.Popen] = {}
        self.app_url = self.env["APP_URL"]
        self.domain_url = self.env["DOMAIN_URL"]

    def _start(self, name: str, module: str, port: int):
        log = open(Path(self.trace_dir) / f"{name}.log", "ab")
        self.procs[name] = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", module, "--host", "127.0.0.1", "--port", str(port)],
            env=self.env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if self.procs[name].poll() is not None:
                break
            time.sleep(0.3)
        raise RuntimeError(f"{name} did not start; see {log.name}:\n" + Path(log.name).read_text()[-3000:])

    def start_domain(self):
        self._start("domain", "nimbus.domain.app:app", DOMAIN_PORT)

    def start_app(self):
        self._start("app", "nimbus.agent.api:app", APP_PORT)

    def stop(self, name: str):
        proc = self.procs.pop(name, None)
        if proc:
            proc.terminate()
            proc.wait(timeout=20)

    def restart_app(self):
        self.stop("app")
        self.start_app()

    def run(self, *args: str) -> str:
        out = subprocess.run([sys.executable, *args], env=self.env, cwd=ROOT, capture_output=True, text=True,
                             timeout=300)
        assert out.returncode == 0, out.stdout + out.stderr
        return out.stdout


async def _reset_db(dsn: str):
    conn = await asyncpg.connect(dsn)
    await conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
    await conn.close()


@pytest.fixture(scope="session")
def stack():
    asyncio.run(_reset_db(APP_DB))
    asyncio.run(_reset_db(DOMAIN_DB))
    s = Stack()
    s.run("-m", "nimbus.domain.seed")
    s.seed_output = s.run("-m", "nimbus.agent.admin", "seed")
    s.start_domain()
    s.start_app()
    yield s
    for name in list(s.procs):
        s.stop(name)
    from qdrant_client import QdrantClient

    client = QdrantClient(url=s.env["QDRANT_URL"])
    for c in client.get_collections().collections:
        if c.name.startswith(s.prefix):
            client.delete_collection(c.name)


@pytest.fixture
async def client(stack):
    c = StackClient(stack.app_url, stack.domain_url, timeout=60)
    yield c
    await c.close()


@pytest.fixture
async def ns(client):
    name = f"it-{uuid.uuid4().hex[:10]}"
    await client.reset_namespace(name)
    return name
