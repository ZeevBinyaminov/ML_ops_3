import copy
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "configs"
PROMPT_DIR = ROOT / "prompts"

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")
_DEPLOYMENT_KEYS = {("llm", "base_url"), ("llm", "api_key_env")}


def expand_env(value):
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def _merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_raw(name: str, config_dir: Path = CONFIG_DIR) -> dict:
    data = yaml.safe_load((config_dir / f"{name}.yaml").read_text(encoding="utf-8"))
    parent = data.pop("extends", None)
    if parent:
        data = _merge(load_raw(parent, config_dir), data)
    return data


def prompt_text(prompt_id: str) -> str:
    return (PROMPT_DIR / f"{prompt_id}.md").read_text(encoding="utf-8")


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class AgentConfig:
    name: str
    data: dict
    version: str
    prompt_version: str
    system_prompt: str

    def __getitem__(self, key):
        return self.data[key]

    @property
    def llm(self) -> dict:
        return self.data["llm"]

    @property
    def retrieval(self) -> dict:
        return self.data["retrieval"]

    @property
    def budget(self) -> dict:
        return self.data["budget"]


def behaviour_view(data: dict) -> dict:
    view = copy.deepcopy(data)
    for section, key in _DEPLOYMENT_KEYS:
        view.get(section, {}).pop(key, None)
    view.pop("description", None)
    return view


def load_config(name: str, config_dir: Path = CONFIG_DIR) -> AgentConfig:
    data = expand_env(load_raw(name, config_dir))
    system = prompt_text(data["prompt"]["system"])
    prompt_version = f"{data['prompt']['system']}-{hashlib.sha256(system.encode()).hexdigest()[:8]}"
    digest = _sha({"config": behaviour_view(data), "prompt": prompt_version})[:10]
    return AgentConfig(name=data["name"], data=data, version=f"{data['name']}-{digest}",
                       prompt_version=prompt_version, system_prompt=system)
