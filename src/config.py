"""Config loading: YAML file plus dotted command line overrides."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULT_CONFIG = "configs/default.yaml"


class Config(dict):
    """A dict that also supports cfg.retrieval.top_k style access."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        return Config(value) if isinstance(value, dict) else value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node: Dict[str, Any] = self
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def dump(self) -> str:
        return json.dumps(self, indent=2, sort_keys=True, default=str)


def _coerce(text: str) -> Any:
    """Turn a command line string into an int, float, bool, list or str."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def load_config(path: str = DEFAULT_CONFIG, overrides: list[str] | None = None) -> Config:
    """Load a YAML config and apply `key.subkey=value` overrides."""
    with open(path, "r", encoding="utf-8") as handle:
        cfg = Config(yaml.safe_load(handle) or {})
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.subkey=value, got: {item}")
        key, raw = item.split("=", 1)
        cfg.set_path(key.strip(), _coerce(raw.strip()))
    return cfg


def base_parser(description: str) -> argparse.ArgumentParser:
    """Shared argument parser for every entry point in this repo."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path to a YAML config")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, repeatable (e.g. --set retrieval.top_k=10)",
    )
    parser.add_argument("--run-name", default=None, help="name for this run under runs/")
    return parser


def resolve_run_dir(cfg: Config, run_name: str | None) -> Path:
    """Create and return runs/<run_name>/ for this experiment."""
    name = run_name or "default"
    run_dir = Path(cfg.get_path("paths.runs_dir", "runs")) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
