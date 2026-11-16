"""YAML configuration loading with inheritance and CLI overrides."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict

import yaml


# Keys whose value REPLACES the inherited one wholesale instead of being merged
# key-by-key. `image_size` is the critical case: {shortest_edge, longest_edge} and
# {height, width} are alternative spellings of the same setting, so merging a config
# that uses one onto a base that uses the other produces an invalid four-key dict.
REPLACE_KEYS = {"image_size"}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into ``base`` (returns a new dict)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key not in REPLACE_KEYS
            and key in out
            and isinstance(out[key], dict)
            and isinstance(value, dict)
        ):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _coerce(text: str) -> Any:
    """Turn a CLI string into a Python value using YAML rules ("3" -> 3, "true" -> True)."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


class Config(dict):
    """A dict that also supports dotted access: ``cfg.get_path("train.lr")``."""

    def get_path(self, path: str, default: Any = None) -> Any:
        node: Any = self
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, path: str, value: Any) -> None:
        parts = path.split(".")
        node: Dict[str, Any] = self
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def dump(self, destination: str | os.PathLike) -> None:
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        with open(destination, "w", encoding="utf-8") as handle:
            yaml.safe_dump(dict(self), handle, sort_keys=False, allow_unicode=True)


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> Config:
    """Load a YAML config, resolving an optional ``inherit:`` parent, then apply overrides.

    Overrides are ``key.path=value`` strings coming from ``--set`` on the CLI.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    parent = raw.pop("inherit", None)
    if parent:
        parent_path = (path.parent / parent).resolve()
        merged = dict(load_config(parent_path))
        raw = _deep_merge(merged, raw)

    cfg = Config(raw)

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.path=value, got: {item!r}")
        key, value = item.split("=", 1)
        cfg.set_path(key.strip(), _coerce(value.strip()))

    cfg["_config_path"] = str(path)
    return cfg
