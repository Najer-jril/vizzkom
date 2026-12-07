"""YAML config loading and path resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DATA_ROOT_ENV = "DATA_ROOT"
DATA_CONFIG_ENV = "TATRACK_DATA_CONFIG"
DEFAULT_DATA_CONFIG = "configs/data.yaml"

Config = dict[str, Any]


def default_data_config_path() -> Path:
    """Return the data config path from TATRACK_DATA_CONFIG or the default relative path."""
    return Path(os.environ.get(DATA_CONFIG_ENV, DEFAULT_DATA_CONFIG)).resolve()


def load_config(path: str | Path) -> Config:
    """Load a YAML file and remember where it came from under `_config_path`."""
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(path)
    return cfg


def project_root(cfg: Config) -> Path:
    """Project root = parent of the folder holding the config (configs/ or configs/motion/)."""
    cfg_path = Path(cfg["_config_path"])
    for parent in cfg_path.parents:
        if parent.name == "configs":
            return parent.parent
    return cfg_path.parent


def resolve_path(cfg: Config, value: str | Path) -> Path:
    """Resolve a config path; relative paths are taken from the project root."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else (project_root(cfg) / p).resolve()


def data_root(cfg: Config) -> Path:
    """Dataset root: DATA_ROOT env var if set, otherwise `data_root` from config."""
    env = os.environ.get(DATA_ROOT_ENV)
    if env:
        return Path(env).expanduser().resolve()
    return resolve_path(cfg, cfg["data_root"])


def processed_dir(cfg: Config) -> Path:
    """Folder for parquet / npz / json outputs."""
    return resolve_path(cfg, cfg["output"]["processed_dir"])


def figures_dir(cfg: Config, sub: str) -> Path:
    """Folder for one module's figures: <output.figures_dir>/<sub>."""
    return resolve_path(cfg, cfg["output"]["figures_dir"]) / sub


def save_config_copy(cfg: Config, dest: Path) -> None:
    """Write the effective config (without private keys) to `dest`."""
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    clean["_source"] = cfg.get("_config_path")
    clean["_data_root_effective"] = str(data_root(cfg)) if "data_root" in cfg else None
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        yaml.safe_dump(clean, f, sort_keys=False)


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    """Apply `a.b.c=value` overrides; values are parsed as YAML."""
    for item in overrides:
        key, _, raw = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(raw)
    return cfg


def load_method_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load a motion/baseline config and attach its data and eval configs under `data` and `eval`."""
    cfg = apply_overrides(load_config(path), overrides or [])
    cfg["data"] = load_config(resolve_path(cfg, cfg["data_config"]))
    cfg["eval"] = load_config(resolve_path(cfg, cfg["eval_config"]))
    return cfg


def method_key(cfg: Config) -> str:
    """Short method id = folder name of the runs dir (e.g. 'lstm', 'kf_gap')."""
    return Path(cfg["output"]["runs_dir"]).name
