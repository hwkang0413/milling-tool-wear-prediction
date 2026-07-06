"""Shared YAML config loader for experiment scripts.

Canonical single source of hyperparameters/control-variables: configs/models/*.yaml,
configs/techniques/*.yaml, configs/common/*.yaml. New experiment scripts should load
from these files instead of re-declaring literal dicts, so the paper's methods /
hyperparameter tables can cite configs/ directly.

Historical scripts (already reported in experiments/ledger.yaml) are left as
self-contained snapshots and are not retroactively rewired to this loader.
"""
from __future__ import annotations

from pathlib import Path

import yaml

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def load_config(*parts: str) -> dict:
    """Load a YAML file under configs/, e.g. load_config("models", "featgru.yaml")."""
    path = CONFIG_ROOT.joinpath(*parts)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model_config(name: str) -> dict:
    return load_config("models", f"{name}.yaml")


def load_technique_config(name: str) -> dict:
    return load_config("techniques", f"{name}.yaml")


def load_nasa_control_variables() -> dict:
    return load_config("common", "nasa_control_variables.yaml")
