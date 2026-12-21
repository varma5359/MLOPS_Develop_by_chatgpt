from pathlib import Path

import yaml


def load_yaml(path: str | Path) -> dict:
    """Load a YAML configuration mapping."""
    with Path(path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a mapping")
    return config
