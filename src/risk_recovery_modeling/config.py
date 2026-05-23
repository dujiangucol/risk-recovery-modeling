from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        config = json.load(handle)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    required_sections = ["experiment_name", "random_seed", "train", "optimization"]
    missing = [section for section in required_sections if section not in config]
    if missing:
        raise ValueError(f"Missing config sections: {missing}")

    if not 0 < config["train"]["validation_fraction"] < 1:
        raise ValueError("train.validation_fraction must be between 0 and 1.")

    optimization = config["optimization"]
    if optimization["budget"] <= 0:
        raise ValueError("optimization.budget must be positive.")
    if optimization["min_calls"] < 0:
        raise ValueError("optimization.min_calls cannot be negative.")
    if optimization["max_calls"] < optimization["min_calls"]:
        raise ValueError("optimization.max_calls must be >= optimization.min_calls.")

