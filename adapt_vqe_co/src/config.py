from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_ENABLED_STAGES = (
    "exact",
    "fixed_uccsd_vqe",
    "adapt_vqe_cold",
    "adapt_vqe_warm",
)

STAGE_NAME_ALIASES = {
    "fixed": "fixed_uccsd_vqe",
    "fixed_uccsd": "fixed_uccsd_vqe",
    "uccsd_vqe": "fixed_uccsd_vqe",
    "cold_adapt": "adapt_vqe_cold",
    "warm_adapt": "adapt_vqe_warm",
}


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config = apply_debug_overrides(config)
    return apply_sapova_repro_overrides(config)


def apply_debug_overrides(config: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(config)
    debug = merged.get("debug", {})
    if not debug.get("enabled", False):
        return merged
    if "values" in debug.get("bond_lengths", {}):
        values = debug["bond_lengths"]["values"]
        merged["molecule"]["bond_lengths"] = {
            "start": min(values),
            "stop": max(values),
            "num_points": len(values),
            "values": values,
        }
    if "adapt_vqe" in debug:
        merged.setdefault("adapt_vqe", {}).update(debug["adapt_vqe"])
    return merged


def get_bond_lengths(config: dict[str, Any]) -> list[float]:
    values = get_all_bond_lengths(config)
    execution = config.get("execution", {})
    max_points = execution.get("max_points_per_run")
    if max_points is None:
        return values
    return values[: max(0, int(max_points))]


def get_enabled_stages(config: dict[str, Any]) -> list[str]:
    execution = config.get("execution", {})
    requested = execution.get("enabled_stages")
    if not requested:
        return list(DEFAULT_ENABLED_STAGES)

    enabled: list[str] = []
    for name in requested:
        canonical = STAGE_NAME_ALIASES.get(str(name), str(name))
        if canonical not in DEFAULT_ENABLED_STAGES:
            continue
        if canonical not in enabled:
            enabled.append(canonical)

    if "adapt_vqe_warm" in enabled and "adapt_vqe_cold" not in enabled:
        enabled.insert(enabled.index("adapt_vqe_warm"), "adapt_vqe_cold")
    return enabled


def get_all_bond_lengths(config: dict[str, Any]) -> list[float]:
    bond_cfg = config["molecule"]["bond_lengths"]
    if "values" in bond_cfg:
        return [float(v) for v in bond_cfg["values"]]
    values = np.linspace(
        float(bond_cfg["start"]),
        float(bond_cfg["stop"]),
        int(bond_cfg["num_points"]),
    )
    return [float(v) for v in values]


def apply_sapova_repro_overrides(config: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(config)
    repro = merged.get("sapova_repro", {})
    if not repro.get("enabled", False):
        return merged
    bond_length = float(repro.get("bond_length", 1.128))
    merged["molecule"]["bond_lengths"] = {
        "start": bond_length,
        "stop": bond_length,
        "num_points": 1,
        "values": [bond_length],
    }
    if not bool(repro.get("run_full_algorithms", False)):
        merged.setdefault("warm_start", {})["enabled"] = False
        merged.setdefault("adapt_vqe", {})["max_adapt_iterations"] = int(
            repro.get(
                "max_adapt_iterations",
                merged.get("adapt_vqe", {}).get("max_adapt_iterations", 150),
            )
        )
    return merged


def ensure_results_dirs(root: str | Path | None = None, config: dict[str, Any] | None = None) -> dict[str, Path]:
    base = Path(root) if root else get_project_root()
    output_cfg = (config or {}).get("output", {})
    results = {
        "raw": base / str(output_cfg.get("raw_directory", "results/raw")),
        "processed": base / str(output_cfg.get("processed_directory", "results/processed")),
        "figures": base / str(output_cfg.get("figures_directory", "results/figures")),
    }
    for path in results.values():
        path.mkdir(parents=True, exist_ok=True)
    return results
