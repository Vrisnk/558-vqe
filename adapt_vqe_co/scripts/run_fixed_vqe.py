from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_all_bond_lengths, load_config
from src.exact_solver import ExactResult
from src.fixed_vqe import FixedVQEResult, run_fixed_uccsd_vqe
from src.metrics import save_all_results
from src.pipeline import (
    _get_checkpoint_dir,
    _load_stage_results,
    _save_stage_results,
    _stage_cache_signature,
    build_scan_data,
    run_exact_scan,
    run_fixed_scan,
)
from src.utils import format_seconds, load_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed UCCSD VQE for the CO scan.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config file.")
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    config = load_config(project_root / args.config)
    try:
        checkpoint_dir = _get_checkpoint_dir(config, project_root)
        points = build_scan_data(config, checkpoint_dir=checkpoint_dir)
        exact_results = run_exact_scan(points)
        fixed_results = run_fixed_scan(points, config, checkpoint_dir=checkpoint_dir)
        save_all_results(
            points=points,
            exact_results=exact_results,
            fixed_results=fixed_results,
            adapt_cold_results=[],
            adapt_warm_results=[],
            resource_validation=[point.resource_validation for point in points],
            config=config,
            root=project_root,
        )
    except RuntimeError as exc:
        if _is_prepared_points_cache_error(exc):
            _continue_with_missing_bonds_only(config, project_root, checkpoint_dir)
            return
        raise SystemExit(str(exc)) from exc


def _continue_with_missing_bonds_only(config: dict, project_root: Path, checkpoint_dir: Path | None) -> None:
    if checkpoint_dir is None:
        raise SystemExit("Prepared-points cache is unavailable and checkpointing is disabled.")

    all_bond_lengths = get_all_bond_lengths(config)
    stage_signature = _stage_cache_signature(config, all_bond_lengths)
    existing_fixed_results = _load_stage_results(
        checkpoint_dir,
        "fixed_uccsd_vqe_results.partial.json",
        FixedVQEResult,
        cache_signature=stage_signature,
    )
    if not existing_fixed_results:
        raise SystemExit(
            "Prepared-points cache is unavailable and no reusable fixed-VQE checkpoint was found."
        )

    existing_exact_results = _load_raw_results(
        project_root / "results" / "raw" / "exact_results.json",
        ExactResult,
    )
    existing_resource_validation = _load_raw_json_list(
        project_root / "results" / "raw" / "resource_validation.json"
    )

    existing_fixed_by_bond = {_bond_key(result.bond_length): result for result in existing_fixed_results}
    missing_bond_lengths = [
        bond_length
        for bond_length in all_bond_lengths
        if _bond_key(bond_length) not in existing_fixed_by_bond
    ]
    if not missing_bond_lengths:
        print("[fixed] all configured bond lengths already have cached results.")
        return

    print(
        "[checkpoint] prepared CO cache is unavailable; "
        "continuing from the fixed-VQE checkpoint and preparing only missing bond lengths: "
        + ", ".join(f"{bond_length:.4f}" for bond_length in missing_bond_lengths)
    )

    reduced_config = deepcopy(config)
    reduced_config["molecule"]["bond_lengths"] = {
        "values": [float(value) for value in missing_bond_lengths],
        "start": float(missing_bond_lengths[0]),
        "stop": float(missing_bond_lengths[-1]),
        "num_points": len(missing_bond_lengths),
    }
    reduced_config.setdefault("checkpointing", {})["require_prepared_points_cache"] = False

    missing_points = build_scan_data(reduced_config, checkpoint_dir=None)
    full_index_by_bond = {
        _bond_key(bond_length): index for index, bond_length in enumerate(all_bond_lengths, start=1)
    }
    use_previous = bool(config.get("fixed_vqe", {}).get("inherit_previous_parameters", True))
    previous_parameters = None

    exact_by_bond = {_bond_key(result.bond_length): result for result in existing_exact_results}
    resource_by_bond = {
        _bond_key(record["bond_length"]): record for record in existing_resource_validation
    }

    for point in missing_points:
        bond_key = _bond_key(point.problem_data.bond_length)
        full_index = full_index_by_bond[bond_key]
        previous_parameters = _previous_parameters_for_bond(
            all_bond_lengths,
            existing_fixed_by_bond,
            point.problem_data.bond_length,
        ) if use_previous else None
        print(
            f"[fixed {full_index}/{len(all_bond_lengths)}] starting r={point.problem_data.bond_length:.4f} A "
            f"| init={'previous-geometry' if previous_parameters is not None else 'zeros'}"
        )
        result = run_fixed_uccsd_vqe(
            point.problem_data,
            point.hamiltonian_data,
            point.exact_result,
            config,
            operator_pool=point.operator_pool,
            initial_parameters=previous_parameters,
            progress_label=f"fixed {full_index}/{len(all_bond_lengths)} r={point.problem_data.bond_length:.4f} A",
        )
        existing_fixed_by_bond[bond_key] = result
        exact_by_bond[bond_key] = point.exact_result
        resource_by_bond[bond_key] = point.resource_validation
        ordered_fixed_results = _ordered_values(existing_fixed_by_bond, all_bond_lengths)
        _save_stage_results(
            checkpoint_dir,
            "fixed_uccsd_vqe_results.partial.json",
            ordered_fixed_results,
            cache_signature=stage_signature,
        )
        print(
            f"[fixed {full_index}/{len(all_bond_lengths)}] finished r={point.problem_data.bond_length:.4f} A "
            f"| evals={result.optimizer_evals} | runtime={format_seconds(result.runtime_seconds)} "
            f"| abs_error={result.absolute_error:.6e} | status={result.optimizer_status}"
        )

    save_all_results(
        points=missing_points,
        exact_results=_ordered_values(exact_by_bond, all_bond_lengths),
        fixed_results=_ordered_values(existing_fixed_by_bond, all_bond_lengths),
        adapt_cold_results=[],
        adapt_warm_results=[],
        resource_validation=_ordered_values(resource_by_bond, all_bond_lengths),
        config=config,
        root=project_root,
    )


def _is_prepared_points_cache_error(exc: RuntimeError) -> bool:
    return "Prepared CO problem cache could not be reused" in str(exc)


def _load_raw_results(path: Path, cls):
    if not path.exists():
        return []
    rows = load_json(path)
    try:
        return [cls(**row) for row in rows]
    except Exception:
        return []


def _load_raw_json_list(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = load_json(path)
    return rows if isinstance(rows, list) else []


def _previous_parameters_for_bond(
    all_bond_lengths: list[float],
    fixed_by_bond: dict[str, FixedVQEResult],
    current_bond_length: float,
) -> list[float] | None:
    try:
        current_index = next(
            index for index, value in enumerate(all_bond_lengths) if _bond_key(value) == _bond_key(current_bond_length)
        )
    except StopIteration:
        return None
    for previous_index in range(current_index - 1, -1, -1):
        previous = fixed_by_bond.get(_bond_key(all_bond_lengths[previous_index]))
        if previous is not None:
            return list(previous.final_parameters)
    return None


def _ordered_values(items_by_bond: dict[str, object], all_bond_lengths: list[float]) -> list[object]:
    ordered = []
    for bond_length in all_bond_lengths:
        value = items_by_bond.get(_bond_key(bond_length))
        if value is not None:
            ordered.append(value)
    return ordered


def _bond_key(bond_length: float) -> str:
    return f"{float(bond_length):.8f}"


if __name__ == "__main__":
    main()
