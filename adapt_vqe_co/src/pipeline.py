from __future__ import annotations

import hashlib
import json
import pickle
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.adapt_vqe import AdaptResult, run_adapt_vqe_cold
from src.config import ensure_results_dirs, get_all_bond_lengths, get_bond_lengths
from src.exact_solver import solve_exact
from src.fixed_vqe import FixedVQEResult, run_fixed_uccsd_vqe
from src.hamiltonian import build_qubit_hamiltonian
from src.metrics import build_resource_validation_record, save_all_results
from src.molecule import build_electronic_structure_problem
from src.operator_pool import build_symmetry_reduced_uccsd_pool
from src.plotting import make_all_plots
from src.utils import dataclass_to_dict, format_seconds, load_json, save_json
from src.warm_start import WarmAdaptResult, run_adapt_vqe_warm


@dataclass
class BenchmarkPoint:
    problem_data: object
    hamiltonian_data: object
    operator_pool: list
    exact_result: object
    resource_validation: dict


ALL_STAGE_NAMES = ("exact", "fixed_uccsd_vqe", "adapt_vqe_cold", "adapt_vqe_warm")
STAGE_NAME_ALIASES = {
    "exact": "exact",
    "fixed": "fixed_uccsd_vqe",
    "fixed_uccsd_vqe": "fixed_uccsd_vqe",
    "uccsd": "fixed_uccsd_vqe",
    "vqe": "fixed_uccsd_vqe",
    "adapt": "adapt_vqe_cold",
    "adapt_vqe": "adapt_vqe_cold",
    "adapt_vqe_cold": "adapt_vqe_cold",
    "cold": "adapt_vqe_cold",
    "warm": "adapt_vqe_warm",
    "adapt_vqe_warm": "adapt_vqe_warm",
}


def build_scan_data(config: dict, checkpoint_dir: Path | None = None) -> list[BenchmarkPoint]:
    full_bond_lengths = get_all_bond_lengths(config)
    bond_lengths = get_bond_lengths(config)
    checkpoint_cfg = config.get("checkpointing", {})
    cache_signature = _prepared_points_signature(config, full_bond_lengths)
    cached_points, cache_status = _load_prepared_points_cache(checkpoint_dir, cache_signature, bond_lengths)
    if cached_points is not None and len(cached_points) == len(bond_lengths):
        print(f"Reusing {len(cached_points)} prepared CO problems from checkpoint cache.")
        return cached_points
    if bool(checkpoint_cfg.get("require_prepared_points_cache", False)):
        raise RuntimeError(
            "Prepared CO problem cache could not be reused: "
            f"{_describe_prepared_points_cache_status(cache_status)}."
        )
    if cached_points is None and cache_status not in {None, "missing"}:
        print(
            "[checkpoint] prepared CO problem cache not reusable "
            f"({_describe_prepared_points_cache_status(cache_status)}); rebuilding."
        )

    points: list[BenchmarkPoint] = list(cached_points or [])
    starting_index = len(points)
    progress = tqdm(
        bond_lengths[starting_index:],
        desc="Preparing CO problems",
        total=len(bond_lengths),
        initial=starting_index,
    )
    for bond_length in progress:
        problem_data = build_electronic_structure_problem(bond_length, config)
        hamiltonian_data = build_qubit_hamiltonian(problem_data, config)
        operator_pool = build_symmetry_reduced_uccsd_pool(problem_data, hamiltonian_data, config)
        exact_result = solve_exact(hamiltonian_data)
        resource_validation = build_resource_validation_record(problem_data, hamiltonian_data, operator_pool, config)
        print(_format_resource_summary(problem_data.bond_length, resource_validation))
        points.append(
            BenchmarkPoint(
                problem_data=problem_data,
                hamiltonian_data=hamiltonian_data,
                operator_pool=operator_pool,
                exact_result=exact_result,
                resource_validation=resource_validation,
            )
        )
        _save_prepared_points_cache(checkpoint_dir, cache_signature, full_bond_lengths, points)
    return points


def run_exact_scan(points: list[BenchmarkPoint]) -> list:
    return [point.exact_result for point in points]


def run_fixed_scan(points: list[BenchmarkPoint], config: dict, checkpoint_dir: Path | None = None) -> list[FixedVQEResult]:
    total_points = len(points)
    stage_signature = _stage_cache_signature(config, get_all_bond_lengths(config))
    cached_results = _load_stage_results(
        checkpoint_dir,
        "fixed_uccsd_vqe_results.partial.json",
        FixedVQEResult,
        stage_signature,
    )
    cached_by_bond = {_bond_key(result.bond_length): result for result in cached_results}
    results: list[FixedVQEResult] = []
    previous_parameters: np.ndarray | None = None
    use_previous = bool(config.get("fixed_vqe", {}).get("inherit_previous_parameters", True))
    max_new_results = _max_new_points_for_stage(config, "fixed_uccsd_vqe")
    new_results_this_run = 0

    for index, point in enumerate(points, start=1):
        bond_length = point.problem_data.bond_length
        bond_key = _bond_key(bond_length)
        cached = cached_by_bond.get(bond_key)
        if cached is not None:
            print(f"[fixed {index}/{total_points}] reused cached result for r={bond_length:.4f} A")
            results.append(cached)
            if use_previous:
                previous_parameters = np.asarray(cached.final_parameters, dtype=float)
            continue

        if max_new_results is not None and new_results_this_run >= max_new_results:
            print(
                f"[fixed] reached per-run limit of {max_new_results} new bond lengths. "
                f"Rerun the same command to continue from r={bond_length:.4f} A."
            )
            break

        initial_parameters = previous_parameters if use_previous else None
        print(
            f"[fixed {index}/{total_points}] starting r={bond_length:.4f} A "
            f"| init={'previous-geometry' if initial_parameters is not None else 'zeros'}"
        )
        result = run_fixed_uccsd_vqe(
            point.problem_data,
            point.hamiltonian_data,
            point.exact_result,
            config,
            operator_pool=point.operator_pool,
            initial_parameters=initial_parameters,
            progress_label=f"fixed {index}/{total_points} r={bond_length:.4f} A",
        )
        results.append(result)
        cached_by_bond[bond_key] = result
        if use_previous:
            previous_parameters = np.asarray(result.final_parameters, dtype=float)
        new_results_this_run += 1
        _save_stage_results(checkpoint_dir, "fixed_uccsd_vqe_results.partial.json", results, cache_signature=stage_signature)
        print(
            f"[fixed {index}/{total_points}] finished r={bond_length:.4f} A "
            f"| evals={result.optimizer_evals} | runtime={format_seconds(result.runtime_seconds)} "
            f"| abs_error={result.absolute_error:.6e} | status={result.optimizer_status}"
        )
    return results


def run_cold_adapt_scan(points: list[BenchmarkPoint], config: dict, checkpoint_dir: Path | None = None) -> list[AdaptResult]:
    total_points = len(points)
    stage_signature = _stage_cache_signature(config, get_all_bond_lengths(config))
    cached_results = _load_stage_results(
        checkpoint_dir,
        "adapt_cold_results.partial.json",
        AdaptResult,
        stage_signature,
    )
    cached_by_bond = {_bond_key(result.bond_length): result for result in cached_results}
    results: list[AdaptResult] = []
    max_new_results = _max_new_points_for_stage(config, "adapt_vqe_cold")
    new_results_this_run = 0
    for index, point in enumerate(points, start=1):
        bond_length = point.problem_data.bond_length
        bond_key = _bond_key(bond_length)
        cached = cached_by_bond.get(bond_key)
        if cached is not None:
            print(f"[adapt-cold {index}/{total_points}] reused cached result for r={bond_length:.4f} A")
            results.append(cached)
            continue
        if max_new_results is not None and new_results_this_run >= max_new_results:
            print(
                f"[adapt-cold] reached per-run limit of {max_new_results} new bond lengths. "
                f"Rerun the same command to continue from r={bond_length:.4f} A."
            )
            break
        print(f"[adapt-cold {index}/{total_points}] starting r={bond_length:.4f} A")
        result = run_adapt_vqe_cold(
            point.problem_data,
            point.hamiltonian_data,
            point.exact_result,
            config,
            operator_pool=point.operator_pool,
        )
        results.append(result)
        cached_by_bond[bond_key] = result
        new_results_this_run += 1
        _save_stage_results(checkpoint_dir, "adapt_cold_results.partial.json", results, cache_signature=stage_signature)
        print(
            f"[adapt-cold {index}/{total_points}] finished r={bond_length:.4f} A "
            f"| iterations={result.total_adapt_iterations} | evals={result.optimizer_evals_total} "
            f"| runtime={format_seconds(result.runtime_seconds)}"
        )
    return results


def run_warm_adapt_scan(
    points: list[BenchmarkPoint],
    cold_results: list[AdaptResult],
    config: dict,
    checkpoint_dir: Path | None = None,
) -> list[WarmAdaptResult]:
    points_by_bond = {point.problem_data.bond_length: point for point in points}
    ordered_bonds = sorted(points_by_bond)
    stage_signature = _stage_cache_signature(config, get_all_bond_lengths(config))
    cached_results = _load_stage_results(
        checkpoint_dir,
        "adapt_warm_results.partial.json",
        WarmAdaptResult,
        stage_signature,
    )
    cached_by_bond = {_bond_key(result.bond_length): result for result in cached_results}
    warm_results: list[WarmAdaptResult] = []
    previous_result = None
    cold_by_bond = {result.bond_length: result for result in cold_results}
    total_points = len(ordered_bonds)
    max_new_results = _max_new_points_for_stage(config, "adapt_vqe_warm")
    new_results_this_run = 0
    for index, bond_length in enumerate(ordered_bonds, start=1):
        point = points_by_bond[bond_length]
        cached = cached_by_bond.get(_bond_key(bond_length))
        if cached is not None:
            print(f"[adapt-warm {index}/{total_points}] reused cached result for r={bond_length:.4f} A")
            warm_results.append(cached)
            previous_result = cached
            continue

        if max_new_results is not None and new_results_this_run >= max_new_results:
            print(
                f"[adapt-warm] reached per-run limit of {max_new_results} new bond lengths. "
                f"Rerun the same command to continue from r={bond_length:.4f} A."
            )
            break

        if previous_result is None:
            seed = cold_by_bond[bond_length]
            warm_result = seed_warm_result_from_cold(seed)
        else:
            print(f"[adapt-warm {index}/{total_points}] starting r={bond_length:.4f} A")
            warm_result = run_adapt_vqe_warm(
                point.problem_data,
                point.hamiltonian_data,
                point.exact_result,
                previous_result,
                config,
                operator_pool=point.operator_pool,
            )
        warm_results.append(warm_result)
        previous_result = warm_result
        if cached is None:
            new_results_this_run += 1
        _save_stage_results(checkpoint_dir, "adapt_warm_results.partial.json", warm_results, cache_signature=stage_signature)
        print(
            f"[adapt-warm {index}/{total_points}] finished r={bond_length:.4f} A "
            f"| inherited={warm_result.num_inherited_operators} | new={warm_result.num_new_operators} "
            f"| evals={warm_result.optimizer_evals_total} | runtime={format_seconds(warm_result.runtime_seconds)}"
        )
    return warm_results


def seed_warm_result_from_cold(cold_result: AdaptResult) -> WarmAdaptResult:
    return WarmAdaptResult(
        bond_length=cold_result.bond_length,
        method="adapt_vqe_warm",
        raw_vqe_eigenvalue=cold_result.raw_vqe_eigenvalue,
        total_energy=cold_result.total_energy,
        exact_total_energy=cold_result.exact_total_energy,
        absolute_error=cold_result.absolute_error,
        chemical_accuracy_met=cold_result.chemical_accuracy_met,
        num_qubits=cold_result.num_qubits,
        num_parameters=cold_result.num_parameters,
        num_inherited_operators=0,
        num_new_operators=cold_result.num_parameters,
        total_operator_count=cold_result.num_parameters,
        inherited_optimizer_evals=0,
        growth_optimizer_evals=cold_result.optimizer_evals_total,
        optimizer_evals_total=cold_result.optimizer_evals_total,
        max_gradient_after_transfer=cold_result.final_max_gradient,
        warm_start_success_without_growth=False,
        circuit_depth=cold_result.circuit_depth,
        two_qubit_gate_count=cold_result.two_qubit_gate_count,
        runtime_seconds=cold_result.runtime_seconds,
        selected_operator_sequence=[
            {**entry, "method": "adapt_vqe_warm", "is_inherited_from_previous_geometry": False, "is_new_after_warm_start": True}
            for entry in cold_result.selected_operator_sequence
        ],
        inherited_operator_sequence=[],
        new_operator_sequence=[
            {**entry, "method": "adapt_vqe_warm", "is_inherited_from_previous_geometry": False, "is_new_after_warm_start": True}
            for entry in cold_result.selected_operator_sequence
        ],
        final_parameters=cold_result.final_parameters,
        new_growth_iterations=cold_result.total_adapt_iterations,
        gradient_vectors=cold_result.gradient_vectors,
    )


def run_full_benchmark(config: dict, project_root: str | Path | None = None) -> dict[str, object]:
    project_root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    ensure_results_dirs(project_root, config=config)
    checkpoint_dir = _get_checkpoint_dir(config, project_root)
    enabled_stages = _enabled_stages(config)
    points = build_scan_data(config, checkpoint_dir=checkpoint_dir)
    exact_results = run_exact_scan(points) if enabled_stages else []
    fixed_results = (
        run_fixed_scan(points, config, checkpoint_dir=checkpoint_dir)
        if "fixed_uccsd_vqe" in enabled_stages
        else []
    )
    adapt_cold_results = (
        run_cold_adapt_scan(points, config, checkpoint_dir=checkpoint_dir)
        if "adapt_vqe_cold" in enabled_stages
        else []
    )
    adapt_warm_results = (
        run_warm_adapt_scan(points, adapt_cold_results, config, checkpoint_dir=checkpoint_dir)
        if "adapt_vqe_warm" in enabled_stages and adapt_cold_results
        else []
    )
    directories = save_all_results(
        points=points,
        exact_results=exact_results,
        fixed_results=fixed_results,
        adapt_cold_results=adapt_cold_results,
        adapt_warm_results=adapt_warm_results,
        resource_validation=[point.resource_validation for point in points],
        config=config,
        root=project_root,
    )
    if bool(config.get("output", {}).get("save_figures", True)):
        make_all_plots(directories["processed"], directories["figures"])
    return {
        "points": points,
        "exact_results": exact_results,
        "fixed_results": fixed_results,
        "adapt_cold_results": adapt_cold_results,
        "adapt_warm_results": adapt_warm_results,
        "directories": directories,
    }


def build_summary_table(exact_results: list, fixed_results: list, adapt_cold_results: list, adapt_warm_results: list) -> pd.DataFrame:
    rows = []
    exact_by_bond = {result.bond_length: result.total_energy for result in exact_results}
    for result in list(fixed_results) + list(adapt_cold_results) + list(adapt_warm_results):
        rows.append(
            {
                "bond_length": result.bond_length,
                "method": result.method,
                "total_energy": result.total_energy,
                "exact_total_energy": exact_by_bond.get(result.bond_length),
                "absolute_error": result.absolute_error,
                "num_parameters": result.num_parameters,
                "optimizer_evals": getattr(result, "optimizer_evals", getattr(result, "optimizer_evals_total", 0)),
            }
        )
    return pd.DataFrame(rows).sort_values(["bond_length", "method"]).reset_index(drop=True)


def _format_resource_summary(bond_length: float, resource_validation: dict) -> str:
    return (
        f"[r={bond_length:.4f} A] "
        f"qubits {resource_validation['pre_taper_num_qubits']} -> {resource_validation['post_taper_num_qubits']} "
        f"| group={resource_validation.get('pyscf_groupname') or resource_validation.get('pyscf_topgroup')} "
        f"| z2={resource_validation.get('num_z2_symmetries')} "
        f"| sector={resource_validation.get('tapering_values')} "
        f"| hf_tapered={resource_validation.get('hf_bitstring_tapered')} "
        f"| pool S/D/T = "
        f"{resource_validation['num_singles_after_symmetry']}/"
        f"{resource_validation['num_doubles_after_symmetry']}/"
        f"{resource_validation['total_excitations_after_symmetry']}"
    )


def _get_checkpoint_dir(config: dict, project_root: Path) -> Path | None:
    checkpoint_cfg = config.get("checkpointing", {})
    if not checkpoint_cfg.get("enabled", False):
        return None
    checkpoint_dir = project_root / str(checkpoint_cfg.get("directory", "results/raw/checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return checkpoint_dir


def _prepared_points_signature(config: dict, bond_lengths: list[float]) -> str:
    payload = {
        "bond_lengths": [float(value) for value in bond_lengths],
        "config": _prepared_points_safe_config(config),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _stage_cache_signature(config: dict, bond_lengths: list[float]) -> str:
    payload = {
        "bond_lengths": [float(value) for value in bond_lengths],
        "config": _signature_safe_config(config),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _signature_safe_config(config: dict) -> dict:
    normalized = deepcopy(dataclass_to_dict(config))
    for transient_key in ("checkpointing", "execution", "output", "progress"):
        normalized.pop(transient_key, None)
    return normalized


def _prepared_points_safe_config(config: dict) -> dict:
    normalized = deepcopy(dataclass_to_dict(config))
    for transient_key in (
        "adapt_vqe",
        "checkpointing",
        "debug",
        "execution",
        "fixed_vqe",
        "optimizer",
        "output",
        "progress",
        "sapova_repro",
        "warm_start",
    ):
        normalized.pop(transient_key, None)
    return normalized


def _prepared_points_cache_path(checkpoint_dir: Path | None) -> Path | None:
    if checkpoint_dir is None:
        return None
    return checkpoint_dir / "prepared_points.pkl"


def _load_prepared_points_cache(
    checkpoint_dir: Path | None,
    cache_signature: str,
    bond_lengths: list[float],
) -> tuple[list[BenchmarkPoint] | None, str | None]:
    cache_path = _prepared_points_cache_path(checkpoint_dir)
    if cache_path is None or not cache_path.exists():
        return None, "missing"
    try:
        with cache_path.open("rb") as handle:
            payload = _compat_pickle_load(handle)
    except Exception as exc:
        return None, f"unreadable:{type(exc).__name__}:{exc}"
    if payload.get("signature") != cache_signature:
        return None, "signature_mismatch"
    points = payload.get("points", [])
    requested_keys = [_bond_key(value) for value in bond_lengths]
    actual_keys = [_bond_key(point.problem_data.bond_length) for point in points]
    if len(actual_keys) >= len(requested_keys):
        if actual_keys[: len(requested_keys)] != requested_keys:
            return None, "bond_grid_mismatch"
        return list(points[: len(requested_keys)]), "ok"
    if requested_keys[: len(actual_keys)] != actual_keys:
        return None, "bond_grid_mismatch"
    return list(points), "partial_prefix"


def _save_prepared_points_cache(
    checkpoint_dir: Path | None,
    cache_signature: str,
    bond_lengths: list[float],
    points: list[BenchmarkPoint],
) -> None:
    cache_path = _prepared_points_cache_path(checkpoint_dir)
    if cache_path is None:
        return
    payload = {
        "signature": cache_signature,
        "bond_lengths": [float(value) for value in bond_lengths],
        "points": points,
    }
    try:
        with cache_path.open("wb") as handle:
            pickle.dump(payload, handle)
    except Exception:
        pass


def _describe_prepared_points_cache_status(status: str | None) -> str:
    if isinstance(status, str) and status.startswith("unreadable:"):
        _, exc_type, exc_message = (status.split(":", 2) + ["", ""])[:3]
        detail = f"{exc_type}: {exc_message}".strip(": ").strip()
        if detail:
            return f"prepared_points.pkl could not be read ({detail})"
        return "prepared_points.pkl could not be read"
    descriptions = {
        None: "unknown cache state",
        "missing": "prepared_points.pkl was not found",
        "signature_mismatch": "the prepared-points cache signature does not match this config",
        "bond_grid_mismatch": "the prepared-points cache does not match the requested bond-length grid",
        "partial_prefix": "only a prefix of the requested prepared points is cached",
        "ok": "cache reuse succeeded",
    }
    return descriptions.get(status, f"cache status '{status}'")


def _compat_pickle_load(handle):
    original_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(max(original_limit, 20000))
        return _CompatUnpickler(handle).load()
    finally:
        sys.setrecursionlimit(original_limit)


class _CompatUnpickler(pickle.Unpickler):
    """Load older prepared-point pickles across minor import-path changes."""

    def find_class(self, module: str, name: str):
        try:
            return super().find_class(module, name)
        except (AttributeError, ImportError, ModuleNotFoundError) as exc:
            resolved = _COMPAT_GLOBAL_ALIASES.get((module, name))
            if resolved is not None:
                alias_module, alias_name = resolved
                return super().find_class(alias_module, alias_name)
            message = f"{exc} while resolving pickle global {module}.{name}"
            raise type(exc)(message) from exc


_COMPAT_GLOBAL_ALIASES: dict[tuple[str, str], tuple[str, str]] = {
    # Add targeted legacy aliases here if an older prepared_points.pkl references moved globals.
}


def _load_stage_results(checkpoint_dir: Path | None, filename: str, cls, cache_signature: str | None = None):
    if checkpoint_dir is None:
        return []
    path = checkpoint_dir / filename
    if not path.exists():
        return []
    try:
        payload = load_json(path)
    except Exception:
        return []
    if cache_signature is not None and payload.get("signature") not in {None, cache_signature}:
        return []
    rows = payload.get("results", payload)
    try:
        return [cls(**row) for row in rows]
    except Exception:
        return []


def _save_stage_results(
    checkpoint_dir: Path | None,
    filename: str,
    results: list,
    cache_signature: str | None,
) -> None:
    if checkpoint_dir is None:
        return
    path = checkpoint_dir / filename
    payload = {"signature": cache_signature, "results": results}
    save_json(path, payload)


def _bond_key(bond_length: float) -> str:
    return f"{float(bond_length):.8f}"


def _enabled_stages(config: dict) -> set[str]:
    execution_cfg = config.get("execution", {})
    requested = execution_cfg.get("enabled_stages")
    if not requested:
        enabled = {"exact", "fixed_uccsd_vqe", "adapt_vqe_cold"}
        if bool(config.get("warm_start", {}).get("enabled", True)):
            enabled.add("adapt_vqe_warm")
        return enabled

    enabled = {
        canonical
        for item in requested
        if (canonical := STAGE_NAME_ALIASES.get(str(item).strip().lower())) is not None
    }
    if "adapt_vqe_warm" in enabled and "adapt_vqe_cold" not in enabled:
        print("[execution] warm ADAPT requires cold ADAPT results; skipping warm stage.")
        enabled.discard("adapt_vqe_warm")
    if "adapt_vqe_warm" in enabled and not bool(config.get("warm_start", {}).get("enabled", True)):
        print("[execution] warm_start.enabled is false; skipping warm ADAPT stage.")
        enabled.discard("adapt_vqe_warm")
    return enabled


def _max_new_points_for_stage(config: dict, stage_name: str) -> int | None:
    stage_key = STAGE_NAME_ALIASES.get(stage_name, stage_name)
    max_points_cfg = config.get("execution", {}).get("max_new_points_per_stage", {})
    if not isinstance(max_points_cfg, dict):
        return None
    aliases = {stage_key}
    aliases.update(alias for alias, canonical in STAGE_NAME_ALIASES.items() if canonical == stage_key)
    for alias in aliases:
        if alias in max_points_cfg:
            value = max_points_cfg[alias]
            if value in {None, False}:
                return None
            return max(0, int(value))
    return None
