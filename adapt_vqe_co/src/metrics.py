from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.adapt_vqe import build_adapt_ansatz
from src.config import ensure_results_dirs
from src.fixed_vqe import (
    bind_uccsd_like_circuit,
    build_hartree_fock_state,
    build_parameterized_uccsd_like_circuit,
)
from src.operator_pool import summarize_operator_pool
from src.utils import save_json


def build_resource_validation_record(problem_data, hamiltonian_data, operator_pool: list, config: dict) -> dict[str, Any]:
    pool_summary = summarize_operator_pool(operator_pool, config, hamiltonian_data.tapered_num_qubits)
    return {
        "bond_length": problem_data.bond_length,
        "full_num_electrons": problem_data.full_num_electrons,
        "full_num_spatial_orbitals": problem_data.full_num_spatial_orbitals,
        "post_frozen_core_num_electrons": problem_data.active_num_electrons,
        "post_frozen_core_num_spatial_orbitals": problem_data.active_num_spatial_orbitals,
        "pyscf_topgroup": getattr(problem_data, "pyscf_topgroup", None),
        "pyscf_groupname": getattr(problem_data, "pyscf_groupname", None),
        "pyscf_irrep_names": getattr(problem_data, "pyscf_irrep_names", None),
        "full_spatial_orbital_irreps": getattr(problem_data, "full_spatial_orbital_irreps", None),
        "active_spatial_orbital_irreps": getattr(problem_data, "active_spatial_orbital_irreps", None),
        "pre_taper_num_qubits": hamiltonian_data.untapered_num_qubits,
        "post_taper_num_qubits": hamiltonian_data.tapered_num_qubits,
        "num_tapered_qubits": hamiltonian_data.num_tapered_qubits,
        "z2_symmetry_labels": hamiltonian_data.tapering_data.z2_symmetry_labels,
        "num_z2_symmetries": len(hamiltonian_data.tapering_data.z2_symmetry_labels),
        "tapering_sector": hamiltonian_data.tapering_data.sector,
        "tapering_values": hamiltonian_data.tapering_data.tapering_values,
        "hf_bitstring_untapered": hamiltonian_data.tapering_data.hf_bitstring,
        "hf_bitstring_tapered": hamiltonian_data.tapering_data.tapered_hf_bitstring,
        "clifford_num_qubits": hamiltonian_data.tapering_data.clifford_num_qubits,
        **pool_summary,
    }


def save_all_results(
    points: list | None,
    exact_results: list,
    fixed_results: list,
    adapt_cold_results: list,
    adapt_warm_results: list,
    resource_validation: list[dict[str, Any]],
    config: dict,
    root: str | Path | None = None,
) -> dict[str, Path]:
    directories = ensure_results_dirs(root, config=config)
    save_json(directories["raw"] / "resource_validation.json", resource_validation)
    save_json(directories["raw"] / "exact_results.json", exact_results)
    save_json(directories["raw"] / "fixed_uccsd_vqe_results.json", fixed_results)
    save_json(directories["raw"] / "adapt_cold_results.json", adapt_cold_results)
    save_json(directories["raw"] / "adapt_warm_results.json", adapt_warm_results)
    save_json(
        directories["raw"] / "adapt_gradient_vectors.json",
        build_gradient_vector_records(adapt_cold_results, adapt_warm_results),
    )
    save_ansatz_artifacts(
        points=points or [],
        fixed_results=fixed_results,
        adapt_cold_results=adapt_cold_results,
        adapt_warm_results=adapt_warm_results,
        raw_directory=directories["raw"],
        config=config,
    )

    energy_df = build_energy_comparison_df(exact_results, fixed_results, adapt_cold_results, adapt_warm_results)
    operator_df = build_operator_sequences_df(adapt_cold_results, adapt_warm_results)
    iteration_df = build_iteration_history_df(adapt_cold_results, adapt_warm_results)
    warm_df = build_warm_start_savings_df(adapt_cold_results, adapt_warm_results)
    resource_df = pd.DataFrame(resource_validation)

    energy_df.to_csv(directories["processed"] / "energy_comparison.csv", index=False)
    operator_df.to_csv(directories["processed"] / "operator_sequences.csv", index=False)
    iteration_df.to_csv(directories["processed"] / "adapt_iteration_history.csv", index=False)
    warm_df.to_csv(directories["processed"] / "warm_start_savings.csv", index=False)
    resource_df.to_csv(directories["processed"] / "resource_counts.csv", index=False)
    return directories


def save_ansatz_artifacts(
    points: list,
    fixed_results: list,
    adapt_cold_results: list,
    adapt_warm_results: list,
    raw_directory: Path,
    config: dict,
) -> None:
    if not points:
        return

    ansatz_data_dir = raw_directory / "ansatz_data"
    ansatz_qpy_dir = raw_directory / "ansatz_qpy"
    ansatz_data_dir.mkdir(parents=True, exist_ok=True)
    ansatz_qpy_dir.mkdir(parents=True, exist_ok=True)

    point_by_bond = {_bond_key(point.problem_data.bond_length): point for point in points}
    manifest: list[dict[str, Any]] = []
    for result in list(fixed_results) + list(adapt_cold_results) + list(adapt_warm_results):
        point = point_by_bond.get(_bond_key(result.bond_length))
        if point is None:
            continue
        stem = _ansatz_stem(result.method, result.bond_length)
        metadata = build_ansatz_metadata(result)
        json_path = ansatz_data_dir / f"{stem}.json"
        save_json(json_path, metadata)
        qpy_path = ansatz_qpy_dir / f"{stem}.qpy"
        qpy_saved = save_ansatz_qpy(point, result, qpy_path, config)
        manifest.append(
            {
                "bond_length": result.bond_length,
                "method": result.method,
                "metadata_file": str(json_path),
                "qpy_file": str(qpy_path) if qpy_saved else None,
            }
        )
    save_json(raw_directory / "ansatz_manifest.json", manifest)


def build_ansatz_metadata(result: Any) -> dict[str, Any]:
    metadata = {
        "bond_length": result.bond_length,
        "method": result.method,
        "num_qubits": result.num_qubits,
        "num_parameters": result.num_parameters,
        "final_parameters": list(getattr(result, "final_parameters", [])),
        "selected_operator_sequence": list(getattr(result, "selected_operator_sequence", [])),
        "circuit_depth": getattr(result, "circuit_depth", None),
        "two_qubit_gate_count": getattr(result, "two_qubit_gate_count", None),
    }
    if hasattr(result, "inherited_operator_sequence"):
        metadata["inherited_operator_sequence"] = list(getattr(result, "inherited_operator_sequence", []))
    if hasattr(result, "new_operator_sequence"):
        metadata["new_operator_sequence"] = list(getattr(result, "new_operator_sequence", []))
    return metadata


def save_ansatz_qpy(point: Any, result: Any, path: Path, config: dict) -> bool:
    circuit = reconstruct_final_ansatz_circuit(point, result, config)
    if circuit is None:
        return False
    try:
        from qiskit import qpy
    except Exception:
        return False
    try:
        with path.open("wb") as handle:
            qpy.dump(circuit, handle)
    except Exception:
        return False
    return True


def reconstruct_final_ansatz_circuit(point: Any, result: Any, config: dict):
    hf_state = build_hartree_fock_state(point.problem_data, point.hamiltonian_data)
    if result.method == "fixed_uccsd_vqe":
        template = build_parameterized_uccsd_like_circuit(
            hf_state,
            point.operator_pool,
            trotter_reps=int(config.get("fixed_vqe", {}).get("trotter_reps", 1)),
        )
        return bind_uccsd_like_circuit(template, getattr(result, "final_parameters", []))

    pool_by_label = {operator.label: operator for operator in point.operator_pool}
    selected_ops = []
    for entry in getattr(result, "selected_operator_sequence", []):
        operator = pool_by_label.get(entry.get("operator_label"))
        if operator is not None:
            selected_ops.append(operator)
    final_parameters = list(getattr(result, "final_parameters", []))
    if len(selected_ops) != len(final_parameters):
        return None
    return build_adapt_ansatz(hf_state, selected_ops, final_parameters)


def _ansatz_stem(method: str, bond_length: float) -> str:
    return f"{method}_r_{float(bond_length):.4f}".replace(".", "p")


def _bond_key(bond_length: float) -> str:
    return f"{float(bond_length):.8f}"


def build_gradient_vector_records(adapt_cold_results: list, adapt_warm_results: list) -> list[dict[str, Any]]:
    rows = []
    for result in list(adapt_cold_results) + list(adapt_warm_results):
        for entry in getattr(result, "gradient_vectors", []):
            rows.append(
                {
                    "bond_length": result.bond_length,
                    "method": result.method,
                    "adapt_iteration": entry.get("adapt_iteration"),
                    "gradients": entry.get("gradients", []),
                }
            )
    return rows


def build_energy_comparison_df(exact_results: list, fixed_results: list, adapt_cold_results: list, adapt_warm_results: list) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result in exact_results:
        rows.append(
            {
                "bond_length": result.bond_length,
                "method": result.method,
                "total_energy": result.total_energy,
                "raw_eigenvalue": result.raw_eigenvalue,
                "exact_total_energy": result.total_energy,
                "absolute_error": 0.0,
                "chemical_accuracy_met": True,
                "num_qubits": result.num_qubits,
                "num_parameters": 0,
                "num_selected_singles": 0,
                "num_selected_doubles": 0,
                "circuit_depth": 0,
                "two_qubit_gate_count": 0,
                "optimizer_evals": 0,
                "adapt_iterations": 0,
                "runtime_seconds": 0.0,
            }
        )
    for result in list(fixed_results) + list(adapt_cold_results) + list(adapt_warm_results):
        selected_sequence = getattr(result, "selected_operator_sequence", [])
        num_selected_singles = sum(1 for entry in selected_sequence if entry.get("excitation_type") == "single")
        num_selected_doubles = sum(1 for entry in selected_sequence if entry.get("excitation_type") == "double")
        rows.append(
            {
                "bond_length": result.bond_length,
                "method": result.method,
                "total_energy": result.total_energy,
                "raw_eigenvalue": result.raw_vqe_eigenvalue,
                "exact_total_energy": result.exact_total_energy,
                "absolute_error": result.absolute_error,
                "chemical_accuracy_met": result.chemical_accuracy_met,
                "num_qubits": result.num_qubits,
                "num_parameters": result.num_parameters,
                "num_selected_singles": getattr(result, "num_selected_singles", num_selected_singles),
                "num_selected_doubles": getattr(result, "num_selected_doubles", num_selected_doubles),
                "circuit_depth": result.circuit_depth,
                "two_qubit_gate_count": result.two_qubit_gate_count,
                "optimizer_evals": getattr(result, "optimizer_evals", getattr(result, "optimizer_evals_total", 0)),
                "adapt_iterations": getattr(result, "total_adapt_iterations", getattr(result, "new_growth_iterations", 0)),
                "runtime_seconds": result.runtime_seconds,
            }
        )
    columns = [
        "bond_length",
        "method",
        "total_energy",
        "raw_eigenvalue",
        "exact_total_energy",
        "absolute_error",
        "chemical_accuracy_met",
        "num_qubits",
        "num_parameters",
        "num_selected_singles",
        "num_selected_doubles",
        "circuit_depth",
        "two_qubit_gate_count",
        "optimizer_evals",
        "adapt_iterations",
        "runtime_seconds",
    ]
    return pd.DataFrame(rows, columns=columns).sort_values(["bond_length", "method"]).reset_index(drop=True)


def build_operator_sequences_df(adapt_cold_results: list, adapt_warm_results: list) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result in list(adapt_cold_results) + list(adapt_warm_results):
        for selection_order, entry in enumerate(result.selected_operator_sequence, start=1):
            rows.append(
                {
                    "bond_length": result.bond_length,
                    "method": result.method,
                    "adapt_iteration": entry.get("adapt_iteration", selection_order),
                    "operator_pool_index": entry.get("operator_pool_index"),
                    "operator_label": entry.get("operator_label"),
                    "excitation_type": entry.get("excitation_type"),
                    "occupied_indices": tuple(entry.get("occupied_indices", [])),
                    "virtual_indices": tuple(entry.get("virtual_indices", [])),
                    "gradient": entry.get("gradient"),
                    "abs_gradient": entry.get("abs_gradient"),
                    "selection_order": selection_order,
                    "is_inherited_from_previous_geometry": entry.get("is_inherited_from_previous_geometry", False),
                    "is_new_after_warm_start": entry.get("is_new_after_warm_start", result.method == "adapt_vqe_warm"),
                }
            )
    columns = [
        "bond_length",
        "method",
        "adapt_iteration",
        "operator_pool_index",
        "operator_label",
        "excitation_type",
        "occupied_indices",
        "virtual_indices",
        "gradient",
        "abs_gradient",
        "selection_order",
        "is_inherited_from_previous_geometry",
        "is_new_after_warm_start",
    ]
    return pd.DataFrame(rows, columns=columns)


def build_iteration_history_df(adapt_cold_results: list, adapt_warm_results: list) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result in adapt_cold_results:
        rows.extend(result.iteration_history)
    for result in adapt_warm_results:
        for entry in result.new_operator_sequence:
            rows.append(
                {
                    "bond_length": result.bond_length,
                    "method": result.method,
                    "adapt_iteration": entry.get("adapt_iteration"),
                    "selected_operator_label": entry.get("operator_label"),
                    "max_abs_gradient": entry.get("abs_gradient"),
                    "energy_after_optimization": entry.get("energy_after_optimization"),
                    "raw_eigenvalue_after_optimization": None,
                    "optimizer_evals_for_iteration": None,
                    "num_parameters": entry.get("num_parameters_after_selection"),
                }
            )
    columns = [
        "bond_length",
        "method",
        "adapt_iteration",
        "selected_operator_label",
        "max_abs_gradient",
        "energy_after_optimization",
        "raw_eigenvalue_after_optimization",
        "optimizer_evals_for_iteration",
        "num_parameters",
    ]
    return pd.DataFrame(rows, columns=columns)


def build_warm_start_savings_df(adapt_cold_results: list, adapt_warm_results: list) -> pd.DataFrame:
    cold_by_bond = {result.bond_length: result for result in adapt_cold_results}
    rows = []
    for result in adapt_warm_results:
        cold = cold_by_bond.get(result.bond_length)
        if cold is None:
            continue
        rows.append(
            {
                "bond_length": result.bond_length,
                "cold_adapt_iterations": cold.total_adapt_iterations,
                "warm_new_adapt_iterations": result.new_growth_iterations,
                "iteration_savings": cold.total_adapt_iterations - result.new_growth_iterations,
                "cold_optimizer_evals": cold.optimizer_evals_total,
                "warm_optimizer_evals": result.optimizer_evals_total,
                "optimizer_eval_savings": cold.optimizer_evals_total - result.optimizer_evals_total,
                "cold_num_parameters": cold.num_parameters,
                "warm_num_parameters": result.num_parameters,
                "num_inherited_operators": result.num_inherited_operators,
                "num_new_operators": result.num_new_operators,
                "max_gradient_after_transfer": result.max_gradient_after_transfer,
                "warm_start_success_without_growth": result.warm_start_success_without_growth,
            }
        )
    columns = [
        "bond_length",
        "cold_adapt_iterations",
        "warm_new_adapt_iterations",
        "iteration_savings",
        "cold_optimizer_evals",
        "warm_optimizer_evals",
        "optimizer_eval_savings",
        "cold_num_parameters",
        "warm_num_parameters",
        "num_inherited_operators",
        "num_new_operators",
        "max_gradient_after_transfer",
        "warm_start_success_without_growth",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        return frame
    return frame.sort_values("bond_length").reset_index(drop=True)


def sequence_distance_df(adapt_cold_results: list) -> pd.DataFrame:
    ordered = sorted(adapt_cold_results, key=lambda item: item.bond_length)
    rows = []
    previous_labels: list[str] | None = None
    previous_bond: float | None = None
    for result in ordered:
        labels = [entry["operator_label"] for entry in result.selected_operator_sequence]
        if previous_labels is None:
            rows.append(
                {
                    "bond_length": result.bond_length,
                    "previous_bond_length": None,
                    "jaccard_distance": 0.0,
                    "edit_distance": 0,
                }
            )
        else:
            rows.append(
                {
                    "bond_length": result.bond_length,
                    "previous_bond_length": previous_bond,
                    "jaccard_distance": jaccard_distance(previous_labels, labels),
                    "edit_distance": levenshtein_distance(previous_labels, labels),
                }
            )
        previous_labels = labels
        previous_bond = result.bond_length
    return pd.DataFrame(rows)


def jaccard_distance(left: list[str], right: list[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    if not union:
        return 0.0
    return 1.0 - (len(left_set & right_set) / len(union))


def levenshtein_distance(left: list[str], right: list[str]) -> int:
    if not left:
        return len(right)
    if not right:
        return len(left)
    dp = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i in range(len(left) + 1):
        dp[i][0] = i
    for j in range(len(right) + 1):
        dp[0][j] = j
    for i, left_value in enumerate(left, start=1):
        for j, right_value in enumerate(right, start=1):
            cost = 0 if left_value == right_value else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[-1][-1]
