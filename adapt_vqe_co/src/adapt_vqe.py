from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit.quantum_info import Statevector

from src.fixed_vqe import (
    bind_uccsd_like_circuit,
    build_hartree_fock_state,
    build_uccsd_like_circuit,
    make_energy_evaluator,
    minimize_energy,
)
from src.operator_pool import PoolOperator, build_symmetry_reduced_uccsd_pool
from src.utils import (
    chemical_accuracy_met,
    circuit_two_qubit_gate_count,
    elapsed_seconds,
    format_seconds,
    maybe_transpile,
    now,
    statevector_energy,
)


@dataclass
class AdaptResult:
    bond_length: float
    method: str
    raw_vqe_eigenvalue: float
    total_energy: float
    exact_total_energy: float
    absolute_error: float
    chemical_accuracy_met: bool
    num_qubits: int
    num_parameters: int
    num_selected_singles: int
    num_selected_doubles: int
    total_adapt_iterations: int
    converged: bool
    final_max_gradient: float
    circuit_depth: int
    two_qubit_gate_count: int
    optimizer_evals_total: int
    runtime_seconds: float
    selected_operator_sequence: list[dict]
    iteration_history: list[dict]
    gradient_vectors: list[dict]
    final_parameters: list[float]


def build_adapt_ansatz(hf_state, selected_ops: list[PoolOperator], parameters: np.ndarray | list[float]):
    return build_uccsd_like_circuit(hf_state, selected_ops, parameters)


def compute_candidate_gradient(
    hamiltonian,
    hf_state,
    selected_ops,
    parameters,
    candidate_op,
    epsilon: float = 1.0e-5,
) -> float:
    base_params = np.asarray(parameters, dtype=float)
    plus = np.concatenate([base_params, [float(epsilon)]])
    minus = np.concatenate([base_params, [-float(epsilon)]])
    ops = list(selected_ops) + [candidate_op]
    _, evaluator = make_energy_evaluator(hf_state, ops, hamiltonian)
    energy_plus = evaluator(plus)
    energy_minus = evaluator(minus)
    return float((energy_plus - energy_minus) / (2.0 * float(epsilon)))


def compute_candidate_gradient_commutator(hamiltonian, statevector: Statevector, candidate_op: PoolOperator) -> float:
    commutator = hamiltonian.compose(candidate_op.tapered_qubit_operator) - candidate_op.tapered_qubit_operator.compose(hamiltonian)
    if hasattr(commutator, "simplify"):
        commutator = commutator.simplify()
    observable = (-1j) * commutator
    value = statevector.expectation_value(observable)
    return float(np.real_if_close(value))


def compute_gradient_vector(
    hamiltonian,
    hf_state,
    operator_pool: list[PoolOperator],
    selected_ops: list[PoolOperator],
    parameters: np.ndarray,
    epsilon: float,
    gradient_method: str = "finite_difference",
    progress_label: str | None = None,
    progress_frequency: int = 10,
) -> list[dict]:
    selected_labels = {op.label for op in selected_ops}
    gradients = []
    statevector = None
    gradient_start = now()
    if gradient_method != "finite_difference":
        current_circuit = build_adapt_ansatz(hf_state, selected_ops, parameters)
        statevector = Statevector.from_instruction(current_circuit)
    for operator in operator_pool:
        if operator.label in selected_labels:
            continue
        if gradient_method == "finite_difference":
            gradient = compute_candidate_gradient(
                hamiltonian=hamiltonian,
                hf_state=hf_state,
                selected_ops=selected_ops,
                parameters=parameters,
                candidate_op=operator,
                epsilon=epsilon,
            )
        else:
            gradient = compute_candidate_gradient_commutator(
                hamiltonian=hamiltonian,
                statevector=statevector,
                candidate_op=operator,
            )
        gradients.append(
            {
                "operator_pool_index": operator.index,
                "operator_label": operator.label,
                "excitation_type": operator.excitation_type,
                "occupied_indices": list(operator.occupied_indices),
                "virtual_indices": list(operator.virtual_indices),
                "gradient": float(gradient),
                "abs_gradient": float(abs(gradient)),
            }
        )
        if progress_label and progress_frequency > 0 and len(gradients) % progress_frequency == 0:
            current_best = max(item["abs_gradient"] for item in gradients)
            print(
                f"[{progress_label}] gradients {len(gradients)} | best_abs={current_best:.6f} "
                f"| elapsed={format_seconds(elapsed_seconds(gradient_start))}"
            )
    gradients.sort(key=lambda item: item["abs_gradient"], reverse=True)
    for rank, entry in enumerate(gradients, start=1):
        entry["selected_rank_by_gradient"] = rank
    return gradients


def optimize_selected_sequence(
    hf_state,
    selected_ops: list[PoolOperator],
    initial_parameters: np.ndarray,
    hamiltonian_data,
    config: dict,
    progress_label: str | None = None,
):
    trotter_reps = int(config.get("fixed_vqe", {}).get("trotter_reps", 1))
    template, objective = make_energy_evaluator(
        hf_state,
        selected_ops,
        hamiltonian_data.tapered_qubit_hamiltonian,
        trotter_reps=trotter_reps,
    )
    result, evals = minimize_energy(
        objective,
        initial_parameters,
        config,
        progress_label=progress_label,
    )
    return result, evals, template


def run_adapt_vqe_cold(problem_data, hamiltonian_data, exact_result, config: dict, operator_pool: list[PoolOperator] | None = None) -> AdaptResult:
    operator_pool = operator_pool or build_symmetry_reduced_uccsd_pool(problem_data, hamiltonian_data, config)
    return _run_adapt_vqe(
        problem_data=problem_data,
        hamiltonian_data=hamiltonian_data,
        exact_result=exact_result,
        config=config,
        operator_pool=operator_pool,
        initial_selected_ops=[],
        initial_parameters=np.zeros(0, dtype=float),
        inherited_labels=set(),
        method="adapt_vqe_cold",
    )


def _run_adapt_vqe(
    problem_data,
    hamiltonian_data,
    exact_result,
    config: dict,
    operator_pool: list[PoolOperator],
    initial_selected_ops: list[PoolOperator],
    initial_parameters: np.ndarray,
    inherited_labels: set[str],
    method: str,
) -> AdaptResult:
    start_time = now()
    adapt_cfg = config["adapt_vqe"]
    hf_state = build_hartree_fock_state(problem_data, hamiltonian_data)
    selected_ops = list(initial_selected_ops)
    parameters = np.asarray(initial_parameters, dtype=float)
    epsilon = float(adapt_cfg.get("finite_difference_epsilon", 1.0e-5))
    threshold = float(adapt_cfg.get("gradient_threshold", 1.0e-2))
    max_iterations = int(adapt_cfg.get("max_adapt_iterations", 150))
    gradient_method = str(adapt_cfg.get("gradient_method", "commutator_expectation"))
    progress_frequency = int(
        config.get("progress", {}).get(
            "adapt_gradient_print_frequency",
            adapt_cfg.get("gradient_progress_frequency", 10),
        )
    )
    optimizer_evals_total = 0
    selected_operator_sequence: list[dict] = []
    iteration_history: list[dict] = []
    gradient_vectors: list[dict] = []
    previous_energy: float | None = None
    converged = False
    final_max_gradient = float("inf")

    for adapt_iteration in range(1, max_iterations + 1):
        gradients = compute_gradient_vector(
            hamiltonian=hamiltonian_data.tapered_qubit_hamiltonian,
            hf_state=hf_state,
            operator_pool=operator_pool,
            selected_ops=selected_ops,
            parameters=parameters,
            epsilon=epsilon,
            gradient_method=gradient_method,
            progress_label=f"{method} r={problem_data.bond_length:.4f} A iter={adapt_iteration}",
            progress_frequency=progress_frequency,
        )
        gradient_vectors.append(
            {
                "bond_length": problem_data.bond_length,
                "adapt_iteration": adapt_iteration,
                "gradients": gradients,
            }
        )
        if not gradients:
            final_max_gradient = 0.0
            converged = True
            break
        best = gradients[0]
        final_max_gradient = float(best["abs_gradient"])
        if final_max_gradient < threshold:
            converged = True
            break

        selected_operator = next(op for op in operator_pool if op.index == best["operator_pool_index"])
        selected_ops.append(selected_operator)
        parameters = np.concatenate([parameters, [0.0]])
        optimization_result, evals, optimization_template = optimize_selected_sequence(
            hf_state=hf_state,
            selected_ops=selected_ops,
            initial_parameters=parameters,
            hamiltonian_data=hamiltonian_data,
            config=config,
            progress_label=f"{method} r={problem_data.bond_length:.4f} A opt_iter={adapt_iteration}",
        )
        optimizer_evals_total += evals
        parameters = np.asarray(optimization_result.x, dtype=float)
        raw_energy = float(optimization_result.fun)
        total_energy = raw_energy + hamiltonian_data.nuclear_repulsion_energy + hamiltonian_data.energy_shift
        absolute_error = abs(total_energy - exact_result.total_energy)

        sequence_entry = {
            "bond_length": problem_data.bond_length,
            "method": method,
            "adapt_iteration": adapt_iteration,
            "operator_pool_index": selected_operator.index,
            "operator_label": selected_operator.label,
            "excitation_type": selected_operator.excitation_type,
            "occupied_indices": list(selected_operator.occupied_indices),
            "virtual_indices": list(selected_operator.virtual_indices),
            "gradient": float(best["gradient"]),
            "abs_gradient": float(best["abs_gradient"]),
            "selected_rank_by_gradient": 1,
            "energy_after_optimization": total_energy,
            "absolute_error_after_optimization": absolute_error,
            "num_parameters_after_selection": len(parameters),
            "is_inherited_from_previous_geometry": selected_operator.label in inherited_labels,
            "is_new_after_warm_start": selected_operator.label not in inherited_labels,
        }
        selected_operator_sequence.append(sequence_entry)
        iteration_history.append(
            {
                "bond_length": problem_data.bond_length,
                "method": method,
                "adapt_iteration": adapt_iteration,
                "selected_operator_label": selected_operator.label,
                "max_abs_gradient": float(best["abs_gradient"]),
                "energy_after_optimization": total_energy,
                "raw_eigenvalue_after_optimization": raw_energy,
                "optimizer_evals_for_iteration": evals,
                "num_parameters": len(parameters),
            }
        )
        if previous_energy is not None and abs(previous_energy - total_energy) < 1.0e-8:
            break
        previous_energy = total_energy

    if len(parameters) == 0:
        raw_energy = statevector_energy(hf_state, hamiltonian_data.tapered_qubit_hamiltonian)
        final_circuit = hf_state
    else:
        optimization_template = optimization_template if "optimization_template" in locals() else make_energy_evaluator(
            hf_state,
            selected_ops,
            hamiltonian_data.tapered_qubit_hamiltonian,
            trotter_reps=int(config.get("fixed_vqe", {}).get("trotter_reps", 1)),
        )[0]
        final_circuit = bind_uccsd_like_circuit(optimization_template, parameters)
        raw_energy = statevector_energy(final_circuit, hamiltonian_data.tapered_qubit_hamiltonian)
    total_energy = raw_energy + hamiltonian_data.nuclear_repulsion_energy + hamiltonian_data.energy_shift
    absolute_error = abs(total_energy - exact_result.total_energy)
    transpiled = maybe_transpile(final_circuit, config)

    return AdaptResult(
        bond_length=problem_data.bond_length,
        method=method,
        raw_vqe_eigenvalue=float(raw_energy),
        total_energy=float(total_energy),
        exact_total_energy=float(exact_result.total_energy),
        absolute_error=float(absolute_error),
        chemical_accuracy_met=chemical_accuracy_met(absolute_error),
        num_qubits=hamiltonian_data.tapered_num_qubits,
        num_parameters=len(parameters),
        num_selected_singles=sum(1 for op in selected_ops if op.excitation_type == "single"),
        num_selected_doubles=sum(1 for op in selected_ops if op.excitation_type == "double"),
        total_adapt_iterations=len(selected_operator_sequence),
        converged=converged,
        final_max_gradient=float(final_max_gradient),
        circuit_depth=int(transpiled.depth()),
        two_qubit_gate_count=circuit_two_qubit_gate_count(transpiled),
        optimizer_evals_total=optimizer_evals_total,
        runtime_seconds=elapsed_seconds(start_time),
        selected_operator_sequence=selected_operator_sequence,
        iteration_history=iteration_history,
        gradient_vectors=gradient_vectors,
        final_parameters=np.asarray(parameters, dtype=float).tolist(),
    )
