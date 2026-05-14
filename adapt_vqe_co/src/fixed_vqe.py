from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.synthesis import LieTrotter
from qiskit_nature.second_q.circuit.library import HartreeFock
from scipy.optimize import OptimizeResult, minimize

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
class FixedVQEResult:
    bond_length: float
    method: str
    raw_vqe_eigenvalue: float
    total_energy: float
    exact_total_energy: float
    absolute_error: float
    chemical_accuracy_met: bool
    num_qubits: int
    num_parameters: int
    expected_num_parameters_sapova: int
    num_singles: int
    num_doubles: int
    circuit_depth: int
    two_qubit_gate_count: int
    optimizer_evals: int
    optimizer_status: str
    runtime_seconds: float
    selected_operator_sequence: list[dict]
    final_parameters: list[float]


@dataclass
class AnsatzTemplate:
    circuit: QuantumCircuit
    parameters: list


@dataclass
class OptimizationTimeout(Exception):
    best_params: np.ndarray
    best_value: float
    eval_count: int
    elapsed_seconds: float
    limit_seconds: float


def build_hartree_fock_state(problem_data, hamiltonian_data) -> QuantumCircuit:
    try:
        return HartreeFock(
            num_spatial_orbitals=problem_data.active_num_spatial_orbitals,
            num_particles=problem_data.active_num_particles,
            qubit_mapper=hamiltonian_data.tapered_mapper,
        )
    except TypeError:
        return HartreeFock(
            problem_data.active_num_spatial_orbitals,
            problem_data.active_num_particles,
            hamiltonian_data.tapered_mapper,
        )


def build_parameterized_uccsd_like_circuit(
    hf_state: QuantumCircuit,
    operator_pool: list[PoolOperator],
    trotter_reps: int = 1,
) -> AnsatzTemplate:
    circuit = QuantumCircuit(hf_state.num_qubits)
    circuit.compose(hf_state, inplace=True)
    parameters = list(ParameterVector("theta", len(operator_pool)))
    for operator, theta in zip(operator_pool, parameters):
        gate = PauliEvolutionGate(
            operator.tapered_qubit_operator,
            time=theta,
            synthesis=LieTrotter(reps=int(trotter_reps)),
        )
        definition = getattr(gate, "definition", None)
        if definition is None:
            circuit.append(gate, range(circuit.num_qubits))
        else:
            circuit.compose(definition, qubits=range(circuit.num_qubits), inplace=True)
    circuit = _decompose_evolution_gates(circuit)
    return AnsatzTemplate(circuit=circuit, parameters=parameters)


def bind_uccsd_like_circuit(template: AnsatzTemplate, parameters: np.ndarray | list[float]) -> QuantumCircuit:
    if len(template.parameters) != len(parameters):
        raise ValueError("Operator pool length must match parameter vector length.")
    if not template.parameters:
        return template.circuit.copy()
    bindings = dict(zip(template.parameters, [float(value) for value in parameters]))
    return template.circuit.assign_parameters(bindings, inplace=False)


def build_uccsd_like_circuit(hf_state: QuantumCircuit, operator_pool: list[PoolOperator], parameters: np.ndarray | list[float]) -> QuantumCircuit:
    template = build_parameterized_uccsd_like_circuit(hf_state, operator_pool)
    return bind_uccsd_like_circuit(template, parameters)


def make_energy_evaluator(
    hf_state: QuantumCircuit,
    operator_pool: list[PoolOperator],
    hamiltonian,
    trotter_reps: int = 1,
) -> tuple[AnsatzTemplate, Callable[[np.ndarray], float]]:
    template = build_parameterized_uccsd_like_circuit(
        hf_state,
        operator_pool,
        trotter_reps=trotter_reps,
    )

    def objective(parameters: np.ndarray) -> float:
        circuit = bind_uccsd_like_circuit(template, parameters)
        return statevector_energy(circuit, hamiltonian)

    return template, objective


def minimize_energy(
    objective: Callable[[np.ndarray], float],
    initial_point: np.ndarray,
    config: dict,
    progress_label: str | None = None,
    progress_frequency: int | None = None,
) -> tuple[object, int]:
    optimizer_cfg = config["optimizer"]
    method = str(optimizer_cfg.get("name", "SLSQP"))
    eval_count = 0
    iteration_count = 0
    best_value = float("inf")
    progress_start = now()
    if progress_frequency is None:
        progress_frequency = int(
            config.get("progress", {}).get(
                "optimizer_eval_print_frequency",
                optimizer_cfg.get("progress_print_frequency", 25),
            )
        )
    runtime_limit_minutes = optimizer_cfg.get(
        "max_runtime_minutes_per_bond",
        config.get("execution", {}).get("max_runtime_minutes_per_bond"),
    )
    runtime_limit_seconds = None if runtime_limit_minutes in {None, False} else float(runtime_limit_minutes) * 60.0
    best_params = np.asarray(initial_point, dtype=float).copy()
    timeout_announced = False

    def maybe_raise_timeout() -> None:
        nonlocal timeout_announced
        if runtime_limit_seconds is None:
            return
        elapsed = elapsed_seconds(progress_start)
        if elapsed < runtime_limit_seconds:
            return
        if progress_label and not timeout_announced:
            timeout_announced = True
            print(
                f"[{progress_label}] runtime cap reached "
                f"({format_seconds(runtime_limit_seconds)}) | using best-so-far parameters "
                f"after {eval_count} evals"
            )
        raise OptimizationTimeout(
            best_params=best_params.copy(),
            best_value=float(best_value),
            eval_count=eval_count,
            elapsed_seconds=elapsed,
            limit_seconds=runtime_limit_seconds,
        )

    def wrapped(params: np.ndarray) -> float:
        nonlocal eval_count
        nonlocal best_value
        nonlocal best_params
        eval_count += 1
        value = objective(np.asarray(params, dtype=float))
        numeric_value = float(value)
        if numeric_value < best_value:
            best_value = numeric_value
            best_params = np.asarray(params, dtype=float).copy()
        if progress_label and progress_frequency > 0 and eval_count % progress_frequency == 0:
            print(
                f"[{progress_label}] eval {eval_count} | best_raw={best_value:.12f} "
                f"| current_raw={numeric_value:.12f} | elapsed={format_seconds(elapsed_seconds(progress_start))}"
            )
        maybe_raise_timeout()
        return value

    def callback(*_args) -> None:
        nonlocal iteration_count
        iteration_count += 1
        if progress_label:
            print(
                f"[{progress_label}] iter {iteration_count} | evals={eval_count} "
                f"| best_raw={best_value:.12f} | elapsed={format_seconds(elapsed_seconds(progress_start))}"
            )
        maybe_raise_timeout()

    options = {"maxiter": int(optimizer_cfg.get("maxiter", 200))}
    if method in {"SLSQP", "L-BFGS-B"}:
        options["ftol"] = float(optimizer_cfg.get("ftol", 1.0e-10))
    try:
        result = minimize(
            wrapped,
            np.asarray(initial_point, dtype=float),
            method=method,
            options=options,
            callback=callback,
        )
    except OptimizationTimeout as timeout:
        result = OptimizeResult(
            x=np.asarray(timeout.best_params, dtype=float),
            fun=float(timeout.best_value),
            success=False,
            status=124,
            message=(
                "runtime_cap_reached:"
                f"{format_seconds(timeout.limit_seconds)} after "
                f"{format_seconds(timeout.elapsed_seconds)}"
            ),
            nit=iteration_count,
        )
    return result, eval_count


def run_fixed_uccsd_vqe(
    problem_data,
    hamiltonian_data,
    exact_result,
    config: dict,
    operator_pool: list[PoolOperator] | None = None,
    initial_parameters: np.ndarray | list[float] | None = None,
    progress_label: str | None = None,
) -> FixedVQEResult:
    start_time = now()
    operator_pool = operator_pool or build_symmetry_reduced_uccsd_pool(problem_data, hamiltonian_data, config)
    hf_state = build_hartree_fock_state(problem_data, hamiltonian_data)
    trotter_reps = int(config.get("fixed_vqe", {}).get("trotter_reps", 1))
    template, objective = make_energy_evaluator(
        hf_state,
        operator_pool,
        hamiltonian_data.tapered_qubit_hamiltonian,
        trotter_reps=trotter_reps,
    )
    initial_point = _resolve_initial_parameters(initial_parameters, len(operator_pool))

    optimization_result, evals = minimize_energy(
        objective,
        initial_point,
        config,
        progress_label=progress_label or f"fixed r={problem_data.bond_length:.4f} A",
    )
    optimal_parameters = np.asarray(optimization_result.x, dtype=float)
    raw_energy = float(optimization_result.fun)
    total_energy = raw_energy + hamiltonian_data.nuclear_repulsion_energy + hamiltonian_data.energy_shift
    absolute_error = abs(total_energy - exact_result.total_energy)

    final_circuit = bind_uccsd_like_circuit(template, optimal_parameters)
    transpiled = maybe_transpile(final_circuit, config)
    singles = sum(1 for op in operator_pool if op.excitation_type == "single")
    doubles = sum(1 for op in operator_pool if op.excitation_type == "double")
    selected_operator_sequence = build_fixed_operator_sequence(operator_pool)

    return FixedVQEResult(
        bond_length=problem_data.bond_length,
        method="fixed_uccsd_vqe",
        raw_vqe_eigenvalue=raw_energy,
        total_energy=total_energy,
        exact_total_energy=float(exact_result.total_energy),
        absolute_error=absolute_error,
        chemical_accuracy_met=chemical_accuracy_met(absolute_error),
        num_qubits=hamiltonian_data.tapered_num_qubits,
        num_parameters=len(operator_pool),
        expected_num_parameters_sapova=int(config["resource_reduction"]["target_symmetry_reduced_total_excitations"]),
        num_singles=singles,
        num_doubles=doubles,
        circuit_depth=int(transpiled.depth()),
        two_qubit_gate_count=circuit_two_qubit_gate_count(transpiled),
        optimizer_evals=evals,
        optimizer_status="success" if bool(getattr(optimization_result, "success", False)) else str(getattr(optimization_result, "message", "failed")),
        runtime_seconds=elapsed_seconds(start_time),
        selected_operator_sequence=selected_operator_sequence,
        final_parameters=optimal_parameters.tolist(),
    )


def _resolve_initial_parameters(initial_parameters: np.ndarray | list[float] | None, size: int) -> np.ndarray:
    if initial_parameters is None:
        return np.zeros(size, dtype=float)
    values = np.asarray(initial_parameters, dtype=float)
    if len(values) == size:
        return values
    if len(values) > size:
        return values[:size]
    padded = np.zeros(size, dtype=float)
    padded[: len(values)] = values
    return padded


def _decompose_evolution_gates(circuit: QuantumCircuit, max_passes: int = 3) -> QuantumCircuit:
    expanded = circuit
    for _ in range(max_passes):
        if not any("paulievolution" in instruction.operation.name.lower() for instruction in expanded.data):
            return expanded
        expanded = expanded.decompose()
    return expanded


def build_fixed_operator_sequence(operator_pool: list[PoolOperator]) -> list[dict]:
    return [
        {
            "selection_order": index,
            "operator_pool_index": operator.index,
            "operator_label": operator.label,
            "excitation_type": operator.excitation_type,
            "occupied_indices": list(operator.occupied_indices),
            "virtual_indices": list(operator.virtual_indices),
        }
        for index, operator in enumerate(operator_pool, start=1)
    ]
