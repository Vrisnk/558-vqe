from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.adapt_vqe import _run_adapt_vqe, compute_gradient_vector, optimize_selected_sequence
from src.fixed_vqe import bind_uccsd_like_circuit, build_hartree_fock_state, make_energy_evaluator
from src.operator_pool import PoolOperator, build_symmetry_reduced_uccsd_pool
from src.utils import (
    chemical_accuracy_met,
    circuit_two_qubit_gate_count,
    elapsed_seconds,
    maybe_transpile,
    now,
    statevector_energy,
)


@dataclass
class WarmAdaptResult:
    bond_length: float
    method: str
    raw_vqe_eigenvalue: float
    total_energy: float
    exact_total_energy: float
    absolute_error: float
    chemical_accuracy_met: bool
    num_qubits: int
    num_parameters: int
    num_inherited_operators: int
    num_new_operators: int
    total_operator_count: int
    inherited_optimizer_evals: int
    growth_optimizer_evals: int
    optimizer_evals_total: int
    max_gradient_after_transfer: float
    warm_start_success_without_growth: bool
    circuit_depth: int
    two_qubit_gate_count: int
    runtime_seconds: float
    selected_operator_sequence: list[dict]
    inherited_operator_sequence: list[dict]
    new_operator_sequence: list[dict]
    final_parameters: list[float]
    new_growth_iterations: int
    gradient_vectors: list[dict]


def run_adapt_vqe_warm(
    problem_data,
    hamiltonian_data,
    exact_result,
    previous_result,
    config: dict,
    operator_pool: list[PoolOperator] | None = None,
) -> WarmAdaptResult:
    start_time = now()
    operator_pool = operator_pool or build_symmetry_reduced_uccsd_pool(problem_data, hamiltonian_data, config)
    pool_by_label = {op.label: op for op in operator_pool}
    previous_sequence = previous_result.selected_operator_sequence
    previous_parameters = np.asarray(getattr(previous_result, "final_parameters", []), dtype=float)

    inherited_labels = []
    inherited_ops: list[PoolOperator] = []
    inherited_records = []
    for entry in previous_sequence:
        label = entry["operator_label"]
        if label not in pool_by_label:
            continue
        inherited_labels.append(label)
        inherited_ops.append(pool_by_label[label])
        inherited_records.append(
            {
                **entry,
                "bond_length": problem_data.bond_length,
                "method": "adapt_vqe_warm",
                "is_inherited_from_previous_geometry": True,
                "is_new_after_warm_start": False,
            }
        )

    inherited_parameters = previous_parameters[: len(inherited_ops)]
    hf_state = build_hartree_fock_state(problem_data, hamiltonian_data)
    inherited_optimizer_evals = 0
    inherited_template = None
    if len(inherited_ops) > 0 and bool(config["warm_start"].get("reoptimize_inherited_parameters", True)):
        inherited_optimization, inherited_optimizer_evals, inherited_template = optimize_selected_sequence(
            hf_state=hf_state,
            selected_ops=inherited_ops,
            initial_parameters=inherited_parameters,
            hamiltonian_data=hamiltonian_data,
            config=config,
            progress_label=f"adapt_vqe_warm r={problem_data.bond_length:.4f} A inherited",
        )
        inherited_parameters = np.asarray(inherited_optimization.x, dtype=float)

    gradients = compute_gradient_vector(
        hamiltonian=hamiltonian_data.tapered_qubit_hamiltonian,
        hf_state=hf_state,
        operator_pool=operator_pool,
        selected_ops=inherited_ops,
        parameters=np.asarray(inherited_parameters, dtype=float),
        epsilon=float(config["adapt_vqe"].get("finite_difference_epsilon", 1.0e-5)),
        gradient_method=str(config["adapt_vqe"].get("gradient_method", "commutator_expectation")),
        progress_label=f"adapt_vqe_warm r={problem_data.bond_length:.4f} A transfer",
        progress_frequency=int(
            config.get("progress", {}).get(
                "adapt_gradient_print_frequency",
                config["adapt_vqe"].get("gradient_progress_frequency", 10),
            )
        ),
    )
    max_gradient = float(gradients[0]["abs_gradient"]) if gradients else 0.0
    threshold = float(config["adapt_vqe"].get("gradient_threshold", 1.0e-2))

    if max_gradient < threshold:
        if len(inherited_ops) == 0:
            raw_energy = statevector_energy(hf_state, hamiltonian_data.tapered_qubit_hamiltonian)
            final_circuit = hf_state
        else:
            if inherited_template is None:
                inherited_template = make_energy_evaluator(
                    hf_state,
                    inherited_ops,
                    hamiltonian_data.tapered_qubit_hamiltonian,
                    trotter_reps=int(config.get("fixed_vqe", {}).get("trotter_reps", 1)),
                )[0]
            final_circuit = bind_uccsd_like_circuit(inherited_template, inherited_parameters)
            raw_energy = statevector_energy(final_circuit, hamiltonian_data.tapered_qubit_hamiltonian)
        total_energy = raw_energy + hamiltonian_data.nuclear_repulsion_energy + hamiltonian_data.energy_shift
        absolute_error = abs(total_energy - exact_result.total_energy)
        transpiled = maybe_transpile(final_circuit, config)
        return WarmAdaptResult(
            bond_length=problem_data.bond_length,
            method="adapt_vqe_warm",
            raw_vqe_eigenvalue=float(raw_energy),
            total_energy=float(total_energy),
            exact_total_energy=float(exact_result.total_energy),
            absolute_error=float(absolute_error),
            chemical_accuracy_met=chemical_accuracy_met(absolute_error),
            num_qubits=hamiltonian_data.tapered_num_qubits,
            num_parameters=len(inherited_parameters),
            num_inherited_operators=len(inherited_ops),
            num_new_operators=0,
            total_operator_count=len(inherited_ops),
            inherited_optimizer_evals=inherited_optimizer_evals,
            growth_optimizer_evals=0,
            optimizer_evals_total=inherited_optimizer_evals,
            max_gradient_after_transfer=max_gradient,
            warm_start_success_without_growth=True,
            circuit_depth=int(transpiled.depth()),
            two_qubit_gate_count=circuit_two_qubit_gate_count(transpiled),
            runtime_seconds=elapsed_seconds(start_time),
            selected_operator_sequence=inherited_records,
            inherited_operator_sequence=inherited_records,
            new_operator_sequence=[],
            final_parameters=np.asarray(inherited_parameters, dtype=float).tolist(),
            new_growth_iterations=0,
            gradient_vectors=[
                {
                    "bond_length": problem_data.bond_length,
                    "adapt_iteration": 0,
                    "method": "adapt_vqe_warm",
                    "gradients": gradients,
                }
            ],
        )

    growth_result = _run_adapt_vqe(
        problem_data=problem_data,
        hamiltonian_data=hamiltonian_data,
        exact_result=exact_result,
        config=config,
        operator_pool=operator_pool,
        initial_selected_ops=inherited_ops,
        initial_parameters=np.asarray(inherited_parameters, dtype=float),
        inherited_labels=set(inherited_labels),
        method="adapt_vqe_warm",
    )
    combined_sequence = inherited_records + growth_result.selected_operator_sequence
    new_sequence = [entry for entry in growth_result.selected_operator_sequence if entry["operator_label"] not in set(inherited_labels)]

    return WarmAdaptResult(
        bond_length=problem_data.bond_length,
        method="adapt_vqe_warm",
        raw_vqe_eigenvalue=growth_result.raw_vqe_eigenvalue,
        total_energy=growth_result.total_energy,
        exact_total_energy=growth_result.exact_total_energy,
        absolute_error=growth_result.absolute_error,
        chemical_accuracy_met=growth_result.chemical_accuracy_met,
        num_qubits=growth_result.num_qubits,
        num_parameters=growth_result.num_parameters,
        num_inherited_operators=len(inherited_ops),
        num_new_operators=len(new_sequence),
        total_operator_count=len(combined_sequence),
        inherited_optimizer_evals=inherited_optimizer_evals,
        growth_optimizer_evals=growth_result.optimizer_evals_total,
        optimizer_evals_total=inherited_optimizer_evals + growth_result.optimizer_evals_total,
        max_gradient_after_transfer=max_gradient,
        warm_start_success_without_growth=False,
        circuit_depth=growth_result.circuit_depth,
        two_qubit_gate_count=growth_result.two_qubit_gate_count,
        runtime_seconds=elapsed_seconds(start_time),
        selected_operator_sequence=combined_sequence,
        inherited_operator_sequence=inherited_records,
        new_operator_sequence=new_sequence,
        final_parameters=growth_result.final_parameters,
        new_growth_iterations=len(new_sequence),
        gradient_vectors=[
            {
                "bond_length": problem_data.bond_length,
                "adapt_iteration": 0,
                "method": "adapt_vqe_warm",
                "gradients": gradients,
            }
        ]
        + growth_result.gradient_vectors,
    )


def build_adapt_vqe_warm_ansatz(hf_state, selected_ops, parameters):
    from src.adapt_vqe import build_adapt_ansatz

    return build_adapt_ansatz(hf_state, selected_ops, parameters)
