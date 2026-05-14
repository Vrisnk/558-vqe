from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_nature")

from src.config import load_config
from src.exact_solver import solve_exact
from src.fixed_vqe import run_fixed_uccsd_vqe
from src.hamiltonian import build_qubit_hamiltonian
from src.molecule import build_electronic_structure_problem
from src.operator_pool import build_symmetry_reduced_uccsd_pool


def test_fixed_vqe_constructs_ansatz_and_metrics():
    project_root = Path(__file__).resolve().parent.parent
    config = load_config(project_root / "config.yaml")
    config["debug"]["allow_resource_count_mismatch"] = True
    config["optimizer"]["maxiter"] = 1
    problem_data = build_electronic_structure_problem(1.128, config)
    hamiltonian_data = build_qubit_hamiltonian(problem_data, config)
    exact_result = solve_exact(hamiltonian_data)
    pool = build_symmetry_reduced_uccsd_pool(problem_data, hamiltonian_data, config)
    result = run_fixed_uccsd_vqe(problem_data, hamiltonian_data, exact_result, config, operator_pool=pool)

    assert result.num_parameters > 0
    assert result.circuit_depth > 0
    assert len(result.final_parameters) == result.num_parameters
