from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_nature")

from src.adapt_vqe import run_adapt_vqe_cold
from src.config import load_config
from src.exact_solver import solve_exact
from src.hamiltonian import build_qubit_hamiltonian
from src.molecule import build_electronic_structure_problem
from src.operator_pool import build_symmetry_reduced_uccsd_pool


def test_adapt_vqe_debug_run_selects_operator_and_logs_gradients():
    project_root = Path(__file__).resolve().parent.parent
    config = load_config(project_root / "config.yaml")
    config["debug"]["allow_resource_count_mismatch"] = True
    config["adapt_vqe"]["max_adapt_iterations"] = 1
    config["optimizer"]["maxiter"] = 1
    problem_data = build_electronic_structure_problem(1.128, config)
    hamiltonian_data = build_qubit_hamiltonian(problem_data, config)
    exact_result = solve_exact(hamiltonian_data)
    pool = build_symmetry_reduced_uccsd_pool(problem_data, hamiltonian_data, config)
    result = run_adapt_vqe_cold(problem_data, hamiltonian_data, exact_result, config, operator_pool=pool)

    assert result.selected_operator_sequence
    assert result.gradient_vectors
    assert result.selected_operator_sequence[0]["operator_label"]
    assert np.isfinite(result.total_energy)
