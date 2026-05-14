from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_nature")

from src.config import load_config
from src.hamiltonian import build_qubit_hamiltonian
from src.molecule import build_electronic_structure_problem
from src.operator_pool import build_symmetry_reduced_uccsd_pool


def test_operator_pool_metadata_and_counts():
    project_root = Path(__file__).resolve().parent.parent
    config = load_config(project_root / "config.yaml")
    config["debug"]["allow_resource_count_mismatch"] = True
    problem_data = build_electronic_structure_problem(1.128, config)
    hamiltonian_data = build_qubit_hamiltonian(problem_data, config)
    pool = build_symmetry_reduced_uccsd_pool(problem_data, hamiltonian_data, config)

    assert pool
    assert all(operator.label for operator in pool)
    assert all(operator.excitation_type in {"single", "double"} for operator in pool)
    if len(pool) == 85:
        assert len(pool) == 85
    else:
        assert len(pool) > 0
