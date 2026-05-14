from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_nature")

from src.config import load_config
from src.hamiltonian import build_qubit_hamiltonian
from src.molecule import build_electronic_structure_problem


@pytest.fixture(scope="module")
def co_problem_and_hamiltonian():
    project_root = Path(__file__).resolve().parent.parent
    config = load_config(project_root / "config.yaml")
    config["debug"]["allow_resource_count_mismatch"] = True
    problem_data = build_electronic_structure_problem(1.128, config)
    hamiltonian_data = build_qubit_hamiltonian(problem_data, config)
    return problem_data, hamiltonian_data


def test_co_hamiltonian_builds(co_problem_and_hamiltonian):
    problem_data, hamiltonian_data = co_problem_and_hamiltonian
    assert problem_data.active_num_electrons == 10
    assert problem_data.active_num_spatial_orbitals == 8
    assert hamiltonian_data.untapered_num_qubits == 16
    assert hamiltonian_data.tapered_num_qubits <= hamiltonian_data.untapered_num_qubits
    assert hamiltonian_data.tapered_num_qubits > 0
