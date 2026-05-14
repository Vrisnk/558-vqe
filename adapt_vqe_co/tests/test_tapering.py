from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_nature")

from src.config import load_config
from src.hamiltonian import build_qubit_hamiltonian
from src.molecule import build_electronic_structure_problem
from src.operator_pool import generate_uccsd_excitations
from src.tapering import map_second_q_op


def test_tapering_data_and_operator_application():
    project_root = Path(__file__).resolve().parent.parent
    config = load_config(project_root / "config.yaml")
    config["debug"]["allow_resource_count_mismatch"] = True
    problem_data = build_electronic_structure_problem(1.128, config)
    hamiltonian_data = build_qubit_hamiltonian(problem_data, config)
    tapering_data = hamiltonian_data.tapering_data
    assert tapering_data is not None
    assert tapering_data.tapered_num_qubits <= tapering_data.original_num_qubits

    excitation = generate_uccsd_excitations(problem_data.active_num_spatial_orbitals, problem_data.active_num_particles)[0]
    tapered_operator = map_second_q_op(hamiltonian_data.tapered_mapper, excitation["fermionic_generator"])
    assert tapered_operator is not None
