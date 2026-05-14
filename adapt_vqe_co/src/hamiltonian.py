from __future__ import annotations

from dataclasses import dataclass

from qiskit_nature.second_q.mappers import JordanWignerMapper

from src.tapering import TaperingData, build_tapered_mapper, map_second_q_op
from src.utils import assert_with_warning


@dataclass
class QubitHamiltonianData:
    bond_length: float
    untapered_qubit_hamiltonian: object
    tapered_qubit_hamiltonian: object
    untapered_num_qubits: int
    tapered_num_qubits: int
    num_tapered_qubits: int
    mapper: object
    tapered_mapper: object
    tapering_data: TaperingData
    nuclear_repulsion_energy: float
    energy_shift: float


def build_qubit_hamiltonian(problem_data, config: dict) -> QubitHamiltonianData:
    resource_cfg = config["resource_reduction"]
    mapper_name = str(resource_cfg.get("mapper", "JordanWigner"))
    if mapper_name != "JordanWigner":
        raise ValueError(f"Expected JordanWigner mapper, received {mapper_name!r}.")

    mapper = JordanWignerMapper()
    untapered_qubit_hamiltonian = map_second_q_op(mapper, problem_data.second_q_hamiltonian)
    tapering_data = build_tapered_mapper(
        problem_data,
        mapper,
        enable_tapering=bool(resource_cfg.get("use_z2_symmetry_tapering", True)),
    )
    tapered_qubit_hamiltonian = map_second_q_op(tapering_data.tapered_mapper, problem_data.second_q_hamiltonian)

    expected_pre_taper = int(resource_cfg["target_post_frozen_core_qubits_before_tapering"])
    expected_post_taper = int(resource_cfg["target_tapered_qubits"])
    allow_continue = bool(config.get("debug", {}).get("allow_resource_count_mismatch", False))
    assert_with_warning(
        int(getattr(untapered_qubit_hamiltonian, "num_qubits", 0)) == expected_pre_taper,
        f"Expected {expected_pre_taper} frozen-core qubits before tapering, got "
        f"{getattr(untapered_qubit_hamiltonian, 'num_qubits', 0)}.",
        allow_continue=allow_continue,
    )
    assert_with_warning(
        int(getattr(tapered_qubit_hamiltonian, "num_qubits", 0)) == expected_post_taper,
        f"Expected {expected_post_taper} tapered qubits, got "
        f"{getattr(tapered_qubit_hamiltonian, 'num_qubits', 0)}.",
        allow_continue=allow_continue,
    )
    return QubitHamiltonianData(
        bond_length=problem_data.bond_length,
        untapered_qubit_hamiltonian=untapered_qubit_hamiltonian,
        tapered_qubit_hamiltonian=tapered_qubit_hamiltonian,
        untapered_num_qubits=int(getattr(untapered_qubit_hamiltonian, "num_qubits", 0)),
        tapered_num_qubits=int(getattr(tapered_qubit_hamiltonian, "num_qubits", 0)),
        num_tapered_qubits=tapering_data.num_tapered_qubits,
        mapper=mapper,
        tapered_mapper=tapering_data.tapered_mapper,
        tapering_data=tapering_data,
        nuclear_repulsion_energy=float(problem_data.nuclear_repulsion_energy),
        energy_shift=float(problem_data.frozen_core_energy_shift or 0.0),
    )
