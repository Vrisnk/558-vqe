from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from qiskit_nature.second_q.circuit.library.initial_states.hartree_fock import (
    hartree_fock_bitstring_mapped,
)
from qiskit_nature.second_q.mappers import JordanWignerMapper

from src.utils import assert_with_warning


@dataclass
class TaperingData:
    original_num_qubits: int
    tapered_num_qubits: int
    num_tapered_qubits: int
    mapper: object
    tapered_mapper: object
    z2_symmetries: object
    sector: list[int] | None
    tapering_values: list[int] | None
    hf_bitstring: list[int] | None
    tapered_hf_bitstring: list[int] | None
    z2_symmetry_labels: list[str]
    clifford_num_qubits: int | None


def build_tapered_mapper(
    problem_data: Any,
    mapper: object | None = None,
    hf_bitstring: list[int] | None = None,
    enable_tapering: bool = True,
) -> TaperingData:
    mapper = mapper or JordanWignerMapper()
    untapered_op = map_second_q_op(mapper, problem_data.second_q_hamiltonian)
    tapered_mapper = mapper
    tapered_op = untapered_op
    z2_symmetries = None
    sector = None
    tapering_values = None
    hf_bitstring = hf_bitstring or _compute_hf_bitstring(problem_data, mapper)
    tapered_hf_bitstring = hf_bitstring
    z2_symmetry_labels: list[str] = []
    clifford_num_qubits: int | None = None

    if not enable_tapering:
        return TaperingData(
            original_num_qubits=int(getattr(untapered_op, "num_qubits", 0)),
            tapered_num_qubits=int(getattr(untapered_op, "num_qubits", 0)),
            num_tapered_qubits=0,
            mapper=mapper,
            tapered_mapper=mapper,
            z2_symmetries=None,
            sector=None,
            tapering_values=None,
            hf_bitstring=hf_bitstring,
            tapered_hf_bitstring=tapered_hf_bitstring,
            z2_symmetry_labels=[],
            clifford_num_qubits=None,
        )

    if hasattr(problem_data.problem, "get_tapered_mapper"):
        try:
            tapered_mapper = problem_data.problem.get_tapered_mapper(mapper)
            tapered_op = map_second_q_op(tapered_mapper, problem_data.second_q_hamiltonian)
            z2_symmetries = _extract_z2_symmetries(tapered_mapper)
            tapering_values = _extract_tapering_values(tapered_mapper, z2_symmetries)
            sector = list(tapering_values) if tapering_values is not None else None
            tapered_hf_bitstring = _compute_hf_bitstring(problem_data, tapered_mapper)
            z2_symmetry_labels = _extract_z2_symmetry_labels(z2_symmetries)
            clifford_num_qubits = _extract_clifford_num_qubits(
                tapered_mapper,
                problem_data.second_q_hamiltonian,
            )
        except Exception:
            tapered_mapper = mapper
            tapered_op = untapered_op
            tapered_hf_bitstring = hf_bitstring
    else:
        assert_with_warning(
            False,
            "Automatic tapering mapper construction is unavailable in this Qiskit Nature version. "
            "Continuing without tapering.",
            allow_continue=True,
        )

    original_num_qubits = int(getattr(untapered_op, "num_qubits", 0))
    tapered_num_qubits = int(getattr(tapered_op, "num_qubits", original_num_qubits))
    return TaperingData(
        original_num_qubits=original_num_qubits,
        tapered_num_qubits=tapered_num_qubits,
        num_tapered_qubits=original_num_qubits - tapered_num_qubits,
        mapper=mapper,
        tapered_mapper=tapered_mapper,
        z2_symmetries=z2_symmetries,
        sector=sector,
        tapering_values=tapering_values,
        hf_bitstring=hf_bitstring,
        tapered_hf_bitstring=tapered_hf_bitstring,
        z2_symmetry_labels=z2_symmetry_labels,
        clifford_num_qubits=clifford_num_qubits,
    )


def map_second_q_op(mapper: object, second_q_op: Any) -> Any:
    if hasattr(mapper, "map"):
        return mapper.map(second_q_op)
    raise TypeError(f"Mapper {type(mapper)!r} does not expose a 'map' method.")


def _extract_z2_symmetries(tapered_mapper: object) -> Any:
    for name in ("z2symmetries", "z2_symmetries"):
        value = getattr(tapered_mapper, name, None)
        if value is not None:
            return value
    return None


def _extract_tapering_values(tapered_mapper: object, z2_symmetries: object | None) -> list[int] | None:
    for obj in (tapered_mapper, z2_symmetries):
        if obj is None:
            continue
        for name in ("tapering_values", "sector"):
            value = getattr(obj, name, None)
            if value is not None:
                return [int(v) for v in value]
    return None


def _compute_hf_bitstring(problem_data: Any, mapper: object) -> list[int] | None:
    try:
        bits = hartree_fock_bitstring_mapped(
            num_spatial_orbitals=problem_data.active_num_spatial_orbitals,
            num_particles=problem_data.active_num_particles,
            qubit_mapper=mapper,
        )
    except Exception:
        return None
    return [int(bit) for bit in bits]


def _extract_z2_symmetry_labels(z2_symmetries: object | None) -> list[str]:
    if z2_symmetries is None:
        return []
    labels: list[str] = []
    for pauli in getattr(z2_symmetries, "symmetries", []):
        if hasattr(pauli, "to_label"):
            labels.append(str(pauli.to_label()))
        else:
            labels.append(str(pauli))
    return labels


def _extract_clifford_num_qubits(tapered_mapper: object, second_q_op: Any) -> int | None:
    if not hasattr(tapered_mapper, "map_clifford"):
        return None
    try:
        converted = tapered_mapper.map_clifford(second_q_op)
    except Exception:
        return None
    return int(getattr(converted, "num_qubits", 0))
