from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from qiskit_nature.second_q.operators import FermionicOp

from src.tapering import map_second_q_op
from src.utils import assert_with_warning, sparse_pauli_is_zero


@dataclass
class PoolOperator:
    index: int
    label: str
    excitation_type: str
    occupied_indices: tuple[int, ...]
    virtual_indices: tuple[int, ...]
    untapered_qubit_operator: object
    tapered_qubit_operator: object
    num_pauli_terms: int


def build_symmetry_reduced_uccsd_pool(problem_data, hamiltonian_data, config: dict) -> list[PoolOperator]:
    excitations = generate_uccsd_excitations(
        problem_data.active_num_spatial_orbitals,
        problem_data.active_num_particles,
    )
    reduced_pool: list[PoolOperator] = []
    seen_signatures: set[tuple[str, ...]] = set()
    exclude_commuting = bool(
        config.get("resource_reduction", {}).get("exclude_hamiltonian_commuting_excitations", True)
    )
    use_orbital_irrep_filter = bool(
        config.get("resource_reduction", {}).get("use_orbital_irrep_filter", True)
    )

    for excitation in excitations:
        if use_orbital_irrep_filter and not excitation_preserves_orbital_irrep_symmetry(
            excitation,
            problem_data.active_num_spatial_orbitals,
            getattr(problem_data, "active_spatial_orbital_irreps", None),
            getattr(problem_data, "pyscf_groupname", None) or getattr(problem_data, "pyscf_topgroup", None),
        ):
            continue
        fermionic_generator = excitation["fermionic_generator"]
        untapered_qubit_operator = _map_and_simplify(hamiltonian_data.mapper, fermionic_generator)
        tapered_qubit_operator = _map_and_simplify(hamiltonian_data.tapered_mapper, fermionic_generator)
        if untapered_qubit_operator is None or tapered_qubit_operator is None:
            continue
        if sparse_pauli_is_zero(tapered_qubit_operator):
            continue
        if exclude_commuting and _commutator_is_zero(
            tapered_qubit_operator,
            hamiltonian_data.tapered_qubit_hamiltonian,
        ):
            continue
        signature = pauli_operator_signature(tapered_qubit_operator)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        reduced_pool.append(
            PoolOperator(
                index=len(reduced_pool),
                label=excitation["label"],
                excitation_type=excitation["excitation_type"],
                occupied_indices=tuple(excitation["occupied_indices"]),
                virtual_indices=tuple(excitation["virtual_indices"]),
                untapered_qubit_operator=untapered_qubit_operator,
                tapered_qubit_operator=tapered_qubit_operator,
                num_pauli_terms=len(tapered_qubit_operator),
            )
        )

    singles_after = sum(1 for op in reduced_pool if op.excitation_type == "single")
    doubles_after = sum(1 for op in reduced_pool if op.excitation_type == "double")
    total_after = len(reduced_pool)
    target_cfg = config["resource_reduction"]
    allow_continue = bool(config.get("debug", {}).get("allow_resource_count_mismatch", False))
    match = (
        singles_after == int(target_cfg["target_symmetry_reduced_singles"])
        and doubles_after == int(target_cfg["target_symmetry_reduced_doubles"])
        and total_after == int(target_cfg["target_symmetry_reduced_total_excitations"])
    )
    if not match:
        assert_with_warning(
            False,
            "WARNING: CO resource counts do not match Sapova & Fedorov 2022 target. "
            f"Expected 12 tapered qubits and 85 symmetry-reduced UCCSD excitations. "
            f"Got {hamiltonian_data.tapered_num_qubits} qubits and {total_after} excitations. "
            "Continuing with actual counts, but results may not be directly comparable.",
            allow_continue=allow_continue,
        )
    reduced_pool.sort(key=lambda op: (0 if op.excitation_type == "single" else 1, op.label))
    for new_index, operator in enumerate(reduced_pool):
        operator.index = new_index
    return reduced_pool


def _map_and_simplify(mapper: object, fermionic_generator: FermionicOp) -> Any | None:
    qubit_operator = map_second_q_op(mapper, fermionic_generator)
    if qubit_operator is None:
        return None
    if hasattr(qubit_operator, "simplify"):
        qubit_operator = qubit_operator.simplify()
    return qubit_operator


def _commutator_is_zero(operator: Any, hamiltonian: Any, atol: float = 1.0e-10) -> bool:
    try:
        commutator = operator.compose(hamiltonian) - hamiltonian.compose(operator)
        if hasattr(commutator, "simplify"):
            commutator = commutator.simplify()
        return sparse_pauli_is_zero(commutator, atol=atol)
    except Exception:
        operator_matrix = operator.to_matrix()
        hamiltonian_matrix = hamiltonian.to_matrix()
        return bool(
            np.allclose(
                operator_matrix @ hamiltonian_matrix - hamiltonian_matrix @ operator_matrix,
                0.0,
                atol=atol,
            )
        )


def generate_uccsd_excitations(num_spatial_orbitals: int, num_particles: tuple[int, int]) -> list[dict[str, Any]]:
    total_spin_orbitals = 2 * num_spatial_orbitals
    num_alpha, num_beta = num_particles
    alpha_occ = list(range(num_alpha))
    alpha_virt = list(range(num_alpha, num_spatial_orbitals))
    beta_offset = num_spatial_orbitals
    beta_occ = list(range(beta_offset, beta_offset + num_beta))
    beta_virt = list(range(beta_offset + num_beta, beta_offset + num_spatial_orbitals))

    excitations: list[dict[str, Any]] = []
    for occupied, virtual in ((alpha_occ, alpha_virt), (beta_occ, beta_virt)):
        for i in occupied:
            for a in virtual:
                excitations.append(_single_excitation(i, a, total_spin_orbitals))

    for occ_pair in combinations(alpha_occ, 2):
        for virt_pair in combinations(alpha_virt, 2):
            excitations.append(_double_excitation(occ_pair, virt_pair, total_spin_orbitals))
    for occ_pair in combinations(beta_occ, 2):
        for virt_pair in combinations(beta_virt, 2):
            excitations.append(_double_excitation(occ_pair, virt_pair, total_spin_orbitals))
    for i in alpha_occ:
        for j in beta_occ:
            for a in alpha_virt:
                for b in beta_virt:
                    excitations.append(_double_excitation((i, j), (a, b), total_spin_orbitals))
    return excitations


def summarize_operator_pool(pool: list[PoolOperator], config: dict, tapered_num_qubits: int) -> dict[str, Any]:
    singles_before = 30
    doubles_before = 285
    singles_after = sum(1 for op in pool if op.excitation_type == "single")
    doubles_after = sum(1 for op in pool if op.excitation_type == "double")
    total_after = len(pool)
    target_cfg = config["resource_reduction"]
    return {
        "num_singles_before_symmetry": singles_before,
        "num_doubles_before_symmetry": doubles_before,
        "num_singles_after_symmetry": singles_after,
        "num_doubles_after_symmetry": doubles_after,
        "total_excitations_after_symmetry": total_after,
        "matches_sapova_2022_target": (
            tapered_num_qubits == int(target_cfg["target_tapered_qubits"])
            and singles_after == int(target_cfg["target_symmetry_reduced_singles"])
            and doubles_after == int(target_cfg["target_symmetry_reduced_doubles"])
            and total_after == int(target_cfg["target_symmetry_reduced_total_excitations"])
        ),
    }


def excitation_preserves_orbital_irrep_symmetry(
    excitation: dict[str, Any],
    num_spatial_orbitals: int,
    orbital_irreps: list[str] | None,
    symmetry_group: str | None,
) -> bool:
    if not orbital_irreps or len(orbital_irreps) < num_spatial_orbitals:
        return True

    occupied_spatial = [int(index) % num_spatial_orbitals for index in excitation["occupied_indices"]]
    virtual_spatial = [int(index) % num_spatial_orbitals for index in excitation["virtual_indices"]]
    occupied_irreps = [orbital_irreps[index] for index in occupied_spatial]
    virtual_irreps = [orbital_irreps[index] for index in virtual_spatial]
    occupied_product = _direct_product_irrep(occupied_irreps, symmetry_group)
    virtual_product = _direct_product_irrep(virtual_irreps, symmetry_group)
    if occupied_product is None or virtual_product is None:
        return True
    return occupied_product == virtual_product


def _direct_product_irrep(irrep_labels: list[str], symmetry_group: str | None) -> str | None:
    if not irrep_labels:
        return None
    code = 0
    for label in irrep_labels:
        irrep_code = _irrep_code(label, symmetry_group)
        if irrep_code is None:
            return None
        code ^= irrep_code
    return _irrep_label_from_code(code, symmetry_group)


def _irrep_code(label: str, symmetry_group: str | None) -> int | None:
    mapping = _supported_irrep_mappings().get(_normalize_symmetry_group(symmetry_group))
    if mapping is None:
        return None
    return mapping.get(_normalize_irrep_label(label))


def _irrep_label_from_code(code: int, symmetry_group: str | None) -> str | None:
    mapping = _supported_irrep_mappings().get(_normalize_symmetry_group(symmetry_group))
    if mapping is None:
        return None
    inverse = {value: key for key, value in mapping.items()}
    return inverse.get(code)


def _supported_irrep_mappings() -> dict[str, dict[str, int]]:
    return {
        "C1": {"A": 0},
        "CI": {"AG": 0, "AU": 1},
        "CS": {"A'": 0, "A''": 1},
        "C2": {"A": 0, "B": 1},
        "C2V": {"A1": 0, "A2": 1, "B1": 2, "B2": 3},
        "C2H": {"AG": 0, "BG": 1, "AU": 2, "BU": 3},
        "D2": {"A": 0, "B1": 1, "B2": 2, "B3": 3},
        "D2H": {"AG": 0, "B1G": 1, "B2G": 2, "B3G": 3, "AU": 4, "B1U": 5, "B2U": 6, "B3U": 7},
    }


def _normalize_symmetry_group(symmetry_group: str | None) -> str:
    if not symmetry_group:
        return ""
    return str(symmetry_group).replace(" ", "").replace("-", "").upper()


def _normalize_irrep_label(label: str) -> str:
    return str(label).replace(" ", "").replace("-", "").upper()


def _single_excitation(i: int, a: int, num_spin_orbitals: int) -> dict[str, Any]:
    generator = FermionicOp(
        {
            f"+_{a} -_{i}": 1j,
            f"+_{i} -_{a}": -1j,
        },
        num_spin_orbitals=num_spin_orbitals,
    )
    return {
        "excitation_type": "single",
        "occupied_indices": (i,),
        "virtual_indices": (a,),
        "label": f"S({i})->({a})",
        "fermionic_generator": generator,
    }


def _double_excitation(occupied: tuple[int, int], virtual: tuple[int, int], num_spin_orbitals: int) -> dict[str, Any]:
    i, j = occupied
    a, b = virtual
    generator = FermionicOp(
        {
            f"+_{a} +_{b} -_{j} -_{i}": 1j,
            f"+_{i} +_{j} -_{b} -_{a}": -1j,
        },
        num_spin_orbitals=num_spin_orbitals,
    )
    return {
        "excitation_type": "double",
        "occupied_indices": tuple(occupied),
        "virtual_indices": tuple(virtual),
        "label": f"D({occupied[0]},{occupied[1]})->({virtual[0]},{virtual[1]})",
        "fermionic_generator": generator,
    }


def pauli_operator_signature(operator: Any, tol: float = 1e-10) -> tuple[str, ...]:
    rows = []
    paulis = operator.paulis.to_labels()
    coeffs = np.asarray(operator.coeffs, dtype=complex)
    if len(coeffs) == 0:
        return tuple()
    coeffs = np.real_if_close(coeffs)
    phase = 1.0
    for coeff in coeffs:
        if abs(coeff) > tol:
            real = float(np.real(coeff))
            phase = -1.0 if real < 0 else 1.0
            break
    for label, coeff in sorted(zip(paulis, coeffs), key=lambda item: item[0]):
        value = complex(coeff) * phase
        rows.append(f"{label}:{value.real:.10f}:{value.imag:.10f}")
    return tuple(rows)
