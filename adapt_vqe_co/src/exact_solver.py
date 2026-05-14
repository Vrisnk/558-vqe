from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ExactResult:
    bond_length: float
    method: str
    raw_eigenvalue: float
    total_energy: float
    num_qubits: int
    nuclear_repulsion_energy: float
    energy_shift: float


def solve_exact(hamiltonian_data) -> ExactResult:
    matrix = hamiltonian_data.tapered_qubit_hamiltonian.to_matrix()
    eigenvalues = np.linalg.eigvalsh(matrix)
    raw = float(np.min(np.real_if_close(eigenvalues)))
    total = raw + hamiltonian_data.nuclear_repulsion_energy + hamiltonian_data.energy_shift
    return ExactResult(
        bond_length=hamiltonian_data.bond_length,
        method="exact",
        raw_eigenvalue=raw,
        total_energy=total,
        num_qubits=hamiltonian_data.tapered_num_qubits,
        nuclear_repulsion_energy=float(hamiltonian_data.nuclear_repulsion_energy),
        energy_shift=float(hamiltonian_data.energy_shift),
    )
