from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import transpile
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector


CHEMICAL_ACCURACY_HARTREE = 1.6e-3


class ResourceCountMismatchWarning(UserWarning):
    """Raised when computed resource counts differ from target values."""


def now() -> float:
    return time.perf_counter()


def elapsed_seconds(start_time: float) -> float:
    return time.perf_counter() - start_time


def dataclass_to_dict(value: Any) -> Any:
    if is_dataclass(value):
        return {k: dataclass_to_dict(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {k: dataclass_to_dict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [dataclass_to_dict(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_json(path: str | Path, payload: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(dataclass_to_dict(payload), handle, indent=2)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def statevector_energy(circuit: QuantumCircuit, hamiltonian: SparsePauliOp) -> float:
    state = Statevector.from_instruction(circuit)
    value = state.expectation_value(hamiltonian)
    return float(np.real_if_close(value))


def maybe_transpile(circuit: QuantumCircuit, config: dict[str, Any]) -> QuantumCircuit:
    transpilation_cfg = config.get("transpilation", {})
    if not transpilation_cfg.get("enabled", True):
        return circuit
    return transpile(
        circuit,
        basis_gates=transpilation_cfg.get("basis_gates"),
        optimization_level=int(transpilation_cfg.get("optimization_level", 3)),
        seed_transpiler=int(config.get("simulation", {}).get("seed", 123)),
    )


def circuit_two_qubit_gate_count(circuit: QuantumCircuit) -> int:
    ops = circuit.count_ops()
    return sum(count for name, count in ops.items() if _is_two_qubit_gate(name))


def _is_two_qubit_gate(name: str) -> bool:
    return name in {"cx", "cz", "swap", "ecr", "rxx", "ryy", "rzz"}


def assert_with_warning(condition: bool, message: str, allow_continue: bool = True) -> None:
    if condition:
        return
    warnings.warn(message, ResourceCountMismatchWarning, stacklevel=2)
    if not allow_continue:
        raise ValueError(message)


def chemical_accuracy_met(error: float) -> bool:
    return abs(error) <= CHEMICAL_ACCURACY_HARTREE


def operator_num_qubits(operator: SparsePauliOp | Any) -> int:
    return int(getattr(operator, "num_qubits", 0))


def sparse_pauli_is_zero(operator: SparsePauliOp, atol: float = 1e-12) -> bool:
    if len(operator) == 0:
        return True
    return bool(np.allclose(operator.coeffs, 0.0, atol=atol))


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, complex):
        return float(np.real_if_close(value))
    if isinstance(value, (int, float)):
        if math.isnan(value):
            return None
        return float(value)
    return float(value)


def format_seconds(seconds: float) -> str:
    total_seconds = max(0, int(round(float(seconds))))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
