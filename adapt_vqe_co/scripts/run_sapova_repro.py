from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_results_dirs, load_config
from src.metrics import build_resource_validation_record
from src.molecule import build_electronic_structure_problem
from src.hamiltonian import build_qubit_hamiltonian
from src.operator_pool import build_symmetry_reduced_uccsd_pool
from src.utils import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Sapova-style CO resource reduction at one bond length.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config file.")
    parser.add_argument("--bond-length", type=float, default=1.128, help="CO bond length in Angstrom.")
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    config = load_config(project_root / args.config)
    config["molecule"]["bond_lengths"] = {
        "start": float(args.bond_length),
        "stop": float(args.bond_length),
        "num_points": 1,
        "values": [float(args.bond_length)],
    }
    directories = ensure_results_dirs(project_root)

    problem_data = build_electronic_structure_problem(float(args.bond_length), config)
    hamiltonian_data = build_qubit_hamiltonian(problem_data, config)
    operator_pool = build_symmetry_reduced_uccsd_pool(problem_data, hamiltonian_data, config)
    resource_validation = build_resource_validation_record(problem_data, hamiltonian_data, operator_pool, config)

    print(f"Bond length: {args.bond_length:.4f} A")
    print(f"Frozen-core qubits: {resource_validation['pre_taper_num_qubits']}")
    print(f"Tapered qubits: {resource_validation['post_taper_num_qubits']}")
    print(f"PySCF topgroup: {resource_validation.get('pyscf_topgroup')}")
    print(f"PySCF subgroup: {resource_validation.get('pyscf_groupname')}")
    print(f"Molecule irrep names: {resource_validation.get('pyscf_irrep_names')}")
    print(f"Full spatial orbital irreps: {resource_validation.get('full_spatial_orbital_irreps')}")
    print(f"Active spatial orbital irreps: {resource_validation.get('active_spatial_orbital_irreps')}")
    print(f"Detected Z2 symmetries: {resource_validation['num_z2_symmetries']}")
    print(f"Z2 labels: {resource_validation['z2_symmetry_labels']}")
    print(f"Tapering values: {resource_validation['tapering_values']}")
    print(f"Untapered HF bitstring: {resource_validation['hf_bitstring_untapered']}")
    print(f"Tapered HF bitstring: {resource_validation['hf_bitstring_tapered']}")
    print(
        "Pool counts (singles / doubles / total): "
        f"{resource_validation['num_singles_after_symmetry']} / "
        f"{resource_validation['num_doubles_after_symmetry']} / "
        f"{resource_validation['total_excitations_after_symmetry']}"
    )
    print(f"Matches Sapova target: {resource_validation['matches_sapova_2022_target']}")

    save_json(directories["raw"] / "sapova_repro_diagnostics.json", resource_validation)


if __name__ == "__main__":
    main()
