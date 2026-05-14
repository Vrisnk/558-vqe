from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from typing import Any

from qiskit_nature.exceptions import QiskitNatureError
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.transformers import FreezeCoreTransformer

try:
    from qiskit_nature.units import DistanceUnit
except Exception:  # pragma: no cover - compatibility fallback
    DistanceUnit = None


@dataclass
class COProblemData:
    bond_length: float
    geometry: str
    basis: str
    charge: int
    spin: int
    full_num_electrons: int
    full_num_spatial_orbitals: int
    active_num_particles: tuple[int, int]
    active_num_electrons: int
    active_num_spatial_orbitals: int
    active_num_spin_orbitals: int
    nuclear_repulsion_energy: float
    frozen_core_energy_shift: float | None
    second_q_hamiltonian: Any
    problem: Any
    full_problem: Any
    pyscf_topgroup: str | None
    pyscf_groupname: str | None
    pyscf_irrep_names: list[str] | None
    full_spatial_orbital_irreps: list[str] | None
    active_spatial_orbital_irreps: list[str] | None


class SymmetryAwarePySCFDriver(PySCFDriver):
    """PySCF driver variant that keeps molecular symmetry enabled when requested."""

    def __init__(
        self,
        *args,
        use_molecular_symmetry: bool | str = False,
        symmetry_subgroup: str | None = None,
        **kwargs,
    ) -> None:
        self._use_molecular_symmetry = use_molecular_symmetry
        self._symmetry_subgroup = symmetry_subgroup
        super().__init__(*args, **kwargs)

    def _build_molecule(self) -> None:
        from pyscf import gto
        from pyscf.lib import logger as pylogger
        from pyscf.lib import param

        atom = self._check_molecule_format(self.atom)
        max_memory = self._max_memory if self._max_memory is not None else param.MAX_MEMORY

        try:
            verbose = pylogger.QUIET
            output = None
            if logging.getLogger(__name__).isEnabledFor(logging.DEBUG):
                verbose = pylogger.INFO
                file_handle, output = tempfile.mkstemp(suffix=".log")
                os.close(file_handle)

            self._mol = gto.Mole(
                atom=atom,
                unit=getattr(self._unit, "value", self._unit),
                basis=self._basis,
                max_memory=max_memory,
                verbose=verbose,
                output=output,
            )
            self._mol.symmetry = self._use_molecular_symmetry
            if self._symmetry_subgroup:
                self._mol.symmetry_subgroup = self._symmetry_subgroup
            self._mol.charge = self._charge
            self._mol.spin = self._spin
            self._mol.build(parse_arg=False)

            if output is not None:
                self._process_pyscf_log(output)
                try:
                    os.remove(output)
                except Exception:
                    pass

        except Exception as exc:
            raise QiskitNatureError("Failed to build the PySCF Molecule object.") from exc


def build_co_geometry(bond_length: float) -> str:
    return f"C 0.0 0.0 0.0; O 0.0 0.0 {bond_length}"


def build_electronic_structure_problem(bond_length: float, config: dict) -> COProblemData:
    molecule_cfg = config["molecule"]
    resource_cfg = config.get("resource_reduction", {})
    geometry = build_co_geometry(bond_length)
    unit = _resolve_distance_unit(molecule_cfg.get("units", "Angstrom"))
    driver = SymmetryAwarePySCFDriver(
        atom=geometry,
        basis=str(molecule_cfg["basis"]),
        charge=int(molecule_cfg["charge"]),
        spin=int(molecule_cfg["spin"]),
        unit=unit,
        use_molecular_symmetry=bool(resource_cfg.get("use_pyscf_molecular_symmetry", True)),
        symmetry_subgroup=resource_cfg.get("pyscf_symmetry_subgroup"),
    )
    full_problem = driver.run()
    transformer = FreezeCoreTransformer(freeze_core=bool(config["resource_reduction"]["freeze_core"]))
    problem = transformer.transform(full_problem)
    second_q_hamiltonian = problem.hamiltonian.second_q_op()
    active_num_particles = tuple(int(v) for v in problem.num_particles)
    active_num_electrons = int(sum(active_num_particles))
    active_num_spatial_orbitals = int(problem.num_spatial_orbitals)
    full_num_spatial_orbitals = int(full_problem.num_spatial_orbitals)
    full_spatial_orbital_irreps = _extract_full_spatial_orbital_irreps(driver)
    active_spatial_orbital_irreps = _extract_active_spatial_orbital_irreps(
        full_spatial_orbital_irreps,
        full_num_spatial_orbitals,
        active_num_spatial_orbitals,
    )
    nuclear_repulsion_energy = _extract_nuclear_repulsion_energy(problem, full_problem)
    frozen_core_energy_shift = _extract_reference_energy_shift(problem, full_problem)
    return COProblemData(
        bond_length=float(bond_length),
        geometry=geometry,
        basis=str(molecule_cfg["basis"]),
        charge=int(molecule_cfg["charge"]),
        spin=int(molecule_cfg["spin"]),
        full_num_electrons=int(sum(full_problem.num_particles)),
        full_num_spatial_orbitals=full_num_spatial_orbitals,
        active_num_particles=(active_num_particles[0], active_num_particles[1]),
        active_num_electrons=active_num_electrons,
        active_num_spatial_orbitals=active_num_spatial_orbitals,
        active_num_spin_orbitals=2 * active_num_spatial_orbitals,
        nuclear_repulsion_energy=nuclear_repulsion_energy,
        frozen_core_energy_shift=frozen_core_energy_shift,
        second_q_hamiltonian=second_q_hamiltonian,
        problem=problem,
        full_problem=full_problem,
        pyscf_topgroup=getattr(getattr(driver, "_mol", None), "topgroup", None),
        pyscf_groupname=getattr(getattr(driver, "_mol", None), "groupname", None),
        pyscf_irrep_names=_extract_irrep_names(getattr(driver, "_mol", None)),
        full_spatial_orbital_irreps=full_spatial_orbital_irreps,
        active_spatial_orbital_irreps=active_spatial_orbital_irreps,
    )


def _extract_nuclear_repulsion_energy(problem: Any, full_problem: Any) -> float:
    for obj in (problem, getattr(problem, "hamiltonian", None), full_problem, getattr(full_problem, "hamiltonian", None)):
        if obj is None:
            continue
        for name in ("nuclear_repulsion_energy", "nuclear_repulsion"):
            value = getattr(obj, name, None)
            if value is not None:
                return float(value)
    return 0.0


def _extract_reference_energy_shift(problem: Any, full_problem: Any) -> float | None:
    for obj in (problem, getattr(problem, "hamiltonian", None), full_problem, getattr(full_problem, "hamiltonian", None)):
        if obj is None:
            continue
        constants = getattr(obj, "constants", None)
        if isinstance(constants, dict) and constants:
            total = 0.0
            for key, value in constants.items():
                if "nuclear" in str(key).lower():
                    continue
                total += float(value)
            return total
        for name in ("reference_energy", "energy_shift"):
            value = getattr(obj, name, None)
            if value is not None:
                return float(value)
    return None


def _resolve_distance_unit(unit_value: str | object) -> str | object:
    if DistanceUnit is None or not isinstance(unit_value, str):
        return unit_value

    normalized = unit_value.strip().replace("-", "_").replace(" ", "_").upper()
    aliases = {
        "ANGSTROM": "ANGSTROM",
        "ANGSTROMS": "ANGSTROM",
        "A": "ANGSTROM",
        "BOHR": "BOHR",
    }
    member_name = aliases.get(normalized, normalized)
    if hasattr(DistanceUnit, member_name):
        return getattr(DistanceUnit, member_name)
    return unit_value


def _extract_irrep_names(molecule: Any) -> list[str] | None:
    if molecule is None:
        return None
    irrep_names = getattr(molecule, "irrep_name", None)
    if irrep_names is None:
        return None
    return [str(name) for name in irrep_names]


def _extract_full_spatial_orbital_irreps(driver: Any) -> list[str] | None:
    molecule = getattr(driver, "_mol", None)
    calc = getattr(driver, "_calc", None)
    for candidate in (getattr(calc, "mo_coeff", None), calc):
        if candidate is None:
            continue
        orbital_symmetries = getattr(candidate, "orbsym", None)
        labels = _normalize_orbital_symmetry_labels(
            orbital_symmetries,
            getattr(molecule, "irrep_id", None),
            getattr(molecule, "irrep_name", None),
            getattr(molecule, "groupname", None),
        )
        if labels:
            return labels
    return None


def _normalize_orbital_symmetry_labels(
    orbital_symmetries: Any,
    irrep_ids: Any,
    irrep_names: Any,
    groupname: str | None,
) -> list[str] | None:
    if orbital_symmetries is None:
        return None
    values = list(orbital_symmetries)
    if not values:
        return None

    if all(isinstance(value, str) for value in values):
        return [str(value) for value in values]

    id_to_name = _build_irrep_id_lookup(irrep_ids, irrep_names)
    labels: list[str] = []
    for value in values:
        try:
            irrep_id = int(value)
        except Exception:
            return None
        label = id_to_name.get(irrep_id)
        if label is None:
            label = _irrep_id_to_name(groupname, irrep_id)
        labels.append(label or str(irrep_id))
    return labels


def _build_irrep_id_lookup(irrep_ids: Any, irrep_names: Any) -> dict[int, str]:
    if irrep_ids is None or irrep_names is None:
        return {}
    try:
        return {int(irrep_id): str(irrep_name) for irrep_id, irrep_name in zip(irrep_ids, irrep_names)}
    except Exception:
        return {}


def _irrep_id_to_name(groupname: str | None, irrep_id: int) -> str | None:
    if not groupname:
        return None
    try:
        from pyscf import symm

        return str(symm.irrep_id2name(groupname, irrep_id))
    except Exception:
        return None


def _extract_active_spatial_orbital_irreps(
    full_spatial_orbital_irreps: list[str] | None,
    full_num_spatial_orbitals: int,
    active_num_spatial_orbitals: int,
) -> list[str] | None:
    if not full_spatial_orbital_irreps:
        return None
    if len(full_spatial_orbital_irreps) == active_num_spatial_orbitals:
        return list(full_spatial_orbital_irreps)
    frozen_core_orbitals = full_num_spatial_orbitals - active_num_spatial_orbitals
    if frozen_core_orbitals < 0:
        return None
    stop = frozen_core_orbitals + active_num_spatial_orbitals
    if stop > len(full_spatial_orbital_irreps):
        return None
    return list(full_spatial_orbital_irreps[frozen_core_orbitals:stop])
