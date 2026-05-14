# 558-VQE

This repository contains our course project on benchmarking fixed-ansatz UCCSD VQE against ADAPT-VQE for the ground-state energy of carbon monoxide (CO). The project focuses on a symmetry-reduced 12-qubit CO Hamiltonian and studies not only energy accuracy, but also ansatz compactness, runtime, and how the ADAPT operator sequence changes across the potential energy curve.

## Repository Overview

The project lives in:

- [`adapt_vqe_co/`](./adapt_vqe_co)

Inside that folder you will find:

- `src/`: implementation
- `scripts/`: run scripts
- `results/`: fixed-VQE and exact benchmark outputs
- `adapt_data/`: cold ADAPT source runs
- `two_run/`: 2-point ADAPT tail rerun
- `data_a/`: curated final analysis tables and figures

## What To Open First


- [`adapt_vqe_co/data_a/report.md`](./adapt_vqe_co/data_a/report.md)
- [`adapt_vqe_co/data_a/figures/`](./adapt_vqe_co/data_a/figures)
- [`adapt_vqe_co/data_a/joined_energy_resource_comparison.csv`](./adapt_vqe_co/data_a/joined_energy_resource_comparison.csv)

Most important raw result files:

- [`adapt_vqe_co/results/raw/fixed_uccsd_vqe_results.json`](./adapt_vqe_co/results/raw/fixed_uccsd_vqe_results.json)
- [`adapt_vqe_co/results/raw/exact_results.json`](./adapt_vqe_co/results/raw/exact_results.json)

ADAPT source data used in the final curated comparison:

- [`adapt_vqe_co/adapt_data/`](./adapt_vqe_co/adapt_data)
- [`adapt_vqe_co/two_run/`](./adapt_vqe_co/two_run)

## Project Summary

The benchmark compares fixed UCCSD VQE and cold-start ADAPT-VQE on 8 shared CO bond lengths:

- `0.8000`
- `1.0444`
- `1.2889`
- `1.5333`
- `1.7778`
- `2.2667`
- `2.7556`
- `3.0000`

Main high-level result:

- fixed UCCSD is more accurate at the first 3 bond lengths
- cold ADAPT-VQE is more accurate at the remaining 5
- ADAPT is more compact at every bond length
- the operator-sequence analysis shows that ADAPT selects different excitation structures as the bond is stretched

## Problem Setup

- Molecule: CO
- Basis: STO-3G
- Frozen core: enabled
- Mapper: Jordan-Wigner
- Symmetry tapering: enabled
- Target reduced Hamiltonian: 12 qubits
- Target symmetry-reduced operator pool: 10 singles, 75 doubles, 85 total operators

## Running The Code

From the repo root:

```bash
cd adapt_vqe_co
```

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Useful configs:

- `config.yaml`
- `config_10point.yaml`

Main commands:

```bash
python scripts/run_full_benchmark.py --config config.yaml
python scripts/run_fixed_vqe.py --config config.yaml
python scripts/run_adapt_cold.py --config config.yaml
python scripts/run_adapt_warm.py --config config.yaml
python scripts/run_sapova_repro.py --config config.yaml --bond-length 1.128
```

Run tests:

```bash
pytest
```

## Notes

- The final presentation-facing analysis is the curated `data_a/` folder.
- Warm-start code is still present in the implementation, but the main final comparison emphasized fixed UCCSD vs cold ADAPT together with operator-sequence behavior.

## Authors
Vrishank Naithani and Shilpi Shah
