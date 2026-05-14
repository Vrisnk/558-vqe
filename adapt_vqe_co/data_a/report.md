# ADAPT-VQE vs Fixed UCCSD VQE on the shared 8-point CO scan

## Scope

- Sources compared:
  - `results/raw/fixed_uccsd_vqe_results.json` for the split-run fixed UCCSD VQE data
  - `results/raw/exact_results.json` for the matching split-run exact reference
  - `adapt_data/processed_rerun_8point_cold_fastest_40iter/energy_comparison.csv` for cold ADAPT-VQE
  - `adapt_data/processed_rerun_8point_cold_fastest_40iter/adapt_iteration_history.csv` for ADAPT iteration-level behavior
  - `two_run/processed_tail_2point_cold_uncapped/...` overrides for the final ADAPT bond labels `2.7556` and `3.0000`
- Shared bond labels used: 0.8000, 1.0444, 1.2889, 1.5333, 1.7778, 2.2667, 2.7556, 3.0000
- Bond matching was done by rounding to 4 decimal places so the split 10-point fixed-VQE run can be aligned with the explicit 8-point ADAPT rerun grid.

## Key findings

- Accuracy: fixed UCCSD VQE has lower shared-reference error at 3 of 8 bond lengths; ADAPT wins at 5 points.
- Runtime: ADAPT is faster at 5 of 8 bond lengths; fixed VQE is faster at 3 points.
- Ansatz size: ADAPT uses fewer parameters at every shared bond length, with a mean reduction of 71.2%.
- Circuit cost: ADAPT also lowers circuit depth by 72.7% on average and two-qubit gate count by 72.6% on average.
- Worst ADAPT shared-reference error occurs at 1.7778 A (0.035616 Hartree).
- Exact-reference consistency check: the largest gap between the ADAPT rerun exact reference and the split-run fixed-VQE exact reference is 0.000597 Hartree at 1.0444 A.

## Data quality note

- Most shared bond labels have nearly identical exact references across the two runs.
- The final two ADAPT bond lengths, `2.7556` and `3.0000`, come from the dedicated `two_run` tail rerun so the curated comparison uses the latest available ADAPT values at those geometries.
- `figures/energy_difference_vs_bond.png` plots the signed energy difference `E_method - E_exact` using each method's own exact reference from its source file.
- `figures/absolute_error_vs_bond.png` uses each method's own reported `absolute_error` from its source file.
- `figures/absolute_error_shared_exact_vs_bond.png` is a separate diagnostic that recomputes both methods against the split-run fixed-VQE exact file.
- `figures/vqe_energy_vs_optimizer_evals.png` uses the split-run fixed-VQE final total energy and final optimizer evaluation count for each shared bond label.

## Method summary

```text
          label  points  mean_absolute_error_reported  mean_absolute_error_shared_exact  max_absolute_error_shared_exact  chemical_accuracy_hits_shared_exact  mean_runtime_seconds  mean_num_parameters  mean_circuit_depth  mean_two_qubit_gate_count  mean_optimizer_evals
Fixed UCCSD VQE       8                        0.0163                            0.0163                           0.0465                                    1             1443.2817                 85.0            8056.375                   6150.750               1697.00
 Cold ADAPT-VQE       8                        0.0159                            0.0160                           0.0356                                    2             1079.6531                 24.5            2215.000                   1702.125               2287.25
```

## Paired comparison summary

```text
                     metric  interpretation  adapt_better_points  vqe_better_points  ties  mean_delta_adapt_minus_vqe  median_delta_adapt_minus_vqe  max_delta_adapt_minus_vqe  min_delta_adapt_minus_vqe
absolute_error_shared_exact Lower is better                    5                  3     0                     -0.0003                       -0.0007                     0.0097                    -0.0109
            runtime_seconds Lower is better                    5                  3     0                   -363.6287                     -677.3996                  1630.7438                 -1683.0846
             num_parameters Lower is better                    8                  0     0                    -60.5000                      -58.5000                   -45.0000                   -80.0000
              circuit_depth Lower is better                    8                  0     0                  -5841.3750                    -5431.5000                 -4181.0000                 -8366.0000
       two_qubit_gate_count Lower is better                    8                  0     0                  -4448.6250                    -3961.0000                 -3186.0000                 -6607.0000
            optimizer_evals Lower is better                    3                  5     0                    590.2500                      872.5000                  4061.0000                 -2038.0000
```

## ADAPT iteration summary

```text
bond_label  bond_length_nominal  adapt_iterations  initial_max_abs_gradient  final_max_abs_gradient  gradient_drop  gradient_drop_pct  cumulative_optimizer_evals_from_history  mean_optimizer_evals_per_iteration  final_energy_after_optimization  final_raw_eigenvalue_after_optimization
    0.8000               0.8000                36                    0.3027                  0.0527         0.2500            82.5806                                     2554                             70.9444                        -114.6729                                 -35.9618
    1.0444               1.0444                40                    0.3232                  0.0614         0.2617            80.9890                                     3853                             96.3250                        -119.8854                                 -33.0163
    1.2889               1.2889                40                    0.3296                  0.0544         0.2752            83.4867                                     4932                            123.3000                        -122.2230                                 -30.7480
    1.5333               1.5333                28                    0.3048                  0.0511         0.2537            83.2399                                     3234                            115.5000                        -123.5291                                 -29.0742
    1.7778               1.7778                25                    0.3160                  0.0508         0.2652            83.9194                                     2647                            105.8800                        -124.4125                                 -27.8273
    2.2667               2.2667                 5                    0.3183                  0.0558         0.2625            82.4643                                      107                             21.4000                        -125.7761                                 -26.2017
    2.7556               2.7556                15                    0.4984                  0.0101         0.4884            97.9828                                      685                             45.6667                        -126.3844                                 -25.1989
    3.0000               3.0000                 7                    0.3433                  0.0252         0.3181            92.6605                                      286                             40.8571                        -127.1098                                 -24.8214
```

## Generated figures

- `figures/energy_vs_bond.png`
- `figures/energy_difference_vs_bond.png`
- `figures/absolute_error_vs_bond.png`
- `figures/absolute_error_shared_exact_vs_bond.png`
- `figures/runtime_vs_bond.png`
- `figures/parameters_vs_bond.png`
- `figures/circuit_depth_vs_bond.png`
- `figures/two_qubit_gates_vs_bond.png`
- `figures/optimizer_evals_vs_bond.png`
- `figures/vqe_energy_vs_optimizer_evals.png`
- `figures/error_vs_runtime_scatter.png`
- `figures/error_vs_parameters_scatter.png`
- `figures/operator_mix_vs_bond.png`
- `figures/exact_reference_gap.png`
- `figures/adapt_gradient_decay.png`
