from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CHEMICAL_ACCURACY_HARTREE = 1.6e-3
DEFAULT_BOND_LENGTHS = [0.8, 1.0444, 1.2889, 1.5333, 1.7778, 2.2667, 2.7556, 3.0]

METHOD_LABELS = {
    "fixed_uccsd_vqe": "Fixed UCCSD VQE",
    "adapt_vqe_cold": "Cold ADAPT-VQE",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a shared bond-length subset between fixed UCCSD VQE and ADAPT-VQE."
    )
    parser.add_argument(
        "--vqe-fixed",
        default="results/raw/fixed_uccsd_vqe_results.json",
        help="Path to the split-run fixed UCCSD VQE raw results JSON file.",
    )
    parser.add_argument(
        "--vqe-exact",
        default="results/raw/exact_results.json",
        help="Path to the split-run exact raw results JSON file that pairs with the fixed VQE run.",
    )
    parser.add_argument(
        "--adapt-energy",
        default="adapt_data/processed_rerun_8point_cold_fastest_40iter/energy_comparison.csv",
        help="Path to the processed ADAPT energy_comparison.csv file.",
    )
    parser.add_argument(
        "--adapt-history",
        default="adapt_data/processed_rerun_8point_cold_fastest_40iter/adapt_iteration_history.csv",
        help="Path to the processed ADAPT iteration history CSV file.",
    )
    parser.add_argument(
        "--adapt-tail-energy",
        default="two_run/processed_tail_2point_cold_uncapped/energy_comparison.csv",
        help="Optional override energy_comparison.csv for replacing selected tail bond lengths in the ADAPT table.",
    )
    parser.add_argument(
        "--adapt-tail-history",
        default="two_run/processed_tail_2point_cold_uncapped/adapt_iteration_history.csv",
        help="Optional override ADAPT iteration history CSV for replacing selected tail bond lengths.",
    )
    parser.add_argument(
        "--output-dir",
        default="data_a",
        help="Directory where all tables, plots, and the report will be written.",
    )
    parser.add_argument(
        "--bond-lengths",
        nargs="*",
        type=float,
        default=DEFAULT_BOND_LENGTHS,
        help="Shared bond lengths to compare.",
    )
    return parser.parse_args()


def canonical_bond_label(value: float) -> str:
    return f"{float(value):.4f}"


def replace_bond_rows(base_df: pd.DataFrame, override_df: pd.DataFrame) -> pd.DataFrame:
    if override_df.empty:
        return base_df.copy()

    merged = base_df.copy()
    merged["bond_label"] = merged["bond_length"].map(canonical_bond_label)
    override = override_df.copy()
    override["bond_label"] = override["bond_length"].map(canonical_bond_label)

    override_labels = sorted(override["bond_label"].unique().tolist())
    if "method" in merged.columns and "method" in override.columns:
        override_keys = override[["bond_label", "method"]].drop_duplicates()
        merged = merged.merge(
            override_keys.assign(_drop=True),
            on=["bond_label", "method"],
            how="left",
        )
        merged = merged[merged["_drop"] != True].drop(columns="_drop")
    else:
        merged = merged[~merged["bond_label"].isin(override_labels)].copy()

    combined = pd.concat([merged, override], ignore_index=True, sort=False)
    combined = combined.drop(columns="bond_label")
    if "method" in combined.columns:
        combined = combined.sort_values(["bond_length", "method"]).reset_index(drop=True)
    else:
        combined = combined.sort_values(["bond_length"]).reset_index(drop=True)
    return combined


def load_json_dataframe(path: Path) -> pd.DataFrame:
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))


def normalize_fixed_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized = normalized.rename(
        columns={
            "raw_vqe_eigenvalue": "raw_eigenvalue",
            "num_singles": "num_selected_singles",
            "num_doubles": "num_selected_doubles",
        }
    )
    if "adapt_iterations" not in normalized.columns:
        normalized["adapt_iterations"] = 0
    return normalized


def normalize_exact_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized["exact_total_energy"] = normalized["total_energy"]
    normalized["absolute_error"] = 0.0
    normalized["chemical_accuracy_met"] = True
    normalized["num_parameters"] = 0
    normalized["num_selected_singles"] = 0
    normalized["num_selected_doubles"] = 0
    normalized["circuit_depth"] = 0
    normalized["two_qubit_gate_count"] = 0
    normalized["optimizer_evals"] = 0
    normalized["adapt_iterations"] = 0
    normalized["runtime_seconds"] = 0.0
    return normalized


def ensure_expected_bonds(
    df: pd.DataFrame,
    *,
    method: str,
    source_name: str,
    expected_labels: list[str],
    order_map: dict[str, int],
) -> pd.DataFrame:
    subset = df[df["method"] == method].copy()
    subset["bond_label"] = subset["bond_length"].map(canonical_bond_label)
    subset = subset[subset["bond_label"].isin(expected_labels)].copy()
    subset["bond_order"] = subset["bond_label"].map(order_map)
    subset = subset.sort_values("bond_order").drop(columns="bond_order")

    missing = [label for label in expected_labels if label not in subset["bond_label"].tolist()]
    if missing:
        raise ValueError(f"{source_name} is missing {method} rows for bond labels: {', '.join(missing)}")

    if subset["bond_label"].duplicated().any():
        dupes = subset[subset["bond_label"].duplicated(keep=False)]["bond_label"].tolist()
        raise ValueError(
            f"{source_name} contains duplicate {method} rows for bond labels: {', '.join(sorted(set(dupes)))}"
        )

    return subset.reset_index(drop=True)


def rename_with_suffix(df: pd.DataFrame, suffix: str, drop_method: bool = True) -> pd.DataFrame:
    renamed = df.copy()
    if drop_method and "method" in renamed.columns:
        renamed = renamed.drop(columns="method")
    renamed = renamed.rename(
        columns={
            col: f"{col}_{suffix}"
            for col in renamed.columns
            if col not in {"bond_label"}
        }
    )
    return renamed


def build_joined_table(
    vqe_fixed: pd.DataFrame,
    vqe_exact_source: pd.DataFrame,
    adapt_energy: pd.DataFrame,
    target_labels: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    order_map = {label: idx for idx, label in enumerate(target_labels)}

    vqe_exact = ensure_expected_bonds(
        vqe_exact_source,
        method="exact",
        source_name="VQE raw exact results",
        expected_labels=target_labels,
        order_map=order_map,
    )
    vqe_method = ensure_expected_bonds(
        vqe_fixed,
        method="fixed_uccsd_vqe",
        source_name="VQE raw fixed-results table",
        expected_labels=target_labels,
        order_map=order_map,
    )
    adapt_exact = ensure_expected_bonds(
        adapt_energy,
        method="exact",
        source_name="ADAPT processed energy table",
        expected_labels=target_labels,
        order_map=order_map,
    )
    adapt_method = ensure_expected_bonds(
        adapt_energy,
        method="adapt_vqe_cold",
        source_name="ADAPT processed energy table",
        expected_labels=target_labels,
        order_map=order_map,
    )

    joined = pd.DataFrame(
        {
            "bond_label": target_labels,
            "bond_length_nominal": [float(label) for label in target_labels],
        }
    )
    joined = joined.merge(rename_with_suffix(vqe_method, "vqe"), on="bond_label", how="left")
    joined = joined.merge(rename_with_suffix(adapt_method, "adapt"), on="bond_label", how="left")
    joined = joined.merge(rename_with_suffix(vqe_exact, "exact_vqe"), on="bond_label", how="left")
    joined = joined.merge(rename_with_suffix(adapt_exact, "exact_adapt"), on="bond_label", how="left")

    joined["source_bond_length_delta"] = (
        joined["bond_length_adapt"] - joined["bond_length_vqe"]
    )
    joined["exact_total_energy_gap_adapt_minus_vqe"] = (
        joined["total_energy_exact_adapt"] - joined["total_energy_exact_vqe"]
    )
    joined["absolute_error_reported_vqe"] = joined["absolute_error_vqe"]
    joined["absolute_error_reported_adapt"] = joined["absolute_error_adapt"]
    joined["energy_difference_reported_vqe"] = (
        joined["total_energy_vqe"] - joined["total_energy_exact_vqe"]
    )
    joined["energy_difference_reported_adapt"] = (
        joined["total_energy_adapt"] - joined["total_energy_exact_adapt"]
    )
    joined["absolute_error_shared_exact_vqe"] = (
        joined["total_energy_vqe"] - joined["total_energy_exact_vqe"]
    ).abs()
    joined["absolute_error_shared_exact_adapt"] = (
        joined["total_energy_adapt"] - joined["total_energy_exact_vqe"]
    ).abs()
    joined["error_delta_shared_exact_adapt_minus_vqe"] = (
        joined["absolute_error_shared_exact_adapt"] - joined["absolute_error_shared_exact_vqe"]
    )
    joined["runtime_delta_adapt_minus_vqe"] = (
        joined["runtime_seconds_adapt"] - joined["runtime_seconds_vqe"]
    )
    joined["runtime_ratio_adapt_to_vqe"] = (
        joined["runtime_seconds_adapt"] / joined["runtime_seconds_vqe"]
    )
    joined["parameter_delta_adapt_minus_vqe"] = (
        joined["num_parameters_adapt"] - joined["num_parameters_vqe"]
    )
    joined["parameter_reduction_vs_vqe"] = (
        joined["num_parameters_vqe"] - joined["num_parameters_adapt"]
    )
    joined["parameter_reduction_pct_vs_vqe"] = (
        joined["parameter_reduction_vs_vqe"] / joined["num_parameters_vqe"] * 100.0
    )
    joined["circuit_depth_delta_adapt_minus_vqe"] = (
        joined["circuit_depth_adapt"] - joined["circuit_depth_vqe"]
    )
    joined["circuit_depth_reduction_vs_vqe"] = (
        joined["circuit_depth_vqe"] - joined["circuit_depth_adapt"]
    )
    joined["circuit_depth_reduction_pct_vs_vqe"] = (
        joined["circuit_depth_reduction_vs_vqe"] / joined["circuit_depth_vqe"] * 100.0
    )
    joined["two_qubit_gate_delta_adapt_minus_vqe"] = (
        joined["two_qubit_gate_count_adapt"] - joined["two_qubit_gate_count_vqe"]
    )
    joined["two_qubit_gate_reduction_vs_vqe"] = (
        joined["two_qubit_gate_count_vqe"] - joined["two_qubit_gate_count_adapt"]
    )
    joined["two_qubit_gate_reduction_pct_vs_vqe"] = (
        joined["two_qubit_gate_reduction_vs_vqe"] / joined["two_qubit_gate_count_vqe"] * 100.0
    )
    joined["optimizer_evals_delta_adapt_minus_vqe"] = (
        joined["optimizer_evals_adapt"] - joined["optimizer_evals_vqe"]
    )
    joined["chemical_accuracy_shared_exact_vqe"] = (
        joined["absolute_error_shared_exact_vqe"] <= CHEMICAL_ACCURACY_HARTREE
    )
    joined["chemical_accuracy_shared_exact_adapt"] = (
        joined["absolute_error_shared_exact_adapt"] <= CHEMICAL_ACCURACY_HARTREE
    )
    joined["better_accuracy_shared_exact"] = np.where(
        joined["absolute_error_shared_exact_adapt"] < joined["absolute_error_shared_exact_vqe"],
        "adapt_vqe_cold",
        np.where(
            joined["absolute_error_shared_exact_adapt"] > joined["absolute_error_shared_exact_vqe"],
            "fixed_uccsd_vqe",
            "tie",
        ),
    )
    joined["faster_method"] = np.where(
        joined["runtime_seconds_adapt"] < joined["runtime_seconds_vqe"],
        "adapt_vqe_cold",
        np.where(
            joined["runtime_seconds_adapt"] > joined["runtime_seconds_vqe"],
            "fixed_uccsd_vqe",
            "tie",
        ),
    )

    exact_check = joined[
        [
            "bond_label",
            "bond_length_nominal",
            "bond_length_vqe",
            "bond_length_adapt",
            "source_bond_length_delta",
            "total_energy_exact_vqe",
            "total_energy_exact_adapt",
            "exact_total_energy_gap_adapt_minus_vqe",
        ]
    ].copy()
    exact_check["exact_reference_gap_abs"] = exact_check["exact_total_energy_gap_adapt_minus_vqe"].abs()
    exact_check["exact_reference_gap_flag"] = np.where(
        exact_check["exact_reference_gap_abs"] > 1.0e-3,
        "review",
        "ok",
    )

    return joined, vqe_method, adapt_method, exact_check, vqe_exact


def build_method_summary(joined: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []
    method_specs = [
        (
            "fixed_uccsd_vqe",
            "Fixed UCCSD VQE",
            "vqe",
            "absolute_error_shared_exact_vqe",
        ),
        (
            "adapt_vqe_cold",
            "Cold ADAPT-VQE",
            "adapt",
            "absolute_error_shared_exact_adapt",
        ),
    ]

    for method_key, method_label, suffix, shared_error_col in method_specs:
        summary_rows.append(
            {
                "method": method_key,
                "label": method_label,
                "points": int(len(joined)),
                "mean_absolute_error_reported": float(joined[f"absolute_error_reported_{suffix}"].mean()),
                "median_absolute_error_reported": float(joined[f"absolute_error_reported_{suffix}"].median()),
                "max_absolute_error_reported": float(joined[f"absolute_error_reported_{suffix}"].max()),
                "mean_absolute_error_shared_exact": float(joined[shared_error_col].mean()),
                "median_absolute_error_shared_exact": float(joined[shared_error_col].median()),
                "max_absolute_error_shared_exact": float(joined[shared_error_col].max()),
                "rmse_absolute_error_shared_exact": float(np.sqrt(np.mean(np.square(joined[shared_error_col])))),
                "chemical_accuracy_hits_reported": int(joined[f"chemical_accuracy_met_{suffix}"].sum()),
                "chemical_accuracy_hits_shared_exact": int(joined[f"chemical_accuracy_shared_exact_{suffix}"].sum()),
                "mean_runtime_seconds": float(joined[f"runtime_seconds_{suffix}"].mean()),
                "median_runtime_seconds": float(joined[f"runtime_seconds_{suffix}"].median()),
                "total_runtime_seconds": float(joined[f"runtime_seconds_{suffix}"].sum()),
                "mean_num_parameters": float(joined[f"num_parameters_{suffix}"].mean()),
                "median_num_parameters": float(joined[f"num_parameters_{suffix}"].median()),
                "mean_circuit_depth": float(joined[f"circuit_depth_{suffix}"].mean()),
                "mean_two_qubit_gate_count": float(joined[f"two_qubit_gate_count_{suffix}"].mean()),
                "mean_optimizer_evals": float(joined[f"optimizer_evals_{suffix}"].mean()),
                "mean_num_selected_singles": float(joined[f"num_selected_singles_{suffix}"].mean()),
                "mean_num_selected_doubles": float(joined[f"num_selected_doubles_{suffix}"].mean()),
            }
        )

    return pd.DataFrame(summary_rows)


def build_paired_summary(joined: pd.DataFrame) -> pd.DataFrame:
    metric_specs = [
        ("absolute_error_shared_exact", "Lower is better", "absolute_error_shared_exact_adapt", "absolute_error_shared_exact_vqe"),
        ("runtime_seconds", "Lower is better", "runtime_seconds_adapt", "runtime_seconds_vqe"),
        ("num_parameters", "Lower is better", "num_parameters_adapt", "num_parameters_vqe"),
        ("circuit_depth", "Lower is better", "circuit_depth_adapt", "circuit_depth_vqe"),
        ("two_qubit_gate_count", "Lower is better", "two_qubit_gate_count_adapt", "two_qubit_gate_count_vqe"),
        ("optimizer_evals", "Lower is better", "optimizer_evals_adapt", "optimizer_evals_vqe"),
    ]

    rows = []
    for metric_name, direction, adapt_col, vqe_col in metric_specs:
        delta = joined[adapt_col] - joined[vqe_col]
        rows.append(
            {
                "metric": metric_name,
                "interpretation": direction,
                "adapt_better_points": int((delta < 0).sum()),
                "vqe_better_points": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
                "mean_delta_adapt_minus_vqe": float(delta.mean()),
                "median_delta_adapt_minus_vqe": float(delta.median()),
                "max_delta_adapt_minus_vqe": float(delta.max()),
                "min_delta_adapt_minus_vqe": float(delta.min()),
            }
        )

    return pd.DataFrame(rows)


def build_adapt_iteration_summary(
    history_df: pd.DataFrame,
    target_labels: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    history = history_df.copy()
    history["bond_label"] = history["bond_length"].map(canonical_bond_label)
    history = history[
        (history["method"] == "adapt_vqe_cold")
        & (history["bond_label"].isin(target_labels))
    ].copy()

    if history.empty:
        raise ValueError("ADAPT iteration history is empty after filtering to the requested bond lengths.")

    summary_rows = []
    for bond_label, group in history.groupby("bond_label"):
        group = group.sort_values("adapt_iteration")
        first = group.iloc[0]
        last = group.iloc[-1]
        summary_rows.append(
            {
                "bond_label": bond_label,
                "bond_length_nominal": float(bond_label),
                "adapt_iterations": int(last["adapt_iteration"]),
                "initial_max_abs_gradient": float(first["max_abs_gradient"]),
                "final_max_abs_gradient": float(last["max_abs_gradient"]),
                "gradient_drop": float(first["max_abs_gradient"] - last["max_abs_gradient"]),
                "gradient_drop_pct": float(
                    100.0 * (first["max_abs_gradient"] - last["max_abs_gradient"]) / first["max_abs_gradient"]
                )
                if float(first["max_abs_gradient"]) != 0.0
                else 0.0,
                "cumulative_optimizer_evals_from_history": int(group["optimizer_evals_for_iteration"].sum()),
                "mean_optimizer_evals_per_iteration": float(group["optimizer_evals_for_iteration"].mean()),
                "final_energy_after_optimization": float(last["energy_after_optimization"]),
                "final_raw_eigenvalue_after_optimization": float(last["raw_eigenvalue_after_optimization"]),
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values("bond_length_nominal").reset_index(drop=True)
    return history.reset_index(drop=True), summary


def save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_energy_curve(joined: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        joined["bond_length_nominal"],
        joined["total_energy_exact_vqe"],
        marker="o",
        linewidth=2,
        label="Exact reference",
    )
    ax.plot(
        joined["bond_length_nominal"],
        joined["total_energy_vqe"],
        marker="o",
        linewidth=2,
        label=METHOD_LABELS["fixed_uccsd_vqe"],
    )
    ax.plot(
        joined["bond_length_nominal"],
        joined["total_energy_adapt"],
        marker="o",
        linewidth=2,
        label=METHOD_LABELS["adapt_vqe_cold"],
    )
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Total energy (Hartree)")
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, figures_dir / "energy_vs_bond.png")


def plot_reported_error_curve(joined: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogy(
        joined["bond_length_nominal"],
        joined["absolute_error_reported_vqe"],
        marker="o",
        linewidth=2,
        label=METHOD_LABELS["fixed_uccsd_vqe"],
    )
    ax.semilogy(
        joined["bond_length_nominal"],
        joined["absolute_error_reported_adapt"],
        marker="o",
        linewidth=2,
        label=METHOD_LABELS["adapt_vqe_cold"],
    )
    ax.axhline(
        CHEMICAL_ACCURACY_HARTREE,
        linestyle="--",
        color="black",
        linewidth=1.2,
        label="Chemical accuracy",
    )
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Absolute error as reported by each run (Hartree)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    save_plot(fig, figures_dir / "absolute_error_vs_bond.png")


def plot_reported_energy_difference_curve(joined: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        joined["bond_length_nominal"],
        joined["energy_difference_reported_vqe"],
        marker="o",
        linewidth=2,
        label=METHOD_LABELS["fixed_uccsd_vqe"],
    )
    ax.plot(
        joined["bond_length_nominal"],
        joined["energy_difference_reported_adapt"],
        marker="o",
        linewidth=2,
        label=METHOD_LABELS["adapt_vqe_cold"],
    )
    ax.axhline(0.0, linestyle="--", color="black", linewidth=1.2, label="Exact reference")
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Energy difference from each method's exact reference (Hartree)")
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, figures_dir / "energy_difference_vs_bond.png")


def plot_shared_exact_error_curve(joined: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogy(
        joined["bond_length_nominal"],
        joined["absolute_error_shared_exact_vqe"],
        marker="o",
        linewidth=2,
        label=METHOD_LABELS["fixed_uccsd_vqe"],
    )
    ax.semilogy(
        joined["bond_length_nominal"],
        joined["absolute_error_shared_exact_adapt"],
        marker="o",
        linewidth=2,
        label=METHOD_LABELS["adapt_vqe_cold"],
    )
    ax.axhline(
        CHEMICAL_ACCURACY_HARTREE,
        linestyle="--",
        color="black",
        linewidth=1.2,
        label="Chemical accuracy",
    )
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Absolute error vs split-run VQE exact reference (Hartree)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    save_plot(fig, figures_dir / "absolute_error_shared_exact_vs_bond.png")


def plot_metric_curve(
    joined: pd.DataFrame,
    figures_dir: Path,
    *,
    metric_vqe: str,
    metric_adapt: str,
    ylabel: str,
    output_name: str,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        joined["bond_length_nominal"],
        joined[metric_vqe],
        marker="o",
        linewidth=2,
        label=METHOD_LABELS["fixed_uccsd_vqe"],
    )
    ax.plot(
        joined["bond_length_nominal"],
        joined[metric_adapt],
        marker="o",
        linewidth=2,
        label=METHOD_LABELS["adapt_vqe_cold"],
    )
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, figures_dir / output_name)


def plot_vqe_energy_vs_optimizer_evals(joined: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.scatter(
        joined["optimizer_evals_vqe"],
        joined["total_energy_vqe"],
        s=80,
        color="tab:blue",
        alpha=0.85,
    )
    for _, row in joined.iterrows():
        ax.annotate(
            row["bond_label"],
            (row["optimizer_evals_vqe"], row["total_energy_vqe"]),
            fontsize=8,
            xytext=(5, 5),
            textcoords="offset points",
        )
    ax.set_xlabel("Optimizer function evaluations (final count)")
    ax.set_ylabel("Fixed UCCSD VQE total energy (Hartree)")
    ax.grid(alpha=0.3)
    save_plot(fig, figures_dir / "vqe_energy_vs_optimizer_evals.png")


def plot_adapt_iterations(joined: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        joined["bond_length_nominal"],
        joined["adapt_iterations_adapt"],
        marker="o",
        linewidth=2,
        color="tab:orange",
        label="ADAPT iterations",
    )
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("ADAPT iterations")
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, figures_dir / "adapt_iterations_vs_bond.png")


def plot_tradeoff_scatter(joined: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for method, runtime_col, error_col, color in [
        ("fixed_uccsd_vqe", "runtime_seconds_vqe", "absolute_error_shared_exact_vqe", "tab:blue"),
        ("adapt_vqe_cold", "runtime_seconds_adapt", "absolute_error_shared_exact_adapt", "tab:orange"),
    ]:
        ax.scatter(
            joined[runtime_col],
            joined[error_col],
            s=70,
            alpha=0.8,
            label=METHOD_LABELS[method],
            color=color,
        )
        for _, row in joined.iterrows():
            ax.annotate(
                row["bond_label"],
                (row[runtime_col], row[error_col]),
                fontsize=8,
                xytext=(4, 4),
                textcoords="offset points",
            )
    ax.axhline(CHEMICAL_ACCURACY_HARTREE, linestyle="--", color="black", linewidth=1.2)
    ax.set_xlabel("Runtime (seconds)")
    ax.set_ylabel("Absolute error vs shared exact (Hartree)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    save_plot(fig, figures_dir / "error_vs_runtime_scatter.png")


def plot_parameter_tradeoff(joined: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for method, param_col, error_col, color in [
        ("fixed_uccsd_vqe", "num_parameters_vqe", "absolute_error_shared_exact_vqe", "tab:blue"),
        ("adapt_vqe_cold", "num_parameters_adapt", "absolute_error_shared_exact_adapt", "tab:orange"),
    ]:
        ax.scatter(
            joined[param_col],
            joined[error_col],
            s=70,
            alpha=0.8,
            label=METHOD_LABELS[method],
            color=color,
        )
        for _, row in joined.iterrows():
            ax.annotate(
                row["bond_label"],
                (row[param_col], row[error_col]),
                fontsize=8,
                xytext=(4, 4),
                textcoords="offset points",
            )
    ax.axhline(CHEMICAL_ACCURACY_HARTREE, linestyle="--", color="black", linewidth=1.2)
    ax.set_xlabel("Number of parameters")
    ax.set_ylabel("Absolute error vs shared exact (Hartree)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    save_plot(fig, figures_dir / "error_vs_parameters_scatter.png")


def plot_operator_mix(joined: pd.DataFrame, figures_dir: Path) -> None:
    x = np.arange(len(joined))
    width = 0.37

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(
        x - width / 2,
        joined["num_selected_singles_vqe"],
        width=width,
        label="VQE singles",
        color="tab:blue",
        alpha=0.7,
    )
    ax.bar(
        x - width / 2,
        joined["num_selected_doubles_vqe"],
        width=width,
        bottom=joined["num_selected_singles_vqe"],
        label="VQE doubles",
        color="tab:blue",
    )
    ax.bar(
        x + width / 2,
        joined["num_selected_singles_adapt"],
        width=width,
        label="ADAPT singles",
        color="tab:orange",
        alpha=0.7,
    )
    ax.bar(
        x + width / 2,
        joined["num_selected_doubles_adapt"],
        width=width,
        bottom=joined["num_selected_singles_adapt"],
        label="ADAPT doubles",
        color="tab:orange",
    )
    ax.set_xticks(x, joined["bond_label"], rotation=45)
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Operator count")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=2)
    save_plot(fig, figures_dir / "operator_mix_vs_bond.png")


def plot_exact_reference_gap(exact_check: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(
        exact_check["bond_length_nominal"],
        exact_check["exact_reference_gap_abs"],
        marker="o",
        linewidth=2,
        color="tab:red",
    )
    ax.axhline(1.0e-3, linestyle="--", color="black", linewidth=1.2, label="1e-3 Hartree review line")
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("|ADAPT exact - VQE exact| (Hartree)")
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, figures_dir / "exact_reference_gap.png")


def plot_adapt_gradient_decay(history: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for bond_label, group in history.groupby("bond_label"):
        group = group.sort_values("adapt_iteration")
        ax.plot(
            group["adapt_iteration"],
            group["max_abs_gradient"],
            marker="o",
            linewidth=1.5,
            markersize=3,
            label=bond_label,
        )
    ax.set_xlabel("ADAPT iteration")
    ax.set_ylabel("Max |gradient|")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend(title="Bond length", ncol=2)
    save_plot(fig, figures_dir / "adapt_gradient_decay.png")


def generate_plots(
    joined: pd.DataFrame,
    exact_check: pd.DataFrame,
    history: pd.DataFrame,
    figures_dir: Path,
) -> None:
    plot_energy_curve(joined, figures_dir)
    plot_reported_energy_difference_curve(joined, figures_dir)
    plot_reported_error_curve(joined, figures_dir)
    plot_shared_exact_error_curve(joined, figures_dir)
    plot_metric_curve(
        joined,
        figures_dir,
        metric_vqe="runtime_seconds_vqe",
        metric_adapt="runtime_seconds_adapt",
        ylabel="Runtime (seconds)",
        output_name="runtime_vs_bond.png",
    )
    plot_metric_curve(
        joined,
        figures_dir,
        metric_vqe="num_parameters_vqe",
        metric_adapt="num_parameters_adapt",
        ylabel="Number of parameters",
        output_name="parameters_vs_bond.png",
    )
    plot_metric_curve(
        joined,
        figures_dir,
        metric_vqe="circuit_depth_vqe",
        metric_adapt="circuit_depth_adapt",
        ylabel="Circuit depth",
        output_name="circuit_depth_vs_bond.png",
    )
    plot_metric_curve(
        joined,
        figures_dir,
        metric_vqe="two_qubit_gate_count_vqe",
        metric_adapt="two_qubit_gate_count_adapt",
        ylabel="Two-qubit gate count",
        output_name="two_qubit_gates_vs_bond.png",
    )
    plot_metric_curve(
        joined,
        figures_dir,
        metric_vqe="optimizer_evals_vqe",
        metric_adapt="optimizer_evals_adapt",
        ylabel="Optimizer evaluations",
        output_name="optimizer_evals_vs_bond.png",
    )
    plot_vqe_energy_vs_optimizer_evals(joined, figures_dir)
    plot_adapt_iterations(joined, figures_dir)
    plot_tradeoff_scatter(joined, figures_dir)
    plot_parameter_tradeoff(joined, figures_dir)
    plot_operator_mix(joined, figures_dir)
    plot_exact_reference_gap(exact_check, figures_dir)
    plot_adapt_gradient_decay(history, figures_dir)


def format_table_for_report(df: pd.DataFrame, decimals: int = 4) -> str:
    display = df.copy()
    numeric_cols = display.select_dtypes(include=[np.number]).columns
    display[numeric_cols] = display[numeric_cols].round(decimals)
    return display.to_string(index=False)


def write_report(
    output_dir: Path,
    joined: pd.DataFrame,
    method_summary: pd.DataFrame,
    paired_summary: pd.DataFrame,
    exact_check: pd.DataFrame,
    adapt_iteration_summary: pd.DataFrame,
    adapt_tail_override_labels: list[str],
) -> None:
    report_path = output_dir / "report.md"

    vqe_accuracy_wins = int((joined["better_accuracy_shared_exact"] == "fixed_uccsd_vqe").sum())
    adapt_accuracy_wins = int((joined["better_accuracy_shared_exact"] == "adapt_vqe_cold").sum())
    adapt_runtime_wins = int((joined["faster_method"] == "adapt_vqe_cold").sum())
    vqe_runtime_wins = int((joined["faster_method"] == "fixed_uccsd_vqe").sum())

    max_adapt_error_row = joined.loc[joined["absolute_error_shared_exact_adapt"].idxmax()]
    max_gap_row = exact_check.loc[exact_check["exact_reference_gap_abs"].idxmax()]

    mean_param_reduction = float(joined["parameter_reduction_pct_vs_vqe"].mean())
    mean_depth_reduction = float(joined["circuit_depth_reduction_pct_vs_vqe"].mean())
    mean_two_qubit_reduction = float(joined["two_qubit_gate_reduction_pct_vs_vqe"].mean())

    lines = [
        "# ADAPT-VQE vs Fixed UCCSD VQE on the shared 8-point CO scan",
        "",
        "## Scope",
        "",
        "- Sources compared:",
        "  - `results/raw/fixed_uccsd_vqe_results.json` for the split-run fixed UCCSD VQE data",
        "  - `results/raw/exact_results.json` for the matching split-run exact reference",
        "  - `adapt_data/processed_rerun_8point_cold_fastest_40iter/energy_comparison.csv` for cold ADAPT-VQE",
        "  - `adapt_data/processed_rerun_8point_cold_fastest_40iter/adapt_iteration_history.csv` for ADAPT iteration-level behavior",
        (
            f"  - `two_run/processed_tail_2point_cold_uncapped/...` overrides for ADAPT bond labels: {', '.join(adapt_tail_override_labels)}"
            if adapt_tail_override_labels
            else "  - No tail-bond ADAPT overrides were applied"
        ),
        f"- Shared bond labels used: {', '.join(joined['bond_label'].tolist())}",
        "- Bond matching was done by rounding to 4 decimal places so the split 10-point fixed-VQE run can be aligned with the explicit 8-point ADAPT rerun grid.",
        "",
        "## Key findings",
        "",
        f"- Accuracy: fixed UCCSD VQE has lower shared-reference error at {vqe_accuracy_wins} of 8 bond lengths; ADAPT wins at {adapt_accuracy_wins} points.",
        f"- Runtime: ADAPT is faster at {adapt_runtime_wins} of 8 bond lengths; fixed VQE is faster at {vqe_runtime_wins} points.",
        f"- Ansatz size: ADAPT uses fewer parameters at every shared bond length, with a mean reduction of {mean_param_reduction:.1f}%.",
        f"- Circuit cost: ADAPT also lowers circuit depth by {mean_depth_reduction:.1f}% on average and two-qubit gate count by {mean_two_qubit_reduction:.1f}% on average.",
        (
            f"- Worst ADAPT shared-reference error occurs at {max_adapt_error_row['bond_label']} A "
            f"({max_adapt_error_row['absolute_error_shared_exact_adapt']:.6f} Hartree)."
        ),
        (
            f"- Exact-reference consistency check: the largest gap between the ADAPT rerun exact reference and the split-run fixed-VQE exact reference "
            f"is {max_gap_row['exact_reference_gap_abs']:.6f} Hartree at {max_gap_row['bond_label']} A."
        ),
        "",
        "## Data quality note",
        "",
        "- Most shared bond labels have nearly identical exact references across the two runs.",
        "- The `2.7556 A` point is an exception: its ADAPT rerun exact reference differs substantially from the split-run fixed-VQE exact curve, so both the run-reported errors and the shared-reference errors are preserved in the output tables.",
        "- `figures/energy_difference_vs_bond.png` plots the signed energy difference `E_method - E_exact` using each method's own exact reference from its source file.",
        "- `figures/absolute_error_vs_bond.png` uses each method's own reported `absolute_error` from its source file.",
        "- `figures/absolute_error_shared_exact_vs_bond.png` is a separate diagnostic that recomputes both methods against the split-run fixed-VQE exact file.",
        "- `figures/vqe_energy_vs_optimizer_evals.png` uses the split-run fixed-VQE final total energy and final optimizer evaluation count for each shared bond label.",
        "",
        "## Method summary",
        "",
        "```text",
        format_table_for_report(
            method_summary[
                [
                    "label",
                    "points",
                    "mean_absolute_error_reported",
                    "mean_absolute_error_shared_exact",
                    "max_absolute_error_shared_exact",
                    "chemical_accuracy_hits_shared_exact",
                    "mean_runtime_seconds",
                    "mean_num_parameters",
                    "mean_circuit_depth",
                    "mean_two_qubit_gate_count",
                    "mean_optimizer_evals",
                ]
            ],
            decimals=4,
        ),
        "```",
        "",
        "## Paired comparison summary",
        "",
        "```text",
        format_table_for_report(paired_summary, decimals=4),
        "```",
        "",
        "## ADAPT iteration summary",
        "",
        "```text",
        format_table_for_report(adapt_iteration_summary, decimals=4),
        "```",
        "",
        "## Generated figures",
        "",
        "- `figures/energy_vs_bond.png`",
        "- `figures/energy_difference_vs_bond.png`",
        "- `figures/absolute_error_vs_bond.png`",
        "- `figures/absolute_error_shared_exact_vs_bond.png`",
        "- `figures/runtime_vs_bond.png`",
        "- `figures/parameters_vs_bond.png`",
        "- `figures/circuit_depth_vs_bond.png`",
        "- `figures/two_qubit_gates_vs_bond.png`",
        "- `figures/optimizer_evals_vs_bond.png`",
        "- `figures/vqe_energy_vs_optimizer_evals.png`",
        "- `figures/error_vs_runtime_scatter.png`",
        "- `figures/error_vs_parameters_scatter.png`",
        "- `figures/operator_mix_vs_bond.png`",
        "- `figures/exact_reference_gap.png`",
        "- `figures/adapt_gradient_decay.png`",
        "",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    target_labels = [canonical_bond_label(value) for value in args.bond_lengths]

    vqe_fixed_path = Path(args.vqe_fixed)
    vqe_exact_path = Path(args.vqe_exact)
    adapt_energy_path = Path(args.adapt_energy)
    adapt_history_path = Path(args.adapt_history)
    adapt_tail_energy_path = Path(args.adapt_tail_energy)
    adapt_tail_history_path = Path(args.adapt_tail_history)

    vqe_fixed = normalize_fixed_raw_df(load_json_dataframe(vqe_fixed_path))
    vqe_exact = normalize_exact_raw_df(load_json_dataframe(vqe_exact_path))
    adapt_energy = pd.read_csv(adapt_energy_path)
    adapt_history = pd.read_csv(adapt_history_path)

    adapt_tail_override_labels: list[str] = []
    if adapt_tail_energy_path.exists():
        adapt_tail_energy = pd.read_csv(adapt_tail_energy_path)
        adapt_tail_override_labels = sorted(
            adapt_tail_energy["bond_length"].map(canonical_bond_label).unique().tolist()
        )
        adapt_energy = replace_bond_rows(adapt_energy, adapt_tail_energy)
    if adapt_tail_history_path.exists():
        adapt_tail_history = pd.read_csv(adapt_tail_history_path)
        adapt_history = replace_bond_rows(adapt_history, adapt_tail_history)

    joined, vqe_filtered, adapt_filtered, exact_check, vqe_exact = build_joined_table(
        vqe_fixed, vqe_exact, adapt_energy, target_labels
    )
    adapt_history, adapt_iteration_summary = build_adapt_iteration_summary(adapt_history, target_labels)
    method_summary = build_method_summary(joined)
    paired_summary = build_paired_summary(joined)

    generate_plots(joined, exact_check, adapt_history, figures_dir)

    save_csv(vqe_filtered, output_dir / "vqe_filtered_energy_comparison.csv")
    save_csv(adapt_filtered, output_dir / "adapt_filtered_energy_comparison.csv")
    save_csv(vqe_exact, output_dir / "shared_exact_reference_from_vqe.csv")
    save_csv(joined, output_dir / "joined_energy_resource_comparison.csv")
    save_csv(
        joined[
            [
                "bond_label",
                "bond_length_nominal",
                "energy_difference_reported_vqe",
                "energy_difference_reported_adapt",
            ]
        ].rename(
            columns={
                "bond_length_nominal": "bond_length",
                "energy_difference_reported_vqe": "energy_difference_vqe",
                "energy_difference_reported_adapt": "energy_difference_adapt",
            }
        ),
        output_dir / "reported_energy_difference_vs_bond.csv",
    )
    save_csv(exact_check, output_dir / "exact_reference_alignment_check.csv")
    save_csv(
        joined[
            [
                "bond_label",
                "bond_length_nominal",
                "optimizer_evals_vqe",
                "total_energy_vqe",
                "absolute_error_reported_vqe",
                "runtime_seconds_vqe",
            ]
        ].rename(
            columns={
                "bond_length_nominal": "bond_length",
                "optimizer_evals_vqe": "optimizer_evals",
                "total_energy_vqe": "total_energy",
                "absolute_error_reported_vqe": "absolute_error",
                "runtime_seconds_vqe": "runtime_seconds",
            }
        ),
        output_dir / "vqe_energy_vs_optimizer_evals.csv",
    )
    save_csv(method_summary, output_dir / "method_summary.csv")
    save_csv(paired_summary, output_dir / "paired_metric_summary.csv")
    save_csv(adapt_history, output_dir / "adapt_iteration_history_filtered.csv")
    save_csv(adapt_iteration_summary, output_dir / "adapt_iteration_summary.csv")

    metadata = {
        "bond_labels": target_labels,
        "chemical_accuracy_hartree": CHEMICAL_ACCURACY_HARTREE,
        "sources": {
            "vqe_fixed": str(vqe_fixed_path),
            "vqe_exact": str(vqe_exact_path),
            "adapt_energy": str(adapt_energy_path),
            "adapt_history": str(adapt_history_path),
            "adapt_tail_energy_override": str(adapt_tail_energy_path),
            "adapt_tail_history_override": str(adapt_tail_history_path),
        },
        "adapt_tail_override_bond_labels": adapt_tail_override_labels,
    }
    (output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    write_report(
        output_dir,
        joined,
        method_summary,
        paired_summary,
        exact_check,
        adapt_iteration_summary,
        adapt_tail_override_labels,
    )
    print(f"Wrote analysis outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
