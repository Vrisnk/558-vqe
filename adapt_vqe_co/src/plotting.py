from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics import jaccard_distance, levenshtein_distance
from src.utils import CHEMICAL_ACCURACY_HARTREE


METHOD_LABELS = {
    "exact": "Exact",
    "fixed_uccsd_vqe": "Fixed UCCSD VQE",
    "adapt_vqe_cold": "Cold ADAPT-VQE",
    "adapt_vqe_warm": "Warm ADAPT-VQE",
}


def make_all_plots(processed_dir: str | Path, figures_dir: str | Path) -> None:
    processed = Path(processed_dir)
    figures = Path(figures_dir)
    figures.mkdir(parents=True, exist_ok=True)

    energy_df = pd.read_csv(processed / "energy_comparison.csv")
    operator_df = pd.read_csv(processed / "operator_sequences.csv")
    warm_df = pd.read_csv(processed / "warm_start_savings.csv")

    plot_pec_energy_comparison(energy_df, figures / "pec_energy_comparison.png")
    plot_energy_error(energy_df, figures / "energy_error_vs_bond_length.png")
    plot_num_parameters(energy_df, figures / "num_parameters_vs_bond_length.png")
    plot_circuit_depth(energy_df, figures / "circuit_depth_vs_bond_length.png")
    plot_adapt_iterations(energy_df, figures / "adapt_iterations_vs_bond_length.png")
    plot_operator_type_composition(operator_df, figures / "operator_type_composition_vs_bond_length.png")
    plot_warm_start_savings(warm_df, figures / "warm_start_savings.png")
    plot_operator_sequence_heatmap(operator_df, figures / "operator_sequence_heatmap.png")
    plot_warm_start_breakdown(operator_df, warm_df, figures / "warm_start_breakdown_vs_sequence_change.png")


def plot_pec_energy_comparison(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in ["exact", "fixed_uccsd_vqe", "adapt_vqe_cold", "adapt_vqe_warm"]:
        subset = df[df["method"] == method].sort_values("bond_length")
        if subset.empty:
            continue
        ax.plot(subset["bond_length"], subset["total_energy"], marker="o", label=METHOD_LABELS[method])
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Total energy (Hartree)")
    _maybe_add_legend(ax)
    ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_energy_error(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in ["fixed_uccsd_vqe", "adapt_vqe_cold", "adapt_vqe_warm"]:
        subset = df[df["method"] == method].sort_values("bond_length")
        if subset.empty:
            continue
        ax.plot(subset["bond_length"], subset["absolute_error"], marker="o", label=METHOD_LABELS[method])
    ax.axhline(CHEMICAL_ACCURACY_HARTREE, color="black", linestyle="--", label="Chemical accuracy")
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Absolute energy error (Hartree)")
    _maybe_add_legend(ax)
    ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_num_parameters(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in ["fixed_uccsd_vqe", "adapt_vqe_cold", "adapt_vqe_warm"]:
        subset = df[df["method"] == method].sort_values("bond_length")
        if subset.empty:
            continue
        ax.plot(subset["bond_length"], subset["num_parameters"], marker="o", label=METHOD_LABELS[method])
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Number of parameters")
    _maybe_add_legend(ax)
    ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_circuit_depth(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in ["fixed_uccsd_vqe", "adapt_vqe_cold", "adapt_vqe_warm"]:
        subset = df[df["method"] == method].sort_values("bond_length")
        if subset.empty:
            continue
        ax.plot(subset["bond_length"], subset["circuit_depth"], marker="o", label=METHOD_LABELS[method])
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Circuit depth")
    _maybe_add_legend(ax)
    ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_adapt_iterations(df: pd.DataFrame, output_path: Path) -> None:
    subsets = [df[df["method"] == method].sort_values("bond_length") for method in ["adapt_vqe_cold", "adapt_vqe_warm"]]
    if all(subset.empty for subset in subsets):
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for method, subset in zip(["adapt_vqe_cold", "adapt_vqe_warm"], subsets):
        if subset.empty:
            continue
        ax.plot(subset["bond_length"], subset["adapt_iterations"], marker="o", label=METHOD_LABELS[method])
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("ADAPT iterations")
    _maybe_add_legend(ax)
    ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_operator_type_composition(df: pd.DataFrame, output_path: Path) -> None:
    cold = _operator_type_counts(df, "adapt_vqe_cold")
    warm = _operator_type_counts(df, "adapt_vqe_warm")
    bond_lengths = sorted(set(cold.keys()).union(set(warm.keys())))
    if not bond_lengths:
        return
    x = np.arange(len(bond_lengths))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 5))
    cold_single = [cold.get(r, {}).get("single", 0) for r in bond_lengths]
    cold_double = [cold.get(r, {}).get("double", 0) for r in bond_lengths]
    warm_single = [warm.get(r, {}).get("single", 0) for r in bond_lengths]
    warm_double = [warm.get(r, {}).get("double", 0) for r in bond_lengths]

    ax.bar(x - width / 2, cold_single, width=width, label="Cold singles")
    ax.bar(x - width / 2, cold_double, width=width, bottom=cold_single, label="Cold doubles")
    ax.bar(x + width / 2, warm_single, width=width, label="Warm singles")
    ax.bar(x + width / 2, warm_double, width=width, bottom=warm_single, label="Warm doubles")
    ax.set_xticks(x, [f"{bond:.2f}" for bond in bond_lengths], rotation=45)
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Selected operators")
    ax.legend(ncol=2)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, output_path)


def plot_warm_start_savings(df: pd.DataFrame, output_path: Path) -> None:
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df["bond_length"], df["iteration_savings"], marker="o", label="Iteration savings")
    ax.plot(df["bond_length"], df["optimizer_eval_savings"], marker="s", label="Optimizer eval savings")
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Savings")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_operator_sequence_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    cold = df[df["method"] == "adapt_vqe_cold"].copy()
    if cold.empty:
        return
    pivot = cold.pivot_table(
        index="operator_label",
        columns="bond_length",
        values="selection_order",
        aggfunc="min",
    )
    if pivot.empty:
        return
    pivot = pivot.sort_index()
    fig, ax = plt.subplots(figsize=(10, max(6, 0.25 * len(pivot.index))))
    image = ax.imshow(pivot.fillna(0).to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)), [f"{value:.2f}" for value in pivot.columns], rotation=45)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Operator label")
    fig.colorbar(image, ax=ax, label="Selection order")
    _save(fig, output_path)


def plot_warm_start_breakdown(operator_df: pd.DataFrame, warm_df: pd.DataFrame, output_path: Path) -> None:
    if warm_df.empty:
        return
    distances = _sequence_distance_from_operator_df(operator_df)
    merged = warm_df.merge(distances, on="bond_length", how="left")
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(merged["bond_length"], merged["num_new_operators"], marker="o", color="tab:blue", label="New operators after warm start")
    ax1.set_xlabel("C-O bond length (Angstrom)")
    ax1.set_ylabel("New operators", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(merged["bond_length"], merged["jaccard_distance"], marker="s", color="tab:red", label="Jaccard distance")
    ax2.set_ylabel("Sequence distance", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    _save(fig, output_path)


def _operator_type_counts(df: pd.DataFrame, method: str) -> dict[float, dict[str, int]]:
    subset = df[df["method"] == method]
    counts: dict[float, dict[str, int]] = {}
    for bond_length, group in subset.groupby("bond_length"):
        counts[float(bond_length)] = {
            "single": int((group["excitation_type"] == "single").sum()),
            "double": int((group["excitation_type"] == "double").sum()),
        }
    return counts


def _sequence_distance_from_operator_df(df: pd.DataFrame) -> pd.DataFrame:
    cold = df[df["method"] == "adapt_vqe_cold"].sort_values(["bond_length", "selection_order"])
    rows = []
    previous_labels = None
    for bond_length, group in cold.groupby("bond_length"):
        labels = group["operator_label"].tolist()
        if previous_labels is None:
            rows.append({"bond_length": bond_length, "jaccard_distance": 0.0, "edit_distance": 0})
        else:
            rows.append(
                {
                    "bond_length": bond_length,
                    "jaccard_distance": jaccard_distance(previous_labels, labels),
                    "edit_distance": levenshtein_distance(previous_labels, labels),
                }
            )
        previous_labels = labels
    return pd.DataFrame(rows)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _maybe_add_legend(ax: plt.Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles and labels:
        ax.legend()
