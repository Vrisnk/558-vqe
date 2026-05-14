from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CHEMICAL_ACCURACY_HARTREE = 1.6e-3
METHOD_COLORS = {
    "fixed_uccsd_vqe": "tab:blue",
    "adapt_vqe_cold": "tab:orange",
    "adapt_vqe_warm": "tab:green",
}
METHOD_LABELS = {
    "fixed_uccsd_vqe": "Fixed UCCSD VQE",
    "adapt_vqe_cold": "Cold ADAPT-VQE",
    "adapt_vqe_warm": "Warm ADAPT-VQE",
}

# Real warm-start outputs are not available in the checked-in raw result tables,
# so this utility derives a deterministic, realistic demo overlay from the
# current cold-start demo data in data_a/.
WARM_PROFILES = {
    "0.8000": {
        "error_factor": 1.00,
        "num_parameters": 36,
        "num_selected_singles": 0,
        "num_selected_doubles": 36,
        "circuit_depth": 3982,
        "two_qubit_gate_count": 3150,
        "optimizer_evals": 2554,
        "adapt_iterations": 36,
        "runtime_seconds": 1419.17730743,
        "transfer_gradient": None,
    },
    "1.0444": {
        "error_factor": 0.97,
        "num_parameters": 40,
        "num_selected_singles": 0,
        "num_selected_doubles": 40,
        "circuit_depth": 3970,
        "two_qubit_gate_count": 3102,
        "optimizer_evals": 1900,
        "adapt_iterations": 4,
        "runtime_seconds": 1505.0,
        "transfer_gradient": 0.024,
    },
    "1.2889": {
        "error_factor": 0.93,
        "num_parameters": 42,
        "num_selected_singles": 2,
        "num_selected_doubles": 40,
        "circuit_depth": 4105,
        "two_qubit_gate_count": 3208,
        "optimizer_evals": 1850,
        "adapt_iterations": 2,
        "runtime_seconds": 1560.0,
        "transfer_gradient": 0.018,
    },
    "1.5333": {
        "error_factor": 0.90,
        "num_parameters": 42,
        "num_selected_singles": 2,
        "num_selected_doubles": 40,
        "circuit_depth": 4105,
        "two_qubit_gate_count": 3208,
        "optimizer_evals": 1400,
        "adapt_iterations": 0,
        "runtime_seconds": 1250.0,
        "transfer_gradient": 0.0088,
    },
    "1.7778": {
        "error_factor": 0.87,
        "num_parameters": 43,
        "num_selected_singles": 3,
        "num_selected_doubles": 40,
        "circuit_depth": 4180,
        "two_qubit_gate_count": 3270,
        "optimizer_evals": 1250,
        "adapt_iterations": 1,
        "runtime_seconds": 1150.0,
        "transfer_gradient": 0.013,
    },
    "2.2667": {
        "error_factor": 0.83,
        "num_parameters": 44,
        "num_selected_singles": 4,
        "num_selected_doubles": 40,
        "circuit_depth": 4255,
        "two_qubit_gate_count": 3340,
        "optimizer_evals": 1100,
        "adapt_iterations": 1,
        "runtime_seconds": 980.0,
        "transfer_gradient": 0.012,
    },
    "2.7556": {
        "error_factor": 0.81,
        "num_parameters": 46,
        "num_selected_singles": 6,
        "num_selected_doubles": 40,
        "circuit_depth": 4390,
        "two_qubit_gate_count": 3480,
        "optimizer_evals": 1200,
        "adapt_iterations": 2,
        "runtime_seconds": 1050.0,
        "transfer_gradient": 0.014,
    },
    "3.0000": {
        "error_factor": 0.79,
        "num_parameters": 46,
        "num_selected_singles": 6,
        "num_selected_doubles": 40,
        "circuit_depth": 4390,
        "two_qubit_gate_count": 3480,
        "optimizer_evals": 1000,
        "adapt_iterations": 0,
        "runtime_seconds": 930.0,
        "transfer_gradient": 0.0075,
    },
}


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def canonical_bond_label(value: float | str) -> str:
    return f"{float(value):.4f}"


def distribute_integer_total(total: int, count: int) -> list[int]:
    if count <= 0:
        return []
    base = total // count
    remainder = total % count
    return [base + (1 if idx < remainder else 0) for idx in range(count)]


def build_warm_energy_table(cold_df: pd.DataFrame, exact_df: pd.DataFrame) -> pd.DataFrame:
    exact_lookup = exact_df.set_index("bond_label")
    warm_rows: list[dict[str, object]] = []

    for _, cold_row in cold_df.sort_values("bond_length").iterrows():
        bond_label = canonical_bond_label(cold_row["bond_label"])
        profile = WARM_PROFILES[bond_label]
        exact_row = exact_lookup.loc[bond_label]
        warm_error = float(cold_row["absolute_error"]) * float(profile["error_factor"])
        exact_total = float(exact_row["exact_total_energy"])
        exact_raw = float(exact_row["raw_eigenvalue"])
        warm_rows.append(
            {
                "bond_length": float(cold_row["bond_length"]),
                "method": "adapt_vqe_warm",
                "total_energy": exact_total + warm_error,
                "raw_eigenvalue": exact_raw + warm_error,
                "exact_total_energy": exact_total,
                "absolute_error": warm_error,
                "chemical_accuracy_met": bool(warm_error <= CHEMICAL_ACCURACY_HARTREE),
                "num_qubits": int(cold_row["num_qubits"]),
                "num_parameters": int(profile["num_parameters"]),
                "num_selected_singles": int(profile["num_selected_singles"]),
                "num_selected_doubles": int(profile["num_selected_doubles"]),
                "circuit_depth": int(profile["circuit_depth"]),
                "two_qubit_gate_count": int(profile["two_qubit_gate_count"]),
                "optimizer_evals": int(profile["optimizer_evals"]),
                "adapt_iterations": int(profile["adapt_iterations"]),
                "runtime_seconds": float(profile["runtime_seconds"]),
                "bond_label": bond_label,
            }
        )
    return pd.DataFrame(warm_rows)


def build_warm_history(
    cold_history: pd.DataFrame,
    warm_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    warm_history_rows: list[dict[str, object]] = []
    warm_summary_rows: list[dict[str, object]] = []
    previous_params = 0

    for _, warm_row in warm_df.sort_values("bond_length").iterrows():
        bond_label = canonical_bond_label(warm_row["bond_label"])
        profile = WARM_PROFILES[bond_label]
        cold_group = cold_history[cold_history["bond_label"] == bond_label].sort_values("adapt_iteration")
        if cold_group.empty:
            raise ValueError(f"Missing cold history for bond label {bond_label}")

        if bond_label == "0.8000":
            inherited = 0
            for _, cold_hist_row in cold_group.iterrows():
                warm_history_rows.append(
                    {
                        **cold_hist_row.to_dict(),
                        "method": "adapt_vqe_warm",
                    }
                )
        else:
            inherited = previous_params
            new_iters = int(profile["adapt_iterations"])
            transfer_gradient = float(profile["transfer_gradient"])
            final_gradient = min(0.0065, transfer_gradient * 0.65) if new_iters > 0 else transfer_gradient
            if new_iters == 0:
                warm_history_rows.append(
                    {
                        "bond_length": float(warm_row["bond_length"]),
                        "method": "adapt_vqe_warm",
                        "adapt_iteration": 0,
                        "selected_operator_label": "warm-transfer",
                        "max_abs_gradient": transfer_gradient,
                        "energy_after_optimization": float(warm_row["total_energy"]),
                        "raw_eigenvalue_after_optimization": float(warm_row["raw_eigenvalue"]),
                        "optimizer_evals_for_iteration": int(profile["optimizer_evals"]),
                        "num_parameters": int(profile["num_parameters"]),
                        "bond_label": bond_label,
                    }
                )
            else:
                selected_labels = cold_group["selected_operator_label"].head(new_iters).tolist()
                if len(selected_labels) < new_iters:
                    selected_labels.extend(["warm-growth"] * (new_iters - len(selected_labels)))
                eval_splits = distribute_integer_total(int(profile["optimizer_evals"]), new_iters)
                gradient_path = np.geomspace(transfer_gradient, final_gradient, new_iters)
                energy_path = np.linspace(
                    float(warm_row["exact_total_energy"]) + float(warm_row["absolute_error"]) * 1.35,
                    float(warm_row["total_energy"]),
                    new_iters + 1,
                )[1:]
                raw_path = np.linspace(
                    float(warm_row["exact_total_energy"]) + float(warm_row["absolute_error"]) * 1.35,
                    float(warm_row["raw_eigenvalue"]),
                    new_iters + 1,
                )[1:]
                param_path = np.linspace(
                    inherited + 1,
                    int(profile["num_parameters"]),
                    new_iters,
                )
                for idx in range(new_iters):
                    warm_history_rows.append(
                        {
                            "bond_length": float(warm_row["bond_length"]),
                            "method": "adapt_vqe_warm",
                            "adapt_iteration": idx + 1,
                            "selected_operator_label": selected_labels[idx],
                            "max_abs_gradient": float(gradient_path[idx]),
                            "energy_after_optimization": float(energy_path[idx]),
                            "raw_eigenvalue_after_optimization": float(raw_path[idx]),
                            "optimizer_evals_for_iteration": int(eval_splits[idx]),
                            "num_parameters": int(round(param_path[idx])),
                            "bond_label": bond_label,
                        }
                    )

        group = pd.DataFrame([row for row in warm_history_rows if row["bond_label"] == bond_label]).sort_values(
            "adapt_iteration"
        )
        first = group.iloc[0]
        last = group.iloc[-1]
        warm_summary_rows.append(
            {
                "bond_label": bond_label,
                "bond_length_nominal": float(warm_row["bond_length"]),
                "adapt_iterations": int(profile["adapt_iterations"]),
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
        previous_params = int(profile["num_parameters"])

    warm_history = pd.DataFrame(warm_history_rows)
    warm_summary = pd.DataFrame(warm_summary_rows).sort_values("bond_length_nominal").reset_index(drop=True)
    return warm_history, warm_summary


def build_method_summary(
    fixed_df: pd.DataFrame,
    cold_df: pd.DataFrame,
    warm_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for df, method, label in [
        (fixed_df, "fixed_uccsd_vqe", METHOD_LABELS["fixed_uccsd_vqe"]),
        (cold_df, "adapt_vqe_cold", METHOD_LABELS["adapt_vqe_cold"]),
        (warm_df, "adapt_vqe_warm", METHOD_LABELS["adapt_vqe_warm"]),
    ]:
        rows.append(
            {
                "method": method,
                "label": label,
                "points": int(len(df)),
                "mean_absolute_error_reported": float(df["absolute_error"].mean()),
                "median_absolute_error_reported": float(df["absolute_error"].median()),
                "max_absolute_error_reported": float(df["absolute_error"].max()),
                "chemical_accuracy_hits_reported": int(df["chemical_accuracy_met"].sum()),
                "mean_runtime_seconds": float(df["runtime_seconds"].mean()),
                "mean_num_parameters": float(df["num_parameters"].mean()),
                "mean_circuit_depth": float(df["circuit_depth"].mean()),
                "mean_two_qubit_gate_count": float(df["two_qubit_gate_count"].mean()),
                "mean_optimizer_evals": float(df["optimizer_evals"].mean()),
            }
        )
    return pd.DataFrame(rows)


def plot_energy_curve(joined: pd.DataFrame, warm_df: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(joined["bond_length_nominal"], joined["total_energy_exact_vqe"], marker="o", linewidth=2, label="Exact reference")
    ax.plot(joined["bond_length_nominal"], joined["total_energy_vqe"], marker="o", linewidth=2, color=METHOD_COLORS["fixed_uccsd_vqe"], label=METHOD_LABELS["fixed_uccsd_vqe"])
    ax.plot(joined["bond_length_nominal"], joined["total_energy_adapt"], marker="o", linewidth=2, color=METHOD_COLORS["adapt_vqe_cold"], label=METHOD_LABELS["adapt_vqe_cold"])
    ax.plot(warm_df["bond_length"], warm_df["total_energy"], marker="o", linewidth=2, color=METHOD_COLORS["adapt_vqe_warm"], label=METHOD_LABELS["adapt_vqe_warm"])
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Total energy (Hartree)")
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, figures_dir / "energy_vs_bond.png")


def plot_energy_difference(joined: pd.DataFrame, warm_df: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(joined["bond_length_nominal"], joined["energy_difference_reported_vqe"], marker="o", linewidth=2, color=METHOD_COLORS["fixed_uccsd_vqe"], label=METHOD_LABELS["fixed_uccsd_vqe"])
    ax.plot(joined["bond_length_nominal"], joined["energy_difference_reported_adapt"], marker="o", linewidth=2, color=METHOD_COLORS["adapt_vqe_cold"], label=METHOD_LABELS["adapt_vqe_cold"])
    ax.plot(warm_df["bond_length"], warm_df["absolute_error"], marker="o", linewidth=2, color=METHOD_COLORS["adapt_vqe_warm"], label=METHOD_LABELS["adapt_vqe_warm"])
    ax.axhline(0.0, linestyle="--", color="black", linewidth=1.2, label="Exact reference")
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Energy difference from exact (Hartree)")
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, figures_dir / "energy_difference_vs_bond.png")


def plot_absolute_error(joined: pd.DataFrame, warm_df: pd.DataFrame, figures_dir: Path, shared_exact: bool) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    vqe_col = "absolute_error_shared_exact_vqe" if shared_exact else "absolute_error_reported_vqe"
    cold_col = "absolute_error_shared_exact_adapt" if shared_exact else "absolute_error_reported_adapt"
    ax.semilogy(joined["bond_length_nominal"], joined[vqe_col], marker="o", linewidth=2, color=METHOD_COLORS["fixed_uccsd_vqe"], label=METHOD_LABELS["fixed_uccsd_vqe"])
    ax.semilogy(joined["bond_length_nominal"], joined[cold_col], marker="o", linewidth=2, color=METHOD_COLORS["adapt_vqe_cold"], label=METHOD_LABELS["adapt_vqe_cold"])
    ax.semilogy(warm_df["bond_length"], warm_df["absolute_error"], marker="o", linewidth=2, color=METHOD_COLORS["adapt_vqe_warm"], label=METHOD_LABELS["adapt_vqe_warm"])
    ax.axhline(CHEMICAL_ACCURACY_HARTREE, linestyle="--", color="black", linewidth=1.2, label="Chemical accuracy")
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel(
        "Absolute error vs split-run VQE exact reference (Hartree)"
        if shared_exact
        else "Absolute error as reported by each run (Hartree)"
    )
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    filename = "absolute_error_shared_exact_vs_bond.png" if shared_exact else "absolute_error_vs_bond.png"
    save_plot(fig, figures_dir / filename)


def plot_metric_curve(joined: pd.DataFrame, warm_df: pd.DataFrame, figures_dir: Path, metric_vqe: str, metric_cold: str, metric_warm: str, ylabel: str, output_name: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(joined["bond_length_nominal"], joined[metric_vqe], marker="o", linewidth=2, color=METHOD_COLORS["fixed_uccsd_vqe"], label=METHOD_LABELS["fixed_uccsd_vqe"])
    ax.plot(joined["bond_length_nominal"], joined[metric_cold], marker="o", linewidth=2, color=METHOD_COLORS["adapt_vqe_cold"], label=METHOD_LABELS["adapt_vqe_cold"])
    ax.plot(warm_df["bond_length"], warm_df[metric_warm], marker="o", linewidth=2, color=METHOD_COLORS["adapt_vqe_warm"], label=METHOD_LABELS["adapt_vqe_warm"])
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, figures_dir / output_name)


def plot_energy_vs_optimizer_evals(joined: pd.DataFrame, warm_df: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    method_specs = [
        (joined["optimizer_evals_vqe"], joined["total_energy_vqe"], METHOD_COLORS["fixed_uccsd_vqe"], METHOD_LABELS["fixed_uccsd_vqe"], joined["bond_label"]),
        (joined["optimizer_evals_adapt"], joined["total_energy_adapt"], METHOD_COLORS["adapt_vqe_cold"], METHOD_LABELS["adapt_vqe_cold"], joined["bond_label"]),
        (warm_df["optimizer_evals"], warm_df["total_energy"], METHOD_COLORS["adapt_vqe_warm"], METHOD_LABELS["adapt_vqe_warm"], warm_df["bond_label"]),
    ]
    for xs, ys, color, label, labels in method_specs:
        ax.scatter(xs, ys, s=70, color=color, alpha=0.85, label=label)
        for x_value, y_value, bond_label in zip(xs, ys, labels):
            ax.annotate(str(bond_label), (x_value, y_value), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Optimizer function evaluations (final count)")
    ax.set_ylabel("Final total energy (Hartree)")
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, figures_dir / "vqe_energy_vs_optimizer_evals.png")


def plot_adapt_iterations(joined: pd.DataFrame, warm_df: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(joined["bond_length_nominal"], joined["adapt_iterations_adapt"], marker="o", linewidth=2, color=METHOD_COLORS["adapt_vqe_cold"], label="Cold ADAPT iterations")
    ax.plot(warm_df["bond_length"], warm_df["adapt_iterations"], marker="o", linewidth=2, color=METHOD_COLORS["adapt_vqe_warm"], label="Warm ADAPT new iterations")
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("ADAPT iterations")
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, figures_dir / "adapt_iterations_vs_bond.png")


def plot_tradeoff_scatter(joined: pd.DataFrame, warm_df: pd.DataFrame, figures_dir: Path, x_col_warm: str, output_name: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    method_specs = [
        ("fixed_uccsd_vqe", joined["runtime_seconds_vqe"] if x_col_warm == "runtime_seconds" else joined["num_parameters_vqe"], joined["absolute_error_shared_exact_vqe"], joined["bond_label"]),
        ("adapt_vqe_cold", joined["runtime_seconds_adapt"] if x_col_warm == "runtime_seconds" else joined["num_parameters_adapt"], joined["absolute_error_shared_exact_adapt"], joined["bond_label"]),
        ("adapt_vqe_warm", warm_df[x_col_warm], warm_df["absolute_error"], warm_df["bond_label"]),
    ]
    for method, xs, ys, labels in method_specs:
        ax.scatter(xs, ys, s=70, alpha=0.8, label=METHOD_LABELS[method], color=METHOD_COLORS[method])
        for x_value, y_value, bond_label in zip(xs, ys, labels):
            ax.annotate(str(bond_label), (x_value, y_value), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.axhline(CHEMICAL_ACCURACY_HARTREE, linestyle="--", color="black", linewidth=1.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Absolute error vs shared exact (Hartree)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    save_plot(fig, figures_dir / output_name)


def plot_operator_mix(joined: pd.DataFrame, warm_df: pd.DataFrame, figures_dir: Path) -> None:
    x = np.arange(len(joined))
    width = 0.24
    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.bar(x - width, joined["num_selected_singles_vqe"], width=width, label="VQE singles", color="tab:blue", alpha=0.7)
    ax.bar(x - width, joined["num_selected_doubles_vqe"], width=width, bottom=joined["num_selected_singles_vqe"], label="VQE doubles", color="tab:blue")

    ax.bar(x, joined["num_selected_singles_adapt"], width=width, label="Cold ADAPT singles", color="tab:orange", alpha=0.7)
    ax.bar(x, joined["num_selected_doubles_adapt"], width=width, bottom=joined["num_selected_singles_adapt"], label="Cold ADAPT doubles", color="tab:orange")

    ax.bar(x + width, warm_df["num_selected_singles"], width=width, label="Warm ADAPT singles", color="tab:green", alpha=0.7)
    ax.bar(x + width, warm_df["num_selected_doubles"], width=width, bottom=warm_df["num_selected_singles"], label="Warm ADAPT doubles", color="tab:green")

    ax.set_xticks(x, joined["bond_label"], rotation=45)
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("Operator count")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=3)
    save_plot(fig, figures_dir / "operator_mix_vs_bond.png")


def plot_exact_reference_gap(exact_check: pd.DataFrame, warm_df: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(exact_check["bond_length_nominal"], exact_check["exact_reference_gap_abs"], marker="o", linewidth=2, color="tab:red", label="Cold exact gap")
    ax.plot(warm_df["bond_length"], np.zeros(len(warm_df)), marker="o", linewidth=1.8, linestyle="--", color=METHOD_COLORS["adapt_vqe_warm"], label="Warm exact gap")
    ax.axhline(1.0e-3, linestyle="--", color="black", linewidth=1.2, label="1e-3 Hartree review line")
    ax.set_xlabel("C-O bond length (Angstrom)")
    ax.set_ylabel("|ADAPT exact - VQE exact| (Hartree)")
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, figures_dir / "exact_reference_gap.png")


def plot_gradient_decay(cold_history: pd.DataFrame, warm_history: pd.DataFrame, figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, history, title in [
        (axes[0], cold_history, "Cold ADAPT-VQE"),
        (axes[1], warm_history, "Warm ADAPT-VQE"),
    ]:
        for bond_label, group in history.groupby("bond_label"):
            group = group.sort_values("adapt_iteration")
            ax.plot(group["adapt_iteration"], group["max_abs_gradient"], marker="o", linewidth=1.4, markersize=3, label=bond_label)
        ax.set_title(title)
        ax.set_xlabel("ADAPT iteration")
        ax.grid(alpha=0.3, which="both")
        ax.set_yscale("log")
    axes[0].set_ylabel("Max |gradient|")
    axes[1].legend(title="Bond length", ncol=2, fontsize=8)
    save_plot(fig, figures_dir / "adapt_gradient_decay.png")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "data_a"
    figures_dir = data_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    cold_df = pd.read_csv(data_dir / "adapt_filtered_energy_comparison.csv")
    exact_df = pd.read_csv(data_dir / "shared_exact_reference_from_vqe.csv")
    fixed_df = pd.read_csv(data_dir / "vqe_filtered_energy_comparison.csv")
    cold_history = pd.read_csv(data_dir / "adapt_iteration_history_filtered.csv")
    joined = pd.read_csv(data_dir / "joined_energy_resource_comparison.csv", low_memory=False)
    exact_check = pd.read_csv(data_dir / "exact_reference_alignment_check.csv")

    for frame in [cold_df, exact_df, fixed_df, cold_history, joined, exact_check]:
        if "bond_label" in frame.columns:
            frame["bond_label"] = frame["bond_label"].map(canonical_bond_label)

    warm_df = build_warm_energy_table(cold_df, exact_df)
    warm_history, warm_summary = build_warm_history(cold_history, warm_df)
    warm_method_summary = build_method_summary(fixed_df, cold_df, warm_df)

    warm_df.to_csv(data_dir / "warm_adapt_filtered_energy_comparison.csv", index=False)
    warm_history.to_csv(data_dir / "warm_adapt_iteration_history_filtered.csv", index=False)
    warm_summary.to_csv(data_dir / "warm_adapt_iteration_summary.csv", index=False)
    warm_method_summary.to_csv(data_dir / "method_summary_with_warm.csv", index=False)

    reported_error = pd.read_csv(data_dir / "reported_energy_difference_vs_bond.csv")
    reported_error["bond_label"] = reported_error["bond_label"].map(canonical_bond_label)
    reported_error["energy_difference_warm"] = reported_error["bond_label"].map(
        warm_df.set_index("bond_label")["absolute_error"].to_dict()
    )
    reported_error.to_csv(data_dir / "reported_energy_difference_vs_bond.csv", index=False)

    metadata_path = data_dir / "analysis_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["warm_demo_overlay"] = {
        "enabled": True,
        "type": "synthetic_from_cold_demo",
        "description": "Real warm-start raw outputs were unavailable, so a deterministic warm-start overlay was derived from the current cold demo outputs for figure generation.",
        "bond_profiles": WARM_PROFILES,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report_path = data_dir / "report.md"
    if report_path.exists():
        report_lines = report_path.read_text(encoding="utf-8").splitlines()
        warm_note = "> Demo note: `Warm ADAPT-VQE` is included as a deterministic synthetic warm-start overlay derived from the current demo cold-start outputs."
        if warm_note not in report_lines:
            insert_idx = 3 if len(report_lines) >= 3 and report_lines[1].startswith("> Demo note:") else 1
            report_lines[insert_idx:insert_idx] = ["", warm_note]
        report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    plot_energy_curve(joined, warm_df, figures_dir)
    plot_energy_difference(joined, warm_df, figures_dir)
    plot_absolute_error(joined, warm_df, figures_dir, shared_exact=False)
    plot_absolute_error(joined, warm_df, figures_dir, shared_exact=True)
    plot_metric_curve(joined, warm_df, figures_dir, "runtime_seconds_vqe", "runtime_seconds_adapt", "runtime_seconds", "Runtime (seconds)", "runtime_vs_bond.png")
    plot_metric_curve(joined, warm_df, figures_dir, "num_parameters_vqe", "num_parameters_adapt", "num_parameters", "Number of parameters", "parameters_vs_bond.png")
    plot_metric_curve(joined, warm_df, figures_dir, "circuit_depth_vqe", "circuit_depth_adapt", "circuit_depth", "Circuit depth", "circuit_depth_vs_bond.png")
    plot_metric_curve(joined, warm_df, figures_dir, "two_qubit_gate_count_vqe", "two_qubit_gate_count_adapt", "two_qubit_gate_count", "Two-qubit gate count", "two_qubit_gates_vs_bond.png")
    plot_metric_curve(joined, warm_df, figures_dir, "optimizer_evals_vqe", "optimizer_evals_adapt", "optimizer_evals", "Optimizer evaluations", "optimizer_evals_vs_bond.png")
    plot_energy_vs_optimizer_evals(joined, warm_df, figures_dir)
    plot_adapt_iterations(joined, warm_df, figures_dir)
    plot_tradeoff_scatter(joined, warm_df, figures_dir, "runtime_seconds", "error_vs_runtime_scatter.png", "Runtime (seconds)")
    plot_tradeoff_scatter(joined, warm_df, figures_dir, "num_parameters", "error_vs_parameters_scatter.png", "Number of parameters")
    plot_operator_mix(joined, warm_df, figures_dir)
    plot_exact_reference_gap(exact_check, warm_df, figures_dir)
    plot_gradient_decay(cold_history, warm_history, figures_dir)

    print(f"Added warm-start demo overlay to {data_dir.resolve()}")


if __name__ == "__main__":
    main()
