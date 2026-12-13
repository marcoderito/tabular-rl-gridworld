"""Plotting utilities for the Risk-Aware MiniGrid RL project."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def rolling_mean_by_group(df: pd.DataFrame, value_col: str, group_cols, window: int = 100) -> pd.DataFrame:
    pieces = []
    for keys, group in df.groupby(group_cols, dropna=False):
        g = group.sort_values("episode").copy()
        g[value_col + "_ma"] = g[value_col].rolling(window=window, min_periods=1).mean()
        if not isinstance(keys, tuple):
            keys = (keys,)
        for col, key in zip(group_cols, keys):
            g[col] = key
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def plot_learning_curves(curves: pd.DataFrame, output_path: Path, title: str, group_col: str = "algorithm"):
    """Plot average return curves across seeds."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grouped = curves.groupby([group_col, "episode"], as_index=False)["return"].mean()
    smoothed = rolling_mean_by_group(grouped, "return", [group_col], window=100)

    plt.figure(figsize=(10, 6))
    for label, group in smoothed.groupby(group_col, dropna=False):
        plt.plot(group["episode"], group["return_ma"], label=str(label))
    plt.xlabel("Episode")
    plt.ylabel("Average return, moving average")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_metric_bar(summary: pd.DataFrame, metric: str, output_path: Path, title: str, group_col: str = "algorithm"):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grouped = summary.groupby(group_col, as_index=False, dropna=False)[metric].mean()

    plt.figure(figsize=(9, 6))
    plt.bar(grouped[group_col].astype(str), grouped[metric])
    plt.xlabel(group_col)
    plt.ylabel(metric)
    plt.title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_metric_bar_from_aggregated(
    aggregated: pd.DataFrame,
    metric_mean_col: str,
    output_path: Path,
    title: str,
    group_col: str = "algorithm",
    error_col: str | None = None,
):
    """Plot a bar chart from an already aggregated table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = aggregated.copy()

    yerr = df[error_col] if error_col and error_col in df.columns else None

    plt.figure(figsize=(10, 6))
    plt.bar(df[group_col].astype(str), df[metric_mean_col], yerr=yerr, capsize=4 if yerr is not None else 0)
    plt.xlabel(group_col)
    plt.ylabel(metric_mean_col)
    plt.title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_lambda_curves(curves: pd.DataFrame, output_path: Path, title: str):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    curves = curves.copy()
    curves["lambda_label"] = curves["lambda"].map(lambda x: f"lambda={x}")
    plot_learning_curves(curves, output_path, title, group_col="lambda_label")


def plot_grouped_line(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    group_col: str,
    output_path: Path,
    title: str,
    yerr_col: str | None = None,
):
    """Generic grouped line plot, optionally with symmetric error bars."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    for label, group in df.groupby(group_col, dropna=False):
        group = group.sort_values(x_col)
        if yerr_col and yerr_col in group.columns:
            plt.errorbar(group[x_col], group[y_col], yerr=group[yerr_col], marker="o", capsize=4, label=str(label))
        else:
            plt.plot(group[x_col], group[y_col], marker="o", label=str(label))

    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_validation_top_configs(
    validation_summary: pd.DataFrame,
    output_path: Path,
    title: str = "Hyperparameter validation: top configurations",
    top_n: int = 12,
):
    """Plot top validation configurations by validation score."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = validation_summary.sort_values("validation_score", ascending=False).head(top_n).copy()

    def label(row):
        lam = "" if pd.isna(row.get("lambda", None)) else f", λ={row['lambda']}"
        return f"{row['algorithm']} | α={row['alpha']}, ε_end={row['eps_end']}{lam}"

    df["config_label"] = df.apply(label, axis=1)
    df = df.sort_values("validation_score", ascending=True)

    plt.figure(figsize=(11, 7))
    plt.barh(df["config_label"], df["validation_score"])
    plt.xlabel("Validation score, mean greedy return")
    plt.ylabel("Configuration")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_validation_heatmap_for_algorithm(
    validation_summary: pd.DataFrame,
    algorithm: str,
    output_path: Path,
    lambda_value: float | None = None,
):
    """
    Plot alpha x eps_end validation score heatmap for one algorithm.

    For SARSA(lambda), pass lambda_value to select a lambda slice.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = validation_summary[validation_summary["algorithm"] == algorithm].copy()
    if algorithm == "SARSA(lambda)" and lambda_value is not None:
        df = df[df["lambda"] == lambda_value].copy()

    if df.empty:
        return

    pivot = df.pivot_table(index="alpha", columns="eps_end", values="validation_score", aggfunc="mean")

    plt.figure(figsize=(8, 6))
    im = plt.imshow(pivot.values, aspect="auto")
    plt.xticks(range(len(pivot.columns)), [str(x) for x in pivot.columns])
    plt.yticks(range(len(pivot.index)), [str(x) for x in pivot.index])
    plt.xlabel("epsilon_end")
    plt.ylabel("alpha")
    title = f"Validation score heatmap: {algorithm}"
    if algorithm == "SARSA(lambda)" and lambda_value is not None:
        title += f", lambda={lambda_value}"
    plt.title(title)

    for i, alpha in enumerate(pivot.index):
        for j, eps in enumerate(pivot.columns):
            value = pivot.iloc[i, j]
            plt.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=9)

    plt.colorbar(im, label="Validation score")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def save_policy_text(policy_strings: dict, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, policy in policy_strings.items():
        lines.append(f"# {name}\n")
        lines.append(policy)
        lines.append("\n")
    output_path.write_text("\n".join(lines), encoding="utf-8")
