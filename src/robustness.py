"""
Robustness analysis for the Risk-Aware MiniGrid project.

This module uses the results of one complete run and recomputes aggregate
statistics using progressively larger numbers of random seeds.

The goal is not to treat the number of seeds as an algorithmic hyperparameter.
The goal is to show how stable the estimates become when more independent
random repetitions are included.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def summarize_seed_robustness(
    summary: pd.DataFrame,
    seed_counts: List[int] | None = None,
    setting: str = "stochastic",
) -> pd.DataFrame:
    """Compute metric estimates using first 1, 3, 5, ... seeds."""
    seed_counts = seed_counts or [1, 3, 5, 10]

    df = summary.copy()
    if "setting" in df.columns:
        df = df[df["setting"] == setting].copy()

    available_seeds = sorted(df["seed"].dropna().unique().tolist())
    max_seeds = len(available_seeds)
    seed_counts = [n for n in seed_counts if n <= max_seeds]

    metrics = [
        "avg_return_last",
        "success_rate_last",
        "failure_rate_last",
        "episode_length_last",
        "policy_similarity_to_vi",
    ]

    rows = []
    for n in seed_counts:
        selected = available_seeds[:n]
        subset = df[df["seed"].isin(selected)]
        for algorithm, g in subset.groupby("algorithm"):
            row = {
                "setting": setting,
                "algorithm": algorithm,
                "n_seeds_used": n,
                "selected_seeds": ",".join(map(str, selected)),
            }
            for metric in metrics:
                if metric in g.columns:
                    values = g[metric].astype(float)
                    row[f"{metric}_mean"] = float(values.mean())
                    row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                    row[f"{metric}_sem"] = float(values.sem(ddof=1)) if len(values) > 1 else 0.0
                    row[f"{metric}_ci95"] = float(1.96 * values.sem(ddof=1)) if len(values) > 1 else 0.0
            rows.append(row)

    return pd.DataFrame(rows)


def summarize_training_checkpoints(
    curves: pd.DataFrame,
    checkpoints: List[int] | None = None,
    window: int = 500,
) -> pd.DataFrame:
    """
    Summarize training behavior at selected episode checkpoints.

    For each checkpoint, the metric is averaged over the preceding window.
    """
    checkpoints = checkpoints or [1000, 3000, 5000, 10000]
    if curves.empty:
        return pd.DataFrame()

    max_episode = int(curves["episode"].max()) + 1
    checkpoints = [c for c in checkpoints if c <= max_episode]
    group_cols = [c for c in ["setting", "algorithm", "seed"] if c in curves.columns]

    rows = []
    for checkpoint in checkpoints:
        start = max(0, checkpoint - window)
        end = checkpoint - 1
        subset = curves[(curves["episode"] >= start) & (curves["episode"] <= end)].copy()
        if subset.empty:
            continue

        per_seed = subset.groupby(group_cols, as_index=False).agg(
            avg_return=("return", "mean"),
            success_rate=("success", "mean"),
            failure_rate=("failure", "mean"),
            episode_length=("length", "mean"),
        )

        aggregate_cols = [c for c in ["setting", "algorithm"] if c in per_seed.columns]
        for keys, g in per_seed.groupby(aggregate_cols):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = dict(zip(aggregate_cols, keys))
            row.update({
                "checkpoint_episode": checkpoint,
                "window": window,
                "n_seeds": int(g["seed"].nunique()) if "seed" in g.columns else np.nan,
                "avg_return_mean": float(g["avg_return"].mean()),
                "avg_return_std": float(g["avg_return"].std(ddof=1)) if len(g) > 1 else 0.0,
                "success_rate_mean": float(g["success_rate"].mean()),
                "failure_rate_mean": float(g["failure_rate"].mean()),
                "episode_length_mean": float(g["episode_length"].mean()),
            })
            rows.append(row)

    return pd.DataFrame(rows)
