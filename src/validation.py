"""
Hyperparameter validation for the Risk-Aware MiniGrid project.

Validation is performed on the stochastic environment because that is the more
difficult and more informative setting.

The validation criterion is greedy evaluation average return after training.
Success rate, failure rate and episode length are kept as diagnostic metrics.
"""

from __future__ import annotations

from itertools import product
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from environment import RiskAwareMiniGridEnv, EnvConfig
from experiments import run_single_algorithm, policy_similarity
from algorithms import value_iteration
from evaluation import evaluate_policy_greedy


def _candidate_grid(
    algorithms: List[str],
    alphas: List[float],
    eps_ends: List[float],
    lambdas: List[float],
    gamma: float,
) -> List[Dict[str, float | str]]:
    candidates = []
    for algorithm in algorithms:
        if algorithm == "SARSA(lambda)":
            for alpha, eps_end, lambda_ in product(alphas, eps_ends, lambdas):
                candidates.append({
                    "algorithm": algorithm,
                    "alpha": float(alpha),
                    "eps_end": float(eps_end),
                    "lambda": float(lambda_),
                    "gamma": float(gamma),
                })
        else:
            for alpha, eps_end in product(alphas, eps_ends):
                candidates.append({
                    "algorithm": algorithm,
                    "alpha": float(alpha),
                    "eps_end": float(eps_end),
                    "lambda": np.nan,
                    "gamma": float(gamma),
                })
    return candidates


def run_hyperparameter_validation(
    validation_episodes: int = 3000,
    validation_seeds: List[int] | None = None,
    eval_episodes: int = 200,
    alphas: List[float] | None = None,
    eps_ends: List[float] | None = None,
    lambdas: List[float] | None = None,
    gamma: float = 0.95,
    eps_start: float = 1.0,
    eval_seed_offset: int = 30000,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run hyperparameter validation and select the best configuration per algorithm.

    Returns:
        raw validation table, aggregated summary, best configurations table.
    """
    validation_seeds = validation_seeds or [0, 1, 2]
    alphas = alphas or [0.05, 0.1, 0.2]
    eps_ends = eps_ends or [0.01, 0.05, 0.1]
    lambdas = lambdas or [0.0, 0.3, 0.7, 0.9]
    algorithms = ["SARSA", "Q-Learning", "SARSA(lambda)"]

    config = EnvConfig(stochastic=True, gamma=gamma)
    vi_env = RiskAwareMiniGridEnv(config=config, seed=123)
    _, vi_policy, _ = value_iteration(vi_env, gamma=gamma)

    rows = []
    candidates = _candidate_grid(algorithms, alphas, eps_ends, lambdas, gamma)

    for cfg_id, cfg in enumerate(candidates):
        algorithm = str(cfg["algorithm"])
        for seed in validation_seeds:
            train_env = RiskAwareMiniGridEnv(config=config, seed=seed)
            _, policy, _ = run_single_algorithm(
                algorithm,
                train_env,
                n_episodes=validation_episodes,
                alpha=float(cfg["alpha"]),
                gamma=float(cfg["gamma"]),
                seed=seed,
                lambda_=float(cfg["lambda"]) if algorithm == "SARSA(lambda)" else None,
                eps_start=eps_start,
                eps_end=float(cfg["eps_end"]),
            )

            eval_env = RiskAwareMiniGridEnv(config=config, seed=eval_seed_offset + seed)
            eval_metrics = evaluate_policy_greedy(
                eval_env,
                policy,
                n_eval_episodes=eval_episodes,
                seed=eval_seed_offset + 1000 * (cfg_id + 1) + seed,
                gamma=float(cfg["gamma"]),
            )

            row = {
                "candidate_id": cfg_id,
                "algorithm": algorithm,
                "seed": seed,
                "alpha": float(cfg["alpha"]),
                "eps_start": eps_start,
                "eps_end": float(cfg["eps_end"]),
                "lambda": float(cfg["lambda"]) if algorithm == "SARSA(lambda)" else np.nan,
                "gamma": float(cfg["gamma"]),
                "validation_episodes": validation_episodes,
                "policy_similarity_to_vi": policy_similarity(eval_env, policy, vi_policy),
            }
            row.update(eval_metrics)
            rows.append(row)

    raw = pd.DataFrame(rows)

    group_cols = ["candidate_id", "algorithm", "alpha", "eps_end", "lambda", "gamma", "validation_episodes"]
    metric_cols = [
        "eval_avg_return",
        "eval_avg_discounted_return",
        "eval_success_rate",
        "eval_failure_rate",
        "eval_truncation_rate",
        "eval_episode_length",
        "policy_similarity_to_vi",
    ]

    summary_rows = []
    for keys, g in raw.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["n_validation_seeds"] = int(g["seed"].nunique())
        for m in metric_cols:
            row[f"{m}_mean"] = float(g[m].mean())
            row[f"{m}_std"] = float(g[m].std(ddof=1)) if len(g) > 1 else 0.0
        # Primary validation criterion: mean greedy evaluation return.
        row["validation_score"] = row["eval_avg_return_mean"]
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values(["algorithm", "validation_score"], ascending=[True, False])

    best_rows = []
    for algorithm, g in summary.groupby("algorithm"):
        best = g.sort_values(
            ["validation_score", "eval_success_rate_mean", "eval_failure_rate_mean", "eval_episode_length_mean"],
            ascending=[False, False, True, True],
        ).iloc[0]
        best_rows.append(best.to_dict())

    best = pd.DataFrame(best_rows)
    best["config_source"] = "validation_selected"

    return raw, summary, best


def best_configs_to_dict(best: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Convert best configuration table to a dictionary used by final evaluation."""
    configs = {}
    for _, row in best.iterrows():
        algorithm = str(row["algorithm"])
        configs[algorithm] = {
            "alpha": float(row["alpha"]),
            "eps_end": float(row["eps_end"]),
            "gamma": float(row["gamma"]),
        }
        if algorithm == "SARSA(lambda)":
            configs[algorithm]["lambda"] = float(row["lambda"])
    return configs
