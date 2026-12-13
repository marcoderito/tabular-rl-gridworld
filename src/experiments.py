"""
Experiment utilities for the Risk-Aware MiniGrid RL project.

This module keeps the core training experiments separate from evaluation,
validation and robustness analysis.

Main role:
- deterministic vs stochastic training histories;
- SARSA vs Q-Learning vs SARSA(lambda);
- lambda sensitivity;
- risk sensitivity.

Important methodological note:
The metrics produced here are late-training metrics. They are not pure greedy
test metrics, because training uses epsilon-greedy exploration. Pure greedy
evaluation is implemented in evaluation.py.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from environment import RiskAwareMiniGridEnv, EnvConfig
from algorithms import (
    value_iteration,
    train_sarsa,
    train_q_learning,
    train_sarsa_lambda,
    policy_to_grid,
)


def policy_similarity(env: RiskAwareMiniGridEnv, policy_a: np.ndarray, policy_b: np.ndarray) -> float:
    """Fraction of equal greedy actions over valid non-terminal states."""
    comparable = []
    for s in env.valid_states():
        pos = env.state_to_pos(s)
        if env.is_terminal(pos):
            continue
        comparable.append(int(policy_a[s]) == int(policy_b[s]))
    return float(np.mean(comparable)) if comparable else np.nan


def summarize_metrics(metrics: Dict[str, np.ndarray], last_n: int = 500) -> Dict[str, float]:
    """
    Summarize the last part of training.

    These are late-training metrics, not final greedy evaluation metrics.
    """
    last_n = max(1, min(last_n, len(metrics["returns"])))
    return {
        "avg_return_last": float(np.mean(metrics["returns"][-last_n:])),
        "std_return_last": float(np.std(metrics["returns"][-last_n:], ddof=1)) if last_n > 1 else 0.0,
        "success_rate_last": float(np.mean(metrics["successes"][-last_n:])),
        "failure_rate_last": float(np.mean(metrics["failures"][-last_n:])),
        "episode_length_last": float(np.mean(metrics["lengths"][-last_n:])),
        "avg_return_all": float(np.mean(metrics["returns"])),
        "success_rate_all": float(np.mean(metrics["successes"])),
        "failure_rate_all": float(np.mean(metrics["failures"])),
        "episode_length_all": float(np.mean(metrics["lengths"])),
    }


def run_single_algorithm(
    algorithm: str,
    env: RiskAwareMiniGridEnv,
    n_episodes: int,
    alpha: float,
    gamma: float,
    seed: int,
    lambda_: float | None = None,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
):
    """Train one algorithm and return Q, final greedy policy and training metrics."""
    if algorithm == "SARSA":
        return train_sarsa(
            env,
            n_episodes=n_episodes,
            alpha=alpha,
            gamma=gamma,
            eps_start=eps_start,
            eps_end=eps_end,
            seed=seed,
        )
    if algorithm == "Q-Learning":
        return train_q_learning(
            env,
            n_episodes=n_episodes,
            alpha=alpha,
            gamma=gamma,
            eps_start=eps_start,
            eps_end=eps_end,
            seed=seed,
        )
    if algorithm == "SARSA(lambda)":
        if lambda_ is None:
            raise ValueError("lambda_ must be provided for SARSA(lambda).")
        return train_sarsa_lambda(
            env,
            n_episodes=n_episodes,
            alpha=alpha,
            gamma=gamma,
            lambda_=lambda_,
            eps_start=eps_start,
            eps_end=eps_end,
            seed=seed,
        )
    raise ValueError(f"Unknown algorithm: {algorithm}")


def run_core_experiment(
    stochastic: bool,
    n_episodes: int = 3000,
    seeds: List[int] | None = None,
    alpha: float = 0.1,
    gamma: float = 0.95,
    lambda_: float = 0.7,
    cliff_reward: float = -50.0,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Run SARSA, Q-Learning and SARSA(lambda) across several seeds."""
    seeds = seeds or [0, 1, 2, 3, 4]

    config = EnvConfig(stochastic=stochastic, gamma=gamma, cliff_reward=cliff_reward)
    env = RiskAwareMiniGridEnv(config=config, seed=123)
    _, vi_policy, vi_iterations = value_iteration(env, gamma=gamma)

    algorithms = ["SARSA", "Q-Learning", "SARSA(lambda)"]
    summary_rows = []
    curve_rows = []
    policy_strings = {"Value Iteration": policy_to_grid(env, vi_policy)}

    setting = "stochastic" if stochastic else "deterministic"
    last_n = min(500, max(1, n_episodes // 2))

    for alg in algorithms:
        last_policy = None
        for seed in seeds:
            _, policy, metrics = run_single_algorithm(
                alg,
                env,
                n_episodes=n_episodes,
                alpha=alpha,
                gamma=gamma,
                seed=seed,
                lambda_=lambda_,
                eps_start=eps_start,
                eps_end=eps_end,
            )
            last_policy = policy

            summary = summarize_metrics(metrics, last_n=last_n)
            summary.update({
                "experiment": "core",
                "setting": setting,
                "algorithm": alg,
                "seed": seed,
                "alpha": alpha,
                "gamma": gamma,
                "eps_start": eps_start,
                "eps_end": eps_end,
                "lambda": lambda_ if alg == "SARSA(lambda)" else np.nan,
                "cliff_reward": cliff_reward,
                "n_episodes": n_episodes,
                "last_n": last_n,
                "value_iteration_iterations": vi_iterations,
                "policy_similarity_to_vi": policy_similarity(env, policy, vi_policy),
            })
            summary_rows.append(summary)

            for episode, value in enumerate(metrics["returns"]):
                curve_rows.append({
                    "experiment": "core",
                    "setting": setting,
                    "algorithm": alg,
                    "seed": seed,
                    "episode": episode,
                    "return": float(value),
                    "success": int(metrics["successes"][episode]),
                    "failure": int(metrics["failures"][episode]),
                    "length": int(metrics["lengths"][episode]),
                    "alpha": alpha,
                    "gamma": gamma,
                    "eps_start": eps_start,
                    "eps_end": eps_end,
                    "lambda": lambda_ if alg == "SARSA(lambda)" else np.nan,
                    "cliff_reward": cliff_reward,
                })

        if last_policy is not None:
            label = alg if alg != "SARSA(lambda)" else f"SARSA(lambda={lambda_})"
            policy_strings[label] = policy_to_grid(env, last_policy)

    return pd.DataFrame(summary_rows), pd.DataFrame(curve_rows), policy_strings


def run_lambda_sensitivity(
    n_episodes: int = 3000,
    seeds: List[int] | None = None,
    lambdas: List[float] | None = None,
    alpha: float = 0.1,
    gamma: float = 0.95,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Sensitivity analysis for SARSA(lambda)."""
    seeds = seeds or [0, 1, 2, 3, 4]
    lambdas = lambdas or [0.0, 0.3, 0.7, 0.9]

    config = EnvConfig(stochastic=True, gamma=gamma)
    env = RiskAwareMiniGridEnv(config=config, seed=123)
    _, vi_policy, _ = value_iteration(env, gamma=gamma)

    summary_rows = []
    curve_rows = []
    policy_strings = {"Value Iteration": policy_to_grid(env, vi_policy)}
    last_n = min(500, max(1, n_episodes // 2))

    for lam in lambdas:
        last_policy = None
        for seed in seeds:
            _, policy, metrics = train_sarsa_lambda(
                env,
                n_episodes=n_episodes,
                alpha=alpha,
                gamma=gamma,
                lambda_=lam,
                eps_start=eps_start,
                eps_end=eps_end,
                seed=seed,
            )
            last_policy = policy

            summary = summarize_metrics(metrics, last_n=last_n)
            summary.update({
                "experiment": "lambda_sensitivity",
                "setting": "stochastic",
                "algorithm": "SARSA(lambda)",
                "seed": seed,
                "alpha": alpha,
                "gamma": gamma,
                "eps_start": eps_start,
                "eps_end": eps_end,
                "lambda": lam,
                "n_episodes": n_episodes,
                "last_n": last_n,
                "policy_similarity_to_vi": policy_similarity(env, policy, vi_policy),
            })
            summary_rows.append(summary)

            for episode, value in enumerate(metrics["returns"]):
                curve_rows.append({
                    "experiment": "lambda_sensitivity",
                    "setting": "stochastic",
                    "algorithm": "SARSA(lambda)",
                    "seed": seed,
                    "episode": episode,
                    "return": float(value),
                    "success": int(metrics["successes"][episode]),
                    "failure": int(metrics["failures"][episode]),
                    "length": int(metrics["lengths"][episode]),
                    "alpha": alpha,
                    "gamma": gamma,
                    "eps_start": eps_start,
                    "eps_end": eps_end,
                    "lambda": lam,
                })

        if last_policy is not None:
            policy_strings[f"SARSA(lambda={lam})"] = policy_to_grid(env, last_policy)

    return pd.DataFrame(summary_rows), pd.DataFrame(curve_rows), policy_strings


def run_risk_sensitivity(
    n_episodes: int = 3000,
    seeds: List[int] | None = None,
    penalties: List[float] | None = None,
    alpha: float = 0.1,
    gamma: float = 0.95,
    lambda_: float = 0.7,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sensitivity analysis for different cliff penalties."""
    seeds = seeds or [0, 1, 2, 3, 4]
    penalties = penalties or [-20.0, -50.0, -100.0]

    summaries = []
    curves = []
    for penalty in penalties:
        summary, curve, _ = run_core_experiment(
            stochastic=True,
            n_episodes=n_episodes,
            seeds=seeds,
            alpha=alpha,
            gamma=gamma,
            lambda_=lambda_,
            cliff_reward=penalty,
            eps_start=eps_start,
            eps_end=eps_end,
        )
        summary["experiment"] = "risk_sensitivity"
        curve["experiment"] = "risk_sensitivity"
        summaries.append(summary)
        curves.append(curve)

    return pd.concat(summaries, ignore_index=True), pd.concat(curves, ignore_index=True)
