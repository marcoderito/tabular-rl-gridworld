"""
Greedy evaluation utilities for the Risk-Aware MiniGrid project.

This module separates training from evaluation.

Training uses epsilon-greedy exploration. Greedy evaluation freezes the learned
policy and runs new episodes with no learning and no exploratory action
selection. This is closer to a final test of the learned policy.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from environment import RiskAwareMiniGridEnv, EnvConfig
from algorithms import value_iteration
from experiments import run_single_algorithm, policy_similarity


def evaluate_policy_greedy(
    env: RiskAwareMiniGridEnv,
    policy: np.ndarray,
    n_eval_episodes: int = 200,
    seed: int = 10000,
    gamma: float = 0.95,
) -> Dict[str, float]:
    """
    Evaluate a frozen policy with greedy action selection.

    The environment can still be stochastic. The policy itself is not exploratory.
    """
    returns = []
    discounted_returns = []
    lengths = []
    successes = []
    failures = []
    truncations = []

    for i in range(n_eval_episodes):
        state = env.reset(seed=seed + i)
        total_return = 0.0
        discounted_return = 0.0
        discount = 1.0
        done = False
        truncated = False
        steps = 0
        success = 0
        failure = 0

        while not (done or truncated):
            action = int(policy[state])
            next_state, reward, done, truncated, _ = env.step(action)

            total_return += reward
            discounted_return += discount * reward
            discount *= gamma
            steps += 1

            cell = env.cell(env.state_to_pos(next_state))
            if cell == "G":
                success = 1
            if cell == "C":
                failure = 1

            state = next_state

        returns.append(total_return)
        discounted_returns.append(discounted_return)
        lengths.append(steps)
        successes.append(success)
        failures.append(failure)
        truncations.append(int(truncated and not done))

    return {
        "eval_avg_return": float(np.mean(returns)),
        "eval_std_return": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
        "eval_avg_discounted_return": float(np.mean(discounted_returns)),
        "eval_success_rate": float(np.mean(successes)),
        "eval_failure_rate": float(np.mean(failures)),
        "eval_truncation_rate": float(np.mean(truncations)),
        "eval_episode_length": float(np.mean(lengths)),
        "eval_episode_length_std": float(np.std(lengths, ddof=1)) if len(lengths) > 1 else 0.0,
        "n_eval_episodes": n_eval_episodes,
    }


def aggregate_evaluation(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate greedy evaluation across seeds and add standard errors."""
    group_cols = ["config_source", "setting", "algorithm"]
    extra_cols = ["alpha", "eps_end", "lambda", "gamma", "cliff_reward", "n_train_episodes", "n_eval_episodes"]
    group_cols = [c for c in group_cols + extra_cols if c in raw.columns]

    metric_cols = [
        "eval_avg_return",
        "eval_avg_discounted_return",
        "eval_success_rate",
        "eval_failure_rate",
        "eval_truncation_rate",
        "eval_episode_length",
        "policy_similarity_to_vi",
    ]

    rows = []
    for keys, g in raw.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_training_seeds"] = int(g["seed"].nunique())
        for m in metric_cols:
            if m in g.columns:
                row[f"{m}_mean"] = float(g[m].mean())
                row[f"{m}_std_across_seeds"] = float(g[m].std(ddof=1)) if len(g) > 1 else 0.0
                row[f"{m}_sem"] = float(g[m].sem(ddof=1)) if len(g) > 1 else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


def _algorithm_params(algorithm: str, default_lambda: float, config: Dict[str, float]) -> Dict[str, float]:
    alpha = float(config.get("alpha", 0.1))
    eps_end = float(config.get("eps_end", 0.05))
    gamma = float(config.get("gamma", 0.95))
    lambda_ = float(config.get("lambda", default_lambda)) if algorithm == "SARSA(lambda)" else np.nan
    return {"alpha": alpha, "eps_end": eps_end, "gamma": gamma, "lambda": lambda_}


def run_final_greedy_evaluation(
    n_train_episodes: int,
    train_seeds: List[int],
    n_eval_episodes: int,
    alpha: float = 0.1,
    gamma: float = 0.95,
    lambda_: float = 0.7,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    settings: List[bool] | None = None,
    config_source: str = "canonical",
    selected_configs: Dict[str, Dict[str, float]] | None = None,
    eval_seed_offset: int = 50000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Train policies and evaluate them greedily on fresh episodes.

    settings:
        False -> deterministic environment
        True  -> stochastic environment
    """
    settings = settings or [False, True]
    algorithms = ["SARSA", "Q-Learning", "SARSA(lambda)"]
    selected_configs = selected_configs or {}

    rows = []

    for stochastic in settings:
        setting_name = "stochastic" if stochastic else "deterministic"
        config = EnvConfig(stochastic=stochastic, gamma=gamma)
        env_for_vi = RiskAwareMiniGridEnv(config=config, seed=123)
        _, vi_policy, _ = value_iteration(env_for_vi, gamma=gamma)

        for algorithm in algorithms:
            alg_cfg = selected_configs.get(algorithm, {})
            params = _algorithm_params(algorithm, default_lambda=lambda_, config={
                "alpha": alg_cfg.get("alpha", alpha),
                "eps_end": alg_cfg.get("eps_end", eps_end),
                "gamma": alg_cfg.get("gamma", gamma),
                "lambda": alg_cfg.get("lambda", lambda_),
            })

            for seed in train_seeds:
                train_env = RiskAwareMiniGridEnv(config=config, seed=seed)
                _, policy, _ = run_single_algorithm(
                    algorithm,
                    train_env,
                    n_episodes=n_train_episodes,
                    alpha=params["alpha"],
                    gamma=params["gamma"],
                    seed=seed,
                    lambda_=params["lambda"] if algorithm == "SARSA(lambda)" else None,
                    eps_start=eps_start,
                    eps_end=params["eps_end"],
                )

                eval_env = RiskAwareMiniGridEnv(config=config, seed=eval_seed_offset + seed)
                eval_metrics = evaluate_policy_greedy(
                    eval_env,
                    policy,
                    n_eval_episodes=n_eval_episodes,
                    seed=eval_seed_offset + 1000 * (seed + 1),
                    gamma=params["gamma"],
                )

                row = {
                    "config_source": config_source,
                    "setting": setting_name,
                    "algorithm": algorithm,
                    "seed": seed,
                    "alpha": params["alpha"],
                    "gamma": params["gamma"],
                    "eps_start": eps_start,
                    "eps_end": params["eps_end"],
                    "lambda": params["lambda"] if algorithm == "SARSA(lambda)" else np.nan,
                    "cliff_reward": config.cliff_reward,
                    "n_train_episodes": n_train_episodes,
                    "policy_similarity_to_vi": policy_similarity(eval_env, policy, vi_policy),
                }
                row.update(eval_metrics)
                rows.append(row)

    raw = pd.DataFrame(rows)
    return raw, aggregate_evaluation(raw)
