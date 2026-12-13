
"""
Minimal experiment runner for the starter project.

Run from project root:
    python src/run_starter_experiment.py
"""

import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))

from environment import RiskAwareMiniGridEnv, EnvConfig
from algorithms import value_iteration, train_sarsa, train_q_learning, train_sarsa_lambda, policy_to_grid


def summarize(name, metrics, last_n=500):
    print(f"\n{name}")
    print("-" * len(name))
    print("Average return:", np.mean(metrics["returns"][-last_n:]))
    print("Success rate:", np.mean(metrics["successes"][-last_n:]))
    print("Failure rate:", np.mean(metrics["failures"][-last_n:]))
    print("Average length:", np.mean(metrics["lengths"][-last_n:]))


def main():
    config = EnvConfig(stochastic=True, gamma=0.95)
    env = RiskAwareMiniGridEnv(config=config, seed=42)

    print("Initial environment:")
    print(env.render_ascii())

    V, vi_policy, n_iter = value_iteration(env, gamma=config.gamma)
    print(f"\nValue Iteration converged in {n_iter} iterations")
    print(policy_to_grid(env, vi_policy))

    Q_sarsa, pi_sarsa, m_sarsa = train_sarsa(env, n_episodes=3000, seed=1)
    Q_q, pi_q, m_q = train_q_learning(env, n_episodes=3000, seed=2)
    Q_lam, pi_lam, m_lam = train_sarsa_lambda(env, n_episodes=3000, lambda_=0.7, seed=3)

    summarize("SARSA", m_sarsa)
    print(policy_to_grid(env, pi_sarsa))

    summarize("Q-Learning", m_q)
    print(policy_to_grid(env, pi_q))

    summarize("SARSA(lambda=0.7)", m_lam)
    print(policy_to_grid(env, pi_lam))


if __name__ == "__main__":
    main()
