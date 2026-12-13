
"""
Tabular RL algorithms for the Risk-Aware MiniGrid project.

Includes:
- Value Iteration
- SARSA
- Q-Learning
- SARSA(lambda)

The implementations are intentionally explicit and readable for exam purposes.
"""

from __future__ import annotations

from typing import Dict, Tuple, List
import numpy as np

from environment import RiskAwareMiniGridEnv, ACTION_SYMBOLS


def epsilon_greedy(Q: np.ndarray, state: int, epsilon: float, valid_actions: int, rng: np.random.Generator) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(valid_actions))
    return int(np.argmax(Q[state]))


def linear_epsilon_decay(episode: int, n_episodes: int, eps_start: float = 1.0, eps_end: float = 0.05) -> float:
    fraction = min(1.0, episode / max(1, n_episodes - 1))
    return eps_start + fraction * (eps_end - eps_start)


def value_iteration(env: RiskAwareMiniGridEnv, gamma: float = 0.95, theta: float = 1e-8, max_iterations: int = 10_000):
    V = np.zeros(env.n_states)
    policy = np.zeros(env.n_states, dtype=int)

    for iteration in range(max_iterations):
        delta = 0.0
        for s in env.valid_states():
            pos = env.state_to_pos(s)
            if env.is_terminal(pos):
                continue

            action_values = []
            for a in range(env.n_actions):
                q_sa = 0.0
                for prob, ns, reward, done in env.transition_model(s, a):
                    q_sa += prob * (reward + gamma * (0.0 if done else V[ns]))
                action_values.append(q_sa)

            best_value = max(action_values)
            delta = max(delta, abs(best_value - V[s]))
            V[s] = best_value
            policy[s] = int(np.argmax(action_values))

        if delta < theta:
            break

    return V, policy, iteration + 1


def train_sarsa(env: RiskAwareMiniGridEnv, n_episodes: int = 5000, alpha: float = 0.1, gamma: float = 0.95,
                eps_start: float = 1.0, eps_end: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns = []
    lengths = []
    successes = []
    failures = []

    for ep in range(n_episodes):
        epsilon = linear_epsilon_decay(ep, n_episodes, eps_start, eps_end)
        s = env.reset(seed=seed + ep)
        a = epsilon_greedy(Q, s, epsilon, env.n_actions, rng)

        total_reward = 0.0
        done = False
        truncated = False
        steps = 0
        failure = 0
        success = 0

        while not (done or truncated):
            ns, r, done, truncated, _ = env.step(a)
            na = epsilon_greedy(Q, ns, epsilon, env.n_actions, rng)

            td_target = r + gamma * Q[ns, na] * (not done)
            td_error = td_target - Q[s, a]
            Q[s, a] += alpha * td_error

            s, a = ns, na
            total_reward += r
            steps += 1

            cell = env.cell(env.state_to_pos(ns))
            if cell == "C":
                failure = 1
            if cell == "G":
                success = 1

        returns.append(total_reward)
        lengths.append(steps)
        successes.append(success)
        failures.append(failure)

    policy = np.argmax(Q, axis=1)
    metrics = {
        "returns": np.array(returns),
        "lengths": np.array(lengths),
        "successes": np.array(successes),
        "failures": np.array(failures),
    }
    return Q, policy, metrics


def train_q_learning(env: RiskAwareMiniGridEnv, n_episodes: int = 5000, alpha: float = 0.1, gamma: float = 0.95,
                     eps_start: float = 1.0, eps_end: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns = []
    lengths = []
    successes = []
    failures = []

    for ep in range(n_episodes):
        epsilon = linear_epsilon_decay(ep, n_episodes, eps_start, eps_end)
        s = env.reset(seed=seed + ep)

        total_reward = 0.0
        done = False
        truncated = False
        steps = 0
        failure = 0
        success = 0

        while not (done or truncated):
            a = epsilon_greedy(Q, s, epsilon, env.n_actions, rng)
            ns, r, done, truncated, _ = env.step(a)

            td_target = r + gamma * np.max(Q[ns]) * (not done)
            td_error = td_target - Q[s, a]
            Q[s, a] += alpha * td_error

            s = ns
            total_reward += r
            steps += 1

            cell = env.cell(env.state_to_pos(ns))
            if cell == "C":
                failure = 1
            if cell == "G":
                success = 1

        returns.append(total_reward)
        lengths.append(steps)
        successes.append(success)
        failures.append(failure)

    policy = np.argmax(Q, axis=1)
    metrics = {
        "returns": np.array(returns),
        "lengths": np.array(lengths),
        "successes": np.array(successes),
        "failures": np.array(failures),
    }
    return Q, policy, metrics


def train_sarsa_lambda(env: RiskAwareMiniGridEnv, n_episodes: int = 5000, alpha: float = 0.1, gamma: float = 0.95,
                       lambda_: float = 0.7, eps_start: float = 1.0, eps_end: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns = []
    lengths = []
    successes = []
    failures = []

    for ep in range(n_episodes):
        epsilon = linear_epsilon_decay(ep, n_episodes, eps_start, eps_end)
        E = np.zeros_like(Q)

        s = env.reset(seed=seed + ep)
        a = epsilon_greedy(Q, s, epsilon, env.n_actions, rng)

        total_reward = 0.0
        done = False
        truncated = False
        steps = 0
        failure = 0
        success = 0

        while not (done or truncated):
            ns, r, done, truncated, _ = env.step(a)
            na = epsilon_greedy(Q, ns, epsilon, env.n_actions, rng)

            td_target = r + gamma * Q[ns, na] * (not done)
            td_error = td_target - Q[s, a]

            # Accumulating eligibility traces
            E[s, a] += 1.0
            Q += alpha * td_error * E
            E *= gamma * lambda_

            s, a = ns, na
            total_reward += r
            steps += 1

            cell = env.cell(env.state_to_pos(ns))
            if cell == "C":
                failure = 1
            if cell == "G":
                success = 1

        returns.append(total_reward)
        lengths.append(steps)
        successes.append(success)
        failures.append(failure)

    policy = np.argmax(Q, axis=1)
    metrics = {
        "returns": np.array(returns),
        "lengths": np.array(lengths),
        "successes": np.array(successes),
        "failures": np.array(failures),
    }
    return Q, policy, metrics


def policy_to_grid(env: RiskAwareMiniGridEnv, policy: np.ndarray) -> str:
    rows = []
    for r in range(env.n_rows):
        row = []
        for c in range(env.n_cols):
            cell = env.grid[r][c]
            s = env.pos_to_state((r, c))
            if cell == "#":
                row.append("#")
            elif cell == "G":
                row.append("G")
            elif cell == "C":
                row.append("C")
            elif cell == "S":
                row.append(ACTION_SYMBOLS[int(policy[s])])
            else:
                row.append(ACTION_SYMBOLS[int(policy[s])])
        rows.append(" ".join(row))
    return "\n".join(rows)


def moving_average(x: np.ndarray, window: int = 100) -> np.ndarray:
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")
