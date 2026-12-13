"""
Presentation-ready visualizations for the Risk-Aware MiniGrid project.

These functions create:
- a colored grid layout;
- policy maps with arrows;
- example greedy trajectories;
- a Value Iteration heatmap.

They are used by the final academic run in run_all_experiments.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from environment import RiskAwareMiniGridEnv, ACTION_SYMBOLS


CELL_STYLES = {
    ".": {"facecolor": "#f7f7f7", "label": ""},
    "S": {"facecolor": "#d7f5d7", "label": "S"},
    "G": {"facecolor": "#ffe08a", "label": "G"},
    "#": {"facecolor": "#3a3a3a", "label": ""},
    "C": {"facecolor": "#ffb3b3", "label": "C"},
    "R": {"facecolor": "#ffd1a6", "label": "R"},
    "T": {"facecolor": "#d7e8ff", "label": "T"},
    "W": {"facecolor": "#d9ccff", "label": "W"},
}


LEGEND_LABELS = {
    "S": "Start",
    "G": "Goal",
    "#": "Wall / obstacle",
    "C": "Cliff / danger",
    "R": "Risky shortcut",
    "T": "Traffic zone",
    "W": "Windy / slippery zone",
    ".": "Normal cell",
}


def _cell_xy(env: RiskAwareMiniGridEnv, row: int, col: int) -> Tuple[float, float]:
    """Convert matrix coordinates to plotting coordinates."""
    return col, env.n_rows - row - 1


def _center_xy(env: RiskAwareMiniGridEnv, row: int, col: int) -> Tuple[float, float]:
    x, y = _cell_xy(env, row, col)
    return x + 0.5, y + 0.5


def draw_grid_base(ax, env: RiskAwareMiniGridEnv, title: str = ""):
    for r in range(env.n_rows):
        for c in range(env.n_cols):
            cell = env.grid[r][c]
            style = CELL_STYLES.get(cell, CELL_STYLES["."])
            x, y = _cell_xy(env, r, c)

            rect = Rectangle(
                (x, y),
                1,
                1,
                facecolor=style["facecolor"],
                edgecolor="#666666",
                linewidth=0.8,
            )
            ax.add_patch(rect)

            label = style.get("label", "")
            if label:
                ax.text(
                    x + 0.5,
                    y + 0.5,
                    label,
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                )

    ax.set_xlim(0, env.n_cols)
    ax.set_ylim(0, env.n_rows)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(0, env.n_cols + 1, 1))
    ax.set_yticks(np.arange(0, env.n_rows + 1, 1))
    ax.grid(False)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    ax.set_title(title, fontsize=14, pad=12)


def add_legend(ax):
    handles = []
    labels = []
    for symbol in ["S", "G", "#", "C", "R", "T", "W", "."]:
        style = CELL_STYLES[symbol]
        handles.append(
            Rectangle(
                (0, 0),
                1,
                1,
                facecolor=style["facecolor"],
                edgecolor="#666666",
            )
        )
        labels.append(LEGEND_LABELS[symbol])
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)


def plot_grid_layout(env: RiskAwareMiniGridEnv, output_path: str | Path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    draw_grid_base(ax, env, "Custom Risk-Aware MiniGrid layout")
    add_legend(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_policy_map(env: RiskAwareMiniGridEnv, policy: np.ndarray, output_path: str | Path, title: str):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    draw_grid_base(ax, env, title)

    for s in env.valid_states():
        r, c = env.state_to_pos(s)
        cell = env.grid[r][c]
        if cell in {"#", "G", "C"}:
            continue

        action = int(policy[s])
        symbol = ACTION_SYMBOLS[action]
        x, y = _center_xy(env, r, c)
        ax.text(x, y, symbol, ha="center", va="center", fontsize=16, fontweight="bold")

    add_legend(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_value_heatmap(
    env: RiskAwareMiniGridEnv,
    V: np.ndarray,
    output_path: str | Path,
    title: str = "Value Iteration value function",
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    values = np.full((env.n_rows, env.n_cols), np.nan)
    for s in env.valid_states():
        r, c = env.state_to_pos(s)
        values[r, c] = V[s]

    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(values, cmap="viridis")
    ax.set_title(title, fontsize=14, pad=12)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    for r in range(env.n_rows):
        for c in range(env.n_cols):
            cell = env.grid[r][c]
            if cell == "#":
                ax.text(c, r, "#", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
            elif not np.isnan(values[r, c]):
                ax.text(c, r, f"{values[r, c]:.1f}", ha="center", va="center", fontsize=7)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="State value")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def simulate_greedy_path(
    env: RiskAwareMiniGridEnv,
    policy: np.ndarray,
    seed: int = 0,
    max_steps: int = 200,
) -> Tuple[List[Tuple[int, int]], str]:
    """
    Simulate one greedy trajectory following a learned/computed policy.

    Because the environment can be stochastic, the same policy may produce
    different paths under different random seeds.
    """
    state = env.reset(seed=seed)
    path = [env.state_to_pos(state)]
    status = "max_steps_reached"

    for _ in range(max_steps):
        action = int(policy[state])
        next_state, _, done, truncated, _ = env.step(action)
        pos = env.state_to_pos(next_state)
        path.append(pos)
        state = next_state

        cell = env.cell(pos)
        if cell == "G":
            status = "goal_reached"
            break
        if cell == "C":
            status = "fell_into_danger"
            break
        if truncated:
            status = "truncated"
            break

    return path, status


def plot_path(
    env: RiskAwareMiniGridEnv,
    path: List[Tuple[int, int]],
    output_path: str | Path,
    title: str,
    status: str = "",
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    subtitle = f"{title} — {status.replace('_', ' ')}" if status else title
    draw_grid_base(ax, env, subtitle)

    coords = [_center_xy(env, r, c) for r, c in path]
    if len(coords) >= 2:
        xs, ys = zip(*coords)
        ax.plot(xs, ys, linewidth=2.8, marker="o", markersize=4)

        # Direction arrows on a subset of segments keep the figure readable.
        step = max(1, len(coords) // 20)
        for i in range(0, len(coords) - 1, step):
            x0, y0 = coords[i]
            x1, y1 = coords[i + 1]
            ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", linewidth=1.5),
            )

    if coords:
        # Start and final point.
        ax.scatter([coords[0][0]], [coords[0][1]], s=120, marker="o", edgecolors="black", zorder=5)
        ax.scatter([coords[-1][0]], [coords[-1][1]], s=140, marker="*", edgecolors="black", zorder=5)

    add_legend(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
