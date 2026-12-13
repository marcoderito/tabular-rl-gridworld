"""
Final academic run for the Risk-Aware MiniGrid RL project.

This version includes the methodological additions discussed for the final
academic submission:

1. automatic cleaning of previous outputs;
2. deterministic and stochastic training experiments;
3. lambda-sensitivity analysis;
4. risk-sensitivity analysis;
5. seed-robustness analysis;
6. training-checkpoint analysis;
7. hyperparameter validation;
8. final greedy evaluation / test with frozen policies;
9. presentation-ready visualizations.

Default final run:
    python src/run_all_experiments.py

Fast check:
    python src/run_all_experiments.py --episodes 500 --seeds 2 --validation-episodes 300 --validation-seeds 2 --eval-episodes 50

If you do not want to delete old outputs:
    python src/run_all_experiments.py --no-clean
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

from environment import RiskAwareMiniGridEnv, EnvConfig
from algorithms import value_iteration, train_sarsa, train_q_learning, train_sarsa_lambda
from experiments import run_core_experiment, run_lambda_sensitivity, run_risk_sensitivity
from evaluation import run_final_greedy_evaluation
from validation import run_hyperparameter_validation, best_configs_to_dict
from robustness import summarize_seed_robustness, summarize_training_checkpoints
from plotting import (
    plot_learning_curves,
    plot_metric_bar,
    plot_lambda_curves,
    plot_metric_bar_from_aggregated,
    plot_grouped_line,
    plot_validation_top_configs,
    plot_validation_heatmap_for_algorithm,
    save_policy_text,
)
from visualization import (
    plot_grid_layout,
    plot_policy_map,
    plot_value_heatmap,
    simulate_greedy_path,
    plot_path,
)


def clean_output_directories(paths: list[Path]) -> None:
    """
    Remove old generated outputs.

    This function removes files and subfolders inside the configured output
    directories, but it does not delete the output directories themselves.
    """
    for folder in paths:
        folder.mkdir(parents=True, exist_ok=True)
        for item in folder.iterdir():
            if item.is_dir():
                shutil.rmtree(item)
            else:

                item.unlink()


def generate_final_visualizations(
    visuals_dir: Path,
    n_episodes: int,
    gamma: float,
    alpha: float,
    lambda_: float,
    eps_start: float,
    eps_end: float,
    seed: int,
) -> None:
    """
    Generate final presentation-ready visuals using one representative seed.

    Aggregate performance is reported in tables and plots. These images are
    representative policy/path visualizations for oral presentation.
    """
    config = EnvConfig(stochastic=True, gamma=gamma)
    env = RiskAwareMiniGridEnv(config=config, seed=seed)

    plot_grid_layout(env, visuals_dir / "01_custom_grid_layout.png")

    V, vi_policy, n_iter = value_iteration(env, gamma=gamma)
    plot_value_heatmap(env, V, visuals_dir / "02_value_iteration_value_function.png")
    plot_policy_map(
        env,
        vi_policy,
        visuals_dir / "03_value_iteration_policy.png",
        f"Value Iteration policy, {n_iter} iterations",
    )

    _, sarsa_policy, _ = train_sarsa(
        env,
        n_episodes=n_episodes,
        alpha=alpha,
        gamma=gamma,
        eps_start=eps_start,
        eps_end=eps_end,
        seed=seed,
    )
    _, q_policy, _ = train_q_learning(
        env,
        n_episodes=n_episodes,
        alpha=alpha,
        gamma=gamma,
        eps_start=eps_start,
        eps_end=eps_end,
        seed=seed,
    )
    _, sarsa_lambda_policy, _ = train_sarsa_lambda(
        env,
        n_episodes=n_episodes,
        alpha=alpha,
        gamma=gamma,
        lambda_=lambda_,
        eps_start=eps_start,
        eps_end=eps_end,
        seed=seed,
    )

    policy_specs = [
        ("04_sarsa_policy.png", "SARSA final policy", sarsa_policy),
        ("05_q_learning_policy.png", "Q-Learning final policy", q_policy),
        ("06_sarsa_lambda_policy.png", f"SARSA(lambda={lambda_}) final policy", sarsa_lambda_policy),
    ]

    for filename, title, policy in policy_specs:
        plot_policy_map(env, policy, visuals_dir / filename, title)

    path_specs = [
        ("07_value_iteration_example_path.png", "Value Iteration example path", vi_policy),
        ("08_sarsa_example_path.png", "SARSA example path", sarsa_policy),
        ("09_q_learning_example_path.png", "Q-Learning example path", q_policy),
        ("10_sarsa_lambda_example_path.png", f"SARSA(lambda={lambda_}) example path", sarsa_lambda_policy),
    ]

    for filename, title, policy in path_specs:
        path, status = simulate_greedy_path(env, policy, seed=seed + 100)
        plot_path(env, path, visuals_dir / filename, title, status=status)


def save_core_outputs(summary: pd.DataFrame, curves: pd.DataFrame, policies: dict, tables: Path, plots: Path, policies_dir: Path, prefix: str, title_prefix: str):
    summary.to_csv(tables / f"{prefix}_summary.csv", index=False)
    curves.to_csv(tables / f"{prefix}_curves.csv", index=False)
    save_policy_text(policies, policies_dir / f"{prefix}_policies.txt")

    plot_learning_curves(
        curves,
        plots / f"{prefix}_learning_curves.png",
        f"{title_prefix}: learning curves",
    )
    plot_metric_bar(
        summary,
        "success_rate_last",
        plots / f"{prefix}_late_training_success_rate.png",
        f"{title_prefix}: late-training success rate",
    )
    plot_metric_bar(
        summary,
        "failure_rate_last",
        plots / f"{prefix}_late_training_failure_rate.png",
        f"{title_prefix}: late-training failure rate",
    )
    plot_metric_bar(
        summary,
        "episode_length_last",
        plots / f"{prefix}_late_training_episode_length.png",
        f"{title_prefix}: late-training episode length",
    )
    plot_metric_bar(
        summary,
        "policy_similarity_to_vi",
        plots / f"{prefix}_policy_similarity.png",
        f"{title_prefix}: similarity to Value Iteration policy",
    )


def main():
    parser = argparse.ArgumentParser()

    # Final main run defaults.
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--seeds", type=int, default=10)

    # Validation defaults are intentionally lighter than final training.
    parser.add_argument("--validation-episodes", type=int, default=3000)
    parser.add_argument("--validation-seeds", type=int, default=3)

    # Greedy evaluation episodes per trained policy.
    parser.add_argument("--eval-episodes", type=int, default=200)

    # Hyperparameters used for canonical runs.
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--lambda_", type=float, default=0.7)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)

    # Hyperparameter grids for validation.
    parser.add_argument("--validation-alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    parser.add_argument("--validation-eps-ends", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    parser.add_argument("--validation-lambdas", type=float, nargs="+", default=[0.0, 0.3, 0.7, 0.9])

    parser.add_argument("--visual-seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results")
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args()

    train_seeds = list(range(args.seeds))
    validation_seeds = list(range(args.validation_seeds))

    out = Path(args.out)
    tables = out / "tables"
    plots = out / "plots"
    policies = out / "policies"
    visuals = out / "visuals"

    output_dirs = [tables, plots, policies, visuals]
    for folder in output_dirs:
        folder.mkdir(parents=True, exist_ok=True)

    if not args.no_clean:
        clean_output_directories(output_dirs)

    print("Starting final academic experiment run")
    print(f"Training episodes: {args.episodes}")
    print(f"Training seeds: {train_seeds}")
    print(f"Validation episodes: {args.validation_episodes}")
    print(f"Validation seeds: {validation_seeds}")
    print(f"Greedy evaluation episodes: {args.eval_episodes}")
    print(f"Output directory: {out.resolve()}")

    # 1. Deterministic core experiment
    print("\n[1/9] Running deterministic core experiment...")
    det_summary, det_curves, det_policies = run_core_experiment(
        stochastic=False,
        n_episodes=args.episodes,
        seeds=train_seeds,
        alpha=args.alpha,
        gamma=args.gamma,
        lambda_=args.lambda_,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
    )
    save_core_outputs(det_summary, det_curves, det_policies, tables, plots, policies, "deterministic", "Deterministic environment")

    # 2. Stochastic core experiment
    print("[2/9] Running stochastic core experiment...")
    sto_summary, sto_curves, sto_policies = run_core_experiment(
        stochastic=True,
        n_episodes=args.episodes,
        seeds=train_seeds,
        alpha=args.alpha,
        gamma=args.gamma,
        lambda_=args.lambda_,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
    )
    save_core_outputs(sto_summary, sto_curves, sto_policies, tables, plots, policies, "stochastic", "Stochastic environment")

    # Combined core outputs
    core_combined = pd.concat([det_summary, sto_summary], ignore_index=True)
    core_combined.to_csv(tables / "core_summary_combined.csv", index=False)

    # 3. Lambda sensitivity
    print("[3/9] Running lambda-sensitivity analysis...")
    lam_summary, lam_curves, lam_policies = run_lambda_sensitivity(
        n_episodes=args.episodes,
        seeds=train_seeds,
        alpha=args.alpha,
        gamma=args.gamma,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        lambdas=args.validation_lambdas,
    )
    lam_summary.to_csv(tables / "lambda_sensitivity_summary.csv", index=False)
    lam_curves.to_csv(tables / "lambda_sensitivity_curves.csv", index=False)
    save_policy_text(lam_policies, policies / "lambda_sensitivity_policies.txt")
    plot_lambda_curves(
        lam_curves,
        plots / "lambda_learning_curves.png",
        "SARSA(lambda): learning curves by lambda",
    )
    plot_metric_bar(lam_summary, "success_rate_last", plots / "lambda_late_training_success_rate.png", "SARSA(lambda): late-training success rate by lambda", group_col="lambda")
    plot_metric_bar(lam_summary, "failure_rate_last", plots / "lambda_late_training_failure_rate.png", "SARSA(lambda): late-training failure rate by lambda", group_col="lambda")
    plot_metric_bar(lam_summary, "episode_length_last", plots / "lambda_late_training_episode_length.png", "SARSA(lambda): late-training episode length by lambda", group_col="lambda")

    # 4. Risk sensitivity
    print("[4/9] Running risk-sensitivity analysis...")
    risk_summary, risk_curves = run_risk_sensitivity(
        n_episodes=args.episodes,
        seeds=train_seeds,
        alpha=args.alpha,
        gamma=args.gamma,
        lambda_=args.lambda_,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
    )
    risk_summary.to_csv(tables / "risk_sensitivity_summary.csv", index=False)
    risk_curves.to_csv(tables / "risk_sensitivity_curves.csv", index=False)
    plot_metric_bar(risk_summary, "failure_rate_last", plots / "risk_late_training_failure_rate.png", "Risk sensitivity: late-training failure rate", group_col="cliff_reward")
    plot_metric_bar(risk_summary, "success_rate_last", plots / "risk_late_training_success_rate.png", "Risk sensitivity: late-training success rate", group_col="cliff_reward")
    plot_metric_bar(risk_summary, "episode_length_last", plots / "risk_late_training_episode_length.png", "Risk sensitivity: late-training episode length", group_col="cliff_reward")

    # 5. Seed robustness
    print("[5/9] Computing seed-robustness analysis...")
    seed_counts = [n for n in [1, 3, 5, 10] if n <= args.seeds]
    seed_robustness = summarize_seed_robustness(sto_summary, seed_counts=seed_counts, setting="stochastic")
    seed_robustness.to_csv(tables / "seed_robustness_summary.csv", index=False)
    plot_grouped_line(seed_robustness, "n_seeds_used", "avg_return_last_mean", "algorithm", plots / "seed_robustness_return.png", "Seed robustness: late-training return", yerr_col="avg_return_last_ci95")
    plot_grouped_line(seed_robustness, "n_seeds_used", "success_rate_last_mean", "algorithm", plots / "seed_robustness_success_rate.png", "Seed robustness: late-training success rate", yerr_col="success_rate_last_ci95")
    plot_grouped_line(seed_robustness, "n_seeds_used", "failure_rate_last_mean", "algorithm", plots / "seed_robustness_failure_rate.png", "Seed robustness: late-training failure rate", yerr_col="failure_rate_last_ci95")

    # 6. Training checkpoints
    print("[6/9] Computing training-checkpoint analysis...")
    checkpoint_curves = pd.concat([det_curves, sto_curves], ignore_index=True)
    checkpoint_summary = summarize_training_checkpoints(checkpoint_curves, checkpoints=[1000, 3000, 5000, args.episodes], window=500)
    checkpoint_summary.to_csv(tables / "training_checkpoint_summary.csv", index=False)

    for setting in ["deterministic", "stochastic"]:
        subset = checkpoint_summary[checkpoint_summary["setting"] == setting].copy()
        if not subset.empty:
            plot_grouped_line(subset, "checkpoint_episode", "avg_return_mean", "algorithm", plots / f"{setting}_checkpoint_return.png", f"{setting.capitalize()} environment: return by training checkpoint")
            plot_grouped_line(subset, "checkpoint_episode", "success_rate_mean", "algorithm", plots / f"{setting}_checkpoint_success_rate.png", f"{setting.capitalize()} environment: success rate by training checkpoint")
            plot_grouped_line(subset, "checkpoint_episode", "failure_rate_mean", "algorithm", plots / f"{setting}_checkpoint_failure_rate.png", f"{setting.capitalize()} environment: failure rate by training checkpoint")

    # 7. Hyperparameter validation
    print("[7/9] Running hyperparameter validation...")
    validation_raw, validation_summary, validation_best = run_hyperparameter_validation(
        validation_episodes=args.validation_episodes,
        validation_seeds=validation_seeds,
        eval_episodes=args.eval_episodes,
        alphas=args.validation_alphas,
        eps_ends=args.validation_eps_ends,
        lambdas=args.validation_lambdas,
        gamma=args.gamma,
        eps_start=args.eps_start,
    )
    validation_raw.to_csv(tables / "hyperparameter_validation_raw.csv", index=False)
    validation_summary.to_csv(tables / "hyperparameter_validation_summary.csv", index=False)
    validation_best.to_csv(tables / "hyperparameter_validation_best_configs.csv", index=False)

    plot_validation_top_configs(validation_summary, plots / "hyperparameter_validation_top_configs.png")
    plot_validation_heatmap_for_algorithm(validation_summary, "SARSA", plots / "validation_heatmap_sarsa.png")
    plot_validation_heatmap_for_algorithm(validation_summary, "Q-Learning", plots / "validation_heatmap_q_learning.png")
    # Use the canonical lambda slice for a readable heatmap.
    plot_validation_heatmap_for_algorithm(validation_summary, "SARSA(lambda)", plots / f"validation_heatmap_sarsa_lambda_{args.lambda_}.png", lambda_value=args.lambda_)

    selected_configs = best_configs_to_dict(validation_best)

    # 8. Final greedy evaluation / test
    print("[8/9] Running final greedy evaluation with canonical hyperparameters...")
    canonical_eval_raw, canonical_eval_summary = run_final_greedy_evaluation(
        n_train_episodes=args.episodes,
        train_seeds=train_seeds,
        n_eval_episodes=args.eval_episodes,
        alpha=args.alpha,
        gamma=args.gamma,
        lambda_=args.lambda_,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        config_source="canonical",
    )

    print("[8/9] Running final greedy evaluation with validation-selected hyperparameters...")
    selected_eval_raw, selected_eval_summary = run_final_greedy_evaluation(
        n_train_episodes=args.episodes,
        train_seeds=train_seeds,
        n_eval_episodes=args.eval_episodes,
        alpha=args.alpha,
        gamma=args.gamma,
        lambda_=args.lambda_,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        config_source="validation_selected",
        selected_configs=selected_configs,
    )

    eval_raw = pd.concat([canonical_eval_raw, selected_eval_raw], ignore_index=True)
    eval_summary = pd.concat([canonical_eval_summary, selected_eval_summary], ignore_index=True)
    eval_raw.to_csv(tables / "final_greedy_evaluation_raw.csv", index=False)
    eval_summary.to_csv(tables / "final_greedy_evaluation_summary.csv", index=False)

    # Main final-test plots: stochastic setting only, both canonical and validation-selected configs.
    sto_eval = eval_summary[eval_summary["setting"] == "stochastic"].copy()
    for cfg_source, subset in sto_eval.groupby("config_source"):
        safe_cfg = str(cfg_source).replace(" ", "_")
        plot_metric_bar_from_aggregated(subset, "eval_avg_return_mean", plots / f"final_greedy_{safe_cfg}_return.png", f"Final greedy evaluation ({cfg_source}): return", error_col="eval_avg_return_sem")
        plot_metric_bar_from_aggregated(subset, "eval_success_rate_mean", plots / f"final_greedy_{safe_cfg}_success_rate.png", f"Final greedy evaluation ({cfg_source}): success rate", error_col="eval_success_rate_sem")
        plot_metric_bar_from_aggregated(subset, "eval_failure_rate_mean", plots / f"final_greedy_{safe_cfg}_failure_rate.png", f"Final greedy evaluation ({cfg_source}): failure rate", error_col="eval_failure_rate_sem")
        plot_metric_bar_from_aggregated(subset, "eval_episode_length_mean", plots / f"final_greedy_{safe_cfg}_episode_length.png", f"Final greedy evaluation ({cfg_source}): episode length", error_col="eval_episode_length_sem")
        plot_metric_bar_from_aggregated(subset, "eval_truncation_rate_mean", plots / f"final_greedy_{safe_cfg}_truncation_rate.png", f"Final greedy evaluation ({cfg_source}): truncation rate", error_col="eval_truncation_rate_sem")

    # 9. Final visuals
    print("[9/9] Generating final presentation-ready visualizations...")
    generate_final_visualizations(
        visuals_dir=visuals,
        n_episodes=args.episodes,
        gamma=args.gamma,
        alpha=args.alpha,
        lambda_=args.lambda_,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        seed=args.visual_seed,
    )

    print("\nFinal academic run completed.")
    print(f"Saved tables in:   {tables.resolve()}")
    print(f"Saved plots in:    {plots.resolve()}")
    print(f"Saved policies in: {policies.resolve()}")
    print(f"Saved visuals in:  {visuals.resolve()}")


if __name__ == "__main__":
    main()
